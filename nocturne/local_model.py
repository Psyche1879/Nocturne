"""Локальный GGUF. Один квант на диске: больший, который влез и загрузился."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from nocturne.config import models_dir
from nocturne.store import list_memories

MODEL_NAME = "Qwen2.5-Coder-7B-Instruct"
REPO = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
_BASE = f"https://huggingface.co/{REPO}/resolve/main/"

# От большего к меньшему. Q8_0 около 8.1 ГБ и в свободные 7.7 ГБ не входит.
LADDER = (
    {"quant": "Q6_K", "filename": "qwen2.5-coder-7b-instruct-q6_k.gguf"},
    {"quant": "Q5_K_M", "filename": "qwen2.5-coder-7b-instruct-q5_k_m.gguf"},
    {"quant": "Q4_K_M", "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf"},
    {"quant": "Q3_K_M", "filename": "qwen2.5-coder-7b-instruct-q3_k_m.gguf"},
)

# Веса плюс KV и служебные буферы при n_ctx=2048.
_OVERHEAD = 700 * 1024 * 1024
_N_CTX = 2048

_SYSTEM = (
    "Ты Nocturne. Отвечай коротко на языке цели. Для кода дай только код. "
    "Обычные слова, предметы и общие знания объясняй сразу, даже если вопрос из одного слова. "
    "Не выдумывай лишь незнакомое имя, лекарство, место или частный факт, если его нет в памяти. "
    "Только тогда ровно одна фраза: «Модель не знает точного ответа.»"
)

_llm = None
_loaded: dict | None = None
_cuda_ready = False


def _preload_cuda() -> None:
    """Официальные колёса llama-cpp-python не содержат sm_120.

    Сборка 0.3.16 для Blackwell берёт CUDA 12 из уже стоящего Ollama
    и не копирует эти DLL в проект.
    """
    global _cuda_ready
    if _cuda_ready:
        return
    candidates: list[Path] = []
    env = os.environ.get("NOCTURNE_CUDA_BIN", "").strip()
    if env:
        candidates.append(Path(env))
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        candidates.append(
            Path(local) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12"
        )
    needed = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    for folder in candidates:
        if not all((folder / name).exists() for name in needed):
            continue
        os.add_dll_directory(str(folder))
        for name in needed:
            ctypes.WinDLL(str(folder / name))
        _cuda_ready = True
        return
    raise RuntimeError(
        "Не найдены CUDA 12 DLL (cudart64_12, cublas64_12). "
        "Их каталог можно указать в NOCTURNE_CUDA_BIN."
    )


class QuantTooBig(Exception):
    """Квант не влез в видеопамять. Файл можно удалить и взять меньше."""


class GpuUnused(Exception):
    """Сборка не положила веса на видеокарту. Другой квант это не лечит."""


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def free_vram_bytes() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    mib = int(result.stdout.strip().splitlines()[0].strip())
    return mib * 1024 * 1024


def used_vram_bytes() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    mib = int(result.stdout.strip().splitlines()[0].strip())
    return mib * 1024 * 1024


def _selected_path() -> Path:
    return models_dir() / "selected.json"


def _read_selected() -> dict | None:
    path = _selected_path()
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    model = Path(data["path"])
    if not model.exists():
        return None
    return data


def _write_selected(info: dict) -> None:
    _selected_path().write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nocturne"})
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
    if not length:
        raise RuntimeError("Сервер не назвал размер файла.")
    return int(length)


def _download(url: str, dest: Path, expected: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest.parent).free
    if free < expected + 1024**3:
        raise RuntimeError("На диске мало места для одной модели.")
    partial = dest.with_suffix(dest.suffix + ".partial")
    done = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "nocturne"})
    if done:
        request.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        mode = "ab" if done and status == 206 else "wb"
        if mode == "wb":
            done = 0
        with partial.open(mode) as handle:
            next_mark = done + 32 * 1024 * 1024
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if done >= next_mark:
                    _log(f"скачано {done // (1024 * 1024)} МиБ")
                    next_mark += 32 * 1024 * 1024
    if partial.stat().st_size < expected * 0.98:
        partial.unlink(missing_ok=True)
        raise RuntimeError("Файл модели скачался не целиком.")
    partial.replace(dest)


def _delete_quant(filename: str) -> None:
    folder = models_dir()
    for name in (filename, filename + ".partial"):
        path = folder / name
        path.unlink(missing_ok=True)


def _delete_other(keep: str) -> None:
    for item in LADDER:
        if item["filename"] != keep:
            _delete_quant(item["filename"])


def _oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("out of memory", "failed to allocate", "insufficient memory")
    )


def _load(path: Path):
    _preload_cuda()
    from llama_cpp import Llama

    before = used_vram_bytes()
    llm = None
    try:
        llm = Llama(
            model_path=str(path),
            n_gpu_layers=-1,
            n_ctx=_N_CTX,
            n_batch=256,
            n_threads=8,
            verbose=False,
            chat_format="chatml",
        )
        gained = used_vram_bytes() - before
        if gained < 1024**3:
            # Короткий перевод кадра не срывается из-за строки nvidia-smi.
            # Текстовый ответ по-прежнему требует видеокарту.
            if os.environ.get("NOCTURNE_SOFT_GPU") == "1":
                _log("Модель не заняла видеокарту.")
            else:
                raise GpuUnused("Модель не заняла видеокарту.")
        return llm
    except GpuUnused:
        if llm is not None:
            _release(llm)
        raise
    except Exception as exc:
        if llm is not None:
            _release(llm)
        if _oom(exc):
            raise QuantTooBig("Не хватило видеопамяти.") from exc
        raise


def _release(llm) -> None:
    close = getattr(llm, "close", None)
    if close is not None:
        close()
    del llm
    gc.collect()


def _candidate_fits(size: int, free: int) -> bool:
    return size + _OVERHEAD <= free


def ensure_model() -> dict:
    global _llm, _loaded
    if _loaded is not None and _llm is not None:
        return _loaded

    chosen = _read_selected()
    if chosen is not None:
        try:
            _llm = _load(Path(chosen["path"]))
            _loaded = chosen
            return chosen
        except QuantTooBig:
            _log(f"{chosen['quant']} не загрузился, файл удалён.")
            _delete_quant(Path(chosen["path"]).name)
            _selected_path().unlink(missing_ok=True)
            _llm = None
        except GpuUnused:
            _llm = None
            raise
        except Exception:
            _llm = None
            raise

    free = free_vram_bytes()
    _log(f"Свободно видеопамяти: {free // (1024 * 1024)} МиБ.")
    last_error: Exception | None = None
    for item in LADDER:
        url = _BASE + item["filename"]
        dest = models_dir() / item["filename"]
        if not dest.exists():
            try:
                size = _remote_size(url)
            except Exception as exc:
                last_error = exc
                continue
            if not _candidate_fits(size, free):
                _log(f"{item['quant']} не качаю: {size // (1024 * 1024)} МиБ не влезает.")
                continue
            _log(f"Качаю {MODEL_NAME} {item['quant']}.")
            try:
                _download(url, dest, size)
            except Exception as exc:
                _delete_quant(item["filename"])
                last_error = exc
                continue
        try:
            _llm = _load(dest)
        except QuantTooBig as exc:
            _release_global()
            _log(f"{item['quant']} не загрузился, файл удалён.")
            _delete_quant(item["filename"])
            last_error = exc
            free = free_vram_bytes()
            continue
        info = {
            "name": MODEL_NAME,
            "quant": item["quant"],
            "filename": item["filename"],
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "repo": REPO,
        }
        _delete_other(item["filename"])
        _write_selected(info)
        _loaded = info
        return info

    if last_error is not None:
        raise RuntimeError("Локальная модель не загрузилась.") from last_error
    raise RuntimeError("Ни один квант не влезает в свободную видеопамять.")


def _release_global() -> None:
    global _llm
    if _llm is not None:
        _release(_llm)
        _llm = None


def _prompt() -> str:
    lines = [row["content"].strip() for row in list_memories() if row["content"].strip()]
    memory = "\n".join(f"- {line}" for line in lines) if lines else "пусто"
    return f"{_SYSTEM}\nПамять:\n{memory}"


def complete_once(system: str, user: str, max_tokens: int = 80) -> str:
    """Один ответ с заданной инструкцией. Честный отказ текстовых целей здесь не используется."""
    ensure_model()
    if _llm is None:
        raise RuntimeError("Локальная модель не загрузилась.")
    result = _llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    content = result["choices"][0]["message"]["content"]
    return (content or "").strip()


def local_complete(goal: str) -> tuple[str, str]:
    info = ensure_model()
    if _llm is None:
        raise RuntimeError("Локальная модель не загрузилась.")
    result = _llm.create_chat_completion(
        messages=[
            {"role": "system", "content": _prompt()},
            {"role": "user", "content": goal},
        ],
        temperature=0,
        max_tokens=768,
    )
    content = result["choices"][0]["message"]["content"]
    text = (content or "").strip()
    if not text:
        text = "Модель вернула пустой ответ."
    return text, f"{info['name']} {info['quant']}"
