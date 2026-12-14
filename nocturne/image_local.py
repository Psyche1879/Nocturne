"""Локальное фото. Одна модель, которая влезла в видеопамять."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from nocturne.config import PROJECT_ROOT, models_dir

os.environ["HF_HOME"] = str(models_dir() / "hf-home")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(models_dir() / "hf-image")
os.environ["HF_XET_CACHE"] = str(models_dir() / "hf-xet")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Flux schnell в честных весах больше свободных 8 ГБ, поэтому его нет в лестнице.
LADDER = (
    {
        "name": "SDXL-Turbo",
        "repo": "stabilityai/sdxl-turbo",
        "min_free_mib": 6800,
        "steps": 1,
        "guidance": 0.0,
        "size": 512,
    },
    {
        "name": "Stable Diffusion 1.5",
        "repo": "sd-legacy/stable-diffusion-v1-5",
        "min_free_mib": 4200,
        "steps": 20,
        "guidance": 7.5,
        "size": 512,
    },
)

_pipe = None
_loaded: dict | None = None


class ImageTooBig(Exception):
    """Модель не влезла. Её файлы нужно удалить и взять меньше."""


class DownloadFailed(Exception):
    """Файл не докачался. Частичный файл остаётся, чтобы продолжить."""


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def free_vram_mib() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip().splitlines()[0].strip())


def _cache() -> Path:
    return models_dir() / "hf-image"


def _selected_path() -> Path:
    return models_dir() / "image.json"


def _read_selected() -> dict | None:
    path = _selected_path()
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_selected(info: dict) -> None:
    _selected_path().write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _local_dir(repo: str) -> Path:
    return models_dir() / "image-models" / repo.replace("/", "--")


def _drop_repo(repo: str) -> None:
    shutil.rmtree(_local_dir(repo), ignore_errors=True)
    shutil.rmtree(_cache() / ("models--" + repo.replace("/", "--")), ignore_errors=True)


def _tree(repo: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"
    request = urllib.request.Request(url, headers={"User-Agent": "nocturne"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise DownloadFailed(f"Список файлов {repo} не прочитан.")
    return payload


def _wanted(items: list[dict]) -> list[dict]:
    paths = [item["path"] for item in items if item.get("type") == "file"]
    fp16_dirs = {
        path.rsplit("/", 1)[0]
        for path in paths
        if path.endswith(".fp16.safetensors")
    }
    weight_dirs = {
        path.rsplit("/", 1)[0]
        for path in paths
        if path.endswith(".safetensors")
    }
    chosen: list[dict] = []
    for item in items:
        if item.get("type") != "file":
            continue
        path = item["path"]
        folder = path.rsplit("/", 1)[0] if "/" in path else ""
        if path.startswith(("safety_checker/", "vae_encoder/", "vae_decoder/")):
            continue
        if "non_ema" in path:
            continue
        if path.endswith((".onnx", ".onnx_data", ".png", ".jpg", ".md", ".gitattributes")):
            continue
        if "/" not in path and not path.endswith(".json"):
            continue
        if path.endswith((".bin", ".pt", ".ckpt", ".msgpack")) and folder in weight_dirs:
            continue
        if path.endswith(".safetensors") and folder in fp16_dirs:
            if not path.endswith(".fp16.safetensors"):
                continue
        chosen.append(item)
    return chosen


def _curl(url: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and size and dest.stat().st_size == size:
        return
    if dest.exists() and size and dest.stat().st_size > size:
        dest.unlink()
    result = subprocess.run(
        [
            "curl.exe",
            "-L",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "-C",
            "-",
            "--output",
            str(dest),
            url,
        ],
        check=False,
    )
    if result.returncode != 0 or not dest.exists():
        raise DownloadFailed(f"Не скачался {dest.name}.")
    if size and dest.stat().st_size != size:
        raise DownloadFailed(f"Размер {dest.name} не сошёлся.")


def _download(repo: str) -> Path:
    dest = _local_dir(repo)
    dest.mkdir(parents=True, exist_ok=True)
    for item in _wanted(_tree(repo)):
        path = item["path"]
        size = int(item.get("size") or 0)
        quoted = urllib.parse.quote(path, safe="/")
        url = f"https://huggingface.co/{repo}/resolve/main/{quoted}"
        _log(f"Файл {path}.")
        _curl(url, dest / path, size)
    if not (dest / "model_index.json").exists():
        raise DownloadFailed("В модели нет model_index.json.")
    return dest


def _oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("out of memory", "cuda error", "not enough memory")
    )


def _load(spec: dict):
    import torch
    from diffusers import AutoPipelineForText2Image

    local = _download(spec["repo"])
    kwargs = {
        "torch_dtype": torch.float16,
        "local_files_only": True,
        "variant": "fp16",
    }
    if spec["name"] != "SDXL-Turbo":
        kwargs["safety_checker"] = None
        kwargs["requires_safety_checker"] = False
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(str(local), **kwargs)
    except (OSError, TypeError, ValueError) as exc:
        text = str(exc).lower()
        if "variant" in kwargs and "variant" in text:
            kwargs.pop("variant", None)
        elif "safety" in text:
            kwargs.pop("safety_checker", None)
            kwargs.pop("requires_safety_checker", None)
        else:
            raise
        pipe = AutoPipelineForText2Image.from_pretrained(str(local), **kwargs)
    vae = getattr(pipe, "vae", None)
    if vae is not None and getattr(vae, "config", None) is not None:
        if hasattr(vae.config, "force_upcast"):
            vae.config.force_upcast = False
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    try:
        pipe.to("cuda")
    except Exception as exc:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if _oom(exc):
            raise ImageTooBig(spec["name"]) from exc
        raise
    return pipe


def _release(pipe) -> None:
    import torch

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _failed_path() -> Path:
    return models_dir() / "image-failed.json"


def _failed_repos() -> set[str]:
    path = _failed_path()
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data)


def _remember_failure(repo: str) -> None:
    names = _failed_repos()
    names.add(repo)
    _failed_path().write_text(
        json.dumps(sorted(names), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _clear_selected() -> None:
    _selected_path().unlink(missing_ok=True)


def _forget(info: dict) -> None:
    global _pipe, _loaded
    pipe = _pipe
    _pipe = None
    _loaded = None
    if pipe is not None:
        _release(pipe)
    _drop_repo(info["repo"])
    _clear_selected()


_JUGGERNAUT_REPO = "off-grid-ai/juggernaut-xl-v9-GGUF"
_JUGGERNAUT_GGUF = 2965023776


def _juggernaut_dir() -> Path:
    return models_dir() / "image-models" / "juggernaut-xl-v9"


def _juggernaut_ready() -> bool:
    folder = _juggernaut_dir()
    needed = (
        ("juggernaut-xl-v9-Q4_K.gguf", _JUGGERNAUT_GGUF),
        ("text_encoder/model.fp16.safetensors", 246144152),
        ("text_encoder_2/model.fp16.safetensors", 1389382176),
        ("vae/diffusion_pytorch_model.safetensors", 334643238),
        ("unet/config.json", 0),
    )
    for name, size in needed:
        path = folder / name
        if not path.exists():
            return False
        if size and path.stat().st_size != size:
            return False
    return True


def _drop_juggernaut() -> None:
    shutil.rmtree(_juggernaut_dir(), ignore_errors=True)
    shutil.rmtree(Path(r"D:\Nocturne\tmp\gguf-parts"), ignore_errors=True)


def _materialize_norm_weights(module) -> None:
    """Нормы в GGUF хранятся упакованными. Свёртка сама их не раскрывает, а весят они доли мегабайта."""
    import torch
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor

    for child in module.modules():
        if not isinstance(child, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
            continue
        for field in ("weight", "bias"):
            value = getattr(child, field, None)
            if not isinstance(value, GGUFParameter):
                continue
            plain = dequantize_gguf_tensor(value).to(dtype=torch.float16)
            setattr(child, field, torch.nn.Parameter(plain, requires_grad=False))


def _load_juggernaut():
    import torch
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        GGUFQuantizationConfig,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    folder = _juggernaut_dir()
    unet = UNet2DConditionModel.from_single_file(
        str(folder / "juggernaut-xl-v9-Q4_K.gguf"),
        config=str(folder / "unet"),
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float16),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    text_encoder = CLIPTextModel.from_pretrained(
        str(folder / "text_encoder"),
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        str(folder / "text_encoder_2"),
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    vae = AutoencoderKL.from_pretrained(
        str(folder / "vae"),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    if hasattr(vae.config, "force_upcast"):
        vae.config.force_upcast = False
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        tokenizer=CLIPTokenizer.from_pretrained(str(folder / "tokenizer"), local_files_only=True),
        tokenizer_2=CLIPTokenizer.from_pretrained(str(folder / "tokenizer_2"), local_files_only=True),
        unet=unet,
        scheduler=DPMSolverMultistepScheduler.from_pretrained(
            str(folder / "scheduler"),
            local_files_only=True,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        ),
    )
    _materialize_norm_weights(pipe.unet)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.to("cuda")
    except Exception as exc:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if _oom(exc):
            raise ImageTooBig("Juggernaut-XL") from exc
        raise
    return pipe


def _juggernaut_info() -> dict:
    return {
        "name": "Juggernaut-XL Q4",
        "repo": _JUGGERNAUT_REPO,
        "steps": 28,
        "guidance": 5.0,
        "size": 1024,
    }


def ensure_image(skip: set[str] | None = None):
    global _pipe, _loaded
    skipped = skip if skip is not None else set()
    skipped.update(_failed_repos())
    if _pipe is not None and _loaded is not None and _loaded["repo"] not in skipped:
        return _loaded
    if _pipe is not None and _loaded is not None:
        _forget(_loaded)

    if _JUGGERNAUT_REPO not in skipped and _juggernaut_ready():
        try:
            _pipe = _load_juggernaut()
        except ImageTooBig:
            _log("Juggernaut-XL не влезла, файлы удалены.")
            _drop_juggernaut()
            _remember_failure(_JUGGERNAUT_REPO)
            _pipe = None
            _loaded = None
            raise
        except Exception:
            _pipe = None
            _loaded = None
            raise
        info = _juggernaut_info()
        _write_selected(info)
        _loaded = info
        return info

    chosen = _read_selected()
    if chosen is not None and chosen.get("repo") in skipped:
        _drop_repo(chosen["repo"])
        _clear_selected()
        chosen = None
    last_error: Exception | None = None
    if chosen is not None:
        try:
            _pipe = _load(chosen)
            _loaded = chosen
            return chosen
        except ImageTooBig as exc:
            _log(f"{chosen['name']} не загрузилась, файлы удалены.")
            skipped.add(chosen["repo"])
            _remember_failure(chosen["repo"])
            _forget(chosen)
            last_error = exc
        except DownloadFailed:
            raise
        except Exception as exc:
            _log(f"{chosen['name']} не загрузилась, файлы удалены.")
            skipped.add(chosen["repo"])
            _forget(chosen)
            last_error = exc

    free = free_vram_mib()
    _log(f"Свободно видеопамяти: {free} МиБ.")
    failed = skipped
    for spec in LADDER:
        if spec["repo"] in failed:
            continue
        if free < spec["min_free_mib"]:
            _log(f"{spec['name']} не качаю: свободно {free} МиБ.")
            continue
        _log(f"Беру {spec['name']}.")
        try:
            _pipe = _load(spec)
        except ImageTooBig as exc:
            _log(f"{spec['name']} не влезла, файлы удалены.")
            _remember_failure(spec["repo"])
            _drop_repo(spec["repo"])
            failed.add(spec["repo"])
            _pipe = None
            last_error = exc
            free = free_vram_mib()
            continue
        except DownloadFailed:
            raise
        except Exception as exc:
            _drop_repo(spec["repo"])
            failed.add(spec["repo"])
            _pipe = None
            last_error = exc
            continue
        info = {
            "name": spec["name"],
            "repo": spec["repo"],
            "steps": spec["steps"],
            "guidance": spec["guidance"],
            "size": spec["size"],
        }
        _write_selected(info)
        _loaded = info
        return info

    if last_error is not None:
        raise RuntimeError("Локальная модель фото не загрузилась.") from last_error
    raise RuntimeError("Ни одна модель фото не влезает в свободную видеопамять.")


# Сюжет переводит уже лежащая текстовая модель. Список предметов здесь не хранится.
_TRANSLATE_SYSTEM = (
    "Переведи просьбу нарисовать в одну короткую английскую фразу. "
    "Сохрани каждый названный предмет, цвет и место. "
    "Не добавляй предметов, которых нет в просьбе. "
    "Ответь только этой фразой."
)
_SD15_GUIDANCE = 12.0
_NEGATIVE = "blurry, watermark, text, logo, deformed"


def _free_photo_vram() -> None:
    global _pipe, _loaded
    pipe = _pipe
    _pipe = None
    _loaded = None
    if pipe is not None:
        _release(pipe)


def _clean_translation(text: str) -> str:
    line = ""
    for raw in text.splitlines():
        raw = raw.strip()
        folded = raw.lower()
        if (
            not raw
            or raw.startswith("llama_")
            or raw.startswith("ggml_")
            or "n_ctx" in folded
            or "gpuunused" in folded
            or "не заняла видеокарту" in folded
        ):
            continue
        line = raw.strip('"').strip("'").strip("«»").strip()
    if not line or "не знает" in line.lower():
        raise RuntimeError("Перевод сюжета не вышел.")
    if any("а" <= ch <= "я" for ch in line.lower().replace("ё", "е")):
        raise RuntimeError("Перевод сюжета не вышел.")
    if len(line) > 240:
        line = line[:240].rsplit(" ", 1)[0]
    line = line.rstrip(".")
    if "photorealistic" not in line.lower():
        line += ", photorealistic photograph"
    if "wide view" not in line.lower():
        line += ", wide view, surroundings visible"
    return line


def _translate_goal(goal: str) -> str:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NOCTURNE_PHOTO_TRANSLATE"] = "1"
    env["NOCTURNE_PHOTO_GOAL"] = goal
    env["NOCTURNE_SOFT_GPU"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "nocturne.image_local"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    try:
        return _clean_translation(result.stdout)
    except RuntimeError:
        raise RuntimeError("Перевод сюжета не вышел.") from None


def _english_prompt(goal: str) -> str:
    folded = goal.lower().replace("ё", "е")
    if not any("а" <= ch <= "я" for ch in folded):
        text = " ".join(goal.split())
        if text and "photorealistic" not in text.lower():
            text = text.rstrip(".") + ", photorealistic photograph"
        return text or "a photorealistic photograph"
    return _translate_goal(goal)


def _negative_prompt() -> str:
    return _NEGATIVE


def _save(image) -> Path:
    folder = PROJECT_ROOT / "data" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.png"
    image.save(path)
    return path


def local_photo(goal: str) -> tuple[str, str, str]:
    _free_photo_vram()
    prompt = _english_prompt(goal)
    negative = _negative_prompt()
    skipped: set[str] = set()
    while True:
        info = ensure_image(skip=skipped)
        if _pipe is None:
            raise RuntimeError("Локальная модель фото не загрузилась.")
        guidance = float(info["guidance"])
        if info.get("repo") == "sd-legacy/stable-diffusion-v1-5":
            guidance = max(guidance, _SD15_GUIDANCE)
        if info.get("name") == "Juggernaut-XL Q4":
            negative = "cartoon, illustration, painting, anime, 3d render, " + negative
        _log(f"Промпт: {prompt}")
        _log(f"Негатив: {negative}")
        _log(f"Сила: {guidance}")
        sizes = [int(info["size"])]
        if info.get("name") == "Juggernaut-XL Q4" and sizes[0] > 768:
            sizes.append(768)
        result = None
        drawn = sizes[0]
        try:
            for drawn in sizes:
                try:
                    result = _pipe(
                        prompt=prompt,
                        negative_prompt=negative,
                        num_inference_steps=int(info["steps"]),
                        guidance_scale=guidance,
                        height=drawn,
                        width=drawn,
                    )
                    break
                except Exception as exc:
                    if not _oom(exc) or drawn == sizes[-1]:
                        raise
                    del exc
                    gc.collect()
                    _log("Большой кадр не влез, беру 768.")
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception as exc:
            oom = _oom(exc)
            if not oom:
                raise
            del exc
            gc.collect()
            if info.get("name") == "Juggernaut-XL Q4":
                _log("Juggernaut-XL не влезла на шаге рисунка, файлы удалены.")
                _drop_juggernaut()
                _free_photo_vram()
                _remember_failure(_JUGGERNAUT_REPO)
                _clear_selected()
                raise RuntimeError("Juggernaut-XL не влезла в 8 ГБ, файлы удалены.")
            _log(f"{info['name']} не влезла на шаге рисунка, файлы удалены.")
            skipped.add(info["repo"])
            _remember_failure(info["repo"])
            _forget(info)
            continue
        path = _save(result.images[0])
        if path.stat().st_size < 10 * 1024:
            path.unlink(missing_ok=True)
            raise RuntimeError("Изображение вышло пустым и не сохранено.")
        return "Изображение записано.", info["name"], str(path)


def _translate_main() -> int:
    goal = os.environ.get("NOCTURNE_PHOTO_GOAL", "").strip()
    if not goal:
        print("Пустая цель.", file=sys.stderr)
        return 1
    from nocturne.local_model import complete_once

    try:
        print(complete_once(_TRANSLATE_SYSTEM, goal, max_tokens=64))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if os.environ.get("NOCTURNE_PHOTO_TRANSLATE") == "1":
        raise SystemExit(_translate_main())
