"""Локальная мелодия. Одна модель, без замены голоса в песне."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

from nocturne.config import PROJECT_ROOT, models_dir

os.environ["HF_HOME"] = str(models_dir() / "hf-home")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# MusicGen-small. Текст только описывает музыку, образец голоса не принимается.
_MODEL = {
    "name": "MusicGen-small",
    "repo": "facebook/musicgen-small",
    "files": (
        ("config.json", 7866),
        ("generation_config.json", 224),
        ("preprocessor_config.json", 275),
        ("special_tokens_map.json", 2201),
        ("tokenizer_config.json", 2366),
        ("tokenizer.json", 2422095),
        ("spiece.model", 791656),
        ("model.safetensors", 2364427288),
    ),
}

_MIN_BYTES = 20 * 1024
_GPU_TOKENS = 200
_CPU_TOKENS = 96
_model = None
_processor = None
_device = "cpu"
_force_cpu = False


class MusicFailed(Exception):
    """Модель не загрузилась. Её файлы нужно удалить."""


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _dir() -> Path:
    return models_dir() / "music-models" / "facebook--musicgen-small"


def _selected_path() -> Path:
    return models_dir() / "music.json"


def _prompt(goal: str) -> str:
    folded = goal.lower().replace("ё", "е")
    parts: list[str] = []
    if "коротк" in folded or "short" in folded:
        parts.append("short")
    if any(word in folded for word in ("спокойн", "тих", "calm", "soft")):
        parts.append("calm")
    if any(word in folded for word in ("пианино", "фортепиано", "piano")):
        parts.append("piano")
    if any(word in folded for word in ("мелод", "музык", "melody", "music")):
        parts.append("melody")
    if parts:
        return " ".join(parts)
    return goal.strip()


def _curl(url: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return
    if dest.exists() and dest.stat().st_size > size:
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
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size != size:
        dest.unlink(missing_ok=True)
        raise MusicFailed(f"Не скачался {dest.name}.")


def _drop() -> None:
    shutil.rmtree(_dir(), ignore_errors=True)
    _selected_path().unlink(missing_ok=True)


def _ensure_files() -> Path:
    folder = _dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in _MODEL["files"]:
        url = f"https://huggingface.co/{_MODEL['repo']}/resolve/main/{name}"
        _curl(url, folder / name, int(size))
    return folder


def _oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("out of memory", "cuda error", "not enough memory")
    )


def _load(device: str):
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    folder = _ensure_files()
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        model = MusicgenForConditionalGeneration.from_pretrained(
            str(folder),
            dtype=dtype,
            local_files_only=True,
        )
    except TypeError:
        model = MusicgenForConditionalGeneration.from_pretrained(
            str(folder),
            torch_dtype=dtype,
            local_files_only=True,
        )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
    return model, processor


def _release() -> None:
    global _model, _processor
    model = _model
    _model = None
    _processor = None
    del model
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def ensure_music():
    global _model, _processor, _device
    if _model is not None and _processor is not None:
        return _model, _processor, _device

    import torch

    device = "cpu" if _force_cpu or not torch.cuda.is_available() else "cuda"
    try:
        _model, _processor = _load(device)
    except MusicFailed:
        raise
    except Exception as exc:
        if device == "cuda" and _oom(exc):
            _log("На видеокарте не влезла, беру процессор.")
            _release()
            device = "cpu"
            try:
                _model, _processor = _load(device)
            except Exception as cpu_exc:
                _release()
                _drop()
                raise MusicFailed("Модель музыки не загрузилась, файлы удалены.") from cpu_exc
        else:
            _release()
            _drop()
            raise MusicFailed("Модель музыки не загрузилась, файлы удалены.") from exc
    _device = device
    _selected_path().write_text(
        json.dumps(
            {"name": _MODEL["name"], "repo": _MODEL["repo"], "device": device},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return _model, _processor, device


def _generate(model, processor, device: str, prompt: str):
    import torch

    tokens = _GPU_TOKENS if device == "cuda" else _CPU_TOKENS
    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        audio = model.generate(**inputs, max_new_tokens=tokens)
    return audio


def _write_wav(samples, rate: int) -> Path:
    import numpy as np

    folder = PROJECT_ROOT / "data" / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.wav"
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-4:
        raise RuntimeError("Мелодия вышла тишиной и не сохранена.")
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    if path.stat().st_size < _MIN_BYTES:
        path.unlink(missing_ok=True)
        raise RuntimeError("Мелодия вышла пустой и не сохранена.")
    return path


def local_music(goal: str) -> tuple[str, str, str]:
    global _force_cpu
    prompt = _prompt(goal)
    model, processor, device = ensure_music()
    try:
        audio = _generate(model, processor, device, prompt)
    except Exception:
        if device != "cuda":
            raise
        _log("На видеокарте не вышло, беру процессор.")
        _release()
        _force_cpu = True
        model, processor, device = ensure_music()
        audio = _generate(model, processor, device, prompt)
    rate = int(model.config.audio_encoder.sampling_rate)
    samples = audio[0, 0].detach().float().cpu().numpy()
    path = _write_wav(samples, rate)
    return "Мелодия записана.", _MODEL["name"], str(path)
