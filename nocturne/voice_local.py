"""Локальная речь. Один готовый русский голос, без чужого образца."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

from nocturne.config import PROJECT_ROOT, models_dir

# Готовый голос Piper, не образец человека. Если файл не загрузится, он удаляется.
_VOICE = {
    "name": "Piper ru_RU-irina-medium",
    "onnx": "ru_RU-irina-medium.onnx",
    "onnx_bytes": 63221984,
    "config_bytes": 6142,
    "onnx_url": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx"
    ),
    "config_url": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json"
    ),
}

_MIN_BYTES = 8 * 1024
_voice = None


class VoiceFailed(Exception):
    """Голос не заговорил. Его файлы нужно удалить."""


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _dir() -> Path:
    return models_dir() / "tts"


def _selected_path() -> Path:
    return models_dir() / "tts.json"


def _spoken(goal: str) -> str:
    text = goal.strip()
    if ":" in text:
        tail = text.split(":", 1)[1].strip()
        if tail:
            return tail
    return text


def _curl(url: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return
    if dest.exists():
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
        raise VoiceFailed(f"Не скачался {dest.name}.")


def _drop() -> None:
    folder = _dir()
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    _selected_path().unlink(missing_ok=True)


def _ensure_files() -> tuple[Path, Path]:
    folder = _dir()
    folder.mkdir(parents=True, exist_ok=True)
    onnx = folder / _VOICE["onnx"]
    config = folder / f"{_VOICE['onnx']}.json"
    _curl(_VOICE["onnx_url"], onnx, int(_VOICE["onnx_bytes"]))
    _curl(_VOICE["config_url"], config, int(_VOICE["config_bytes"]))
    return onnx, config


def _load():
    global _voice
    if _voice is not None:
        return _voice
    onnx, config = _ensure_files()
    from piper_tts import PiperVoice

    try:
        _voice = PiperVoice.load(
            onnx,
            config_path=config,
            use_cuda=False,
            download_dir=str(_dir()),
        )
    except Exception as exc:
        _voice = None
        _drop()
        raise VoiceFailed("Голос не загрузился.") from exc
    info = {"name": _VOICE["name"], "file": _VOICE["onnx"]}
    _selected_path().write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return _voice


def _save(voice, text: str) -> Path:
    folder = PROJECT_ROOT / "data" / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.wav"
    with wave.open(str(path), "wb") as handle:
        voice.synthesize_wav(text, handle)
    return path


def local_voice(goal: str) -> tuple[str, str, str]:
    text = _spoken(goal)
    if not text:
        raise ValueError("Нечего произносить.")
    voice = _load()
    path = _save(voice, text)
    if path.stat().st_size < _MIN_BYTES:
        path.unlink(missing_ok=True)
        raise RuntimeError("Речь вышла пустой и не сохранена.")
    return "Речь записана.", _VOICE["name"], str(path)
