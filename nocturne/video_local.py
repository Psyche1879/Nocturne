"""Короткий локальный ролик. Одна текстовая модель видео, без базы SD 1.5.

Чужое лицо не подменяется: на вход идёт только текст.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from nocturne.config import PROJECT_ROOT, models_dir

os.environ["HF_HOME"] = str(models_dir() / "hf-home")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DIFFUSERS_VERBOSITY"] = "error"

# ModelScope 1.7B, fp16. Это отдельная модель ролика, не замена Juggernaut.
_NAME = "ModelScope T2V"
_DIR_NAME = "damo-vilab--text-to-video-ms-1.7b"
_STEPS = 25
_GUIDANCE = 9.0
_SIZE = 256
_FRAMES = 16
_FPS = 8
_MIN_BYTES = 20 * 1024
_WEIGHTS = {
    "unet/diffusion_pytorch_model.fp16.safetensors": 2822650226,
    "text_encoder/model.fp16.safetensors": 680821102,
    "vae/diffusion_pytorch_model.fp16.safetensors": 167335350,
}
_LEGACY = "animatediff_lightning_4step_diffusers.safetensors"
_TRANSLATE_SYSTEM = (
    "Переведи просьбу снять короткое видео в одну короткую английскую фразу. "
    "Сохрани каждый названный предмет, цвет и место. "
    "Не добавляй предметов, которых нет в просьбе. "
    "Ответь только этой фразой."
)


class VideoFailed(Exception):
    """Модель ролика не загрузилась. Её файлы нужно удалить."""


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _model_dir() -> Path:
    return models_dir() / "video-models" / _DIR_NAME


def _selected_path() -> Path:
    return models_dir() / "video.json"


def _ready() -> bool:
    folder = _model_dir()
    if not (folder / "model_index.json").exists():
        return False
    for name, size in _WEIGHTS.items():
        path = folder / name
        if not path.exists() or path.stat().st_size != size:
            return False
    return True


def _drop() -> None:
    shutil.rmtree(_model_dir(), ignore_errors=True)
    _selected_path().unlink(missing_ok=True)


def _forget_legacy() -> None:
    path = models_dir() / "video-models" / _LEGACY
    path.unlink(missing_ok=True)


def _vram_line() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return f"VRAM: {free // (1024 * 1024)} MiB free of {total // (1024 * 1024)}"
    except Exception:
        pass
    return "VRAM: unavailable"


def _oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        token in text
        for token in ("out of memory", "cuda error", "not enough memory", "outofmemory")
    )


def _log_noise(raw: str) -> bool:
    folded = raw.lower()
    return (
        raw.startswith("llama_")
        or raw.startswith("ggml_")
        or "n_ctx" in folded
        or "gpuunused" in folded
        or "не заняла видеокарту" in folded
    )


def _clean_translation(text: str) -> str:
    line = ""
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or _log_noise(raw):
            continue
        line = raw.strip('"').strip("'").strip("«»").strip()
    if not line or "не знает" in line.lower():
        raise RuntimeError("Перевод сюжета не вышел.")
    if any("а" <= ch <= "я" for ch in line.lower().replace("ё", "е")):
        raise RuntimeError("Перевод сюжета не вышел.")
    if len(line) > 240:
        line = line[:240].rsplit(" ", 1)[0]
    return line.rstrip(".")


def _free_held_vram() -> None:
    """Окно могло держать фото или текст. Ролику нужна свободная карта."""
    try:
        from nocturne.image_local import _free_photo_vram

        _free_photo_vram()
    except Exception:
        pass
    try:
        from nocturne.local_model import _release_global

        _release_global()
    except Exception:
        pass


def _translate_goal(goal: str) -> str:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NOCTURNE_VIDEO_TRANSLATE"] = "1"
    env["NOCTURNE_VIDEO_GOAL"] = goal
    env["NOCTURNE_SOFT_GPU"] = "1"
    env.pop("NOCTURNE_VIDEO_OUT", None)
    result = subprocess.run(
        [sys.executable, "-m", "nocturne.video_local"],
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
        return " ".join(goal.split()) or "a short video"
    return _translate_goal(goal)


def _as_frames(video):
    from PIL import Image
    import numpy as np

    frames = video[0] if isinstance(video, (list, tuple)) else video
    if isinstance(frames, np.ndarray):
        array = frames
        if array.ndim == 5:
            array = array[0]
        images = []
        for frame in array:
            if frame.ndim == 3 and frame.shape[0] in (1, 3):
                frame = np.transpose(frame, (1, 2, 0))
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 1)
                if frame.max() <= 1:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)
            images.append(Image.fromarray(frame))
        return images
    return list(frames)


def _load_pipe():
    import torch
    from diffusers import TextToVideoSDPipeline

    local = _model_dir()
    if not _ready():
        raise VideoFailed("Нет локальных весов ролика.")
    pipe = TextToVideoSDPipeline.from_pretrained(
        str(local),
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    vae = getattr(pipe, "vae", None)
    if vae is not None and getattr(vae, "config", None) is not None:
        if hasattr(vae.config, "force_upcast"):
            vae.config.force_upcast = False
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    return pipe


def _write_mp4(frames, path: Path, fps: int) -> None:
    import imageio.v2 as imageio
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(frame.convert("RGB")) for frame in frames]
    imageio.mimsave(
        path,
        arrays,
        fps=fps,
        format="FFMPEG",
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
        quality=8,
    )
    if not path.exists() or path.stat().st_size < _MIN_BYTES:
        path.unlink(missing_ok=True)
        raise RuntimeError("Клип вышел пустым и не сохранён.")
    with path.open("rb") as handle:
        head = handle.read(16)
    if b"ftyp" not in head:
        path.unlink(missing_ok=True)
        raise RuntimeError("Клип не открывается как mp4.")
    reader = imageio.get_reader(path, format="FFMPEG")
    try:
        count = 0
        for _ in reader:
            count += 1
            if count >= 2:
                break
    finally:
        reader.close()
    if count < 2:
        path.unlink(missing_ok=True)
        raise RuntimeError("Клип не читается обратно.")


def _render_to(path: Path, prompt: str, frames: int, size: int, fps: int) -> None:
    import torch

    if not torch.cuda.is_available():
        raise VideoFailed("Видеокарта не видна, ролик не собран.")
    try:
        pipe = _load_pipe()
    except VideoFailed:
        raise
    except Exception as exc:
        if _oom(exc):
            _log(_vram_line())
            raise SystemExit(5) from exc
        _log(f"{type(exc).__name__}: {exc}"[:400])
        _log(_vram_line())
        raise SystemExit(4) from exc
    try:
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt="blurry, watermark, text, logo, deformed",
                num_frames=frames,
                num_inference_steps=_STEPS,
                guidance_scale=_GUIDANCE,
                height=size,
                width=size,
                output_type="pil",
            )
        clip = _as_frames(result.frames)
    except Exception as exc:
        if _oom(exc):
            _log(_vram_line())
            raise SystemExit(3) from exc
        raise
    if len(clip) < 2:
        raise RuntimeError("Клип вышел из одного кадра.")
    _write_mp4(clip, path, fps)
    _selected_path().write_text(
        '{"name": "ModelScope T2V"}\n',
        encoding="utf-8",
    )


def _worker() -> int:
    out = os.environ.get("NOCTURNE_VIDEO_OUT", "").strip()
    if not out:
        print("Ролик собирается через goal.", file=sys.stderr)
        return 1
    path = Path(out)
    prompt = os.environ.get("NOCTURNE_VIDEO_PROMPT", "").strip()
    frames = int(os.environ.get("NOCTURNE_VIDEO_FRAMES", str(_FRAMES)))
    size = int(os.environ.get("NOCTURNE_VIDEO_SIZE", str(_SIZE)))
    fps = int(os.environ.get("NOCTURNE_VIDEO_FPS", str(_FPS)))
    try:
        _render_to(path, prompt, frames, size, fps)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1
    except VideoFailed as exc:
        _log(str(exc))
        _log(_vram_line())
        return 4
    except Exception as exc:
        _log(f"{type(exc).__name__}: {exc}")
        _log(_vram_line())
        return 1
    print(path)
    return 0


def _run_attempt(path: Path, prompt: str, frames: int, fps: int) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["NOCTURNE_VIDEO_OUT"] = str(path)
    env["NOCTURNE_VIDEO_PROMPT"] = prompt
    env["NOCTURNE_VIDEO_FRAMES"] = str(frames)
    env["NOCTURNE_VIDEO_SIZE"] = str(_SIZE)
    env["NOCTURNE_VIDEO_FPS"] = str(fps)
    env.pop("NOCTURNE_VIDEO_TRANSLATE", None)
    _log(f"Собираю клип: {frames} кадров, {_SIZE}, {fps} к/с.")
    _log(f"Промпт: {prompt}")
    result = subprocess.run(
        [sys.executable, "-m", "nocturne.video_local"],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    vram = ""
    if result.stderr:
        tail = result.stderr.strip().splitlines()[-8:]
        for line in tail:
            _log(line)
            if line.startswith("VRAM:"):
                vram = line
    if not vram:
        vram = "VRAM: unavailable"
    return result.returncode, vram


def local_video(goal: str) -> tuple[str, str, str]:
    _free_held_vram()
    prompt = _english_prompt(goal)
    folder = PROJECT_ROOT / "data" / "video"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.mp4"
    code, vram = _run_attempt(path, prompt, _FRAMES, _FPS)
    if code == 0 and path.exists() and path.stat().st_size >= _MIN_BYTES:
        _forget_legacy()
        return "Клип записан.", _NAME, str(path)
    path.unlink(missing_ok=True)
    if code in (3, 5):
        _drop()
        raise VideoFailed(
            f"Модель ролика не влезла в видеопамять, файлы удалены. Клип не записан. {vram}"
        )
    if code == 4:
        raise VideoFailed(f"Модель ролика не загрузилась. Клип не записан. {vram}")
    raise RuntimeError(f"Клип не собрался. Файл не записан. {vram}")


def _translate_main() -> int:
    goal = os.environ.get("NOCTURNE_VIDEO_GOAL", "").strip()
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
    if os.environ.get("NOCTURNE_VIDEO_TRANSLATE") == "1":
        raise SystemExit(_translate_main())
    raise SystemExit(_worker())
