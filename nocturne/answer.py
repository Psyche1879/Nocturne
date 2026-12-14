"""Ответ на цель и запись того, кто его дал."""

from __future__ import annotations

from nocturne.cloud import cloud_complete, cloud_image
from nocturne.image_local import local_photo
from nocturne.local_model import local_complete
from nocturne.policy import choose_backend
from nocturne.router import classify
from nocturne.store import add_task
from nocturne.music_local import local_music
from nocturne.video_local import local_video
from nocturne.voice_local import local_voice

_FACE = (
    "Замена лица пока не делается. "
    "Задача записана, модель не вызывалась."
)
_UNSUPPORTED = "Эта метка пока не делается. Задача записана, модель не вызывалась."


def _face_swap(text: str) -> bool:
    folded = text.lower().replace("ё", "е")
    if any(mark in folded for mark in ("deepfake", "faceswap", "face swap", "face-swap")):
        return True
    return "замен" in folded and "лиц" in folded


def answer_goal(goal: str) -> dict:
    text = goal.strip()
    if not text:
        raise ValueError("Пустая цель.")
    label = classify(text)
    model = ""
    image_path = ""
    audio_path = ""
    video_path = ""
    if _face_swap(text):
        return add_task(
            text,
            label=label,
            backend="none",
            reply=_FACE,
            model="",
        )
    backend = choose_backend(text, label)
    if label == "photo" and backend == "local":
        reply, model, image_path = local_photo(text)
    elif label == "photo" and backend == "cloud":
        reply, model, image_path = cloud_image(text)
    elif label == "voice" and backend == "local":
        reply, model, audio_path = local_voice(text)
    elif label == "music" and backend == "local":
        reply, model, audio_path = local_music(text)
    elif label == "video" and backend == "local":
        reply, model, video_path = local_video(text)
    elif backend == "local":
        reply, model = local_complete(text)
    elif backend == "cloud":
        reply, model = cloud_complete(text)
    else:
        reply = _UNSUPPORTED
    return add_task(
        text,
        label=label,
        backend=backend,
        reply=reply,
        model=model,
        image_path=image_path,
        audio_path=audio_path,
        video_path=video_path,
    )
