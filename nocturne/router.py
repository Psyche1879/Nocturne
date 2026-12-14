"""Метка цели по словам. Модели не вызываются, веса не скачиваются."""

from __future__ import annotations

import re

LABELS = ("text", "code", "photo", "voice", "music", "video", "other")

# При равном счёте побеждает более ранняя метка. Текст — последний.
_PRIORITY = ("code", "photo", "voice", "music", "video", "text")

_STEMS: dict[str, tuple[str, ...]] = {
    "photo": (
        "фото",
        "картин",
        "изображен",
        "снимок",
        "снимк",
        "съемк",
        "портрет",
        "рисунк",
        "нарис",
        "рисуй",
        "рисова",
        "изобрази",
        "наброс",
        "живопис",
        "draw",
        "paint",
        "sketch",
        "image",
        "photo",
        "picture",
    ),
    "voice": (
        "голос",
        "озвуч",
        "диктор",
        "speech",
        "voice",
        "tts",
        "произнес",
        "проговори",
        "зачитай",
        "вслух",
        "деклам",
        "аудио",
    ),
    "music": (
        "музык",
        "песн",
        "песен",
        "мелод",
        "аккорд",
        "music",
        "song",
        "melody",
        "трек",
        "сыгра",
        "напой",
        "спой",
    ),
    "video": (
        "видео",
        "ролик",
        "клип",
        "монтаж",
        "video",
        "анимац",
        "анимир",
        "смонтир",
        "оживи",
    ),
    "code": (
        "код",
        "програм",
        "скрипт",
        "функц",
        "рефактор",
        "python",
        "javascript",
        "алгоритм",
        "debug",
        "баг",
        "репозитор",
        "sql",
        "компил",
    ),
    "text": (
        "текст",
        "письм",
        "перевод",
        "статья",
        "статью",
        "статьи",
        "замет",
        "рассказ",
        "черновик",
        "draft",
        "translate",
        "essay",
        "напиш",
        "write",
        "абзац",
    ),
}

# Короткие основы: только формы слова, не чужие длинные токены.
_EXACT: dict[str, frozenset[str]] = {
    "код": frozenset({"код", "кода", "коде", "коду", "кодом", "коды", "кодов"}),
    "баг": frozenset({"баг", "бага", "баге", "багу", "багом", "баги", "багов"}),
    "sql": frozenset({"sql"}),
    "tts": frozenset({"tts"}),
    "трек": frozenset({"трек", "трека", "треке", "треку", "треком", "треки", "треков"}),
    "спой": frozenset({"спой", "спойте", "споем", "споём"}),
}

_TOKEN = re.compile(r"[0-9a-zа-я+#]+", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    folded = text.lower().replace("ё", "е")
    return _TOKEN.findall(folded)


def _hit(token: str, stem: str) -> bool:
    allowed = _EXACT.get(stem)
    if allowed is not None:
        return token in allowed
    return token == stem or token.startswith(stem)


def classify(goal: str) -> str:
    tokens = _tokens(goal)
    # Слово «видео» — это ролик, даже если рядом «нарисуй» или «рисованный».
    if any(_hit(token, "видео") or _hit(token, "video") for token in tokens):
        return "video"
    scores = {label: 0 for label in _PRIORITY}
    for label, stems in _STEMS.items():
        matched = False
        for token in tokens:
            if any(_hit(token, stem) for stem in stems):
                matched = True
                break
        if matched:
            scores[label] = 1
    best = max(scores.values())
    if best <= 0:
        return "other"
    for label in _PRIORITY:
        if scores[label] == best:
            return label
    return "other"
