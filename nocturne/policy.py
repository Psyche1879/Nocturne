"""Куда отдать цель: локальная модель, облако или отказ."""

from __future__ import annotations

ANSWERABLE = ("text", "code", "other")
MEDIA = ("photo", "voice", "music", "video")

# Явные признаки тяжёлой цели. Обычная длина сюда не попадает.
_HARD_MARKERS = (
    "сложно",
    "облако",
    "облачн",
    "cloud",
    "по шагам",
    "пошаг",
    "multi-step",
    "multistep",
    "многошаг",
    "рассужд",
    "chain of thought",
    "chain-of-thought",
    "большой проект",
    "крупн",
)

# Длинная формулировка — уже не короткая локальная задача.
_HARD_CHARS = 1800


def is_hard(goal: str) -> bool:
    folded = goal.lower().replace("ё", "е")
    if len(goal) >= _HARD_CHARS:
        return True
    return any(marker in folded for marker in _HARD_MARKERS)


def choose_backend(goal: str, label: str) -> str:
    if label == "photo":
        return "cloud" if is_hard(goal) else "local"
    if label == "voice":
        return "local"
    if label == "music":
        return "local"
    if label == "video":
        return "local"
    if label in MEDIA:
        return "none"
    if label not in ANSWERABLE:
        return "none"
    if is_hard(goal):
        return "cloud"
    return "local"
