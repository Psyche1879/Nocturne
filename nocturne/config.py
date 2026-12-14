"""Слоты настроек. Секреты читаются из окружения и в файлы не пишутся."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "nocturne.sqlite"

# Будущие ключи и адрес модели. Значения здесь не хранятся.
OPTIONAL_ENV_SLOTS = (
    "NOCTURNE_OPENAI_API_KEY",
    "NOCTURNE_ANTHROPIC_API_KEY",
    "NOCTURNE_API_BASE_URL",
)


def models_dir() -> Path:
    raw = os.environ.get("NOCTURNE_MODELS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return PROJECT_ROOT / "models"


def db_path() -> Path:
    raw = os.environ.get("NOCTURNE_DB_PATH", "").strip()
    if not raw:
        return DEFAULT_DB_PATH
    return Path(raw).expanduser()


def optional_env(name: str) -> str | None:
    """Вернуть значение слота или None, если оно пустое.

    Вызывающий код не должен печатать результат.
    """
    if name not in OPTIONAL_ENV_SLOTS:
        raise KeyError(name)
    value = os.environ.get(name, "").strip()
    return value or None


def slot_status() -> list[tuple[str, bool]]:
    """Имя слота и признак «задано», без самих значений."""
    rows = [("NOCTURNE_DB_PATH", bool(os.environ.get("NOCTURNE_DB_PATH", "").strip()))]
    rows.extend((name, optional_env(name) is not None) for name in OPTIONAL_ENV_SLOTS)
    return rows
