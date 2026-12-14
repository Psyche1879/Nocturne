"""Подключение к SQLite. Файл создаётся при первой записи."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from nocturne.config import db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('note', 'fact')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT NOT NULL,
    label TEXT NOT NULL CHECK (
        label IN ('text', 'code', 'photo', 'voice', 'music', 'video', 'other')
    ),
    created_at TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT '',
    reply TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    image_path TEXT NOT NULL DEFAULT '',
    audio_path TEXT NOT NULL DEFAULT '',
    video_path TEXT NOT NULL DEFAULT ''
);
"""


def _ensure_task_columns(conn: sqlite3.Connection) -> None:
    names = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "backend" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN backend TEXT NOT NULL DEFAULT ''")
    if "reply" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN reply TEXT NOT NULL DEFAULT ''")
    if "model" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN model TEXT NOT NULL DEFAULT ''")
    if "image_path" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN image_path TEXT NOT NULL DEFAULT ''")
    if "audio_path" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN audio_path TEXT NOT NULL DEFAULT ''")
    if "video_path" not in names:
        conn.execute("ALTER TABLE tasks ADD COLUMN video_path TEXT NOT NULL DEFAULT ''")


@contextmanager
def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        _ensure_task_columns(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()
