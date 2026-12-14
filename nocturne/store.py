"""Память и задачи в одном файле SQLite."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from nocturne.db import connect
from nocturne.router import LABELS

KINDS = ("note", "fact")
BACKENDS = ("local", "cloud", "none")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _as_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def add_memory(content: str, kind: str = "note") -> dict:
    text = content.strip()
    if not text:
        raise ValueError("Пустая запись.")
    if kind not in KINDS:
        raise ValueError("Тип записи: note или fact.")
    created_at = now_iso()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO memories (kind, content, created_at) VALUES (?, ?, ?)",
            (kind, text, created_at),
        )
        memory_id = cur.lastrowid
    if memory_id is None:
        raise RuntimeError("Не удалось записать память.")
    return {"id": memory_id, "kind": kind, "content": text, "created_at": created_at}


def get_memory(memory_id: int) -> dict:
    with connect() as conn:
        row = conn.execute(
            "SELECT id, kind, content, created_at FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
    if row is None:
        raise KeyError(memory_id)
    return _as_dict(row)


def list_memories(limit: int = 0) -> list[dict]:
    if limit < 0:
        raise ValueError("Предел не может быть отрицательным.")
    query = "SELECT id, kind, content, created_at FROM memories ORDER BY id ASC"
    params: tuple = ()
    if limit:
        query = (
            "SELECT id, kind, content, created_at FROM ("
            "SELECT id, kind, content, created_at FROM memories ORDER BY id DESC LIMIT ?"
            ") ORDER BY id ASC"
        )
        params = (limit,)
    with connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_as_dict(row) for row in rows]


def add_task(
    goal: str,
    *,
    label: str,
    backend: str,
    reply: str,
    model: str,
    image_path: str = "",
    audio_path: str = "",
    video_path: str = "",
) -> dict:
    text = goal.strip()
    if not text:
        raise ValueError("Пустая цель.")
    if label not in LABELS:
        raise RuntimeError(f"Неизвестная метка: {label}")
    if backend not in BACKENDS:
        raise RuntimeError(f"Неизвестный backend: {backend}")
    created_at = now_iso()
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO tasks (
                goal, label, created_at, backend, reply, model, image_path, audio_path, video_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                text,
                label,
                created_at,
                backend,
                reply,
                model,
                image_path,
                audio_path,
                video_path,
            ),
        )
        task_id = cur.lastrowid
    if task_id is None:
        raise RuntimeError("Не удалось записать задачу.")
    return {
        "id": task_id,
        "goal": text,
        "label": label,
        "created_at": created_at,
        "backend": backend,
        "reply": reply,
        "model": model,
        "image_path": image_path,
        "audio_path": audio_path,
        "video_path": video_path,
    }


def list_tasks(limit: int = 0) -> list[dict]:
    if limit < 0:
        raise ValueError("Предел не может быть отрицательным.")
    columns = "id, goal, label, created_at, backend, reply, model, image_path, audio_path, video_path"
    query = f"SELECT {columns} FROM tasks ORDER BY id ASC"
    params: tuple = ()
    if limit:
        query = (
            f"SELECT {columns} FROM ("
            f"SELECT {columns} FROM tasks ORDER BY id DESC LIMIT ?"
            ") ORDER BY id ASC"
        )
        params = (limit,)
    with connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_as_dict(row) for row in rows]
