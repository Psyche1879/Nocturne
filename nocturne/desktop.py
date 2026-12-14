"""Окно Nocturne. Те же цели, что и в консоли. Веса отсюда не скачиваются."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from tkinter import scrolledtext


def _media_path(row: dict) -> str:
    for key in ("image_path", "audio_path", "video_path"):
        value = (row.get(key) or "").strip()
        if value:
            return value
    return ""


def _quiet_error(message: str) -> str:
    """В окне остаётся русская фраза. Журнал llama.cpp туда не попадает."""
    kept: list[str] = []
    for raw in message.replace("\r", "\n").splitlines():
        folded = raw.lower()
        if any(
            mark in folded
            for mark in ("llama_", "n_ctx", "ggml_", "gpuunused", "не заняла видеокарту")
        ):
            raw = raw.split("llama_")[0].split("GpuUnused")[0].split("ggml_")[0]
            raw = raw.split("n_ctx")[0]
        text = raw.strip(" .")
        if text:
            kept.append(text)
    return " ".join(kept).strip() or "Цель не выполнилась."


def _result_text(row: dict) -> str:
    parts: list[str] = []
    reply = (row.get("reply") or "").strip()
    if reply:
        parts.append(reply)
    path = _media_path(row)
    if path:
        if parts:
            parts.append("")
        parts.append(f"файл: {path}")
    return "\n".join(parts) if parts else "Ответа нет."


def run_window() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Окно не открылось: {exc}", file=sys.stderr)
        return 1

    root.title("Nocturne")
    root.minsize(520, 420)
    root.geometry("680x560")

    alive = True
    events: queue.Queue[tuple[str, object]] = queue.Queue()
    photo_ref: dict[str, tk.PhotoImage | None] = {"image": None}

    frame = tk.Frame(root, padx=16, pady=16)
    frame.pack(fill=tk.BOTH, expand=True)

    tk.Label(frame, text="Цель", anchor="w").pack(fill=tk.X)
    goal = tk.Entry(frame, font=("Segoe UI", 12))
    goal.pack(fill=tk.X, pady=(4, 10))

    button = tk.Button(frame, text="Выполнить", font=("Segoe UI", 11))
    button.pack(anchor="w")

    tk.Label(frame, text="Ответ", anchor="w").pack(fill=tk.X, pady=(14, 0))
    reply = scrolledtext.ScrolledText(
        frame,
        height=10,
        font=("Segoe UI", 11),
        wrap=tk.WORD,
        state=tk.DISABLED,
    )
    reply.pack(fill=tk.BOTH, expand=True, pady=(4, 8))

    picture = tk.Label(frame)
    picture.pack(anchor="w")

    status = tk.Label(frame, text="Окно готово.", anchor="w")
    status.pack(fill=tk.X, pady=(8, 0))

    def _set_reply(text: str) -> None:
        reply.configure(state=tk.NORMAL)
        reply.delete("1.0", tk.END)
        reply.insert(tk.END, text)
        reply.configure(state=tk.DISABLED)

    def _clear_picture() -> None:
        photo_ref["image"] = None
        picture.configure(image="")

    def _show_picture(path: str) -> None:
        _clear_picture()
        if not path.lower().endswith(".png"):
            return
        try:
            image = tk.PhotoImage(file=path)
        except tk.TclError:
            return
        width = max(image.width(), 1)
        factor = max(1, (width + 479) // 480)
        if factor > 1:
            image = image.subsample(factor, factor)
        photo_ref["image"] = image
        picture.configure(image=image)

    def _finish(kind: str, payload: object) -> None:
        if not alive:
            return
        button.configure(state=tk.NORMAL)
        goal.configure(state=tk.NORMAL)
        if kind == "ok" and isinstance(payload, dict):
            _set_reply(_result_text(payload))
            _show_picture(_media_path(payload))
            status.configure(text="Готово.")
            return
        _clear_picture()
        message = _quiet_error(str(payload))
        _set_reply(message)
        status.configure(text="Готово.")

    def _poll() -> None:
        if not alive:
            return
        try:
            kind, payload = events.get_nowait()
        except queue.Empty:
            root.after(200, _poll)
            return
        _finish(kind, payload)

    def _run() -> None:
        text = goal.get().strip()
        if not text:
            _set_reply("Пустая цель.")
            _clear_picture()
            status.configure(text="Готово.")
            return
        button.configure(state=tk.DISABLED)
        goal.configure(state=tk.DISABLED)
        status.configure(text="Считаю…")
        _set_reply("")
        _clear_picture()

        def work() -> None:
            try:
                from nocturne.answer import answer_goal

                events.put(("ok", answer_goal(text)))
            except Exception as exc:
                events.put(("err", str(exc)))

        threading.Thread(target=work, daemon=True).start()
        root.after(200, _poll)

    def _close() -> None:
        nonlocal alive
        alive = False
        root.destroy()

    button.configure(command=_run)
    goal.bind("<Return>", lambda _event: _run())
    root.protocol("WM_DELETE_WINDOW", _close)
    goal.focus_set()
    root.mainloop()
    return 0
