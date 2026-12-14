"""Командная строка Nocturne."""

from __future__ import annotations

import argparse
import sys

from nocturne import __version__
from nocturne.answer import answer_goal
from nocturne.config import db_path, models_dir, slot_status
from nocturne.store import add_memory, get_memory, list_memories, list_tasks


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def _print_memory(row: dict) -> None:
    print(f"#{row['id']}  {row['kind']}  {row['created_at']}")
    print(row["content"])


def _print_task(row: dict) -> None:
    print(f"Задача #{row['id']}")
    print(f"метка: {row['label']}")
    if row.get("backend"):
        print(f"backend: {row['backend']}")
    if row.get("model"):
        print(f"модель: {row['model']}")
    print(f"время: {row['created_at']}")
    print(f"цель: {row['goal']}")
    if row.get("image_path"):
        print(f"файл: {row['image_path']}")
    if row.get("audio_path"):
        print(f"файл: {row['audio_path']}")
    if row.get("video_path"):
        print(f"файл: {row['video_path']}")
    if row.get("reply"):
        print("ответ:")
        print(row["reply"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nocturne",
        description="Память, метка цели и ответ. Без аргументов открывается окно.",
    )
    parser.add_argument("--version", action="version", version=f"nocturne {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    memory = commands.add_parser("memory", help="Заметки и факты")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)

    add = memory_commands.add_parser("add", help="Сохранить запись")
    add.add_argument("content", nargs="+", help="Текст заметки или факта")
    add.add_argument(
        "--kind",
        choices=("note", "fact"),
        default="note",
        help="note — заметка, fact — факт",
    )

    listing = memory_commands.add_parser("list", help="Показать записи")
    listing.add_argument("--limit", type=int, default=0, help="Сколько последних записей")

    one = memory_commands.add_parser("get", help="Показать одну запись")
    one.add_argument("id", type=int)

    goal = commands.add_parser("goal", help="Принять цель, ответить и записать backend")
    goal.add_argument("text", nargs="+", help="Формулировка цели")

    tasks = commands.add_parser("tasks", help="Показать записанные задачи")
    tasks.add_argument("--limit", type=int, default=0, help="Сколько последних задач")

    commands.add_parser("config", help="Показать, заданы ли слоты окружения, без значений")
    return parser


def _cmd_memory(args: argparse.Namespace) -> int:
    if args.memory_command == "add":
        row = add_memory(" ".join(args.content), kind=args.kind)
        print("Память сохранена.")
        _print_memory(row)
        return 0
    if args.memory_command == "list":
        rows = list_memories(limit=args.limit)
        if not rows:
            print("Память пуста.")
            return 0
        for index, row in enumerate(rows):
            if index:
                print()
            _print_memory(row)
        return 0
    if args.memory_command == "get":
        try:
            row = get_memory(args.id)
        except KeyError:
            print(f"Запись #{args.id} не найдена.", file=sys.stderr)
            return 1
        _print_memory(row)
        return 0
    print("Неизвестная команда памяти.", file=sys.stderr)
    return 2


def _cmd_config() -> int:
    print(f"база: {db_path()}")
    print(f"модели: {models_dir()}")
    for name, is_set in slot_status():
        if name == "NOCTURNE_DB_PATH":
            state = "задан" if is_set else "по умолчанию"
        else:
            state = "задан" if is_set else "не задан"
        print(f"{name}: {state}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        from nocturne.desktop import run_window

        return run_window()
    parser = _build_parser()
    args = parser.parse_args(args_list)
    try:
        if args.command == "memory":
            return _cmd_memory(args)
        if args.command == "goal":
            row = answer_goal(" ".join(args.text))
            print("Задача записана.")
            _print_task(row)
            return 0
        if args.command == "tasks":
            rows = list_tasks(limit=args.limit)
            if not rows:
                print("Задач нет.")
                return 0
            for index, row in enumerate(rows):
                if index:
                    print()
                _print_task(row)
            return 0
        if args.command == "config":
            return _cmd_config()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("Неизвестная команда.", file=sys.stderr)
    return 2
