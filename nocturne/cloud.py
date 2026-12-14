"""Облачный чат. Ключ только из окружения и в ответ не попадает."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from nocturne.config import optional_env

CLOUD_MODEL = "gpt-4o-mini"
CLOUD_IMAGE_MODEL = "dall-e-3"
NOT_CONFIGURED = (
    "Облако не настроено. Ключ NOCTURNE_OPENAI_API_KEY не задан, ответ не собран."
)
IMAGE_NOT_CONFIGURED = (
    "Облако не настроено. Ключ NOCTURNE_OPENAI_API_KEY не задан, изображение не создано."
)
_DEFAULT_BASE = "https://api.openai.com/v1"


def _redact(text: str, secret: str) -> str:
    cleaned = text.replace(secret, "скрыто") if secret else text
    cleaned = " ".join(cleaned.split())
    return cleaned[:240]


def cloud_complete(goal: str) -> tuple[str, str]:
    key = optional_env("NOCTURNE_OPENAI_API_KEY")
    if not key:
        return NOT_CONFIGURED, ""

    base = optional_env("NOCTURNE_API_BASE_URL") or _DEFAULT_BASE
    if not base.startswith("https://") and not base.startswith("http://"):
        return "Адрес облака должен начинаться с http:// или https://.", ""

    payload = {
        "model": CLOUD_MODEL,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты Nocturne. Ответь на цель по делу, на языке формулировки. "
                    "Не выдумывай факты, которых в цели нет."
                ),
            },
            {"role": "user", "content": goal},
        ],
    }
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except OSError:
            detail = ""
        safe = _redact(detail or exc.reason.__str__(), key)
        return f"Облако ответило ошибкой {exc.code}. {safe}".strip(), ""
    except urllib.error.URLError as exc:
        reason = _redact(str(exc.reason), key)
        return f"Облако недоступно. {reason}".strip(), ""

    try:
        data = json.loads(body)
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return "Облако вернуло ответ не того вида. Текст цели не выдуман.", ""
    text = (content or "").strip()
    if not text:
        return "Облако вернуло пустой ответ.", CLOUD_MODEL
    return text, CLOUD_MODEL


def cloud_image(goal: str) -> tuple[str, str, str]:
    """Картинка из облака. Без ключа файл не создаётся."""
    key = optional_env("NOCTURNE_OPENAI_API_KEY")
    if not key:
        return IMAGE_NOT_CONFIGURED, "", ""

    base = optional_env("NOCTURNE_API_BASE_URL") or _DEFAULT_BASE
    if not base.startswith("https://") and not base.startswith("http://"):
        return "Адрес облака должен начинаться с http:// или https://.", "", ""

    payload = {
        "model": CLOUD_IMAGE_MODEL,
        "prompt": goal,
        "n": 1,
        "size": "1024x1024",
        "response_format": "b64_json",
    }
    request = urllib.request.Request(
        base.rstrip("/") + "/images/generations",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except OSError:
            detail = ""
        safe = _redact(detail or str(exc.reason), key)
        return f"Облако ответило ошибкой {exc.code}. {safe}".strip(), "", ""
    except urllib.error.URLError as exc:
        reason = _redact(str(exc.reason), key)
        return f"Облако недоступно. {reason}".strip(), "", ""

    try:
        data = json.loads(body)
        encoded = data["data"][0]["b64_json"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return "Облако не вернуло изображение. Файл не создан.", "", ""

    import base64
    from datetime import datetime

    from nocturne.config import PROJECT_ROOT

    raw = base64.b64decode(encoded)
    if len(raw) < 10 * 1024:
        return "Облако вернуло пустое изображение. Файл не создан.", "", ""
    folder = PROJECT_ROOT / "data" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.png"
    path.write_bytes(raw)
    return "Изображение записано.", CLOUD_IMAGE_MODEL, str(path)
