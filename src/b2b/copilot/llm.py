from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from ..settings import get_settings

logger = logging.getLogger(__name__)

MAX_LLM_INPUT_LENGTH = 2000


def _openai_chat_json(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> dict[str, Any] | None:
    settings = get_settings()
    api_key = settings.openai_api_key
    if not api_key:
        return None
    model = model or settings.openai_model

    if len(user_prompt) > MAX_LLM_INPUT_LENGTH:
        logger.warning("LLM input truncated from %d to %d chars", len(user_prompt), MAX_LLM_INPUT_LENGTH)
        user_prompt = user_prompt[:MAX_LLM_INPUT_LENGTH]

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("OpenAI JSON call failed: %s", exc)
        return None

    try:
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None


def _openai_chat_text(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> str | None:
    settings = get_settings()
    api_key = settings.openai_api_key
    if not api_key:
        return None
    model = model or settings.openai_model

    if len(user_prompt) > MAX_LLM_INPUT_LENGTH:
        logger.warning("LLM input truncated from %d to %d chars", len(user_prompt), MAX_LLM_INPUT_LENGTH)
        user_prompt = user_prompt[:MAX_LLM_INPUT_LENGTH]

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        KeyError,
        IndexError,
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        logger.warning("OpenAI text call failed: %s", exc)
        return None
