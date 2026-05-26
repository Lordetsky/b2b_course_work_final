from __future__ import annotations

import contextvars
import json
import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .settings import get_settings

_log_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "b2b_log_context", default={}
)

_RESERVED_RECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
    }
)


class JSONFormatter(logging.Formatter):
    def __init__(self, *, service: str, env: str) -> None:
        super().__init__()
        self._service = service
        self._env = env

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "service": self._service,
            "env": self._env,
            "msg": record.getMessage(),
        }
        for key, value in _log_context.get().items():
            if key not in payload:
                payload[key] = value
        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_ATTRS or key.startswith("_"):
                continue
            payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def bind_context(**fields: Any) -> contextvars.Token:
    current = dict(_log_context.get())
    current.update({k: v for k, v in fields.items() if v is not None})
    return _log_context.set(current)


def reset_context(token: contextvars.Token) -> None:
    _log_context.reset(token)


def get_context() -> Mapping[str, Any]:
    return dict(_log_context.get())


_configured = False


def configure_logging(
    *,
    service: str,
    level: int = logging.INFO,
    log_dir: Path | None = None,
    log_filename: str = "app.log",
) -> None:
    global _configured
    if _configured:
        return

    settings = get_settings()
    formatter = JSONFormatter(service=service, env=settings.env)

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    target_dir = log_dir or settings.project_root / "logs"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            target_dir / log_filename,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError as exc:  # filesystem read-only / permission denied → still log to stdout
        root.warning("Could not enable file logging in %s: %s", target_dir, exc)

    for noisy in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(noisy)
        logger.handlers.clear()
        logger.propagate = True

    _configured = True
