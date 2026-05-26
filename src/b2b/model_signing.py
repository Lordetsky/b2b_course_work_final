from __future__ import annotations

import hashlib
import hmac
import logging
from pathlib import Path
from typing import Any

import joblib

from .settings import get_settings

logger = logging.getLogger(__name__)

_MODEL_HMAC_KEY_ENV = "B2B_MODEL_HMAC_KEY"
_REQUIRE_SIG_ENV = "B2B_REQUIRE_MODEL_SIGNATURES"
_SIG_SUFFIX = ".sig"

_warned_missing_key = False


def _signing_key() -> bytes | None:
    raw = get_settings().model_hmac_key
    return raw.encode("utf-8") if raw else None


def _strict_mode() -> bool:
    return get_settings().require_model_signatures


def _sig_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + _SIG_SUFFIX)


def _digest(path: Path, key: bytes) -> str:
    mac = hmac.new(key, digestmod=hashlib.sha256)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024), b""):
            mac.update(chunk)
    return mac.hexdigest()


class ModelSignatureError(RuntimeError):
    """Raised when a signed artifact fails verification."""


def signed_dump(value: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(value, path)
    key = _signing_key()
    if key is None:
        global _warned_missing_key
        if not _warned_missing_key:
            logger.warning(
                "%s is not set; writing %s without HMAC signature. "
                "Set %s to enable artifact integrity checks.",
                _MODEL_HMAC_KEY_ENV,
                path,
                _MODEL_HMAC_KEY_ENV,
            )
            _warned_missing_key = True
        return path
    _sig_path(path).write_text(_digest(path, key) + "\n", encoding="utf-8")
    return path


def signed_load(path: Path) -> Any:
    path = Path(path)
    key = _signing_key()
    sig_file = _sig_path(path)

    if key is None:
        global _warned_missing_key
        if not _warned_missing_key:
            logger.warning(
                "%s is not set; loading %s without HMAC verification. "
                "This allows RCE if the file was tampered with — set the env var in production.",
                _MODEL_HMAC_KEY_ENV,
                path,
            )
            _warned_missing_key = True
        return joblib.load(path)

    if not sig_file.exists():
        if _strict_mode():
            raise ModelSignatureError(
                f"Missing HMAC signature for {path}; refusing to load (strict mode)."
            )
        logger.warning(
            "No HMAC signature for %s; loading anyway (lenient mode). "
            "Re-sign artifacts via signed_dump() or set %s=true to enforce.",
            path,
            _REQUIRE_SIG_ENV,
        )
        return joblib.load(path)

    expected = sig_file.read_text(encoding="utf-8").strip()
    actual = _digest(path, key)
    if not hmac.compare_digest(expected, actual):
        raise ModelSignatureError(
            f"HMAC signature mismatch for {path}; refusing to load (possible tampering)."
        )
    return joblib.load(path)
