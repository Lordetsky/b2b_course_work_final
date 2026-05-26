from __future__ import annotations

import secrets
import tempfile
from pathlib import Path
from typing import Protocol

MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}
)


class UploadValidationError(ValueError):
    pass


class _UploadedFileLike(Protocol):
    name: str

    def getvalue(self) -> bytes: ...


def validate_upload(
    filename: str | None,
    size_bytes: int,
    *,
    allowed_extensions: frozenset[str] = ALLOWED_UPLOAD_EXTENSIONS,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise UploadValidationError(
            f"Неподдерживаемый формат файла: {suffix or '<нет расширения>'}. "
            f"Разрешено: {allowed}"
        )
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise UploadValidationError(
            f"Файл слишком большой: {size_bytes / 1024 / 1024:.1f} MB. "
            f"Максимум: {max_mb} MB."
        )
    return suffix


def persist_uploaded_file(
    uploaded_file: _UploadedFileLike,
    *,
    prefix: str = "b2b_upload_",
    allowed_extensions: frozenset[str] = ALLOWED_UPLOAD_EXTENSIONS,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> Path:
    data = uploaded_file.getvalue()
    suffix = validate_upload(
        getattr(uploaded_file, "name", None),
        len(data),
        allowed_extensions=allowed_extensions,
        max_size_bytes=max_size_bytes,
    )
    fd, raw_path = tempfile.mkstemp(prefix=f"{prefix}{secrets.token_hex(8)}_", suffix=suffix)
    path = Path(raw_path)
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path
