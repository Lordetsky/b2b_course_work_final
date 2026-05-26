from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _path_env(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    return Path(raw).expanduser()


def _list_env(name: str, default: list[str], sep: str = ",") -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(sep) if item.strip()]


@dataclass(frozen=True)
class Settings:
    env: str = "demo"
    auth_enabled: bool = False
    api_key: str = ""
    admin_api_key: str = ""
    backend_url: str = "http://localhost:8000"
    backend_timeout_seconds: float = 60.0
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"])
    http_allow_insecure: bool = False
    model_hmac_key: str = ""
    require_model_signatures: bool = False
    project_root: Path = field(default_factory=_project_root)
    marker_raw_dir: Path | None = None
    operational_db: Path | None = None
    service_demo_db: Path | None = None
    live_retrieval_index_path: Path | None = None
    clearspending_base_url: str = ""
    clearspending_path: str = ""
    marker_api_base_url: str = ""
    marker_api_token: str = ""
    marker_api_path: str = ""


def _resolve_marker_raw_dir(root: Path) -> Path:
    env_dir = os.getenv("B2B_MARKER_RAW_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    sibling = root.parent / "marker_exports"
    if sibling.exists():
        return sibling
    return root / "data" / "raw" / "marker"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    root = _project_root()
    processed_default = root / "data" / "processed"
    return Settings(
        env=os.getenv("B2B_ENV", "demo").strip().lower() or "demo",
        auth_enabled=(
            _bool_env("B2B_AUTH_ENABLED", default=False)
            if os.getenv("B2B_AUTH_ENABLED") is not None
            else os.getenv("B2B_ENV", "demo").strip().lower() == "production"
        ),
        api_key=(os.getenv("B2B_API_KEY", "") or "").strip(),
        admin_api_key=(os.getenv("B2B_ADMIN_API_KEY", "") or "").strip(),
        backend_url=(os.getenv("B2B_BACKEND_URL", "") or "http://localhost:8000").strip().rstrip("/"),
        backend_timeout_seconds=float(_int_env("B2B_BACKEND_TIMEOUT", 60)),
        openai_api_key=(os.getenv("OPENAI_API_KEY", "") or "").strip(),
        openai_model=(os.getenv("B2B_OPENAI_MODEL", "") or "gpt-4o-mini").strip(),
        cors_origins=_list_env(
            "B2B_CORS_ORIGINS",
            default=["http://localhost:8501", "http://127.0.0.1:8501"],
        ),
        http_allow_insecure=_bool_env("B2B_HTTP_ALLOW_INSECURE", default=False),
        model_hmac_key=(os.getenv("B2B_MODEL_HMAC_KEY", "") or "").strip(),
        require_model_signatures=_bool_env("B2B_REQUIRE_MODEL_SIGNATURES", default=False),
        project_root=root,
        marker_raw_dir=_resolve_marker_raw_dir(root),
        operational_db=_path_env("B2B_OPERATIONAL_DB", processed_default / "operational_demo.sqlite3"),
        service_demo_db=_path_env("B2B_SERVICE_DB", processed_default / "service_demo.sqlite3"),
        live_retrieval_index_path=_path_env(
            "B2B_LIVE_RETRIEVAL_INDEX",
            processed_default / "live_supplier_retrieval.joblib",
        ),
        clearspending_base_url=(os.getenv("CLEARSPENDING_API_BASE_URL", "") or "").strip(),
        clearspending_path=(os.getenv("CLEARSPENDING_API_PATH", "") or "").strip(),
        marker_api_base_url=(os.getenv("MARKER_API_BASE_URL", "") or "").strip(),
        marker_api_token=(os.getenv("MARKER_API_TOKEN", "") or "").strip(),
        marker_api_path=(os.getenv("MARKER_API_PATH", "") or "").strip(),
    )
