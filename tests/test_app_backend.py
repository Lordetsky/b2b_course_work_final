from __future__ import annotations

import importlib
import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from b2b import settings as _settings_module


@pytest.fixture()
def app_with_keys(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setenv("B2B_API_KEY", "test-api-key")
    monkeypatch.setenv("B2B_ADMIN_API_KEY", "test-admin-key")
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()
    import app_backend

    importlib.reload(app_backend)
    try:
        yield TestClient(app_backend.app)
    finally:
        _settings_module.get_settings.cache_clear()


@pytest.fixture()
def app_no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.delenv("B2B_API_KEY", raising=False)
    monkeypatch.delenv("B2B_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()
    import app_backend

    importlib.reload(app_backend)
    try:
        yield TestClient(app_backend.app)
    finally:
        _settings_module.get_settings.cache_clear()


def test_health_works_without_any_key(app_with_keys: TestClient):
    response = app_with_keys.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_db_stats_requires_api_key_when_set(app_with_keys: TestClient):
    assert app_with_keys.get("/api/db-stats").status_code == 401
    response = app_with_keys.get("/api/db-stats", headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 200


def test_db_stats_works_without_key_in_open_mode(app_no_keys: TestClient):
    response = app_no_keys.get("/api/db-stats")
    assert response.status_code == 200


def test_admin_endpoint_returns_503_when_admin_key_unset(app_no_keys: TestClient):
    response = app_no_keys.post("/api/admin/ingest/mock")
    assert response.status_code == 503


def test_admin_endpoint_rejects_wrong_admin_key(app_with_keys: TestClient):
    response = app_with_keys.post(
        "/api/admin/ingest/mock", headers={"X-Admin-Key": "wrong"}
    )
    assert response.status_code == 403


def test_admin_endpoint_accepts_correct_admin_key(app_with_keys: TestClient):
    response = app_with_keys.post(
        "/api/admin/ingest/mock", headers={"X-Admin-Key": "test-admin-key"}
    )
    assert response.status_code == 200


def test_query_live_rejects_oversized_query(app_no_keys: TestClient):
    huge = "x" * 5000
    response = app_no_keys.post("/api/demo/query-live", json={"query": huge})
    assert response.status_code == 422


def test_query_live_rejects_empty_query(app_no_keys: TestClient):
    response = app_no_keys.post("/api/demo/query-live", json={"query": ""})
    assert response.status_code == 422


def test_retrieval_search_validates_query_length(app_no_keys: TestClient):
    response = app_no_keys.get("/api/retrieval/search", params={"query": "x" * 5000})
    assert response.status_code == 422


def test_marker_excel_upload_rejects_disallowed_extension(app_with_keys: TestClient):
    response = app_with_keys.post(
        "/api/admin/ingest/marker-excel",
        files={"file": ("payload.exe", b"PK\x03\x04 not really an xlsx", "application/octet-stream")},
        headers={"X-Admin-Key": "test-admin-key"},
    )
    assert response.status_code == 400


def test_marker_excel_upload_rejects_oversized_file(app_with_keys: TestClient):
    big = b"\x00" * (51 * 1024 * 1024)  # 51 MB > 50 MB cap
    response = app_with_keys.post(
        "/api/admin/ingest/marker-excel",
        files={"file": ("big.xlsx", big, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        headers={"X-Admin-Key": "test-admin-key"},
    )
    assert response.status_code == 413


def test_production_env_refuses_to_start_without_keys(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("B2B_ENV", "production")
    monkeypatch.delenv("B2B_API_KEY", raising=False)
    monkeypatch.delenv("B2B_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_SERVICE_DB", str(tmp_path / "service.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()

    import sys

    sys.modules.pop("app_backend", None)
    with pytest.raises(RuntimeError, match="B2B_ENV=production"):
        import app_backend  # noqa: F401


def test_unknown_env_value_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("B2B_ENV", "staging")  # not in {demo, development, production}
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_SERVICE_DB", str(tmp_path / "service.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()

    import sys

    sys.modules.pop("app_backend", None)
    with pytest.raises(RuntimeError, match="is not one of"):
        import app_backend  # noqa: F401


def test_production_env_with_keys_boots(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("B2B_ENV", "production")
    monkeypatch.setenv("B2B_API_KEY", "prod-api-key")
    monkeypatch.setenv("B2B_ADMIN_API_KEY", "prod-admin-key")
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_SERVICE_DB", str(tmp_path / "service.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()

    import sys

    sys.modules.pop("app_backend", None)
    import app_backend  # noqa: F401

    client = TestClient(app_backend.app)
    assert client.get("/api/health").status_code == 200
