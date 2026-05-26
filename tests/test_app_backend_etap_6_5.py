from __future__ import annotations

import importlib
import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from b2b import settings as _settings_module


@pytest.fixture()
def open_app(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.delenv("B2B_API_KEY", raising=False)
    monkeypatch.delenv("B2B_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("B2B_OPERATIONAL_DB", str(tmp_path / "ops.sqlite3"))
    monkeypatch.setenv("B2B_SERVICE_DB", str(tmp_path / "service.sqlite3"))
    monkeypatch.setenv("B2B_LIVE_RETRIEVAL_INDEX", str(tmp_path / "live.joblib"))
    _settings_module.get_settings.cache_clear()
    import app_backend

    importlib.reload(app_backend)
    try:
        yield TestClient(app_backend.app)
    finally:
        _settings_module.get_settings.cache_clear()


def test_register_and_login_roundtrip(open_app: TestClient):
    register = open_app.post(
        "/api/auth/register",
        json={
            "email": "Alice@Example.com",
            "password": "Password123!",
            "full_name": "Alice Smith",
            "company_name": "Alice Co",
            "role": "buyer",
            "inn": "7700000001",
            "region": "Москва",
        },
    )
    assert register.status_code == 200, register.json()
    user_id = register.json()["user_id"]
    assert user_id > 0

    login = open_app.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "Password123!"},
    )
    assert login.status_code == 200
    user = login.json()
    assert user["id"] == user_id
    # password_hash must not leak.
    assert "password_hash" not in user

    bad = open_app.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "wrong-pw"},
    )
    assert bad.status_code == 401


def test_register_rejects_duplicate_email(open_app: TestClient):
    payload = {
        "email": "dup@example.com",
        "password": "Password123!",
        "full_name": "First",
        "company_name": "Co",
        "role": "buyer",
    }
    assert open_app.post("/api/auth/register", json=payload).status_code == 200
    second = open_app.post("/api/auth/register", json=payload)
    assert second.status_code == 409


def test_get_user_missing_returns_404(open_app: TestClient):
    response = open_app.get("/api/users/999999")
    assert response.status_code == 404


def test_user_offer_crud_and_activate_flow(open_app: TestClient):
    register = open_app.post(
        "/api/auth/register",
        json={
            "email": "bob@example.com",
            "password": "Password123!",
            "full_name": "Bob",
            "company_name": "Bob Co",
            "role": "supplier",
        },
    )
    user_id = register.json()["user_id"]

    created = open_app.post(
        "/api/user-offers",
        json={
            "user_id": user_id,
            "offer": {
                "supplier_inn": "7701234567",
                "supplier_name": "Bob Co",
                "offer_title": "Арматура A500C",
                "product_name": "Арматура A500C",
                "material": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 65000,
                "available_quantity": 50,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Москва",
                "is_active": True,
            },
        },
    )
    assert created.status_code == 200
    offer_id = created.json()["offer_id"]
    assert offer_id > 0

    listing = open_app.get("/api/user-offers", params={"user_id": user_id, "active_only": "true"})
    assert listing.status_code == 200
    rows = listing.json()
    assert len(rows) == 1
    row = rows[0]
    assert row["price_per_unit"] == 65000
    assert row["lead_days"] == 5
    assert row["is_active"] == 1

    deactivate = open_app.post(f"/api/user-offers/{offer_id}/active", json={"is_active": False})
    assert deactivate.status_code == 200
    assert open_app.get(
        "/api/user-offers", params={"user_id": user_id, "active_only": "true"}
    ).json() == []


def test_requests_crud_and_status(open_app: TestClient):
    register = open_app.post(
        "/api/auth/register",
        json={
            "email": "carol@example.com",
            "password": "Password123!",
            "full_name": "Carol",
            "company_name": "Carol Co",
            "role": "buyer",
        },
    )
    user_id = register.json()["user_id"]

    created = open_app.post(
        "/api/requests",
        json={
            "user_id": user_id,
            "buyer_inn": "7702222222",
            "buyer_name": "Carol Co",
            "query_text": "100 т арматуры в Москву",
            "quantity": 100,
            "unit": "т",
            "quality_threshold": "medium",
            "delivery_region": "Москва",
        },
    )
    assert created.status_code == 200
    request_id = created.json()["request_id"]

    listing = open_app.get("/api/requests", params={"user_id": user_id})
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["status"] == "new"

    archived = open_app.post(
        f"/api/requests/{request_id}/status",
        json={"status": "archived"},
    )
    assert archived.status_code == 200
    assert open_app.get("/api/requests", params={"user_id": user_id}).json()[0]["status"] == "archived"


def test_marketplace_offers_returns_array(open_app: TestClient):
    response = open_app.get("/api/marketplace/offers")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_copilot_snapshot_returns_offers_table(open_app: TestClient):
    response = open_app.get("/api/copilot/snapshot", params={"source": "Demo dataset"})
    assert response.status_code == 200
    body = response.json()
    assert "offers_table" in body
    assert isinstance(body["offers_table"], list)
    assert body["source_label"] == "Demo dataset"


def test_copilot_metrics_returns_list(open_app: TestClient):
    response = open_app.get("/api/copilot/metrics")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_operational_summary_returns_counts(open_app: TestClient):
    response = open_app.get("/api/operational/summary")
    assert response.status_code == 200
    body = response.json()
    # Even on an empty DB the structure should be present.
    assert isinstance(body, dict)


def test_api_client_register_login_via_test_transport(open_app: TestClient, monkeypatch):
    import httpx

    from b2b import api_client

    client = open_app

    user_id = api_client.register_user(
        email="dan@example.com",
        password="Password123!",
        full_name="Dan",
        company_name="Dan Co",
        role="both",
        client=client,
    )
    assert user_id > 0
    user = api_client.login("dan@example.com", "Password123!", client=client)
    assert user is not None
    assert user["id"] == user_id

    assert api_client.login("dan@example.com", "nope", client=client) is None
