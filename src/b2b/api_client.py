from __future__ import annotations

import logging
from typing import Any

import httpx

from b2b.settings import get_settings

logger = logging.getLogger(__name__)


class APIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _headers(*, admin: bool = False) -> dict[str, str]:
    settings = get_settings()
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["X-API-Key"] = settings.api_key
    if admin and settings.admin_api_key:
        headers["X-Admin-Key"] = settings.admin_api_key
    return headers


def _client_or_default(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    settings = get_settings()
    return (
        httpx.Client(
            base_url=settings.backend_url,
            timeout=settings.backend_timeout_seconds,
        ),
        True,
    )


def _request(
    method: str,
    path: str,
    *,
    json: Any = None,
    params: dict[str, Any] | None = None,
    admin: bool = False,
    client: httpx.Client | None = None,
) -> Any:
    cli, should_close = _client_or_default(client)
    try:
        resp = cli.request(
            method,
            path,
            json=json,
            params=params,
            headers=_headers(admin=admin),
        )
    except httpx.HTTPError as exc:
        raise APIError(f"Backend unreachable: {exc}") from exc
    finally:
        if should_close:
            cli.close()
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = resp.text
        raise APIError(
            f"{method} {path} -> {resp.status_code}: {detail}",
            status_code=resp.status_code,
        )
    if not resp.content:
        return None
    try:
        return resp.json()
    except ValueError:
        return resp.text


def login(email: str, password: str, client: httpx.Client | None = None) -> dict | None:
    try:
        return _request("POST", "/api/auth/login", json={"email": email, "password": password}, client=client)
    except APIError as exc:
        if exc.status_code == 401:
            return None
        raise


def register_user(
    *,
    email: str,
    password: str,
    full_name: str,
    company_name: str,
    role: str,
    inn: str = "",
    region: str = "",
    client: httpx.Client | None = None,
) -> int:
    response = _request(
        "POST",
        "/api/auth/register",
        json={
            "email": email,
            "password": password,
            "full_name": full_name,
            "company_name": company_name,
            "role": role,
            "inn": inn,
            "region": region,
        },
        client=client,
    )
    return int(response["user_id"])


def get_user(user_id: int, client: httpx.Client | None = None) -> dict | None:
    try:
        return _request("GET", f"/api/users/{int(user_id)}", client=client)
    except APIError as exc:
        if exc.status_code == 404:
            return None
        raise


def create_user_offer(offer: dict, user_id: int | None, client: httpx.Client | None = None) -> int:
    response = _request(
        "POST",
        "/api/user-offers",
        json={"offer": offer, "user_id": user_id},
        client=client,
    )
    return int(response["offer_id"])


def bulk_create_user_offers(
    offers: list[dict] | Any,
    user_id: int | None,
    client: httpx.Client | None = None,
) -> int:
    if hasattr(offers, "to_dict"):
        records = offers.to_dict("records")  # type: ignore[union-attr]
    else:
        records = list(offers)
    response = _request(
        "POST",
        "/api/user-offers/bulk",
        json={"offers": records, "user_id": user_id},
        client=client,
    )
    return int(response.get("inserted", 0))


def list_user_offers(
    user_id: int | None = None,
    active_only: bool | None = None,
    client: httpx.Client | None = None,
) -> list[dict]:
    params: dict[str, Any] = {}
    if user_id is not None:
        params["user_id"] = user_id
    if active_only is not None:
        params["active_only"] = "true" if active_only else "false"
    response = _request("GET", "/api/user-offers", params=params or None, client=client)
    return response or []


def set_offer_active(offer_id: int, is_active: bool, client: httpx.Client | None = None) -> None:
    _request(
        "POST",
        f"/api/user-offers/{int(offer_id)}/active",
        json={"is_active": bool(is_active)},
        client=client,
    )


def create_request(
    *,
    user_id: int | None,
    buyer_inn: str,
    buyer_name: str,
    query_text: str,
    quantity: float,
    unit: str,
    quality_threshold: str,
    delivery_region: str,
    strategy: dict | None = None,
    status: str = "new",
    client: httpx.Client | None = None,
) -> int:
    response = _request(
        "POST",
        "/api/requests",
        json={
            "user_id": user_id,
            "buyer_inn": buyer_inn,
            "buyer_name": buyer_name,
            "query_text": query_text,
            "quantity": float(quantity or 0.0),
            "unit": unit,
            "quality_threshold": quality_threshold,
            "delivery_region": delivery_region,
            "strategy": strategy,
            "status": status,
        },
        client=client,
    )
    return int(response["request_id"])


def list_requests(user_id: int | None = None, client: httpx.Client | None = None) -> list[dict]:
    params = {"user_id": user_id} if user_id is not None else None
    response = _request("GET", "/api/requests", params=params, client=client)
    return response or []


def update_request_status(request_id: int, status: str, client: httpx.Client | None = None) -> None:
    _request(
        "POST",
        f"/api/requests/{int(request_id)}/status",
        json={"status": status},
        client=client,
    )


def strategy_recommend(
    *,
    query_text: str,
    buyer_inn: str = "7700000000",
    quantity: float | None = None,
    quality_threshold: str | None = None,
    use_llm: bool = True,
    client: httpx.Client | None = None,
) -> dict:
    return _request(
        "POST",
        "/api/strategy/recommend",
        json={
            "query_text": query_text,
            "buyer_inn": buyer_inn,
            "quantity": quantity,
            "quality_threshold": quality_threshold,
            "use_llm": use_llm,
        },
        client=client,
    )


def copilot_query_live(
    *,
    query: str,
    buyer_inn: str = "7700000000",
    data_source: str = "Demo dataset",
    strategy: str = "balanced",
    matching_mode: str = "mixed",
    top_k: int = 10,
    allow_split: bool = True,
    category: str | None = None,
    region: str | None = None,
    budget: float | None = None,
    deadline_days: float | None = None,
    client: httpx.Client | None = None,
) -> dict:
    return _request(
        "POST",
        "/api/demo/query-live",
        json={
            "query": query,
            "buyer_inn": buyer_inn,
            "data_source": data_source,
            "strategy": strategy,
            "matching_mode": matching_mode,
            "top_k": top_k,
            "allow_split": allow_split,
            "category": category,
            "region": region,
            "budget": budget,
            "deadline_days": deadline_days,
        },
        client=client,
    )


def copilot_snapshot(source: str, client: httpx.Client | None = None) -> dict:
    return _request("GET", "/api/copilot/snapshot", params={"source": source}, client=client)


def copilot_metrics(client: httpx.Client | None = None) -> list[dict]:
    response = _request("GET", "/api/copilot/metrics", client=client)
    return response or []


def operational_summary(client: httpx.Client | None = None) -> dict:
    return _request("GET", "/api/operational/summary", client=client) or {}


def marketplace_offers(
    active_only: bool | None = None,
    client: httpx.Client | None = None,
) -> list[dict]:
    params: dict[str, Any] = {}
    if active_only is not None:
        params["active_only"] = "true" if active_only else "false"
    response = _request("GET", "/api/marketplace/offers", params=params or None, client=client)
    return response or []


def ingestion_runs(limit: int = 20, client: httpx.Client | None = None) -> list[dict]:
    return _request("GET", "/api/ingestion/runs", params={"limit": limit}, client=client) or []


def ingest_mock(client: httpx.Client | None = None) -> dict:
    return _request("POST", "/api/ingestion/mock", admin=True, client=client) or {}


def rebuild_index(client: httpx.Client | None = None) -> dict:
    return _request("POST", "/api/ingestion/rebuild-index", admin=True, client=client) or {}


def ingest_marker_excel(file_bytes: bytes, filename: str, client: httpx.Client | None = None) -> dict:
    cli, should_close = _client_or_default(client)
    try:
        headers = _headers(admin=True)
        headers.pop("Content-Type", None)
        resp = cli.post(
            "/api/admin/ingest/marker-excel",
            files={"file": (filename, file_bytes)},
            headers=headers,
        )
    except httpx.HTTPError as exc:
        raise APIError(f"Backend unreachable: {exc}") from exc
    finally:
        if should_close:
            cli.close()
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = resp.text
        raise APIError(f"POST /api/admin/ingest/marker-excel -> {resp.status_code}: {detail}", status_code=resp.status_code)
    return resp.json() if resp.content else {}
