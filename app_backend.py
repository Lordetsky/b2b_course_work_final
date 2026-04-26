from __future__ import annotations

import hmac
import logging
import os
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath("src"))

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from b2b.config import CFG
from b2b.ingestion_service import (
    get_ingestion_runs,
    ingest_mock_live_data,
    rebuild_retrieval_index,
)
from b2b.live_ingestion import ingest_from_connector
from b2b.operational_db import (
    USER_UPLOAD_SOURCE,
    bulk_create_user_offers,
    create_user_offer,
    init_operational_db,
    list_active_supplier_offers,
    list_user_offers,
    set_supplier_offer_active,
    table_count,
)
from b2b.procurement_connectors import (
    ClearspendingConnector,
    MarkerExcelConnector,
    OutboundRequestError,
)
from b2b.copilot_service import (
    RequestTooLongError,
    parse_complex_procurement_request,
    run_procurement_recommendation,
)
from b2b.retrieval_service import (
    DATA_SOURCE_DEMO,
    retrieve_supplier_offers,
)
from b2b.optimizer_service import (
    compare_strategies,
    optimize_procurement_strategy,
    rank_suppliers,
)
from b2b.live_demo import summarize_live_data_source
from b2b.logging_setup import bind_context, configure_logging, reset_context
from b2b.procurement_copilot import ProcurementStrategyEngine
from b2b.retrieval_service import build_source_snapshot
from b2b.runtime_assets import ensure_packaged_data_unpacked
from b2b.service_db import (
    authenticate_user,
    create_request,
    create_user,
    get_user_by_id,
    init_service_db,
    list_requests,
    update_request_status,
)
from b2b.settings import get_settings
from b2b.uploads import (
    MAX_UPLOAD_SIZE_BYTES,
    UploadValidationError,
    validate_upload,
)
import sqlite3

configure_logging(service="b2b-backend")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="B2B Procurement Copilot API",
    description=(
        "REST API для рекомендательной системы B2B-закупок. "
        "Обёртка над ingestion, retrieval, copilot и optimizer сервисами."
    ),
    version="1.0.0",
)


class RequestContextMiddleware(BaseHTTPMiddleware):

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or secrets.token_hex(8)
        token = bind_context(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )
        try:
            response: Response = await call_next(request)
        finally:
            reset_context(token)
        response.headers["X-Request-Id"] = request_id
        return response


app.add_middleware(RequestContextMiddleware)

try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator(
        should_group_status_codes=True,
        excluded_handlers=["/api/health", "/api/ready", "/api/metrics"],
    ).instrument(app).expose(app, endpoint="/api/metrics", include_in_schema=False)
except ImportError:
    logger.warning(
        "prometheus-fastapi-instrumentator is not installed; /api/metrics will be unavailable."
    )

_settings = get_settings()
_ADMIN_API_KEY = _settings.admin_api_key
_API_KEY = _settings.api_key

ensure_packaged_data_unpacked(datasets=("processed",))

_VALID_ENV_NAMES = {"demo", "development", "production"}
if _settings.env not in _VALID_ENV_NAMES:
    raise RuntimeError(
        f"B2B_ENV={_settings.env!r} is not one of {sorted(_VALID_ENV_NAMES)}. "
        "Set B2B_ENV to one of those values before starting the backend."
    )
if _settings.env == "production":
    _missing = [
        name
        for name, value in [
            ("B2B_API_KEY", _settings.api_key),
            ("B2B_ADMIN_API_KEY", _settings.admin_api_key),
        ]
        if not value
    ]
    if _missing:
        raise RuntimeError(
            "Refusing to start in B2B_ENV=production with missing required secrets: "
            f"{', '.join(_missing)}. Set them in .env (see .env.example) or switch "
            "B2B_ENV=demo for an open dev run."
        )
    if not _settings.model_hmac_key and _settings.require_model_signatures:
        raise RuntimeError(
            "B2B_REQUIRE_MODEL_SIGNATURES=true requires B2B_MODEL_HMAC_KEY to be set."
        )

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Key", "X-API-Key"],
)

_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

if not _API_KEY:
    logger.warning("B2B_API_KEY is not set; public endpoints are unauthenticated (demo mode).")


def _constant_time_equals(a: str | None, b: str) -> bool:
    if not a or not b:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _verify_admin_key(key: str | None = Depends(_admin_key_header)) -> str:
    if not _ADMIN_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Admin API key is not configured. Set B2B_ADMIN_API_KEY environment variable.",
        )
    if not _constant_time_equals(key, _ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="Invalid or missing admin API key.")
    return key


def _verify_api_key(key: str | None = Depends(_api_key_header)) -> str:
    if not _API_KEY:
        return ""
    if not _constant_time_equals(key, _API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.")
    return key


init_operational_db(CFG.operational_db)
init_service_db(CFG.service_demo_db)



class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"


class IngestResult(BaseModel):
    source: str
    inserted: int = 0
    updated: int = 0
    errors: int = 0
    message: str = ""


class LiveQueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Свободный текст запроса закупки (макс. 2000 символов — ReDoS guard)",
    )
    buyer_inn: str = Field(default="7700000000", max_length=20, description="ИНН заказчика")
    data_source: str = Field(default="Demo dataset", max_length=100, description="Источник данных")
    strategy: str = Field(default="balanced", description="Стратегия: balanced / cheapest / fastest / highest_quality")
    top_k: int = Field(default=10, ge=1, le=100, description="Кол-во поставщиков в результате")
    matching_mode: str = Field(default="mixed", description="Режим подбора: semantic / keyword / history / mixed / popular")
    allow_split: bool = Field(default=True, description="Разрешить split-strategy")
    category: str | None = Field(default=None, max_length=120, description="Optional category filter")
    region: str | None = Field(default=None, max_length=120, description="Optional delivery region filter")
    budget: float | None = Field(default=None, ge=0, description="Optional budget override")
    deadline_days: float | None = Field(default=None, ge=0, description="Optional deadline override in days")


class SupplierOfferOut(BaseModel):
    id: int | None = None
    supplier_name: str | None = None
    supplier_inn: str | None = None
    offer_title: str | None = None
    offer_description: str | None = None
    category: str | None = None
    region: str | None = None
    price: float | None = None
    currency: str | None = None
    delivery_days: float | None = None
    quality_score: float | None = None
    is_active: bool = True


class DbStatsResponse(BaseModel):
    suppliers: int
    buyers: int
    contracts: int
    offers: int
    interactions: int
    ingestion_runs: int


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return HealthResponse()


class ReadinessResponse(BaseModel):
    status: str
    operational_db: bool
    detail: str | None = None


@app.get("/api/ready", response_model=ReadinessResponse, tags=["System"])
def readiness_check():

    try:
        suppliers_count = table_count("suppliers")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "degraded",
                "operational_db": False,
                "detail": f"operational_db unreachable: {exc}",
            },
        )
    return ReadinessResponse(
        status="ok",
        operational_db=True,
        detail=f"{suppliers_count} suppliers in operational_db",
    )


@app.get("/api/db-stats", response_model=DbStatsResponse, tags=["System"])
def db_stats(_api_key: str = Depends(_verify_api_key)):
    return DbStatsResponse(
        suppliers=table_count("suppliers"),
        buyers=table_count("buyers"),
        contracts=table_count("procurement_contracts"),
        offers=table_count("supplier_offers"),
        interactions=table_count("buyer_supplier_interactions"),
        ingestion_runs=table_count("ingestion_runs"),
    )

@app.post("/api/admin/ingest/mock", response_model=IngestResult, tags=["Admin / Ingestion"])
def ingest_mock(_admin_key: str = Depends(_verify_admin_key)):
    result = ingest_mock_live_data()
    return IngestResult(
        source="mock",
        inserted=result.get("inserted", 0),
        updated=result.get("updated", 0),
        errors=result.get("errors", 0),
        message="Mock data ingested successfully.",
    )


@app.post("/api/admin/ingest/marker-excel", response_model=IngestResult, tags=["Admin / Ingestion"])
async def ingest_marker_excel(
    file: UploadFile = File(...),
    _admin_key: str = Depends(_verify_admin_key),
):
    content = await file.read()
    try:
        ext = validate_upload(file.filename, len(content))
    except UploadValidationError as exc:
        is_too_large = len(content) > MAX_UPLOAD_SIZE_BYTES
        raise HTTPException(status_code=413 if is_too_large else 400, detail=str(exc))

    tmp_path = Path(tempfile.gettempdir()) / f"b2b_upload_{secrets.token_hex(8)}{ext}"
    tmp_path.write_bytes(content)

    try:
        connector = MarkerExcelConnector(str(tmp_path))
        summary = ingest_from_connector(connector, source="marker_excel", db_path=CFG.operational_db)
        return IngestResult(
            source="marker_excel",
            inserted=summary.inserted,
            updated=summary.updated,
            errors=summary.errors,
            message=f"Marker export '{file.filename}' ingested.",
        )
    except (ValueError, OSError, ImportError) as exc:
        logger.exception("Marker excel ingest failed for %s", file.filename)
        raise HTTPException(status_code=422, detail=f"Ошибка при обработке файла: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/admin/ingest/clearspending", response_model=IngestResult, tags=["Admin / Ingestion"])
def ingest_clearspending(_admin_key: str = Depends(_verify_admin_key)):
    connector = ClearspendingConnector()
    if not connector.base_url or not connector.records_path:
        raise HTTPException(
            status_code=503,
            detail=(
                "Clearspending connector не настроен. "
                "Задайте CLEARSPENDING_API_BASE_URL и CLEARSPENDING_API_PATH."
            ),
        )
    try:
        summary = ingest_from_connector(connector, source="clearspending", db_path=CFG.operational_db)
        return IngestResult(
            source="clearspending",
            inserted=summary.inserted,
            updated=summary.updated,
            errors=summary.errors,
            message="Clearspending data ingested.",
        )
    except OutboundRequestError as exc:
        raise HTTPException(status_code=400, detail=f"Запрос к Clearspending отклонён: {exc}")
    except (ValueError, OSError, RuntimeError) as exc:
        logger.exception("Clearspending ingest failed")
        raise HTTPException(status_code=502, detail=f"Ошибка при подключении к Clearspending: {exc}")


@app.get("/api/admin/ingestion-runs", tags=["Admin / Ingestion"])
def list_ingestion_history(
    limit: int = Query(default=20, ge=1, le=200),
    _admin_key: str = Depends(_verify_admin_key),
):
    runs = get_ingestion_runs(limit=limit)
    return runs.to_dict("records") if not runs.empty else []



@app.post("/api/retrieval/rebuild-index", tags=["Retrieval"])
def rebuild_index(_admin_key: str = Depends(_verify_admin_key)):
    result = rebuild_retrieval_index()
    return {
        "status": "ok",
        "offers_indexed": result.get("offers_indexed", 0),
        "index_path": result.get("index_path", ""),
    }


@app.get("/api/supplier-offers/active", tags=["Retrieval"])
def active_supplier_offers(
    limit: int = Query(default=100, ge=1, le=1000),
    _api_key: str = Depends(_verify_api_key),
):
    df = list_active_supplier_offers(limit=limit)
    if df.empty:
        return []
    return df.to_dict("records")


@app.post("/api/demo/query-live", tags=["Demo / Copilot"])
def query_live(request: LiveQueryRequest, _api_key: str = Depends(_verify_api_key)):

    filters: dict = {
        "priority": request.strategy,
        "matching_mode": request.matching_mode,
        "top_k": request.top_k,
        "allow_split_strategy": request.allow_split,
        "category": request.category,
        "region": request.region,
        "budget": request.budget,
        "deadline_days": request.deadline_days,
    }
    try:
        parsed = parse_complex_procurement_request(request.query, filters)
        result = run_procurement_recommendation(
            request_text=request.query,
            filters=filters,
            data_source=request.data_source,
            buyer_inn=request.buyer_inn,
        )
    except RequestTooLongError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    return _json_safe({
        "parsed_request": parsed.to_dict(),
        "recommendation": result,
    })


@app.get("/api/retrieval/search", tags=["Retrieval"])
def search_suppliers(
    query: str = Query(..., min_length=1, max_length=2000, description="Поисковый запрос"),
    data_source: str = Query(default="Demo dataset", max_length=100, description="Источник данных"),
    top_k: int = Query(default=20, ge=1, le=100),
    _api_key: str = Depends(_verify_api_key),
):
    parsed = {"raw_query": query, "query": query}
    candidates = retrieve_supplier_offers(parsed, data_source=data_source, top_k=top_k)
    return _json_safe({"query": query, "count": len(candidates), "candidates": candidates})


class OptimizeRequest(BaseModel):
    candidates: list[dict[str, Any]] = Field(..., description="Список supplier offers для оптимизации")
    strategy: str = Field(default="balanced")
    allow_split: bool = Field(default=True)
    buyer_inn: str = Field(default="7700000000")
    parsed_request: dict[str, Any] | None = None


@app.post("/api/optimizer/optimize", tags=["Optimizer"])
def optimize_strategy(request: OptimizeRequest, _api_key: str = Depends(_verify_api_key)):
    ranked = rank_suppliers(request.candidates)
    result = optimize_procurement_strategy(
        ranked_suppliers=ranked,
        strategy=request.strategy,
        allow_split=request.allow_split,
        parsed_request=request.parsed_request,
        buyer_inn=request.buyer_inn,
    )
    return result


@app.post("/api/optimizer/compare", tags=["Optimizer"])
def compare_all_strategies(request: OptimizeRequest, _api_key: str = Depends(_verify_api_key)):
    ranked = rank_suppliers(request.candidates)
    result = compare_strategies(
        ranked_suppliers=ranked,
        parsed_request=request.parsed_request,
        buyer_inn=request.buyer_inn,
        allow_split=request.allow_split,
    )
    table = result.get("table")
    return {
        "strategies": table.to_dict("records") if table is not None and not table.empty else [],
    }


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=200)
    password: str = Field(..., max_length=200)


class RegisterRequest(BaseModel):
    email: str = Field(..., max_length=200)
    password: str = Field(..., min_length=8, max_length=200)
    full_name: str = Field(..., max_length=200)
    company_name: str = Field(..., max_length=200)
    role: str = Field(..., max_length=20)
    inn: str = Field(default="", max_length=20)
    region: str = Field(default="", max_length=120)


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    company_name: str
    role: str
    inn: str | None = None
    region: str | None = None


@app.post("/api/auth/login", tags=["Auth"])
def auth_login(payload: LoginRequest, _api_key: str = Depends(_verify_api_key)):
    user = authenticate_user(payload.email, payload.password, db_path=CFG.service_demo_db)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return user


@app.post("/api/auth/register", tags=["Auth"])
def auth_register(payload: RegisterRequest, _api_key: str = Depends(_verify_api_key)):
    try:
        user_id = create_user(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            company_name=payload.company_name,
            role=payload.role,
            inn=payload.inn,
            region=payload.region,
            db_path=CFG.service_demo_db,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="User with this email already exists.")
    return {"user_id": user_id}


@app.get("/api/users/{user_id}", tags=["Auth"])
def users_get(user_id: int, _api_key: str = Depends(_verify_api_key)):
    user = get_user_by_id(user_id, db_path=CFG.service_demo_db)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return user


class UserOfferCreateRequest(BaseModel):
    offer: dict[str, Any]
    user_id: int | None = None


class BulkUserOffersRequest(BaseModel):
    offers: list[dict[str, Any]]
    user_id: int | None = None


class OfferActiveRequest(BaseModel):
    is_active: bool


@app.post("/api/user-offers", tags=["User offers"])
def user_offers_create(payload: UserOfferCreateRequest, _api_key: str = Depends(_verify_api_key)):
    offer_id = create_user_offer(payload.offer, user_id=payload.user_id, db_path=CFG.operational_db)
    return {"offer_id": offer_id}


@app.post("/api/user-offers/bulk", tags=["User offers"])
def user_offers_bulk(payload: BulkUserOffersRequest, _api_key: str = Depends(_verify_api_key)):
    import pandas as pd
    df = pd.DataFrame(payload.offers) if payload.offers else pd.DataFrame()
    inserted = bulk_create_user_offers(df, user_id=payload.user_id, db_path=CFG.operational_db)
    return {"inserted": inserted}


@app.get("/api/user-offers", tags=["User offers"])
def user_offers_list(
    user_id: int | None = None,
    active_only: bool | None = None,
    _api_key: str = Depends(_verify_api_key),
):
    df = list_user_offers(user_id=user_id, active_only=active_only, db_path=CFG.operational_db)
    if df.empty:
        return []
    if "material_properties" in df.columns:
        df = df.drop(columns=["material_properties"])
    return df.to_dict("records")


@app.post("/api/user-offers/{offer_id}/active", tags=["User offers"])
def user_offers_set_active(
    offer_id: int,
    payload: OfferActiveRequest,
    _api_key: str = Depends(_verify_api_key),
):
    set_supplier_offer_active(offer_id, payload.is_active, db_path=CFG.operational_db)
    return {"status": "ok"}


class BuyerRequestCreate(BaseModel):
    user_id: int | None = None
    buyer_inn: str = ""
    buyer_name: str = ""
    query_text: str = Field(..., max_length=4000)
    quantity: float = 0.0
    unit: str = ""
    quality_threshold: str = ""
    delivery_region: str = ""
    strategy: dict[str, Any] | None = None
    status: str = "new"


class BuyerRequestStatus(BaseModel):
    status: str = Field(..., max_length=40)


@app.post("/api/requests", tags=["Requests"])
def requests_create(payload: BuyerRequestCreate, _api_key: str = Depends(_verify_api_key)):
    request_id = create_request(
        user_id=payload.user_id,
        buyer_inn=payload.buyer_inn,
        buyer_name=payload.buyer_name,
        query_text=payload.query_text,
        quantity=payload.quantity,
        unit=payload.unit,
        quality_threshold=payload.quality_threshold,
        delivery_region=payload.delivery_region,
        strategy=payload.strategy,
        status=payload.status,
        db_path=CFG.service_demo_db,
    )
    return {"request_id": request_id}


@app.get("/api/requests", tags=["Requests"])
def requests_list(user_id: int | None = None, _api_key: str = Depends(_verify_api_key)):
    df = list_requests(user_id=user_id, db_path=CFG.service_demo_db)
    if df.empty:
        return []
    return df.to_dict("records")


@app.post("/api/requests/{request_id}/status", tags=["Requests"])
def requests_set_status(
    request_id: int,
    payload: BuyerRequestStatus,
    _api_key: str = Depends(_verify_api_key),
):
    update_request_status(request_id, payload.status, db_path=CFG.service_demo_db)
    return {"status": "ok"}


class StrategyRecommendRequest(BaseModel):
    query_text: str = Field(..., max_length=2000)
    buyer_inn: str = Field(default="7700000000", max_length=20)
    quantity: float | None = None
    quality_threshold: str | None = None
    use_llm: bool = True


@app.post("/api/strategy/recommend", tags=["Demo / Copilot"])
def strategy_recommend(payload: StrategyRecommendRequest, _api_key: str = Depends(_verify_api_key)):
    from b2b.ui.shared import history_signature, load_history_purchases, load_marketplace_offers

    history_df = load_history_purchases(history_signature())
    offers_df = load_marketplace_offers()
    engine = ProcurementStrategyEngine(
        purchases=history_df,
        supplier_offers=offers_df,
        use_llm=payload.use_llm,
    )
    result = engine.recommend_strategy(
        query_text=payload.query_text,
        buyer_inn=payload.buyer_inn,
        quantity=payload.quantity,
        quality_threshold=payload.quality_threshold,
    )
    import pandas as pd
    if "candidates" in result and isinstance(result["candidates"], pd.DataFrame):
        result["candidates"] = _df_to_json_safe(result["candidates"])
    if "strategy_variants" in result and isinstance(result["strategy_variants"], pd.DataFrame):
        result["strategy_variants"] = _df_to_json_safe(result["strategy_variants"])
    return _json_safe(result)


@app.get("/api/marketplace/offers", tags=["Marketplace"])
def marketplace_offers(active_only: bool | None = None, _api_key: str = Depends(_verify_api_key)):
    df = list_user_offers(active_only=active_only, db_path=CFG.operational_db)
    if df.empty:
        return []
    if "material_properties" in df.columns:
        df = df.drop(columns=["material_properties"])
    return df.to_dict("records")


def _json_safe(obj: Any) -> Any:
    import math as _math
    import numpy as _np
    import pandas as _pd

    if isinstance(obj, _pd.DataFrame):
        return _df_to_json_safe(obj)
    if isinstance(obj, float):
        return None if _math.isnan(obj) or _math.isinf(obj) else obj
    if isinstance(obj, _np.integer):
        return int(obj)
    if isinstance(obj, _np.floating):
        value = float(obj)
        return None if _math.isnan(value) or _math.isinf(value) else value
    if isinstance(obj, (_np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {key: _json_safe(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(item) for item in obj]
    return obj


def _df_to_json_safe(df) -> list[dict]:
    import json as _json

    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    return _json.loads(df.to_json(orient="records", default_handler=str))


@app.get("/api/copilot/snapshot", tags=["Demo / Copilot"])
def copilot_snapshot(source: str, _api_key: str = Depends(_verify_api_key)):
    import pandas as pd

    snapshot = dict(build_source_snapshot(source, uploaded_file=None))
    for key, value in list(snapshot.items()):
        if isinstance(value, pd.DataFrame):
            snapshot[key] = _df_to_json_safe(value)
    return snapshot


@app.get("/api/copilot/metrics", tags=["Demo / Copilot"])
def copilot_metrics(_api_key: str = Depends(_verify_api_key)):
    import pandas as pd

    path = CFG.reports_dir / "marker_metrics.csv"
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return []
    return df.to_dict("records") if not df.empty else []


@app.get("/api/operational/summary", tags=["System"])
def operational_summary(_api_key: str = Depends(_verify_api_key)):
    return summarize_live_data_source(db_path=CFG.operational_db)


@app.get("/api/ingestion/runs", tags=["Ingestion"])
def ingestion_runs(
    limit: int = Query(default=20, ge=1, le=200),
    _api_key: str = Depends(_verify_api_key),
):
    runs = get_ingestion_runs(limit=limit)
    return runs.to_dict("records") if not runs.empty else []


@app.post("/api/ingestion/mock", tags=["Ingestion"])
def ingestion_mock(_admin_key: str = Depends(_verify_admin_key)):
    return ingest_mock_live_data()


@app.post("/api/ingestion/rebuild-index", tags=["Ingestion"])
def ingestion_rebuild_index(_admin_key: str = Depends(_verify_admin_key)):
    return rebuild_retrieval_index()
