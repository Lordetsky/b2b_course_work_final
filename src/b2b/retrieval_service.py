from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CFG
from .live_demo import operational_offers_to_procurement_catalog
from .operational_db import init_operational_db, list_supplier_offers
from .procurement_connectors import MarkerExcelConnector, MockLiveConnector
from .procurement_copilot import (
    ProcurementStrategyEngine,
    build_demo_offer_catalog,
    normalize_supplier_offers,
)
from .runtime_assets import ensure_packaged_data_unpacked, load_marker_history

logger = logging.getLogger(__name__)


DATA_SOURCE_DEMO = "Demo dataset"
DATA_SOURCE_OPERATIONAL = "Operational database"
DATA_SOURCE_UPLOADED = "Uploaded Marker export"
DATA_SOURCE_MOCK = "Mock live data"
_DEMO_MATERIAL_TYPES = {"brick", "rebar", "concrete", "cement", "lumber", "metal", "pipe"}
_DEMO_MATERIAL_TERMS = {
    "кирпич",
    "арматур",
    "бетон",
    "цемент",
    "дерев",
    "доск",
    "пиломат",
    "металл",
    "сталь",
    "труб",
}


def _file_signature(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _load_history_purchases() -> pd.DataFrame:
    return load_marker_history()


_ENGINE_CACHE: dict[str, ProcurementStrategyEngine] = {}
_ENGINE_CACHE_KEY: dict[str, str] = {}  # data_source -> hash of catalog
_ENGINE_CACHE_TIME: dict[str, float] = {}  # data_source -> timestamp
_ENGINE_CACHE_TTL = 300  # seconds
_SNAPSHOT_CACHE: dict[str, dict[str, Any]] = {}
_SNAPSHOT_CACHE_KEY: dict[str, tuple[Any, ...]] = {}
_SNAPSHOT_CACHE_TIME: dict[str, float] = {}


def _catalog_hash(catalog: pd.DataFrame) -> str:
    return hashlib.md5(
        pd.util.hash_pandas_object(catalog).values.tobytes()
    ).hexdigest()


def _get_cached_engine(data_source: str, catalog: pd.DataFrame) -> ProcurementStrategyEngine:
    now = time.monotonic()
    key = _catalog_hash(catalog)
    cached_time = _ENGINE_CACHE_TIME.get(data_source, 0.0)

    if (
        data_source in _ENGINE_CACHE
        and _ENGINE_CACHE_KEY.get(data_source) == key
        and (now - cached_time) < _ENGINE_CACHE_TTL
    ):
        return _ENGINE_CACHE[data_source]

    logger.info("Building ProcurementStrategyEngine for source=%s (cache miss)", data_source)
    engine = ProcurementStrategyEngine(
        purchases=_load_history_purchases(),
        supplier_offers=catalog,
        use_llm=False,
    )
    _ENGINE_CACHE[data_source] = engine
    _ENGINE_CACHE_KEY[data_source] = key
    _ENGINE_CACHE_TIME[data_source] = now
    return engine


def _snapshot_signature(source_label: str, uploaded_file: str | Path | None = None) -> tuple[Any, ...]:
    if source_label == DATA_SOURCE_OPERATIONAL:
        return (
            source_label,
            _file_signature(CFG.operational_db),
            _file_signature(CFG.supplier_offers_csv),
            _file_signature(CFG.marker_purchases_csv),
        )
    if source_label == DATA_SOURCE_UPLOADED and uploaded_file:
        path = Path(uploaded_file)
        return (source_label, str(path), _file_signature(path))
    if source_label == DATA_SOURCE_DEMO:
        return (
            source_label,
            _file_signature(CFG.supplier_offers_csv),
            _file_signature(CFG.marker_purchases_csv),
        )
    return (source_label,)


def _cached_snapshot(
    source_label: str,
    signature: tuple[Any, ...],
    builder,
) -> dict[str, Any]:
    now = time.monotonic()
    if (
        source_label in _SNAPSHOT_CACHE
        and _SNAPSHOT_CACHE_KEY.get(source_label) == signature
        and (now - _SNAPSHOT_CACHE_TIME.get(source_label, 0.0)) < _ENGINE_CACHE_TTL
    ):
        return _SNAPSHOT_CACHE[source_label]

    snapshot = builder()
    _SNAPSHOT_CACHE[source_label] = snapshot
    _SNAPSHOT_CACHE_KEY[source_label] = signature
    _SNAPSHOT_CACHE_TIME[source_label] = now
    return snapshot


def _demo_marketplace_offers() -> pd.DataFrame:
    ensure_packaged_data_unpacked(datasets=("processed",))
    pieces: list[pd.DataFrame] = []

    if CFG.supplier_offers_csv.exists():
        raw_offers = pd.read_csv(CFG.supplier_offers_csv)
        searchable = (
            raw_offers.get("category", pd.Series("", index=raw_offers.index)).fillna("").astype(str)
            + " | "
            + raw_offers.get("material_type", pd.Series("", index=raw_offers.index)).fillna("").astype(str)
            + " | "
            + raw_offers.get("material", pd.Series("", index=raw_offers.index)).fillna("").astype(str)
            + " | "
            + raw_offers.get("product_name", pd.Series("", index=raw_offers.index)).fillna("").astype(str)
        ).str.lower()
        mask = (
            raw_offers.get("category", pd.Series("", index=raw_offers.index)).fillna("").astype(str).str.lower().isin(_DEMO_MATERIAL_TYPES)
            | raw_offers.get("material_type", pd.Series("", index=raw_offers.index)).fillna("").astype(str).str.lower().isin(_DEMO_MATERIAL_TYPES)
            | searchable.map(lambda text: any(term in text for term in _DEMO_MATERIAL_TERMS))
        )
        pieces.append(normalize_supplier_offers(raw_offers[mask].copy()))

    demo_offers = build_demo_offer_catalog()
    if not demo_offers.empty:
        pieces.append(demo_offers)

    if not pieces:
        return pd.DataFrame()

    offers = pd.concat(pieces, ignore_index=True)
    return offers.drop_duplicates(
        subset=["supplier_inn", "product_name", "material", "unit", "price_per_unit"],
        keep="first",
    ).reset_index(drop=True)


def _catalog_to_offer_table(catalog: pd.DataFrame, source_label: str) -> pd.DataFrame:
    if catalog is None or catalog.empty:
        return pd.DataFrame(
            columns=[
                "offer_id",
                "supplier_name",
                "supplier_inn",
                "offer_title",
                "offer_description",
                "category",
                "region",
                "price",
                "currency",
                "delivery_days",
                "quality_score",
                "logistics_score",
                "is_active",
                "source",
                "last_seen_at",
                "is_proxy_offer",
            ]
        )

    out = catalog.copy()
    if "offer_title" not in out.columns:
        out["offer_title"] = out["product_name"]
    if "offer_description" not in out.columns:
        out["offer_description"] = out["description"]
    if "category" not in out.columns:
        out["category"] = out["material"] if "material" in out.columns else ""
    if "price" not in out.columns:
        out["price"] = out["price_per_unit"] if "price_per_unit" in out.columns else None
    if "delivery_days" not in out.columns:
        out["delivery_days"] = out["lead_days"] if "lead_days" in out.columns else None
    if "logistics_score" not in out.columns:
        out["logistics_score"] = None
    if "source" not in out.columns:
        out["source"] = source_label
    if "last_seen_at" not in out.columns:
        out["last_seen_at"] = None
    if "is_active" not in out.columns:
        out["is_active"] = True
    if "is_proxy_offer" not in out.columns:
        out["is_proxy_offer"] = False
    out["category"] = out["category"].fillna("").astype(str)
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["delivery_days"] = pd.to_numeric(out["delivery_days"], errors="coerce")
    out["quality_score"] = pd.to_numeric(out.get("quality_score"), errors="coerce")
    out["logistics_score"] = pd.to_numeric(out["logistics_score"], errors="coerce")
    return out[
        [
            "offer_id",
            "supplier_name",
            "supplier_inn",
            "offer_title",
            "offer_description",
            "category",
            "region",
            "price",
            "currency",
            "delivery_days",
            "quality_score",
            "logistics_score",
            "is_active",
            "source",
            "last_seen_at",
            "is_proxy_offer",
        ]
    ].reset_index(drop=True)


def _proxy_offer_from_contract(record: dict[str, Any], row_id: int) -> dict[str, Any]:
    subject = str(record.get("contract_subject") or "").strip()
    category = str(record.get("category") or "").strip()
    region = str(record.get("region") or "").strip()
    parts = [subject]
    if category:
        parts.append(f"Категория: {category}")
    if region:
        parts.append(f"Регион: {region}")
    return {
        "id": row_id,
        "source": record.get("source") or "uploaded",
        "external_id": f"{record.get('external_id')}::proxy_offer",
        "supplier_id": None,
        "supplier_name": record.get("supplier_name"),
        "supplier_inn": record.get("supplier_inn"),
        "offer_title": subject,
        "offer_description": " | ".join([part for part in parts if part]),
        "category": category,
        "region": region,
        "price": record.get("contract_price"),
        "currency": record.get("currency") or "RUB",
        "delivery_days": None,
        "quality_score": None,
        "logistics_score": None,
        "publication_date": record.get("contract_date"),
        "valid_until": None,
        "is_active": 1,
        "last_seen_at": record.get("contract_date"),
        "raw_json": record.get("raw_json"),
    }


def _records_to_operational_like_offers(records: list[dict[str, Any]], source_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    next_id = 1
    for record in records:
        entity_type = str(record.get("entity_type") or "contract").strip().lower()
        if entity_type == "offer":
            rows.append(
                {
                    "id": next_id,
                    "source": source_label,
                    "external_id": record.get("external_id") or f"{source_label}_offer_{next_id}",
                    "supplier_id": None,
                    "supplier_name": record.get("supplier_name"),
                    "supplier_inn": record.get("supplier_inn"),
                    "offer_title": record.get("offer_title"),
                    "offer_description": record.get("offer_description"),
                    "category": record.get("category"),
                    "region": record.get("region"),
                    "price": record.get("price"),
                    "currency": record.get("currency") or "RUB",
                    "delivery_days": record.get("delivery_days"),
                    "quality_score": record.get("quality_score"),
                    "logistics_score": record.get("logistics_score"),
                    "publication_date": record.get("publication_date"),
                    "valid_until": record.get("valid_until"),
                    "is_active": int(bool(record.get("is_active", True))),
                    "last_seen_at": record.get("last_seen_at") or record.get("publication_date"),
                    "raw_json": record.get("raw_json"),
                }
            )
            next_id += 1
        elif entity_type == "contract":
            rows.append(_proxy_offer_from_contract(record, next_id))
            next_id += 1
    return pd.DataFrame(rows)


def _uploaded_or_mock_snapshot(records: list[dict[str, Any]], source_label: str) -> dict[str, Any]:
    offers_table = _records_to_operational_like_offers(records, source_label=source_label)
    procurement_catalog = operational_offers_to_procurement_catalog(offers_table[offers_table["is_active"] == 1].copy())
    return {
        "source_label": source_label,
        "offers_table": offers_table,
        "procurement_catalog": procurement_catalog,
    }


def _build_operational_snapshot(source_label: str) -> dict[str, Any]:
    init_operational_db(CFG.operational_db)
    offers_table = list_supplier_offers(db_path=CFG.operational_db, active_only=None)
    procurement_catalog = operational_offers_to_procurement_catalog(
        offers_table[offers_table["is_active"] == 1].copy() if not offers_table.empty else offers_table
    )
    return {
        "source_label": source_label,
        "offers_table": offers_table,
        "procurement_catalog": procurement_catalog,
    }


def _build_demo_snapshot() -> dict[str, Any]:
    catalog = normalize_supplier_offers(_demo_marketplace_offers())
    return {
        "source_label": DATA_SOURCE_DEMO,
        "offers_table": _catalog_to_offer_table(catalog, source_label=DATA_SOURCE_DEMO),
        "procurement_catalog": catalog,
    }


def build_source_snapshot(data_source: str, uploaded_file: str | Path | None = None) -> dict[str, Any]:
    source_label = str(data_source or DATA_SOURCE_DEMO)
    ensure_packaged_data_unpacked(datasets=("processed",))

    if source_label == DATA_SOURCE_OPERATIONAL:
        return _cached_snapshot(
            source_label,
            _snapshot_signature(source_label),
            lambda: _build_operational_snapshot(source_label),
        )

    if source_label == DATA_SOURCE_UPLOADED and uploaded_file:
        return _cached_snapshot(
            source_label,
            _snapshot_signature(source_label, uploaded_file),
            lambda: _uploaded_or_mock_snapshot(MarkerExcelConnector(uploaded_file).fetch_records(), source_label=source_label),
        )

    if source_label == DATA_SOURCE_UPLOADED:
        return {
            "source_label": source_label,
            "offers_table": pd.DataFrame(),
            "procurement_catalog": pd.DataFrame(),
        }

    if source_label == DATA_SOURCE_MOCK:
        return _uploaded_or_mock_snapshot(MockLiveConnector().fetch_records(), source_label=source_label)

    return _cached_snapshot(
        DATA_SOURCE_DEMO,
        _snapshot_signature(DATA_SOURCE_DEMO),
        _build_demo_snapshot,
    )


def retrieve_supplier_offers(
    parsed_request: dict[str, Any],
    data_source: str,
    top_k: int = 20,
    snapshot: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    current_snapshot = snapshot or build_source_snapshot(data_source)
    catalog = current_snapshot.get("procurement_catalog", pd.DataFrame())
    if catalog is None or catalog.empty:
        return []

    engine = _get_cached_engine(data_source, catalog)
    candidates = engine.search_offers(parsed_request.get("raw_query", ""), parsed_request, top_k=top_k)
    if candidates.empty:
        return []
    region = str(parsed_request.get("delivery_region") or parsed_request.get("region") or "").strip().lower()
    if region and "region" in candidates.columns:
        region_filtered = candidates[
            candidates["region"].fillna("").astype(str).str.lower().str.contains(region, na=False)
        ].copy()
        if not region_filtered.empty:
            candidates = region_filtered
    return candidates.to_dict("records")
