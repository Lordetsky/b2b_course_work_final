from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import CFG
from .live_retrieval import LiveSupplierRetrievalService
from .operational_db import list_active_supplier_offers, list_ingestion_runs, table_count
from .procurement_copilot import ProcurementStrategyEngine, normalize_supplier_offers


def operational_offers_to_procurement_catalog(offers_df: pd.DataFrame) -> pd.DataFrame:
    if offers_df is None or offers_df.empty:
        return normalize_supplier_offers(pd.DataFrame())

    raw_catalog = pd.DataFrame(
        {
            "offer_id": offers_df["id"].astype(str).map(lambda x: f"live_offer_{x}"),
            "supplier_inn": offers_df["supplier_inn"].fillna("").astype(str),
            "supplier_name": offers_df["supplier_name"].fillna("").astype(str),
            "product_name": offers_df["offer_title"].fillna("").astype(str),
            "description": offers_df["offer_description"].fillna("").astype(str),
            "material": offers_df["category"].fillna("").astype(str),
            "material_type": offers_df["category"].fillna("").astype(str),
            "category": offers_df["category"].fillna("").astype(str),
            "unit": offers_df["offer_description"].fillna("").astype(str).map(
                lambda value: "pcs" if "кирпич" in value.lower() else "t" if "армат" in value.lower() else ""
            ),
            "price_per_unit": pd.to_numeric(offers_df["price"], errors="coerce"),
            "currency": offers_df["currency"].fillna("RUB").astype(str),
            "available_quantity": 1_000_000.0,
            "min_order_quantity": 0.0,
            "quality_score": pd.to_numeric(offers_df["quality_score"], errors="coerce"),
            "quality_label": "",
            "lead_days": pd.to_numeric(offers_df["delivery_days"], errors="coerce"),
            "region": offers_df["region"].fillna("").astype(str),
            "city": offers_df.get("city", "").fillna("").astype(str) if "city" in offers_df.columns else "",
            "certifications": offers_df.get("certifications", "").fillna("").astype(str) if "certifications" in offers_df.columns else "",
            "use_case": "",
            "frost_resistance": "",
            "strength_grade": "",
            "diameter": "",
            "strength_class": "",
            "source_file": offers_df["source"].fillna("").astype(str),
            "source": offers_df["source"].fillna("").astype(str),
            "last_seen_at": offers_df["last_seen_at"],
            "is_active": offers_df["is_active"],
            "logistics_score": pd.to_numeric(offers_df["logistics_score"], errors="coerce"),
            "material_properties_json": "{}",
        }
    )
    out = normalize_supplier_offers(raw_catalog, source_file="operational_db")
    out["available_quantity"] = pd.to_numeric(out["available_quantity"], errors="coerce").fillna(0.0)
    out.loc[out["available_quantity"] <= 0, "available_quantity"] = 1_000_000.0
    out["lead_days"] = pd.to_numeric(out["lead_days"], errors="coerce").fillna(14.0)
    return out


def list_live_marketplace_offers(db_path: Path | None = None) -> pd.DataFrame:
    offers = list_active_supplier_offers(db_path=db_path or CFG.operational_db)
    return operational_offers_to_procurement_catalog(offers)


def summarize_live_data_source(db_path: Path | None = None) -> dict[str, Any]:
    db = db_path or CFG.operational_db
    runs = list_ingestion_runs(db_path=db, limit=1)
    latest_source = None
    latest_status = None
    if not runs.empty:
        latest_source = runs.iloc[0]["source"]
        latest_status = runs.iloc[0]["status"]
    return {
        "suppliers": table_count("suppliers", db_path=db),
        "buyers": table_count("buyers", db_path=db),
        "contracts": table_count("procurement_contracts", db_path=db),
        "active_offers": len(list_active_supplier_offers(db_path=db)),
        "active_offer_suppliers": int(
            list_active_supplier_offers(db_path=db)["supplier_inn"].fillna("").astype(str).replace("", pd.NA).dropna().nunique()
        ),
        "latest_source": latest_source,
        "latest_status": latest_status,
    }


def run_live_demo_query(
    query_text: str,
    buyer_inn: str,
    top_k: int = 10,
    category: str | None = None,
    region: str | None = None,
    quantity: float | None = None,
    quality_threshold: str | None = None,
    use_llm: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    db = db_path or CFG.operational_db
    retrieval = LiveSupplierRetrievalService(db_path=db)
    offers_df = retrieval.search_by_filters(query_text, category=category, region=region, top_k=max(top_k * 3, 30))
    if offers_df.empty:
        offers_df = retrieval.search(query_text, top_k=max(top_k * 3, 30))
    if offers_df.empty:
        offers_df = list_active_supplier_offers(db_path=db)
    adapted = operational_offers_to_procurement_catalog(offers_df)
    engine = ProcurementStrategyEngine(
        purchases=pd.DataFrame(),
        supplier_offers=adapted,
        use_llm=use_llm,
    )
    result = engine.recommend_strategy(
        query_text=query_text,
        buyer_inn=buyer_inn,
        quantity=quantity,
        quality_threshold=quality_threshold,
    )
    result["retrieval_results"] = offers_df.head(top_k).reset_index(drop=True)
    result["source_mode"] = "live_operational"
    return result
