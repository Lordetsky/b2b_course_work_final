from __future__ import annotations

from pathlib import Path

import pandas as pd

from b2b.live_demo import list_live_marketplace_offers, run_live_demo_query, summarize_live_data_source
from b2b.live_ingestion import ingest_from_connector
from b2b.live_retrieval import LiveSupplierRetrievalService
from b2b.operational_db import init_operational_db, list_active_supplier_offers, list_ingestion_runs
from b2b.procurement_connectors import MockLiveConnector


def test_mock_live_ingestion_and_search(tmp_path: Path):
    db_path = tmp_path / "operational.sqlite3"
    index_path = tmp_path / "live_index.joblib"
    init_operational_db(db_path)

    summary = ingest_from_connector(MockLiveConnector(), source="mock", db_path=db_path)
    assert summary.status == "success"
    assert summary.inserted_count > 0

    offers = list_active_supplier_offers(db_path=db_path)
    assert not offers.empty
    assert {"offer_title", "supplier_name", "price"}.issubset(set(offers.columns))

    service = LiveSupplierRetrievalService(db_path=db_path, index_path=index_path)
    rebuild = service.rebuild_index()
    assert rebuild["offers_indexed"] >= 1

    results = service.search("сопровождение 1С", top_k=5)
    assert not results.empty
    assert "retrieval_score" in results.columns


def test_live_demo_query_returns_candidates(tmp_path: Path):
    db_path = tmp_path / "operational.sqlite3"
    init_operational_db(db_path)
    ingest_from_connector(MockLiveConnector(), source="mock", db_path=db_path)

    result = run_live_demo_query(
        query_text="Нужно сопровождение 1С 10 шт, важны цена и логистика, доставка в Москву",
        buyer_inn="7700000000",
        top_k=5,
        use_llm=False,
        db_path=db_path,
    )
    assert "error" not in result
    assert not result["retrieval_results"].empty


def test_live_summary_and_marketplace_adapter(tmp_path: Path):
    db_path = tmp_path / "operational.sqlite3"
    init_operational_db(db_path)
    ingest_from_connector(MockLiveConnector(), source="mock", db_path=db_path)

    summary = summarize_live_data_source(db_path=db_path)
    assert summary["active_offers"] >= 1
    assert summary["latest_source"] == "mock"

    marketplace = list_live_marketplace_offers(db_path=db_path)
    assert not marketplace.empty
    assert {"product_name", "supplier_name", "price_per_unit"}.issubset(set(marketplace.columns))

    runs = list_ingestion_runs(db_path=db_path)
    assert not runs.empty
