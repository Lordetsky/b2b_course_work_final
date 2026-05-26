from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import CFG
from .live_ingestion import ingest_from_connector
from .live_retrieval import LiveSupplierRetrievalService
from .operational_db import list_ingestion_runs
from .procurement_connectors import MarkerExcelConnector, MockLiveConnector
from .uploads import persist_uploaded_file


def ingest_marker_excel(uploaded_file) -> dict[str, Any]:
    path: Path = persist_uploaded_file(uploaded_file, prefix="b2b_marker_upload_")
    try:
        connector = MarkerExcelConnector(path)
        summary = ingest_from_connector(connector, source="marker_excel", db_path=CFG.operational_db)
        return {**summary.to_dict(), "file_path": str(path)}
    finally:
        path.unlink(missing_ok=True)


def ingest_mock_live_data() -> dict[str, Any]:
    summary = ingest_from_connector(MockLiveConnector(), source="mock", db_path=CFG.operational_db)
    return summary.to_dict()


def rebuild_retrieval_index() -> dict[str, Any]:
    service = LiveSupplierRetrievalService(db_path=CFG.operational_db)
    return service.rebuild_index()


def get_ingestion_runs(limit: int = 20):
    return list_ingestion_runs(db_path=CFG.operational_db, limit=limit)
