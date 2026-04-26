from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.config import CFG
from b2b.model_signing import signed_load
from b2b.procurement_copilot import (
    build_demo_offer_catalog,
    build_market_offer_catalog_from_history,
    normalize_supplier_offers,
)
from b2b.recommender import CustomerSimilarityRecommender
from b2b.retrieval_service import (
    DATA_SOURCE_DEMO,
    DATA_SOURCE_MOCK,
    DATA_SOURCE_OPERATIONAL,
    DATA_SOURCE_UPLOADED,
    build_source_snapshot,
)
from b2b.live_demo import summarize_live_data_source
from b2b.runtime_assets import ensure_marker_models_ready, ensure_packaged_data_unpacked, load_marker_history
from b2b.uploads import UploadValidationError, persist_uploaded_file

logger = logging.getLogger(__name__)


COPILOT_USER_MODES = ["Guest", "Registered buyer", "Supplier", "Admin"]
COPILOT_SOURCE_OPTIONS = [
    DATA_SOURCE_OPERATIONAL,
    DATA_SOURCE_UPLOADED,
    DATA_SOURCE_MOCK,
    DATA_SOURCE_DEMO,
]


DEFAULT_METRICS = pd.DataFrame(
    [
        {
            "model": "text_bm25",
            "Recall@5": 0.540199,
            "Recall@10": 0.619392,
            "Precision@5": 0.108040,
            "Precision@10": 0.061939,
            "MAP@10": 0.394217,
            "Coverage@10": 0.795376,
            "cold_start_buyers": 0.223584,
            "cold_start_suppliers": 0.462179,
        },
        {
            "model": "text_tfidf",
            "Recall@5": 0.523035,
            "Recall@10": 0.616682,
            "Precision@5": 0.104607,
            "Precision@10": 0.061668,
            "MAP@10": 0.377321,
            "Coverage@10": 0.777457,
            "cold_start_buyers": 0.223584,
            "cold_start_suppliers": 0.462179,
        },
        {
            "model": "hybrid",
            "Recall@5": 0.523035,
            "Recall@10": 0.601626,
            "Precision@5": 0.104607,
            "Precision@10": 0.060163,
            "MAP@10": 0.384281,
            "Coverage@10": 0.743931,
            "cold_start_buyers": 0.223584,
            "cold_start_suppliers": 0.462179,
        },
        {
            "model": "collaborative_nmf",
            "Recall@5": 0.178862,
            "Recall@10": 0.222523,
            "Precision@5": 0.035772,
            "Precision@10": 0.022252,
            "MAP@10": 0.149512,
            "Coverage@10": 0.116185,
            "cold_start_buyers": 0.223584,
            "cold_start_suppliers": 0.462179,
        },
        {
            "model": "popular_baseline",
            "Recall@5": 0.007227,
            "Recall@10": 0.009335,
            "Precision@5": 0.001445,
            "Precision@10": 0.000933,
            "MAP@10": 0.005395,
            "Coverage@10": 0.005780,
            "cold_start_buyers": 0.223584,
            "cold_start_suppliers": 0.462179,
        },
    ]
)


def is_supplier(role: str) -> bool:
    role = str(role or "").lower()
    return role in {"supplier", "both"}


def is_buyer(role: str) -> bool:
    role = str(role or "").lower()
    return role in {"buyer", "both"}


def file_signature(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def history_signature() -> tuple[float, float]:
    return (
        file_signature(CFG.marker_purchases_parquet),
        file_signature(CFG.marker_purchases_csv),
    )


def model_lab_signature() -> tuple[float, ...]:
    return (
        *history_signature(),
        file_signature(CFG.marker_interactions_csv),
        file_signature(CFG.marker_suppliers_csv),
        file_signature(CFG.marker_models_dir / "tfidf_model.pkl"),
        file_signature(CFG.marker_models_dir / "bm25_model.pkl"),
        file_signature(CFG.marker_models_dir / "nmf_model.pkl"),
        file_signature(CFG.marker_models_dir / "hybrid_model.pkl"),
    )


def init_copilot_state() -> None:
    defaults = {
        "copilot_source": DATA_SOURCE_OPERATIONAL,
        "copilot_user_mode": "Guest",
        "copilot_uploaded_marker_path": None,
        "copilot_uploaded_marker_name": None,
        "copilot_result": None,
        "copilot_saved_requests": [],
        "copilot_archived_requests": [],
        "copilot_saved_runs": [],
        "copilot_offer_status_overrides": {},
        "copilot_index_rebuild_status": "Not rebuilt yet",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.get("copilot_source") == DATA_SOURCE_DEMO:
        st.session_state["copilot_source"] = DATA_SOURCE_OPERATIONAL


def persist_uploaded_marker_file(uploaded_file) -> Path | None:
    if uploaded_file is None:
        current_value = st.session_state.get("copilot_uploaded_marker_path")
        return Path(current_value) if current_value else None
    try:
        path = persist_uploaded_file(uploaded_file, prefix="copilot_marker_")
    except UploadValidationError as exc:
        st.error(f"Could not accept the file: {exc}")
        return None
    previous = st.session_state.get("copilot_uploaded_marker_path")
    if previous:
        Path(previous).unlink(missing_ok=True)
    st.session_state["copilot_uploaded_marker_path"] = str(path)
    st.session_state["copilot_uploaded_marker_name"] = uploaded_file.name
    return path


def current_uploaded_marker_path() -> Path | None:
    value = st.session_state.get("copilot_uploaded_marker_path")
    if not value:
        return None
    path = Path(value)
    return path if path.exists() else None


def copilot_mode_profile(mode: str, user: dict) -> dict:
    profiles = {
        "Guest": {
            "buyer_inn": "7700000000",
            "company_name": "Guest workspace",
            "supplier_inn": "",
            "supplier_name": "",
        },
        "Registered buyer": {
            "buyer_inn": user.get("inn") or "7700000000",
            "company_name": user.get("company_name") or "Demo Buyer",
            "supplier_inn": "",
            "supplier_name": "",
        },
        "Supplier": {
            "buyer_inn": user.get("inn") or "7700000000",
            "company_name": user.get("company_name") or 'System Partner LLC',
            "supplier_inn": user.get("inn") or "7701234567",
            "supplier_name": user.get("company_name") or 'System Partner LLC',
        },
        "Admin": {
            "buyer_inn": user.get("inn") or "7700000000",
            "company_name": "Admin console",
            "supplier_inn": "",
            "supplier_name": "",
        },
    }
    return profiles.get(mode, profiles["Guest"])


def get_copilot_snapshot() -> dict:
    source = st.session_state.get("copilot_source", DATA_SOURCE_OPERATIONAL)
    uploaded_path = current_uploaded_marker_path()
    if source == DATA_SOURCE_UPLOADED and uploaded_path is not None:
        return build_source_snapshot(source, uploaded_file=uploaded_path)
    try:
        snapshot = api_client.copilot_snapshot(source)
    except APIError:
        if source == DATA_SOURCE_UPLOADED:
            return {"source_label": source, "offers_table": pd.DataFrame(), "metadata": {}}
        snapshot = build_source_snapshot(source, uploaded_file=None)
    offers = snapshot.get("offers_table")
    if isinstance(offers, list):
        snapshot["offers_table"] = pd.DataFrame(offers)
    elif not isinstance(offers, pd.DataFrame):
        snapshot["offers_table"] = pd.DataFrame()
    return snapshot


def get_operational_summary() -> dict:
    try:
        return api_client.operational_summary()
    except APIError:
        return summarize_live_data_source(db_path=CFG.operational_db)


def normalize_offers_for_ui(snapshot: dict) -> pd.DataFrame:
    offers = snapshot.get("offers_table", pd.DataFrame()).copy()
    if offers.empty:
        return offers
    if "offer_id" not in offers.columns:
        if "id" in offers.columns:
            offers["offer_id"] = offers["id"].astype(str)
        else:
            offers["offer_id"] = offers.index.astype(str)
    if "offer_title" not in offers.columns and "product_name" in offers.columns:
        offers["offer_title"] = offers["product_name"]
    if "offer_description" not in offers.columns and "description" in offers.columns:
        offers["offer_description"] = offers["description"]
    if "category" not in offers.columns:
        offers["category"] = offers["material"] if "material" in offers.columns else ""
    if "price" not in offers.columns and "price_per_unit" in offers.columns:
        offers["price"] = pd.to_numeric(offers["price_per_unit"], errors="coerce")
    if "delivery_days" not in offers.columns and "lead_days" in offers.columns:
        offers["delivery_days"] = pd.to_numeric(offers["lead_days"], errors="coerce")
    if "is_active" not in offers.columns:
        offers["is_active"] = True
    if "source" not in offers.columns:
        offers["source"] = snapshot.get("source_label", "")
    if "last_seen_at" not in offers.columns:
        offers["last_seen_at"] = None
    if "logistics_score" not in offers.columns:
        offers["logistics_score"] = None
    if "quality_score" not in offers.columns:
        offers["quality_score"] = None
    if "is_proxy_offer" not in offers.columns:
        offers["is_proxy_offer"] = False
    return offers


def material_properties_text(value: object) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key}: {val}" for key, val in value.items() if val not in [None, ""]) or "—"
    if isinstance(value, str) and value.strip():
        return value
    return "—"


def offer_status_value(row: pd.Series, source_label: str) -> bool:
    if source_label == DATA_SOURCE_OPERATIONAL and "id" in row:
        return bool(int(row.get("is_active", 1)))
    key = f"{source_label}:{row.get('offer_id', row.name)}"
    overrides = st.session_state["copilot_offer_status_overrides"]
    if key in overrides:
        return bool(overrides[key])
    return bool(row.get("is_active", True))


def set_offer_status(row: pd.Series, source_label: str, is_active: bool) -> None:
    if source_label in (DATA_SOURCE_OPERATIONAL, DATA_SOURCE_DEMO) and "id" in row and pd.notna(row.get("id")):
        try:
            api_client.set_offer_active(int(row["id"]), is_active)
            return
        except APIError as exc:
            st.error(f"Could not update the offer: {exc}")
            return
    key = f"{source_label}:{row.get('offer_id', row.name)}"
    st.session_state["copilot_offer_status_overrides"][key] = bool(is_active)


def demo_data_status() -> list[tuple[str, str, str]]:
    ensure_packaged_data_unpacked(datasets=("processed",))
    checks = [
        (
            "Marker history (parquet/csv)",
            CFG.marker_purchases_parquet.exists() or CFG.marker_purchases_csv.exists(),
            "AI Strategy and Copilot will use the built-in demo catalog only. "
            "To rebuild the full history: `python run_pipeline.py`.",
        ),
        (
            "Marker ML models",
            CFG.marker_models_dir.exists() and any(CFG.marker_models_dir.glob("*.pkl")),
            "Model Lab will fall back to built-in default metrics. "
            "To train the models: `python scripts/08_train_and_save_models.py`.",
        ),
        (
            "Supplier offers CSV",
            CFG.supplier_offers_csv.exists(),
            "The supplier catalog is empty, so the hardcoded demo catalog is used. "
            "To generate it: `python scripts/10_prepare_service_demo.py`.",
        ),
    ]
    return [("warning", label, hint) for label, present, hint in checks if not present]


def load_copilot_metrics() -> pd.DataFrame:
    path = CFG.reports_dir / "marker_metrics.csv"
    if not path.exists():
        return DEFAULT_METRICS.copy()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.exception("Failed to read marker_metrics.csv at %s", path)
        st.warning(
            f"Could not read `{path.name}`. Showing built-in default metrics instead. "
            f"Reason: {exc}"
        )
        return DEFAULT_METRICS.copy()


@st.cache_data(show_spinner=False)
def load_history_purchases(_signature: tuple[float, float]) -> pd.DataFrame:
    try:
        return load_marker_history()
    except (ImportError, ModuleNotFoundError, OSError, ValueError) as exc:
        logger.exception("Failed to load marker history")
        st.warning(
            f"Could not load procurement history ({exc.__class__.__name__}). "
            "Trying the built-in fallback."
        )
        return pd.DataFrame()


def load_marketplace_offers() -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    try:
        api_offers = pd.DataFrame(api_client.marketplace_offers(active_only=True))
    except APIError:
        api_offers = pd.DataFrame()
    if not api_offers.empty:
        pieces.append(normalize_supplier_offers(api_offers))

    if CFG.supplier_offers_csv.exists():
        file_offers = pd.read_csv(CFG.supplier_offers_csv)
        pieces.append(normalize_supplier_offers(file_offers))

    demo_offers = build_demo_offer_catalog()
    if not demo_offers.empty:
        pieces.append(demo_offers)

    history = load_history_purchases(history_signature())
    if not history.empty:
        pieces.append(build_market_offer_catalog_from_history(history))

    if not pieces:
        return pd.DataFrame()

    offers = pd.concat(pieces, ignore_index=True)
    offers = offers.drop_duplicates(
        subset=["supplier_inn", "product_name", "material", "unit", "price_per_unit"],
        keep="first",
    ).reset_index(drop=True)
    return offers


def load_signed_model(filename: str):
    path = CFG.marker_models_dir / filename
    return signed_load(path) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_model_lab_stack(_signature: tuple[float, ...]):
    ensure_packaged_data_unpacked(datasets=("processed",))
    ensure_marker_models_ready()
    purchases = load_history_purchases(history_signature())
    interactions = (
        pd.read_csv(CFG.marker_interactions_csv) if CFG.marker_interactions_csv.exists() else pd.DataFrame()
    )
    suppliers = pd.read_csv(CFG.marker_suppliers_csv) if CFG.marker_suppliers_csv.exists() else pd.DataFrame()
    tfidf_model = load_signed_model("tfidf_model.pkl")
    bm25_model = load_signed_model("bm25_model.pkl")
    nmf_model = load_signed_model("nmf_model.pkl")
    hybrid_model = load_signed_model("hybrid_model.pkl")
    if not interactions.empty:
        interactions_cf = interactions.rename(columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"})
        knn_model = CustomerSimilarityRecommender(top_neighbors=8).fit(
            interactions_cf[["buyer_inn", "supplier_inn", "n_contracts"]]
        )
    else:
        knn_model = None
    return purchases, interactions, suppliers, tfidf_model, bm25_model, nmf_model, knn_model, hybrid_model
