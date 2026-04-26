from __future__ import annotations

import logging
import sqlite3
import zipfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .build_interactions import build_marker_interactions
from .config import CFG
from .factorization import BuyerSupplierNMF
from .model_signing import signed_dump
from .recommender import (
    CategoryPopularityRecommender,
    MarkerHybridRecommender,
    MarkerTextRecommender,
)
from .similarity import BM25Similarity, TfidfSimilarity

logger = logging.getLogger(__name__)

_SQLITE_MIN_ROWS: dict[str, dict[str, int]] = {
    "operational_demo.sqlite3": {"supplier_offers": 1},
    "service_demo.sqlite3": {"users": 1},
}

_REQUIRED_MODEL_FILES = (
    "popularity_model.pkl",
    "tfidf_model.pkl",
    "bm25_model.pkl",
    "nmf_model.pkl",
    "hybrid_model.pkl",
)


def _resolved_project_root(project_root: Path | None = None) -> Path:
    return Path(project_root) if project_root is not None else CFG.project_root


def _sqlite_has_min_rows(path: Path, requirements: dict[str, int]) -> bool:
    try:
        conn = sqlite3.connect(path)
    except sqlite3.Error:
        return False

    try:
        for table, min_rows in requirements.items():
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if int(count) < int(min_rows):
                return False
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _should_extract_member(target: Path) -> bool:
    if not target.exists():
        return True
    if target.is_dir():
        return False
    if target.stat().st_size == 0:
        return True
    requirements = _SQLITE_MIN_ROWS.get(target.name)
    if requirements is not None and not _sqlite_has_min_rows(target, requirements):
        return True
    return False


def ensure_packaged_data_unpacked(
    datasets: Iterable[str] = ("processed",),
    project_root: Path | None = None,
) -> dict[str, int]:
    root = _resolved_project_root(project_root)
    data_root = root / "data"
    restored: dict[str, int] = {}

    for dataset in datasets:
        archive_path = data_root / f"{dataset}.zip"
        if not archive_path.exists():
            restored[dataset] = 0
            continue

        extracted_count = 0
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                member_path = Path(member.filename)
                if member.is_dir():
                    continue
                target_path = data_root / member_path
                if not _should_extract_member(target_path):
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target_path.open("wb") as dst:
                    dst.write(src.read())
                extracted_count += 1
        restored[dataset] = extracted_count
        if extracted_count:
            logger.info("Restored %s packaged assets from %s", extracted_count, archive_path)

    return restored


def load_marker_history(
    parquet_path: Path | None = None,
    csv_path: Path | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    ensure_packaged_data_unpacked(datasets=("processed",), project_root=project_root)

    parquet_file = Path(parquet_path) if parquet_path is not None else CFG.marker_purchases_parquet
    csv_file = Path(csv_path) if csv_path is not None else CFG.marker_purchases_csv

    if parquet_file.exists():
        try:
            return pd.read_parquet(parquet_file)
        except (ImportError, ModuleNotFoundError, OSError, ValueError) as exc:
            logger.warning("Failed to read parquet history %s; falling back to CSV: %s", parquet_file, exc)
    if csv_file.exists():
        return pd.read_csv(csv_file)
    return pd.DataFrame()


def marker_models_ready(models_dir: Path | None = None) -> bool:
    directory = Path(models_dir) if models_dir is not None else CFG.marker_models_dir
    return all((directory / filename).exists() for filename in _REQUIRED_MODEL_FILES)


def _choose_nmf_components(interactions: pd.DataFrame, requested: int = 24) -> int:
    buyers = interactions["buyer_inn"].astype(str).nunique()
    suppliers = interactions["supplier_inn"].astype(str).nunique()
    max_components = min(buyers, suppliers)
    if max_components < 2:
        raise ValueError(f"Need at least 2 buyers and 2 suppliers, got buyers={buyers}, suppliers={suppliers}")
    return min(requested, max_components)


def ensure_marker_models_ready() -> bool:
    ensure_packaged_data_unpacked(datasets=("processed",))
    if marker_models_ready():
        return True

    purchases = load_marker_history()
    if purchases.empty or not CFG.marker_items_csv.exists():
        logger.warning("Cannot bootstrap marker models: purchases/items data is missing.")
        return False

    items = pd.read_csv(CFG.marker_items_csv)
    if items.empty:
        logger.warning("Cannot bootstrap marker models: marker_items.csv is empty.")
        return False

    if CFG.marker_interactions_csv.exists():
        interactions = pd.read_csv(CFG.marker_interactions_csv)
    else:
        interactions = build_marker_interactions(purchases)
    interactions_cf = interactions.rename(
        columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"}
    )
    required_cf_cols = {"buyer_inn", "supplier_inn", "n_contracts"}
    interactions_cf = (
        interactions_cf[list(required_cf_cols)].copy()
        if required_cf_cols.issubset(set(interactions_cf.columns))
        else pd.DataFrame(columns=list(required_cf_cols))
    )

    logger.info("Bootstrapping marker models from packaged dataset")
    CFG.marker_models_dir.mkdir(parents=True, exist_ok=True)

    popularity = CategoryPopularityRecommender(
        supplier_col="supplier_inn",
        category_col="okpd2_code",
        region_col="region",
    ).fit(purchases)
    tfidf_model = MarkerTextRecommender(TfidfSimilarity(min_df=2, max_df=0.98, ngram_range=(1, 2))).fit(items)
    bm25_model = MarkerTextRecommender(BM25Similarity(ngram_range=(1, 2), min_df=1)).fit(items)

    signed_dump(popularity, CFG.marker_models_dir / "popularity_model.pkl")
    signed_dump(tfidf_model, CFG.marker_models_dir / "tfidf_model.pkl")
    signed_dump(bm25_model, CFG.marker_models_dir / "bm25_model.pkl")

    if interactions_cf.empty:
        logger.warning("Collaborative interactions are missing; text models were restored without NMF/Hybrid.")
        return False

    nmf_model = BuyerSupplierNMF(
        n_components=_choose_nmf_components(interactions_cf, requested=24),
        random_state=CFG.random_state,
        max_iter=600,
    ).fit(interactions_cf)
    hybrid_model = MarkerHybridRecommender(
        text_model=bm25_model,
        collaborative_model=nmf_model,
        popularity_model=popularity,
        alpha=0.45,
        beta=0.45,
        gamma=0.00,
        filter_seen_collaborative=False,
        secondary_text_model=tfidf_model,
        delta=0.10,
        exact_weights=True,
    ).fit(purchases)

    signed_dump(nmf_model, CFG.marker_models_dir / "nmf_model.pkl")
    signed_dump(hybrid_model, CFG.marker_models_dir / "hybrid_model.pkl")
    return True
