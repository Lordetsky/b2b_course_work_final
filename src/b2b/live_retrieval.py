from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CFG
from .live_normalization import normalize_text
from .model_signing import signed_dump, signed_load
from .operational_db import list_active_supplier_offers
from .similarity import BM25Similarity


@dataclass
class LiveIndexSnapshot:
    built_at: str
    offers: pd.DataFrame
    retriever: Any


class LiveSupplierRetrievalService:
    def __init__(
        self,
        db_path: Path | None = None,
        index_path: Path | None = None,
    ) -> None:
        self.db_path = db_path or CFG.operational_db
        self.index_path = index_path or CFG.live_retrieval_index_path
        self.retriever = None
        self.offers_df = pd.DataFrame()

    @staticmethod
    def _build_search_text(offers_df: pd.DataFrame) -> pd.Series:
        return (
            offers_df["offer_title"].fillna("").astype(str)
            + " | "
            + offers_df["offer_description"].fillna("").astype(str)
            + " | "
            + offers_df["category"].fillna("").astype(str)
            + " | "
            + offers_df["region"].fillna("").astype(str)
            + " | "
            + offers_df["supplier_name"].fillna("").astype(str)
        )

    def rebuild_index(self) -> dict[str, Any]:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        offers = list_active_supplier_offers(db_path=self.db_path)
        if offers.empty:
            self.retriever = None
            self.offers_df = offers
            signed_dump(
                {"built_at": pd.Timestamp.now(tz="UTC").isoformat(), "offers": offers, "retriever": None},
                self.index_path,
            )
            return {"offers_indexed": 0, "index_path": str(self.index_path)}

        items = offers.copy()
        items["item_id"] = items["id"].astype(str)
        items["item_text"] = self._build_search_text(items)
        retriever = BM25Similarity(ngram_range=(1, 2), min_df=1).fit(items, text_col="item_text", id_col="item_id")

        self.retriever = retriever
        self.offers_df = items
        signed_dump(
            {
                "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "offers": items,
                "retriever": retriever,
            },
            self.index_path,
        )
        return {"offers_indexed": int(len(items)), "index_path": str(self.index_path)}

    def _ensure_index(self) -> None:
        if self.retriever is not None and not self.offers_df.empty:
            return
        if self.index_path.exists():
            payload = signed_load(self.index_path)
            self.retriever = payload.get("retriever")
            self.offers_df = payload.get("offers", pd.DataFrame())
            return
        self.rebuild_index()

    def search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        self._ensure_index()
        if self.offers_df.empty:
            return pd.DataFrame()
        if not str(query or "").strip():
            fallback = self.offers_df.copy().head(top_k)
            fallback["retrieval_score"] = 0.0
            return fallback.reset_index(drop=True)
        if self.retriever is None:
            return pd.DataFrame()

        neighbors = self.retriever.query_similar_text(str(query), top_k=max(top_k * 5, 50))
        if neighbors.empty:
            return pd.DataFrame()

        recs = neighbors.rename(columns={"item_id": "id", "similarity": "retrieval_score"})
        recs["id"] = pd.to_numeric(recs["id"], errors="coerce")
        merged = self.offers_df.merge(recs, on="id", how="inner")
        merged = merged.sort_values(["retrieval_score", "last_seen_at"], ascending=[False, False])
        return merged.head(top_k).reset_index(drop=True)

    def search_by_filters(
        self,
        query: str,
        category: str | None = None,
        region: str | None = None,
        top_k: int = 10,
    ) -> pd.DataFrame:
        base = self.search(query, top_k=max(top_k * 5, 50))
        if base.empty:
            self._ensure_index()
            base = self.offers_df.copy()
            base["retrieval_score"] = 0.0

        category_norm = normalize_text(category)
        region_norm = normalize_text(region)

        if category_norm:
            base = base[
                base["category"].fillna("").astype(str).map(normalize_text).map(
                    lambda value: category_norm in value or value in category_norm
                )
            ].copy()
        if region_norm:
            base = base[
                base["region"].fillna("").astype(str).map(normalize_text).map(
                    lambda value: region_norm in value or value in region_norm
                )
            ].copy()

        return base.sort_values(["retrieval_score", "last_seen_at"], ascending=[False, False]).head(top_k).reset_index(drop=True)
