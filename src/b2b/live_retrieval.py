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
        def _match_mask(series: pd.Series, needle: str) -> pd.Series:
            normalized = series.fillna("").astype(str).map(normalize_text)
            return normalized.ne("") & normalized.map(lambda value: needle in value or value == needle)

        base = self.search(query, top_k=max(top_k * 5, 50))
        if base.empty:
            self._ensure_index()
            base = self.offers_df.copy()
            base["retrieval_score"] = 0.0
        full_space = self.offers_df.copy()
        if "retrieval_score" not in full_space.columns:
            full_space["retrieval_score"] = 0.0

        category_norm = normalize_text(category)
        region_norm = normalize_text(region)

        category_candidates = base
        if category_norm:
            category_candidates = base[_match_mask(base["category"], category_norm)].copy()
            if category_candidates.empty and "offer_title" in base.columns:
                title_mask = _match_mask(base["offer_title"], category_norm)
                desc_mask = _match_mask(base.get("offer_description", pd.Series("", index=base.index)), category_norm)
                category_candidates = base[title_mask | desc_mask].copy()
            if category_candidates.empty:
                category_candidates = full_space[_match_mask(full_space["category"], category_norm)].copy()
            if category_candidates.empty and "offer_title" in full_space.columns:
                title_mask = _match_mask(full_space["offer_title"], category_norm)
                desc_mask = _match_mask(
                    full_space.get("offer_description", pd.Series("", index=full_space.index)),
                    category_norm,
                )
                category_candidates = full_space[title_mask | desc_mask].copy()

        region_candidates = category_candidates
        if region_norm:
            region_candidates = category_candidates[_match_mask(category_candidates["region"], region_norm)].copy()
            if region_candidates.empty:
                region_only = base[_match_mask(base["region"], region_norm)].copy()
                if not category_candidates.empty:
                    return category_candidates.sort_values(
                        ["retrieval_score", "last_seen_at"], ascending=[False, False]
                    ).head(top_k).reset_index(drop=True)
                if not region_only.empty:
                    return region_only.sort_values(
                        ["retrieval_score", "last_seen_at"], ascending=[False, False]
                    ).head(top_k).reset_index(drop=True)

        final = region_candidates if not region_candidates.empty else category_candidates if not category_candidates.empty else base
        return final.sort_values(["retrieval_score", "last_seen_at"], ascending=[False, False]).head(top_k).reset_index(drop=True)
