from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(text).strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip("\n").splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells = [
        md(
            """
            # Model Development Lab

            Самодостаточный ноутбук для модельной части проекта.

            Что внутри:

            - работа напрямую с `data/processed/*.csv`
            - quality analytics по датасету
            - обучение и сравнение всех основных моделей проекта
            - legacy / alternate модели в отдельном контуре
            - retrieval и optimizer как отдельные ветки

            Ноутбук специально сделан без зависимости от `app_unified.py` и без необходимости ходить по проекту руками.
            """
        ),
        code(
            """
            from __future__ import annotations

            import math
            import os
            from collections import defaultdict
            from pathlib import Path

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            from sklearn.decomposition import NMF
            from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

            PROJECT_ROOT = Path.cwd()
            if not (PROJECT_ROOT / "data" / "processed").exists() and (PROJECT_ROOT.parent / "data" / "processed").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent

            if not (PROJECT_ROOT / "data" / "processed").exists():
                raise RuntimeError("Open the notebook from the project root or from notebooks/.")

            os.environ.setdefault("MPLBACKEND", "Agg")
            mpl_dir = PROJECT_ROOT / "logs" / "matplotlib"
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

            DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
            REPORTS_DIR = PROJECT_ROOT / "reports"
            FIGURES_DIR = REPORTS_DIR / "figures"
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)

            MARKER_PURCHASES_CSV = DATA_PROCESSED / "marker_purchases.csv"
            MARKER_ITEMS_CSV = DATA_PROCESSED / "marker_items.csv"
            MARKER_INTERACTIONS_CSV = DATA_PROCESSED / "marker_interactions.csv"
            MARKER_SUPPLIERS_CSV = DATA_PROCESSED / "marker_suppliers.csv"
            SUPPLIER_OFFERS_CSV = DATA_PROCESSED / "supplier_offers.csv"
            LIVE_RETRIEVAL_INDEX = DATA_PROCESSED / "live_supplier_retrieval.joblib"

            RANDOM_STATE = 42

            pd.set_option("display.max_columns", 50)
            pd.set_option("display.max_colwidth", 180)
            plt.style.use("ggplot")

            print("Project root:", PROJECT_ROOT)
            print("Processed data:", DATA_PROCESSED)
            """
        ),
        code(
            """
            def matrix_density(interactions: pd.DataFrame, buyer_col: str, supplier_col: str) -> float:
                if interactions.empty:
                    return 0.0
                buyers = interactions[buyer_col].astype(str).nunique()
                suppliers = interactions[supplier_col].astype(str).nunique()
                if buyers == 0 or suppliers == 0:
                    return 0.0
                pairs = interactions[[buyer_col, supplier_col]].astype(str).drop_duplicates().shape[0]
                return float(pairs / (buyers * suppliers))


            def build_marker_interactions(purchases: pd.DataFrame) -> pd.DataFrame:
                if purchases.empty:
                    return pd.DataFrame(
                        columns=[
                            "buyer_id",
                            "supplier_id",
                            "n_contracts",
                            "total_amount",
                            "last_contract_date",
                            "categories",
                            "regions",
                        ]
                    )

                tmp = purchases.copy()
                tmp["buyer_id"] = tmp["customer_inn"].astype(str)
                tmp["supplier_id"] = tmp["supplier_inn"].astype(str)
                tmp["contract_amount"] = tmp["final_price"].fillna(tmp["initial_price"]).astype(float)
                tmp["purchase_date"] = pd.to_datetime(tmp["purchase_date"], errors="coerce")

                def join_unique(series: pd.Series, top_k: int = 10) -> str:
                    values = [str(v) for v in pd.unique(series.dropna()) if str(v).strip()]
                    return " | ".join(values[:top_k])

                grouped = (
                    tmp.groupby(["buyer_id", "supplier_id"], as_index=False)
                    .agg(
                        n_contracts=("purchase_id", "nunique"),
                        total_amount=("contract_amount", "sum"),
                        last_contract_date=("purchase_date", "max"),
                        categories=("okpd2_name", join_unique),
                        regions=("region", join_unique),
                    )
                )
                return grouped


            def global_temporal_split(
                purchases: pd.DataFrame,
                date_col: str = "purchase_date",
                test_share: float = 0.2,
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
                if purchases.empty:
                    return purchases.copy(), purchases.copy()

                df = purchases.copy()
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                df = df.sort_values(date_col).reset_index(drop=True)
                split_idx = max(int(len(df) * (1.0 - test_share)), 1)
                train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
                test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
                return train_df, test_df


            def catalog_coverage_at_k(recs_by_query: dict, catalog_ids: set[str], k: int) -> float:
                if not recs_by_query or not catalog_ids:
                    return 0.0
                recommended = set()
                for recs in recs_by_query.values():
                    recommended.update(str(x) for x in recs[:k])
                return len(recommended & set(map(str, catalog_ids))) / len(set(map(str, catalog_ids)))


            def hit_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
                if not recs_by_query:
                    return 0.0
                hits = 0
                total = 0
                for q, target in target_by_query.items():
                    recs = recs_by_query.get(q, [])
                    if target is None:
                        continue
                    total += 1
                    if target in recs[:k]:
                        hits += 1
                return hits / total if total else 0.0


            def precision_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
                if not target_by_query:
                    return 0.0
                vals = []
                for q, target in target_by_query.items():
                    recs = recs_by_query.get(q, [])[:k]
                    vals.append((1.0 / k) if target in recs and k > 0 else 0.0)
                return float(np.mean(vals)) if vals else 0.0


            def recall_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
                return hit_at_k(recs_by_query, target_by_query, k)


            def mrr_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
                if not target_by_query:
                    return 0.0
                reciprocal_ranks = []
                for q, target in target_by_query.items():
                    if target is None:
                        continue
                    recs = recs_by_query.get(q, [])[:k]
                    rr = 0.0
                    for rank, supplier in enumerate(recs, start=1):
                        if supplier == target:
                            rr = 1.0 / rank
                            break
                    reciprocal_ranks.append(rr)
                return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


            def map_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
                return mrr_at_k(recs_by_query, target_by_query, k)
            """
        ),
        code(
            """
            class TfidfSimilarity:
                def __init__(self, min_df=2, max_df=0.95, ngram_range=(1, 2)):
                    self.vec = TfidfVectorizer(min_df=min_df, max_df=max_df, ngram_range=ngram_range)
                    self.X = None
                    self.item_ids = None
                    self.id_to_idx = None

                def fit(self, items: pd.DataFrame, text_col="item_text", id_col="item_id"):
                    self.item_ids = items[id_col].astype(str).tolist()
                    self.id_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}
                    self.X = self.vec.fit_transform(items[text_col].fillna(""))
                    return self

                def query_similar_text(self, query_text: str, top_k=10):
                    if self.X is None:
                        raise RuntimeError("Call fit() first.")
                    q = self.vec.transform([str(query_text or "")])
                    sims = (self.X @ q.T).toarray().ravel()
                    order = np.argsort(-sims)[:top_k]
                    return pd.DataFrame({
                        "item_id": [self.item_ids[j] for j in order],
                        "similarity": [float(sims[j]) for j in order],
                    })

                def similar_items_masked(self, item_id: str, allowed_ids: set, top_k=50, scan_k=20000):
                    if self.X is None:
                        raise RuntimeError("Call fit() first.")
                    item_id = str(item_id)
                    i = self.id_to_idx.get(item_id)
                    if i is None:
                        return None
                    q = self.X[i]
                    sims = (self.X @ q.T).toarray().ravel()
                    sims[i] = -1.0
                    scan_k = min(scan_k, len(sims))
                    cand_idx = np.argsort(-sims)[:scan_k]
                    out = []
                    for j in cand_idx:
                        iid = self.item_ids[j]
                        if iid in allowed_ids:
                            out.append((iid, float(sims[j])))
                            if len(out) >= top_k:
                                break
                    return pd.DataFrame(out, columns=["item_id", "similarity"])


            class BM25Similarity:
                def __init__(self, k1: float = 1.5, b: float = 0.75, ngram_range=(1, 2), min_df: int = 1):
                    self.k1 = k1
                    self.b = b
                    self.vec = CountVectorizer(min_df=min_df, ngram_range=ngram_range, token_pattern=r"(?u)\\b\\w+\\b")
                    self.X = None
                    self.item_ids = None
                    self.id_to_idx = None
                    self.doc_len = None
                    self.avgdl = None
                    self.idf = None

                def fit(self, items: pd.DataFrame, text_col="item_text", id_col="item_id"):
                    texts = items[text_col].fillna("").astype(str).tolist()
                    self.item_ids = items[id_col].astype(str).tolist()
                    self.id_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}
                    self.X = self.vec.fit_transform(texts).astype(np.float32)
                    self.doc_len = np.asarray(self.X.sum(axis=1)).ravel()
                    self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
                    df = np.asarray((self.X > 0).sum(axis=0)).ravel()
                    n_docs = max(self.X.shape[0], 1)
                    self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    return self

                def _score_query_vector(self, q_vec) -> np.ndarray:
                    if self.X is None:
                        raise RuntimeError("Call fit() first.")
                    q_idx = q_vec.indices
                    if len(q_idx) == 0:
                        return np.zeros(self.X.shape[0], dtype=np.float32)
                    X_sub = self.X[:, q_idx].toarray()
                    q_tf = q_vec.data.astype(np.float32)
                    idf = self.idf[q_idx].astype(np.float32)
                    denom = X_sub + self.k1 * (1.0 - self.b + self.b * (self.doc_len[:, None] / max(self.avgdl, 1e-9)))
                    numer = X_sub * (self.k1 + 1.0)
                    scores = ((numer / np.maximum(denom, 1e-9)) * idf[None, :] * q_tf[None, :]).sum(axis=1)
                    return scores

                def query_similar_text(self, query_text: str, top_k=10):
                    q_vec = self.vec.transform([str(query_text or "")])
                    scores = self._score_query_vector(q_vec[0])
                    order = np.argsort(-scores)[:top_k]
                    return pd.DataFrame({
                        "item_id": [self.item_ids[j] for j in order],
                        "similarity": [float(scores[j]) for j in order],
                    })

                def similar_items_masked(self, item_id: str, allowed_ids: set, top_k=50, scan_k=20000):
                    item_id = str(item_id)
                    idx = self.id_to_idx.get(item_id)
                    if idx is None:
                        return None
                    q_vec = self.X[idx]
                    scores = self._score_query_vector(q_vec)
                    scores[idx] = -1.0
                    scan_k = min(scan_k, len(scores))
                    cand_idx = np.argsort(-scores)[:scan_k]
                    out = []
                    for j in cand_idx:
                        iid = self.item_ids[j]
                        if iid in allowed_ids:
                            out.append((iid, float(scores[j])))
                            if len(out) >= top_k:
                                break
                    return pd.DataFrame(out, columns=["item_id", "similarity"])


            class BertSimilarity:
                def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
                    from sentence_transformers import SentenceTransformer
                    self.model = SentenceTransformer(model_name)
                    self.X = None
                    self.item_ids = None
                    self.id_to_idx = None

                def fit(self, items: pd.DataFrame, text_col="item_text", id_col="item_id"):
                    self.item_ids = items[id_col].astype(str).tolist()
                    self.id_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}
                    texts = items[text_col].fillna("").tolist()
                    self.X = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
                    self.model = None
                    return self

                def similar_items_masked(self, item_id: str, allowed_ids: set, top_k=50, scan_k=20000):
                    from sklearn.metrics.pairwise import cosine_similarity
                    if self.X is None:
                        raise RuntimeError("Call fit() first.")
                    item_id = str(item_id)
                    i = self.id_to_idx.get(item_id)
                    if i is None:
                        return None
                    q = self.X[i:i+1]
                    sims = cosine_similarity(q, self.X)[0]
                    sims[i] = -1.0
                    scan_k = min(scan_k, len(sims))
                    cand_idx = np.argsort(-sims)[:scan_k]
                    out = []
                    for j in cand_idx:
                        iid = self.item_ids[j]
                        if iid in allowed_ids:
                            out.append((iid, float(sims[j])))
                            if len(out) >= top_k:
                                break
                    return pd.DataFrame(out, columns=["item_id", "similarity"])
            """
        ),
        code(
            """
            class BuyerSupplierNMF:
                def __init__(self, n_components=10, random_state=42, max_iter=500):
                    self.n_components = n_components
                    self.random_state = random_state
                    self.max_iter = max_iter
                    self.model = NMF(
                        n_components=n_components,
                        init="nndsvda",
                        random_state=random_state,
                        max_iter=max_iter,
                        alpha_W=0.0,
                        alpha_H=0.0,
                        l1_ratio=0.0,
                    )
                    self.W = None
                    self.H = None
                    self.buyers = None
                    self.suppliers = None
                    self.buyer_to_idx = None
                    self.supplier_to_idx = None
                    self.X = None

                @staticmethod
                def build_matrix(interactions: pd.DataFrame, weight_col: str | None = None) -> tuple[np.ndarray, list[str], list[str]]:
                    df = interactions.copy()
                    buyer_col = "buyer_inn" if "buyer_inn" in df.columns else "buyer_id"
                    supplier_col = "supplier_inn" if "supplier_inn" in df.columns else "supplier_id"
                    df[buyer_col] = df[buyer_col].astype(str)
                    df[supplier_col] = df[supplier_col].astype(str)
                    buyers = sorted(df[buyer_col].unique().tolist())
                    suppliers = sorted(df[supplier_col].unique().tolist())
                    b2i = {b: i for i, b in enumerate(buyers)}
                    s2i = {s: j for j, s in enumerate(suppliers)}
                    X = np.zeros((len(buyers), len(suppliers)), dtype=np.float32)
                    if weight_col is None:
                        for candidate in ["n_contracts", "weight"]:
                            if candidate in df.columns:
                                weight_col = candidate
                                break
                    weights = df[weight_col].fillna(1.0).astype(float).values if weight_col in df.columns else np.ones(len(df), dtype=np.float32)
                    for b, s, w in zip(df[buyer_col].values, df[supplier_col].values, weights):
                        X[b2i[b], s2i[s]] += float(w)
                    return X, buyers, suppliers

                def fit(self, interactions: pd.DataFrame):
                    X, buyers, suppliers = self.build_matrix(interactions)
                    self.X = X
                    self.buyers = buyers
                    self.suppliers = suppliers
                    self.buyer_to_idx = {b: i for i, b in enumerate(buyers)}
                    self.supplier_to_idx = {s: j for j, s in enumerate(suppliers)}
                    self.W = self.model.fit_transform(X)
                    self.H = self.model.components_.copy()
                    return self

                def recommend_for_buyer(self, buyer_inn: str, top_k=10, filter_seen=True) -> pd.DataFrame:
                    buyer_inn = str(buyer_inn)
                    i = self.buyer_to_idx.get(buyer_inn)
                    if i is None:
                        return pd.DataFrame(columns=["supplier_inn", "score", "seen_in_train"])
                    scores = self.W[i] @ self.H
                    seen = (self.X[i] > 0) if (self.X is not None) else np.zeros_like(scores, dtype=bool)
                    df = pd.DataFrame({
                        "supplier_inn": self.suppliers,
                        "score": scores.astype(float),
                        "seen_in_train": seen.astype(int),
                    })
                    if filter_seen:
                        df = df[df["seen_in_train"] == 0]
                    return df.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


            class CustomerSimilarityRecommender:
                def __init__(self, top_neighbors: int = 5, popularity_weight: float = 0.05):
                    self.top_neighbors = top_neighbors
                    self.popularity_weight = popularity_weight
                    self.buyers = []
                    self.suppliers = []
                    self.buyer_to_idx = {}
                    self.supplier_to_idx = {}
                    self.binary_matrix = None
                    self.buyer_vectors = None
                    self.supplier_popularity = None
                    self.seen_suppliers = {}

                def fit(self, interactions: pd.DataFrame):
                    df = interactions.copy()
                    df["buyer_inn"] = df["buyer_inn"].astype(str)
                    df["supplier_inn"] = df["supplier_inn"].astype(str)
                    self.buyers = sorted(df["buyer_inn"].unique().tolist())
                    self.suppliers = sorted(df["supplier_inn"].unique().tolist())
                    self.buyer_to_idx = {b: i for i, b in enumerate(self.buyers)}
                    self.supplier_to_idx = {s: j for j, s in enumerate(self.suppliers)}
                    matrix = np.zeros((len(self.buyers), len(self.suppliers)), dtype=np.float32)
                    seen = {b: set() for b in self.buyers}
                    for _, row in df.iterrows():
                        bi = self.buyer_to_idx[row["buyer_inn"]]
                        si = self.supplier_to_idx[row["supplier_inn"]]
                        matrix[bi, si] = 1.0
                        seen[row["buyer_inn"]].add(row["supplier_inn"])
                    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self.binary_matrix = matrix
                    self.buyer_vectors = matrix / norms
                    self.supplier_popularity = matrix.sum(axis=0)
                    self.seen_suppliers = seen
                    return self

                def recommend_for_buyer(self, buyer_inn: str, top_k: int = 10, filter_seen: bool = True) -> pd.DataFrame:
                    buyer_inn = str(buyer_inn)
                    if self.binary_matrix is None:
                        return pd.DataFrame(columns=["supplier_inn", "score", "seen_in_train"])
                    bi = self.buyer_to_idx.get(buyer_inn)
                    if bi is None:
                        scores = self.supplier_popularity.copy()
                    else:
                        sims = self.buyer_vectors @ self.buyer_vectors[bi]
                        sims[bi] = 0.0
                        if self.top_neighbors and self.top_neighbors < len(sims):
                            top_idx = np.argsort(-sims)[: self.top_neighbors]
                            masked = np.zeros_like(sims)
                            masked[top_idx] = sims[top_idx]
                            sims = masked
                        scores = sims @ self.binary_matrix + self.popularity_weight * self.supplier_popularity
                    seen = self.seen_suppliers.get(buyer_inn, set())
                    out = pd.DataFrame({
                        "supplier_inn": self.suppliers,
                        "score": scores.astype(float),
                        "seen_in_train": [1 if s in seen else 0 for s in self.suppliers],
                    })
                    if filter_seen:
                        out = out[out["seen_in_train"] == 0]
                    return out.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


            class CategoryPopularityRecommender:
                def __init__(self, supplier_col: str = "supplier_id", category_col: str = "okpd2_code", region_col: str = "region"):
                    self.supplier_col = supplier_col
                    self.category_col = category_col
                    self.region_col = region_col
                    self.stats = None

                def fit(self, purchases: pd.DataFrame):
                    if purchases.empty:
                        self.stats = pd.DataFrame(columns=[self.supplier_col, self.category_col, self.region_col, "n_contracts", "total_amount"])
                        return self
                    tmp = purchases.copy()
                    tmp["contract_amount"] = tmp["final_price"].fillna(tmp["initial_price"]).fillna(0.0)
                    grouped = (
                        tmp.groupby([self.supplier_col, self.category_col, self.region_col], dropna=False, as_index=False)
                        .agg(
                            n_contracts=("purchase_id", "nunique"),
                            total_amount=("contract_amount", "sum"),
                        )
                    )
                    self.stats = grouped
                    return self

                def recommend(self, query_row: dict | pd.Series, top_k: int = 10) -> pd.DataFrame:
                    if self.stats is None or self.stats.empty:
                        return pd.DataFrame(columns=["supplier_id", "score", "category_support", "region_support", "popularity_score"])
                    category = str(query_row.get(self.category_col, "") or "")
                    region = str(query_row.get(self.region_col, "") or "")
                    tmp = self.stats.copy()
                    tmp["category_match"] = (tmp[self.category_col].fillna("").astype(str) == category).astype(float)
                    tmp["region_match"] = (tmp[self.region_col].fillna("").astype(str) == region).astype(float)
                    tmp["popularity_score"] = tmp["n_contracts"].astype(float) + 0.000001 * tmp["total_amount"].astype(float)
                    tmp["score"] = 1.5 * tmp["category_match"] + 0.5 * tmp["region_match"] + tmp["popularity_score"]
                    out = (
                        tmp.groupby(self.supplier_col, as_index=False)
                        .agg(
                            score=("score", "sum"),
                            category_support=("category_match", "sum"),
                            region_support=("region_match", "sum"),
                            popularity_score=("popularity_score", "sum"),
                        )
                        .rename(columns={self.supplier_col: "supplier_id"})
                        .sort_values(["score", "popularity_score"], ascending=False)
                        .head(top_k)
                        .reset_index(drop=True)
                    )
                    return out
            """
        ),
        code(
            """
            class MarkerTextRecommender:
                def __init__(self, sim_model, item_col: str = "item_id", supplier_col: str = "supplier_id"):
                    self.sim = sim_model
                    self.item_col = item_col
                    self.supplier_col = supplier_col
                    self.items = None
                    self.covered_items = set()
                    self.item_to_rows = {}

                def fit(self, items: pd.DataFrame, text_col: str = "item_text"):
                    tmp = items.copy()
                    tmp[self.item_col] = tmp[self.item_col].astype(str)
                    tmp[self.supplier_col] = tmp[self.supplier_col].astype(str)
                    tmp[text_col] = tmp[text_col].fillna("").astype(str)
                    self.sim.fit(tmp, text_col=text_col, id_col=self.item_col)
                    self.items = tmp
                    self.covered_items = set(tmp[self.item_col].tolist())
                    self.item_to_rows = {
                        item_id: grp.to_dict("records")
                        for item_id, grp in tmp.groupby(self.item_col)
                    }
                    return self

                def _aggregate_suppliers(self, neighbors: pd.DataFrame, top_k: int) -> pd.DataFrame:
                    if neighbors is None or neighbors.empty:
                        return pd.DataFrame(columns=["supplier_id", "score", "support_items", "example_purchase_ids"])
                    supplier_score = defaultdict(float)
                    supplier_support = defaultdict(int)
                    supplier_purchase_ids = defaultdict(list)
                    for _, row in neighbors.iterrows():
                        item_id = str(row["item_id"])
                        similarity = float(row["similarity"])
                        for item_row in self.item_to_rows.get(item_id, []):
                            supplier_id = str(item_row.get(self.supplier_col, ""))
                            if not supplier_id:
                                continue
                            supplier_score[supplier_id] += similarity
                            supplier_support[supplier_id] += 1
                            purchase_id = str(item_row.get("purchase_id", ""))
                            if purchase_id and purchase_id not in supplier_purchase_ids[supplier_id]:
                                supplier_purchase_ids[supplier_id].append(purchase_id)
                    out = pd.DataFrame({
                        "supplier_id": list(supplier_score.keys()),
                        "score": list(supplier_score.values()),
                    })
                    if out.empty:
                        return pd.DataFrame(columns=["supplier_id", "score", "support_items", "example_purchase_ids"])
                    out["support_items"] = out["supplier_id"].map(supplier_support)
                    out["example_purchase_ids"] = out["supplier_id"].map(
                        lambda x: " | ".join(supplier_purchase_ids.get(x, [])[:5])
                    )
                    return out.sort_values(["score", "support_items"], ascending=False).head(top_k).reset_index(drop=True)

                def recommend_from_text(self, query_text: str, top_k: int = 10, top_k_neighbors: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
                    neighbors = self.sim.query_similar_text(query_text, top_k=top_k_neighbors)
                    neighbors = neighbors[neighbors["item_id"].astype(str).isin(self.covered_items)].reset_index(drop=True)
                    return self._aggregate_suppliers(neighbors, top_k=top_k), neighbors


            class MarkerHybridRecommender:
                def __init__(self, text_model, collaborative_model, popularity_model, alpha: float = 0.45, beta: float = 0.4, gamma: float = 0.15):
                    self.text_model = text_model
                    self.collaborative_model = collaborative_model
                    self.popularity_model = popularity_model
                    self.alpha = alpha
                    self.beta = beta
                    self.gamma = gamma
                    self.supplier_meta = {}
                    self.min_text_gate = 0.08
                    self.min_collab_gate = 0.35

                def fit(self, purchases: pd.DataFrame):
                    if purchases.empty:
                        self.supplier_meta = {}
                        return self
                    tmp = purchases[["supplier_inn", "supplier_name"]].dropna().drop_duplicates()
                    self.supplier_meta = {
                        str(row["supplier_inn"]): str(row["supplier_name"])
                        for _, row in tmp.iterrows()
                    }
                    return self

                @staticmethod
                def _normalize_scores(df: pd.DataFrame, col: str) -> dict:
                    if df.empty or col not in df.columns:
                        return {}
                    values = df[col].astype(float)
                    max_value = float(values.max()) if len(values) else 0.0
                    if max_value <= 0:
                        max_value = 1.0
                    return dict(zip(df.iloc[:, 0].astype(str), (values / max_value).tolist()))

                def recommend(self, query_row: dict | pd.Series, query_text: str, buyer_id: str, top_k: int = 10) -> pd.DataFrame:
                    text_recs, _ = self.text_model.recommend_from_text(query_text, top_k=top_k * 5, top_k_neighbors=50)
                    pop_recs = self.popularity_model.recommend(query_row, top_k=top_k * 5)
                    collab_df = self.collaborative_model.recommend_for_buyer(str(buyer_id), top_k=top_k * 5, filter_seen=True)
                    if "supplier_inn" in collab_df.columns:
                        collab_df = collab_df.rename(columns={"supplier_inn": "supplier_id", "seen_in_train": "collab_seen_in_train"})
                    text_scores = self._normalize_scores(text_recs[["supplier_id", "score"]] if not text_recs.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")
                    pop_scores = self._normalize_scores(pop_recs[["supplier_id", "score"]] if not pop_recs.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")
                    collab_scores = self._normalize_scores(collab_df[["supplier_id", "score"]] if not collab_df.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")
                    text_positive = {supplier_id for supplier_id, score in text_scores.items() if score >= self.min_text_gate}
                    strong_collab = {supplier_id for supplier_id, score in collab_scores.items() if score >= self.min_collab_gate}
                    fallback_text = set(text_scores.keys())
                    suppliers = sorted(text_positive | strong_collab | fallback_text)
                    if not suppliers:
                        suppliers = sorted(set(text_scores) | set(collab_scores) | set(pop_scores))
                    active_collab = any(collab_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
                    active_pop = any(pop_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
                    active_text = any(text_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
                    weight_text = self.alpha if active_text else 0.0
                    weight_collab = self.beta if active_collab else 0.0
                    weight_pop = self.gamma if active_pop else 0.0
                    if active_text and not active_collab:
                        weight_text = max(weight_text, 0.90)
                        weight_pop = min(weight_pop, 0.10)
                    elif active_text and active_collab:
                        weight_text = max(weight_text, 0.72)
                        weight_collab = min(max(weight_collab, 0.20), 0.28)
                        weight_pop = min(weight_pop, 0.08)
                    weight_sum = weight_text + weight_collab + weight_pop
                    if weight_sum <= 0:
                        weight_text, weight_collab, weight_pop = 1.0, 0.0, 0.0
                        weight_sum = 1.0
                    weight_text /= weight_sum
                    weight_collab /= weight_sum
                    weight_pop /= weight_sum
                    rows = []
                    for supplier_id in suppliers:
                        text_score = text_scores.get(supplier_id, 0.0)
                        collab_score = collab_scores.get(supplier_id, 0.0)
                        pop_score = pop_scores.get(supplier_id, 0.0)
                        gated_pop = pop_score if text_score > 0 or collab_score >= self.min_collab_gate else 0.0
                        score = weight_text * text_score + weight_collab * collab_score + weight_pop * gated_pop
                        if text_score > 0 and collab_score > 0:
                            score += 0.08 * min(text_score, collab_score)
                        if text_score == 0 and collab_score < self.min_collab_gate:
                            continue
                        rows.append({
                            "supplier_id": supplier_id,
                            "supplier_name": self.supplier_meta.get(str(supplier_id), ""),
                            "score": score,
                            "text_score": text_score,
                            "collaborative_score": collab_score,
                            "popularity_score": gated_pop,
                        })
                    return pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


            class HybridSupplierRecommender:
                def __init__(self, sim_model):
                    self.sim = sim_model
                    self.item_to_suppliers = {}
                    self.covered_items = set()

                def fit(self, interactions: pd.DataFrame):
                    interactions = interactions.copy()
                    interactions["item_id"] = interactions["item_id"].astype(str)
                    interactions["supplier_inn"] = interactions["supplier_inn"].astype(str)
                    self.item_to_suppliers = (
                        interactions.groupby("item_id")["supplier_inn"]
                        .apply(lambda x: list(pd.unique(x)))
                        .to_dict()
                    )
                    self.covered_items = set(self.item_to_suppliers.keys())
                    return self

                def recommend(self, item_id: str, top_k_neighbors=50, scan_k=20000, top_k_suppliers=10):
                    neigh = self.sim.similar_items_masked(
                        str(item_id),
                        allowed_ids=self.covered_items,
                        top_k=top_k_neighbors,
                        scan_k=scan_k,
                    )
                    if neigh is None or len(neigh) == 0:
                        empty = pd.DataFrame(columns=["supplier_inn", "score", "support_items"])
                        return empty, neigh
                    supplier_score = defaultdict(float)
                    supplier_support = defaultdict(int)
                    for _, row in neigh.iterrows():
                        it = str(row["item_id"])
                        sim = float(row["similarity"])
                        for s in self.item_to_suppliers.get(it, []):
                            supplier_score[s] += sim
                            supplier_support[s] += 1
                    if not supplier_score:
                        empty = pd.DataFrame(columns=["supplier_inn", "score", "support_items"])
                        return empty, neigh
                    out = pd.DataFrame({
                        "supplier_inn": list(supplier_score.keys()),
                        "score": list(supplier_score.values()),
                    })
                    out["support_items"] = out["supplier_inn"].map(supplier_support)
                    out = out.sort_values(["score", "support_items"], ascending=False).head(top_k_suppliers).reset_index(drop=True)
                    return out, neigh


            class TrueHybridEnsemble:
                def __init__(self, semantic_rec: HybridSupplierRecommender, nmf_model, alpha=0.5):
                    self.semantic_rec = semantic_rec
                    self.nmf_model = nmf_model
                    self.alpha = alpha

                def recommend(self, buyer_inn: str, item_id: str, top_k=5):
                    df_nmf = self.nmf_model.recommend_for_buyer(buyer_inn, top_k=2000, filter_seen=False)
                    df_sem, _ = self.semantic_rec.recommend(item_id, top_k_suppliers=2000)
                    if df_nmf.empty and df_sem.empty:
                        return pd.DataFrame(columns=["supplier_inn", "score", "nmf_score", "sem_score"])
                    nmf_dict = dict(zip(df_nmf["supplier_inn"], df_nmf["score"])) if not df_nmf.empty else {}
                    sem_dict = dict(zip(df_sem["supplier_inn"], df_sem["score"])) if not df_sem.empty else {}
                    max_nmf = max(nmf_dict.values()) if nmf_dict and max(nmf_dict.values()) > 0 else 1.0
                    max_sem = max(sem_dict.values()) if sem_dict and max(sem_dict.values()) > 0 else 1.0
                    all_suppliers = set(nmf_dict.keys()).union(set(sem_dict.keys()))
                    out = []
                    for s in all_suppliers:
                        norm_n = nmf_dict.get(s, 0.0) / max_nmf
                        norm_s = sem_dict.get(s, 0.0) / max_sem
                        final_score = (self.alpha * norm_s) + ((1 - self.alpha) * norm_n)
                        out.append({"supplier_inn": s, "score": final_score, "nmf_score": norm_n, "sem_score": norm_s})
                    return pd.DataFrame(out).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
            """
        ),
        code(
            """
            purchases = pd.read_csv(MARKER_PURCHASES_CSV)
            items = pd.read_csv(MARKER_ITEMS_CSV)
            suppliers = pd.read_csv(MARKER_SUPPLIERS_CSV)
            interactions = pd.read_csv(MARKER_INTERACTIONS_CSV)

            purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"], errors="coerce")
            items["date"] = pd.to_datetime(items["date"], errors="coerce")

            print("purchases:", purchases.shape)
            print("items:", items.shape)
            print("suppliers:", suppliers.shape)
            print("interactions:", interactions.shape)
            purchases.head(3)
            """
        ),
        code(
            """
            buyer_counts = purchases.groupby("customer_inn")["purchase_id"].nunique().sort_values(ascending=False)
            supplier_counts = purchases.groupby("supplier_inn")["purchase_id"].nunique().sort_values(ascending=False)
            density = matrix_density(
                interactions.rename(columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"}),
                "buyer_inn",
                "supplier_inn",
            )
            quality_summary = pd.DataFrame(
                [
                    ("purchase rows", len(purchases)),
                    ("unique buyers", purchases["customer_inn"].nunique()),
                    ("unique suppliers", purchases["supplier_inn"].nunique()),
                    ("buyer-supplier interactions", len(interactions)),
                    ("buyer x supplier density", density),
                    ("empty item_text share", float(purchases["item_text"].fillna("").astype(str).str.strip().eq("").mean())),
                    ("rows with final price", float(purchases["final_price"].notna().mean())),
                    ("rows with region", float(purchases["region"].fillna("").astype(str).str.strip().ne("").mean())),
                    ("date min", purchases["purchase_date"].min()),
                    ("date max", purchases["purchase_date"].max()),
                ],
                columns=["metric", "value"],
            )
            quality_summary
            """
        ),
        code(
            """
            fig, axes = plt.subplots(1, 3, figsize=(18, 4))
            axes[0].hist(buyer_counts.values, bins=30, color="#4F46E5", alpha=0.85)
            axes[0].set_title("Purchases per buyer")
            axes[1].hist(supplier_counts.values, bins=30, color="#059669", alpha=0.85)
            axes[1].set_title("Purchases per supplier")
            text_lengths = purchases["item_text"].fillna("").astype(str).map(lambda x: len(x.split()))
            axes[2].hist(text_lengths, bins=40, color="#EA580C", alpha=0.85)
            axes[2].set_title("Item text lengths")
            fig.tight_layout()
            plt.show()

            top_categories = purchases["okpd2_name"].fillna("").astype(str).str.strip()
            top_categories = top_categories[top_categories != ""].value_counts().head(15).sort_values()
            plt.figure(figsize=(10, 6))
            plt.barh(top_categories.index, top_categories.values, color="#7C3AED", alpha=0.9)
            plt.title("Top-15 OKPD2 categories")
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            def choose_nmf_components(interactions_df: pd.DataFrame, requested: int = 24) -> int:
                buyers = interactions_df["buyer_inn"].astype(str).nunique()
                suppliers_n = interactions_df["supplier_inn"].astype(str).nunique()
                max_components = min(buyers, suppliers_n)
                if max_components < 2:
                    raise ValueError(f"Need at least 2 buyers and 2 suppliers, got buyers={buyers}, suppliers={suppliers_n}")
                return min(requested, max_components)


            def evaluate_recs(recs_by_query: dict[str, list[str]], target_by_query: dict[str, str], catalog_ids: set[str]) -> dict[str, float]:
                return {
                    "Recall@5": recall_at_k(recs_by_query, target_by_query, 5),
                    "Recall@10": recall_at_k(recs_by_query, target_by_query, 10),
                    "Precision@5": precision_at_k(recs_by_query, target_by_query, 5),
                    "Precision@10": precision_at_k(recs_by_query, target_by_query, 10),
                    "MAP@10": map_at_k(recs_by_query, target_by_query, 10),
                    "Coverage@10": catalog_coverage_at_k(recs_by_query, catalog_ids, 10),
                }


            def train_main_models(
                purchases_df: pd.DataFrame,
                items_df: pd.DataFrame,
                alpha: float = 0.65,
                beta: float = 0.20,
                gamma: float = 0.15,
                tfidf_min_df: int = 2,
                bm25_min_df: int = 1,
                nmf_components_requested: int = 24,
                knn_neighbors: int = 8,
            ) -> dict[str, object]:
                train_purchases, test_purchases = global_temporal_split(purchases_df, date_col="purchase_date", test_share=0.2)
                train_ids = set(train_purchases["purchase_id"].astype(str))
                train_items = items_df[items_df["purchase_id"].astype(str).isin(train_ids)].copy()
                train_interactions = build_marker_interactions(train_purchases)
                train_interactions_cf = train_interactions.rename(columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"})[
                    ["buyer_inn", "supplier_inn", "n_contracts"]
                ]
                popularity = CategoryPopularityRecommender(
                    supplier_col="supplier_inn",
                    category_col="okpd2_code",
                    region_col="region",
                ).fit(train_purchases)
                tfidf_model = MarkerTextRecommender(TfidfSimilarity(min_df=tfidf_min_df, max_df=0.98, ngram_range=(1, 2))).fit(train_items)
                bm25_model = MarkerTextRecommender(BM25Similarity(ngram_range=(1, 2), min_df=bm25_min_df)).fit(train_items)
                n_components = choose_nmf_components(train_interactions_cf, requested=nmf_components_requested)
                nmf_model = BuyerSupplierNMF(n_components=n_components, random_state=RANDOM_STATE, max_iter=600).fit(train_interactions_cf)
                knn_model = CustomerSimilarityRecommender(top_neighbors=knn_neighbors).fit(train_interactions_cf)
                hybrid_model = MarkerHybridRecommender(
                    text_model=bm25_model,
                    collaborative_model=nmf_model,
                    popularity_model=popularity,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                ).fit(train_purchases)
                return {
                    "train_purchases": train_purchases,
                    "test_purchases": test_purchases,
                    "train_items": train_items,
                    "train_interactions_cf": train_interactions_cf,
                    "popularity_model": popularity,
                    "tfidf_model": tfidf_model,
                    "bm25_model": bm25_model,
                    "nmf_model": nmf_model,
                    "knn_model": knn_model,
                    "hybrid_model": hybrid_model,
                }


            def evaluate_main_models(bundle: dict[str, object], top_k: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
                train_purchases = bundle["train_purchases"]
                test_purchases = bundle["test_purchases"]
                popularity = bundle["popularity_model"]
                tfidf_model = bundle["tfidf_model"]
                bm25_model = bundle["bm25_model"]
                nmf_model = bundle["nmf_model"]
                knn_model = bundle["knn_model"]
                hybrid_model = bundle["hybrid_model"]
                targets = {str(row["purchase_id"]): str(row["supplier_inn"]) for _, row in test_purchases.iterrows()}
                known_buyer_ids = set(train_purchases["customer_inn"].astype(str))
                known_supplier_ids = set(train_purchases["supplier_inn"].astype(str))
                catalog_supplier_ids = set(train_purchases["supplier_inn"].astype(str))
                recs_pop, recs_tfidf, recs_bm25, recs_nmf, recs_knn, recs_hybrid = ({}, {}, {}, {}, {}, {})
                explanation_rows = []
                for _, row in test_purchases.iterrows():
                    query_id = str(row["purchase_id"])
                    query_text = str(row.get("item_text", "") or "")
                    buyer_id = str(row["customer_inn"])
                    query_row = row.to_dict()
                    recs_pop[query_id] = popularity.recommend(query_row, top_k=top_k)["supplier_id"].astype(str).tolist()
                    recs_tfidf[query_id] = tfidf_model.recommend_from_text(query_text, top_k=top_k, top_k_neighbors=50)[0]["supplier_id"].astype(str).tolist()
                    recs_bm25[query_id] = bm25_model.recommend_from_text(query_text, top_k=top_k, top_k_neighbors=50)[0]["supplier_id"].astype(str).tolist()
                    recs_nmf[query_id] = nmf_model.recommend_for_buyer(buyer_id, top_k=top_k, filter_seen=False)["supplier_inn"].astype(str).tolist()
                    recs_knn[query_id] = knn_model.recommend_for_buyer(buyer_id, top_k=top_k, filter_seen=False)["supplier_inn"].astype(str).tolist()
                    hybrid_df = hybrid_model.recommend(query_row, query_text, buyer_id, top_k=top_k)
                    recs_hybrid[query_id] = hybrid_df["supplier_id"].astype(str).tolist()
                    if len(explanation_rows) < 8 and not hybrid_df.empty:
                        top = hybrid_df.head(3).copy()
                        top["purchase_id"] = query_id
                        top["target_supplier"] = str(row["supplier_inn"])
                        top["purchase_title"] = str(row.get("purchase_title", ""))[:140]
                        explanation_rows.append(top)
                metrics_rows = []
                for model_name, recs in [
                    ("popular_baseline", recs_pop),
                    ("text_tfidf", recs_tfidf),
                    ("text_bm25", recs_bm25),
                    ("collaborative_nmf", recs_nmf),
                    ("buyer_knn", recs_knn),
                    ("hybrid", recs_hybrid),
                ]:
                    row = {"model": model_name}
                    row.update(evaluate_recs(recs, targets, catalog_supplier_ids))
                    metrics_rows.append(row)
                metrics = pd.DataFrame(metrics_rows).sort_values("Recall@10", ascending=False).reset_index(drop=True)
                metrics["cold_start_buyers"] = float(test_purchases["customer_inn"].astype(str).drop_duplicates().map(lambda x: x not in known_buyer_ids).mean())
                metrics["cold_start_suppliers"] = float(test_purchases["supplier_inn"].astype(str).drop_duplicates().map(lambda x: x not in known_supplier_ids).mean())
                examples = pd.concat(explanation_rows, ignore_index=True) if explanation_rows else pd.DataFrame()
                return metrics, examples
            """
        ),
        code(
            """
            MAIN_ALPHA = 0.65
            MAIN_BETA = 0.20
            MAIN_GAMMA = 0.15
            TFIDF_MIN_DF = 2
            BM25_MIN_DF = 1
            NMF_COMPONENTS = 24
            KNN_NEIGHBORS = 8
            TOP_K = 10

            main_bundle = train_main_models(
                purchases_df=purchases,
                items_df=items,
                alpha=MAIN_ALPHA,
                beta=MAIN_BETA,
                gamma=MAIN_GAMMA,
                tfidf_min_df=TFIDF_MIN_DF,
                bm25_min_df=BM25_MIN_DF,
                nmf_components_requested=NMF_COMPONENTS,
                knn_neighbors=KNN_NEIGHBORS,
            )

            main_metrics, hybrid_examples = evaluate_main_models(main_bundle, top_k=TOP_K)
            main_metrics.round(4)
            """
        ),
        code(
            """
            ax = main_metrics.set_index("model")[["Recall@10", "MAP@10", "Coverage@10"]].plot(kind="bar", figsize=(10, 5), rot=20)
            ax.set_title("Main model stack comparison")
            ax.set_ylabel("Score")
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            if hybrid_examples.empty:
                print("No hybrid examples collected.")
            else:
                hybrid_examples[[
                    "purchase_id",
                    "purchase_title",
                    "target_supplier",
                    "supplier_id",
                    "supplier_name",
                    "score",
                    "text_score",
                    "collaborative_score",
                    "popularity_score",
                ]].round(4)
            """
        ),
        code(
            """
            def build_legacy_items(items_df: pd.DataFrame, purchases_df: pd.DataFrame) -> pd.DataFrame:
                purchase_dates = purchases_df[["purchase_id", "purchase_date"]].copy()
                purchase_dates["purchase_id"] = purchase_dates["purchase_id"].astype(str)
                out = items_df.copy()
                out["item_id"] = out["item_id"].astype(str)
                out["purchase_id"] = out["purchase_id"].astype(str)
                out["supplier_id"] = out["supplier_id"].astype(str)
                out["customer_id"] = out["customer_id"].astype(str)
                out = out.merge(purchase_dates, on="purchase_id", how="left")
                out["supplier_inn"] = out["supplier_id"]
                out["buyer_inn"] = out["customer_id"]
                return out


            legacy_items = build_legacy_items(items, purchases)
            interactions_cf = interactions.rename(columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"})[
                ["buyer_inn", "supplier_inn", "n_contracts"]
            ]
            legacy_nmf = BuyerSupplierNMF(n_components=choose_nmf_components(interactions_cf, 24), random_state=RANDOM_STATE, max_iter=600).fit(interactions_cf)
            legacy_sem_tfidf = HybridSupplierRecommender(TfidfSimilarity(min_df=2, max_df=0.98, ngram_range=(1, 2))).fit(legacy_items)
            legacy_sem_bm25 = HybridSupplierRecommender(BM25Similarity(ngram_range=(1, 2), min_df=1)).fit(legacy_items)
            legacy_true_tfidf = TrueHybridEnsemble(legacy_sem_tfidf, legacy_nmf, alpha=0.5)
            legacy_true_bm25 = TrueHybridEnsemble(legacy_sem_bm25, legacy_nmf, alpha=0.5)
            print("legacy suite ready")
            """
        ),
        code(
            """
            sample_item = legacy_items.iloc[0]
            legacy_sem_tfidf.recommend(str(sample_item["item_id"]), top_k_suppliers=5)[0].round(4)
            """
        ),
        md(
            """
            ## Что дальше

            В этом ноутбуке уже можно:

            - переобучать основные модели на `marker_purchases/items/interactions`
            - сравнивать `TF-IDF`, `BM25`, `NMF`, `KNN`, `hybrid`
            - смотреть примеры рекомендаций
            - трогать legacy-модели отдельно

            Если понадобится, следующим шагом можно так же вынести сюда optimizer и live retrieval в более детальном виде.
            """
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    notebook_path = project_root / "notebooks" / "model_development_lab.ipynb"
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote notebook to: {notebook_path}")


if __name__ == "__main__":
    main()
