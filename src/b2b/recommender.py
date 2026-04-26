import pandas as pd
from collections import defaultdict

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

        nmf_dict = dict(zip(df_nmf['supplier_inn'], df_nmf['score'])) if not df_nmf.empty else {}
        sem_dict = dict(zip(df_sem['supplier_inn'], df_sem['score'])) if not df_sem.empty else {}

        max_nmf = max(nmf_dict.values()) if nmf_dict and max(nmf_dict.values()) > 0 else 1.0
        max_sem = max(sem_dict.values()) if sem_dict and max(sem_dict.values()) > 0 else 1.0

        all_suppliers = set(nmf_dict.keys()).union(set(sem_dict.keys()))

        out = []
        for s in all_suppliers:
            norm_n = nmf_dict.get(s, 0.0) / max_nmf
            norm_s = sem_dict.get(s, 0.0) / max_sem
            final_score = (self.alpha * norm_s) + ((1 - self.alpha) * norm_n)
            out.append({
                "supplier_inn": s,
                "score": final_score,
                "nmf_score": norm_n,
                "sem_score": norm_s
            })

        df_out = pd.DataFrame(out).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
        return df_out


import numpy as np


class CustomerSimilarityRecommender:
    def __init__(self, top_neighbors: int = 5, popularity_weight: float = 0.05):
        self.top_neighbors = top_neighbors
        self.popularity_weight = popularity_weight

        self.buyers: list = []
        self.suppliers: list = []
        self.buyer_to_idx: dict = {}
        self.supplier_to_idx: dict = {}
        self.binary_matrix = None
        self.buyer_vectors = None
        self.supplier_popularity = None
        self.seen_suppliers: dict = {}

    def fit(self, interactions: pd.DataFrame):
        df = interactions.copy()
        df["buyer_inn"] = df["buyer_inn"].astype(str)
        df["supplier_inn"] = df["supplier_inn"].astype(str)

        self.buyers = sorted(df["buyer_inn"].unique().tolist())
        self.suppliers = sorted(df["supplier_inn"].unique().tolist())
        self.buyer_to_idx = {b: i for i, b in enumerate(self.buyers)}
        self.supplier_to_idx = {s: j for j, s in enumerate(self.suppliers)}

        matrix = np.zeros((len(self.buyers), len(self.suppliers)), dtype=np.float32)
        seen: dict = {b: set() for b in self.buyers}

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

    def recommend_for_buyer(
        self, buyer_inn: str, top_k: int = 10, filter_seen: bool = True
    ) -> pd.DataFrame:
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

    def explain_buyer(self, buyer_inn: str, top_neighbors: int = 3) -> dict:
        buyer_inn = str(buyer_inn)
        bi = self.buyer_to_idx.get(buyer_inn)
        if bi is None or self.buyer_vectors is None:
            return {"buyer_inn": buyer_inn, "error": "unknown buyer"}

        sims = self.buyer_vectors @ self.buyer_vectors[bi]
        sims[bi] = 0.0
        neighbor_idx = np.argsort(-sims)[:top_neighbors]

        neighbors_info = []
        my_sups = self.seen_suppliers.get(buyer_inn, set())
        for idx in neighbor_idx:
            if sims[idx] <= 0:
                continue
            neighbor = self.buyers[idx]
            shared = len(my_sups & self.seen_suppliers.get(neighbor, set()))
            neighbors_info.append({
                "neighbor_buyer_inn": neighbor,
                "similarity": float(sims[idx]),
                "shared_suppliers": shared,
            })

        return {"buyer_inn": buyer_inn, "neighbors": neighbors_info}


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
        out = out.sort_values(["score", "support_items"], ascending=False).head(top_k).reset_index(drop=True)
        return out

    def recommend_from_text(self, query_text: str, top_k: int = 10, top_k_neighbors: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
        neighbors = self.sim.query_similar_text(query_text, top_k=top_k_neighbors)
        neighbors = neighbors[neighbors["item_id"].astype(str).isin(self.covered_items)].reset_index(drop=True)
        return self._aggregate_suppliers(neighbors, top_k=top_k), neighbors


class MarkerHybridRecommender:
    def __init__(
        self,
        text_model,
        collaborative_model,
        popularity_model,
        alpha: float = 0.72,
        beta: float = 0.20,
        gamma: float = 0.08,
        filter_seen_collaborative: bool = False,
        secondary_text_model=None,
        delta: float = 0.0,
        exact_weights: bool = False,
    ):
        self.text_model = text_model
        self.collaborative_model = collaborative_model
        self.popularity_model = popularity_model
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.filter_seen_collaborative = filter_seen_collaborative
        self.secondary_text_model = secondary_text_model
        self.delta = delta
        self.exact_weights = exact_weights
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
        text_recs, text_neighbors = self.text_model.recommend_from_text(query_text, top_k=top_k * 5, top_k_neighbors=50)
        secondary_text_recs = pd.DataFrame(columns=["supplier_id", "score"])
        if self.secondary_text_model is not None and self.delta > 0:
            secondary_text_recs, _ = self.secondary_text_model.recommend_from_text(
                query_text,
                top_k=top_k * 5,
                top_k_neighbors=50,
            )
        pop_recs = self.popularity_model.recommend(query_row, top_k=top_k * 5)

        collab_df = self.collaborative_model.recommend_for_buyer(
            str(buyer_id),
            top_k=top_k * 5,
            filter_seen=self.filter_seen_collaborative,
        )
        if "supplier_inn" in collab_df.columns:
            collab_df = collab_df.rename(columns={"supplier_inn": "supplier_id", "seen_in_train": "collab_seen_in_train"})

        text_scores = self._normalize_scores(text_recs[["supplier_id", "score"]] if not text_recs.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")
        secondary_text_scores = self._normalize_scores(
            secondary_text_recs[["supplier_id", "score"]]
            if not secondary_text_recs.empty
            else pd.DataFrame(columns=["supplier_id", "score"]),
            "score",
        )
        pop_scores = self._normalize_scores(pop_recs[["supplier_id", "score"]] if not pop_recs.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")
        collab_scores = self._normalize_scores(collab_df[["supplier_id", "score"]] if not collab_df.empty else pd.DataFrame(columns=["supplier_id", "score"]), "score")

        text_positive = {supplier_id for supplier_id, score in text_scores.items() if score >= self.min_text_gate}
        secondary_text_positive = {
            supplier_id for supplier_id, score in secondary_text_scores.items() if score >= self.min_text_gate
        }
        strong_collab = {supplier_id for supplier_id, score in collab_scores.items() if score >= self.min_collab_gate}
        fallback_text = set(text_scores.keys())
        fallback_secondary_text = set(secondary_text_scores.keys())
        suppliers = sorted(text_positive | secondary_text_positive | strong_collab | fallback_text | fallback_secondary_text)

        if not suppliers:
            suppliers = sorted(set(text_scores) | set(secondary_text_scores) | set(collab_scores) | set(pop_scores))

        active_collab = any(collab_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
        active_pop = any(pop_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
        active_text = any(text_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
        active_secondary_text = any(secondary_text_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)

        weight_text = self.alpha if active_text else 0.0
        weight_secondary_text = self.delta if active_secondary_text else 0.0
        weight_collab = self.beta if active_collab else 0.0
        weight_pop = self.gamma if active_pop else 0.0

        if not self.exact_weights and active_text and not active_collab:
            weight_text = max(weight_text, 0.90)
            weight_pop = min(weight_pop, 0.10)
        elif not self.exact_weights and active_text and active_collab:
            weight_text = max(weight_text, 0.72)
            weight_collab = min(max(weight_collab, 0.20), 0.28)
            weight_pop = min(weight_pop, 0.08)

        weight_sum = weight_text + weight_secondary_text + weight_collab + weight_pop
        if weight_sum <= 0:
            weight_text, weight_secondary_text, weight_collab, weight_pop = 1.0, 0.0, 0.0, 0.0
            weight_sum = 1.0
        weight_text /= weight_sum
        weight_secondary_text /= weight_sum
        weight_collab /= weight_sum
        weight_pop /= weight_sum

        rows = []
        for supplier_id in suppliers:
            text_score = text_scores.get(supplier_id, 0.0)
            secondary_text_score = secondary_text_scores.get(supplier_id, 0.0)
            collab_score = collab_scores.get(supplier_id, 0.0)
            pop_score = pop_scores.get(supplier_id, 0.0)
            max_text_score = max(text_score, secondary_text_score)
            gated_pop = pop_score if max_text_score > 0 or collab_score >= self.min_collab_gate else 0.0
            score = (
                weight_text * text_score
                + weight_secondary_text * secondary_text_score
                + weight_collab * collab_score
                + weight_pop * gated_pop
            )
            if max_text_score > 0 and collab_score > 0:
                score += 0.08 * min(max_text_score, collab_score)
            if max_text_score == 0 and collab_score < self.min_collab_gate:
                continue

            text_examples = ""
            if not text_recs.empty and supplier_id in set(text_recs["supplier_id"].astype(str)):
                text_examples = text_recs.loc[text_recs["supplier_id"].astype(str) == supplier_id, "example_purchase_ids"].iloc[0]

            rows.append({
                "supplier_id": supplier_id,
                "supplier_name": self.supplier_meta.get(str(supplier_id), ""),
                "score": score,
                "text_score": text_score,
                "secondary_text_score": secondary_text_score,
                "collaborative_score": collab_score,
                "popularity_score": gated_pop,
                "explanation": (
                    f"text similar purchases: {text_examples or 'n/a'}; "
                    f"bm25={text_score:.3f}, tfidf={secondary_text_score:.3f}, "
                    f"collab={collab_score:.3f}, popularity={gated_pop:.3f}; "
                    f"weights=({weight_text:.2f},{weight_secondary_text:.2f},{weight_collab:.2f},{weight_pop:.2f})"
                ),
            })

        out = pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
        return out
