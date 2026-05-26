import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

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

        self.W = self.model.fit_transform(X)          # (B, K)
        self.H = self.model.components_.copy()        # (K, S)
        return self

    def recommend_for_buyer(self, buyer_inn: str, top_k=10, filter_seen=True) -> pd.DataFrame:
        buyer_inn = str(buyer_inn)
        i = self.buyer_to_idx.get(buyer_inn)
        if i is None:
            return pd.DataFrame(columns=["supplier_inn", "score", "seen_in_train"])

        scores = self.W[i] @ self.H   # (S,)
        seen = (self.X[i] > 0) if (self.X is not None) else np.zeros_like(scores, dtype=bool)

        df = pd.DataFrame({
            "supplier_inn": self.suppliers,
            "score": scores.astype(float),
            "seen_in_train": seen.astype(int),
        })

        if filter_seen:
            df = df[df["seen_in_train"] == 0]

        df = df.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
        return df

    def explain_buyer(self, buyer_inn: str, top_factors=3, top_suppliers_per_factor=5) -> dict:
        buyer_inn = str(buyer_inn)
        i = self.buyer_to_idx.get(buyer_inn)
        if i is None:
            return {"buyer_inn": buyer_inn, "error": "unknown buyer"}

        w = self.W[i]  # (K,)
        factor_order = np.argsort(-w)[:top_factors]

        explanation = []
        for k in factor_order:
            sup_order = np.argsort(-self.H[k])[:top_suppliers_per_factor]
            explanation.append({
                "factor": int(k),
                "buyer_weight": float(w[k]),
                "top_suppliers": [
                    {"supplier_inn": self.suppliers[j], "factor_weight": float(self.H[k, j])}
                    for j in sup_order
                ],
            })

        return {"buyer_inn": buyer_inn, "factors": explanation}
