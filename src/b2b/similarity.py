import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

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

    def similar_items(self, item_id: str, top_k=10):
        if self.X is None:
            raise RuntimeError("Call fit() first.")

        item_id = str(item_id)
        i = self.id_to_idx.get(item_id)
        if i is None:
            return None

        q = self.X[i]
        sims = (self.X @ q.T).toarray().ravel()
        sims[i] = -1.0

        order = np.argsort(-sims)[:top_k]
        return pd.DataFrame({"item_id": [self.item_ids[j] for j in order],
                             "similarity": [float(sims[j]) for j in order]})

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

    def similar_items(self, item_id: str, top_k=10):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.X is None: raise RuntimeError("Call fit() first.")
        item_id = str(item_id)
        i = self.id_to_idx.get(item_id)
        if i is None: return None

        q = self.X[i:i+1]
        sims = cosine_similarity(q, self.X)[0]
        sims[i] = -1.0

        order = np.argsort(-sims)[:top_k]
        return pd.DataFrame({"item_id": [self.item_ids[j] for j in order],
                             "similarity": [float(sims[j]) for j in order]})

    def similar_items_masked(self, item_id: str, allowed_ids: set, top_k=50, scan_k=20000):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.X is None: raise RuntimeError("Call fit() first.")
        item_id = str(item_id)
        i = self.id_to_idx.get(item_id)
        if i is None: return None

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


class BM25Similarity:
    def __init__(self, k1: float = 1.5, b: float = 0.75, ngram_range=(1, 2), min_df: int = 1):
        self.k1 = k1
        self.b = b
        self.vec = CountVectorizer(min_df=min_df, ngram_range=ngram_range, token_pattern=r"(?u)\b\w+\b")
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

        denom = X_sub + self.k1 * (
            1.0 - self.b + self.b * (self.doc_len[:, None] / max(self.avgdl, 1e-9))
        )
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

    def similar_items(self, item_id: str, top_k=10):
        item_id = str(item_id)
        idx = self.id_to_idx.get(item_id)
        if idx is None:
            return None
        q_vec = self.X[idx]
        scores = self._score_query_vector(q_vec)
        scores[idx] = -1.0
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
