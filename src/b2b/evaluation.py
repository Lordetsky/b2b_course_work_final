import numpy as np
import pandas as pd

def coverage_at_k(recs_by_query: dict, k: int) -> float:
    if not recs_by_query:
        return 0.0
    ok = 0
    for q, recs in recs_by_query.items():
        if recs is not None and len(recs) >= 1:
            ok += 1
    return ok / len(recs_by_query)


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

def build_leave_one_out_splits(interactions: pd.DataFrame, seed: int = 42, min_suppliers_per_buyer: int = 2):
    df = interactions.copy()
    df["buyer_inn"] = df["buyer_inn"].astype(str)
    df["supplier_inn"] = df["supplier_inn"].astype(str)

    rng = np.random.default_rng(seed)

    train_rows = []
    test_targets = {}

    g = df.groupby("buyer_inn")["supplier_inn"].apply(lambda x: list(pd.unique(x))).to_dict()

    for buyer, sups in g.items():
        if len(sups) < min_suppliers_per_buyer:
            continue
        held = sups[int(rng.integers(0, len(sups)))]
        test_targets[buyer] = held
        for s in sups:
            if s != held:
                train_rows.append({"buyer_inn": buyer, "supplier_inn": s})

    train_df = pd.DataFrame(train_rows)
    return train_df, test_targets

def popularity_recommendations(train_interactions: pd.DataFrame, buyers: list[str], k: int):
    df = train_interactions.copy()
    df["supplier_inn"] = df["supplier_inn"].astype(str)

    top = df["supplier_inn"].value_counts().index.tolist()
    topk = top[:k]

    recs = {b: topk for b in buyers}
    return recs

def nmf_recommendations(nmf_model, buyers: list[str], k: int):
    recs = {}
    for b in buyers:
        df = nmf_model.recommend_for_buyer(b, top_k=k, filter_seen=True)
        recs[b] = df["supplier_inn"].astype(str).tolist()
    return recs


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


def ndcg_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
    import math
    if not target_by_query:
        return 0.0
    scores = []
    for q, target in target_by_query.items():
        if target is None:
            continue
        recs = recs_by_query.get(q, [])[:k]
        dcg = 0.0
        for rank, supplier in enumerate(recs, start=1):
            if supplier == target:
                dcg = 1.0 / math.log2(rank + 1.0)
                break
        scores.append(dcg)
    return float(np.mean(scores)) if scores else 0.0


def build_temporal_holdout_splits(
    interactions: pd.DataFrame,
    min_suppliers_per_buyer: int = 2,
) -> tuple:
    df = interactions.copy()
    df["buyer_inn"] = df["buyer_inn"].astype(str)
    df["supplier_inn"] = df["supplier_inn"].astype(str)

    date_col = None
    for col in ["publish_dt", "event_date", "contract_date"]:
        if col in df.columns:
            date_col = col
            break

    if date_col is None:
        import warnings
        warnings.warn(
            "build_temporal_holdout_splits: нет колонки с датой. "
            "Используется random LOO как fallback (seed=42).",
            UserWarning,
        )
        return build_leave_one_out_splits(df, seed=42, min_suppliers_per_buyer=min_suppliers_per_buyer)

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    pair_dates = (
        df.groupby(["buyer_inn", "supplier_inn"])[date_col]
        .max()
        .reset_index()
        .rename(columns={date_col: "last_date"})
    )

    train_rows = []
    test_targets = {}

    for buyer, grp in pair_dates.groupby("buyer_inn"):
        unique_sups = grp["supplier_inn"].tolist()
        if len(unique_sups) < min_suppliers_per_buyer:
            continue
        latest_row = grp.sort_values("last_date", ascending=False).iloc[0]
        held = str(latest_row["supplier_inn"])
        test_targets[buyer] = held
        for s in unique_sups:
            if s != held:
                train_rows.append({"buyer_inn": buyer, "supplier_inn": s})

    train_df = pd.DataFrame(train_rows)
    return train_df, test_targets


def knn_recommendations(knn_model, buyers: list, k: int) -> dict:
    recs = {}
    for b in buyers:
        df = knn_model.recommend_for_buyer(str(b), top_k=k, filter_seen=True)
        recs[b] = df["supplier_inn"].astype(str).tolist()
    return recs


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


def map_at_k(recs_by_query: dict, target_by_query: dict, k: int) -> float:
    return mrr_at_k(recs_by_query, target_by_query, k)


def cold_start_share(targets: dict, known_ids: set[str]) -> float:
    if not targets:
        return 0.0
    if isinstance(targets, dict):
        values = list(targets.values())
    else:
        values = list(targets)
    if not values:
        return 0.0
    misses = sum(1 for value in values if str(value) not in known_ids)
    return misses / len(values)


def temporal_last_purchase_split(
    purchases: pd.DataFrame,
    buyer_col: str = "customer_inn",
    supplier_col: str = "supplier_inn",
    date_col: str = "purchase_date",
    min_interactions: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if purchases.empty:
        return purchases.copy(), purchases.copy()

    df = purchases.copy()
    df[buyer_col] = df[buyer_col].astype(str)
    df[supplier_col] = df[supplier_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    keep_test_idx = []
    for _, grp in df.groupby(buyer_col):
        if grp[supplier_col].nunique() < min_interactions:
            continue
        idx = grp.sort_values(date_col).index[-1]
        keep_test_idx.append(idx)

    test_df = df.loc[keep_test_idx].copy().reset_index(drop=True)
    train_df = df.drop(index=keep_test_idx).copy().reset_index(drop=True)
    return train_df, test_df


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
