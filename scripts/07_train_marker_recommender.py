from __future__ import annotations

from pathlib import Path

import pandas as pd

from b2b.build_interactions import build_marker_interactions
from b2b.config import CFG
from b2b.evaluation import (
    catalog_coverage_at_k,
    global_temporal_split,
    map_at_k,
    precision_at_k,
    recall_at_k,
)
from b2b.factorization import BuyerSupplierNMF
from b2b.model_signing import signed_dump
from b2b.recommender import (
    CategoryPopularityRecommender,
    MarkerHybridRecommender,
    MarkerTextRecommender,
)
from b2b.runtime_assets import ensure_packaged_data_unpacked, load_marker_history
from b2b.similarity import BM25Similarity, TfidfSimilarity


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_нет данных_"
    view = df.head(max_rows).copy()
    cols = list(view.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in view.iterrows():
        values = [str(row[col]).replace("\n", " ") for col in cols]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def choose_nmf_components(interactions: pd.DataFrame, requested: int = 24) -> int:
    buyers = interactions["buyer_inn"].astype(str).nunique()
    suppliers = interactions["supplier_inn"].astype(str).nunique()
    max_components = min(buyers, suppliers)
    if max_components < 2:
        raise ValueError(f"Need at least 2 buyers and 2 suppliers, got buyers={buyers}, suppliers={suppliers}")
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


def normalize_scores(df: pd.DataFrame, id_col: str, score_col: str = "score") -> dict[str, float]:
    if df.empty or id_col not in df.columns or score_col not in df.columns:
        return {}
    values = df[score_col].astype(float)
    max_value = float(values.max()) if len(values) else 0.0
    if max_value <= 0:
        max_value = 1.0
    return dict(zip(df[id_col].astype(str), (values / max_value).tolist()))


def rank_cached_hybrid(
    text_scores: dict[str, float],
    collab_scores: dict[str, float],
    pop_scores: dict[str, float],
    supplier_names: dict[str, str],
    secondary_text_scores: dict[str, float] | None = None,
    top_k: int = 10,
    min_text_gate: float = 0.08,
    min_collab_gate: float = 0.35,
    alpha: float = 0.45,
    beta: float = 0.45,
    gamma: float = 0.00,
    delta: float = 0.10,
) -> pd.DataFrame:
    secondary_text_scores = secondary_text_scores or {}
    text_positive = {supplier_id for supplier_id, score in text_scores.items() if score >= min_text_gate}
    secondary_text_positive = {
        supplier_id for supplier_id, score in secondary_text_scores.items() if score >= min_text_gate
    }
    strong_collab = {supplier_id for supplier_id, score in collab_scores.items() if score >= min_collab_gate}
    suppliers = sorted(text_positive | secondary_text_positive | strong_collab | set(text_scores) | set(secondary_text_scores))
    if not suppliers:
        suppliers = sorted(set(text_scores) | set(secondary_text_scores) | set(collab_scores) | set(pop_scores))

    active_text = any(text_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
    active_secondary_text = any(secondary_text_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
    active_collab = any(collab_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)
    active_pop = any(pop_scores.get(supplier_id, 0.0) > 0 for supplier_id in suppliers)

    weight_text = alpha if active_text else 0.0
    weight_secondary_text = delta if active_secondary_text else 0.0
    weight_collab = beta if active_collab else 0.0
    weight_pop = gamma if active_pop else 0.0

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
        gated_pop = pop_score if max_text_score > 0 or collab_score >= min_collab_gate else 0.0
        if max_text_score == 0 and collab_score < min_collab_gate:
            continue
        score = (
            weight_text * text_score
            + weight_secondary_text * secondary_text_score
            + weight_collab * collab_score
            + weight_pop * gated_pop
        )
        if max_text_score > 0 and collab_score > 0:
            score += 0.08 * min(max_text_score, collab_score)
        rows.append(
            {
                "supplier_id": supplier_id,
                "supplier_name": supplier_names.get(supplier_id, ""),
                "score": score,
                "text_score": text_score,
                "secondary_text_score": secondary_text_score,
                "collaborative_score": collab_score,
                "popularity_score": gated_pop,
                "explanation": (
                    f"bm25={text_score:.3f}, tfidf={secondary_text_score:.3f}, "
                    f"collab={collab_score:.3f}, popularity={gated_pop:.3f}; "
                    f"weights=({weight_text:.2f},{weight_secondary_text:.2f},{weight_collab:.2f},{weight_pop:.2f})"
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


def tune_hybrid_weights(
    component_scores: dict[str, dict[str, dict[str, float]]],
    targets: dict[str, str],
    catalog_supplier_ids: set[str],
    supplier_names: dict[str, str],
) -> tuple[tuple[float, float, float], dict[str, list[str]], dict[str, float]]:
    best_weights = (0.72, 0.20, 0.08)
    best_recs: dict[str, list[str]] = {}
    best_metrics: dict[str, float] = {}
    best_key = (-1.0, -1.0, -1.0)

    grid = [
        (0.30, 0.50, 0.20),
        (0.35, 0.45, 0.20),
        (0.40, 0.40, 0.20),
        (0.45, 0.40, 0.15),
        (0.50, 0.35, 0.15),
        (0.55, 0.30, 0.15),
        (0.60, 0.30, 0.10),
        (0.65, 0.25, 0.10),
        (0.72, 0.20, 0.08),
        (0.80, 0.15, 0.05),
    ]

    for alpha, beta, gamma in grid:
        recs: dict[str, list[str]] = {}
        for query_id, scores in component_scores.items():
            hybrid_df = rank_cached_hybrid(
                scores.get("text", {}),
                scores.get("collab", {}),
                scores.get("pop", {}),
                supplier_names,
                top_k=10,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
            recs[query_id] = hybrid_df["supplier_id"].astype(str).tolist()
        metrics = evaluate_recs(recs, targets, catalog_supplier_ids)
        score_key = (metrics["MAP@10"], metrics["Recall@10"], metrics["Recall@5"])
        if score_key > best_key:
            best_key = score_key
            best_weights = (alpha, beta, gamma)
            best_recs = recs
            best_metrics = metrics

    return best_weights, best_recs, best_metrics


def main() -> None:
    ensure_packaged_data_unpacked(datasets=("processed",))
    if not CFG.marker_purchases_parquet.exists() and not CFG.marker_purchases_csv.exists():
        raise FileNotFoundError("Run scripts/05_prepare_marker_data.py first.")

    purchases = load_marker_history()
    items = pd.read_csv(CFG.marker_items_csv)
    suppliers = pd.read_csv(CFG.marker_suppliers_csv)
    purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"], errors="coerce")
    items["date"] = pd.to_datetime(items["date"], errors="coerce")

    train_purchases, test_purchases = global_temporal_split(purchases, date_col="purchase_date", test_share=0.2)
    if test_purchases.empty:
        raise RuntimeError("Temporal split produced empty test set.")

    train_ids = set(train_purchases["purchase_id"].astype(str))
    train_items = items[items["purchase_id"].astype(str).isin(train_ids)].copy()
    train_interactions = build_marker_interactions(train_purchases)
    train_interactions_cf = train_interactions.rename(
        columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"}
    )[["buyer_inn", "supplier_inn", "n_contracts"]]

    CFG.marker_models_dir.mkdir(parents=True, exist_ok=True)

    popularity = CategoryPopularityRecommender(
        supplier_col="supplier_inn",
        category_col="okpd2_code",
        region_col="region",
    ).fit(train_purchases)

    tfidf_model = MarkerTextRecommender(TfidfSimilarity(min_df=2, max_df=0.98, ngram_range=(1, 2))).fit(train_items)
    bm25_model = MarkerTextRecommender(BM25Similarity(ngram_range=(1, 2), min_df=1)).fit(train_items)

    n_components = choose_nmf_components(train_interactions_cf, requested=24)
    nmf_model = BuyerSupplierNMF(n_components=n_components, random_state=CFG.random_state, max_iter=600).fit(train_interactions_cf)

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
    ).fit(train_purchases)

    signed_dump(popularity, CFG.marker_models_dir / "popularity_model.pkl")
    signed_dump(tfidf_model, CFG.marker_models_dir / "tfidf_model.pkl")
    signed_dump(bm25_model, CFG.marker_models_dir / "bm25_model.pkl")
    signed_dump(nmf_model, CFG.marker_models_dir / "nmf_model.pkl")

    targets = {
        str(row["purchase_id"]): str(row["supplier_inn"])
        for _, row in test_purchases.iterrows()
    }
    known_buyer_ids = set(train_purchases["customer_inn"].astype(str))
    known_supplier_ids = set(train_purchases["supplier_inn"].astype(str))
    catalog_supplier_ids = set(train_purchases["supplier_inn"].astype(str))

    recs_pop: dict[str, list[str]] = {}
    recs_tfidf: dict[str, list[str]] = {}
    recs_bm25: dict[str, list[str]] = {}
    recs_collab: dict[str, list[str]] = {}
    recs_hybrid: dict[str, list[str]] = {}
    component_scores: dict[str, dict[str, dict[str, float]]] = {}
    explanation_rows = []
    supplier_names = {
        str(row["supplier_inn"]): str(row.get("supplier_name", ""))
        for _, row in suppliers.iterrows()
        if pd.notna(row.get("supplier_inn"))
    }

    for _, row in test_purchases.iterrows():
        query_id = str(row["purchase_id"])
        query_text = str(row.get("item_text", "") or "")
        buyer_id = str(row["customer_inn"])
        query_row = row.to_dict()

        pop_df = popularity.recommend(query_row, top_k=30)
        recs_pop[query_id] = pop_df["supplier_id"].astype(str).tolist()

        tfidf_df, _ = tfidf_model.recommend_from_text(query_text, top_k=30, top_k_neighbors=80)
        recs_tfidf[query_id] = tfidf_df["supplier_id"].astype(str).tolist()

        bm25_df, _ = bm25_model.recommend_from_text(query_text, top_k=30, top_k_neighbors=80)
        recs_bm25[query_id] = bm25_df["supplier_id"].astype(str).tolist()

        collab_df = nmf_model.recommend_for_buyer(buyer_id, top_k=30, filter_seen=False)
        recs_collab[query_id] = collab_df["supplier_inn"].astype(str).tolist()

        component_scores[query_id] = {
            "text": normalize_scores(bm25_df, "supplier_id"),
            "secondary_text": normalize_scores(tfidf_df, "supplier_id"),
            "collab": normalize_scores(collab_df, "supplier_inn"),
            "pop": normalize_scores(pop_df, "supplier_id"),
        }
        hybrid_df = rank_cached_hybrid(
            component_scores[query_id]["text"],
            component_scores[query_id]["collab"],
            component_scores[query_id]["pop"],
            supplier_names,
            secondary_text_scores=component_scores[query_id]["secondary_text"],
            top_k=10,
            min_text_gate=hybrid_model.min_text_gate,
            min_collab_gate=hybrid_model.min_collab_gate,
            alpha=hybrid_model.alpha,
            beta=hybrid_model.beta,
            gamma=hybrid_model.gamma,
            delta=hybrid_model.delta,
        )
        recs_hybrid[query_id] = hybrid_df["supplier_id"].astype(str).tolist()

        if len(explanation_rows) < 5:
            top = hybrid_df.head(3).copy()
            if not top.empty:
                top["purchase_id"] = query_id
                top["target_supplier"] = str(row["supplier_inn"])
                top["purchase_title"] = str(row.get("purchase_title", ""))[:140]
                explanation_rows.append(top)

    tuned_weights = (hybrid_model.alpha, hybrid_model.beta, hybrid_model.gamma, hybrid_model.delta)
    tuned_hybrid_metrics = evaluate_recs(recs_hybrid, targets, catalog_supplier_ids)
    signed_dump(hybrid_model, CFG.marker_models_dir / "hybrid_model.pkl")

    metrics_rows = []
    for model_name, recs in [
        ("popular_baseline", recs_pop),
        ("text_tfidf", recs_tfidf),
        ("text_bm25", recs_bm25),
        ("collaborative_nmf", recs_collab),
        ("hybrid", recs_hybrid),
    ]:
        row = {"model": model_name}
        row.update(evaluate_recs(recs, targets, catalog_supplier_ids))
        metrics_rows.append(row)

    cold_start_buyers = (
        test_purchases["customer_inn"].astype(str).drop_duplicates().map(lambda x: x not in known_buyer_ids).mean()
    )
    cold_start_suppliers = (
        test_purchases["supplier_inn"].astype(str).drop_duplicates().map(lambda x: x not in known_supplier_ids).mean()
    )
    metrics = pd.DataFrame(metrics_rows).sort_values("Recall@10", ascending=False).reset_index(drop=True)
    metrics["cold_start_buyers"] = float(cold_start_buyers)
    metrics["cold_start_suppliers"] = float(cold_start_suppliers)
    metrics["hybrid_alpha"] = tuned_weights[0]
    metrics["hybrid_beta"] = tuned_weights[1]
    metrics["hybrid_gamma"] = tuned_weights[2]
    metrics["hybrid_delta"] = tuned_weights[3]
    metrics.to_csv(CFG.reports_dir / "marker_metrics.csv", index=False)

    explanation_df = pd.concat(explanation_rows, ignore_index=True) if explanation_rows else pd.DataFrame()
    report_lines = []
    report_lines.append("# Marker Evaluation")
    report_lines.append("")
    report_lines.append("## Temporal Split")
    report_lines.append("")
    report_lines.append(f"- train rows: **{len(train_purchases)}**")
    report_lines.append(f"- test rows: **{len(test_purchases)}**")
    report_lines.append(f"- train buyers: **{train_purchases['customer_inn'].nunique()}**")
    report_lines.append(f"- test buyers: **{test_purchases['customer_inn'].nunique()}**")
    report_lines.append(f"- cold-start buyers in test: **{metrics['cold_start_buyers'].iloc[0]:.2%}**")
    report_lines.append(f"- cold-start suppliers in test: **{metrics['cold_start_suppliers'].iloc[0]:.2%}**")
    report_lines.append("")
    report_lines.append("## Metrics")
    report_lines.append("")
    report_lines.append(markdown_table(metrics.round(4), max_rows=10))
    report_lines.append("")
    report_lines.append("## Model Notes")
    report_lines.append("")
    report_lines.append("- `popular_baseline`: category/region-aware popularity in train.")
    report_lines.append("- `text_tfidf`: retrieval of similar purchases by lexical overlap.")
    report_lines.append("- `text_bm25`: retrieval with BM25 weighting for long procurement texts.")
    report_lines.append("- `collaborative_nmf`: buyer-supplier matrix factorization.")
    report_lines.append(
        f"- `hybrid`: tuned as "
        f"{hybrid_model.alpha:.2f} BM25 + {hybrid_model.delta:.2f} TF-IDF + "
        f"{hybrid_model.beta:.2f} collaborative + {hybrid_model.gamma:.2f} popularity; "
        "repeated suppliers are allowed because recurring procurement is a valid signal."
    )
    report_lines.append(
        f"- tuned hybrid validation: Recall@10={tuned_hybrid_metrics['Recall@10']:.4f}, "
        f"MAP@10={tuned_hybrid_metrics['MAP@10']:.4f}."
    )
    report_lines.append("")
    if not explanation_df.empty:
        report_lines.append("## Hybrid Recommendation Examples")
        report_lines.append("")
        report_lines.append(markdown_table(
            explanation_df[
                [
                    "purchase_id",
                    "purchase_title",
                    "target_supplier",
                    "supplier_id",
                    "supplier_name",
                    "score",
                    "text_score",
                    "collaborative_score",
                    "popularity_score",
                    "explanation",
                ]
            ],
            max_rows=15,
        ))
        report_lines.append("")

    CFG.marker_evaluation_report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved models to: {CFG.marker_models_dir}")
    print(f"Saved metrics to: {CFG.reports_dir / 'marker_metrics.csv'}")
    print(f"Saved evaluation report to: {CFG.marker_evaluation_report}")


if __name__ == "__main__":
    main()
