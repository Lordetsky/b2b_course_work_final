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


def main() -> None:
    if not CFG.marker_purchases_parquet.exists() and not CFG.marker_purchases_csv.exists():
        raise FileNotFoundError("Run scripts/05_prepare_marker_data.py first.")

    purchases = (
        pd.read_parquet(CFG.marker_purchases_parquet)
        if CFG.marker_purchases_parquet.exists()
        else pd.read_csv(CFG.marker_purchases_csv)
    )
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
        alpha=0.65,
        beta=0.20,
        gamma=0.15,
    ).fit(train_purchases)

    signed_dump(popularity, CFG.marker_models_dir / "popularity_model.pkl")
    signed_dump(tfidf_model, CFG.marker_models_dir / "tfidf_model.pkl")
    signed_dump(bm25_model, CFG.marker_models_dir / "bm25_model.pkl")
    signed_dump(nmf_model, CFG.marker_models_dir / "nmf_model.pkl")
    signed_dump(hybrid_model, CFG.marker_models_dir / "hybrid_model.pkl")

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
    explanation_rows = []

    for _, row in test_purchases.iterrows():
        query_id = str(row["purchase_id"])
        query_text = str(row.get("item_text", "") or "")
        buyer_id = str(row["customer_inn"])
        query_row = row.to_dict()

        pop_df = popularity.recommend(query_row, top_k=10)
        recs_pop[query_id] = pop_df["supplier_id"].astype(str).tolist()

        tfidf_df, _ = tfidf_model.recommend_from_text(query_text, top_k=10, top_k_neighbors=50)
        recs_tfidf[query_id] = tfidf_df["supplier_id"].astype(str).tolist()

        bm25_df, _ = bm25_model.recommend_from_text(query_text, top_k=10, top_k_neighbors=50)
        recs_bm25[query_id] = bm25_df["supplier_id"].astype(str).tolist()

        collab_df = nmf_model.recommend_for_buyer(buyer_id, top_k=10, filter_seen=False)
        recs_collab[query_id] = collab_df["supplier_inn"].astype(str).tolist()

        hybrid_df = hybrid_model.recommend(query_row, query_text, buyer_id, top_k=10)
        recs_hybrid[query_id] = hybrid_df["supplier_id"].astype(str).tolist()

        if len(explanation_rows) < 5:
            top = hybrid_df.head(3).copy()
            if not top.empty:
                top["purchase_id"] = query_id
                top["target_supplier"] = str(row["supplier_inn"])
                top["purchase_title"] = str(row.get("purchase_title", ""))[:140]
                explanation_rows.append(top)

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
    report_lines.append("- `hybrid`: 0.65 BM25 + 0.20 collaborative + 0.15 popularity.")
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
