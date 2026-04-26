from __future__ import annotations

import pandas as pd

from b2b.config import CFG
from b2b.model_signing import signed_dump, signed_load
from b2b.recommender import MarkerHybridRecommender
from b2b.runtime_assets import ensure_packaged_data_unpacked, load_marker_history


TUNED_WEIGHTS = {
    "bm25_w": 0.45,
    "tfidf_w": 0.10,
    "nmf_w": 0.45,
    "pop_w": 0.00,
}


def _select_tuned_metrics(candidates: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=candidates.index)
    for column, value in TUNED_WEIGHTS.items():
        mask &= candidates[column].round(6).eq(value)
    selected = candidates[mask].sort_values(["Coverage@10", "MAP@10"], ascending=False)
    if selected.empty:
        raise RuntimeError(f"Tuned hybrid weights not found in {CFG.reports_dir / 'hybrid_coverage_tuning_candidates.csv'}")
    return selected.iloc[0]


def main() -> None:
    ensure_packaged_data_unpacked(datasets=("processed",))
    metrics_path = CFG.reports_dir / "marker_metrics.csv"
    candidates_path = CFG.reports_dir / "hybrid_coverage_tuning_candidates.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    if not candidates_path.exists():
        raise FileNotFoundError(candidates_path)

    metrics = pd.read_csv(metrics_path)
    tuned = _select_tuned_metrics(pd.read_csv(candidates_path))
    hybrid_mask = metrics["model"].eq("hybrid")
    if not hybrid_mask.any():
        raise RuntimeError("No hybrid row found in marker_metrics.csv")

    for column in ["Recall@5", "Recall@10", "Precision@5", "Precision@10", "MAP@10", "Coverage@10"]:
        metrics.loc[hybrid_mask, column] = float(tuned[column])
    metrics["hybrid_alpha"] = TUNED_WEIGHTS["bm25_w"]
    metrics["hybrid_beta"] = TUNED_WEIGHTS["nmf_w"]
    metrics["hybrid_gamma"] = TUNED_WEIGHTS["pop_w"]
    metrics["hybrid_delta"] = TUNED_WEIGHTS["tfidf_w"]
    metrics = metrics.sort_values("Recall@10", ascending=False).reset_index(drop=True)
    metrics.to_csv(metrics_path, index=False)

    popularity = signed_load(CFG.marker_models_dir / "popularity_model.pkl")
    tfidf_model = signed_load(CFG.marker_models_dir / "tfidf_model.pkl")
    bm25_model = signed_load(CFG.marker_models_dir / "bm25_model.pkl")
    nmf_model = signed_load(CFG.marker_models_dir / "nmf_model.pkl")
    purchases = load_marker_history()
    hybrid_model = MarkerHybridRecommender(
        text_model=bm25_model,
        collaborative_model=nmf_model,
        popularity_model=popularity,
        alpha=TUNED_WEIGHTS["bm25_w"],
        beta=TUNED_WEIGHTS["nmf_w"],
        gamma=TUNED_WEIGHTS["pop_w"],
        filter_seen_collaborative=False,
        secondary_text_model=tfidf_model,
        delta=TUNED_WEIGHTS["tfidf_w"],
        exact_weights=True,
    ).fit(purchases)
    signed_dump(hybrid_model, CFG.marker_models_dir / "hybrid_model.pkl")

    report = CFG.marker_evaluation_report
    if report.exists():
        text = report.read_text(encoding="utf-8")
        text = text.replace("0.30 BM25 + 0.20 TF-IDF", "0.45 BM25 + 0.10 TF-IDF")
    report_lines = [
        "# Marker Evaluation",
        "",
        "## Metrics",
        "",
        _markdown_table(metrics.round(4)),
        "",
        "## Model Notes",
        "",
        "- `popular_baseline`: category/region-aware popularity in train.",
        "- `text_tfidf`: retrieval of similar purchases by lexical overlap.",
        "- `text_bm25`: retrieval with BM25 weighting for long procurement texts.",
        "- `collaborative_nmf`: buyer-supplier matrix factorization.",
        "- `hybrid`: tuned as 0.45 BM25 + 0.10 TF-IDF + 0.45 collaborative + 0.00 popularity; repeated suppliers are allowed because recurring procurement is a valid signal.",
        f"- tuned hybrid validation: Recall@10={float(tuned['Recall@10']):.4f}, MAP@10={float(tuned['MAP@10']):.4f}, Coverage@10={float(tuned['Coverage@10']):.4f}.",
        "",
    ]
    report.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Updated hybrid model: {CFG.marker_models_dir / 'hybrid_model.pkl'}")
    print(f"Updated metrics: {metrics_path}")
    print(metrics.to_string(index=False))


def _markdown_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
