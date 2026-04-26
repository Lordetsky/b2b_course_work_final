from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MPL_DIR = _PROJECT_ROOT / "logs" / "matplotlib"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

import matplotlib.pyplot as plt
import pandas as pd

from b2b.build_interactions import matrix_density
from b2b.config import CFG
from b2b.runtime_assets import ensure_packaged_data_unpacked, load_marker_history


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


def save_interactions_distribution(purchases: pd.DataFrame) -> None:
    buyer_counts = purchases.groupby("customer_inn")["purchase_id"].nunique().sort_values(ascending=False)
    supplier_counts = purchases.groupby("supplier_inn")["purchase_id"].nunique().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(buyer_counts.values, bins=30, color="#4F46E5", alpha=0.85)
    axes[0].set_title("Purchases per buyer")
    axes[0].set_xlabel("Contracts")
    axes[0].set_ylabel("Buyers")

    axes[1].hist(supplier_counts.values, bins=30, color="#059669", alpha=0.85)
    axes[1].set_title("Purchases per supplier")
    axes[1].set_xlabel("Contracts")
    axes[1].set_ylabel("Suppliers")

    fig.tight_layout()
    fig.savefig(CFG.reports_figures / "marker_interactions_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_top_categories_plot(purchases: pd.DataFrame) -> pd.DataFrame:
    cats = (
        purchases["okpd2_name"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    cats = cats[cats != ""].value_counts().head(20).reset_index()
    cats.columns = ["okpd2_name", "n_purchases"]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(cats["okpd2_name"][::-1], cats["n_purchases"][::-1], color="#7C3AED", alpha=0.9)
    ax.set_title("Top-20 OKPD2 categories")
    ax.set_xlabel("Purchases")
    fig.tight_layout()
    fig.savefig(CFG.reports_figures / "marker_top_categories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return cats


def save_text_lengths_plot(purchases: pd.DataFrame) -> pd.Series:
    text_lengths = (
        purchases["item_text"]
        .fillna("")
        .astype(str)
        .map(lambda x: len(x.split()))
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(text_lengths, bins=40, color="#EA580C", alpha=0.85)
    ax.set_title("Item text lengths")
    ax.set_xlabel("Tokens")
    ax.set_ylabel("Purchases")
    fig.tight_layout()
    fig.savefig(CFG.reports_figures / "marker_text_lengths.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return text_lengths


def main() -> None:
    ensure_packaged_data_unpacked(datasets=("processed",))
    if not CFG.marker_purchases_parquet.exists() and not CFG.marker_purchases_csv.exists():
        raise FileNotFoundError("Run scripts/05_prepare_marker_data.py first.")

    purchases = load_marker_history()
    interactions = pd.read_csv(CFG.marker_interactions_csv)
    purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"], errors="coerce")

    buyer_counts = (
        purchases.groupby("customer_inn")["purchase_id"].nunique().sort_values(ascending=False).reset_index(name="n_purchases")
    )
    supplier_counts = (
        purchases.groupby("supplier_inn")["purchase_id"].nunique().sort_values(ascending=False).reset_index(name="n_purchases")
    )
    text_lengths = save_text_lengths_plot(purchases)
    top_categories = save_top_categories_plot(purchases)
    save_interactions_distribution(purchases)

    density = matrix_density(
        interactions.rename(columns={"buyer_id": "buyer_inn", "supplier_id": "supplier_inn"}),
        "buyer_inn",
        "supplier_inn",
    )
    empty_text_share = float(purchases["item_text"].fillna("").astype(str).str.strip().eq("").mean())
    unique_texts = int(purchases["item_text"].fillna("").astype(str).nunique())
    price_share = float(purchases["final_price"].notna().mean())
    region_share = float(purchases["region"].fillna("").astype(str).str.strip().ne("").mean())
    date_min = purchases["purchase_date"].min()
    date_max = purchases["purchase_date"].max()

    report_lines: list[str] = []
    report_lines.append("# Marker Data Quality")
    report_lines.append("")
    report_lines.append("## Summary")
    report_lines.append("")
    report_lines.append(f"- purchases rows: **{len(purchases)}**")
    report_lines.append(f"- unique buyers: **{purchases['customer_inn'].nunique()}**")
    report_lines.append(f"- unique suppliers: **{purchases['supplier_inn'].nunique()}**")
    report_lines.append(f"- buyer-supplier interactions: **{len(interactions)}**")
    report_lines.append(f"- buyer × supplier density: **{density:.6f}**")
    report_lines.append(f"- empty `item_text` share: **{empty_text_share:.2%}**")
    report_lines.append(f"- unique `item_text`: **{unique_texts}**")
    report_lines.append(f"- rows with final price: **{price_share:.2%}**")
    report_lines.append(f"- rows with region: **{region_share:.2%}**")
    report_lines.append(f"- date range: **{date_min.date()}** .. **{date_max.date()}**")
    report_lines.append("")
    report_lines.append("## Top Buyers")
    report_lines.append("")
    report_lines.append(markdown_table(buyer_counts.rename(columns={"customer_inn": "buyer_inn"}), max_rows=20))
    report_lines.append("")
    report_lines.append("## Top Suppliers")
    report_lines.append("")
    report_lines.append(markdown_table(supplier_counts.rename(columns={"supplier_inn": "supplier_inn"}), max_rows=20))
    report_lines.append("")
    report_lines.append("## Purchase Distribution")
    report_lines.append("")
    report_lines.append(f"- median purchases per buyer: **{buyer_counts['n_purchases'].median():.1f}**")
    report_lines.append(f"- mean purchases per buyer: **{buyer_counts['n_purchases'].mean():.2f}**")
    report_lines.append(f"- median purchases per supplier: **{supplier_counts['n_purchases'].median():.1f}**")
    report_lines.append(f"- mean purchases per supplier: **{supplier_counts['n_purchases'].mean():.2f}**")
    report_lines.append("")
    report_lines.append("## Top OKPD2 Categories")
    report_lines.append("")
    report_lines.append(markdown_table(top_categories, max_rows=20))
    report_lines.append("")
    report_lines.append("## Text Diagnostics")
    report_lines.append("")
    report_lines.append(f"- median item_text length: **{text_lengths.median():.1f} tokens**")
    report_lines.append(f"- mean item_text length: **{text_lengths.mean():.2f} tokens**")
    report_lines.append("")
    report_lines.append("## Figures")
    report_lines.append("")
    report_lines.append("- `reports/figures/marker_interactions_distribution.png`")
    report_lines.append("- `reports/figures/marker_top_categories.png`")
    report_lines.append("- `reports/figures/marker_text_lengths.png`")
    report_lines.append("")

    CFG.marker_quality_report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved report: {CFG.marker_quality_report}")
    print(f"Saved figures under: {CFG.reports_figures}")


if __name__ == "__main__":
    main()
