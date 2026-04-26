from __future__ import annotations

import pandas as pd

from b2b.config import CFG
from b2b.model_signing import signed_load
from b2b.optimizer import ProcurementOptimizer
from b2b.runtime_assets import ensure_marker_models_ready, ensure_packaged_data_unpacked, load_marker_history


def main() -> None:
    ensure_packaged_data_unpacked(datasets=("processed",))
    ensure_marker_models_ready()
    if not CFG.marker_purchases_parquet.exists() and not CFG.marker_purchases_csv.exists():
        raise FileNotFoundError("Run scripts/05_prepare_marker_data.py first.")

    purchases = load_marker_history()
    suppliers = pd.read_csv(CFG.marker_suppliers_csv)
    hybrid = signed_load(CFG.marker_models_dir / "hybrid_model.pkl")

    sample = purchases.iloc[0].to_dict()
    query_text = str(sample.get("item_text", "") or "")
    buyer_inn = str(sample["customer_inn"])
    query_row = sample

    recommendations = hybrid.recommend(query_row, query_text, buyer_inn, top_k=8)
    category_suppliers = (
        purchases[purchases["okpd2_code"].astype(str) == str(sample.get("okpd2_code", ""))]
        ["supplier_inn"]
        .astype(str)
        .value_counts()
        .head(8)
        .index
        .tolist()
    )
    candidate_inns = list(dict.fromkeys(recommendations["supplier_id"].astype(str).tolist() + category_suppliers))

    optimizer = ProcurementOptimizer(logistics_weight=0.30)
    optimizer.build_profiles_from_marker(purchases)

    comparison = optimizer.compare_suppliers(
        candidate_inns=candidate_inns,
        buyer_inn=buyer_inn,
        demand=100.0,
        item_text=query_text,
    )
    result = optimizer.optimize(
        candidate_inns=candidate_inns,
        buyer_inn=buyer_inn,
        demand=100.0,
        quality_threshold="medium",
        item_text=query_text,
    )

    print("=== SAMPLE QUERY ===")
    print(sample["purchase_title"])
    print(f"Buyer INN: {buyer_inn}")
    print()

    print("=== CANDIDATE SUPPLIERS ===")
    print(recommendations[["supplier_id", "supplier_name", "score", "text_score", "collaborative_score", "popularity_score"]].to_string(index=False))
    print()

    print("=== COMPARISON TABLE ===")
    print(comparison.to_string(index=False))
    print()

    print("=== OPTIMAL STRATEGY ===")
    print("Totals:", result["totals"])
    for row in result["strategy"]:
        print(
            f"#{row['rank']} {row['supplier_inn']}: "
            f"{row['share_pct']}% | quality={row['quality_tier']} | "
            f"logistics={row['logistics_cost']} | price_index={row['price_index']}"
        )
    print()
    print("=== EXPLANATION ===")
    print(result["explanation"])


if __name__ == "__main__":
    main()
