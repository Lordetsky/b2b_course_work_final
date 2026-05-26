from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .optimizer import ProcurementOptimizer


def _ensure_frame(candidates: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(candidates, pd.DataFrame):
        return candidates.copy()
    return pd.DataFrame(candidates or [])


def _score_ranked_suppliers(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    scored = df.copy()
    scored["price_per_unit"] = pd.to_numeric(scored.get("price_per_unit"), errors="coerce")
    scored["quality_score"] = pd.to_numeric(scored.get("quality_score"), errors="coerce")
    scored["lead_days"] = pd.to_numeric(scored.get("lead_days"), errors="coerce")
    scored["text_score"] = pd.to_numeric(scored.get("text_score"), errors="coerce").fillna(0.0)
    scored["logistics_cost"] = pd.to_numeric(scored.get("logistics_cost"), errors="coerce")

    max_price = float(scored["price_per_unit"].max()) if scored["price_per_unit"].notna().any() else 1.0
    max_lead = float(scored["lead_days"].max()) if scored["lead_days"].notna().any() else 1.0
    max_text = float(scored["text_score"].max()) if scored["text_score"].notna().any() else 1.0
    scored["price_component"] = 1.0 - (scored["price_per_unit"] / max(max_price, 1.0)).clip(0, 1)
    scored["lead_component"] = 1.0 - (scored["lead_days"] / max(max_lead, 1.0)).clip(0, 1)
    scored["quality_component"] = scored["quality_score"].fillna(0.0).clip(0, 1)
    scored["logistics_component"] = 1.0 - scored["logistics_cost"].fillna(0.2).clip(0, 1)
    scored["text_relevance_score"] = (scored["text_score"] / max(max_text, 1.0)).clip(0, 1)
    scored["optimizer_score"] = (
        0.35 * scored["text_relevance_score"]
        + 0.20 * scored["price_component"]
        + 0.20 * scored["quality_component"]
        + 0.15 * scored["lead_component"]
        + 0.10 * scored["logistics_component"]
    ).clip(0, 1)
    return scored.sort_values(["optimizer_score", "text_relevance_score"], ascending=False).reset_index(drop=True)


def rank_suppliers(candidates: list[dict[str, Any]] | pd.DataFrame, model_name: str = "bm25") -> list[dict[str, Any]]:
    del model_name
    df = _score_ranked_suppliers(_ensure_frame(candidates))
    return df.to_dict("records")


def _strategy_tradeoff(strategy: str) -> str:
    mapping = {
        "balanced": "trade-off across cost, delivery, quality and logistics",
        "cheapest": "lowest cost, with possible quality or lead-time compromise",
        "fastest": "shorter delivery, potentially at a higher price",
        "highest_quality": "stronger quality threshold, potentially at a higher price",
    }
    return mapping.get(strategy, "mixed trade-off")


def optimize_procurement_strategy(
    ranked_suppliers: list[dict[str, Any]] | pd.DataFrame,
    strategy: str,
    allow_split: bool = True,
    parsed_request: dict[str, Any] | None = None,
    buyer_inn: str = "7700000000",
) -> dict[str, Any]:
    offers = _ensure_frame(ranked_suppliers)
    if offers.empty:
        return {"error": "No ranked suppliers available for optimization."}

    optimizer = ProcurementOptimizer(
        max_supplier_share=0.80 if allow_split else 1.0,
        logistics_weight=0.30,
    )
    request = dict(parsed_request or {})
    request["strategy_mode"] = strategy
    return optimizer.optimize_market_offers(offers, buyer_inn=buyer_inn, request=request)


def compare_strategies(
    ranked_suppliers: list[dict[str, Any]] | pd.DataFrame,
    parsed_request: dict[str, Any] | None = None,
    buyer_inn: str = "7700000000",
    allow_split: bool = True,
) -> dict[str, Any]:
    offers = _ensure_frame(ranked_suppliers)
    if offers.empty:
        return {"table": pd.DataFrame(), "details": {}}

    rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for strategy in ["balanced", "cheapest", "fastest", "highest_quality"]:
        result = optimize_procurement_strategy(
            offers,
            strategy=strategy,
            allow_split=allow_split,
            parsed_request=parsed_request,
            buyer_inn=buyer_inn,
        )
        details[strategy] = result
        if "error" in result:
            rows.append(
                {
                    "strategy": strategy,
                    "total_cost": np.nan,
                    "avg_delivery_days": np.nan,
                    "avg_quality_score": np.nan,
                    "avg_logistics_score": np.nan,
                    "optimizer_score": np.nan,
                    "main_tradeoff": str(result["error"]),
                    "selected_suppliers": 0,
                }
            )
            continue

        totals = result.get("totals", {})
        strategy_rows = result.get("strategy", [])
        weighted_logistics = 0.0
        for row in strategy_rows:
            share = float(row.get("share_pct", 0.0)) / 100.0
            weighted_logistics += share * float(row.get("logistics_cost", 0.0))
        logistics_score = max(0.0, 1.0 - weighted_logistics)

        total_cost = totals.get("estimated_total_cost")
        quality_score = totals.get("weighted_quality")
        lead_days = totals.get("weighted_lead_days")
        optimizer_score = (
            0.40 * logistics_score
            + 0.30 * float(quality_score or 0.0)
            + 0.15 * (1.0 / max(float(lead_days or 999.0), 1.0))
            + 0.15 * (1.0 / max(float(total_cost or 1e9), 1.0)) * 1e6
        )

        rows.append(
            {
                "strategy": strategy,
                "total_cost": total_cost,
                "avg_delivery_days": lead_days,
                "avg_quality_score": quality_score,
                "avg_logistics_score": logistics_score,
                "optimizer_score": round(float(optimizer_score), 3),
                "main_tradeoff": _strategy_tradeoff(strategy),
                "selected_suppliers": int(totals.get("num_active_suppliers", 0)),
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        numeric_cols = [
            "total_cost",
            "avg_delivery_days",
            "avg_quality_score",
            "avg_logistics_score",
            "optimizer_score",
        ]
        for col in numeric_cols:
            table[col] = pd.to_numeric(table[col], errors="coerce")
    return {"table": table, "details": details}
