from __future__ import annotations

import pandas as pd
import pytest

from b2b.optimizer import ProcurementOptimizer
from b2b.procurement_copilot import normalize_supplier_offers


@pytest.fixture()
def two_supplier_catalog() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "supplier_inn": ["7701000001", "5005000005"],
            "supplier_name": ["Supplier A", "Supplier B"],
            "product_name": ["Кирпич облицовочный", "Кирпич рядовой"],
            "description": ["морозостойкий", "стандартный"],
            "material": ["керамика", "керамика"],
            "unit": ["шт", "шт"],
            "price_per_unit": [25.0, 18.0],
            "available_quantity": [600.0, 600.0],
            "quality_score": [0.85, 0.55],
            "quality_label": ["high", "medium"],
            "lead_days": [5.0, 9.0],
            "region": ["Москва", "Рязань"],
        }
    )
    return normalize_supplier_offers(raw)


def test_optimize_market_offers_happy_path_balances_demand(two_supplier_catalog: pd.DataFrame):
    optimizer = ProcurementOptimizer(max_supplier_share=0.7, logistics_weight=0.3)
    request = {
        "quantity": 1000,
        "unit": "шт",
        "materials": ["керамика"],
        "quality_threshold": "medium",
        "strategy_mode": "balanced",
    }
    result = optimizer.optimize_market_offers(
        two_supplier_catalog, buyer_inn="7700000000", request=request
    )
    assert "error" not in result
    totals = result["totals"]
    assert totals["demand"] == pytest.approx(1000.0)
    assigned = sum(row["allocated_quantity"] for row in result["strategy"])
    assert assigned == pytest.approx(1000.0, abs=1.0)
    assert all(row["share_pct"] <= 70.5 for row in result["strategy"])
    for row in result["strategy"]:
        assert row["quality_tier"] in {"high", "medium", "low"}


def test_optimize_market_offers_refuses_when_demand_exceeds_supply(
    two_supplier_catalog: pd.DataFrame,
):
    optimizer = ProcurementOptimizer()
    request = {
        "quantity": 10_000,
        "unit": "шт",
        "materials": ["керамика"],
        "quality_threshold": "medium",
    }
    result = optimizer.optimize_market_offers(
        two_supplier_catalog, buyer_inn="7700000000", request=request
    )
    assert "error" in result
    assert "Недостаточный суммарный объём" in result["error"]


def test_optimize_market_offers_zero_demand_returns_error(two_supplier_catalog: pd.DataFrame):
    optimizer = ProcurementOptimizer()
    result = optimizer.optimize_market_offers(
        two_supplier_catalog,
        buyer_inn="7700000000",
        request={"quantity": 0, "unit": "шт", "materials": ["керамика"]},
    )
    assert "error" in result


def test_compare_strategy_variants_returns_one_row_per_mode(two_supplier_catalog: pd.DataFrame):
    optimizer = ProcurementOptimizer()
    table = optimizer.compare_strategy_variants(
        two_supplier_catalog,
        buyer_inn="7700000000",
        request={"quantity": 500, "unit": "шт", "materials": ["керамика"]},
    )
    assert set(table["variant_id"]) >= {"balanced", "cheapest", "fastest", "highest_quality"}
