import os
import sys
from pathlib import Path

import pandas as pd
import pytest

from b2b.copilot_service import parse_complex_procurement_request, run_procurement_recommendation
from b2b.optimizer import ProcurementOptimizer
from b2b.procurement_copilot import (
    ProcurementStrategyEngine,
    build_demo_offer_catalog,
    normalize_supplier_offers,
    parse_user_query_rules,
)
from b2b.operational_db import (
    create_user_offer,
    init_operational_db,
    list_user_offers,
    set_supplier_offer_active,
)
from b2b.service_db import (
    authenticate_user,
    create_request,
    create_user,
    init_service_db,
    list_requests,
)


@pytest.fixture
def simple_offers():
    raw = pd.DataFrame(
        {
            "supplier_inn": ["7701", "7702", "7703"],
            "supplier_name": ["A", "B", "C"],
            "product_name": [
                "Лист нержавеющий AISI 304",
                "Лист нержавеющий AISI 430",
                "Лист алюминиевый",
            ],
            "description": [
                "нержавеющая сталь для ответственных деталей",
                "экономичная нержавеющая сталь",
                "алюминий для некритичных задач",
            ],
            "material": ["нержавеющая сталь", "нержавеющая сталь", "алюминий"],
            "unit": ["кг", "кг", "кг"],
            "price_per_unit": [280, 240, 220],
            "available_quantity": [1000, 1000, 1000],
            "quality_label": ["high", "low", "medium"],
            "lead_days": [5, 8, 6],
            "region": ["Москва", "Тула", "Казань"],
        }
    )
    return normalize_supplier_offers(raw)


def test_parse_user_query_rules_extracts_material_and_quantity():
    parsed = parse_user_query_rules(
        "Нужны листы из нержавейки, 1200 кг, часть может быть базового качества, доставка в Москву"
    )
    assert parsed["quantity"] == 1200.0
    assert parsed["unit"] == "кг"
    assert "нержавеющая сталь" in parsed["materials"]
    assert parsed["mixed_quality_allowed"] is True
    assert parsed["delivery_region"]


def test_market_optimizer_builds_split_strategy(simple_offers):
    optimizer = ProcurementOptimizer(logistics_weight=0.30)
    request = {
        "quantity": 900,
        "unit": "кг",
        "materials": ["нержавеющая сталь"],
        "quality_threshold": "medium",
        "mixed_quality_allowed": True,
        "critical_share": 0.3,
        "priorities": ["price", "logistics"],
    }
    result = optimizer.optimize_market_offers(simple_offers, buyer_inn="7700000000", request=request)
    assert "error" not in result
    assert len(result["strategy"]) >= 1
    assert result["totals"]["weighted_quality"] >= 0.45


def test_strategy_engine_returns_candidates(simple_offers):
    engine = ProcurementStrategyEngine(
        purchases=pd.DataFrame(),
        supplier_offers=simple_offers,
        use_llm=False,
    )
    result = engine.recommend_strategy(
        query_text="Нужны листы из нержавейки 500 кг, важна цена",
        buyer_inn="7700000000",
    )
    assert "error" not in result
    assert not result["candidates"].empty
    assert len(result["optimization"]["strategy"]) >= 1


def test_service_db_auth_and_request_flow(tmp_path: Path):
    db_path = tmp_path / "service.sqlite3"
    init_service_db(db_path)
    user_id = create_user(
        email="demo@example.com",
        password="secret123",
        full_name="Demo User",
        company_name="Demo Co",
        role="buyer",
        inn="7700000000",
        region="Москва",
        db_path=db_path,
    )
    user = authenticate_user("demo@example.com", "secret123", db_path=db_path)
    assert user is not None
    assert user["id"] == user_id

    create_request(
        user_id=user_id,
        buyer_inn="7700000000",
        buyer_name="Demo Co",
        query_text="Нужны панели 100 м2",
        quantity=100,
        unit="м²",
        quality_threshold="medium",
        delivery_region="Москва",
        db_path=db_path,
    )
    requests_df = list_requests(user_id=user_id, db_path=db_path)
    assert len(requests_df) == 1


def test_parse_complex_procurement_request_extracts_multiple_construction_items():
    parsed = parse_complex_procurement_request(
        "Хочу построить жилой комплекс. Нужна арматура 100 тонн и кирпичи 500 000 штук. "
        "300 000 кирпичей можно взять бюджетные для внутренних стен, "
        "200 000 нужны качественные морозостойкие для фасада."
    )
    assert parsed.project_type in {"residential_complex", "general_construction"}
    assert len(parsed.items) >= 3
    item_names = {item.item_name for item in parsed.items}
    assert "rebar" in item_names
    assert any(item.material_type == "brick" and item.use_case == "internal_walls" for item in parsed.items)
    assert any("frost_resistance" in item.required_properties for item in parsed.items)


def test_run_procurement_recommendation_builds_procurement_plan_for_construction_case():
    result = run_procurement_recommendation(
        request_text=(
            "Хочу построить жилой комплекс. Нужна арматура 100 тонн и кирпичи 500 000 штук. "
            "300 000 кирпичей можно взять бюджетные для внутренних стен, "
            "200 000 нужны качественные морозостойкие для фасада."
        ),
        filters={
            "priority": "balanced",
            "allow_split_strategy": True,
            "region": "Москва",
            "matching_mode": "mixed",
        },
        data_source="Demo dataset",
    )
    assert len(result["parsed_items"]) >= 3
    assert not result["strategy_table"].empty
    plan = result["selected_strategy_plan"]
    assert plan["total_estimated_cost"] is not None
    assert len(plan["allocations"]) >= 3
    assert result["copilot"]["confidence_level"] in {"high", "medium", "low"}


def test_service_offer_active_flag_excludes_inactive_offers_from_active_listing(tmp_path: Path):
    db_path = tmp_path / "operational.sqlite3"
    init_operational_db(db_path)
    offer_id = create_user_offer(
        {
            "supplier_inn": "7701000001",
            "supplier_name": "Demo Supplier",
            "offer_title": "Арматура A500C",
            "product_name": "Арматура A500C",
            "material": "rebar",
            "category": "rebar",
            "unit": "т",
            "price_per_unit": 65000,
            "available_quantity": 120,
            "quality_score": 0.8,
            "quality_label": "medium",
            "lead_days": 5,
            "region": "Москва",
            "is_active": True,
        },
        db_path=db_path,
    )
    assert len(list_user_offers(db_path=db_path, active_only=True)) == 1
    set_supplier_offer_active(offer_id, False, db_path=db_path)
    assert list_user_offers(db_path=db_path, active_only=True).empty
