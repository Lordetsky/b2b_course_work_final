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


def test_run_procurement_recommendation_prefers_single_supplier_when_one_can_cover_full_demand():
    brick_offers = normalize_supplier_offers(
        pd.DataFrame(
            {
                "supplier_inn": ["2801000001", "2802000002", "2803000003"],
                "supplier_name": ["Amur Brick Hub", "Budget Brick East", "Fast Brick Route"],
                "product_name": [
                    "Facing brick full truckload",
                    "Budget brick batch",
                    "Fast delivery brick batch",
                ],
                "description": [
                    "Ceramic brick with enough stock for a full truckload",
                    "Lower-price ceramic brick, limited stock",
                    "Quick-delivery ceramic brick, limited stock",
                ],
                "material": ["керамика", "керамика", "керамика"],
                "unit": ["шт", "шт", "шт"],
                "price_per_unit": [17.5, 15.0, 16.0],
                "available_quantity": [20000, 8000, 7000],
                "quality_label": ["medium", "medium", "medium"],
                "quality_score": [0.7, 0.62, 0.66],
                "lead_days": [9, 12, 6],
                "region": ["Амурская область", "Амурская область", "Амурская область"],
            }
        )
    )

    result = run_procurement_recommendation(
        request_text="хочу фуру кирпичей из 10000 штук",
        filters={
            "strategy": "cheapest",
            "allow_split": True,
            "region": "Амурская область",
            "matching_mode": "mixed",
        },
        data_source="Demo dataset",
        snapshot={"source_label": "test", "procurement_catalog": brick_offers},
    )

    assert result["recommended_strategy_row"]["strategy"] == "cheapest"
    allocations = result["selected_strategy_plan"]["allocations"]
    assert len(allocations) == 1
    assert allocations[0]["supplier_name"] == "Amur Brick Hub"
    assert allocations[0]["allocated_quantity"] == 10000.0


def test_run_procurement_recommendation_changes_supplier_when_strategy_changes():
    brick_offers = normalize_supplier_offers(
        pd.DataFrame(
            {
                "supplier_inn": ["7704000001", "7704000002", "7704000003", "7704000004"],
                "supplier_name": ["Balanced Brick", "Cheapest Brick", "Fastest Brick", "Quality Brick"],
                "product_name": [
                    "Balanced ceramic brick",
                    "Budget ceramic brick",
                    "Express ceramic brick",
                    "Premium ceramic brick",
                ],
                "description": [
                    "Balanced offer for general construction",
                    "Lowest unit price with a slower lane",
                    "Fast dispatch route for urgent deliveries",
                    "Highest-grade ceramic brick for visible works",
                ],
                "material": ["керамика", "керамика", "керамика", "керамика"],
                "unit": ["шт", "шт", "шт", "шт"],
                "price_per_unit": [17.5, 14.0, 19.5, 25.0],
                "available_quantity": [20000, 20000, 20000, 20000],
                "quality_label": ["medium", "medium", "medium", "high"],
                "quality_score": [0.75, 0.55, 0.62, 0.95],
                "lead_days": [5, 11, 2, 6],
                "region": ["Амурская область", "Амурская область", "Амурская область", "Амурская область"],
            }
        )
    )

    def _selected_supplier(strategy: str) -> str:
        result = run_procurement_recommendation(
            request_text="хочу фуру кирпичей из 10000 штук",
            filters={
                "strategy": strategy,
                "allow_split": False,
                "region": "Амурская область",
                "matching_mode": "mixed",
            },
            data_source="Demo dataset",
            snapshot={"source_label": "test", "procurement_catalog": brick_offers},
        )
        allocations = result["selected_strategy_plan"]["allocations"]
        assert len(allocations) == 1
        return allocations[0]["supplier_name"]

    assert _selected_supplier("cheapest") == "Cheapest Brick"
    assert _selected_supplier("fastest") == "Fastest Brick"
    assert _selected_supplier("highest_quality") == "Quality Brick"


def test_parse_complex_procurement_request_enriches_search_terms_for_bulk_brick_request():
    parsed = parse_complex_procurement_request(
        "хочу фуру кирпичей из 10000 штук для фасада в Амурскую область",
        {"category": "brick", "region": "Амурская область"},
    )
    assert parsed.items
    terms = parsed.items[0].optional_properties.get("search_terms", [])
    normalized = {str(term).lower() for term in terms}
    assert "фура" in normalized
    assert "brick" in normalized
    assert "кирпич" in normalized
    assert parsed.items[0].optional_properties.get("request_region") == "Амурская область"


def test_run_procurement_recommendation_prefers_region_and_quantity_fit_when_offers_are_close():
    offers = normalize_supplier_offers(
        pd.DataFrame(
            {
                "supplier_inn": ["7705000001", "7705000002", "7705000003"],
                "supplier_name": ["Remote Brick", "Local Brick", "Small Brick"],
                "product_name": ["Кирпич керамический", "Кирпич керамический", "Кирпич керамический"],
                "description": [
                    "Поставка кирпича из другого региона",
                    "Поставка кирпича по Амурской области",
                    "Поставка кирпича небольшой партией по Амурской области",
                ],
                "material": ["керамика", "керамика", "керамика"],
                "category": ["brick", "brick", "brick"],
                "unit": ["шт", "шт", "шт"],
                "price_per_unit": [18.0, 18.1, 17.9],
                "available_quantity": [20000, 20000, 2000],
                "quality_score": [0.75, 0.75, 0.75],
                "quality_label": ["medium", "medium", "medium"],
                "lead_days": [5, 5, 5],
                "region": ["Хабаровский край", "Амурская область", "Амурская область"],
            }
        )
    )

    result = run_procurement_recommendation(
        request_text="хочу фуру кирпичей из 10000 штук",
        filters={
            "strategy": "balanced",
            "allow_split": False,
            "region": "Амурская область",
            "matching_mode": "mixed",
            "category": "brick",
        },
        data_source="Demo dataset",
        snapshot={"source_label": "test", "procurement_catalog": offers},
    )

    allocations = result["selected_strategy_plan"]["allocations"]
    assert len(allocations) == 1
    assert allocations[0]["supplier_name"] == "Local Brick"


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
