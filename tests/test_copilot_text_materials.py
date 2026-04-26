from b2b.copilot_service import parse_complex_procurement_request, run_procurement_recommendation
from b2b.procurement_copilot import build_demo_offer_catalog


def test_parse_complex_request_extracts_materials_from_text_without_filters():
    parsed = parse_complex_procurement_request(
        "Для строительства склада нужны 120 м3 бетона M300, 35 м3 сухой доски 50x150, "
        "18 тонн металлопроката 09Г2С и 800 метров профильной трубы в Москву до 10 дней."
    )

    by_type = {item.material_type: item for item in parsed.items}
    assert {"concrete", "lumber", "metal", "pipe"}.issubset(by_type)
    assert by_type["concrete"].quantity == 120.0
    assert by_type["concrete"].unit == "м³"
    assert by_type["lumber"].unit == "м³"
    assert by_type["metal"].unit == "т"
    assert by_type["pipe"].unit == "м"
    assert parsed.region
    assert parsed.deadline == 10


def test_demo_catalog_contains_core_construction_materials():
    offers = build_demo_offer_catalog()
    material_types = set(offers["material_type"].astype(str))
    assert {"rebar", "brick", "concrete", "lumber", "metal", "pipe"}.issubset(material_types)


def test_recommendation_uses_text_requirements_without_filter_fields():
    result = run_procurement_recommendation(
        request_text=(
            "Для строительства склада нужны 120 м3 бетона M300, 35 м3 сухой доски 50x150 "
            "и 18 тонн металлопроката 09Г2С в Москву до 10 дней. Нужен сбалансированный вариант."
        ),
        filters={
            "priority": "balanced",
            "allow_split_strategy": True,
            "matching_mode": "mixed",
        },
        data_source="Demo dataset",
    )

    parsed_types = {row["material_type"] for row in result["parsed_items"]}
    allocation_types = {
        allocation["item_id"].split("_")[0]
        for allocation in result["selected_strategy_plan"]["allocations"]
    }
    assert {"concrete", "lumber", "metal"}.issubset(parsed_types)
    assert {"concrete", "lumber", "metal"}.issubset(allocation_types)
    assert result["selected_strategy_plan"]["total_estimated_cost"] > 0


def test_parse_english_request_extracts_fields_and_multiple_materials():
    parsed = parse_complex_procurement_request(
        "i want 10 tons of concrete and 1000 bricks in Amur in 8 days "
        "and i want to spend less than 5 million rubles"
    )

    by_type = {item.material_type: item for item in parsed.items}
    assert {"concrete", "brick"}.issubset(by_type)
    assert by_type["concrete"].quantity == 10.0
    assert by_type["concrete"].unit == "т"
    assert by_type["brick"].quantity == 1000.0
    assert by_type["brick"].unit == "шт"
    assert parsed.region == "Амурская область"
    assert parsed.deadline == 8
    assert parsed.budget == 5_000_000


def test_parse_request_recognizes_non_moscow_regions_and_city_forms():
    cases = {
        "i want 1000 bricks in Tula in 8 days": "Тула",
        "i want 1000 bricks in Ryazan in 8 days": "Рязань",
        "i want 1000 bricks in Kazan in 8 days": "Казань",
        "i want 1000 bricks in Saint Petersburg in 8 days": "Санкт-Петербург",
        "i want 1000 bricks in Tatarstan in 8 days": "Республика Татарстан (Татарстан)",
        "i want 1000 bricks in Sverdlovsk oblast in 8 days": "Свердловская область",
        "Нужно 1000 кирпичей в Туле до 8 дней": "Тула",
        "Нужно 1000 кирпичей в Рязани до 8 дней": "Рязань",
        "Нужно 1000 кирпичей в Амурской области до 8 дней": "Амурская область",
        "Нужно 1000 кирпичей в Курске до 8 дней": "Курская область",
        "Нужно 1000 кирпичей в Саратове до 8 дней": "Саратовская область",
        "Нужно 1000 кирпичей в Воронеже до 8 дней": "Воронежская область",
        "i want 1000 bricks in Kursk in 8 days": "Курская область",
        "i want 1000 bricks in Saratov in 8 days": "Саратовская область",
        "i want 1000 bricks in Voronezh in 8 days": "Воронежская область",
        "i want 1000 bricks in Kursk oblast in 8 days": "Курская область",
        "i want 1000 bricks in Saratov oblast in 8 days": "Саратовская область",
        "i want 1000 bricks in Voronezh oblast in 8 days": "Воронежская область",
        "i want 1000 bricks in Sochi in 8 days": "Sochi",
        "Нужно 1000 кирпичей в Сочи до 8 дней": "Сочи",
    }

    for query, expected_region in cases.items():
        parsed = parse_complex_procurement_request(query)
        assert parsed.region == expected_region


def test_parse_region_does_not_confuse_deadline_phrase_with_city():
    parsed = parse_complex_procurement_request("i want 1000 bricks in 8 days")

    assert parsed.region is None
    assert parsed.deadline == 8


def test_recommendation_english_request_includes_concrete_and_bricks():
    result = run_procurement_recommendation(
        request_text=(
            "i want 10 tons of concrete and 1000 bricks in Moscow in 8 days "
            "and i want to spend less than 5 million rubles"
        ),
        filters={
            "priority": "balanced",
            "allow_split_strategy": True,
            "matching_mode": "mixed",
        },
        data_source="Demo dataset",
    )

    parsed = result["parsed_request"]
    parsed_types = {row["material_type"] for row in result["parsed_items"]}
    candidate_types = {
        item_id.split("_")[0]
        for item_id, candidates in result["item_candidates"].items()
        if candidates
    }
    allocation_types = {
        allocation["item_id"].split("_")[0]
        for allocation in result["selected_strategy_plan"]["allocations"]
    }

    assert parsed["region"] == "Москва"
    assert parsed["deadline"] == 8
    assert parsed["budget"] == 5_000_000
    assert {"concrete", "brick"}.issubset(parsed_types)
    assert {"concrete", "brick"}.issubset(candidate_types)
    assert {"concrete", "brick"}.issubset(allocation_types)
