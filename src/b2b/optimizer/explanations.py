from __future__ import annotations

from ..formatting import format_quality_tier

HIGH_QUALITY_THRESHOLD = 0.75


def build_historical_explanation(
    strategy: list[dict],
    quality_threshold: str,
    q_min: float,
    weighted_quality: float,
    is_split: bool,
    num_regions: int,
    unit: str,
    feasible: bool,
) -> str:
    lines: list[str] = []

    if not feasible:
        lines.append(
            "**Предупреждение:** Не удалось полностью удовлетворить "
            "ограничение по качеству — используется наилучший доступный вариант."
        )

    if is_split:
        lines.append(
            f"**Стратегия: Split-sourcing** — закупка распределена "
            f"между **{len(strategy)} поставщиками** из **{num_regions} регионов**."
        )
        if num_regions > 1:
            lines.append(
                "Разделение по регионам позволяет снизить логистические риски "
                "и воспользоваться локальными ценами на транспортировку."
            )
    else:
        lines.append("**Стратегия: Single-source** — весь объём от одного поставщика.")

    tier_label = {"low": "базовое", "medium": "среднее", "high": "высокое"}[quality_threshold]
    lines.append(
        f"Требуемое качество: **{tier_label}** (порог ≥ {q_min:.0%}). "
        f"Достигнутое взвешенное качество: **{weighted_quality:.1%}**."
    )

    if strategy:
        top = strategy[0]
        lines.append(
            f"Основной поставщик: ИНН **{top['supplier_inn']}** "
            f"({top['share_pct']}% объёма, качество {format_quality_tier(top['quality_tier'])}, "
            f"регион-код {top['region_code']})."
        )
        if top["logistics_cost"] == 0.0:
            lines.append(
                "Поставщик находится в том же регионе, что и заказчик — логистика минимальна."
            )
        elif top["logistics_cost"] > 0.20:
            lines.append(
                f"Поставщик из отдалённого региона (коэф. логистики: {top['logistics_cost']:.0%}). "
                "Рекомендуется рассмотреть замену или частичную замену на локального поставщика."
            )

    return "\n\n".join(lines)


def build_market_explanation(
    strategy: list[dict],
    request: dict,
    demand: float,
    feasible: bool,
    weighted_quality: float,
    weighted_lead_days: float,
) -> str:
    if not strategy:
        return "Подходящая стратегия не найдена."

    lines: list[str] = []
    if not feasible:
        lines.append(
            "Полностью выполнить все ограничения не удалось, поэтому показан наилучший доступный компромисс."
        )

    materials = ", ".join(request.get("materials", [])) or "не указан"
    unit = request.get("unit") or "ед. (единица не указана)"
    lines.append(
        f"Запрос интерпретирован как закупка объёма **{demand:.2f} {unit}**. Материал: **{materials}**."
    )
    lines.append(
        f"Взвешенное качество стратегии: **{weighted_quality:.1%}**, "
        f"средний срок поставки: **{weighted_lead_days:.1f} дня**."
    )
    total_goods_cost = round(sum(row.get("goods_cost", 0.0) for row in strategy), 2)
    total_logistics_cost = round(sum(row.get("estimated_logistics_cost", 0.0) for row in strategy), 2)
    total_cost = round(sum(row.get("expected_cost", 0.0) for row in strategy), 2)
    lines.append(
        f"Оценка стоимости: товары **{total_goods_cost:,.0f} ₽**, "
        f"модельная логистика **{total_logistics_cost:,.0f} ₽**, "
        f"итого **{total_cost:,.0f} ₽**."
    )

    if len(strategy) > 1:
        lines.append(
            f"Выбрана **split-стратегия**: объём распределён между "
            f"**{len(strategy)} офферами** для баланса цены, логистики и качества."
        )
    else:
        lines.append(
            "Выбрана **single-source стратегия**: оптимально закрыть весь объём одним поставщиком."
        )

    top = strategy[0]
    lines.append(
        f"Основной оффер: **{top['product_name']}**, поставщик ИНН **{top['supplier_inn']}**, "
        f"доля **{top['share_pct']}%**, цена **{top['price_per_unit']:.2f}** за {top['unit']}."
    )

    low_quality_rows = [row for row in strategy if row["quality_score"] < HIGH_QUALITY_THRESHOLD]
    if request.get("mixed_quality_allowed") and low_quality_rows:
        lines.append(
            "В запросе разрешён смешанный уровень качества, поэтому часть объёма отдана "
            "более дешёвым позициям с базовым или средним quality score."
        )

    return "\n\n".join(lines)
