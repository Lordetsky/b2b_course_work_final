from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.formatting import format_quality_tier
from b2b.ui.shared import is_buyer
from b2b.ui_components import (
    glass_card,
    safe_multiline_html,
    section_header,
    strategy_card,
)


def render_ai_strategy(user: dict) -> None:
    section_header(
        "",
        "AI Procurement Copilot",
        "Понимает свободный запрос, ищет офферы и считает оптимальную стратегию.",
    )
    st.caption(
        "Можно писать как конкретную позицию, так и широкую задачу. "
        "Если запрос проектный или слишком общий, copilot сначала задаст уточняющие вопросы и только потом будет считать точный split."
    )
    with st.expander("Примеры запросов"):
        st.write("- Нужны листы из нержавейки, 3000 кг, доставка в Москву, важны цена и логистика.")
        st.write("- Нужно построить детскую площадку из металлических прутьев и труб, Москва, срок до 20 дней.")
        st.write("- Нужен каркас и ограждение для детской площадки, часть может быть базового качества.")

    default_buyer_inn = user.get("inn", "") or "7700000000"
    with st.form("ai_strategy_form"):
        query_text = st.text_area(
            "Опиши закупку своими словами",
            height=140,
            placeholder="Например: Нужны листы из нержавейки, 3000 кг, часть может быть базового качества, доставка в Москву, важны цена и логистика",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            buyer_inn = st.text_input("ИНН заказчика", value=default_buyer_inn)
        with c2:
            quantity_override = st.number_input("Если хочешь, задай объём явно", min_value=0.0, value=0.0, step=10.0)
        with c3:
            quality_override = st.selectbox("Минимальное качество", ["", "low", "medium", "high"], index=0)
        submitted = st.form_submit_button("Построить стратегию", type="primary", use_container_width=True)

    if not submitted:
        return

    try:
        result = api_client.strategy_recommend(
            query_text=query_text,
            buyer_inn=buyer_inn,
            quantity=quantity_override if quantity_override > 0 else None,
            quality_threshold=quality_override or None,
        )
    except APIError as exc:
        st.error(f"Backend недоступен: {exc}")
        return

    if isinstance(result.get("candidates"), list):
        result["candidates"] = pd.DataFrame(result["candidates"])
    if isinstance(result.get("strategy_variants"), list):
        result["strategy_variants"] = pd.DataFrame(result["strategy_variants"])

    if "error" in result:
        st.error(result["error"])
        if result.get("assistant_message"):
            glass_card(safe_multiline_html(result["assistant_message"]), trusted_html=True)
        if result.get("clarification_questions"):
            st.markdown("### Что нужно уточнить")
            for question in result["clarification_questions"]:
                st.write(f"- {question}")
        return

    request = result["request"]
    comparison = result.get("candidates", pd.DataFrame())
    optimization = result.get("optimization", {})
    strategy_variants = result.get("strategy_variants", pd.DataFrame())

    if result.get("status") == "clarification_needed":
        st.warning("Запрос слишком широкий или проектный. Ниже черновое понимание и вопросы для уточнения.")
        glass_card(safe_multiline_html(result["assistant_message"]), trusted_html=True)
        st.markdown("### Что нужно уточнить")
        for question in result.get("clarification_questions", []):
            st.write(f"- {question}")
    else:
        glass_card(safe_multiline_html(result["assistant_message"]), trusted_html=True)

    st.markdown("### Что система уже поняла")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"Тип запроса: {', '.join(request.get('product_types', [])) or 'не определён'}")
        st.write(f"Материалы: {', '.join(request.get('materials', [])) or 'не найдены'}")
        st.write(f"Объём: {request.get('quantity')} {request.get('unit') or ''}")
        st.write(f"Качество: {request.get('quality_threshold')}")
    with c2:
        st.write(f"Регион доставки: {request.get('delivery_region') or 'не указан'}")
        st.write(f"Срочность / дедлайн: {request.get('max_lead_days') or 'не указаны'}")
        st.write(f"Приоритеты: {', '.join(request.get('priorities', [])) or 'не указаны'}")
        st.write(f"Уверенность парсинга: {request.get('confidence')}")
    if request.get("assumed_defaults"):
        st.info("Черновые допущения для предварительного расчёта: " + ", ".join(request["assumed_defaults"]))
    with st.expander("Показать технический JSON"):
        st.json(request)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Офферов-кандидатов", f"{len(comparison):,}")
    c2.metric("Активных поставщиков", optimization.get("totals", {}).get("num_active_suppliers", "—"))
    weighted_quality = optimization.get("totals", {}).get("weighted_quality")
    c3.metric("Оценка качества", f"{weighted_quality:.1%}" if weighted_quality is not None else "—")
    total_cost = optimization.get("totals", {}).get("estimated_total_cost")
    c4.metric("Оценка стоимости", f"{total_cost:,.0f} ₽" if total_cost is not None else "—")

    st.markdown("### Сравнение кандидатов")
    if comparison.empty:
        st.info("Пока нет таблицы кандидатов: сначала нужно уточнить запрос или пополнить каталог.")
    else:
        st.dataframe(comparison.head(20), use_container_width=True)

    if "error" in optimization:
        st.warning("Точный split пока не посчитан.")
        glass_card(safe_multiline_html(optimization["error"]), trusted_html=True)
    else:
        totals = optimization.get("totals", {})
        st.markdown("### Стоимость и KPI")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Товары", f"{totals.get('estimated_goods_cost', 0):,.0f} ₽")
        k2.metric("Логистика", f"{totals.get('estimated_logistics_cost', 0):,.0f} ₽")
        k3.metric("Итого", f"{totals.get('estimated_total_cost', 0):,.0f} ₽")
        k4.metric("Средний срок", f"{totals.get('weighted_lead_days', 0):.1f} дн.")

        st.markdown("### Оптимальная стратегия")
        strategy = optimization.get("strategy", [])
        if not strategy:
            st.info("Стратегия пока не построена. Сначала уточним вводные.")
        else:
            cards = st.columns(min(len(strategy), 4) or 1)
            for idx, supplier in enumerate(strategy):
                with cards[idx % len(cards)]:
                    st.markdown(
                        strategy_card(
                            supplier["rank"],
                            supplier["supplier_inn"],
                            supplier["share_pct"],
                            format_quality_tier(supplier["quality_tier"]),
                            supplier["logistics_cost"],
                            supplier["region"] or "—",
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"{supplier['product_name']} · {supplier['allocated_quantity']} {supplier['unit']} · "
                        f"{supplier['expected_cost']:,.0f} ₽"
                    )

        if isinstance(strategy_variants, pd.DataFrame) and not strategy_variants.empty:
            st.markdown("### Сравнение стратегий")
            variant_view = strategy_variants.copy()
            rename_map = {
                "variant_label": "Сценарий",
                "status_label": "Статус",
                "estimated_goods_cost": "Товары, ₽",
                "estimated_logistics_cost": "Логистика, ₽",
                "estimated_total_cost": "Итого, ₽",
                "weighted_quality": "Качество",
                "weighted_lead_days": "Срок, дн.",
                "num_active_suppliers": "Поставщики",
                "top_product_name": "Основной оффер",
                "delta_vs_balanced_cost": "Δ к базовому, ₽",
            }
            variant_view["weighted_quality"] = variant_view["weighted_quality"].map(
                lambda x: f"{x:.1%}" if pd.notna(x) else "—"
            )
            variant_view["weighted_lead_days"] = variant_view["weighted_lead_days"].map(
                lambda x: f"{x:.1f}" if pd.notna(x) else "—"
            )
            for col in [
                "estimated_goods_cost",
                "estimated_logistics_cost",
                "estimated_total_cost",
                "delta_vs_balanced_cost",
            ]:
                if col in variant_view.columns:
                    variant_view[col] = variant_view[col].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
            st.dataframe(
                variant_view[[
                    "variant_label",
                    "status_label",
                    "estimated_goods_cost",
                    "estimated_logistics_cost",
                    "estimated_total_cost",
                    "weighted_quality",
                    "weighted_lead_days",
                    "num_active_suppliers",
                    "top_product_name",
                    "delta_vs_balanced_cost",
                ]].rename(columns=rename_map),
                use_container_width=True,
            )

        st.markdown("### Объяснение стратегии")
        glass_card(safe_multiline_html(result["explanation"]), trusted_html=True)

    if is_buyer(user["role"]):
        try:
            # ``result`` contains a DataFrame for candidates after re-hydration —
            # convert back to a JSON-safe dict before posting it as ``strategy``.
            strategy_payload = {**result}
            for key in ("candidates", "strategy_variants"):
                value = strategy_payload.get(key)
                if isinstance(value, pd.DataFrame):
                    strategy_payload[key] = value.to_dict("records")
            api_client.create_request(
                user_id=user["id"],
                buyer_inn=user.get("inn", ""),
                buyer_name=user.get("company_name", ""),
                query_text=query_text,
                quantity=float(request.get("quantity") or 0.0),
                unit=str(request.get("unit") or ""),
                quality_threshold=str(request.get("quality_threshold") or "medium"),
                delivery_region=str(request.get("delivery_region") or ""),
                strategy=strategy_payload,
                status="ai_strategy_built",
            )
        except APIError as exc:
            st.warning(f"Запрос построен, но не удалось сохранить историю: {exc}")
