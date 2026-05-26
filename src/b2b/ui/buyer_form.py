from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.ui_components import section_header


def render_buyer_request_form(user: dict) -> None:
    section_header(
        "",
        "Личный Кабинет Заказчика",
        "Публикуй запросы и запускай AI-подбор стратегии.",
    )
    with st.form("buyer_request_form"):
        query_text = st.text_area("Что нужно купить?")
        c1, c2, c3 = st.columns(3)
        with c1:
            quantity = st.number_input("Объём", min_value=1.0, value=100.0, step=10.0)
        with c2:
            unit = st.selectbox("Единица", ["шт", "кг", "т", "м", "м²", "пог.м", "л", "ч", "упак"])
        with c3:
            quality_threshold = st.selectbox("Минимальное качество", ["low", "medium", "high"], index=1)
        delivery_region = st.text_input("Регион доставки", value=user.get("region", ""))
        submitted = st.form_submit_button("Опубликовать запрос", type="primary", use_container_width=True)
    if submitted:
        if not query_text.strip():
            st.error("Опиши, что именно нужно купить.")
        else:
            try:
                api_client.create_request(
                    user_id=user["id"],
                    buyer_inn=user.get("inn", ""),
                    buyer_name=user.get("company_name", ""),
                    query_text=query_text,
                    quantity=quantity,
                    unit=unit,
                    quality_threshold=quality_threshold,
                    delivery_region=delivery_region,
                )
            except APIError as exc:
                st.error(f"Не удалось опубликовать: {exc}")
            else:
                st.success("Запрос опубликован.")

    try:
        my_requests = pd.DataFrame(api_client.list_requests(user_id=user["id"]))
    except APIError as exc:
        st.error(f"Backend недоступен: {exc}")
        return
    if not my_requests.empty:
        st.markdown("### Мои запросы")
        cols = [c for c in (
            "query_text", "quantity", "unit", "quality_threshold",
            "delivery_region", "status", "created_at",
        ) if c in my_requests.columns]
        st.dataframe(my_requests[cols], use_container_width=True)
