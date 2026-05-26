from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.ui_components import section_header


def render_marketplace(user: dict) -> None:
    section_header("", "Marketplace", "Лента предложений поставщиков и запросов заказчиков.")
    try:
        offers_df = pd.DataFrame(api_client.marketplace_offers())
        requests_df = pd.DataFrame(api_client.list_requests())
    except APIError as exc:
        st.error(f"Backend недоступен: {exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Офферы в системе", f"{len(offers_df):,}")
    c2.metric("Запросы заказчиков", f"{len(requests_df):,}")
    c3.metric("Роль", user["role"])

    tab_offers, tab_requests = st.tabs(["Предложения", "Запросы"])
    with tab_offers:
        if offers_df.empty:
            st.info("Пока нет опубликованных офферов.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                search_text = st.text_input(
                    "Поиск по предложениям",
                    placeholder="Например: нержавейка, детская площадка, кабель",
                )
            with c2:
                materials = ["Все"] + sorted(
                    x for x in offers_df.get("material", pd.Series(dtype=str)).fillna("").astype(str).unique().tolist() if x
                )
                material_filter = st.selectbox("Материал", materials)

            filtered_offers = offers_df.copy()
            if search_text.strip():
                mask = (
                    filtered_offers.get("product_name", pd.Series(dtype=str)).fillna("").astype(str).str.contains(search_text, case=False, na=False)
                    | filtered_offers.get("description", pd.Series(dtype=str)).fillna("").astype(str).str.contains(search_text, case=False, na=False)
                    | filtered_offers.get("supplier_name", pd.Series(dtype=str)).fillna("").astype(str).str.contains(search_text, case=False, na=False)
                )
                filtered_offers = filtered_offers[mask].copy()
            if material_filter != "Все":
                filtered_offers = filtered_offers[filtered_offers["material"] == material_filter].copy()

            cols = [c for c in (
                "supplier_name", "product_name", "material", "unit",
                "price_per_unit", "available_quantity", "quality_label", "lead_days", "region",
            ) if c in filtered_offers.columns]
            st.dataframe(filtered_offers[cols].head(200), use_container_width=True)
    with tab_requests:
        if requests_df.empty:
            st.info("Пока нет опубликованных запросов.")
        else:
            cols = [c for c in (
                "buyer_name", "query_text", "quantity", "unit",
                "quality_threshold", "delivery_region", "status", "created_at",
            ) if c in requests_df.columns]
            st.dataframe(requests_df[cols].head(200), use_container_width=True)
