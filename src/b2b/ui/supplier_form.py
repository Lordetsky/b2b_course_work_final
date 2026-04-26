from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.procurement_copilot import parse_uploaded_offer_file
from b2b.ui_components import section_header


def render_supplier_offer_form(user: dict) -> None:
    section_header(
        "",
        "Supplier Workspace",
        "Publish and manage offers for the procurement copilot.",
    )
    with st.form("manual_offer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            offer_title = st.text_input("Offer title")
            material_type = st.selectbox("Material type", ["rebar", "brick", "general"])
            category = st.selectbox("Category", ["rebar", "brick", "general"])
            unit = st.selectbox("Unit", ["pcs", "kg", "t", "m", "m²", "linear m", "l", "h", "pack"])
            price_per_unit = st.number_input("Price per unit", min_value=0.0, value=100.0, step=10.0)
        with c2:
            available_quantity = st.number_input("Available quantity", min_value=0.0, value=1000.0, step=10.0)
            lead_days = st.number_input("Lead time, days", min_value=0.0, value=7.0, step=1.0)
            quality_label = st.selectbox(
                "Quality level",
                ["low", "medium", "high"],
                format_func=lambda x: {
                    "low": "Budget",
                    "medium": "Standard",
                    "high": "Premium",
                }[x],
            )
            region = st.text_input("Supplier region", value=user.get("region", ""))
            is_active = st.checkbox("Offer is active", value=True)
        with c3:
            use_case = st.selectbox(
                "Use case",
                ["general", "internal_walls", "facade", "load_bearing", "construction_frame"],
            )
            frost_resistance = st.text_input("Frost resistance", placeholder="For example: F100")
            strength_grade = st.text_input("Strength grade", placeholder="For example: M150")
            diameter = st.text_input("Diameter", placeholder="For example: 12 mm")
            strength_class = st.text_input("Strength class", placeholder="For example: A500C")
        description = st.text_area("Offer description")
        certifications = st.text_input("Certificates / labels")
        submitted = st.form_submit_button("Publish offer", type="primary", use_container_width=True)

    if submitted:
        if not offer_title.strip():
            st.error("Please enter an offer title.")
        else:
            quality_score = {"low": 0.30, "medium": 0.60, "high": 0.85}[quality_label]
            material_properties = {
                "material_type": material_type,
                "use_case": use_case,
                "frost_resistance": frost_resistance or None,
                "strength_grade": strength_grade or None,
                "diameter": diameter or None,
                "strength_class": strength_class or None,
            }
            try:
                api_client.create_user_offer(
                    {
                        "supplier_inn": user.get("inn", ""),
                        "supplier_name": user.get("company_name", ""),
                        "offer_title": offer_title,
                        "product_name": offer_title,
                        "description": description,
                        "material": material_type,
                        "material_type": material_type,
                        "category": category,
                        "unit": unit,
                        "price_per_unit": price_per_unit,
                        "currency": "RUB",
                        "available_quantity": available_quantity,
                        "min_order_quantity": 0.0,
                        "quality_score": quality_score,
                        "quality_label": quality_label,
                        "lead_days": lead_days,
                        "region": region,
                        "city": "",
                        "certifications": certifications,
                        "material_properties": material_properties,
                        "is_active": is_active,
                        "source_file": "manual_offer_form",
                    },
                    user_id=user["id"],
                )
            except APIError as exc:
                st.error(f"Could not publish the offer: {exc}")
            else:
                st.success("Offer published.")

    try:
        my_offers = pd.DataFrame(api_client.list_user_offers(user_id=user["id"]))
    except APIError as exc:
        st.error(f"Backend is unavailable: {exc}")
        return
    if not my_offers.empty:
        st.markdown("### My offers")
        cols = [c for c in (
            "offer_title", "category", "region", "price_per_unit",
            "available_quantity", "quality_label", "lead_days", "is_active",
        ) if c in my_offers.columns]
        st.dataframe(my_offers[cols], use_container_width=True)


def render_upload_catalog(user: dict) -> None:
    section_header(
        "",
        "Catalog Upload",
        "Upload a CSV or Excel file and the app will parse supplier offers automatically.",
    )
    uploaded_files = st.file_uploader(
        "Supplier catalogs",
        type=["csv", "xlsx", "xls", "xlsm"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Parse and publish", type="primary", use_container_width=True):
        total_rows = 0
        for uploaded_file in uploaded_files:
            parsed = parse_uploaded_offer_file(uploaded_file)
            if parsed.empty:
                continue
            parsed["supplier_inn"] = parsed["supplier_inn"].replace("", user.get("inn", ""))
            parsed["supplier_name"] = parsed["supplier_name"].replace("", user.get("company_name", ""))
            try:
                total_rows += api_client.bulk_create_user_offers(parsed, user_id=user["id"])
            except APIError as exc:
                st.error(f"Could not upload the catalog: {exc}")
                return
        st.success(f"Offers uploaded: {total_rows}")
