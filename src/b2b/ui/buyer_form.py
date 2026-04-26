from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.ui_components import section_header


def render_buyer_request_form(user: dict) -> None:
    section_header(
        "",
        "Buyer Workspace",
        "Publish requests and launch the AI sourcing flow.",
    )
    with st.form("buyer_request_form"):
        query_text = st.text_area("What do you need to buy?")
        c1, c2, c3 = st.columns(3)
        with c1:
            quantity = st.number_input("Quantity", min_value=1.0, value=100.0, step=10.0)
        with c2:
            unit = st.selectbox("Unit", ["pcs", "kg", "t", "m", "m²", "linear m", "l", "h", "pack"])
        with c3:
            quality_threshold = st.selectbox("Minimum quality", ["low", "medium", "high"], index=1)
        delivery_region = st.text_input("Delivery region", value=user.get("region", ""))
        submitted = st.form_submit_button("Publish request", type="primary", use_container_width=True)
    if submitted:
        if not query_text.strip():
            st.error("Please describe what needs to be purchased.")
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
                st.error(f"Could not publish the request: {exc}")
            else:
                st.success("Request published.")

    try:
        my_requests = pd.DataFrame(api_client.list_requests(user_id=user["id"]))
    except APIError as exc:
        st.error(f"Backend is unavailable: {exc}")
        return
    if not my_requests.empty:
        st.markdown("### My requests")
        cols = [c for c in (
            "query_text", "quantity", "unit", "quality_threshold",
            "delivery_region", "status", "created_at",
        ) if c in my_requests.columns]
        st.dataframe(my_requests[cols], use_container_width=True)
