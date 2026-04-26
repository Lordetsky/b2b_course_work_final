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
        "Parses a free-form request, searches offers, and builds an optimized sourcing strategy.",
    )
    st.caption(
        "You can write either a concrete item request or a broader project need. "
        "If the request is still too broad, the copilot will ask clarifying questions before calculating the final allocation."
    )
    with st.expander("Example requests"):
        st.write("- Need stainless steel sheets, 3000 kg, delivery to Moscow, price and logistics matter.")
        st.write("- Need to build a playground from metal rods and tubes, Moscow, deadline within 20 days.")
        st.write("- Need a frame and fencing for a playground, some parts may be basic quality.")

    default_buyer_inn = user.get("inn", "") or "7700000000"
    with st.form("ai_strategy_form"):
        query_text = st.text_area(
            "Describe the procurement in your own words",
            height=140,
            placeholder="For example: Need stainless steel sheets, 3000 kg, some items may be basic quality, delivery to Moscow, price and logistics matter",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            buyer_inn = st.text_input("Buyer tax ID", value=default_buyer_inn)
        with c2:
            quantity_override = st.number_input("Optional quantity override", min_value=0.0, value=0.0, step=10.0)
        with c3:
            quality_override = st.selectbox("Minimum quality", ["", "low", "medium", "high"], index=0)
        submitted = st.form_submit_button("Build strategy", type="primary", use_container_width=True)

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
        st.error(f"Backend is unavailable: {exc}")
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
            st.markdown("### Clarifications needed")
            for question in result["clarification_questions"]:
                st.write(f"- {question}")
        return

    request = result["request"]
    comparison = result.get("candidates", pd.DataFrame())
    optimization = result.get("optimization", {})
    strategy_variants = result.get("strategy_variants", pd.DataFrame())

    if result.get("status") == "clarification_needed":
        st.warning("The request is still too broad or project-level. Below is a draft interpretation and the clarifying questions.")
        glass_card(safe_multiline_html(result["assistant_message"]), trusted_html=True)
        st.markdown("### Clarifications needed")
        for question in result.get("clarification_questions", []):
            st.write(f"- {question}")
    else:
        glass_card(safe_multiline_html(result["assistant_message"]), trusted_html=True)

    st.markdown("### What the system already understood")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"Request type: {', '.join(request.get('product_types', [])) or 'not detected'}")
        st.write(f"Materials: {', '.join(request.get('materials', [])) or 'not found'}")
        st.write(f"Quantity: {request.get('quantity')} {request.get('unit') or ''}")
        st.write(f"Quality: {request.get('quality_threshold')}")
    with c2:
        st.write(f"Delivery region: {request.get('delivery_region') or 'not specified'}")
        st.write(f"Urgency / deadline: {request.get('max_lead_days') or 'not specified'}")
        st.write(f"Priorities: {', '.join(request.get('priorities', [])) or 'not specified'}")
        st.write(f"Parsing confidence: {request.get('confidence')}")
    if request.get("assumed_defaults"):
        st.info("Draft assumptions used for the preliminary calculation: " + ", ".join(request["assumed_defaults"]))
    with st.expander("Show technical JSON"):
        st.json(request)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate offers", f"{len(comparison):,}")
    c2.metric("Active suppliers", optimization.get("totals", {}).get("num_active_suppliers", "—"))
    weighted_quality = optimization.get("totals", {}).get("weighted_quality")
    c3.metric("Quality score", f"{weighted_quality:.1%}" if weighted_quality is not None else "—")
    total_cost = optimization.get("totals", {}).get("estimated_total_cost")
    c4.metric("Cost estimate", f"{total_cost:,.0f} ₽" if total_cost is not None else "—")

    st.markdown("### Candidate comparison")
    if comparison.empty:
        st.info("No candidate table yet. Clarify the request or expand the catalog first.")
    else:
        st.dataframe(comparison.head(20), use_container_width=True)

    if "error" in optimization:
        st.warning("The exact allocation has not been calculated yet.")
        glass_card(safe_multiline_html(optimization["error"]), trusted_html=True)
    else:
        totals = optimization.get("totals", {})
        st.markdown("### Cost and KPI")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Goods", f"{totals.get('estimated_goods_cost', 0):,.0f} ₽")
        k2.metric("Logistics", f"{totals.get('estimated_logistics_cost', 0):,.0f} ₽")
        k3.metric("Total", f"{totals.get('estimated_total_cost', 0):,.0f} ₽")
        k4.metric("Average lead time", f"{totals.get('weighted_lead_days', 0):.1f} days")

        st.markdown("### Optimal strategy")
        strategy = optimization.get("strategy", [])
        if not strategy:
            st.info("The strategy is not ready yet. Clarify the inputs first.")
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
            st.markdown("### Strategy comparison")
            variant_view = strategy_variants.copy()
            rename_map = {
                "variant_label": "Scenario",
                "status_label": "Status",
                "estimated_goods_cost": "Goods, ₽",
                "estimated_logistics_cost": "Logistics, ₽",
                "estimated_total_cost": "Total, ₽",
                "weighted_quality": "Quality",
                "weighted_lead_days": "Lead time, days",
                "num_active_suppliers": "Suppliers",
                "top_product_name": "Primary offer",
                "delta_vs_balanced_cost": "Δ vs balanced, ₽",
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

        st.markdown("### Strategy explanation")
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
            st.warning(f"The request was processed, but the history could not be saved: {exc}")
