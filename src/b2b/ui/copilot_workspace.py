from __future__ import annotations

import pandas as pd
import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.copilot_service import MAX_REQUEST_TEXT_LENGTH, run_procurement_recommendation
from b2b.formatting import (
    confidence_badge,
    format_bool_flag,
    format_days,
    format_money,
    format_score,
)
from b2b.retrieval_service import (
    DATA_SOURCE_DEMO,
    DATA_SOURCE_OPERATIONAL,
    DATA_SOURCE_UPLOADED,
)
from b2b.ui.shared import (
    COPILOT_SOURCE_OPTIONS,
    COPILOT_USER_MODES,
    copilot_mode_profile,
    current_uploaded_marker_path,
    get_copilot_snapshot,
    get_operational_summary,
    init_copilot_state,
    material_properties_text,
    normalize_offers_for_ui,
    offer_status_value,
    persist_uploaded_marker_file,
    set_offer_status,
)
from b2b.ui_components import section_header


def _apply_pending_copilot_autofill() -> None:
    pending = st.session_state.pop("copilot_pending_autofill", None)
    if not pending:
        return
    if pending.get("region"):
        st.session_state["copilot_region"] = str(pending["region"])
    if pending.get("budget") is not None:
        st.session_state["copilot_budget"] = float(pending["budget"] or 0.0)
    if pending.get("deadline") is not None:
        st.session_state["copilot_deadline_days"] = float(pending["deadline"] or 0.0)


def _optional_override(value: object, auto_value: object) -> object | None:
    if value in [None, "", 0, 0.0]:
        return None
    if auto_value not in [None, ""]:
        try:
            if float(value) == float(auto_value):
                return None
        except (TypeError, ValueError):
            if str(value).strip() == str(auto_value).strip():
                return None
    return value


def _fill_missing_extracted_fields(result: dict, *, budget: object = None, deadline: object = None) -> dict:
    parsed = result.get("parsed_request")
    if not isinstance(parsed, dict):
        return result
    if parsed.get("budget") in [None, ""] and budget not in [None, "", 0, 0.0]:
        parsed["budget"] = float(budget)
    if parsed.get("deadline") in [None, ""] and deadline not in [None, "", 0, 0.0]:
        parsed["deadline"] = int(float(deadline))
    return result


def render_copilot_workspace(user: dict) -> None:
    init_copilot_state()
    _apply_pending_copilot_autofill()
    snapshot = get_copilot_snapshot()
    offers_ui = normalize_offers_for_ui(snapshot)
    source_label = snapshot.get("source_label", DATA_SOURCE_DEMO)
    user_mode = st.session_state.get("copilot_user_mode", "Guest")
    profile = copilot_mode_profile(user_mode, user)

    section_header("", "B2B Procurement Copilot", "Structured workspace for complex B2B procurement.")
    st.markdown(
        "Describe a complex procurement task in natural language. The service will break it into line items, "
        "rank suppliers, propose a sourcing strategy, and explain the key risks."
    )

    top_1, top_2, top_3, top_4 = st.columns(4)
    with top_1:
        st.markdown(
            f"""
            <div class="hero-metric-card">
              <div class="hero-metric-label">Data source</div>
              <div class="hero-metric-value">{source_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    top_2.metric("Offers loaded", f"{len(offers_ui):,}")
    if source_label == DATA_SOURCE_OPERATIONAL:
        live_summary = get_operational_summary()
        supplier_count = int(live_summary.get("active_offer_suppliers") or live_summary.get("suppliers", 0) or 0)
        top_3.metric("Suppliers with offers", f"{supplier_count:,}")
        top_4.metric("Active offers", f"{live_summary.get('active_offers', 0):,}")
    else:
        top_3.metric("User mode", user_mode)
        top_4.metric("Uploaded file", st.session_state.get("copilot_uploaded_marker_name") or "—")

    tab_copilot, tab_strategy, tab_offers, tab_workspace, tab_ingestion, tab_metrics = st.tabs(
        [
            "Procurement request",
            "Strategy comparison",
            "Supplier offers",
            "My workspace",
            "Data refresh",
            "Model guide",
        ]
    )

    with tab_copilot:
        _render_copilot_query_tab(user_mode, profile, offers_ui)

    with tab_strategy:
        _render_strategy_compare_tab()

    with tab_offers:
        _render_offers_tab(user_mode)

    with tab_workspace:
        _render_workspace_tab(user, profile, user_mode)

    with tab_ingestion:
        _render_ingestion_tab()

    with tab_metrics:
        _render_metrics_tab()


def _render_copilot_query_tab(user_mode: str, profile: dict, offers_ui: pd.DataFrame) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Data source", COPILOT_SOURCE_OPTIONS, key="copilot_source")
    with c2:
        st.selectbox("User mode", COPILOT_USER_MODES, key="copilot_user_mode")

    if st.session_state["copilot_source"] == DATA_SOURCE_UPLOADED:
        uploaded = st.file_uploader(
            "Marker export / offers file",
            type=["csv", "tsv", "xlsx", "xls", "xlsm"],
            key="copilot_workspace_upload",
        )
        if uploaded is not None:
            persist_uploaded_marker_file(uploaded)
            snapshot = get_copilot_snapshot()
            offers_ui = normalize_offers_for_ui(snapshot)
            st.caption(f"Loaded file: {uploaded.name}")

    categories = [""] + sorted(
        x for x in offers_ui.get("category", pd.Series(dtype=str)).fillna("").astype(str).unique().tolist() if x
    )[:200]
    regions = [""] + sorted(
        x for x in offers_ui.get("region", pd.Series(dtype=str)).fillna("").astype(str).unique().tolist() if x
    )[:200]
    autofill = st.session_state.get("copilot_extracted_fields", {})
    extracted_region = str(autofill.get("region") or st.session_state.get("copilot_region") or "").strip()
    if extracted_region and extracted_region not in regions:
        regions.append(extracted_region)
        regions = [""] + sorted(x for x in regions if x)

    with st.form("copilot_workspace_form"):
        request_text = st.text_area(
            "Describe the procurement need",
            height=150,
            max_chars=MAX_REQUEST_TEXT_LENGTH,
            placeholder=(
                "I want to build a residential complex. I need 100 tons of rebar and 500,000 bricks. "
                "300,000 bricks can be lower-cost for internal walls, "
                "200,000 must be frost-resistant, higher-quality bricks for the facade."
            ),
            help=f"Maximum length: {MAX_REQUEST_TEXT_LENGTH} characters.",
        )
        f1, f2, f3 = st.columns(3)
        with f1:
            category = st.selectbox("Category", categories, key="copilot_category")
            region = st.selectbox("Region", regions, key="copilot_region")
        with f2:
            budget = st.number_input("Budget, ₽", min_value=0.0, value=0.0, step=100000.0, key="copilot_budget")
            deadline_days = st.number_input(
                "Deadline, days",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key="copilot_deadline_days",
            )
        with f3:
            priority = st.selectbox(
                "Preferred strategy",
                ["balanced", "cheapest", "fastest", "highest_quality", "split_strategy"],
                format_func=lambda value: {
                    "balanced": "Balanced",
                    "cheapest": "Lowest total cost",
                    "fastest": "Fastest delivery",
                    "highest_quality": "Highest quality",
                    "split_strategy": "Split across suppliers",
                }[value],
            )
            matching_mode = st.selectbox(
                "Supplier matching mode",
                ["mixed", "semantic", "keyword", "history", "popular"],
                format_func=lambda value: {
                    "mixed": "Mixed ranking: text plus history",
                    "semantic": "Semantic matching",
                    "keyword": "Keyword matching",
                    "history": "Historical analogs",
                    "popular": "Popular suppliers",
                }[value],
            )
        allow_split = st.radio("Allow split strategy if needed", ["yes", "no"], horizontal=True)
        submitted = st.form_submit_button("Build procurement plan", type="primary", use_container_width=True)

    if submitted:
        if st.session_state["copilot_source"] == DATA_SOURCE_UPLOADED and current_uploaded_marker_path() is None:
            st.warning("Upload a Marker export first, then run the recommendation.")
        else:
            last_auto = st.session_state.get("copilot_extracted_fields", {})
            filters = {
                "category": category,
                "region": _optional_override(region, last_auto.get("region")),
                "budget": _optional_override(budget, last_auto.get("budget")),
                "deadline_days": _optional_override(deadline_days, last_auto.get("deadline")),
                "priority": priority,
                "allow_split_strategy": allow_split == "yes",
                "matching_mode": matching_mode,
            }
            try:
                response = api_client.copilot_query_live(
                    query=request_text,
                    buyer_inn=profile["buyer_inn"],
                    data_source=st.session_state["copilot_source"],
                    strategy=filters["priority"],
                    matching_mode=filters["matching_mode"],
                    allow_split=filters["allow_split_strategy"],
                    category=filters["category"] or None,
                    region=filters["region"] or None,
                    budget=filters["budget"],
                    deadline_days=filters["deadline_days"],
                )
                result = response.get("recommendation", response)
                result = _fill_missing_extracted_fields(
                    result,
                    budget=budget,
                    deadline=deadline_days,
                )
                st.session_state["copilot_result"] = result
                parsed = result.get("parsed_request", {})
                extracted = {
                    "region": parsed.get("region"),
                    "budget": parsed.get("budget"),
                    "deadline": parsed.get("deadline"),
                }
                st.session_state["copilot_extracted_fields"] = extracted
                st.session_state["copilot_pending_autofill"] = extracted
                st.rerun()
            except APIError as exc:
                if exc.status_code == 413:
                    st.error(f"Request is too long: {exc}")
                else:
                    try:
                        result = run_procurement_recommendation(
                            request_text=request_text,
                            filters=filters,
                            data_source=st.session_state["copilot_source"],
                            buyer_inn=profile["buyer_inn"],
                            snapshot=get_copilot_snapshot(),
                        )
                        result = _fill_missing_extracted_fields(
                            result,
                            budget=budget,
                            deadline=deadline_days,
                        )
                        st.session_state["copilot_result"] = result
                        parsed = result.get("parsed_request", {})
                        extracted = {
                            "region": parsed.get("region"),
                            "budget": parsed.get("budget"),
                            "deadline": parsed.get("deadline"),
                        }
                        st.session_state["copilot_extracted_fields"] = extracted
                        st.session_state["copilot_pending_autofill"] = extracted
                        st.info("The backend is unavailable, so the local fallback engine was used for this recommendation.")
                        st.rerun()
                    except Exception as fallback_exc:
                        st.error(f"Backend is unavailable: {exc}")
                        st.error(f"The local fallback engine also failed: {fallback_exc}")

    result = st.session_state.get("copilot_result")
    if result:
        _render_copilot_result(result)
    else:
        st.info("Describe the procurement need and run the recommendation.")


def _render_copilot_result(result: dict) -> None:
    parsed = result["parsed_request"]
    summary = result["recommended_strategy_row"]
    plan = result["selected_strategy_plan"]
    copilot = result["copilot"]
    parsed_items_df = pd.DataFrame(result.get("parsed_items", []))

    st.markdown("### 1. Parsed procurement request")
    pr1, pr2, pr3 = st.columns(3)
    with pr1:
        st.write(f"Project type: {parsed.get('project_type') or '—'}")
        st.write(f"Region: {parsed.get('region') or '—'}")
    with pr2:
        st.write(f"Budget: {format_money(parsed.get('budget'))}")
        st.write(f"Deadline: {format_days(parsed.get('deadline'))}")
    with pr3:
        st.write(f"Preferred strategy: {summary.get('strategy_label') or summary.get('strategy')}")
        st.write(f"Matching principle: {parsed.get('matching_mode')}")

    if not parsed_items_df.empty:
        items_view = parsed_items_df.copy()
        items_view["required_properties"] = items_view["required_properties"].map(material_properties_text)
        items_view["missing_fields"] = items_view["missing_fields"].map(
            lambda value: ", ".join(value) if value else "—"
        )
        st.dataframe(
            items_view[
                [
                    "item_name",
                    "material_type",
                    "quantity",
                    "unit",
                    "quality_tier",
                    "use_case",
                    "required_properties",
                    "missing_fields",
                ]
            ].rename(
                columns={
                    "item_name": "Item",
                    "material_type": "Material type",
                    "quantity": "Quantity",
                    "unit": "Unit",
                    "quality_tier": "Quality tier",
                    "use_case": "Use case",
                    "required_properties": "Required properties",
                    "missing_fields": "Missing fields",
                }
            ),
            use_container_width=True,
        )

    st.markdown("### 2. Recommended strategy")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Recommended strategy", str(summary.get("strategy_label") or summary.get("strategy", "—")))
    s2.metric("Selected suppliers", int(summary.get("selected_suppliers", 0) or 0))
    s3.metric("Estimated total cost", format_money(summary.get("total_cost")))
    s4.metric("Avg delivery", format_days(summary.get("avg_delivery_days")))
    s5.metric("Avg quality", format_score(summary.get("avg_quality_score"), pct=True))
    s6.metric("Confidence", confidence_badge(copilot.get("confidence_level", "")))
    st.caption(result.get("data_freshness_note", "live-data-ready / scheduled refresh"))

    st.markdown("### 3. Candidates by item")
    item_candidates = result.get("item_candidates", {})
    if item_candidates:
        item_tabs = st.tabs([item["item_name"] for item in result.get("parsed_items", [])] or ["Items"])
        for idx, item in enumerate(result.get("parsed_items", [])):
            with item_tabs[idx]:
                candidates_df = pd.DataFrame(item_candidates.get(item["item_id"], []))
                if candidates_df.empty:
                    st.info("No suitable offers were found for this item.")
                    continue
                candidates_df["material_properties"] = candidates_df["material_properties"].map(
                    material_properties_text
                )
                st.dataframe(
                    candidates_df[
                        [
                            "supplier_name",
                            "offer_title",
                            "price",
                            "delivery_days",
                            "quality_score",
                            "logistics_score",
                            "text_relevance_score",
                            "material_properties",
                            "why_matched",
                        ]
                    ].rename(
                        columns={
                            "supplier_name": "Supplier",
                            "offer_title": "Offer",
                            "price": "Price",
                            "delivery_days": "Delivery days",
                            "quality_score": "Quality score",
                            "logistics_score": "Logistics score",
                            "text_relevance_score": "Text relevance",
                            "material_properties": "Material properties",
                            "why_matched": "Why matched",
                        }
                    ),
                    use_container_width=True,
                )

    st.markdown("### 4. Procurement plan")
    plan_df = pd.DataFrame(plan.get("allocations", []))
    if not plan_df.empty:
        plan_df["material_properties"] = plan_df["material_properties"].map(material_properties_text)
        plan_df["risk_flags"] = plan_df["risk_flags"].map(lambda value: ", ".join(value) if value else "—")
        st.dataframe(
            plan_df[
                [
                    "item_name",
                    "supplier_name",
                    "allocated_quantity",
                    "unit",
                    "unit_price",
                    "estimated_subtotal",
                    "delivery_days",
                    "quality_score",
                    "logistics_score",
                    "reason",
                    "risk_flags",
                ]
            ].rename(
                columns={
                    "item_name": "Item",
                    "supplier_name": "Supplier",
                    "allocated_quantity": "Allocated quantity",
                    "unit": "Unit",
                    "unit_price": "Unit price",
                    "estimated_subtotal": "Subtotal",
                    "delivery_days": "Delivery days",
                    "quality_score": "Quality score",
                    "logistics_score": "Logistics score",
                    "reason": "Reason",
                    "risk_flags": "Risk flags",
                }
            ),
            use_container_width=True,
        )
    else:
        st.info("The procurement plan could not be built yet.")

    st.markdown("### 5. Copilot explanation")
    for title, body in copilot.get("sections", {}).items():
        st.markdown(f"**{title}**")
        st.write(body)

    st.markdown("### 6. Risk flags and missing information")
    if copilot.get("risk_flags"):
        for flag in copilot["risk_flags"]:
            st.warning(flag)
    else:
        st.success("No major structured risk flags.")
    if copilot.get("missing_information"):
        st.info("Missing information: " + ", ".join(copilot.get("missing_information", [])))


def _render_strategy_compare_tab() -> None:
    result = st.session_state.get("copilot_result")
    raw_table = result.get("strategy_table") if result else None
    if raw_table is None or (isinstance(raw_table, list) and not raw_table):
        st.info("Run a recommendation in the Procurement Copilot tab first.")
        return
    strategy_table = pd.DataFrame(raw_table) if isinstance(raw_table, list) else raw_table.copy()
    if strategy_table.empty:
        st.info("Run a recommendation in the Procurement Copilot tab first.")
        return
    strategy_table["recommended"] = strategy_table["strategy"] == result["recommended_strategy_row"].get("strategy")
    strategy_table["split_strategy_used"] = strategy_table["split_strategy_used"].map(format_bool_flag)
    st.dataframe(
        strategy_table[
            [
                "strategy_label",
                "total_cost",
                "avg_delivery_days",
                "avg_quality_score",
                "logistics_score",
                "selected_suppliers",
                "split_strategy_used",
                "confidence_level",
                "main_tradeoff",
                "recommended",
            ]
        ].rename(
            columns={
                "strategy_label": "Strategy",
                "total_cost": "Total cost",
                "avg_delivery_days": "Avg delivery days",
                "avg_quality_score": "Avg quality score",
                "logistics_score": "Logistics score",
                "selected_suppliers": "Suppliers",
                "split_strategy_used": "Split used",
                "confidence_level": "Confidence",
                "main_tradeoff": "Main trade-off",
                "recommended": "Recommended",
            }
        ),
        use_container_width=True,
    )
    st.caption("This comparison focuses on procurement strategies rather than raw ranking models.")


def _render_offers_tab(user_mode: str) -> None:
    offers_view = normalize_offers_for_ui(get_copilot_snapshot())
    if offers_view.empty:
        st.info("No offers are available for the selected data source yet.")
        return
    offers_view = offers_view.copy()
    offers_view["is_active_view"] = offers_view.apply(
        lambda row: offer_status_value(row, st.session_state["copilot_source"]),
        axis=1,
    )
    of1, of2, of3 = st.columns(3)
    with of1:
        offer_category = st.selectbox(
            "Category filter",
            [""] + sorted(x for x in offers_view["category"].fillna("").astype(str).unique().tolist() if x),
            key="offers_category_filter",
        )
        active_only = st.checkbox("Active only", value=True)
    with of2:
        offer_region = st.selectbox(
            "Region filter",
            [""] + sorted(x for x in offers_view["region"].fillna("").astype(str).unique().tolist() if x),
            key="offers_region_filter",
        )
        supplier_search = st.text_input("Supplier name search", key="offers_supplier_search")
    with of3:
        priced = pd.to_numeric(offers_view["price"], errors="coerce").dropna()
        max_price = float(priced.max()) if not priced.empty else 0.0
        price_range = st.slider(
            "Price range",
            min_value=0.0,
            max_value=max(max_price, 1.0),
            value=(0.0, max(max_price, 1.0)),
        )

    filtered = offers_view.copy()
    if offer_category:
        filtered = filtered[filtered["category"].fillna("").astype(str) == offer_category].copy()
    if offer_region:
        filtered = filtered[filtered["region"].fillna("").astype(str) == offer_region].copy()
    if active_only:
        filtered = filtered[filtered["is_active_view"]].copy()
    if supplier_search.strip():
        filtered = filtered[
            filtered["supplier_name"].fillna("").astype(str).str.contains(supplier_search, case=False, na=False)
        ].copy()
    filtered["price_num"] = pd.to_numeric(filtered["price"], errors="coerce")
    filtered = filtered[
        filtered["price_num"].fillna(price_range[0]).between(price_range[0], price_range[1])
    ].copy()

    st.dataframe(
        filtered[
            [
                "supplier_name",
                "offer_title",
                "category",
                "region",
                "price",
                "delivery_days",
                "quality_score",
                "logistics_score",
                "is_active_view",
                "source",
                "last_seen_at",
            ]
        ].rename(columns={"is_active_view": "is_active"}),
        use_container_width=True,
    )

    if user_mode in {"Supplier", "Admin"} and not filtered.empty:
        selection = st.selectbox(
            "Offer management",
            filtered.index.tolist(),
            format_func=lambda idx: f"{filtered.loc[idx, 'supplier_name']} — {filtered.loc[idx, 'offer_title']}",
        )
        row = filtered.loc[selection]
        act1, act2 = st.columns(2)
        with act1:
            if st.button("Deactivate offer", use_container_width=True):
                set_offer_status(row, st.session_state["copilot_source"], False)
                st.success("Offer deactivated.")
                st.rerun()
        with act2:
            if st.button("Reactivate offer", use_container_width=True):
                set_offer_status(row, st.session_state["copilot_source"], True)
                st.success("Offer reactivated.")
                st.rerun()


def _render_workspace_tab(user: dict, profile: dict, user_mode: str) -> None:
    if user_mode == "Guest":
        st.info("Guest users can run demo recommendations but cannot save requests or manage offers.")
        return
    if user_mode == "Registered buyer":
        result = st.session_state.get("copilot_result")
        if st.button("Save current recommendation", use_container_width=True, disabled=result is None):
            if result is not None:
                parsed = result["parsed_request"]
                try:
                    api_client.create_request(
                        user_id=user["id"],
                        buyer_inn=user.get("inn", ""),
                        buyer_name=user.get("company_name", ""),
                        query_text=parsed.get("raw_request", ""),
                        quantity=float(
                            sum(item.get("quantity", 0.0) for item in result.get("parsed_items", [])) or 0.0
                        ),
                        unit="mixed",
                        quality_threshold="mixed",
                        delivery_region=str(parsed.get("region") or ""),
                        strategy=result["selected_strategy_plan"],
                        status="saved",
                    )
                except APIError as exc:
                    st.error(f"Could not save the recommendation: {exc}")
                else:
                    st.success("Current recommendation saved.")
        try:
            buyer_history = pd.DataFrame(api_client.list_requests(user_id=user["id"]))
        except APIError as exc:
            st.error(f"Backend is unavailable: {exc}")
            return
        if not buyer_history.empty:
            st.markdown("### Saved buyer requests")
            st.dataframe(
                buyer_history[["id", "query_text", "delivery_region", "status", "created_at"]],
                use_container_width=True,
            )
            active_rows = buyer_history[buyer_history["status"] != "archived"].copy()
            if not active_rows.empty:
                selected_id = st.selectbox(
                    "Archive request",
                    active_rows["id"].tolist(),
                    format_func=lambda req_id: (
                        f"Request #{req_id}: "
                        f"{active_rows[active_rows['id'] == req_id].iloc[0]['query_text'][:80]}"
                    ),
                )
                if st.button("Archive selected request", use_container_width=True):
                    try:
                        api_client.update_request_status(int(selected_id), "archived")
                    except APIError as exc:
                        st.error(f"Could not archive the request: {exc}")
                    else:
                        st.success("Request archived.")
                        st.rerun()
        return
    if user_mode == "Supplier":
        supplier_inn = profile.get("supplier_inn")
        try:
            supplier_view = pd.DataFrame(api_client.list_user_offers(user_id=user["id"]))
        except APIError as exc:
            st.error(f"Backend is unavailable: {exc}")
            return
        if supplier_inn and not supplier_view.empty:
            supplier_view = supplier_view[
                supplier_view["supplier_inn"].fillna("").astype(str) == str(supplier_inn)
            ].copy()
        st.markdown("### My supplier offers")
        if supplier_view.empty:
            st.info("No offers found for the current supplier profile.")
            return
        st.dataframe(
            supplier_view[["id", "offer_title", "category", "price_per_unit", "lead_days", "is_active"]].rename(
                columns={"price_per_unit": "price", "lead_days": "delivery_days"}
            ),
            use_container_width=True,
        )
        offer_id = st.selectbox(
            "Manage offer",
            supplier_view["id"].tolist(),
            format_func=lambda offer_id: f"{supplier_view[supplier_view['id'] == offer_id].iloc[0]['offer_title']}",
        )
        current_active = bool(supplier_view[supplier_view["id"] == offer_id].iloc[0]["is_active"])
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Deactivate", use_container_width=True, disabled=not current_active):
                try:
                    api_client.set_offer_active(int(offer_id), False)
                except APIError as exc:
                    st.error(f"Could not deactivate the offer: {exc}")
                else:
                    st.success("Offer deactivated.")
                    st.rerun()
        with c2:
            if st.button("Activate", use_container_width=True, disabled=current_active):
                try:
                    api_client.set_offer_active(int(offer_id), True)
                except APIError as exc:
                    st.error(f"Could not activate the offer: {exc}")
                else:
                    st.success("Offer activated.")
                    st.rerun()
        return
    if user_mode == "Admin":
        admin_view = normalize_offers_for_ui(get_copilot_snapshot())
        admin_view["is_active_view"] = (
            admin_view.apply(
                lambda row: offer_status_value(row, st.session_state["copilot_source"]),
                axis=1,
            )
            if not admin_view.empty
            else pd.Series(dtype=bool)
        )
        st.markdown("### Ingestion run logs")
        try:
            runs = pd.DataFrame(api_client.ingestion_runs(limit=20))
        except APIError as exc:
            st.error(f"Backend is unavailable: {exc}")
            runs = pd.DataFrame()
        st.dataframe(runs, use_container_width=True)
        a1, a2, a3 = st.columns(3)
        a1.metric("Index rebuild status", st.session_state.get("copilot_index_rebuild_status", "—"))
        a2.metric("Active offers", int(admin_view["is_active_view"].sum()) if not admin_view.empty else 0)
        a3.metric("Inactive offers", int((~admin_view["is_active_view"]).sum()) if not admin_view.empty else 0)


def _render_ingestion_tab() -> None:
    st.info(
        "Training datasets are used for offline model evaluation. Operational database is used by the service demo. "
        "This app supports live-data-ready ingestion through uploaded files, mock live records, or future API connectors."
    )
    ingestion_upload = st.file_uploader(
        "Upload CSV/Excel file for Marker export",
        type=["csv", "tsv", "xlsx", "xls", "xlsm"],
        key="copilot_ingestion_upload",
    )
    ing1, ing2 = st.columns(2)
    with ing1:
        if st.button("Run mock live ingestion", use_container_width=True):
            try:
                summary = api_client.ingest_mock()
            except APIError as exc:
                st.error(f"Mock ingestion failed: {exc}")
            else:
                st.success(f"Mock ingestion finished: {summary}")
    with ing2:
        if st.button("Rebuild retrieval index", use_container_width=True):
            try:
                rebuild = api_client.rebuild_index()
            except APIError as exc:
                st.error(f"Index rebuild failed: {exc}")
            else:
                st.session_state["copilot_index_rebuild_status"] = f"Indexed {rebuild.get('offers_indexed', 0)} offers"
                st.success(st.session_state["copilot_index_rebuild_status"])

    if ingestion_upload is not None and st.button("Ingest uploaded Marker export", use_container_width=True):
        try:
            summary = api_client.ingest_marker_excel(ingestion_upload.getvalue(), ingestion_upload.name)
        except APIError as exc:
            st.error(f"Marker ingest failed: {exc}")
        else:
            st.success(f"Marker Excel ingestion finished: {summary}")
            persist_uploaded_marker_file(ingestion_upload)

    st.markdown("### Ingestion runs")
    try:
        runs = pd.DataFrame(api_client.ingestion_runs(limit=20))
    except APIError as exc:
        st.error(f"Backend is unavailable: {exc}")
        runs = pd.DataFrame()
    st.dataframe(runs, use_container_width=True)


def _render_metrics_tab() -> None:
    try:
        metrics_df = pd.DataFrame(api_client.copilot_metrics())
    except APIError as exc:
        st.error(f"Backend is unavailable: {exc}")
        metrics_df = pd.DataFrame()
    model_labels = {
        "text_bm25": "Semantic text match",
        "text_tfidf": "Keyword and description match",
        "collaborative_nmf": "Similar buyer history",
        "hybrid": "Mixed ranking: text plus history",
        "popular_baseline": "Popular suppliers",
    }
    metrics_view = metrics_df.copy()
    if "model" in metrics_view.columns:
        metrics_view["model"] = metrics_view["model"].map(lambda value: model_labels.get(str(value), str(value)))
    st.dataframe(metrics_view, use_container_width=True)
    st.markdown("### Interpretation")
    st.write("The main product experience is centered on procurement strategies, not model names.")
    st.write("This section remains as a reference layer for the course and the architecture explanation.")
