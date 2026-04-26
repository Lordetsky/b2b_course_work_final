import html as _html
import logging
import os
import sys


sys.path.insert(0, os.path.abspath("src"))

import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.config import CFG
from b2b.logging_setup import configure_logging
from b2b.operational_db import init_operational_db
from b2b.runtime_assets import ensure_packaged_data_unpacked
from b2b.service_db import init_service_db
from b2b.settings import get_settings
from b2b.ui import (
    demo_data_status,
    is_buyer,
    is_supplier,
    load_demo_user,
    render_ai_strategy,
    render_auth_screen,
    render_buyer_request_form,
    render_copilot_workspace,
    render_marketplace,
    render_model_lab,
    render_profile,
    render_supplier_offer_form,
    render_upload_catalog,
)
from b2b.ui_components import inject_css, stat_pills

configure_logging(service="b2b-streamlit")
logger = logging.getLogger(__name__)
ensure_packaged_data_unpacked(datasets=("processed",))


st.set_page_config(
    page_title="B2B Procurement Intelligence",
    layout="wide",
    page_icon="",
    initial_sidebar_state="expanded",
)
inject_css()
init_service_db(CFG.service_demo_db)
init_operational_db(CFG.operational_db)


AUTH_ENABLED = get_settings().auth_enabled


if "user_id" not in st.session_state:
    st.session_state["user_id"] = None

if AUTH_ENABLED:
    current_user = None
    if st.session_state["user_id"]:
        try:
            current_user = api_client.get_user(int(st.session_state["user_id"]))
        except APIError:
            current_user = None
    if current_user is None:
        render_auth_screen()
        st.stop()
else:
    current_user = load_demo_user()
    st.session_state["user_id"] = current_user.get("id")

with st.sidebar:
    st.markdown("## B2B Intelligence")
    _company = _html.escape(str(current_user.get("company_name") or ""))
    _role = _html.escape(str(current_user.get("role") or ""))
    st.markdown(
        f"<div style='color:#64748B;font-size:0.82rem;margin-bottom:16px'>{_company} · {_role}</div>",
        unsafe_allow_html=True,
    )
    try:
        offers_count = len(api_client.marketplace_offers())
        requests_count = len(api_client.list_requests())
    except APIError:
        offers_count = 0
        requests_count = 0
    stat_pills(f"{offers_count} offers", f"{requests_count} requests")


    pages = ["Copilot Workspace", "Marketplace", "AI Strategy", "Model Lab", "Profile"]
    if is_supplier(current_user["role"]):
        pages.insert(1, "My Offers")
        pages.insert(2, "Upload Catalog")
    if is_buyer(current_user["role"]):
        pages.insert(1, "My Requests")
    page = st.radio("Section", pages)
    if AUTH_ENABLED:
        if st.button("Sign out", use_container_width=True):
            st.session_state["user_id"] = None
            st.rerun()

if page == "Copilot Workspace":
    render_copilot_workspace(current_user)
elif page == "Marketplace":
    render_marketplace(current_user)
elif page == "My Offers":
    render_supplier_offer_form(current_user)
elif page == "Upload Catalog":
    render_upload_catalog(current_user)
elif page == "My Requests":
    render_buyer_request_form(current_user)
elif page == "AI Strategy":
    render_ai_strategy(current_user)
elif page == "Model Lab":
    render_model_lab()
elif page == "Profile":
    render_profile(current_user)
