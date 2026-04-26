from __future__ import annotations

import streamlit as st

from b2b import api_client
from b2b.api_client import APIError
from b2b.ui_components import section_header


def load_demo_user() -> dict:
    for user_id in range(1, 25):
        try:
            user = api_client.get_user(user_id)
        except APIError:
            user = None
        if user is None:
            continue
        if user.get("email") in {
            "demo-both@example.com",
            "demo-buyer@example.com",
            "qa-demo@example.com",
            "sleep-demo@example.com",
        }:
            return user

    return {
        "id": 0,
        "full_name": "Demo User",
        "company_name": "Demo Company",
        "role": "both",
        "inn": "7700000000",
        "region": "Moscow",
        "email": "demo@local",
    }


def render_auth_screen() -> None:
    section_header("", "Sign In and Registration", "Demo workspace for buyers and suppliers.")
    tab_login, tab_register = st.tabs(["Sign In", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
        if submitted:
            try:
                user = api_client.login(email, password)
            except APIError as exc:
                st.error(f"Could not reach the backend: {exc}")
                return
            if user is None:
                st.error("Incorrect email or password.")
            else:
                st.session_state["user_id"] = user["id"]
                st.rerun()

    with tab_register:
        with st.form("register_form"):
            full_name = st.text_input("Full name")
            company_name = st.text_input("Company")
            role = st.selectbox(
                "Role",
                ["buyer", "supplier", "both"],
                format_func=lambda x: {
                    "buyer": "Buyer",
                    "supplier": "Supplier",
                    "both": "Both roles",
                }[x],
            )
            inn = st.text_input("Company tax ID")
            region = st.text_input("Region")
            email = st.text_input("Email", key="register_email")
            password = st.text_input("Password", type="password", key="register_password")
            submitted = st.form_submit_button("Create account", use_container_width=True, type="primary")
        if submitted:
            try:
                api_client.register_user(
                    email=email,
                    password=password,
                    full_name=full_name,
                    company_name=company_name,
                    role=role,
                    inn=inn,
                    region=region,
                )
            except APIError as exc:
                if exc.status_code == 409:
                    st.error("A user with this email already exists.")
                elif exc.status_code == 400:
                    st.error(str(exc))
                else:
                    st.error(f"Could not complete registration: {exc}")
            else:
                st.success("Account created. You can sign in now.")
