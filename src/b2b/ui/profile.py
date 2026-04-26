from __future__ import annotations

import html
from typing import Any

import streamlit as st

from b2b.settings import get_settings
from b2b.ui_components import section_header


def _esc(value: Any) -> str:
    return html.escape(str(value or "—"), quote=True)


def _role_label(role: str) -> str:
    return {
        "buyer": "Buyer",
        "supplier": "Supplier",
        "both": "Buyer + Supplier",
        "admin": "Admin",
    }.get(str(role or "").lower(), str(role or "Guest").title())


def _capabilities(role: str) -> list[tuple[str, str]]:
    role_l = str(role or "").lower()
    caps: list[tuple[str, str]] = [
        ("Procurement Copilot", "Create sourcing plans from natural-language requests."),
        ("Marketplace", "Browse supplier offers and compare market alternatives."),
        ("Model Lab", "Review model metrics and recommendation behavior."),
    ]
    if role_l in {"buyer", "both", "admin"}:
        caps.append(("My Requests", "Save procurement requests and reuse previous plans."))
    if role_l in {"supplier", "both", "admin"}:
        caps.extend(
            [
                ("My Offers", "Manage supplier offers connected to this company."),
                ("Upload Catalog", "Load supplier catalogs for operational matching."),
            ]
        )
    return caps


def _field_card(label: str, value: Any) -> None:
    st.markdown(
        f"""
        <div class="profile-field-card">
          <div class="profile-field-label">{_esc(label)}</div>
          <div class="profile-field-value">{_esc(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_profile_css() -> None:
    st.markdown(
        """
        <style>
        .profile-hero {
            background: linear-gradient(135deg, rgba(99,102,241,0.16), rgba(16,185,129,0.08));
            border: 1px solid rgba(99,102,241,0.28);
            border-radius: 16px;
            padding: 24px 28px;
            margin: 8px 0 18px;
        }
        .profile-kicker {
            color: #A5B4FC;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 8px;
        }
        .profile-company {
            color: #F8FAFC;
            font-size: clamp(1.8rem, 1.3rem + 1.2vw, 2.8rem);
            font-weight: 800;
            line-height: 1.05;
            margin-bottom: 8px;
        }
        .profile-person {
            color: #CBD5E1;
            font-size: 1rem;
            line-height: 1.45;
        }
        .profile-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            border: 1px solid rgba(99,102,241,0.38);
            background: rgba(99,102,241,0.14);
            color: #C4B5FD;
            font-size: 0.84rem;
            font-weight: 700;
            padding: 6px 12px;
            margin-top: 14px;
            width: fit-content;
        }
        .profile-panel {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(99,102,241,0.22);
            border-radius: 12px;
            padding: 18px 20px;
            min-height: 100%;
        }
        .profile-panel-title {
            color: #E2E8F0;
            font-size: 1.02rem;
            font-weight: 750;
            margin-bottom: 14px;
        }
        .profile-field-card {
            background: rgba(15,23,42,0.55);
            border: 1px solid rgba(148,163,184,0.16);
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .profile-field-label {
            color: #94A3B8;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 5px;
        }
        .profile-field-value {
            color: #F8FAFC;
            font-size: 0.98rem;
            font-weight: 650;
            line-height: 1.28;
            overflow-wrap: anywhere;
        }
        .profile-capability {
            border-left: 3px solid rgba(99,102,241,0.65);
            padding: 8px 0 8px 12px;
            margin: 8px 0;
        }
        .profile-capability-name {
            color: #F8FAFC;
            font-size: 0.94rem;
            font-weight: 750;
            margin-bottom: 2px;
        }
        .profile-capability-text {
            color: #94A3B8;
            font-size: 0.86rem;
            line-height: 1.35;
        }
        .profile-note {
            color: #94A3B8;
            font-size: 0.88rem;
            line-height: 1.45;
            margin-top: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_profile(user: dict) -> None:
    _inject_profile_css()
    settings = get_settings()
    role = str(user.get("role") or "guest").lower()
    auth_status = "Enabled" if settings.auth_enabled else "Demo mode"

    section_header("", "Profile", "Company account, access role, and workspace context.")

    st.markdown(
        f"""
        <div class="profile-hero">
          <div class="profile-kicker">Account workspace</div>
          <div class="profile-company">{_esc(user.get("company_name") or "Demo Company")}</div>
          <div class="profile-person">
            {_esc(user.get("full_name") or "Demo User")} · {_esc(user.get("email") or "demo@local")}
          </div>
          <div class="profile-badge">{_esc(_role_label(role))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Role", _role_label(role))
    m2.metric("Region", user.get("region") or "—")
    m3.metric("Tax ID", user.get("inn") or "—")
    m4.metric("Auth", auth_status)

    left, right = st.columns([1.05, 0.95])
    with left:
        st.markdown('<div class="profile-panel"><div class="profile-panel-title">Company Details</div>', unsafe_allow_html=True)
        _field_card("Full name", user.get("full_name"))
        _field_card("Company", user.get("company_name"))
        _field_card("Email", user.get("email"))
        _field_card("INN / Tax ID", user.get("inn"))
        _field_card("Default region", user.get("region"))
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="profile-panel"><div class="profile-panel-title">Available Workspace Tools</div>', unsafe_allow_html=True)
        for name, text in _capabilities(role):
            st.markdown(
                f"""
                <div class="profile-capability">
                  <div class="profile-capability-name">{_esc(name)}</div>
                  <div class="profile-capability-text">{_esc(text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Account Preferences")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.selectbox(
            "Default strategy",
            ["Balanced", "Lowest total cost", "Fastest delivery", "Highest quality"],
            key="profile_default_strategy",
        )
    with p2:
        st.text_input("Default delivery region", value=str(user.get("region") or ""), key="profile_default_region")
    with p3:
        st.selectbox("Interface language", ["English", "Russian"], key="profile_language")

    st.caption(
        "These preferences are shown as a profile preview in the current UI. "
        "Account login and registration are available when the app is started with B2B_AUTH_ENABLED=true."
    )
