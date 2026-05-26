from __future__ import annotations

import streamlit as st

from b2b.ui_components import section_header


def render_profile(user: dict) -> None:
    section_header("", "Профиль", "Текущий аккаунт в демоверсии сервиса.")
    st.json(
        {
            "full_name": user.get("full_name"),
            "company_name": user.get("company_name"),
            "role": user.get("role"),
            "inn": user.get("inn"),
            "region": user.get("region"),
            "email": user.get("email"),
        }
    )
