from __future__ import annotations

from typing import Any

import pandas as pd


def format_money(value: Any) -> str:
    if value in [None, ""] or pd.isna(value):
        return "—"
    return f"{float(value):,.0f} ₽".replace(",", " ")


def format_days(value: Any) -> str:
    if value in [None, ""] or pd.isna(value):
        return "—"
    return f"{float(value):.1f} дн."


def format_score(value: Any, pct: bool = False) -> str:
    if value in [None, ""] or pd.isna(value):
        return "—"
    value_f = float(value)
    if pct:
        return f"{value_f:.1%}"
    return f"{value_f:.3f}"


def confidence_badge(confidence_level: str) -> str:
    value = str(confidence_level or "").strip().lower()
    if value == "high":
        return "High"
    if value == "medium":
        return "Medium"
    if value == "low":
        return "Low"
    return "—"


def format_bool_flag(value: Any) -> str:
    return "Yes" if bool(value) else "No"


_QUALITY_TIER_DISPLAY = {
    "high": "Высокое",
    "medium": "Среднее",
    "low": "Базовое",
}


def format_quality_tier(value: Any) -> str:
    key = str(value or "").strip().lower()
    return _QUALITY_TIER_DISPLAY.get(key, str(value) if value else "—")
