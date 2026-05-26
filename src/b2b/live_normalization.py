from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from .text_utils import normalize_text  # re-exported for backward compatibility

__all__ = [
    "normalize_text",
    "normalize_supplier_name",
    "normalize_buyer_name",
    "clean_inn",
    "safe_parse_price",
    "safe_parse_date",
    "make_external_key",
]

_ORG_TOKENS = {
    "ооо",
    "ао",
    "пао",
    "зао",
    "оао",
    "ип",
    "гуп",
    "муп",
    "нпо",
    "фгуп",
    "гбу",
    "мбу",
    "фку",
    "мку",
    "фгау",
    "фгбоу",
}


def _normalize_org_name(name: Any) -> str:
    text = normalize_text(name)
    if not text:
        return ""
    text = re.sub(r"[\"'`«»“”„]", " ", text)
    text = re.sub(r"[().,/\\\\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [token for token in text.split() if token not in _ORG_TOKENS]
    return " ".join(tokens).strip()


def normalize_supplier_name(name: Any) -> str:
    return _normalize_org_name(name)


def normalize_buyer_name(name: Any) -> str:
    return _normalize_org_name(name)


def clean_inn(value: Any) -> str | None:
    digits = re.sub(r"\D", "", str(value or ""))
    return digits if len(digits) in {10, 12} else None


def safe_parse_price(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("\xa0", "").replace(" ", "")
    text = text.replace(",", ".")
    text = re.sub(r"[^0-9.\-]", "", text)
    if not text or text in {"-", ".", "-."}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def safe_parse_date(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if 20_000 <= numeric <= 80_000:
            excel_origin = datetime(1899, 12, 30)
            parsed = excel_origin + timedelta(days=numeric)
            return parsed.date().isoformat()
    try:
        text = str(value).strip()
        dayfirst = not bool(re.match(r"^\d{4}-\d{2}-\d{2}", text))
        parsed = pd.to_datetime(value, errors="coerce", dayfirst=dayfirst)
    except (ValueError, TypeError, OverflowError):
        return None
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def make_external_key(record: dict[str, Any], source: str) -> str:
    direct_keys = [
        "external_id",
        "purchase_id",
        "contract_id",
        "offer_id",
        "registry_number",
        "contract_number",
        "notice_number",
        "supplier_external_id",
        "buyer_external_id",
    ]
    for key in direct_keys:
        value = normalize_text(record.get(key))
        if value:
            return f"{source}:{value}"

    parts = [
        normalize_text(record.get("supplier_inn")),
        normalize_supplier_name(record.get("supplier_name")),
        normalize_text(record.get("buyer_inn")),
        normalize_buyer_name(record.get("buyer_name")),
        normalize_text(record.get("contract_subject")),
        normalize_text(record.get("offer_title")),
        str(safe_parse_price(record.get("contract_price")) or safe_parse_price(record.get("price")) or ""),
        safe_parse_date(record.get("contract_date")) or safe_parse_date(record.get("publication_date")) or "",
    ]
    payload = "|".join(parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{source}:{digest}"
