from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np

_EMPTY_MARKERS = frozenset({"", "-", "—", "nan", "none", "null"})


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\xa0", " ").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return "" if text in _EMPTY_MARKERS else text


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isnan(float(value)):
            return default
        return float(value)
    text = str(value).strip().replace("\xa0", "").replace(" ", "").replace(",", ".")
    text = re.sub(r"[^0-9.\-]", "", text)
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def safe_float_or_none(value: Any) -> float | None:
    if value in [None, ""] or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).replace("\xa0", "").replace(" ", "").replace(",", ".")
    text = re.sub(r"[^0-9.\-]", "", text)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_number(text: Any) -> float | None:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    cleaned = str(text).strip()
    if not cleaned:
        return None
    cleaned = cleaned.replace("\xa0", "").replace(" ", "")
    cleaned = cleaned.replace(",", ".")
    cleaned = re.sub(r"[^0-9.\-]", "", cleaned)
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None
