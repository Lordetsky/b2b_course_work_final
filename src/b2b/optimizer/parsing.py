from __future__ import annotations

import re
from typing import Final

from ..text_utils import safe_float as _shared_safe_float

_UNIT_PATTERNS: Final[list[tuple[str, str, float]]] = [
    (r"\bтонн|\bт\b(?!ыс|ок|ом)", "т", 1000.0),
    (r"\bкг\b|\bкилограмм", "кг", 1.0),
    (r"\bм²\b|\bкв\.?\s*м|кв\.м|м\^2", "м²", 1.0),
    (r"\bпог\.?\s*м|\bпогонн", "пог.м", 1.0),
    (r"\bм\b(?!²|\^2)", "м", 1.0),
    (r"\bл\b|\bлитр", "л", 1.0),
    (r"\bупак|\bуп\.", "упак", 1.0),
    (r"\bчас\b|\bч/час", "ч", 1.0),
    (r"\bшт\b|\bштук|piece|unit", "шт", 1.0),
]

_PRICE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b(\d{5,10}(?:\.\d+)?)\b")


def extract_contract_amount(item_text: str) -> float | None:
    matches = _PRICE_PATTERN.findall(str(item_text))
    candidates = [float(m) for m in matches if 10_000 <= float(m) <= 5_000_000_000]
    return max(candidates) if candidates else None


def extract_unit(item_text: str) -> tuple[str, float]:
    text = str(item_text).lower()
    for pattern, unit, factor in _UNIT_PATTERNS:
        if re.search(pattern, text):
            return unit, factor
    return "шт", 1.0


def safe_unit(value: object) -> str:
    return str(value or "").strip() or "шт"


def safe_float(value: object, default: float = 0.0) -> float:
    return _shared_safe_float(value, default)


def quality_tier_label(score: float) -> str:
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def strategy_variant_label(variant_id: str) -> str:
    mapping = {
        "balanced": "Баланс цены и качества",
        "cheapest": "Минимальная стоимость",
        "fastest": "Самая быстрая поставка",
        "highest_quality": "Максимальное качество",
    }
    return mapping.get(variant_id, variant_id)
