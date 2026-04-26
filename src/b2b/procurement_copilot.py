from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG
from .copilot.llm import MAX_LLM_INPUT_LENGTH, _openai_chat_json  # noqa: F401 — re-exported
from .text_utils import normalize_text as _normalize_text

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    if name == "ProcurementStrategyEngine":
        from .copilot.engine import ProcurementStrategyEngine

        return ProcurementStrategyEngine
    if name == "_openai_chat_text":
        from .copilot.llm import _openai_chat_text

        return _openai_chat_text
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

UNIT_SYNONYMS: dict[str, list[str]] = {
    "кг": ["кг", "килограмм", "килограмма", "килограммов"],
    "т": ["т", "тонна", "тонны", "тонн"],
    "м³": ["м3", "м^3", "м³", "куб", "куб.м", "кубический метр", "кубометров"],
    "м²": ["м2", "м^2", "м²", "кв м", "кв.м", "квадратный метр"],
    "пог.м": ["пог.м", "погонный метр", "пог м"],
    "м": ["м", "метр", "метра", "метров"],
    "л": ["л", "литр", "литра", "литров"],
    "ч": ["ч", "час", "часов", "часа", "ч/час"],
    "шт": ["шт", "штук", "штука", "единица", "ед."],
    "упак": ["упак", "упаковка", "уп."],
}

QUALITY_SCORE_BY_LABEL = {
    "low": 0.30,
    "medium": 0.60,
    "high": 0.85,
}

MATERIAL_PATTERNS: dict[str, list[str]] = {
    "нержавеющая сталь": ["нержавейк", "нержавеющая сталь", "aisi 304", "aisi 316"],
    "сталь": ["сталь", "стальной", "ст3", "09г2с", "желез", "металл", "металлическ", "прут", "арматур"],
    "алюминий": ["алюмини", "alu"],
    "медь": ["медь", "медн"],
    "латунь": ["латун"],
    "пластик": ["пластик", "пвх", "полимер", "полипропилен", "полиэтилен"],
    "резина": ["резин", "каучук"],
    "бетон": ["бетон", "цемент", "раствор"],
    "дерево": ["дерев", "фанера", "мдф", "дсп"],
}

PRODUCT_PATTERNS: dict[str, list[str]] = {
    "детская площадка": ["детск", "площадк", "игровой комплекс"],
    "арматура": ["арматур", "прут", "стерж"],
    "кирпич": ["кирпич", "brick", "bricks"],
    "бетон": ["бетон", "бетонная смесь", "раствор", "цемент"],
    "пиломатериалы": ["доск", "брус", "пиломатериал", "дерев", "фанера"],
    "металлопрокат": ["металлопрокат", "лист сталь", "листовой металл", "швеллер", "уголок"],
    "труба": ["труб", "профиль", "каркас"],
    "крепеж": ["болт", "гайк", "шайб", "крепеж", "крепёж"],
    "покрытие": ["краск", "порошков", "покрыт", "грунтовк", "резиновое покрытие"],
    "монтаж": ["монтаж", "установк", "сборк"],
}

QUERY_PRIORITY_KEYWORDS: dict[str, list[str]] = {
    "price": ["дешев", "минимальн", "эконом", "не переплат", "выгодн"],
    "logistics": ["логист", "доставка", "рядом", "локальн", "в наличии в регионе"],
    "quality": ["качеств", "надежн", "без брака", "сертификат", "гарант"],
    "speed": ["срочно", "быстро", "до ", "срок", "оперативно"],
}

LOW_QUALITY_HINTS = [
    "можно попроще",
    "не обязательно премиум",
    "не критично качество",
    "часть может быть базового качества",
]

HIGH_QUALITY_HINTS = [
    "высокое качество",
    "критично качество",
    "премиум",
    "только качественные",
]

PROJECT_SCOPE_HINTS = [
    "построить",
    "сделать",
    "собрать",
    "организовать",
    "оснастить",
    "комплекс",
    "объект",
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "supplier_inn": ["supplier_inn", "инн", "инн поставщика", "inn", "supplier_id"],
    "supplier_name": ["supplier_name", "поставщик", "наименование поставщика", "supplier", "company_name"],
    "product_name": ["product_name", "товар", "товар/услуга", "наименование", "позиция", "product", "item_name"],
    "description": ["description", "описание", "техописание", "характеристики", "specification"],
    "material": ["material", "материал", "сырье", "марка материала"],
    "unit": ["unit", "единица", "единица измерения", "okei_unit"],
    "price_per_unit": ["price_per_unit", "цена за единицу", "цена", "unit_price", "price"],
    "currency": ["currency", "валюта"],
    "available_quantity": ["available_quantity", "доступный объем", "объем", "quantity", "stock"],
    "min_order_quantity": ["min_order_quantity", "минимальная партия", "min_qty", "минимальный объем"],
    "quality_score": ["quality_score", "quality", "оценка качества"],
    "quality_label": ["quality_label", "класс качества", "уровень качества", "quality_tier"],
    "lead_days": ["lead_days", "срок поставки", "дней", "lead_time_days"],
    "region": ["region", "регион", "регион поставщика", "delivery_region"],
    "city": ["city", "город"],
    "certifications": ["certifications", "сертификаты", "certificates"],
    "category": ["category", "категория"],
    "material_type": ["material_type", "тип материала"],
    "use_case": ["use_case", "сценарий использования", "назначение"],
    "frost_resistance": ["frost_resistance", "морозостойкость"],
    "strength_grade": ["strength_grade", "марка прочности"],
    "diameter": ["diameter", "диаметр"],
    "strength_class": ["strength_class", "класс прочности"],
    "logistics_score": ["logistics_score", "оценка логистики"],
    "is_active": ["is_active", "active", "активно"],
    "material_properties_json": ["material_properties_json", "material_properties"],
    "source_file": ["source_file", "source"],
}


def _find_first_pattern(text: str, patterns: list[str]) -> bool:
    return any(pattern in text for pattern in patterns)


def _infer_material(text: str) -> str:
    text_l = _normalize_text(text)
    for material, patterns in MATERIAL_PATTERNS.items():
        if _find_first_pattern(text_l, patterns):
            return material
    return ""


def _infer_unit(text: str) -> str:
    text_l = _normalize_text(text)
    for unit, patterns in UNIT_SYNONYMS.items():
        for pattern in patterns:
            if re.search(rf"(?<!\w){re.escape(pattern)}(?!\w)", text_l):
                return unit
    return ""


def _parse_number(text: Any) -> float | None:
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


def _normalize_unit(value: Any) -> str:
    text_l = _normalize_text(value)
    if not text_l:
        return ""
    for unit, patterns in UNIT_SYNONYMS.items():
        if text_l == unit:
            return unit
        if any(token in text_l for token in patterns):
            return unit
    return text_l


def _quality_label_from_score(score: float) -> str:
    if score >= 0.80:
        return "high"
    if score >= 0.50:
        return "medium"
    return "low"


def _quality_score(value: Any, label: Any = "") -> float:
    numeric = _parse_number(value)
    if numeric is not None:
        if numeric > 1.0:
            numeric = numeric / 100.0 if numeric <= 100 else 1.0
        return float(min(max(numeric, 0.0), 1.0))

    label_l = _normalize_text(label)
    for quality_label, score in QUALITY_SCORE_BY_LABEL.items():
        if quality_label in label_l:
            return score

    if any(word in label_l for word in ["высок", "premium", "премиум"]):
        return QUALITY_SCORE_BY_LABEL["high"]
    if any(word in label_l for word in ["средн", "standard", "стандарт"]):
        return QUALITY_SCORE_BY_LABEL["medium"]
    if any(word in label_l for word in ["базов", "low", "эконом"]):
        return QUALITY_SCORE_BY_LABEL["low"]
    return QUALITY_SCORE_BY_LABEL["medium"]


def _extract_percentage_near_quality(text: str) -> float | None:
    text_l = _normalize_text(text)
    patterns = [
        r"(\d{1,3})\s*%\s*(?:объема|объёма|части)?.{0,20}(?:критич|высок)",
        r"(?:критич|высок).{0,20}(\d{1,3})\s*%",
    ]
    for pattern in patterns:
        match = re.search(pattern, text_l)
        if match:
            value = min(max(int(match.group(1)), 0), 100)
            return value / 100.0
    return None


def _extract_delivery_region(text: str) -> str:
    text_l = _normalize_text(text)
    patterns = [
        r"в\s+(москв[ауеы]|московскую область|санкт-петербург|спб|казань|екатеринбург|новосибирск|краснодар|нижний новгород)",
        r"доставка\s+в\s+([а-яa-z\- ]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text_l)
        if match:
            return match.group(1).strip()
    return ""


def _extract_max_lead_days(text: str) -> int | None:
    text_l = _normalize_text(text)
    patterns = [
        r"до\s+(\d{1,3})\s*дн",
        r"не\s+более\s+(\d{1,3})\s*дн",
        r"срок\s+поставки\s+(\d{1,3})\s*дн",
    ]
    for pattern in patterns:
        match = re.search(pattern, text_l)
        if match:
            return int(match.group(1))
    return None


def _extract_quantity_and_unit(text: str) -> tuple[float | None, str]:
    text_l = _normalize_text(text)
    for unit, patterns in UNIT_SYNONYMS.items():
        joined = "|".join(re.escape(token) for token in patterns)
        match = re.search(rf"(\d+(?:[.,]\d+)?)\s*(?:{joined})", text_l)
        if match:
            return float(match.group(1).replace(",", ".")), unit
    return None, ""


def _extract_materials(text: str) -> list[str]:
    text_l = _normalize_text(text)
    found: list[str] = []
    for material, patterns in MATERIAL_PATTERNS.items():
        if _find_first_pattern(text_l, patterns):
            found.append(material)
    return found


def _extract_product_types(text: str) -> list[str]:
    text_l = _normalize_text(text)
    found: list[str] = []
    for product_type, patterns in PRODUCT_PATTERNS.items():
        if _find_first_pattern(text_l, patterns):
            found.append(product_type)
    return found


def _product_type_match_score(offer_text: str, request_product_types: list[str]) -> float:
    if not request_product_types:
        return 0.5
    offer_types = {_normalize_text(x) for x in _extract_product_types(offer_text)}
    request_types = {_normalize_text(x) for x in request_product_types}
    if not offer_types:
        return 0.0
    overlap = offer_types & request_types
    if not overlap:
        return 0.0
    return len(overlap) / max(len(request_types), 1)


def _looks_like_project_scope(text: str, product_types: list[str]) -> bool:
    text_l = _normalize_text(text)
    if any(hint in text_l for hint in PROJECT_SCOPE_HINTS) and len(text_l.split()) >= 4:
        return True
    return "детская площадка" in product_types


def _infer_missing_fields(parsed: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if not parsed.get("product_types"):
        missing.append("product_type")
    if not parsed.get("quantity"):
        missing.append("quantity")
    if not parsed.get("unit"):
        missing.append("unit")
    if not parsed.get("delivery_region"):
        missing.append("delivery_region")
    if parsed.get("project_scope"):
        if not parsed.get("materials"):
            missing.append("materials")
        if not parsed.get("max_lead_days"):
            missing.append("deadline")
    return missing


def build_clarification_questions(parsed: dict[str, Any]) -> list[str]:
    questions: list[str] = []
    product_types = parsed.get("product_types", [])

    if parsed.get("project_scope"):
        questions.append(
            "Нужен общий проект или конкретные позиции? Например: каркас, трубы, крепёж, покрытие, монтаж."
        )
    if "quantity" in parsed.get("missing_fields", []):
        questions.append("Какой нужен объём закупки? Укажи число и единицу измерения.")
    if "unit" in parsed.get("missing_fields", []):
        questions.append("В каких единицах считать объём: кг, м, м², шт, т?")
    if "materials" in parsed.get("missing_fields", []):
        questions.append("Какой именно материал нужен: сталь, нержавейка, алюминий, пластик или несколько материалов?")
    if "delivery_region" in parsed.get("missing_fields", []):
        questions.append("Куда нужна поставка: регион или город доставки?")
    if parsed.get("project_scope") and not parsed.get("max_lead_days"):
        questions.append("Есть ли срок или дедлайн по поставке / монтажу?")
    if "детская площадка" in product_types:
        questions.append(
            "Для детской площадки важны ещё безопасность и покрытие: нужен ли только металлический каркас или полный комплект?"
        )
    return questions[:5]


def build_request_summary(parsed: dict[str, Any]) -> str:
    parts = []
    product_types = ", ".join(parsed.get("product_types", [])) or "не определён"
    parts.append(f"Похоже, запрос относится к типу: {product_types}.")
    if parsed.get("materials"):
        parts.append(f"Материалы: {', '.join(parsed['materials'])}.")
    if parsed.get("quantity") and parsed.get("unit"):
        parts.append(f"Объём: {parsed['quantity']} {parsed['unit']}.")
    if parsed.get("delivery_region"):
        parts.append(f"Регион доставки: {parsed['delivery_region']}.")
    parts.append(f"Минимальный уровень качества: {parsed.get('quality_threshold', 'medium')}.")
    if parsed.get("project_scope"):
        parts.append("Запрос похож на проектный, а не на одну конкретную SKU-позицию.")
    return " ".join(parts)


def _format_money(value: Any) -> str:
    numeric = _parse_number(value)
    if numeric is None:
        return "—"
    return f"{numeric:,.0f} ₽".replace(",", " ")


def _format_days(value: Any) -> str:
    numeric = _parse_number(value)
    if numeric is None:
        return "—"
    return f"{numeric:.1f} дн."


def build_strategy_comparison_summary(variants: pd.DataFrame) -> str:
    if variants is None or variants.empty:
        return ""

    ready = variants[variants["status"] == "ok"].copy()
    if ready.empty:
        return "Сравнение сценариев пока недоступно: сначала нужно сузить запрос."

    cheapest = ready.sort_values("estimated_total_cost", ascending=True).iloc[0]
    fastest = ready.sort_values("weighted_lead_days", ascending=True).iloc[0]
    quality_best = ready.sort_values("weighted_quality", ascending=False).iloc[0]

    parts = [
        f"Самый экономичный вариант: {cheapest['variant_label']} ({_format_money(cheapest['estimated_total_cost'])}).",
        f"Самый быстрый вариант: {fastest['variant_label']} ({_format_days(fastest['weighted_lead_days'])}).",
        f"Самый качественный вариант: {quality_best['variant_label']} ({float(quality_best['weighted_quality']):.1%}).",
    ]
    if "balanced" in ready["variant_id"].tolist():
        balanced = ready[ready["variant_id"] == "balanced"].iloc[0]
        parts.append(
            f"Базовый сбалансированный сценарий даёт { _format_money(balanced['estimated_total_cost']) } "
            f"при качестве {float(balanced['weighted_quality']):.1%}."
        )
    return " ".join(parts)


def build_plain_language_explanation(
    request: dict[str, Any],
    optimization: dict[str, Any],
    comparison: pd.DataFrame,
    variants: pd.DataFrame | None = None,
) -> str:
    strategy = optimization.get("strategy", [])
    totals = optimization.get("totals", {})
    if not strategy:
        return optimization.get("error", "Не удалось построить стратегию.")

    top = strategy[0]
    lines = [
        f"Я собрал стратегию под запрос на {request.get('quantity')} {request.get('unit') or 'ед.'}.",
        (
            f"Базовый сценарий оценивается примерно в {_format_money(totals.get('estimated_total_cost'))}: "
            f"из них товары {_format_money(totals.get('estimated_goods_cost'))} и модельная логистика {_format_money(totals.get('estimated_logistics_cost'))}."
        ),
        (
            f"Рекомендую опираться на оффер «{top.get('product_name', '—')}» от поставщика {top.get('supplier_inn', '—')}, "
            f"потому что он даёт заметную долю объёма ({top.get('share_pct', 0)}%), "
            f"сохраняет качество на уровне {totals.get('weighted_quality', 0):.1%} и срок около {totals.get('weighted_lead_days', 0):.1f} дня."
        ),
    ]
    if len(strategy) > 1:
        lines.append(
            "Стратегия распределяет объём между несколькими офферами, чтобы не переплачивать за весь объём у одного поставщика и удержать баланс по сроку и качеству."
        )
    if variants is not None and not variants.empty:
        lines.append(build_strategy_comparison_summary(variants))
    if request.get("mixed_quality_allowed"):
        lines.append("Так как в запросе допустим смешанный уровень качества, система использует это как рычаг для экономии на некритичной части объёма.")
    return "\n\n".join(lines)


def parse_user_query_rules(query_text: str) -> dict[str, Any]:
    quantity, unit = _extract_quantity_and_unit(query_text)
    materials = _extract_materials(query_text)
    product_types = _extract_product_types(query_text)
    text_l = _normalize_text(query_text)

    quality_threshold = "medium"
    if any(hint in text_l for hint in HIGH_QUALITY_HINTS):
        quality_threshold = "high"
    elif any(hint in text_l for hint in LOW_QUALITY_HINTS):
        quality_threshold = "low"

    priorities = [
        key for key, patterns in QUERY_PRIORITY_KEYWORDS.items()
        if _find_first_pattern(text_l, patterns)
    ]

    mixed_quality_allowed = "часть" in text_l and "качеств" in text_l
    critical_share = _extract_percentage_near_quality(query_text)
    if mixed_quality_allowed and critical_share is None:
        critical_share = 0.30

    parsed = {
        "raw_query": str(query_text).strip(),
        "quantity": quantity,
        "unit": unit,
        "materials": materials,
        "product_types": product_types,
        "quality_threshold": quality_threshold,
        "mixed_quality_allowed": mixed_quality_allowed,
        "critical_share": critical_share or 0.0,
        "critical_quality_threshold": "high" if mixed_quality_allowed else quality_threshold,
        "delivery_region": _extract_delivery_region(query_text),
        "max_lead_days": _extract_max_lead_days(query_text),
        "priorities": priorities,
        "parser_mode": "rules",
    }
    parsed["project_scope"] = _looks_like_project_scope(query_text, product_types)
    parsed["missing_fields"] = _infer_missing_fields(parsed)
    parsed["clarification_questions"] = build_clarification_questions(parsed)
    base_confidence = 0.85
    if parsed["project_scope"]:
        base_confidence -= 0.20
    base_confidence -= min(0.10 * len(parsed["missing_fields"]), 0.40)
    if not materials and not product_types:
        base_confidence -= 0.10
    parsed["confidence"] = round(max(base_confidence, 0.05), 2)
    parsed["needs_clarification"] = bool(parsed["clarification_questions"]) and parsed["confidence"] < 0.75
    parsed["summary"] = build_request_summary(parsed)
    return parsed




def parse_user_query(query_text: str, use_llm: bool = True, model: str | None = None) -> dict[str, Any]:
    parsed = parse_user_query_rules(query_text)
    if not use_llm:
        return parsed

    llm = _openai_chat_json(
        system_prompt=(
            "You parse B2B procurement requests into compact JSON. "
            "Return only JSON with fields: quantity, unit, materials, product_types, quality_threshold, "
            "mixed_quality_allowed, critical_share, critical_quality_threshold, delivery_region, "
            "max_lead_days, priorities, project_scope. "
            "Use Russian-friendly normalization. "
            "Do not invent values when the text is silent."
        ),
        user_prompt=(
            f"Request:\n{query_text}\n\n"
            f"Rule-based draft:\n{json.dumps(parsed, ensure_ascii=False)}"
        ),
        model=model,
    )
    if not llm:
        return parsed

    merged = parsed.copy()
    merged.update({k: v for k, v in llm.items() if v not in [None, "", []]})
    merged["parser_mode"] = "llm+rules"
    merged["materials"] = [str(x) for x in merged.get("materials", [])]
    merged["product_types"] = [str(x) for x in merged.get("product_types", [])]
    merged["priorities"] = [str(x) for x in merged.get("priorities", [])]
    if merged.get("unit"):
        merged["unit"] = _normalize_unit(merged["unit"])
    if merged.get("quantity") is not None:
        merged["quantity"] = float(merged["quantity"])
    if merged.get("critical_share") is not None:
        merged["critical_share"] = float(merged["critical_share"])
    merged["project_scope"] = bool(merged.get("project_scope", parsed.get("project_scope", False)))
    merged["missing_fields"] = _infer_missing_fields(merged)
    merged["clarification_questions"] = build_clarification_questions(merged)
    merged["confidence"] = min(max(float(merged.get("confidence", parsed.get("confidence", 0.6))), 0.0), 1.0)
    merged["needs_clarification"] = bool(merged["clarification_questions"]) and (
        merged["project_scope"] or merged["confidence"] < 0.75
    )
    merged["summary"] = build_request_summary(merged)
    return merged


def _canonicalize_columns(columns: list[str]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for original in columns:
        norm = _normalize_text(original)
        for canonical, aliases in COLUMN_ALIASES.items():
            if norm == canonical or norm in aliases:
                mapped[original] = canonical
                break
    return mapped


def normalize_supplier_offers(df: pd.DataFrame, source_file: str = "") -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=[
            "offer_id",
            "supplier_inn",
            "supplier_name",
            "product_name",
            "description",
            "material",
            "material_type",
            "category",
            "unit",
            "price_per_unit",
            "currency",
            "available_quantity",
            "min_order_quantity",
            "quality_score",
            "quality_label",
            "lead_days",
            "region",
            "city",
            "certifications",
            "use_case",
            "frost_resistance",
            "strength_grade",
            "diameter",
            "strength_class",
            "logistics_score",
            "is_active",
            "material_properties_json",
            "source_file",
            "offer_text",
        ])

    tmp = df.copy()
    tmp = tmp.rename(columns=_canonicalize_columns(list(tmp.columns)))
    tmp = tmp.loc[:, ~tmp.columns.duplicated()].copy()

    for col in [
        "supplier_inn",
        "supplier_name",
        "product_name",
        "description",
        "material",
        "material_type",
        "category",
        "unit",
        "price_per_unit",
        "currency",
        "available_quantity",
        "min_order_quantity",
        "quality_score",
        "quality_label",
        "lead_days",
        "region",
        "city",
        "certifications",
        "use_case",
        "frost_resistance",
        "strength_grade",
        "diameter",
        "strength_class",
        "logistics_score",
        "is_active",
        "material_properties_json",
        "source_file",
    ]:
        if col not in tmp.columns:
            tmp[col] = ""

    tmp["source_file"] = tmp["source_file"].where(tmp["source_file"].astype(str).str.strip().ne(""), source_file)
    tmp["product_name"] = tmp["product_name"].fillna("").astype(str)
    tmp["description"] = tmp["description"].fillna("").astype(str)
    tmp["material"] = tmp["material"].fillna("").astype(str)
    tmp["material_type"] = tmp["material_type"].fillna("").astype(str)
    tmp["category"] = tmp["category"].fillna("").astype(str)
    tmp["unit"] = tmp["unit"].fillna("").astype(str)

    infer_text = (
        tmp["product_name"].fillna("").astype(str) + " | " + tmp["description"].fillna("").astype(str)
    )
    tmp["material"] = tmp["material"].mask(
        tmp["material"].astype(str).str.strip().eq(""),
        infer_text.map(_infer_material),
    )
    tmp["unit"] = tmp["unit"].mask(
        tmp["unit"].astype(str).str.strip().eq(""),
        infer_text.map(_infer_unit),
    )
    tmp["unit"] = tmp["unit"].map(_normalize_unit)

    tmp["price_per_unit"] = tmp["price_per_unit"].map(_parse_number)
    tmp["available_quantity"] = tmp["available_quantity"].map(_parse_number)
    tmp["min_order_quantity"] = tmp["min_order_quantity"].map(_parse_number)
    tmp["lead_days"] = tmp["lead_days"].map(_parse_number)
    tmp["quality_score"] = [
        _quality_score(score, label)
        for score, label in zip(tmp["quality_score"], tmp["quality_label"])
    ]
    tmp["quality_label"] = tmp["quality_score"].map(_quality_label_from_score)

    tmp["currency"] = tmp["currency"].where(tmp["currency"].astype(str).str.strip().ne(""), "RUB")
    tmp["available_quantity"] = pd.to_numeric(tmp["available_quantity"], errors="coerce").fillna(0.0)
    tmp["min_order_quantity"] = pd.to_numeric(tmp["min_order_quantity"], errors="coerce").fillna(0.0)
    tmp["lead_days"] = tmp["lead_days"].fillna(14.0)
    tmp["logistics_score"] = pd.to_numeric(tmp["logistics_score"], errors="coerce")
    tmp["is_active"] = tmp["is_active"].map(lambda value: bool(int(value)) if str(value).strip() in {"0", "1"} else bool(value) if value != "" else True)
    tmp["material_properties_json"] = tmp["material_properties_json"].where(tmp["material_properties_json"].astype(str).str.strip().ne(""), "{}")
    tmp["material_type"] = tmp["material_type"].mask(
        tmp["material_type"].astype(str).str.strip().eq(""),
        tmp["category"].where(tmp["category"].astype(str).str.strip().ne(""), tmp["material"]),
    )

    if "offer_id" not in tmp.columns:
        tmp["offer_id"] = ""
    tmp["offer_id"] = tmp["offer_id"].fillna("").astype(str)
    generated_offer_ids = [f"offer_{idx + 1}" for idx in range(len(tmp))]
    tmp["offer_id"] = tmp["offer_id"].mask(
        tmp["offer_id"].str.strip().eq(""),
        generated_offer_ids,
    )
    tmp["offer_text"] = (
        tmp["product_name"].fillna("").astype(str)
        + " | "
        + tmp["description"].fillna("").astype(str)
        + " | "
        + tmp["material"].fillna("").astype(str)
        + " | "
        + tmp["material_type"].fillna("").astype(str)
        + " | "
        + tmp["category"].fillna("").astype(str)
        + " | "
        + tmp["use_case"].fillna("").astype(str)
        + " | "
        + tmp["frost_resistance"].fillna("").astype(str)
        + " | "
        + tmp["strength_grade"].fillna("").astype(str)
        + " | "
        + tmp["diameter"].fillna("").astype(str)
        + " | "
        + tmp["strength_class"].fillna("").astype(str)
        + " | "
        + tmp["certifications"].fillna("").astype(str)
    )

    out_cols = [
        "offer_id",
        "supplier_inn",
        "supplier_name",
        "product_name",
        "description",
        "material",
        "material_type",
        "category",
        "unit",
        "price_per_unit",
        "currency",
        "available_quantity",
        "min_order_quantity",
        "quality_score",
        "quality_label",
        "lead_days",
        "region",
        "city",
        "certifications",
        "use_case",
        "frost_resistance",
        "strength_grade",
        "diameter",
        "strength_class",
        "logistics_score",
        "is_active",
        "material_properties_json",
        "source_file",
        "offer_text",
    ]
    extra_cols = [col for col in tmp.columns if col not in out_cols]
    tmp = tmp[out_cols + extra_cols]
    tmp = tmp.dropna(subset=["supplier_inn", "product_name", "price_per_unit"])
    tmp["supplier_inn"] = tmp["supplier_inn"].astype(str).str.replace(r"\.0$", "", regex=True)
    tmp["supplier_name"] = tmp["supplier_name"].fillna("").astype(str)
    return tmp.reset_index(drop=True)


def read_offer_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported supplier offer file: {path}")


def parse_supplier_offer_files(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        raw = read_offer_file(path)
        parsed = normalize_supplier_offers(raw, source_file=path.name)
        if not parsed.empty:
            frames.append(parsed)
    return pd.concat(frames, ignore_index=True) if frames else normalize_supplier_offers(pd.DataFrame())


def parse_uploaded_offer_file(uploaded_file) -> pd.DataFrame:
    name = getattr(uploaded_file, "name", "uploaded_file")
    suffix = Path(name).suffix.lower()
    data = uploaded_file.getvalue()
    buffer = io.BytesIO(data)
    if suffix == ".csv":
        raw = pd.read_csv(buffer)
    elif suffix in {".xlsx", ".xls", ".xlsm"}:
        raw = pd.read_excel(buffer)
    else:
        raise ValueError(f"Unsupported upload format: {name}")
    return normalize_supplier_offers(raw, source_file=name)


def build_market_offer_catalog_from_history(purchases: pd.DataFrame) -> pd.DataFrame:
    if purchases is None or purchases.empty:
        return normalize_supplier_offers(pd.DataFrame())

    tmp = purchases.copy()
    tmp["supplier_inn"] = tmp["supplier_inn"].astype(str)
    tmp["supplier_name"] = tmp["supplier_name"].fillna("").astype(str)
    tmp["product_name"] = tmp["item_name"].fillna(tmp["purchase_title"]).fillna("").astype(str)
    tmp["description"] = tmp["purchase_description"].fillna(tmp["purchase_title"]).fillna("").astype(str)
    tmp["material"] = (
        tmp["product_name"].map(_infer_material).replace("", np.nan)
        .fillna(tmp["description"].map(_infer_material))
        .fillna("")
    )
    tmp["unit"] = (
        tmp["product_name"].map(_infer_unit).replace("", np.nan)
        .fillna(tmp["description"].map(_infer_unit))
        .fillna("шт")
    )
    tmp["price_per_unit"] = pd.to_numeric(tmp["final_price"], errors="coerce").fillna(
        pd.to_numeric(tmp["initial_price"], errors="coerce")
    )
    tmp["available_quantity"] = 1.0
    tmp["min_order_quantity"] = 0.0
    tmp["lead_days"] = 14.0
    tmp["quality_label"] = "medium"
    tmp["quality_score"] = QUALITY_SCORE_BY_LABEL["medium"]
    tmp["region"] = tmp["region"].fillna("").astype(str)
    tmp["city"] = tmp["city"].fillna("").astype(str)
    tmp["certifications"] = ""
    tmp["source_file"] = tmp["source_file"].fillna("marker_history")
    return normalize_supplier_offers(tmp)


def build_demo_offer_catalog() -> pd.DataFrame:
    path = CFG.procurement_demo_offers_csv
    if not path.exists():
        demo_rows = [
            {
                "supplier_inn": "7701000001",
                "supplier_name": 'ООО "МеталлСнаб Центр"',
                "product_name": "Арматура А500С 12 мм",
                "description": "Строительная арматура для монолитных работ. Стандартное качество, поставка со склада.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 68200,
                "currency": "RUB",
                "available_quantity": 180,
                "quality_score": 0.78,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Москва",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.90,
                "is_active": True,
            },
            {
                "supplier_inn": "5002000002",
                "supplier_name": 'ООО "РегионАрматура"',
                "product_name": "Арматура А500С 12 мм, крупная партия",
                "description": "Экономичный вариант для крупных строительных проектов.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 65500,
                "currency": "RUB",
                "available_quantity": 120,
                "quality_score": 0.72,
                "quality_label": "medium",
                "lead_days": 9,
                "region": "Тула",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.76,
                "is_active": True,
            },
            {
                "supplier_inn": "7103000032",
                "supplier_name": 'ООО "ТулаМеталлКомплект"',
                "product_name": "Арматура А500С 12 мм, склад Тула",
                "description": "Арматура для монолитных работ со склада в Туле, поставка малыми и средними партиями.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 67200,
                "currency": "RUB",
                "available_quantity": 60,
                "quality_score": 0.73,
                "quality_label": "medium",
                "lead_days": 4,
                "region": "Тула",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.94,
                "is_active": True,
            },
            {
                "supplier_inn": "7803000003",
                "supplier_name": 'ООО "СеверСталь Логистика"',
                "product_name": "Арматура А500С 14 мм премиум",
                "description": "Повышенный контроль качества, подходит для ответственных конструкций.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 70800,
                "currency": "RUB",
                "available_quantity": 90,
                "quality_score": 0.88,
                "quality_label": "high",
                "lead_days": 6,
                "region": "Санкт-Петербург",
                "use_case": "construction_frame",
                "diameter": "14 мм",
                "strength_class": "A500C",
                "logistics_score": 0.82,
                "is_active": True,
            },
            {
                "supplier_inn": "2503000020",
                "supplier_name": 'ООО "ПриморАрматура"',
                "product_name": "Арматура А500С 12 мм, поставка по Дальнему Востоку",
                "description": "Региональная поставка строительной арматуры во Владивосток и Приморский край.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 70100,
                "currency": "RUB",
                "available_quantity": 80,
                "quality_score": 0.76,
                "quality_label": "medium",
                "lead_days": 7,
                "region": "Приморский край",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.91,
                "is_active": True,
            },
            {
                "supplier_inn": "5203000021",
                "supplier_name": 'ООО "ВолгаАрматура"',
                "product_name": "Арматура А500С 12 мм со склада в Нижегородской области",
                "description": "Арматура для монолитных работ, быстрая доставка по Нижегородской области и Поволжью.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 66700,
                "currency": "RUB",
                "available_quantity": 95,
                "quality_score": 0.74,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Нижегородская область",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.92,
                "is_active": True,
            },
            {
                "supplier_inn": "7003000022",
                "supplier_name": 'ООО "ТомскАрматура"',
                "product_name": "Арматура А500С 12 мм, Томская область",
                "description": "Арматура для монолитных работ со склада в Томске, поставка по Томской области и Сибири.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 68400,
                "currency": "RUB",
                "available_quantity": 70,
                "quality_score": 0.75,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Томская область",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.93,
                "is_active": True,
            },
            {
                "supplier_inn": "4903000023",
                "supplier_name": 'ООО "МагаданМеталл"',
                "product_name": "Арматура А500С 12 мм, северная доставка",
                "description": "Поставка арматуры для объектов Магаданской области, северная логистика включена в график.",
                "material": "сталь",
                "material_type": "rebar",
                "category": "rebar",
                "unit": "т",
                "price_per_unit": 74200,
                "currency": "RUB",
                "available_quantity": 55,
                "quality_score": 0.77,
                "quality_label": "medium",
                "lead_days": 10,
                "region": "Магаданская область",
                "use_case": "construction_frame",
                "diameter": "12 мм",
                "strength_class": "A500C",
                "logistics_score": 0.90,
                "is_active": True,
            },
            {
                "supplier_inn": "7704000004",
                "supplier_name": 'ООО "Керамика Базис"',
                "product_name": "Кирпич рядовой для внутренних стен",
                "description": "Бюджетный кирпич для внутренних перегородок и общестроительных работ.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 17.8,
                "currency": "RUB",
                "available_quantity": 420000,
                "quality_score": 0.58,
                "quality_label": "low",
                "lead_days": 4,
                "region": "Москва",
                "use_case": "internal_walls",
                "strength_grade": "M125",
                "logistics_score": 0.92,
                "is_active": True,
            },
            {
                "supplier_inn": "5005000005",
                "supplier_name": 'ООО "СтройКирпич Эконом"',
                "product_name": "Кирпич керамический стандарт",
                "description": "Подходит для внутренних стен и общих строительных задач.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 16.9,
                "currency": "RUB",
                "available_quantity": 280000,
                "quality_score": 0.54,
                "quality_label": "low",
                "lead_days": 7,
                "region": "Рязань",
                "use_case": "general",
                "strength_grade": "M100",
                "logistics_score": 0.78,
                "is_active": True,
            },
            {
                "supplier_inn": "7806000006",
                "supplier_name": 'ООО "ФасадКлинкер"',
                "product_name": "Кирпич облицовочный морозостойкий",
                "description": "Премиальный облицовочный кирпич для фасадов. Морозостойкий, стабильная геометрия.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 31.5,
                "currency": "RUB",
                "available_quantity": 260000,
                "quality_score": 0.91,
                "quality_label": "high",
                "lead_days": 8,
                "region": "Санкт-Петербург",
                "use_case": "facade",
                "frost_resistance": "F100",
                "strength_grade": "M175",
                "logistics_score": 0.80,
                "is_active": True,
            },
            {
                "supplier_inn": "5207000007",
                "supplier_name": 'ООО "Волга Фасад Материал"',
                "product_name": "Кирпич фасадный морозостойкий",
                "description": "Фасадный кирпич повышенной морозостойкости для наружных работ.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 28.7,
                "currency": "RUB",
                "available_quantity": 190000,
                "quality_score": 0.84,
                "quality_label": "high",
                "lead_days": 10,
                "region": "Нижний Новгород",
                "use_case": "facade",
                "frost_resistance": "F75",
                "strength_grade": "M150",
                "logistics_score": 0.74,
                "is_active": True,
            },
            {
                "supplier_inn": "5408000008",
                "supplier_name": 'ООО "Исторические Контракты"',
                "product_name": "Кирпич строительный по историческим контрактам",
                "description": "Прокси-оффер на основе исторических закупок без полного набора технических характеристик.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 24.2,
                "currency": "RUB",
                "available_quantity": 350000,
                "quality_score": 0.60,
                "quality_label": "medium",
                "lead_days": 12,
                "region": "Новосибирск",
                "use_case": "general",
                "logistics_score": 0.52,
                "is_active": True,
                "source_file": "historical_proxy",
                "is_proxy_offer": True,
            },
            {
                "supplier_inn": "7004000024",
                "supplier_name": 'ООО "Сибирский Кирпич"',
                "product_name": "Кирпич керамический стандарт, Томская область",
                "description": "Кирпич для общестроительных работ и внутренних стен, поставка по Томску и области.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 18.6,
                "currency": "RUB",
                "available_quantity": 150000,
                "quality_score": 0.61,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Томская область",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.91,
                "is_active": True,
            },
            {
                "supplier_inn": "4904000025",
                "supplier_name": 'ООО "КолымаСтройКерамика"',
                "product_name": "Кирпич строительный для северных поставок",
                "description": "Кирпич для строительных объектов Магаданской области, партия под северную доставку.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 24.9,
                "currency": "RUB",
                "available_quantity": 90000,
                "quality_score": 0.66,
                "quality_label": "medium",
                "lead_days": 11,
                "region": "Магаданская область",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.88,
                "is_active": True,
            },
            {
                "supplier_inn": "5204000028",
                "supplier_name": 'ООО "ВолгаКерамика"',
                "product_name": "Кирпич строительный, Нижегородская область",
                "description": "Кирпич для общестроительных работ, поставка по Нижегородской области.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 18.1,
                "currency": "RUB",
                "available_quantity": 160000,
                "quality_score": 0.62,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Нижегородская область",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.91,
                "is_active": True,
            },
            {
                "supplier_inn": "7104000033",
                "supplier_name": 'ООО "ТулаКирпич"',
                "product_name": "Кирпич керамический рядовой, Тула",
                "description": "Кирпич для общестроительных работ и внутренних стен, поставка по Туле и области.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 18.4,
                "currency": "RUB",
                "available_quantity": 120000,
                "quality_score": 0.63,
                "quality_label": "medium",
                "lead_days": 4,
                "region": "Тула",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.94,
                "is_active": True,
            },
            {
                "supplier_inn": "5004000034",
                "supplier_name": 'ООО "Подмосковная Керамика"',
                "product_name": "Кирпич строительный М125, Московская область",
                "description": "Рядовой кирпич для строительных объектов Центрального региона.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 17.4,
                "currency": "RUB",
                "available_quantity": 180000,
                "quality_score": 0.60,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Московская область",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.88,
                "is_active": True,
            },
            {
                "supplier_inn": "2504000029",
                "supplier_name": 'ООО "ПриморСтройКерамика"',
                "product_name": "Кирпич строительный, Приморский край",
                "description": "Кирпич для строительных объектов Владивостока и Приморского края.",
                "material": "керамика",
                "material_type": "brick",
                "category": "brick",
                "unit": "шт",
                "price_per_unit": 22.4,
                "currency": "RUB",
                "available_quantity": 130000,
                "quality_score": 0.64,
                "quality_label": "medium",
                "lead_days": 8,
                "region": "Приморский край",
                "use_case": "general",
                "strength_grade": "M125",
                "logistics_score": 0.90,
                "is_active": True,
            },
            {
                "supplier_inn": "7709000011",
                "supplier_name": 'ООО "БетонПоставка МСК"',
                "product_name": "Бетон B25 M350 для монолитных работ",
                "description": "Готовая бетонная смесь для фундаментов, плит и монолитного каркаса. Сертификат качества, миксеры по Москве.",
                "material": "бетон",
                "material_type": "concrete",
                "category": "concrete",
                "unit": "м³",
                "price_per_unit": 6150,
                "currency": "RUB",
                "available_quantity": 900,
                "quality_score": 0.86,
                "quality_label": "high",
                "lead_days": 2,
                "region": "Москва",
                "use_case": "monolithic_construction",
                "strength_grade": "B25",
                "concrete_class": "M350",
                "logistics_score": 0.94,
                "is_active": True,
            },
            {
                "supplier_inn": "5009000012",
                "supplier_name": 'ООО "РегионБетон"',
                "product_name": "Бетон M300 B22.5 эконом",
                "description": "Бетонная смесь для общестроительных работ и фундаментов, выгодная цена для крупных партий.",
                "material": "бетон",
                "material_type": "concrete",
                "category": "concrete",
                "unit": "м³",
                "price_per_unit": 5650,
                "currency": "RUB",
                "available_quantity": 650,
                "quality_score": 0.72,
                "quality_label": "medium",
                "lead_days": 4,
                "region": "Московская область",
                "use_case": "monolithic_construction",
                "strength_grade": "B22.5",
                "concrete_class": "M300",
                "logistics_score": 0.86,
                "is_active": True,
            },
            {
                "supplier_inn": "7709000018",
                "supplier_name": 'ООО "ЦементСнаб МСК"',
                "product_name": "Портландцемент М500 в мешках",
                "description": "Цемент для строительных растворов, фундаментов и общестроительных работ. Поставка мешками и тоннами.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 8200,
                "currency": "RUB",
                "available_quantity": 400,
                "quality_score": 0.81,
                "quality_label": "high",
                "lead_days": 4,
                "region": "Москва",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.88,
                "is_active": True,
            },
            {
                "supplier_inn": "6209000019",
                "supplier_name": 'ООО "РегионЦемент"',
                "product_name": "Цемент М400 навалом и в мешках",
                "description": "Стандартный цемент М400 для кладочных и бетонных работ, региональная доставка.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 7600,
                "currency": "RUB",
                "available_quantity": 260,
                "quality_score": 0.72,
                "quality_label": "medium",
                "lead_days": 6,
                "region": "Рязань",
                "use_case": "dry_mix",
                "strength_grade": "M400",
                "logistics_score": 0.74,
                "is_active": True,
            },
            {
                "supplier_inn": "7009000026",
                "supplier_name": 'ООО "ТомскЦемент"',
                "product_name": "Цемент М500, Томская область",
                "description": "Цемент М500 для строительных смесей и бетонных работ, региональная поставка по Томску.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 7900,
                "currency": "RUB",
                "available_quantity": 180,
                "quality_score": 0.78,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Томская область",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.92,
                "is_active": True,
            },
            {
                "supplier_inn": "4909000027",
                "supplier_name": 'ООО "МагаданЦементСнаб"',
                "product_name": "Цемент М500 для северных объектов",
                "description": "Цемент в мешках и биг-бэгах для Магаданской области, поставка с учетом северной логистики.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 9600,
                "currency": "RUB",
                "available_quantity": 120,
                "quality_score": 0.80,
                "quality_label": "high",
                "lead_days": 10,
                "region": "Магаданская область",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.89,
                "is_active": True,
            },
            {
                "supplier_inn": "5209000030",
                "supplier_name": 'ООО "ВолгаЦемент"',
                "product_name": "Цемент М500, Нижегородская область",
                "description": "Цемент для строительных смесей и бетонных работ, поставка по Нижегородской области.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 7800,
                "currency": "RUB",
                "available_quantity": 220,
                "quality_score": 0.77,
                "quality_label": "medium",
                "lead_days": 5,
                "region": "Нижегородская область",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.92,
                "is_active": True,
            },
            {
                "supplier_inn": "7109000035",
                "supplier_name": 'ООО "ТулаЦементСнаб"',
                "product_name": "Цемент М500, склад Тула",
                "description": "Цемент М500 для строительных смесей и бетонных работ, доставка по Туле и области.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 8050,
                "currency": "RUB",
                "available_quantity": 160,
                "quality_score": 0.78,
                "quality_label": "medium",
                "lead_days": 4,
                "region": "Тула",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.94,
                "is_active": True,
            },
            {
                "supplier_inn": "2509000031",
                "supplier_name": 'ООО "ПриморЦемент"',
                "product_name": "Цемент М500, Приморский край",
                "description": "Цемент для объектов Владивостока и Приморского края, региональная доставка.",
                "material": "цемент",
                "material_type": "cement",
                "category": "cement",
                "unit": "т",
                "price_per_unit": 8900,
                "currency": "RUB",
                "available_quantity": 150,
                "quality_score": 0.79,
                "quality_label": "medium",
                "lead_days": 8,
                "region": "Приморский край",
                "use_case": "dry_mix",
                "strength_grade": "M500",
                "logistics_score": 0.91,
                "is_active": True,
            },
            {
                "supplier_inn": "7709000013",
                "supplier_name": 'ООО "Пиломатериалы Север"',
                "product_name": "Доска обрезная сухая 50x150",
                "description": "Сухие пиломатериалы для каркаса, стропильной системы и опалубки. Камерная сушка.",
                "material": "дерево",
                "material_type": "lumber",
                "category": "lumber",
                "unit": "м³",
                "price_per_unit": 18500,
                "currency": "RUB",
                "available_quantity": 240,
                "quality_score": 0.82,
                "quality_label": "high",
                "lead_days": 5,
                "region": "Москва",
                "use_case": "wood_structures",
                "section": "50x150",
                "drying": "kiln_dried",
                "logistics_score": 0.88,
                "is_active": True,
            },
            {
                "supplier_inn": "5209000014",
                "supplier_name": 'ООО "ВолгаЛес Комплект"',
                "product_name": "Брус и доска для опалубки",
                "description": "Бюджетные доски и брус для временных конструкций, опалубки и черновых работ.",
                "material": "дерево",
                "material_type": "lumber",
                "category": "lumber",
                "unit": "м³",
                "price_per_unit": 14900,
                "currency": "RUB",
                "available_quantity": 320,
                "quality_score": 0.62,
                "quality_label": "medium",
                "lead_days": 8,
                "region": "Нижний Новгород",
                "use_case": "wood_structures",
                "section": "50x100",
                "logistics_score": 0.72,
                "is_active": True,
            },
            {
                "supplier_inn": "7709000015",
                "supplier_name": 'ООО "Металлопрокат Про"',
                "product_name": "Лист стальной Ст3 4 мм",
                "description": "Листовой металл и металлопрокат для строительных металлоконструкций.",
                "material": "сталь",
                "material_type": "metal",
                "category": "metal",
                "unit": "т",
                "price_per_unit": 74200,
                "currency": "RUB",
                "available_quantity": 140,
                "quality_score": 0.80,
                "quality_label": "high",
                "lead_days": 4,
                "region": "Москва",
                "use_case": "metal_structures",
                "steel_grade": "Ст3",
                "logistics_score": 0.90,
                "is_active": True,
            },
            {
                "supplier_inn": "7809000016",
                "supplier_name": 'ООО "Северный Металл"',
                "product_name": "Металлопрокат 09Г2С для ответственных конструкций",
                "description": "Швеллер, уголок и лист 09Г2С для несущих металлоконструкций.",
                "material": "сталь",
                "material_type": "metal",
                "category": "metal",
                "unit": "т",
                "price_per_unit": 79500,
                "currency": "RUB",
                "available_quantity": 110,
                "quality_score": 0.88,
                "quality_label": "high",
                "lead_days": 6,
                "region": "Санкт-Петербург",
                "use_case": "metal_structures",
                "steel_grade": "09Г2С",
                "logistics_score": 0.78,
                "is_active": True,
            },
            {
                "supplier_inn": "7709000017",
                "supplier_name": 'ООО "ТрубКомплект"',
                "product_name": "Труба профильная стальная 60x40",
                "description": "Профильная труба для каркасов, ограждений и инженерных конструкций.",
                "material": "сталь",
                "material_type": "pipe",
                "category": "pipe",
                "unit": "м",
                "price_per_unit": 420,
                "currency": "RUB",
                "available_quantity": 6500,
                "quality_score": 0.76,
                "quality_label": "medium",
                "lead_days": 3,
                "region": "Москва",
                "use_case": "utility_networks",
                "section": "60x40",
                "steel_grade": "Ст3",
                "logistics_score": 0.91,
                "is_active": True,
            },
        ]
        return normalize_supplier_offers(pd.DataFrame(demo_rows), source_file="built_in_construction_demo")
    return parse_supplier_offer_files([path])


def save_offers_catalog(df: pd.DataFrame, path: Path | None = None) -> Path:
    target = path or CFG.supplier_offers_csv
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
