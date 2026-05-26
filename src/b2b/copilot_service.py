from __future__ import annotations

import json
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from .procurement_copilot import (
    ProcurementStrategyEngine,
    normalize_supplier_offers,
    parse_user_query_rules,
)
from .procurement_models import (
    CopilotExplanation,
    ParsedProcurementRequest,
    ProcurementAllocation,
    ProcurementItem,
    ProcurementPlan,
    SupplierOffer,
)
from .retrieval_service import DATA_SOURCE_DEMO, build_source_snapshot
from .scoring import matching_mode_weights, strategy_weights
from .text_utils import normalize_text as _normalize_text
from .text_utils import safe_float_or_none

logger = logging.getLogger(__name__)


STRATEGY_LABELS = {
    "balanced": "Сбалансированная стратегия",
    "cheapest": "Минимальная цена",
    "fastest": "Самая быстрая доставка",
    "highest_quality": "Максимальное качество",
    "split_strategy": "Разделить закупку между несколькими поставщиками",
}

MATCHING_MODE_LABELS = {
    "semantic": "По смысловому совпадению с запросом",
    "keyword": "По ключевым словам и описанию",
    "history": "По похожим закупкам других заказчиков",
    "mixed": "Смешанный подбор: текст + история",
    "popular": "Популярные поставщики",
}

QUALITY_TIER_TO_THRESHOLD = {
    "budget": "low",
    "standard": "medium",
    "premium": "high",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

PROJECT_TYPE_PATTERNS = {
    "residential_complex": ["жил", "residential complex", "жк"],
    "industrial_construction": ["завод", "industrial", "производств"],
    "general_construction": ["стро", "construction", "объект"],
}

MAX_REQUEST_TEXT_LENGTH: int = 2000


class RequestTooLongError(ValueError):
    pass

REGION_PATTERN = re.compile(
    r"(?:в|по)\s+(москв[аеуы]|московской области|санкт-петербург[еау]?|спб|казан[ьи]|екатеринбург[еау]?|новосибирск[еау]?|краснодар[еау]?|нижн(?:ем|ий) новгород[еау]?)",
    re.IGNORECASE,
)

BUDGET_PATTERN = re.compile(r"(?:бюджет|budget)\D{0,12}(\d[\d\s.,]*)", re.IGNORECASE)
DEADLINE_PATTERN = re.compile(r"(?:до|deadline|срок)[^\d]{0,10}(\d{1,3})\s*(?:дн|day)", re.IGNORECASE)
REBAR_PATTERN = re.compile(
    r"(?:арматур[аыуы]?|rebar)[^.\n]{0,40}?(\d[\d\s.,]*)\s*(?:тонн|тонны|тонна|т|tons?)|(\d[\d\s.,]*)\s*(?:тонн|тонны|тонна|т|tons?)\s+(?:арматур[аыуы]?|rebar)",
    re.IGNORECASE,
)
BRICK_PATTERN = re.compile(
    r"(\d[\d\s.,]*)\s*(?:штук|шт|pieces?)\s+(?:кирпич(?:ей|и)?|brick[s]?)|(?:кирпич(?:ей|и)?|brick[s]?)[^.\n]{0,40}?(\d[\d\s.,]*)\s*(?:штук|шт|pieces?)",
    re.IGNORECASE,
)


def _safe_float(value: Any) -> float | None:
    return safe_float_or_none(value)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _normalize_text(value).replace("ё", "е"))
    return slug.strip("_") or "item"


def _project_type(text: str) -> str | None:
    text_l = _normalize_text(text)
    for project_type, patterns in PROJECT_TYPE_PATTERNS.items():
        if any(pattern in text_l for pattern in patterns):
            return project_type
    return None


def _extract_region(text: str, filters: dict[str, Any]) -> str | None:
    if filters.get("region"):
        return str(filters["region"]).strip()
    match = REGION_PATTERN.search(text or "")
    if match:
        return match.group(1).strip()
    return None


def _extract_budget(text: str, filters: dict[str, Any]) -> float | None:
    if filters.get("budget"):
        return _safe_float(filters.get("budget"))
    if filters.get("budget_max"):
        return _safe_float(filters.get("budget_max"))
    match = BUDGET_PATTERN.search(text or "")
    return _safe_float(match.group(1)) if match else None


def _extract_deadline(text: str, filters: dict[str, Any]) -> int | None:
    if filters.get("deadline_days") not in [None, ""]:
        return int(float(filters["deadline_days"]))
    match = DEADLINE_PATTERN.search(text or "")
    return int(match.group(1)) if match else None


def _parse_quantity(match: re.Match[str]) -> float | None:
    for group in match.groups():
        value = _safe_float(group)
        if value is not None:
            return value
    return None


def _extract_rebar_properties(text: str) -> dict[str, Any]:
    diameter_match = re.search(r"(\d{1,2})\s*мм", text, re.IGNORECASE)
    strength_match = re.search(r"(a\d{3}[a-zа-я]?)", text, re.IGNORECASE)
    props: dict[str, Any] = {}
    if diameter_match:
        props["diameter"] = f"{diameter_match.group(1)} мм"
    if strength_match:
        props["strength_class"] = strength_match.group(1).upper()
    return props


def _brick_item_from_match(match_text: str, quantity: float, index: int) -> ProcurementItem:
    text_l = _normalize_text(match_text)
    quality_tier = "standard"
    if any(token in text_l for token in ["бюдж", "дешев", "эконом"]):
        quality_tier = "budget"
    if any(token in text_l for token in ["преми", "качеств", "облицов", "фасад"]):
        quality_tier = "premium"

    use_case = "general"
    if any(token in text_l for token in ["внутрен", "перегород"]):
        use_case = "internal_walls"
    if any(token in text_l for token in ["фасад", "облицов"]):
        use_case = "facade"
    if any(token in text_l for token in ["несущ", "load bearing"]):
        use_case = "load_bearing"

    required_properties: dict[str, Any] = {}
    if "мороз" in text_l or "frost" in text_l:
        required_properties["frost_resistance"] = "required"
    strength_grade = re.search(r"(m\d{2,3})", text_l, re.IGNORECASE)
    if strength_grade:
        required_properties["strength_grade"] = strength_grade.group(1).upper()

    item_name = "кирпич"
    if quality_tier == "budget":
        item_name = "budget bricks"
    elif quality_tier == "premium":
        item_name = "premium frost-resistant bricks" if "frost_resistance" in required_properties else "premium bricks"

    missing_fields = []
    if "frost_resistance" in required_properties:
        missing_fields.append("exact frost resistance class")

    return ProcurementItem(
        item_id=f"brick_{index}",
        item_name=item_name,
        material_type="brick",
        quantity=quantity,
        unit="шт",
        quality_tier=quality_tier,
        use_case=use_case,
        required_properties=required_properties,
        optional_properties={},
        priority="high" if quality_tier == "premium" else "medium",
        missing_fields=missing_fields,
    )


def _extract_items(text: str) -> list[ProcurementItem]:
    if not text or not text.strip():
        return []
    items: list[ProcurementItem] = []
    text_l = _normalize_text(text)

    rebar_match = REBAR_PATTERN.search(text or "")
    if rebar_match:
        quantity = _parse_quantity(rebar_match)
        if quantity:
            quality_tier = "premium" if any(token in text_l for token in ["a500", "ответствен", "critical"]) else "standard"
            items.append(
                ProcurementItem(
                    item_id="rebar_1",
                    item_name="rebar",
                    material_type="rebar",
                    quantity=quantity,
                    unit="т",
                    quality_tier=quality_tier,
                    use_case="construction_frame",
                    required_properties=_extract_rebar_properties(text),
                    optional_properties={},
                    priority="high",
                    missing_fields=[],
                )
            )

    brick_matches = list(BRICK_PATTERN.finditer(text or ""))
    segmented_bricks: list[ProcurementItem] = []
    for index, match in enumerate(brick_matches, start=1):
        quantity = _parse_quantity(match)
        if quantity is None:
            continue
        window = text[max(match.start() - 60, 0): min(match.end() + 90, len(text))]
        segmented_bricks.append(_brick_item_from_match(window, quantity, index))

    if "кирпич" in text_l or "brick" in text_l:
        clauses = [chunk.strip() for chunk in re.split(r"[.!?;\n]|,\s*", text) if chunk.strip()]
        for clause in clauses:
            if not re.search(r"\d", clause):
                continue
            clause_l = _normalize_text(clause)
            if not any(token in clause_l for token in ["внутрен", "фасад", "облицов", "мороз", "бюдж", "преми"]):
                continue
            quantity_match = re.search(r"(\d[\d\s.,]*)", clause)
            quantity = _safe_float(quantity_match.group(1)) if quantity_match else None
            if quantity is None:
                continue
            segmented_bricks.append(_brick_item_from_match(clause, quantity, len(segmented_bricks) + 1))

    if segmented_bricks:
        total_generic = max((item.quantity for item in segmented_bricks if item.use_case == "general"), default=0.0)
        specialized = [item for item in segmented_bricks if item.use_case != "general" or item.quality_tier != "standard"]
        specialized_qty = sum(item.quantity for item in specialized)
        if specialized and total_generic and total_generic >= specialized_qty:
            items.extend(specialized)
        else:
            items.extend(segmented_bricks)

    if items:
        deduped: list[ProcurementItem] = []
        seen: set[tuple[str, float, str, str | None]] = set()
        for item in items:
            key = (item.material_type, round(item.quantity, 6), item.quality_tier or "", item.use_case or "")
            if key not in seen:
                deduped.append(item)
                seen.add(key)
        brick_items = [item for item in deduped if item.material_type == "brick"]
        if len(brick_items) >= 3:
            largest = max(brick_items, key=lambda item: item.quantity)
            smaller_sum = sum(item.quantity for item in brick_items if item.item_id != largest.item_id)
            if smaller_sum >= largest.quantity * 0.95:
                deduped = [item for item in deduped if item.item_id != largest.item_id]
        return deduped

    parsed = parse_user_query_rules(text)
    quantity = float(parsed.get("quantity") or 100.0)
    material_type = (parsed.get("product_types") or parsed.get("materials") or ["general procurement"])[0]
    return [
        ProcurementItem(
            item_id=f"{_slugify(material_type)}_1",
            item_name=material_type,
            material_type=material_type,
            quantity=quantity,
            unit=str(parsed.get("unit") or "шт"),
            quality_tier={"low": "budget", "medium": "standard", "high": "premium"}.get(parsed.get("quality_threshold"), "standard"),
            use_case="general",
            required_properties={},
            optional_properties={},
            priority="medium",
            missing_fields=list(parsed.get("missing_fields", [])),
        )
    ]


def parse_complex_procurement_request(
    request_text: str,
    optional_filters: dict[str, Any] | None = None,
) -> ParsedProcurementRequest:
    if request_text and len(request_text) > MAX_REQUEST_TEXT_LENGTH:
        raise RequestTooLongError(
            f"Request text is {len(request_text)} chars; "
            f"maximum is {MAX_REQUEST_TEXT_LENGTH}."
        )
    filters = dict(optional_filters or {})
    items = _extract_items(request_text)
    missing_information: list[str] = []
    if not items:
        missing_information.append("procurement items")
    if not _extract_region(request_text, filters):
        missing_information.append("region")
    if _extract_deadline(request_text, filters) is None:
        missing_information.append("deadline")

    return ParsedProcurementRequest(
        project_type=_project_type(request_text),
        region=_extract_region(request_text, filters),
        budget=_extract_budget(request_text, filters),
        deadline=_extract_deadline(request_text, filters),
        items=items,
        allow_split_strategy=bool(filters.get("allow_split_strategy", True)),
        preferred_strategy=str(filters.get("priority") or "balanced"),
        raw_request=str(request_text or "").strip(),
        missing_information=missing_information,
    )


def parse_procurement_request(request_text: str, filters: dict[str, Any]) -> dict[str, Any]:
    return parse_complex_procurement_request(request_text, filters).to_dict()


def _catalog_from_snapshot(snapshot: dict[str, Any] | None, data_source: str) -> pd.DataFrame:
    source_snapshot = snapshot or build_source_snapshot(data_source or DATA_SOURCE_DEMO)
    catalog = source_snapshot.get("procurement_catalog", pd.DataFrame()).copy()
    if catalog.empty:
        return catalog
    if "is_active" in catalog.columns:
        catalog = catalog[catalog["is_active"].fillna(True).astype(bool)].copy()
    return normalize_supplier_offers(catalog)


def _item_query_text(item: ProcurementItem) -> str:
    parts = [item.item_name, item.material_type]
    if item.use_case:
        parts.append(item.use_case.replace("_", " "))
    if item.quality_tier:
        parts.append(item.quality_tier)
    for key, value in item.required_properties.items():
        parts.append(f"{key} {value}")
    return " ".join(part for part in parts if part)


def _item_request(item: ProcurementItem, region: str | None = None, deadline: int | None = None) -> dict[str, Any]:
    quality_threshold = QUALITY_TIER_TO_THRESHOLD.get(str(item.quality_tier or "standard").lower(), "medium")
    product_types = ["арматура"] if item.material_type == "rebar" else ["кирпич"] if item.material_type == "brick" else [item.item_name]
    materials = ["сталь"] if item.material_type == "rebar" else ["керамика"] if item.material_type == "brick" else [item.material_type]
    return {
        "quantity": float(item.quantity),
        "unit": item.unit,
        "product_types": product_types,
        "materials": materials,
        "quality_threshold": quality_threshold,
        "delivery_region": region or "",
        "max_lead_days": deadline,
    }


def _material_properties_from_row(row: pd.Series) -> dict[str, Any]:
    base: dict[str, Any] = {}
    raw_json = row.get("material_properties_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            base.update(json.loads(raw_json))
        except json.JSONDecodeError:
            pass
    for field in ["material_type", "use_case", "frost_resistance", "strength_grade", "diameter", "strength_class"]:
        value = row.get(field)
        if value not in [None, "", np.nan]:
            base[field] = value
    return base


def _property_match_score(item: ProcurementItem, material_properties: dict[str, Any]) -> tuple[float, list[str]]:
    if not item.required_properties:
        return 1.0, []
    matched = 0
    missing: list[str] = []
    for key, required_value in item.required_properties.items():
        actual_value = material_properties.get(key)
        if actual_value in [None, ""]:
            missing.append(key)
            continue
        if str(required_value).lower() == "required":
            matched += 1
            continue
        if str(required_value).lower() in str(actual_value).lower():
            matched += 1
        else:
            missing.append(key)
    return matched / max(len(item.required_properties), 1), missing


def _default_logistics_score(row: pd.Series, requested_region: str | None) -> float:
    value = _safe_float(row.get("logistics_score"))
    if value is not None:
        return max(min(value, 1.0), 0.0)
    if requested_region and requested_region.strip():
        return 0.92 if _normalize_text(requested_region) == _normalize_text(row.get("region")) else 0.62
    return 0.55


def _quality_score(row: pd.Series) -> float:
    numeric = _safe_float(row.get("quality_score"))
    if numeric is not None:
        return max(min(numeric, 1.0), 0.0)
    label = _normalize_text(row.get("quality_label"))
    if label in {"high", "premium"}:
        return 0.88
    if label in {"low", "budget"}:
        return 0.52
    return 0.68


def _quality_tier(row: pd.Series) -> str:
    label = _normalize_text(row.get("quality_label"))
    if label in {"low", "budget"}:
        return "budget"
    if label in {"high", "premium"}:
        return "premium"
    return "standard"


def retrieve_suppliers_for_item(
    item: ProcurementItem,
    data_source: str,
    top_k: int,
    snapshot: dict[str, Any] | None = None,
    region: str | None = None,
    deadline: int | None = None,
) -> list[SupplierOffer]:
    catalog = _catalog_from_snapshot(snapshot, data_source)
    if catalog.empty:
        return []

    engine = ProcurementStrategyEngine(purchases=pd.DataFrame(), supplier_offers=catalog, use_llm=False)
    query_text = _item_query_text(item)
    request = _item_request(item, region=region, deadline=deadline)
    candidates = engine.search_offers(query_text, request, top_k=max(top_k * 5, 40))
    if candidates.empty:
        candidates = catalog.copy()

    if item.material_type:
        mask = (
            candidates.get("material_type", pd.Series(dtype=str)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
            | candidates.get("category", pd.Series(dtype=str)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
            | candidates["product_name"].fillna("").astype(str).str.contains(item.material_type, case=False, na=False)
        )
        if mask.any():
            candidates = candidates[mask].copy()

    offers: list[SupplierOffer] = []
    for _, row in candidates.head(max(top_k * 3, 12)).iterrows():
        material_properties = _material_properties_from_row(row)
        property_score, missing_properties = _property_match_score(item, material_properties)
        offers.append(
            SupplierOffer(
                offer_id=str(row.get("offer_id", "")),
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_title=str(row.get("offer_title") or row.get("product_name", "")),
                offer_description=str(row.get("offer_description") or row.get("description", "")),
                material_type=str(row.get("material_type") or row.get("category") or item.material_type),
                category=str(row.get("category") or row.get("material") or item.material_type),
                region=str(row.get("region", "")),
                price=_safe_float(row.get("price") if "price" in row else row.get("price_per_unit")),
                unit=str(row.get("unit", "")),
                available_quantity=_safe_float(row.get("available_quantity")) or float(item.quantity),
                delivery_days=_safe_float(row.get("delivery_days") if "delivery_days" in row else row.get("lead_days")),
                quality_tier=_quality_tier(row),
                quality_score=_quality_score(row),
                logistics_score=_default_logistics_score(row, region),
                material_properties=material_properties,
                text_relevance_score=float(row.get("text_score", 0.0) or row.get("text_relevance_score", 0.0)),
                why_matched="",
                is_active=bool(row.get("is_active", True)),
                is_proxy_offer=bool(row.get("is_proxy_offer", False)),
                source=str(row.get("source") or row.get("source_file") or data_source),
                missing_properties=missing_properties,
            )
        )
    return offers


def _normalize_offer_frame(supplier_offers: list[SupplierOffer] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(supplier_offers, pd.DataFrame):
        df = supplier_offers.copy()
    else:
        df = pd.DataFrame([offer.to_dict() if hasattr(offer, "to_dict") else offer for offer in supplier_offers])
    if df.empty:
        return df
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["delivery_days"] = pd.to_numeric(df["delivery_days"], errors="coerce")
    df["quality_score"] = pd.to_numeric(df["quality_score"], errors="coerce")
    df["logistics_score"] = pd.to_numeric(df["logistics_score"], errors="coerce")
    df["text_relevance_score"] = pd.to_numeric(df["text_relevance_score"], errors="coerce").fillna(0.0)
    df["available_quantity"] = pd.to_numeric(df["available_quantity"], errors="coerce")
    return df


def _score_components(df: pd.DataFrame, item: ProcurementItem) -> pd.DataFrame:
    scored = df.copy()
    priced = scored["price"].dropna()
    delivered = scored["delivery_days"].dropna()
    available = scored["available_quantity"].dropna()

    min_price = float(priced.min()) if not priced.empty else 0.0
    max_price = float(priced.max()) if not priced.empty else 1.0
    min_delivery = float(delivered.min()) if not delivered.empty else 0.0
    max_delivery = float(delivered.max()) if not delivered.empty else 1.0
    max_available = float(available.max()) if not available.empty else max(float(item.quantity), 1.0)

    price_range = max(max_price - min_price, 1e-9)
    delivery_range = max(max_delivery - min_delivery, 1e-9)

    scored["price_score"] = scored["price"].map(
        lambda value: 0.5 if pd.isna(value) else max(0.0, min(1.0, 1.0 - ((float(value) - min_price) / price_range)))
    )
    scored["delivery_score"] = scored["delivery_days"].map(
        lambda value: 0.5 if pd.isna(value) else max(0.0, min(1.0, 1.0 - ((float(value) - min_delivery) / delivery_range)))
    )
    scored["availability_score"] = scored["available_quantity"].map(
        lambda value: 0.4 if pd.isna(value) else max(0.0, min(1.0, float(value) / max(max_available, 1.0)))
    )
    property_scores = []
    missing_lists: list[list[str]] = []
    for _, row in scored.iterrows():
        score, missing = _property_match_score(item, row.get("material_properties") or {})
        property_scores.append(score)
        missing_lists.append(missing)
    scored["property_match_score"] = property_scores
    scored["missing_properties"] = missing_lists
    scored["effective_quality_score"] = (
        0.7 * scored["quality_score"].fillna(0.6) + 0.3 * scored["property_match_score"].fillna(0.0)
    ).clip(0, 1)
    return scored


def _matching_mode_key(matching_mode: str) -> str:
    text = _normalize_text(matching_mode)
    label_to_key = { _normalize_text(label): key for key, label in MATCHING_MODE_LABELS.items() }
    return label_to_key.get(text, text if text in MATCHING_MODE_LABELS else "mixed")


def rank_suppliers_for_item(
    item: ProcurementItem,
    supplier_offers: list[SupplierOffer] | pd.DataFrame,
    matching_mode: str,
) -> list[SupplierOffer]:
    df = _normalize_offer_frame(supplier_offers)
    if df.empty:
        return []
    scored = _score_components(df, item)
    mode = _matching_mode_key(matching_mode)

    scored["history_signal"] = (
        scored["source"].fillna("").astype(str)
        .map(lambda value: 0.35 if "proxy" in value.lower() else 0.75)
    )
    scored["logistics_score"] = scored["logistics_score"].fillna(0.55)

    weights = matching_mode_weights(mode)
    scored["matching_score"] = 0.0
    for column, weight in weights.items():
        if column in scored.columns:
            scored["matching_score"] += weight * pd.to_numeric(scored[column], errors="coerce").fillna(0.0)

    reasons: list[str] = []
    for _, row in scored.iterrows():
        row_reasons = []
        if float(row.get("property_match_score", 0.0) or 0.0) >= 0.99 and item.required_properties:
            row_reasons.append("matches required material properties")
        elif float(row.get("property_match_score", 0.0) or 0.0) > 0:
            row_reasons.append("partially matches required properties")
        if float(row.get("price_score", 0.0) or 0.0) >= 0.75:
            row_reasons.append("price is attractive versus alternatives")
        if float(row.get("delivery_score", 0.0) or 0.0) >= 0.75:
            row_reasons.append("short delivery window")
        if float(row.get("effective_quality_score", 0.0) or 0.0) >= 0.8:
            row_reasons.append("higher quality profile")
        if float(row.get("logistics_score", 0.0) or 0.0) >= 0.8:
            row_reasons.append("strong logistics fit")
        reasons.append(", ".join(row_reasons[:3]) or "selected by blended retrieval signals")
    scored["why_matched"] = reasons

    scored = scored.sort_values(
        ["matching_score", "effective_quality_score", "price_score"],
        ascending=False,
    ).reset_index(drop=True)

    ranked: list[SupplierOffer] = []
    for _, row in scored.iterrows():
        ranked.append(
            SupplierOffer(
                offer_id=str(row.get("offer_id", "")),
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_title=str(row.get("offer_title", "")),
                offer_description=str(row.get("offer_description", "")),
                material_type=str(row.get("material_type", "")),
                category=str(row.get("category", "")),
                region=str(row.get("region", "")),
                price=_safe_float(row.get("price")),
                unit=str(row.get("unit", "")),
                available_quantity=_safe_float(row.get("available_quantity")),
                delivery_days=_safe_float(row.get("delivery_days")),
                quality_tier=str(row.get("quality_tier") or "standard"),
                quality_score=_safe_float(row.get("effective_quality_score")),
                logistics_score=_safe_float(row.get("logistics_score")),
                material_properties=row.get("material_properties") or {},
                text_relevance_score=float(row.get("text_relevance_score", 0.0) or 0.0),
                matching_score=float(row.get("matching_score", 0.0) or 0.0),
                why_matched=str(row.get("why_matched", "")),
                is_active=bool(row.get("is_active", True)),
                is_proxy_offer=bool(row.get("is_proxy_offer", False)),
                source=str(row.get("source", "")),
                missing_properties=list(row.get("missing_properties") or []),
            )
        )
    return ranked


def _strategy_weights(strategy: str) -> dict[str, float]:
    return dict(strategy_weights(strategy))


def _score_for_strategy(scored: pd.DataFrame, strategy: str) -> pd.DataFrame:
    out = scored.copy()
    weights = _strategy_weights(strategy)
    out["strategy_score"] = 0.0
    for column, weight in weights.items():
        if column not in out.columns:
            continue
        out["strategy_score"] += weight * pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    return out.sort_values(["strategy_score", "matching_score"], ascending=False).reset_index(drop=True)


def _allocation_reason(strategy: str, row: pd.Series, item: ProcurementItem) -> str:
    emphasis = {
        "balanced": "balances price, delivery, quality and logistics",
        "cheapest": "keeps total cost down",
        "fastest": "reduces delivery risk",
        "highest_quality": "prioritizes quality and property fit",
        "split_strategy": "shares volume to reduce concentration risk",
    }.get(strategy, "supports the selected strategy")
    if item.use_case:
        return f"{emphasis}; suitable for {item.use_case.replace('_', ' ')}."
    return emphasis + "."


def _row_risk_flags(item: ProcurementItem, row: pd.Series, price_median: float | None) -> list[str]:
    flags: list[str] = []
    props = row.get("material_properties") or {}
    if item.required_properties.get("frost_resistance") and not props.get("frost_resistance"):
        flags.append("missing frost resistance data")
    if item.material_type == "brick" and not props.get("strength_grade"):
        flags.append("missing strength grade")
    if item.material_type == "rebar" and not props.get("strength_class"):
        flags.append("missing strength class")
    if pd.isna(row.get("quality_score")):
        flags.append("missing quality score")
    if _safe_float(row.get("delivery_days")) and float(row["delivery_days"]) > 14:
        flags.append("high delivery time")
    if price_median is not None and _safe_float(row.get("price")) and float(row["price"]) > price_median * 1.15:
        flags.append("high price compared to alternatives")
    if _safe_float(row.get("logistics_score")) is not None and float(row["logistics_score"]) < 0.55:
        flags.append("weak logistics score")
    if bool(row.get("is_proxy_offer", False)):
        flags.append("result based on proxy historical contract data")
    if float(row.get("property_match_score", 0.0) or 0.0) < 0.99 and item.required_properties:
        flags.append("no supplier found for exact material requirements")
    return list(dict.fromkeys(flags))


def _allocate_item(
    item: ProcurementItem,
    ranked_supplier_offers: list[SupplierOffer] | pd.DataFrame,
    strategy: str,
    allow_split: bool,
) -> tuple[list[ProcurementAllocation], list[str]]:
    df = _normalize_offer_frame(ranked_supplier_offers)
    if df.empty:
        return [], ["no supplier found for exact material requirements"]
    scored = _score_components(df, item)
    scored["matching_score"] = pd.to_numeric(scored.get("matching_score"), errors="coerce").fillna(0.0)
    if strategy == "highest_quality" and (scored["property_match_score"] >= 0.99).any():
        scored = scored[scored["property_match_score"] >= 0.99].copy()
    scored = _score_for_strategy(scored, strategy)

    demand = float(item.quantity)
    remaining = demand
    split_allowed = allow_split or strategy == "split_strategy"
    max_primary_share = 0.65 if strategy == "split_strategy" else 0.80
    shortlist = scored.head(6).copy()
    price_candidates = scored["price"].dropna()
    price_median = float(price_candidates.median()) if not price_candidates.empty else None

    allocations: list[ProcurementAllocation] = []
    for index, (_, row) in enumerate(shortlist.iterrows()):
        if remaining <= 1e-9:
            break
        available = float(row.get("available_quantity") or demand)
        cap = available
        if not split_allowed and allocations:
            break
        if split_allowed and index == 0 and len(shortlist) > 1:
            cap = min(cap, demand * max_primary_share)
        allocated = min(remaining, cap)
        if allocated <= 1e-9:
            continue
        unit_price = _safe_float(row.get("price"))
        subtotal = allocated * unit_price if unit_price is not None else None
        allocations.append(
            ProcurementAllocation(
                item_id=item.item_id,
                item_name=item.item_name,
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_id=str(row.get("offer_id", "")),
                offer_title=str(row.get("offer_title", "")),
                allocated_quantity=round(allocated, 2),
                unit=item.unit,
                unit_price=unit_price,
                estimated_subtotal=round(subtotal, 2) if subtotal is not None else None,
                delivery_days=_safe_float(row.get("delivery_days")),
                quality_score=_safe_float(row.get("effective_quality_score") or row.get("quality_score")),
                logistics_score=_safe_float(row.get("logistics_score")),
                reason=_allocation_reason(strategy, row, item),
                material_properties=row.get("material_properties") or {},
                risk_flags=_row_risk_flags(item, row, price_median),
            )
        )
        remaining -= allocated
        if not split_allowed:
            break

    if remaining > 1e-6 and not shortlist.empty:
        row = shortlist.iloc[0]
        unit_price = _safe_float(row.get("price"))
        subtotal = remaining * unit_price if unit_price is not None else None
        if allocations:
            allocations[-1].allocated_quantity = round(allocations[-1].allocated_quantity + remaining, 2)
            if allocations[-1].estimated_subtotal is not None and subtotal is not None:
                allocations[-1].estimated_subtotal = round(allocations[-1].estimated_subtotal + subtotal, 2)
            allocations[-1].risk_flags = list(dict.fromkeys(allocations[-1].risk_flags + ["insufficient exact capacity in shortlist"]))
        else:
            allocations.append(
                ProcurementAllocation(
                    item_id=item.item_id,
                    item_name=item.item_name,
                    supplier_name=str(row.get("supplier_name", "")),
                    supplier_inn=str(row.get("supplier_inn", "")),
                    offer_id=str(row.get("offer_id", "")),
                    offer_title=str(row.get("offer_title", "")),
                    allocated_quantity=round(min(remaining, demand), 2),
                    unit=item.unit,
                    unit_price=unit_price,
                    estimated_subtotal=round(subtotal, 2) if subtotal is not None else None,
                    delivery_days=_safe_float(row.get("delivery_days")),
                    quality_score=_safe_float(row.get("effective_quality_score") or row.get("quality_score")),
                    logistics_score=_safe_float(row.get("logistics_score")),
                    reason=_allocation_reason(strategy, row, item),
                    material_properties=row.get("material_properties") or {},
                    risk_flags=["insufficient exact capacity in shortlist"],
                )
            )

    plan_risks = list(dict.fromkeys(flag for allocation in allocations for flag in allocation.risk_flags))
    return allocations, plan_risks


def _plan_confidence(items: list[ProcurementItem], allocations: list[ProcurementAllocation], risk_flags: list[str]) -> str:
    if not allocations:
        return "low"
    if not risk_flags and len(allocations) >= len(items):
        return "high"
    if len(risk_flags) <= max(len(items), 2):
        return "medium"
    return "low"


def optimize_procurement_plan(
    items: list[ProcurementItem],
    ranked_supplier_offers: dict[str, list[SupplierOffer] | pd.DataFrame],
    strategy: str,
    allow_split: bool,
) -> ProcurementPlan:
    allocations: list[ProcurementAllocation] = []
    risk_flags: list[str] = []
    missing_information: list[str] = []

    for item in items:
        item_allocations, item_risks = _allocate_item(
            item,
            ranked_supplier_offers.get(item.item_id, []),
            strategy=strategy,
            allow_split=allow_split,
        )
        allocations.extend(item_allocations)
        risk_flags.extend(item_risks)
        missing_information.extend(item.missing_fields)
        if not item_allocations:
            risk_flags.append(f"no supplier found for {item.item_name}")

    total_cost = sum(allocation.estimated_subtotal or 0.0 for allocation in allocations)
    total_quantity = sum(allocation.allocated_quantity for allocation in allocations) or 1.0
    avg_delivery = sum((allocation.delivery_days or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    avg_quality = sum((allocation.quality_score or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    logistics_score = sum((allocation.logistics_score or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    supplier_count = len({allocation.supplier_inn for allocation in allocations if allocation.supplier_inn})
    split_used = any(
        sum(1 for allocation in allocations if allocation.item_id == item.item_id) > 1
        for item in items
    )

    tradeoffs = {
        "balanced": "balanced cost, quality, delivery and logistics",
        "cheapest": "lowest cost, with possible trade-offs in quality or speed",
        "fastest": "shortest delivery time, potentially at a higher price",
        "highest_quality": "best quality and property fit, potentially at a higher price",
        "split_strategy": "reduced concentration risk by splitting across suppliers",
    }

    unique_risks = list(dict.fromkeys(risk_flags))
    return ProcurementPlan(
        strategy=strategy,
        strategy_label=STRATEGY_LABELS.get(strategy, strategy),
        allocations=allocations,
        total_estimated_cost=round(total_cost, 2),
        average_delivery_days=round(avg_delivery, 2),
        average_quality_score=round(avg_quality, 3),
        logistics_score=round(logistics_score, 3),
        supplier_count=supplier_count,
        split_strategy_used=split_used,
        main_tradeoff=tradeoffs.get(strategy, "mixed trade-off"),
        risk_flags=unique_risks,
        confidence_level=_plan_confidence(items, allocations, unique_risks),
        missing_information=list(dict.fromkeys(missing_information)),
    )


def compare_procurement_strategies(
    items: list[ProcurementItem],
    ranked_supplier_offers: dict[str, list[SupplierOffer] | pd.DataFrame],
    allow_split: bool = True,
) -> list[ProcurementPlan]:
    strategies = ["cheapest", "balanced", "fastest", "highest_quality"]
    plans = [
        optimize_procurement_plan(items, ranked_supplier_offers, strategy=strategy, allow_split=allow_split)
        for strategy in strategies
    ]
    if allow_split:
        plans.append(
            optimize_procurement_plan(items, ranked_supplier_offers, strategy="split_strategy", allow_split=True)
        )
    return plans


def generate_copilot_explanation(
    procurement_plan: ProcurementPlan,
    alternative_strategies: list[ProcurementPlan],
    parsed_request: ParsedProcurementRequest,
) -> CopilotExplanation:
    per_item_lines = []
    supplier_lines = []
    for item in parsed_request.items:
        item_allocations = [allocation for allocation in procurement_plan.allocations if allocation.item_id == item.item_id]
        if not item_allocations:
            continue
        supplier_lines.append(
            f"{item.item_name}: " + "; ".join(
                f"{allocation.supplier_name} ({allocation.allocated_quantity:g} {allocation.unit})"
                for allocation in item_allocations
            )
        )
        per_item_lines.append(
            f"{item.item_name}: " + " ".join(allocation.reason for allocation in item_allocations[:2])
        )

    alternatives = [plan for plan in alternative_strategies if plan.strategy != procurement_plan.strategy]
    cheapest = next((plan for plan in alternative_strategies if plan.strategy == "cheapest"), None)
    fastest = next((plan for plan in alternative_strategies if plan.strategy == "fastest"), None)
    quality = next((plan for plan in alternative_strategies if plan.strategy == "highest_quality"), None)

    short_recommendation = (
        f"Recommended strategy: {procurement_plan.strategy_label}. "
        f"Estimated total cost {procurement_plan.total_estimated_cost:,.0f} ₽, "
        f"average delivery {procurement_plan.average_delivery_days:.1f} days."
    ).replace(",", " ")
    why_strategy = (
        f"The selected plan gives a practical trade-off for {len(parsed_request.items)} procurement items. "
        f"Main trade-off: {procurement_plan.main_tradeoff}."
    )
    why_suppliers = " ".join(supplier_lines) if supplier_lines else "No supplier allocation could be built from the available offers."
    quantity_explanation = " ".join(per_item_lines) if per_item_lines else "Quantity allocation is limited because relevant offers are missing."
    tradeoffs = (
        f"Compared with the cheapest option ({cheapest.total_estimated_cost:,.0f} ₽) and the fastest option "
        f"({fastest.average_delivery_days:.1f} days), this plan keeps the portfolio more balanced."
        if cheapest and fastest
        else procurement_plan.main_tradeoff
    ).replace(",", " ")
    if quality is not None:
        tradeoffs += f" Highest-quality alternative reaches quality score {quality.average_quality_score:.2f}."

    next_clarifications = list(dict.fromkeys(parsed_request.missing_information + procurement_plan.missing_information))
    full_text = "\n\n".join(
        [
            short_recommendation,
            why_strategy,
            why_suppliers,
            quantity_explanation,
            tradeoffs,
            "Risk flags: " + (", ".join(procurement_plan.risk_flags) if procurement_plan.risk_flags else "none"),
            "Missing information: " + (", ".join(next_clarifications) if next_clarifications else "none"),
        ]
    )
    return CopilotExplanation(
        short_recommendation=short_recommendation,
        why_strategy_selected=why_strategy,
        why_suppliers_selected=why_suppliers,
        quantity_allocation_explanation=quantity_explanation,
        tradeoffs=tradeoffs,
        risk_flags=procurement_plan.risk_flags,
        missing_information=procurement_plan.missing_information,
        next_clarifications=next_clarifications,
        confidence_level=procurement_plan.confidence_level,
        full_text=full_text,
    )


def _strategy_table(plans: list[ProcurementPlan]) -> pd.DataFrame:
    rows = []
    for plan in plans:
        rows.append(
            {
                "strategy": plan.strategy,
                "strategy_label": plan.strategy_label,
                "total_cost": plan.total_estimated_cost,
                "avg_delivery_days": plan.average_delivery_days,
                "avg_quality_score": plan.average_quality_score,
                "logistics_score": plan.logistics_score,
                "selected_suppliers": plan.supplier_count,
                "split_strategy_used": plan.split_strategy_used,
                "main_tradeoff": plan.main_tradeoff,
                "confidence_level": plan.confidence_level,
                "risk_count": len(plan.risk_flags),
            }
        )
    return pd.DataFrame(rows)


def _recommended_plan(plans: list[ProcurementPlan], preferred_strategy: str) -> ProcurementPlan:
    by_key = {plan.strategy: plan for plan in plans}
    if preferred_strategy in by_key:
        return by_key[preferred_strategy]

    scored_rows = _strategy_table(plans)
    if scored_rows.empty:
        return ProcurementPlan(strategy="balanced", strategy_label=STRATEGY_LABELS["balanced"])
    scored_rows["total_cost"] = pd.to_numeric(scored_rows["total_cost"], errors="coerce")
    scored_rows["avg_delivery_days"] = pd.to_numeric(scored_rows["avg_delivery_days"], errors="coerce")
    scored_rows["avg_quality_score"] = pd.to_numeric(scored_rows["avg_quality_score"], errors="coerce")
    scored_rows["logistics_score"] = pd.to_numeric(scored_rows["logistics_score"], errors="coerce")

    cost_score = 1.0 - (scored_rows["total_cost"] - scored_rows["total_cost"].min()) / max(
        (scored_rows["total_cost"].max() - scored_rows["total_cost"].min()), 1e-9
    )
    lead_score = 1.0 - (scored_rows["avg_delivery_days"] - scored_rows["avg_delivery_days"].min()) / max(
        (scored_rows["avg_delivery_days"].max() - scored_rows["avg_delivery_days"].min()), 1e-9
    )
    scored_rows["recommendation_score"] = (
        0.35 * cost_score.fillna(0.5)
        + 0.25 * lead_score.fillna(0.5)
        + 0.25 * scored_rows["avg_quality_score"].fillna(0.0)
        + 0.15 * scored_rows["logistics_score"].fillna(0.0)
        - 0.03 * scored_rows["risk_count"].fillna(0.0)
    )
    top_key = scored_rows.sort_values("recommendation_score", ascending=False).iloc[0]["strategy"]
    return by_key[str(top_key)]


def run_procurement_recommendation(
    request_text: str,
    filters: dict[str, Any],
    data_source: str,
    buyer_inn: str = "7700000000",
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed_request = parse_complex_procurement_request(request_text, filters)
    matching_mode = str(filters.get("matching_mode") or "mixed")

    item_candidates: dict[str, list[dict[str, Any]]] = {}
    ranked_offers_by_item: dict[str, list[SupplierOffer]] = {}
    flattened_rows: list[dict[str, Any]] = []

    for item in parsed_request.items:
        retrieved = retrieve_suppliers_for_item(
            item,
            data_source=data_source,
            top_k=12,
            snapshot=snapshot,
            region=parsed_request.region,
            deadline=parsed_request.deadline,
        )
        ranked = rank_suppliers_for_item(item, retrieved, matching_mode=matching_mode)[:8]
        ranked_offers_by_item[item.item_id] = ranked
        item_candidates[item.item_id] = [offer.to_dict() for offer in ranked]
        for offer in ranked:
            row = offer.to_dict()
            row["item_id"] = item.item_id
            row["item_name"] = item.item_name
            flattened_rows.append(row)

    alternative_plans = compare_procurement_strategies(
        parsed_request.items,
        ranked_offers_by_item,
        allow_split=parsed_request.allow_split_strategy,
    )
    recommended = _recommended_plan(alternative_plans, parsed_request.preferred_strategy)
    explanation = generate_copilot_explanation(recommended, alternative_plans, parsed_request)
    strategy_table = _strategy_table(alternative_plans)

    parsed_request_dict = parsed_request.to_dict()
    parsed_request_dict["matching_mode"] = MATCHING_MODE_LABELS.get(_matching_mode_key(matching_mode), MATCHING_MODE_LABELS["mixed"])

    return {
        "parsed_request": parsed_request_dict,
        "parsed_items": [item.to_dict() for item in parsed_request.items],
        "item_candidates": item_candidates,
        "ranked_offers": pd.DataFrame(flattened_rows),
        "selected_strategy_result": recommended.to_dict(),
        "selected_strategy_plan": recommended.to_dict(),
        "strategy_table": strategy_table,
        "strategy_details": {plan.strategy: plan.to_dict() for plan in alternative_plans},
        "recommended_strategy_row": strategy_table[strategy_table["strategy"] == recommended.strategy].iloc[0].to_dict()
        if not strategy_table.empty and (strategy_table["strategy"] == recommended.strategy).any()
        else {
            "strategy": recommended.strategy,
            "strategy_label": recommended.strategy_label,
            "total_cost": recommended.total_estimated_cost,
            "avg_delivery_days": recommended.average_delivery_days,
            "avg_quality_score": recommended.average_quality_score,
            "logistics_score": recommended.logistics_score,
            "selected_suppliers": recommended.supplier_count,
        },
        "copilot": {
            "sections": {
                "Short recommendation": explanation.short_recommendation,
                "Why this strategy was selected": explanation.why_strategy_selected,
                "Why these suppliers were selected": explanation.why_suppliers_selected,
                "Quantity allocation explanation": explanation.quantity_allocation_explanation,
                "Trade-offs": explanation.tradeoffs,
                "What the user should clarify next": ", ".join(explanation.next_clarifications) or "No critical clarifications.",
            },
            "risk_flags": explanation.risk_flags,
            "confidence_level": explanation.confidence_level,
            "missing_information": explanation.missing_information,
            "next_clarifications": explanation.next_clarifications,
            "explanation_text": explanation.full_text,
        },
        "matching_mode_label": MATCHING_MODE_LABELS.get(_matching_mode_key(matching_mode), MATCHING_MODE_LABELS["mixed"]),
        "data_freshness_note": "live-data-ready / scheduled refresh",
        "buyer_inn": buyer_inn,
    }
