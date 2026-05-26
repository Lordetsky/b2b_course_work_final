from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProcurementItem:
    item_id: str
    item_name: str
    material_type: str
    quantity: float
    unit: str
    quality_tier: str | None = None
    use_case: str | None = None
    required_properties: dict[str, Any] = field(default_factory=dict)
    optional_properties: dict[str, Any] = field(default_factory=dict)
    priority: str = "medium"
    missing_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedProcurementRequest:
    project_type: str | None
    region: str | None
    budget: float | None
    deadline: int | None
    items: list[ProcurementItem] = field(default_factory=list)
    allow_split_strategy: bool = True
    preferred_strategy: str = "balanced"
    raw_request: str = ""
    missing_information: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["items"] = [item.to_dict() for item in self.items]
        return payload


@dataclass
class SupplierOffer:
    offer_id: str
    supplier_name: str
    supplier_inn: str
    offer_title: str
    offer_description: str
    material_type: str
    category: str
    region: str
    price: float | None
    unit: str
    available_quantity: float | None
    delivery_days: float | None
    quality_tier: str | None
    quality_score: float | None
    logistics_score: float | None
    material_properties: dict[str, Any] = field(default_factory=dict)
    text_relevance_score: float | None = None
    matching_score: float | None = None
    why_matched: str = ""
    is_active: bool = True
    is_proxy_offer: bool = False
    source: str = ""
    missing_properties: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProcurementAllocation:
    item_id: str
    item_name: str
    supplier_name: str
    supplier_inn: str
    offer_id: str
    offer_title: str
    allocated_quantity: float
    unit: str
    unit_price: float | None
    estimated_subtotal: float | None
    delivery_days: float | None
    quality_score: float | None
    logistics_score: float | None
    reason: str
    material_properties: dict[str, Any] = field(default_factory=dict)
    risk_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProcurementPlan:
    strategy: str
    strategy_label: str
    allocations: list[ProcurementAllocation] = field(default_factory=list)
    total_estimated_cost: float | None = None
    average_delivery_days: float | None = None
    average_quality_score: float | None = None
    logistics_score: float | None = None
    supplier_count: int = 0
    split_strategy_used: bool = False
    main_tradeoff: str = ""
    risk_flags: list[str] = field(default_factory=list)
    confidence_level: str = "medium"
    missing_information: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allocations"] = [allocation.to_dict() for allocation in self.allocations]
        return payload


@dataclass
class CopilotExplanation:
    short_recommendation: str
    why_strategy_selected: str
    why_suppliers_selected: str
    quantity_allocation_explanation: str
    tradeoffs: str
    risk_flags: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    next_clarifications: list[str] = field(default_factory=list)
    confidence_level: str = "medium"
    full_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
