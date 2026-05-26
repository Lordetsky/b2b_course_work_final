from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

_MATCHING_MODE_WEIGHTS: dict[str, Mapping[str, float]] = {
    "semantic": MappingProxyType({
        "text_relevance_score": 0.55,
        "property_match_score": 0.20,
        "effective_quality_score": 0.15,
        "delivery_score": 0.10,
    }),
    "keyword": MappingProxyType({
        "text_relevance_score": 0.35,
        "property_match_score": 0.25,
        "price_score": 0.20,
        "effective_quality_score": 0.10,
        "delivery_score": 0.10,
    }),
    "history": MappingProxyType({
        "text_relevance_score": 0.25,
        "property_match_score": 0.20,
        "effective_quality_score": 0.20,
        "history_signal": 0.20,
        "availability_score": 0.15,
    }),
    "popular": MappingProxyType({
        "availability_score": 0.45,
        "effective_quality_score": 0.20,
        "price_score": 0.20,
        "logistics_score": 0.15,
    }),
    "mixed": MappingProxyType({
        "text_relevance_score": 0.35,
        "property_match_score": 0.25,
        "price_score": 0.15,
        "delivery_score": 0.10,
        "effective_quality_score": 0.15,
    }),
}


def matching_mode_weights(mode: str) -> Mapping[str, float]:
    return _MATCHING_MODE_WEIGHTS.get(mode, _MATCHING_MODE_WEIGHTS["mixed"])


_STRATEGY_WEIGHTS: dict[str, Mapping[str, float]] = {
    "cheapest": MappingProxyType({
        "price_score": 0.60,
        "delivery_score": 0.15,
        "effective_quality_score": 0.15,
        "logistics_score": 0.10,
    }),
    "fastest": MappingProxyType({
        "price_score": 0.10,
        "delivery_score": 0.50,
        "effective_quality_score": 0.20,
        "logistics_score": 0.20,
    }),
    "highest_quality": MappingProxyType({
        "price_score": 0.05,
        "delivery_score": 0.15,
        "effective_quality_score": 0.55,
        "logistics_score": 0.10,
        "property_match_score": 0.15,
    }),
    "split_strategy": MappingProxyType({
        "price_score": 0.25,
        "delivery_score": 0.15,
        "effective_quality_score": 0.20,
        "logistics_score": 0.20,
        "availability_score": 0.20,
    }),
    "balanced": MappingProxyType({
        "price_score": 0.35,
        "delivery_score": 0.25,
        "effective_quality_score": 0.25,
        "logistics_score": 0.15,
    }),
}


def strategy_weights(strategy: str) -> Mapping[str, float]:
    return _STRATEGY_WEIGHTS.get(strategy, _STRATEGY_WEIGHTS["balanced"])
