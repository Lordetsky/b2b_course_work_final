from __future__ import annotations

import time

import pytest

from b2b.copilot_service import (
    MAX_REQUEST_TEXT_LENGTH,
    RequestTooLongError,
    parse_complex_procurement_request,
)


def test_parse_complex_request_handles_empty_string():
    parsed = parse_complex_procurement_request("")
    assert parsed.items == []
    assert "procurement items" in parsed.missing_information


def test_parse_complex_request_handles_whitespace_only():
    parsed = parse_complex_procurement_request("   \n  \t  ")
    assert parsed.items == []


def test_parse_complex_request_rejects_inputs_above_cap():
    huge = "арматура 100 тонн " * 1000  # well above the cap
    assert len(huge) > MAX_REQUEST_TEXT_LENGTH
    with pytest.raises(RequestTooLongError):
        parse_complex_procurement_request(huge)


def test_parse_complex_request_accepts_input_exactly_at_cap():
    text = "арматура 100 тонн " * (MAX_REQUEST_TEXT_LENGTH // 20)
    text = text[:MAX_REQUEST_TEXT_LENGTH]
    parsed = parse_complex_procurement_request(text)
    assert parsed is not None


def test_parse_complex_request_redos_payload_finishes_fast():
    payload = ("1 " * 900) + "кирпич 1 шт"
    payload = payload[:MAX_REQUEST_TEXT_LENGTH]
    start = time.perf_counter()
    parse_complex_procurement_request(payload)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"Parser took {elapsed:.2f}s on bounded ReDoS payload"


def test_parse_complex_request_with_filters_overrides_region_and_budget():
    parsed = parse_complex_procurement_request(
        "кирпич 1000 штук",
        optional_filters={"region": "Казань", "budget": 250_000, "deadline_days": 14},
    )
    assert parsed.region == "Казань"
    assert parsed.budget == 250_000
    assert parsed.deadline == 14


def test_parse_complex_request_accepts_backend_aliases_for_strategy_and_split():
    parsed = parse_complex_procurement_request(
        "кирпич 1000 штук",
        optional_filters={"strategy": "cheapest", "allow_split": False},
    )
    assert parsed.preferred_strategy == "cheapest"
    assert parsed.allow_split_strategy is False
