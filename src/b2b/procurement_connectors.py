from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from .config import CFG
from .io_marker import read_marker_export, read_marker_report_metadata
from .live_normalization import make_external_key, safe_parse_date, safe_parse_price
from .preprocess_marker import normalize_marker_purchases
from .procurement_copilot import normalize_supplier_offers
from .settings import get_settings

logger = logging.getLogger(__name__)


_ALLOWED_SCHEMES_DEFAULT = frozenset({"https"})
_DEFAULT_TIMEOUT_SECONDS = 10


class OutboundRequestError(RuntimeError):
    pass


def _allowed_schemes() -> frozenset[str]:
    if get_settings().http_allow_insecure:
        return frozenset({"https", "http"})
    return _ALLOWED_SCHEMES_DEFAULT


def _ensure_safe_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in _allowed_schemes():
        raise OutboundRequestError(
            f"Disallowed URL scheme: {parsed.scheme!r}. "
            "Set B2B_HTTP_ALLOW_INSECURE=true if you really need http://."
        )
    host = parsed.hostname
    if not host:
        raise OutboundRequestError("Missing hostname in outbound URL.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise OutboundRequestError(f"DNS resolution failed for {host}: {exc}") from exc
    for _family, _type, _proto, _canon, sockaddr in infos:
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise OutboundRequestError(
                f"Outbound URL resolves to a non-public address ({ip}); blocked by SSRF guard."
            )


def _first_non_empty(record: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in [None, "", [], {}] and not pd.isna(value):
            return value
    return None


def _json_request(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
) -> Any:
    _ensure_safe_url(url)
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        final_url = response.geturl()
        if final_url != url:
            try:
                _ensure_safe_url(final_url)
            except OutboundRequestError as exc:
                raise OutboundRequestError(
                    f"Redirect target rejected: {final_url} ({exc})"
                ) from exc
        return json.loads(response.read().decode("utf-8"))


class ProcurementDataConnector:
    def fetch_records(self) -> list[dict]:
        raise NotImplementedError


class ClearspendingConnector(ProcurementDataConnector):
    def __init__(
        self,
        base_url: str | None = None,
        records_path: str | None = None,
        timeout: int = 60,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url if base_url is not None else settings.clearspending_base_url).strip()
        self.records_path = (records_path if records_path is not None else settings.clearspending_path).strip()
        self.timeout = timeout

    def fetch_records(self) -> list[dict]:
        if not self.base_url:
            raise RuntimeError("CLEARSPENDING_API_BASE_URL is not set.")
        if not self.records_path:
            raise NotImplementedError(
                "Clearspending connector requires an exact records path. "
                "Set CLEARSPENDING_API_PATH once the official endpoint contract is confirmed."
            )

        url = self.base_url.rstrip("/") + "/" + self.records_path.lstrip("/")
        payload = _json_request(url, timeout=self.timeout)
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = payload.get("results") or payload.get("data") or payload.get("items")
        else:
            rows = None
        if not isinstance(rows, list):
            raise ValueError("Clearspending payload does not contain a list of records.")
        return [self._map_record(row) for row in rows]

    def _map_record(self, row: dict[str, Any]) -> dict[str, Any]:
        supplier_name = _first_non_empty(row, ["supplier_name", "supplier", "vendor_name", "contractor_name"])
        buyer_name = _first_non_empty(row, ["customer_name", "buyer_name", "customer", "agency_name"])
        contract_subject = _first_non_empty(row, ["contract_subject", "subject", "title", "description"])
        contract_price = safe_parse_price(_first_non_empty(row, ["contract_price", "price", "amount", "sum"]))
        contract_date = safe_parse_date(_first_non_empty(row, ["contract_date", "date", "signed_at", "publication_date"]))
        region = _first_non_empty(row, ["region", "customer_region", "delivery_region"])
        category = _first_non_empty(row, ["category", "okpd2_name", "classifier_name"])

        record = {
            "entity_type": "contract",
            "source": "clearspending",
            "external_id": _first_non_empty(row, ["external_id", "contract_id", "id", "registry_number"]),
            "buyer_external_id": _first_non_empty(row, ["buyer_id", "customer_id", "customer_external_id"]),
            "buyer_name": buyer_name,
            "buyer_inn": _first_non_empty(row, ["buyer_inn", "customer_inn"]),
            "supplier_external_id": _first_non_empty(row, ["supplier_id", "vendor_id", "supplier_external_id"]),
            "supplier_name": supplier_name,
            "supplier_inn": _first_non_empty(row, ["supplier_inn", "vendor_inn", "contractor_inn"]),
            "contract_subject": contract_subject,
            "contract_price": contract_price,
            "currency": _first_non_empty(row, ["currency", "currency_code"]) or "RUB",
            "contract_date": contract_date,
            "region": region,
            "category": category,
            "raw_json": row,
        }
        if not record["external_id"]:
            record["external_id"] = make_external_key(record, "clearspending")
        return record


class MarkerExcelConnector(ProcurementDataConnector):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def fetch_records(self) -> list[dict]:
        if not self.path.exists():
            raise FileNotFoundError(f"Marker export not found: {self.path}")

        raw_df = self._read_source()
        if raw_df.empty:
            return []

        records: list[dict] = []
        records.extend(self._map_contract_rows(raw_df))
        records.extend(self._map_offer_rows(raw_df))
        return records

    def _read_source(self) -> pd.DataFrame:
        suffix = self.path.suffix.lower()
        if suffix in {".xlsx", ".xls", ".xlsm"}:
            try:
                return read_marker_export(self.path)
            except ImportError as exc:
                raise RuntimeError(
                    "Excel ingestion requires openpyxl. Install project requirements before using MarkerExcelConnector."
                ) from exc
        if suffix == ".csv":
            return pd.read_csv(self.path, dtype=str, low_memory=False)
        if suffix == ".tsv":
            return pd.read_csv(self.path, sep="\t", dtype=str, low_memory=False)
        raise ValueError(f"Unsupported Marker export format: {self.path}")

    def _map_contract_rows(self, raw_df: pd.DataFrame) -> list[dict]:
        normalized = normalize_marker_purchases(raw_df.copy(), drop_missing_counterparties=False)
        if normalized.empty:
            return []
        metadata = read_marker_report_metadata(self.path) if self.path.suffix.lower() in {".xlsx", ".xls", ".xlsm"} else {}

        records: list[dict] = []
        for _, row in normalized.iterrows():
            subject = row.get("purchase_title") or row.get("item_name")
            price = row.get("final_price")
            if pd.isna(price):
                price = row.get("initial_price")
            record = {
                "entity_type": "contract",
                "source": "marker_excel",
                "external_id": row.get("purchase_id") or make_external_key(row.to_dict(), "marker_excel"),
                "buyer_external_id": row.get("customer_inn") or row.get("customer_name"),
                "buyer_name": row.get("customer_name"),
                "buyer_inn": row.get("customer_inn"),
                "supplier_external_id": row.get("supplier_inn") or row.get("supplier_name"),
                "supplier_name": row.get("supplier_name"),
                "supplier_inn": row.get("supplier_inn"),
                "contract_subject": subject,
                "contract_price": safe_parse_price(price),
                "currency": "RUB",
                "contract_date": safe_parse_date(row.get("purchase_date")),
                "region": row.get("region"),
                "category": row.get("okpd2_name"),
                "raw_json": {
                    "source_file": self.path.name,
                    "report_metadata": metadata,
                    "normalized_row": row.to_dict(),
                },
            }
            records.append(record)
        return records

    def _map_offer_rows(self, raw_df: pd.DataFrame) -> list[dict]:
        normalized_cols = {str(col).strip().lower() for col in raw_df.columns}
        has_offer_shape = any(
            token in normalized_cols
            for token in {
                "цена за единицу",
                "price_per_unit",
                "available_quantity",
                "доступный объем",
                "минимальная партия",
                "min_order_quantity",
            }
        )
        if not has_offer_shape:
            return []

        offers = normalize_supplier_offers(raw_df, source_file=self.path.name)
        if offers.empty:
            return []

        records: list[dict] = []
        for _, row in offers.iterrows():
            raw_payload = row.to_dict()
            record = {
                "entity_type": "offer",
                "source": "marker_excel",
                "external_id": make_external_key({"offer_id": row.get("offer_id"), **raw_payload}, "marker_excel_offer"),
                "supplier_external_id": row.get("supplier_inn") or row.get("supplier_name"),
                "supplier_name": row.get("supplier_name"),
                "supplier_inn": row.get("supplier_inn"),
                "offer_title": row.get("product_name"),
                "offer_description": row.get("description"),
                "category": row.get("material"),
                "region": row.get("region"),
                "price": safe_parse_price(row.get("price_per_unit")),
                "currency": row.get("currency") or "RUB",
                "delivery_days": safe_parse_price(row.get("lead_days")),
                "quality_score": safe_parse_price(row.get("quality_score")),
                "logistics_score": None,
                "publication_date": None,
                "valid_until": None,
                "is_active": True,
                "last_seen_at": safe_parse_date(pd.Timestamp.now(tz="UTC")),
                "raw_json": {"source_file": self.path.name, "offer_row": raw_payload},
            }
            records.append(record)
        return records


class MarkerAPIConnector(ProcurementDataConnector):
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        records_path: str | None = None,
        timeout: int = 60,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url if base_url is not None else settings.marker_api_base_url).strip()
        self.token = (token if token is not None else settings.marker_api_token).strip()
        self.records_path = (records_path if records_path is not None else settings.marker_api_path).strip()
        self.timeout = timeout

    def fetch_records(self) -> list[dict]:
        if not self.token:
            raise RuntimeError("MARKER_API_TOKEN is not set. MarkerAPIConnector requires official API access.")
        if not self.base_url:
            raise RuntimeError("MARKER_API_BASE_URL is not set.")
        if not self.records_path:
            raise NotImplementedError(
                "Marker API connector is a placeholder. "
                "Set MARKER_API_PATH once the official endpoint and response contract are available."
            )

        url = self.base_url.rstrip("/") + "/" + self.records_path.lstrip("/")
        payload = _json_request(url, headers={"Authorization": f"Bearer {self.token}"}, timeout=self.timeout)
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = payload.get("results") or payload.get("data") or payload.get("items")
        else:
            rows = None
        if not isinstance(rows, list):
            raise ValueError("Marker API payload does not contain a list of records.")
        return rows


class MockLiveConnector(ProcurementDataConnector):
    def fetch_records(self) -> list[dict]:
        return [
            {
                "entity_type": "contract",
                "source": "mock",
                "external_id": "mock_contract_001",
                "buyer_external_id": "7700000000",
                "buyer_name": 'ГБУ "Цифровые Сервисы"',
                "buyer_inn": "7700000000",
                "supplier_external_id": "7701234567",
                "supplier_name": 'ООО "Системный Партнер"',
                "supplier_inn": "7701234567",
                "contract_subject": "Сопровождение 1С и техническая поддержка бухгалтерского контура",
                "contract_price": 1850000.0,
                "currency": "RUB",
                "contract_date": "2025-11-15",
                "region": "Москва",
                "category": "ИТ-услуги / 1С",
                "raw_json": {"mock": True, "kind": "contract"},
            },
            {
                "entity_type": "contract",
                "source": "mock",
                "external_id": "mock_contract_002",
                "buyer_external_id": "7810000000",
                "buyer_name": 'СПБ ГКУ "Городской Центр"',
                "buyer_inn": "7810000000",
                "supplier_external_id": "7807654321",
                "supplier_name": 'ООО "Инфра Софт"',
                "supplier_inn": "7807654321",
                "contract_subject": "Поддержка информационной безопасности и мониторинг инфраструктуры",
                "contract_price": 2640000.0,
                "currency": "RUB",
                "contract_date": "2026-01-20",
                "region": "Санкт-Петербург",
                "category": "Информационная безопасность",
                "raw_json": {"mock": True, "kind": "contract"},
            },
            {
                "entity_type": "offer",
                "source": "mock",
                "external_id": "mock_offer_003",
                "supplier_external_id": "7701234567",
                "supplier_name": 'ООО "Системный Партнер"',
                "supplier_inn": "7701234567",
                "offer_title": "Поддержка 1С для распределенных филиалов",
                "offer_description": "Подписка на сопровождение 1С, SLA 8x5, удаленная поддержка и релиз-менеджмент.",
                "category": "ИТ-услуги / 1С",
                "region": "Москва",
                "price": 2100000.0,
                "currency": "RUB",
                "delivery_days": 5,
                "quality_score": None,
                "logistics_score": None,
                "publication_date": "2026-05-01",
                "valid_until": "2026-12-31",
                "is_active": True,
                "last_seen_at": "2026-05-22",
                "raw_json": {"mock": True, "kind": "offer"},
            },
        ]
