from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CFG
from .live_normalization import (
    clean_inn,
    make_external_key,
    normalize_buyer_name,
    normalize_supplier_name,
    safe_parse_date,
    safe_parse_price,
)
from .operational_db import (
    finish_ingestion_run,
    init_operational_db,
    start_ingestion_run,
    upsert_buyer,
    upsert_buyer_supplier_interaction,
    upsert_procurement_contract,
    upsert_supplier,
    upsert_supplier_offer,
)


@dataclass
class IngestionSummary:
    run_id: int
    source: str
    fetched_records: int
    inserted_count: int
    updated_count: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "source": self.source,
            "fetched_records": self.fetched_records,
            "inserted_count": self.inserted_count,
            "updated_count": self.updated_count,
            "status": self.status,
        }


def _count_action(action: str, counters: dict[str, int]) -> None:
    if action == "inserted":
        counters["inserted"] += 1
    elif action == "updated":
        counters["updated"] += 1


def _build_offer_description(contract_subject: str | None, category: str | None, region: str | None) -> str | None:
    parts = [str(contract_subject or "").strip()]
    if category:
        parts.append(f"Категория: {category}")
    if region:
        parts.append(f"Регион: {region}")
    clean_parts = [part for part in parts if part]
    return " | ".join(clean_parts) if clean_parts else None


def _build_proxy_offer_record(contract_record: dict[str, Any]) -> dict[str, Any]:
    external_id = str(contract_record["external_id"])
    contract_subject = contract_record.get("contract_subject")
    category = contract_record.get("category")
    region = contract_record.get("region")
    return {
        "source": contract_record["source"],
        "external_id": f"{external_id}::proxy_offer",
        "supplier_id": contract_record.get("supplier_id"),
        "supplier_name": contract_record.get("supplier_name"),
        "supplier_inn": contract_record.get("supplier_inn"),
        "offer_title": contract_subject,
        "offer_description": _build_offer_description(contract_subject, category, region),
        "category": category,
        "region": region,
        "price": contract_record.get("contract_price"),
        "currency": contract_record.get("currency"),
        "delivery_days": None,
        "quality_score": None,
        "logistics_score": None,
        "publication_date": contract_record.get("contract_date"),
        "valid_until": None,
        "is_active": True,
        "last_seen_at": contract_record.get("contract_date"),
        "raw_json": {
            "proxy_from_contract": True,
            "contract_external_id": external_id,
            "source_payload": contract_record.get("raw_json"),
        },
    }


def ingest_from_connector(
    connector,
    source: str,
    db_path: Path | None = None,
) -> IngestionSummary:
    target_db = db_path or CFG.operational_db
    init_operational_db(target_db)
    run_id = start_ingestion_run(source, db_path=target_db)
    counters = {"inserted": 0, "updated": 0}

    try:
        records = connector.fetch_records()
        for raw_record in records:
            record = dict(raw_record)
            record["source"] = str(record.get("source") or source)
            record["raw_json"] = record.get("raw_json") or raw_record
            record_type = str(record.get("entity_type") or "contract").strip().lower()

            supplier_id = None
            buyer_id = None
            contract_id = None

            supplier_name = record.get("supplier_name")
            supplier_inn = clean_inn(record.get("supplier_inn"))
            if supplier_name or supplier_inn:
                supplier_payload = {
                    "source": record["source"],
                    "external_id": record.get("supplier_external_id")
                    or supplier_inn
                    or make_external_key(
                        {
                            "supplier_name": normalize_supplier_name(supplier_name),
                            "supplier_inn": supplier_inn,
                        },
                        f"{record['source']}_supplier",
                    ),
                    "supplier_name": supplier_name,
                    "supplier_inn": supplier_inn,
                    "region": record.get("region"),
                    "raw_json": record["raw_json"],
                }
                supplier_id, action = upsert_supplier(supplier_payload, db_path=target_db)
                _count_action(action, counters)

            buyer_name = record.get("buyer_name")
            buyer_inn = clean_inn(record.get("buyer_inn"))
            if buyer_name or buyer_inn:
                buyer_payload = {
                    "source": record["source"],
                    "external_id": record.get("buyer_external_id")
                    or buyer_inn
                    or make_external_key(
                        {
                            "buyer_name": normalize_buyer_name(buyer_name),
                            "buyer_inn": buyer_inn,
                        },
                        f"{record['source']}_buyer",
                    ),
                    "buyer_name": buyer_name,
                    "buyer_inn": buyer_inn,
                    "region": record.get("region"),
                    "raw_json": record["raw_json"],
                }
                buyer_id, action = upsert_buyer(buyer_payload, db_path=target_db)
                _count_action(action, counters)

            if record_type == "contract":
                contract_payload = {
                    "source": record["source"],
                    "external_id": record.get("external_id") or make_external_key(record, record["source"]),
                    "buyer_id": buyer_id,
                    "supplier_id": supplier_id,
                    "contract_subject": record.get("contract_subject"),
                    "contract_price": safe_parse_price(record.get("contract_price")),
                    "currency": record.get("currency") or "RUB",
                    "contract_date": safe_parse_date(record.get("contract_date")),
                    "region": record.get("region"),
                    "category": record.get("category"),
                    "raw_json": record["raw_json"],
                    "supplier_name": supplier_name,
                    "supplier_inn": supplier_inn,
                }
                contract_id, action = upsert_procurement_contract(contract_payload, db_path=target_db)
                _count_action(action, counters)

                if buyer_id and supplier_id:
                    _, action = upsert_buyer_supplier_interaction(
                        {
                            "buyer_id": buyer_id,
                            "supplier_id": supplier_id,
                            "contract_id": contract_id,
                            "interaction_type": "contract_award",
                            "interaction_weight": 1.0,
                            "interaction_date": contract_payload["contract_date"],
                            "raw_json": record["raw_json"],
                        },
                        db_path=target_db,
                    )
                    _count_action(action, counters)

                proxy_offer = _build_proxy_offer_record(contract_payload)
                _, action = upsert_supplier_offer(proxy_offer, db_path=target_db)
                _count_action(action, counters)

            if record_type == "offer":
                offer_payload = {
                    "source": record["source"],
                    "external_id": record.get("external_id") or make_external_key(record, record["source"]),
                    "supplier_id": supplier_id,
                    "supplier_name": supplier_name,
                    "supplier_inn": supplier_inn,
                    "offer_title": record.get("offer_title"),
                    "offer_description": record.get("offer_description"),
                    "category": record.get("category"),
                    "region": record.get("region"),
                    "price": safe_parse_price(record.get("price")),
                    "currency": record.get("currency") or "RUB",
                    "delivery_days": safe_parse_price(record.get("delivery_days")),
                    "quality_score": safe_parse_price(record.get("quality_score")),
                    "logistics_score": safe_parse_price(record.get("logistics_score")),
                    "publication_date": safe_parse_date(record.get("publication_date")),
                    "valid_until": safe_parse_date(record.get("valid_until")),
                    "is_active": bool(record.get("is_active", True)),
                    "last_seen_at": safe_parse_date(record.get("last_seen_at")) or safe_parse_date(record.get("publication_date")),
                    "raw_json": record["raw_json"],
                }
                _, action = upsert_supplier_offer(offer_payload, db_path=target_db)
                _count_action(action, counters)

        finish_ingestion_run(
            run_id=run_id,
            status="success",
            inserted_count=counters["inserted"],
            updated_count=counters["updated"],
            db_path=target_db,
        )
        return IngestionSummary(
            run_id=run_id,
            source=source,
            fetched_records=len(records),
            inserted_count=counters["inserted"],
            updated_count=counters["updated"],
            status="success",
        )
    except Exception as exc:
        finish_ingestion_run(
            run_id=run_id,
            status="failed",
            inserted_count=counters["inserted"],
            updated_count=counters["updated"],
            error_message=str(exc),
            db_path=target_db,
        )
        raise
