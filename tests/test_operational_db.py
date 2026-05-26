from __future__ import annotations

from pathlib import Path

import pytest

from b2b.operational_db import (
    init_operational_db,
    list_active_supplier_offers,
    list_supplier_offers,
    set_supplier_offer_active,
    table_count,
    upsert_buyer,
    upsert_buyer_supplier_interaction,
    upsert_procurement_contract,
    upsert_supplier,
    upsert_supplier_offer,
)


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    db_path = tmp_path / "operational.sqlite3"
    init_operational_db(db_path)
    return db_path


def test_init_creates_all_expected_tables(db: Path):
    for table in (
        "suppliers",
        "buyers",
        "procurement_contracts",
        "supplier_offers",
        "buyer_supplier_interactions",
        "ingestion_runs",
    ):
        assert table_count(table, db_path=db) == 0


def test_table_count_rejects_unknown_identifiers(db: Path):
    with pytest.raises(ValueError):
        table_count("suppliers; DROP TABLE suppliers", db_path=db)
    with pytest.raises(ValueError):
        table_count("not_a_table", db_path=db)


def test_upsert_supplier_is_idempotent_on_source_external_id(db: Path):
    payload = {
        "source": "mock",
        "external_id": "sup_001",
        "supplier_name": 'ООО "Системный Партнер"',
        "supplier_inn": "7701234567",
        "region": "Москва",
    }
    id1, action1 = upsert_supplier(payload, db_path=db)
    id2, action2 = upsert_supplier(payload, db_path=db)
    assert id1 == id2
    assert action1 == "inserted"
    assert action2 == "updated"
    assert table_count("suppliers", db_path=db) == 1


def test_upsert_supplier_offer_is_idempotent(db: Path):
    payload = {
        "source": "mock",
        "external_id": "offer_001",
        "supplier_name": "Vendor A",
        "supplier_inn": "7701000001",
        "offer_title": "Арматура A500C 12 мм",
        "category": "rebar",
        "region": "Москва",
        "price": 65000.0,
        "currency": "RUB",
        "delivery_days": 7,
        "is_active": True,
    }
    id1, _ = upsert_supplier_offer(payload, db_path=db)
    id2, _ = upsert_supplier_offer(payload, db_path=db)
    assert id1 == id2
    assert table_count("supplier_offers", db_path=db) == 1


def test_set_supplier_offer_active_round_trips(db: Path):
    payload = {
        "source": "mock",
        "external_id": "offer_001",
        "supplier_name": "Vendor",
        "supplier_inn": "7701000001",
        "offer_title": "Test offer",
        "price": 100.0,
        "is_active": True,
    }
    offer_id, _ = upsert_supplier_offer(payload, db_path=db)

    set_supplier_offer_active(offer_id, False, db_path=db)
    assert list_active_supplier_offers(db_path=db).empty

    set_supplier_offer_active(offer_id, True, db_path=db)
    assert len(list_active_supplier_offers(db_path=db)) == 1


def test_list_supplier_offers_filters_by_source(db: Path):
    upsert_supplier_offer(
        {
            "source": "mock",
            "external_id": "m1",
            "supplier_inn": "7701",
            "supplier_name": "A",
            "offer_title": "Offer A",
            "price": 100.0,
        },
        db_path=db,
    )
    upsert_supplier_offer(
        {
            "source": "clearspending",
            "external_id": "c1",
            "supplier_inn": "7702",
            "supplier_name": "B",
            "offer_title": "Offer B",
            "price": 200.0,
        },
        db_path=db,
    )
    mock_only = list_supplier_offers(db_path=db, source="mock")
    assert len(mock_only) == 1
    assert mock_only.iloc[0]["external_id"] == "m1"


def test_full_contract_flow_creates_buyer_supplier_interaction(db: Path):
    sup_id, _ = upsert_supplier(
        {
            "source": "mock",
            "external_id": "sup_001",
            "supplier_name": "Vendor",
            "supplier_inn": "7701000001",
        },
        db_path=db,
    )
    buyer_id, _ = upsert_buyer(
        {
            "source": "mock",
            "external_id": "buy_001",
            "buyer_name": "Buyer",
            "buyer_inn": "7700000000",
        },
        db_path=db,
    )
    contract_id, _ = upsert_procurement_contract(
        {
            "source": "mock",
            "external_id": "contract_001",
            "supplier_id": sup_id,
            "buyer_id": buyer_id,
            "contract_subject": "Поставка цемента",
            "contract_price": 100000.0,
            "currency": "RUB",
            "contract_date": "2026-01-15",
        },
        db_path=db,
    )
    interaction_id, _ = upsert_buyer_supplier_interaction(
        {
            "buyer_id": buyer_id,
            "supplier_id": sup_id,
            "contract_id": contract_id,
            "interaction_type": "contract_award",
            "interaction_weight": 1.0,
            "interaction_date": "2026-01-15",
        },
        db_path=db,
    )
    assert interaction_id > 0
    assert table_count("buyer_supplier_interactions", db_path=db) == 1

    upsert_buyer_supplier_interaction(
        {
            "buyer_id": buyer_id,
            "supplier_id": sup_id,
            "contract_id": contract_id,
            "interaction_type": "contract_award",
            "interaction_weight": 0.7,
            "interaction_date": "2026-01-16",
        },
        db_path=db,
    )
    assert table_count("buyer_supplier_interactions", db_path=db) == 1
