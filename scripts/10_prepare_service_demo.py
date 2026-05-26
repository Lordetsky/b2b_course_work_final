from __future__ import annotations

from pathlib import Path

import pandas as pd
import sqlite3

from b2b.config import CFG
from b2b.operational_db import (
    bulk_create_user_offers,
    init_operational_db,
    list_user_offers,
)
from b2b.procurement_copilot import (
    build_demo_offer_catalog,
    build_market_offer_catalog_from_history,
    parse_supplier_offer_files,
    save_offers_catalog,
)
from b2b.service_db import create_user, init_service_db


def list_supplier_catalog_files(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return [
        path for path in sorted(base.iterdir())
        if path.is_file() and path.suffix.lower() in {".csv", ".xlsx", ".xls", ".xlsm"}
    ]


def main() -> None:
    offers_frames = []

    raw_catalogs = [
        path for path in list_supplier_catalog_files(CFG.supplier_catalogs_raw_dir)
        if path.name != CFG.procurement_demo_offers_csv.name
    ]
    if raw_catalogs:
        offers_frames.append(parse_supplier_offer_files(raw_catalogs))

    demo_offers = build_demo_offer_catalog()
    if not demo_offers.empty:
        offers_frames.append(demo_offers)

    if CFG.marker_purchases_csv.exists():
        purchases = pd.read_csv(CFG.marker_purchases_csv)
        history_offers = build_market_offer_catalog_from_history(purchases)
        if not history_offers.empty:
            offers_frames.append(history_offers)

    if not offers_frames:
        raise RuntimeError("Не удалось собрать ни одного каталога офферов.")

    offers = pd.concat(offers_frames, ignore_index=True)
    offers = offers.drop_duplicates(
        subset=["supplier_inn", "product_name", "material", "unit", "price_per_unit"],
        keep="first",
    ).reset_index(drop=True)

    output_path = save_offers_catalog(offers, CFG.supplier_offers_csv)
    init_service_db(CFG.service_demo_db)
    init_operational_db(CFG.operational_db)
    demo_users = [
        {
            "email": "demo-buyer@example.com",
            "password": "DemoBuyer123!",
            "full_name": "Demo Buyer",
            "company_name": "Demo Buyer LLC",
            "role": "buyer",
            "inn": "7700000000",
            "region": "Москва",
        },
        {
            "email": "demo-supplier@example.com",
            "password": "DemoSupplier123!",
            "full_name": "Demo Supplier",
            "company_name": "Demo Supplier LLC",
            "role": "supplier",
            "inn": "5009109100",
            "region": "Московская область",
        },
        {
            "email": "demo-both@example.com",
            "password": "DemoBoth123!",
            "full_name": "Demo Both",
            "company_name": "Demo Both Company",
            "role": "both",
            "inn": "7701234567",
            "region": "Москва",
        },
    ]
    for user in demo_users:
        try:
            create_user(db_path=CFG.service_demo_db, **user)
        except sqlite3.IntegrityError:
            pass

    existing = list_user_offers(db_path=CFG.operational_db)
    if existing.empty:
        to_insert = offers.copy()
    else:
        existing_keys = set(
            zip(
                existing["supplier_inn"].astype(str),
                existing["product_name"].astype(str),
                existing["material"].astype(str),
                existing["unit"].astype(str),
                existing["price_per_unit"].astype(float),
            )
        )
        mask = offers.apply(
            lambda row: (
                str(row["supplier_inn"]),
                str(row["product_name"]),
                str(row["material"]),
                str(row["unit"]),
                float(row["price_per_unit"]),
            ) not in existing_keys,
            axis=1,
        )
        to_insert = offers[mask].copy()

    inserted = (
        bulk_create_user_offers(to_insert, user_id=None, db_path=CFG.operational_db)
        if not to_insert.empty
        else 0
    )

    print(f"Saved offers: {output_path}")
    print(f"Rows in offers catalog: {len(offers)}")
    print(f"Service DB (users + buyer_requests): {CFG.service_demo_db}")
    print(f"Operational DB (offers): {CFG.operational_db}")
    print(f"Inserted new user_upload offers: {inserted}")


if __name__ == "__main__":
    main()
