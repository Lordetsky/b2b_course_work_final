from __future__ import annotations

import json
import logging
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pandas as pd

from .config import CFG
from .live_normalization import (
    clean_inn,
    make_external_key,
    normalize_buyer_name,
    normalize_supplier_name,
)

USER_UPLOAD_SOURCE = "user_upload"

logger = logging.getLogger(__name__)

_VALID_TABLES = frozenset({
    "suppliers", "buyers", "procurement_contracts",
    "supplier_offers", "buyer_supplier_interactions", "ingestion_runs",
})

_VALID_COLUMNS = frozenset({
    "supplier_name", "supplier_inn", "buyer_name", "buyer_inn",
    "source", "external_id", "id", "is_active", "category", "region",
})


def _validate_identifier(value: str, allowlist: frozenset[str], kind: str = "identifier") -> str:
    if value not in allowlist:
        raise ValueError(f"Invalid SQL {kind}: {value!r}")
    return value


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect(db_path: Path | None = None) -> Generator[sqlite3.Connection, None, None]:
    path = db_path or CFG.operational_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:  # noqa: BLE001 — transactional boundary; re-raises after rollback
        conn.rollback()
        raise
    finally:
        conn.close()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(str(row[1]) == column for row in rows)


def init_operational_db(db_path: Path | None = None) -> Path:
    path = db_path or CFG.operational_db
    with _connect(path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS suppliers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                supplier_name TEXT,
                supplier_inn TEXT,
                region TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS buyers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                buyer_name TEXT,
                buyer_inn TEXT,
                region TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS procurement_contracts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                buyer_id INTEGER,
                supplier_id INTEGER,
                contract_subject TEXT,
                contract_price REAL,
                currency TEXT,
                contract_date TEXT,
                region TEXT,
                category TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (buyer_id) REFERENCES buyers(id),
                FOREIGN KEY (supplier_id) REFERENCES suppliers(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS supplier_offers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                supplier_id INTEGER,
                supplier_name TEXT,
                supplier_inn TEXT,
                offer_title TEXT,
                offer_description TEXT,
                category TEXT,
                region TEXT,
                price REAL,
                currency TEXT,
                delivery_days REAL,
                quality_score REAL,
                logistics_score REAL,
                publication_date TEXT,
                valid_until TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                last_seen_at TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                user_id INTEGER,
                product_name TEXT,
                description TEXT,
                material TEXT,
                unit TEXT,
                available_quantity REAL,
                min_order_quantity REAL,
                quality_label TEXT,
                city TEXT,
                certifications TEXT,
                material_properties_json TEXT,
                source_file TEXT,
                FOREIGN KEY (supplier_id) REFERENCES suppliers(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS buyer_supplier_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                buyer_id INTEGER,
                supplier_id INTEGER,
                contract_id INTEGER,
                interaction_type TEXT NOT NULL,
                interaction_weight REAL,
                interaction_date TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (buyer_id) REFERENCES buyers(id),
                FOREIGN KEY (supplier_id) REFERENCES suppliers(id),
                FOREIGN KEY (contract_id) REFERENCES procurement_contracts(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                inserted_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT
            )
            """
        )

        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_suppliers_source_external ON suppliers(source, external_id)")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_buyers_source_external ON buyers(source, external_id)")
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_contracts_source_external ON procurement_contracts(source, external_id)"
        )
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_offers_source_external ON supplier_offers(source, external_id)"
        )
        cur.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_interactions_unique
            ON buyer_supplier_interactions(buyer_id, supplier_id, contract_id, interaction_type)
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_suppliers_inn ON suppliers(supplier_inn)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_buyers_inn ON buyers(buyer_inn)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_offers_active ON supplier_offers(is_active)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_offers_category ON supplier_offers(category)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_offers_region ON supplier_offers(region)")

        user_offer_migrations: list[tuple[str, str]] = [
            ("user_id", "ALTER TABLE supplier_offers ADD COLUMN user_id INTEGER"),
            ("product_name", "ALTER TABLE supplier_offers ADD COLUMN product_name TEXT"),
            ("description", "ALTER TABLE supplier_offers ADD COLUMN description TEXT"),
            ("material", "ALTER TABLE supplier_offers ADD COLUMN material TEXT"),
            ("unit", "ALTER TABLE supplier_offers ADD COLUMN unit TEXT"),
            ("available_quantity", "ALTER TABLE supplier_offers ADD COLUMN available_quantity REAL"),
            ("min_order_quantity", "ALTER TABLE supplier_offers ADD COLUMN min_order_quantity REAL"),
            ("quality_label", "ALTER TABLE supplier_offers ADD COLUMN quality_label TEXT"),
            ("city", "ALTER TABLE supplier_offers ADD COLUMN city TEXT"),
            ("certifications", "ALTER TABLE supplier_offers ADD COLUMN certifications TEXT"),
            ("material_properties_json", "ALTER TABLE supplier_offers ADD COLUMN material_properties_json TEXT"),
            ("source_file", "ALTER TABLE supplier_offers ADD COLUMN source_file TEXT"),
        ]
        for column, ddl in user_offer_migrations:
            if not _column_exists(conn, "supplier_offers", column):
                cur.execute(ddl)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_offers_user ON supplier_offers(user_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_offers_source ON supplier_offers(source)")
    return path


def start_ingestion_run(source: str, db_path: Path | None = None) -> int:
    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO ingestion_runs (source, started_at, status, inserted_count, updated_count)
            VALUES (?, ?, ?, 0, 0)
            """,
            (source, _utc_now_iso(), "running"),
        )
        run_id = int(cur.lastrowid)
    return run_id


def finish_ingestion_run(
    run_id: int,
    status: str,
    inserted_count: int,
    updated_count: int,
    error_message: str | None = None,
    db_path: Path | None = None,
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE ingestion_runs
            SET finished_at = ?, status = ?, inserted_count = ?, updated_count = ?, error_message = ?
            WHERE id = ?
            """,
            (_utc_now_iso(), status, int(inserted_count), int(updated_count), error_message, int(run_id)),
        )


def _find_row_by_identity(
    conn: sqlite3.Connection,
    table: str,
    name_column: str,
    inn_column: str,
    source: str,
    external_id: str,
    inn_value: str | None,
    normalized_name: str,
) -> sqlite3.Row | None:
    _validate_identifier(table, _VALID_TABLES, "table")
    _validate_identifier(name_column, _VALID_COLUMNS, "column")
    _validate_identifier(inn_column, _VALID_COLUMNS, "column")

    if inn_value:
        row = conn.execute(
            f"SELECT * FROM {table} WHERE {inn_column} = ? ORDER BY id LIMIT 1",
            (inn_value,),
        ).fetchone()
        if row is not None:
            return row

    if normalized_name:
        rows = conn.execute(f"SELECT * FROM {table} WHERE {name_column} IS NOT NULL").fetchall()
        for row in rows:
            raw_name = row[name_column]
            current_name = normalize_supplier_name(raw_name) if table == "suppliers" else normalize_buyer_name(raw_name)
            if current_name == normalized_name:
                return row

    return conn.execute(
        f"SELECT * FROM {table} WHERE source = ? AND external_id = ?",
        (source, external_id),
    ).fetchone()


def upsert_supplier(record: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    with _connect(db_path) as conn:
        now = _utc_now_iso()
        source = str(record.get("source") or "unknown")
        external_id = str(record.get("external_id") or make_external_key(record, source))
        supplier_name = record.get("supplier_name")
        supplier_inn = clean_inn(record.get("supplier_inn"))
        region = record.get("region")
        raw_json = _json_dumps(record.get("raw_json") or record)
        normalized_name = normalize_supplier_name(supplier_name)

        row = _find_row_by_identity(
            conn=conn,
            table="suppliers",
            name_column="supplier_name",
            inn_column="supplier_inn",
            source=source,
            external_id=external_id,
            inn_value=supplier_inn,
            normalized_name=normalized_name,
        )

        if row is None:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO suppliers (
                    source, external_id, supplier_name, supplier_inn, region, raw_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (source, external_id, supplier_name, supplier_inn, region, raw_json, now, now),
            )
            return int(cur.lastrowid), "inserted"

        conn.execute(
            """
            UPDATE suppliers
            SET source = ?, external_id = ?, supplier_name = ?, supplier_inn = ?, region = ?, raw_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (source, external_id, supplier_name, supplier_inn, region, raw_json, now, int(row["id"])),
        )
        return int(row["id"]), "updated"


def upsert_buyer(record: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    with _connect(db_path) as conn:
        now = _utc_now_iso()
        source = str(record.get("source") or "unknown")
        external_id = str(record.get("external_id") or make_external_key(record, source))
        buyer_name = record.get("buyer_name")
        buyer_inn = clean_inn(record.get("buyer_inn"))
        region = record.get("region")
        raw_json = _json_dumps(record.get("raw_json") or record)
        normalized_name = normalize_buyer_name(buyer_name)

        row = _find_row_by_identity(
            conn=conn,
            table="buyers",
            name_column="buyer_name",
            inn_column="buyer_inn",
            source=source,
            external_id=external_id,
            inn_value=buyer_inn,
            normalized_name=normalized_name,
        )

        if row is None:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO buyers (
                    source, external_id, buyer_name, buyer_inn, region, raw_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (source, external_id, buyer_name, buyer_inn, region, raw_json, now, now),
            )
            return int(cur.lastrowid), "inserted"

        conn.execute(
            """
            UPDATE buyers
            SET source = ?, external_id = ?, buyer_name = ?, buyer_inn = ?, region = ?, raw_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (source, external_id, buyer_name, buyer_inn, region, raw_json, now, int(row["id"])),
        )
        return int(row["id"]), "updated"


def upsert_procurement_contract(record: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    with _connect(db_path) as conn:
        now = _utc_now_iso()
        source = str(record.get("source") or "unknown")
        external_id = str(record.get("external_id") or make_external_key(record, source))
        row = conn.execute(
            "SELECT * FROM procurement_contracts WHERE source = ? AND external_id = ?",
            (source, external_id),
        ).fetchone()

        payload = (
            source,
            external_id,
            record.get("buyer_id"),
            record.get("supplier_id"),
            record.get("contract_subject"),
            record.get("contract_price"),
            record.get("currency"),
            record.get("contract_date"),
            record.get("region"),
            record.get("category"),
            _json_dumps(record.get("raw_json") or record),
        )

        if row is None:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO procurement_contracts (
                    source, external_id, buyer_id, supplier_id, contract_subject, contract_price,
                    currency, contract_date, region, category, raw_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload + (now, now),
            )
            return int(cur.lastrowid), "inserted"

        conn.execute(
            """
            UPDATE procurement_contracts
            SET buyer_id = ?, supplier_id = ?, contract_subject = ?, contract_price = ?, currency = ?,
                contract_date = ?, region = ?, category = ?, raw_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                record.get("buyer_id"),
                record.get("supplier_id"),
                record.get("contract_subject"),
                record.get("contract_price"),
                record.get("currency"),
                record.get("contract_date"),
                record.get("region"),
                record.get("category"),
                _json_dumps(record.get("raw_json") or record),
                now,
                int(row["id"]),
            ),
        )
        return int(row["id"]), "updated"


def upsert_supplier_offer(record: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    with _connect(db_path) as conn:
        now = _utc_now_iso()
        source = str(record.get("source") or "unknown")
        external_id = str(record.get("external_id") or make_external_key(record, source))
        row = conn.execute(
            "SELECT * FROM supplier_offers WHERE source = ? AND external_id = ?",
            (source, external_id),
        ).fetchone()

        payload = (
            source,
            external_id,
            record.get("supplier_id"),
            record.get("supplier_name"),
            clean_inn(record.get("supplier_inn")),
            record.get("offer_title"),
            record.get("offer_description"),
            record.get("category"),
            record.get("region"),
            record.get("price"),
            record.get("currency"),
            record.get("delivery_days"),
            record.get("quality_score"),
            record.get("logistics_score"),
            record.get("publication_date"),
            record.get("valid_until"),
            int(bool(record.get("is_active", True))),
            record.get("last_seen_at"),
            _json_dumps(record.get("raw_json") or record),
        )

        if row is None:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO supplier_offers (
                    source, external_id, supplier_id, supplier_name, supplier_inn, offer_title,
                    offer_description, category, region, price, currency, delivery_days,
                    quality_score, logistics_score, publication_date, valid_until, is_active,
                    last_seen_at, raw_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload + (now, now),
            )
            return int(cur.lastrowid), "inserted"

        conn.execute(
            """
            UPDATE supplier_offers
            SET supplier_id = ?, supplier_name = ?, supplier_inn = ?, offer_title = ?, offer_description = ?,
                category = ?, region = ?, price = ?, currency = ?, delivery_days = ?, quality_score = ?,
                logistics_score = ?, publication_date = ?, valid_until = ?, is_active = ?, last_seen_at = ?,
                raw_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                record.get("supplier_id"),
                record.get("supplier_name"),
                clean_inn(record.get("supplier_inn")),
                record.get("offer_title"),
                record.get("offer_description"),
                record.get("category"),
                record.get("region"),
                record.get("price"),
                record.get("currency"),
                record.get("delivery_days"),
                record.get("quality_score"),
                record.get("logistics_score"),
                record.get("publication_date"),
                record.get("valid_until"),
                int(bool(record.get("is_active", True))),
                record.get("last_seen_at"),
                _json_dumps(record.get("raw_json") or record),
                now,
                int(row["id"]),
            ),
        )
        return int(row["id"]), "updated"


def upsert_buyer_supplier_interaction(record: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM buyer_supplier_interactions
            WHERE buyer_id = ? AND supplier_id = ? AND contract_id = ? AND interaction_type = ?
            """,
            (
                record.get("buyer_id"),
                record.get("supplier_id"),
                record.get("contract_id"),
                record.get("interaction_type"),
            ),
        ).fetchone()

        raw_json = _json_dumps(record.get("raw_json") or record)
        if row is None:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO buyer_supplier_interactions (
                    buyer_id, supplier_id, contract_id, interaction_type, interaction_weight,
                    interaction_date, raw_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("buyer_id"),
                    record.get("supplier_id"),
                    record.get("contract_id"),
                    record.get("interaction_type"),
                    record.get("interaction_weight"),
                    record.get("interaction_date"),
                    raw_json,
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid), "inserted"

        conn.execute(
            """
            UPDATE buyer_supplier_interactions
            SET interaction_weight = ?, interaction_date = ?, raw_json = ?
            WHERE id = ?
            """,
            (
                record.get("interaction_weight"),
                record.get("interaction_date"),
                raw_json,
                int(row["id"]),
            ),
        )
        return int(row["id"]), "updated"


_USER_OFFER_INSERT_SQL = """
INSERT INTO supplier_offers (
    source, external_id, user_id, supplier_inn, supplier_name, offer_title, product_name,
    description, offer_description, material, category, unit, price, currency,
    available_quantity, min_order_quantity, quality_score, quality_label,
    delivery_days, region, city, certifications, material_properties_json,
    is_active, source_file, raw_json, created_at, updated_at, last_seen_at
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""".strip()


def _user_offer_external_id(user_id: int | None) -> str:
    return f"user_{user_id or 0}_{secrets.token_hex(8)}"


def _user_offer_insert_params(
    offer: dict[str, Any],
    user_id: int | None,
    *,
    now: str,
) -> tuple[Any, ...]:
    price = float(offer.get("price_per_unit", offer.get("price", 0.0)) or 0.0)
    lead = float(offer.get("lead_days", offer.get("delivery_days", 14.0)) or 14.0)
    title = str(offer.get("offer_title") or offer.get("product_name", "")).strip()
    description = str(offer.get("description", "")).strip()
    raw_json = _json_dumps(_json_safe(offer))
    return (
        USER_UPLOAD_SOURCE,
        _user_offer_external_id(user_id),
        user_id,
        str(offer.get("supplier_inn", "")).strip(),
        str(offer.get("supplier_name", "")).strip(),
        title,
        str(offer.get("product_name", "")).strip(),
        description,
        description,  # offer_description mirrors the user "description" field
        str(offer.get("material", "")).strip(),
        str(offer.get("category", "")).strip(),
        str(offer.get("unit", "")).strip(),
        price,
        str(offer.get("currency", "RUB")).strip(),
        float(offer.get("available_quantity", 0.0) or 0.0),
        float(offer.get("min_order_quantity", 0.0) or 0.0),
        float(offer.get("quality_score", 0.6) or 0.6),
        str(offer.get("quality_label", "medium")).strip(),
        lead,
        str(offer.get("region", "")).strip(),
        str(offer.get("city", "")).strip(),
        str(offer.get("certifications", "")).strip(),
        _json_dumps(_json_safe(offer.get("material_properties") or {})),
        int(bool(offer.get("is_active", True))),
        str(offer.get("source_file", "")).strip(),
        raw_json,
        now,
        now,
        now,
    )


def create_user_offer(
    offer: dict[str, Any],
    user_id: int | None = None,
    db_path: Path | None = None,
) -> int:
    init_operational_db(db_path or CFG.operational_db)
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(_USER_OFFER_INSERT_SQL, _user_offer_insert_params(offer, user_id, now=now))
        return int(cur.lastrowid)


def bulk_create_user_offers(
    offers_df: pd.DataFrame,
    user_id: int | None = None,
    db_path: Path | None = None,
) -> int:
    if offers_df is None or offers_df.empty:
        return 0
    init_operational_db(db_path or CFG.operational_db)
    now = _utc_now_iso()
    payload = [
        _user_offer_insert_params(row.to_dict(), user_id, now=now)
        for _, row in offers_df.iterrows()
    ]
    with _connect(db_path) as conn:
        conn.executemany(_USER_OFFER_INSERT_SQL, payload)
    return len(payload)


def list_user_offers(
    user_id: int | None = None,
    db_path: Path | None = None,
    active_only: bool | None = None,
) -> pd.DataFrame:
    init_operational_db(db_path or CFG.operational_db)
    clauses = ["source = ?"]
    params: list[Any] = [USER_UPLOAD_SOURCE]
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(int(user_id))
    if active_only is not None:
        clauses.append("is_active = ?")
        params.append(int(bool(active_only)))
    query = "SELECT * FROM supplier_offers WHERE " + " AND ".join(clauses) + " ORDER BY created_at DESC"
    with _connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    if "price" in df.columns and "price_per_unit" not in df.columns:
        df["price_per_unit"] = df["price"]
    if "delivery_days" in df.columns and "lead_days" not in df.columns:
        df["lead_days"] = df["delivery_days"]
    if "material_properties_json" in df.columns:
        df["material_properties"] = df["material_properties_json"].map(
            lambda value: json.loads(value) if isinstance(value, str) and value.strip() else {}
        )
    return df


def list_active_supplier_offers(db_path: Path | None = None, limit: int | None = None) -> pd.DataFrame:
    init_operational_db(db_path or CFG.operational_db)
    with _connect(db_path) as conn:
        query = """
            SELECT *
            FROM supplier_offers
            WHERE is_active = 1
            ORDER BY COALESCE(last_seen_at, updated_at, created_at) DESC, id DESC
        """
        params: list[Any] = []
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        df = pd.read_sql_query(query, conn, params=params or None)
    return df


def list_supplier_offers(
    db_path: Path | None = None,
    active_only: bool | None = None,
    source: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    init_operational_db(db_path or CFG.operational_db)
    with _connect(db_path) as conn:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only is True:
            clauses.append("is_active = 1")
        elif active_only is False:
            clauses.append("is_active = 0")
        if source:
            clauses.append("source = ?")
            params.append(str(source))
        query = "SELECT * FROM supplier_offers"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY COALESCE(last_seen_at, updated_at, created_at) DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        df = pd.read_sql_query(query, conn, params=params or None)
    return df


def set_supplier_offer_active(
    offer_id: int,
    is_active: bool,
    db_path: Path | None = None,
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE supplier_offers
            SET is_active = ?, updated_at = ?, last_seen_at = COALESCE(last_seen_at, ?)
            WHERE id = ?
            """,
            (
                int(bool(is_active)),
                _utc_now_iso(),
                _utc_now_iso(),
                int(offer_id),
            ),
        )


def list_ingestion_runs(db_path: Path | None = None, limit: int | None = None) -> pd.DataFrame:
    init_operational_db(db_path or CFG.operational_db)
    with _connect(db_path) as conn:
        query = "SELECT * FROM ingestion_runs ORDER BY id DESC"
        params: list[Any] = []
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        df = pd.read_sql_query(query, conn, params=params or None)
    return df


def table_count(table_name: str, db_path: Path | None = None) -> int:
    _validate_identifier(table_name, _VALID_TABLES, "table")
    init_operational_db(db_path or CFG.operational_db)
    with _connect(db_path) as conn:
        row = conn.execute(f"SELECT COUNT(*) AS n FROM {table_name}").fetchone()
    return int(row["n"])
