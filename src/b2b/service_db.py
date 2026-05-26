from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pandas as pd

from .config import CFG


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect(db_path: Path | None = None) -> Generator[sqlite3.Connection, None, None]:
    path = db_path or CFG.service_demo_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:  # noqa: BLE001 — transactional boundary; re-raises after rollback
        conn.rollback()
        raise
    finally:
        conn.close()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex() + ":" + digest.hex()


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":", 1)
        candidate = _hash_password(password, salt=bytes.fromhex(salt_hex))
        return candidate.split(":", 1)[1] == digest_hex
    except ValueError:
        return False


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


def init_service_db(db_path: Path | None = None) -> Path:
    path = db_path or CFG.service_demo_db
    with _connect(path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                company_name TEXT NOT NULL,
                role TEXT NOT NULL,
                inn TEXT,
                region TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS buyer_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                buyer_inn TEXT,
                buyer_name TEXT,
                query_text TEXT NOT NULL,
                quantity REAL,
                unit TEXT,
                quality_threshold TEXT,
                delivery_region TEXT,
                status TEXT NOT NULL,
                strategy_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
    return path


def create_user(
    email: str,
    password: str,
    full_name: str,
    company_name: str,
    role: str,
    inn: str = "",
    region: str = "",
    db_path: Path | None = None,
) -> int:
    email = email.strip().lower()
    full_name = full_name.strip()
    company_name = company_name.strip()
    role = role.strip().lower()
    inn = inn.strip()
    region = region.strip()

    if not email or "@" not in email:
        raise ValueError("Укажи корректный email.")
    if not password or len(password) < 8:
        raise ValueError("Пароль должен быть не короче 8 символов.")
    if not full_name:
        raise ValueError("Укажи имя или ФИО.")
    if not company_name:
        raise ValueError("Укажи название компании.")
    if role not in {"buyer", "supplier", "both"}:
        raise ValueError("Роль должна быть buyer, supplier или both.")

    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO users (email, password_hash, full_name, company_name, role, inn, region, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                email,
                _hash_password(password),
                full_name,
                company_name,
                role,
                inn,
                region,
                _utc_now_iso(),
            ),
        )
        user_id = int(cur.lastrowid)
    return user_id


def authenticate_user(email: str, password: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    if row is None:
        return None
    row_dict = dict(row)
    if not _verify_password(password, row_dict["password_hash"]):
        return None
    row_dict.pop("password_hash", None)
    return row_dict


def get_user_by_id(user_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
    if row is None:
        return None
    row_dict = dict(row)
    row_dict.pop("password_hash", None)
    return row_dict


def create_request(
    user_id: int | None,
    buyer_inn: str,
    buyer_name: str,
    query_text: str,
    quantity: float,
    unit: str,
    quality_threshold: str,
    delivery_region: str,
    strategy: dict[str, Any] | None = None,
    status: str = "new",
    db_path: Path | None = None,
) -> int:
    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO buyer_requests (
                user_id, buyer_inn, buyer_name, query_text, quantity, unit,
                quality_threshold, delivery_region, status, strategy_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                buyer_inn.strip(),
                buyer_name.strip(),
                query_text.strip(),
                float(quantity or 0.0),
                unit.strip(),
                quality_threshold.strip(),
                delivery_region.strip(),
                status.strip(),
                json.dumps(_json_safe(strategy or {}), ensure_ascii=False),
                _utc_now_iso(),
            ),
        )
        request_id = int(cur.lastrowid)
    return request_id


def list_requests(user_id: int | None = None, db_path: Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as conn:
        if user_id is None:
            query = "SELECT * FROM buyer_requests ORDER BY created_at DESC"
            df = pd.read_sql_query(query, conn)
        else:
            query = "SELECT * FROM buyer_requests WHERE user_id = ? ORDER BY created_at DESC"
            df = pd.read_sql_query(query, conn, params=(int(user_id),))
    return df


def update_request_status(request_id: int, status: str, db_path: Path | None = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE buyer_requests SET status = ? WHERE id = ?",
            (str(status).strip(), int(request_id)),
        )
