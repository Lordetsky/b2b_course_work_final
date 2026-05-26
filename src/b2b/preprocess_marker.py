from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd


BASE_PURCHASE_COLUMNS = [
    "purchase_id",
    "purchase_date",
    "law_type",
    "procedure_type",
    "customer_inn",
    "customer_name",
    "supplier_inn",
    "supplier_name",
    "purchase_title",
    "purchase_description",
    "item_name",
    "okpd2_code",
    "okpd2_name",
    "region",
    "initial_price",
    "final_price",
    "status",
    "source_file",
]

EXTRA_PURCHASE_COLUMNS = [
    "item_text",
    "source_sheet",
    "source_name",
    "publication_form",
    "city",
    "winner_name",
    "winner_flag",
    "admission_status",
    "price_drop_pct",
]

PURCHASE_OUTPUT_COLUMNS = BASE_PURCHASE_COLUMNS + EXTRA_PURCHASE_COLUMNS


def normalize_column_name(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("\n", " ").replace("/", " ").replace("\\", " ")
    s = s.replace("№", " number ")
    s = re.sub(r"[^0-9a-zа-яё]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


CANONICAL_ALIASES: dict[str, list[str]] = {
    "purchase_id": [
        "purchase_id",
        "tender_id",
        "procurement_id",
        "закупка",
        "номер_закупки",
        "извещение",
        "номер_извещения",
        "реестровый_номер",
        "реестровый_номер_публикации",
        "идентификатор_закупки",
        "идентификационный_код_закупки",
        "contract_id",
        "номер_договора",
    ],
    "purchase_date": [
        "purchase_date",
        "publication_date",
        "contract_date",
        "date",
        "дата_публикации",
        "дата_размещения",
        "дата_договора",
        "дата_контракта",
        "дата",
    ],
    "law_type": [
        "law_type",
        "law",
        "тип_закона",
        "44_фз_223_фз",
        "закон",
    ],
    "procedure_type": [
        "procedure_type",
        "trade_type",
        "тип_процедуры",
        "способ_закупки",
        "вид_закупки",
        "тип_торгов",
        "тип_торгов_1",
        "процедура",
    ],
    "customer_inn": [
        "customer_inn",
        "buyer_inn",
        "заказчик_инн",
        "инн_заказчика",
        "инн_покупателя",
    ],
    "customer_name": [
        "customer_name",
        "buyer_name",
        "заказчик",
        "наименование_заказчика",
        "покупатель",
    ],
    "supplier_inn": [
        "supplier_inn",
        "winner_inn",
        "vendor_inn",
        "инн_поставщика",
        "поставщик_инн",
        "инн_победителя",
        "инн_исполнителя",
    ],
    "supplier_name": [
        "supplier_name",
        "winner_name",
        "vendor_name",
        "поставщик",
        "наименование_поставщика",
        "исполнитель",
        "контрагент",
    ],
    "purchase_title": [
        "purchase_title",
        "tender_title",
        "title",
        "наименование",
        "наименование_публикации",
        "объект_закупки",
        "предмет_закупки",
        "название_закупки",
        "тема_закупки",
    ],
    "purchase_description": [
        "purchase_description",
        "description",
        "описание",
        "описание_закупки",
        "описание_позиции",
        "техническое_задание",
        "характеристики",
        "комментарий",
    ],
    "item_name": [
        "item_name",
        "purchase_object",
        "товар",
        "позиция",
        "наименование_товара",
        "наименование_позиции",
        "лот",
        "item_description",
        "наименование_публикации",
    ],
    "okpd2_name": [
        "okpd2_name",
        "сфера_деятельности",
        "окпд2_наименование",
        "наименование_окпд2",
        "категория",
        "category",
        "industry",
        "отрасль",
    ],
    "region": [
        "region",
        "регион",
        "регион_поставки",
        "субъект_рф",
        "место_поставки",
    ],
    "initial_price": [
        "initial_price",
        "nmck",
        "nmck_rub",
        "начальная_цена",
        "нмцк",
        "максимальная_цена",
        "стоимость_руб_заказчик",
    ],
    "final_price": [
        "final_price",
        "contract_price",
        "amount_rub",
        "цена_контракта",
        "итоговая_цена",
        "стоимость",
        "сумма_контракта",
        "стоимость_руб_поставщик",
    ],
    "status": [
        "status",
        "статус",
        "результат",
        "итог",
        "статус_допуска",
    ],
    "source_name": [
        "source_name",
        "ссылка_на_источник",
    ],
    "publication_form": [
        "publication_form",
        "форма_публикации",
    ],
    "city": [
        "city",
        "город_поставки",
    ],
    "winner_name": [
        "winner_name",
        "победитель",
    ],
    "admission_status": [
        "admission_status",
        "статус_допуска",
    ],
    "price_drop_pct": [
        "price_drop_pct",
        "снижение_на_торгах",
    ],
}


LAW_MAP = {
    "44фз": "44-ФЗ",
    "44_фз": "44-ФЗ",
    "94фз": "44-ФЗ",
    "223фз": "223-ФЗ",
    "223_фз": "223-ФЗ",
    "коммер": "commercial",
    "commercial": "commercial",
}

OKPD2_PATTERN = re.compile(r"\[ОКПД2\s*([0-9.]+)\]\s*([^\[]+)", flags=re.IGNORECASE)


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).replace("\u00a0", " ").strip()
    s = re.sub(r"\s+", " ", s)
    if s.lower() in {"nan", "none", "null", "-", "—", "неизвестно"}:
        return ""
    return s


def clean_inn(value) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    digits = re.sub(r"\D", "", str(value))
    return digits if len(digits) >= 8 else pd.NA


def clean_price(value) -> float | np.nan:
    if pd.isna(value):
        return np.nan
    s = str(value).replace("\u00a0", "").replace(" ", "").replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_law_type(value) -> str:
    s = clean_text(value).lower()
    if not s:
        return ""
    normalized = s.replace(" ", "")
    for key, mapped in LAW_MAP.items():
        if key in normalized:
            return mapped
    return clean_text(value)


def extract_okpd2_parts(raw_value) -> tuple[str, str]:
    text = clean_text(raw_value)
    if not text:
        return "", ""
    match = OKPD2_PATTERN.search(text)
    if match:
        return clean_text(match.group(1)), clean_text(match.group(2))
    return "", text


def combine_text_parts(*values) -> str:
    parts = [clean_text(v) for v in values]
    unique = []
    seen = set()
    for part in parts:
        key = part.lower()
        if not part or key in seen:
            continue
        seen.add(key)
        unique.append(part)
    return " | ".join(unique)


def canonicalize_marker_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        out = pd.DataFrame(columns=PURCHASE_OUTPUT_COLUMNS)
        return out

    out = df.copy()
    out = out.rename(columns={col: normalize_column_name(col) for col in out.columns})

    rename_map: dict[str, str] = {}
    used = set()
    for canonical, aliases in CANONICAL_ALIASES.items():
        alias_set = {normalize_column_name(alias) for alias in aliases}
        for col in out.columns:
            if col in used:
                continue
            if col == canonical or col in alias_set:
                rename_map[col] = canonical
                used.add(col)
                break

    out = out.rename(columns=rename_map)
    for col in PURCHASE_OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out


def make_purchase_id(df: pd.DataFrame) -> pd.Series:
    existing = df["purchase_id"].fillna("").astype(str).str.strip()
    parts = (
        df["customer_inn"].fillna("").astype(str)
        + "|"
        + df["supplier_inn"].fillna("").astype(str)
        + "|"
        + df["purchase_title"].fillna("").astype(str)
        + "|"
        + df["purchase_date"].fillna("").astype(str)
        + "|"
        + df["source_file"].fillna("").astype(str)
    )
    parts = parts.fillna("").astype(str)
    generated = parts.map(lambda x: "marker_" + hashlib.md5(x.encode("utf-8")).hexdigest()[:16])
    return existing.where(existing != "", generated)


def normalize_marker_purchases(
    df: pd.DataFrame,
    drop_missing_counterparties: bool = True,
) -> pd.DataFrame:
    out = canonicalize_marker_columns(df)
    if out.empty:
        return out

    raw_okpd = out["okpd2_name"].copy()
    parsed_okpd = raw_okpd.map(extract_okpd2_parts)
    out["okpd2_code"] = [code or clean_text(existing) for (code, _), existing in zip(parsed_okpd, out["okpd2_code"])]
    out["okpd2_name"] = [name or clean_text(existing) for (_, name), existing in zip(parsed_okpd, raw_okpd)]

    text_cols = [
        "customer_name",
        "supplier_name",
        "purchase_title",
        "purchase_description",
        "item_name",
        "okpd2_name",
        "region",
        "status",
        "procedure_type",
        "source_file",
        "source_sheet",
        "source_name",
        "publication_form",
        "city",
        "winner_name",
        "admission_status",
    ]
    for col in text_cols:
        out[col] = out[col].map(clean_text)

    out["customer_inn"] = out["customer_inn"].map(clean_inn)
    out["supplier_inn"] = out["supplier_inn"].map(clean_inn)
    out["purchase_date"] = pd.to_datetime(out["purchase_date"], errors="coerce", dayfirst=True)
    out["initial_price"] = out["initial_price"].map(clean_price)
    out["final_price"] = out["final_price"].map(clean_price)
    out["price_drop_pct"] = out["price_drop_pct"].map(clean_price)

    out["law_type"] = out["law_type"].replace("", pd.NA).fillna(out["source_name"]).map(clean_law_type)
    out["purchase_title"] = out["purchase_title"].replace("", pd.NA).fillna(out["item_name"]).fillna("")
    out["item_name"] = out["item_name"].replace("", pd.NA).fillna(out["purchase_title"]).fillna("")
    out["purchase_description"] = out["purchase_description"].fillna("")
    out["supplier_name"] = out["supplier_name"].replace("", pd.NA).fillna(out["winner_name"]).fillna("")
    out["winner_flag"] = out["winner_name"].map(lambda x: "winner_known" if clean_text(x) else "")

    procedure = []
    for form, ptype in zip(out["publication_form"], out["procedure_type"]):
        procedure.append(combine_text_parts(form, ptype))
    out["procedure_type"] = procedure

    status = []
    for raw_status, admission, winner in zip(out["status"], out["admission_status"], out["winner_name"]):
        status.append(combine_text_parts(raw_status, admission, winner))
    out["status"] = status

    out["item_text"] = [
        combine_text_parts(title, desc, item, okpd)
        for title, desc, item, okpd in zip(
            out["purchase_title"],
            out["purchase_description"],
            out["item_name"],
            out["okpd2_name"],
        )
    ]

    out["purchase_id"] = make_purchase_id(out)
    out = out.dropna(subset=["customer_inn"])
    if drop_missing_counterparties:
        out = out.dropna(subset=["supplier_inn"])

    dedupe_cols = ["purchase_id", "customer_inn", "supplier_inn", "purchase_date", "source_file"]
    out = out.drop_duplicates(subset=dedupe_cols).reset_index(drop=True)

    for col in PURCHASE_OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[PURCHASE_OUTPUT_COLUMNS]
