import pandas as pd
import re

PREFERRED_TEXT_COLS = [
    "Наименование",
    "Наименование__1",
    "Наименование__2",
    "control_indicators",
    "Сфера деятельности",
    "Основная сфера деятельности",
    "Регион поставки",
    "Город поставки",
    "Нацрежим",
    "Преимущества для УИС и ОИ",
    "Спецторги",
    "Спецторги__1",
    "Тип торгов__1",
    "trade_type",
    "platform",
]

BANNED_SUBSTR = [
    "inn", "инн", "икз", "ссылка", "url", "purchase_id", "ppg_id",
    "дата", "dt", "contract", "id",
]

def norm_text(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    s = s.replace(" ", " ")
    s = re.sub(r"\s+", " ", s)
    if s in {"-", "—", "nan", "none", ""}:
        return ""
    return s

def build_item_text_from_rows(df_rows: pd.DataFrame, item_col="item_id") -> pd.DataFrame:
    df = df_rows.copy()
    df[item_col] = df[item_col].astype(str)

    cols = [c for c in PREFERRED_TEXT_COLS if c in df.columns]

    for c in df.columns:
        if c in cols or c == item_col:
            continue
        if df[c].dtype != "object":
            continue
        name = c.lower()
        if any(b in name for b in BANNED_SUBSTR):
            continue
        if df[c].notna().mean() < 0.05:
            continue
        cols.append(c)

    for c in cols:
        df[c] = df[c].apply(norm_text)

    def agg_unique(s: pd.Series) -> str:
        vals = [v for v in pd.unique(s) if isinstance(v, str) and v.strip() != ""]
        return " | ".join(vals[:50])

    agg = df.groupby(item_col, as_index=False)[cols].agg(agg_unique)

    text = ""
    for c in cols:
        text = text + " | " + agg[c].fillna("")
    agg["item_text"] = text.str.replace(r"\s+\|\s+", " | ", regex=True).str.strip(" | ")

    return agg[[item_col, "item_text"]]


def build_item_text_from_columns(
    df: pd.DataFrame,
    columns: list[str],
    out_col: str = "item_text",
) -> pd.DataFrame:
    out = df.copy()
    present = [col for col in columns if col in out.columns]
    if not present:
        out[out_col] = ""
        return out

    normalized_parts = []
    for col in present:
        normalized_parts.append(out[col].map(norm_text))

    text = normalized_parts[0]
    for part in normalized_parts[1:]:
        text = text + " | " + part

    out[out_col] = text.str.replace(r"\s+\|\s+", " | ", regex=True).str.strip(" | ")
    return out


def build_supplier_text_profile(
    purchases: pd.DataFrame,
    supplier_col: str = "supplier_id",
) -> pd.DataFrame:
    if purchases.empty:
        return pd.DataFrame(columns=[supplier_col, "supplier_text_profile"])

    cols = [col for col in ["purchase_title", "purchase_description", "item_name", "okpd2_name", "region"] if col in purchases.columns]
    tmp = build_item_text_from_columns(purchases.copy(), cols, out_col="supplier_text_profile")
    agg = (
        tmp.groupby(supplier_col)["supplier_text_profile"]
        .apply(lambda s: " | ".join([v for v in pd.unique(s) if isinstance(v, str) and v.strip()][:50]))
        .reset_index()
    )
    return agg
