import pandas as pd
import numpy as np

from .text_features import build_supplier_text_profile

def pick_best_inn_column(df: pd.DataFrame, inn_cols=("inn_1", "inn_2", "inn_3")):
    stats = []
    for col in inn_cols:
        if col not in df.columns:
            continue
        valid = df.dropna(subset=["buyer_inn", "item_id", col])
        rows = len(valid)
        if rows == 0:
            continue
        supplier_name_rate = valid["supplier_name"].notna().mean() if "supplier_name" in valid.columns else 0.0
        uniq_suppliers = valid[col].nunique(dropna=True)
        stats.append((col, rows, uniq_suppliers, supplier_name_rate))

    if not stats:
        raise ValueError("No valid INN column found for interactions.")

    stat_df = pd.DataFrame(stats, columns=["inn_col", "rows", "uniq_suppliers", "supplier_name_rate"])
    stat_df = stat_df.sort_values(["rows", "supplier_name_rate"], ascending=[False, False]).reset_index(drop=True)

    return stat_df.iloc[0]["inn_col"], stat_df

def build_interactions(df: pd.DataFrame, inn_col: str) -> pd.DataFrame:
    cols = [c for c in [
        "buyer_inn", "item_id", "publish_dt", "amount_rub", "nmck_rub",
        "control_indicators", "supplier_name", "winner_name"
    ] if c in df.columns]

    tmp = df[cols + [inn_col]].copy().rename(columns={inn_col: "supplier_inn"})
    tmp = tmp.dropna(subset=["buyer_inn", "item_id", "supplier_inn"]).drop_duplicates()
    return tmp.reset_index(drop=True)


def matrix_density(interactions: pd.DataFrame, buyer_col: str, supplier_col: str) -> float:
    if interactions.empty:
        return 0.0
    buyers = interactions[buyer_col].astype(str).nunique()
    suppliers = interactions[supplier_col].astype(str).nunique()
    if buyers == 0 or suppliers == 0:
        return 0.0
    pairs = interactions[[buyer_col, supplier_col]].astype(str).drop_duplicates().shape[0]
    return float(pairs / (buyers * suppliers))


def build_marker_interactions(purchases: pd.DataFrame) -> pd.DataFrame:
    if purchases.empty:
        return pd.DataFrame(
            columns=[
                "buyer_id", "supplier_id", "n_contracts", "total_amount",
                "last_contract_date", "categories", "regions",
            ]
        )

    tmp = purchases.copy()
    tmp["buyer_id"] = tmp["customer_inn"].astype(str)
    tmp["supplier_id"] = tmp["supplier_inn"].astype(str)
    tmp["contract_amount"] = tmp["final_price"].fillna(tmp["initial_price"]).astype(float)
    tmp["purchase_date"] = pd.to_datetime(tmp["purchase_date"], errors="coerce")

    def join_unique(series: pd.Series, top_k: int = 10) -> str:
        values = [str(v) for v in pd.unique(series.dropna()) if str(v).strip()]
        return " | ".join(values[:top_k])

    grouped = (
        tmp.groupby(["buyer_id", "supplier_id"], as_index=False)
        .agg(
            n_contracts=("purchase_id", "nunique"),
            total_amount=("contract_amount", "sum"),
            last_contract_date=("purchase_date", "max"),
            categories=("okpd2_name", join_unique),
            regions=("region", join_unique),
        )
    )
    return grouped


def build_marker_supplier_profiles(purchases: pd.DataFrame) -> pd.DataFrame:
    if purchases.empty:
        return pd.DataFrame(
            columns=[
                "supplier_id",
                "supplier_name",
                "n_customers",
                "n_contracts",
                "total_amount",
                "top_categories",
                "top_regions",
                "supplier_text_profile",
            ]
        )

    tmp = purchases.copy()
    tmp["supplier_id"] = tmp["supplier_inn"].astype(str)
    tmp["contract_amount"] = tmp["final_price"].fillna(tmp["initial_price"]).fillna(0.0).astype(float)

    def top_values(series: pd.Series, top_k: int = 10) -> str:
        vals = series.dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if vals.empty:
            return ""
        counts = vals.value_counts().head(top_k)
        return " | ".join(counts.index.tolist())

    profiles = (
        tmp.groupby(["supplier_id", "supplier_name"], as_index=False)
        .agg(
            n_customers=("customer_inn", "nunique"),
            n_contracts=("purchase_id", "nunique"),
            total_amount=("contract_amount", "sum"),
            top_categories=("okpd2_name", top_values),
            top_regions=("region", top_values),
        )
    )

    text_profiles = build_supplier_text_profile(tmp, supplier_col="supplier_id")
    profiles = profiles.merge(text_profiles, on="supplier_id", how="left")
    profiles["supplier_text_profile"] = profiles["supplier_text_profile"].fillna("")
    return profiles


def build_marker_item_catalog(purchases: pd.DataFrame) -> pd.DataFrame:
    if purchases.empty:
        return pd.DataFrame(
            columns=[
                "item_id",
                "purchase_id",
                "item_text",
                "okpd2_code",
                "okpd2_name",
                "customer_id",
                "supplier_id",
                "price",
                "date",
            ]
        )

    tmp = purchases.copy()
    tmp["item_id"] = tmp["purchase_id"].astype(str)
    tmp["customer_id"] = tmp["customer_inn"].astype(str)
    tmp["supplier_id"] = tmp["supplier_inn"].astype(str)
    tmp["price"] = tmp["final_price"].fillna(tmp["initial_price"]).astype(float)
    tmp["date"] = pd.to_datetime(tmp["purchase_date"], errors="coerce")

    cols = [
        "item_id",
        "purchase_id",
        "item_text",
        "okpd2_code",
        "okpd2_name",
        "customer_id",
        "supplier_id",
        "price",
        "date",
    ]
    return tmp[cols].drop_duplicates(subset=["item_id", "supplier_id"]).reset_index(drop=True)
