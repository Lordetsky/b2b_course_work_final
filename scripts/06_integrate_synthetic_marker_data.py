from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from b2b.build_interactions import (
    build_marker_interactions,
    build_marker_item_catalog,
    build_marker_supplier_profiles,
)
from b2b.config import CFG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrate synthetic Marker purchases into processed dataset.")
    parser.add_argument(
        "--synthetic",
        type=Path,
        action="append",
        required=True,
        help="Synthetic marker_purchases CSV. Can be passed more than once.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Directory for backing up current processed Marker artifacts before overwrite.",
    )
    return parser.parse_args()


def backup_current_artifacts(backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in [
        CFG.marker_purchases_csv,
        CFG.marker_purchases_parquet,
        CFG.marker_interactions_csv,
        CFG.marker_suppliers_csv,
        CFG.marker_items_csv,
        CFG.marker_export_stats_csv,
    ]:
        if path.exists():
            shutil.copy2(path, backup_dir / path.name)


def read_purchase_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def normalize_for_merge(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "purchase_id",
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
        "source_file",
        "item_text",
        "source_sheet",
        "source_name",
        "publication_form",
        "city",
    ]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    for col in ["initial_price", "final_price", "price_drop_pct"]:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in ["law_type", "procedure_type", "status", "winner_name", "winner_flag", "admission_status"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    out["purchase_date"] = pd.to_datetime(out.get("purchase_date"), errors="coerce")
    out = out.dropna(subset=["purchase_date"])
    out = out[
        out["purchase_id"].str.strip().ne("")
        & out["customer_inn"].str.strip().ne("")
        & out["supplier_inn"].str.strip().ne("")
    ].copy()
    out["source_file"] = out["source_file"].where(out["source_file"].str.strip().ne(""), source_label)
    out["item_text"] = out["item_text"].where(
        out["item_text"].str.strip().ne(""),
        (
            out["purchase_title"].fillna("").astype(str)
            + " | "
            + out["item_name"].fillna("").astype(str)
            + " | "
            + out["okpd2_name"].fillna("").astype(str)
        ).str.strip(" |"),
    )
    return out


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = args.backup_dir or (CFG.data_processed / f"backup_before_synthetic_{timestamp}")
    backup_current_artifacts(backup_dir)

    frames = [normalize_for_merge(read_purchase_csv(CFG.marker_purchases_csv), "current_processed")]
    for path in args.synthetic:
        frames.append(normalize_for_merge(read_purchase_csv(path.expanduser()), path.name))

    purchases = pd.concat(frames, ignore_index=True, sort=False)
    purchases = (
        purchases.sort_values(["purchase_date", "source_file"])
        .drop_duplicates(subset=["purchase_id"], keep="last")
        .reset_index(drop=True)
    )

    interactions = build_marker_interactions(purchases)
    suppliers = build_marker_supplier_profiles(purchases)
    items = build_marker_item_catalog(purchases)

    CFG.data_processed.mkdir(parents=True, exist_ok=True)
    purchases.to_csv(CFG.marker_purchases_csv, index=False)
    try:
        purchases.to_parquet(CFG.marker_purchases_parquet, index=False)
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        print(f"Skipping parquet export for {CFG.marker_purchases_parquet.name}: {exc}")
    interactions.to_csv(CFG.marker_interactions_csv, index=False)
    suppliers.to_csv(CFG.marker_suppliers_csv, index=False)
    items.to_csv(CFG.marker_items_csv, index=False)

    print(f"Backup saved: {backup_dir}")
    print(f"Purchases saved: {CFG.marker_purchases_csv} ({len(purchases)} rows)")
    print(f"Interactions saved: {CFG.marker_interactions_csv} ({len(interactions)} rows)")
    print(f"Suppliers saved: {CFG.marker_suppliers_csv} ({len(suppliers)} rows)")
    print(f"Items saved: {CFG.marker_items_csv} ({len(items)} rows)")


if __name__ == "__main__":
    main()
