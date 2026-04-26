from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

import pandas as pd

from b2b.build_interactions import (
    build_marker_interactions,
    build_marker_item_catalog,
    build_marker_supplier_profiles,
    matrix_density,
)
from b2b.config import CFG
from b2b.io_marker import (
    list_marker_export_files,
    read_all_marker_exports,
    read_marker_export,
    summarize_marker_exports,
)
from b2b.preprocess_marker import normalize_marker_purchases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare unified Marker dataset for the recommender.")
    parser.add_argument("--raw-dir", type=Path, default=CFG.marker_raw_dir, help="Directory with Marker exports.")
    return parser.parse_args()


def ensure_parent_dirs() -> None:
    for path in [
        CFG.data_processed,
        CFG.reports_dir,
        CFG.reports_figures,
        CFG.docs_dir,
        CFG.data_raw / "marker",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def _has_processed_marker_dataset() -> bool:
    required = [
        CFG.marker_purchases_csv,
        CFG.marker_interactions_csv,
        CFG.marker_suppliers_csv,
        CFG.marker_items_csv,
    ]
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def _extract_packaged_interim_data(raw_dir: Path) -> None:
    archive_path = CFG.project_root / "data" / "interim.zip"
    if not archive_path.exists():
        return

    data_root = CFG.project_root / "data"
    extracted = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)
            if member.is_dir() or member_path.is_absolute() or ".." in member_path.parts:
                continue
            target_path = data_root / member_path
            if target_path.exists() and target_path.stat().st_size > 0:
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target_path.open("wb") as dst:
                dst.write(src.read())
            extracted += 1

    if extracted:
        print(f"Restored {extracted} packaged interim files from {archive_path}")
        print(f"Marker raw dir after restore: {raw_dir}")


def ensure_marker_exports_available(raw_dir: Path) -> list[Path]:
    files = list_marker_export_files(raw_dir)
    if files:
        return files

    _extract_packaged_interim_data(raw_dir)
    files = list_marker_export_files(raw_dir)
    if files:
        return files

    if _has_processed_marker_dataset():
        print(
            f"No raw Marker exports found in {raw_dir}. "
            "Using existing processed Marker dataset from data/processed."
        )
        return []

    raise FileNotFoundError(
        f"No Marker exports found in {raw_dir}. "
        "Place xlsx/csv files there, unpack data/interim.zip, or set B2B_MARKER_RAW_DIR."
    )


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_нет данных_"
    view = df.head(max_rows).copy()
    cols = list(view.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in view.iterrows():
        values = [str(row[col]).replace("\n", " ") for col in cols]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def load_legacy_stats() -> dict[str, object]:
    items_path = CFG.data_processed / "items.csv"
    interactions_path = CFG.data_processed / "interactions.csv"
    source_path = CFG.data_interim / "data_source.txt"
    if not items_path.exists() or not interactions_path.exists():
        return {}

    items = pd.read_csv(items_path)
    interactions = pd.read_csv(interactions_path)
    stats = {
        "purchases": int(len(items)),
        "buyers": int(interactions["buyer_inn"].astype(str).nunique()) if "buyer_inn" in interactions.columns else 0,
        "suppliers": int(interactions["supplier_inn"].astype(str).nunique()) if "supplier_inn" in interactions.columns else 0,
        "interactions": int(len(interactions)),
        "buyer_supplier_pairs": int(
            interactions[["buyer_inn", "supplier_inn"]].astype(str).drop_duplicates().shape[0]
        ) if {"buyer_inn", "supplier_inn"}.issubset(interactions.columns) else 0,
        "density": round(matrix_density(interactions, "buyer_inn", "supplier_inn"), 4)
        if {"buyer_inn", "supplier_inn"}.issubset(interactions.columns) else 0.0,
        "empty_text_share": round(float(items["item_text"].fillna("").astype(str).str.strip().eq("").mean()), 4)
        if "item_text" in items.columns else 1.0,
        "unique_texts": int(items["item_text"].fillna("").astype(str).nunique()) if "item_text" in items.columns else 0,
        "data_source": source_path.read_text(encoding="utf-8").strip() if source_path.exists() else "unknown",
    }
    return stats


def file_level_stats(raw_dir: Path) -> pd.DataFrame:
    rows = []
    summary = summarize_marker_exports(raw_dir)
    meta_map = {
        str(row["source_file"]): row.to_dict()
        for _, row in summary.iterrows()
    } if not summary.empty else {}

    for path in list_marker_export_files(raw_dir):
        raw = read_marker_export(path)
        normalized = normalize_marker_purchases(raw, drop_missing_counterparties=False)
        with_supplier = normalized.dropna(subset=["supplier_inn"]).copy()
        row = {
            "source_file": path.name,
            "search_query": meta_map.get(path.name, {}).get("search_query", ""),
            "found_total": meta_map.get(path.name, {}).get("found_total", ""),
            "selected_rows": meta_map.get(path.name, {}).get("selected_rows", ""),
            "exported_rows": int(len(raw)),
            "rows_after_customer_clean": int(len(normalized)),
            "supplier_coverage": round(float(normalized["supplier_inn"].notna().mean()), 4) if len(normalized) else 0.0,
            "price_coverage": round(float(normalized["final_price"].notna().mean()), 4) if len(normalized) else 0.0,
            "region_coverage": round(float(normalized["region"].fillna("").astype(str).str.strip().ne("").mean()), 4) if len(normalized) else 0.0,
            "unique_buyers": int(normalized["customer_inn"].dropna().astype(str).nunique()),
            "unique_suppliers": int(with_supplier["supplier_inn"].dropna().astype(str).nunique()),
            "buyer_supplier_pairs": int(
                with_supplier[["customer_inn", "supplier_inn"]].astype(str).drop_duplicates().shape[0]
            ) if not with_supplier.empty else 0,
            "date_min": str(normalized["purchase_date"].min()) if len(normalized) else "",
            "date_max": str(normalized["purchase_date"].max()) if len(normalized) else "",
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["buyer_supplier_pairs", "supplier_coverage"], ascending=False)


def build_data_gap_report(
    legacy_stats: dict[str, object],
    export_stats: pd.DataFrame,
    final_purchases: pd.DataFrame,
    final_interactions: pd.DataFrame,
) -> str:
    lines: list[str] = []
    lines.append("# Data Gap Analysis")
    lines.append("")
    lines.append("## Почему текущих данных было мало")
    lines.append("")
    if legacy_stats:
        lines.append(
            f"Старый проект сейчас опирается на набор из **{legacy_stats['purchases']} закупок**, "
            f"**{legacy_stats['buyers']} покупателей**, **{legacy_stats['suppliers']} поставщиков** "
            f"и **{legacy_stats['interactions']} interactions**."
        )
        lines.append(
            f"Источник текущего набора: `{legacy_stats['data_source']}`. "
            f"Плотность buyer × supplier = **{legacy_stats['density']}**, уникальных текстов = **{legacy_stats['unique_texts']}**."
        )
    else:
        lines.append("Локальный legacy-набор не найден, но по репозиторию видно, что реального raw-датасета там нет.")
    lines.append("")
    lines.append("Главная проблема не только в размере, а в качестве сигнала:")
    lines.append("")
    lines.append("- текущий запуск держится на fallback/demo-данных, а не на реальных экспортных закупках;")
    lines.append("- слишком мало повторяющихся buyer-supplier связей для устойчивой collaborative filtering;")
    lines.append("- старые тексты короткие и искусственные, поэтому text retrieval плохо отражает реальную предметную область;")
    lines.append("- невозможно честно оценить холодный старт, популярность в категории и регионально-логистические паттерны.")
    lines.append("")
    lines.append("## Какие поля критичны для recommender")
    lines.append("")
    lines.append("- `customer_inn`, `customer_name` — идентификатор покупателя и его история.")
    lines.append("- `supplier_inn`, `supplier_name` — связка поставщика с контрактом.")
    lines.append("- `purchase_id`, `purchase_date` — временной сплит и дедупликация.")
    lines.append("- `purchase_title`, `purchase_description`, `item_name` — текстовый retrieval и explainability.")
    lines.append("- `okpd2_code`, `okpd2_name` — категория товара/услуги.")
    lines.append("- `region` — логистика и региональная релевантность.")
    lines.append("- `initial_price`, `final_price` — сравнение поставщиков по стоимости и оптимизация закупки.")
    lines.append("- `law_type`, `procedure_type`, `status` — фильтрация и интерпретация сделок.")
    lines.append("")
    lines.append("## Какие выгрузки из Marker уже подходят лучше")
    lines.append("")
    if not export_stats.empty:
        lines.append(markdown_table(export_stats[
            [
                "source_file",
                "search_query",
                "found_total",
                "exported_rows",
                "supplier_coverage",
                "unique_buyers",
                "unique_suppliers",
                "buyer_supplier_pairs",
            ]
        ]))
        lines.append("")
    lines.append("Лучшим кандидатом сейчас выглядит выгрузка по **сопровождению программного обеспечения**:")
    lines.append("")
    lines.append("- у неё намного лучше покрытие по поставщику и цене;")
    lines.append("- buyer-supplier связей больше, чем у образовательной выборки;")
    lines.append("- тексты предметные и хорошо ложатся на TF-IDF/BM25 retrieval;")
    lines.append("- ОКПД2 по IT выглядит чище и лучше подходит для explainable supplier recommender.")
    lines.append("")
    lines.append("## Что ещё нужно выгружать из Marker")
    lines.append("")
    lines.append("- дополнительные части IT-набора по периоду, потому что один отчёт Marker обрезается примерно на 10–12 тыс. строк;")
    lines.append("- узкие подтемы внутри IT: `1С`, `сопровождение ПО`, `информационная безопасность`, `лицензии ПО`, `техподдержка`;")
    lines.append("- те же фильтры по `Контракт`, `44-ФЗ/94-ФЗ`, `223-ФЗ`, без коммерческих и иностранных закупок;")
    lines.append("- по возможности данные с более явным количеством позиций/объёмов для лучшей ценовой оптимизации.")
    lines.append("")
    lines.append("## Что получилось после объединения новых выгрузок")
    lines.append("")
    lines.append(
        f"После очистки и дедупликации проект получает **{len(final_purchases)} контрактных строк**, "
        f"**{final_purchases['customer_inn'].nunique()} покупателей**, "
        f"**{final_purchases['supplier_inn'].nunique()} поставщиков** и "
        f"**{len(final_interactions)} aggregated buyer-supplier interactions**."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir).expanduser()
    ensure_parent_dirs()

    files = ensure_marker_exports_available(raw_dir)
    if not files:
        return

    export_stats = file_level_stats(raw_dir)
    export_stats.to_csv(CFG.marker_export_stats_csv, index=False)

    raw = read_all_marker_exports(raw_dir)
    purchases = normalize_marker_purchases(raw, drop_missing_counterparties=True)
    interactions = build_marker_interactions(purchases)
    suppliers = build_marker_supplier_profiles(purchases)
    items = build_marker_item_catalog(purchases)

    try:
        purchases.to_parquet(CFG.marker_purchases_parquet, index=False)
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        print(f"Skipping parquet export for {CFG.marker_purchases_parquet.name}: {exc}")
    purchases.to_csv(CFG.marker_purchases_csv, index=False)
    interactions.to_csv(CFG.marker_interactions_csv, index=False)
    suppliers.to_csv(CFG.marker_suppliers_csv, index=False)
    items.to_csv(CFG.marker_items_csv, index=False)

    legacy_stats = load_legacy_stats()
    report_text = build_data_gap_report(legacy_stats, export_stats, purchases, interactions)
    CFG.data_gap_report.write_text(report_text, encoding="utf-8")

    print(f"Marker raw dir: {raw_dir}")
    print(f"Exports found: {len(files)}")
    print(f"Purchases saved: {CFG.marker_purchases_csv} ({len(purchases)} rows)")
    print(f"Interactions saved: {CFG.marker_interactions_csv} ({len(interactions)} rows)")
    print(f"Suppliers saved: {CFG.marker_suppliers_csv} ({len(suppliers)} rows)")
    print(f"Items saved: {CFG.marker_items_csv} ({len(items)} rows)")
    print(f"Data gap report: {CFG.data_gap_report}")


if __name__ == "__main__":
    main()
