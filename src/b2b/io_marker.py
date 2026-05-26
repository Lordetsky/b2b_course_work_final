from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import CFG

logger = logging.getLogger(__name__)


def list_marker_export_files(raw_dir: Path | None = None) -> list[Path]:
    base = raw_dir or CFG.marker_raw_dir
    if not base.exists():
        return []
    files = [
        path for path in sorted(base.iterdir())
        if path.is_file() and path.suffix.lower() in CFG.marker_allowed_ext
    ]
    return files


def _read_delimited(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() == ".tsv" else None
    return pd.read_csv(path, sep=sep, engine="python", dtype=str)


def _read_excel_best_sheet(path: Path) -> pd.DataFrame:
    book = pd.read_excel(path, sheet_name=None, dtype=str)
    non_empty = [(name, df) for name, df in book.items() if df is not None and not df.empty]
    if not non_empty:
        return pd.DataFrame()
    preferred = [
        item for item in non_empty
        if "результ" in str(item[0]).lower()
    ]
    pool = preferred or non_empty
    best_name, best_df = max(pool, key=lambda item: int(item[1].notna().sum().sum()))
    out = best_df.copy()
    out["source_sheet"] = best_name
    return out


def read_marker_export(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        df = _read_delimited(path)
    elif suffix in {".xlsx", ".xls", ".xlsm"}:
        df = _read_excel_best_sheet(path)
    else:
        raise ValueError(f"Unsupported Marker export format: {path}")

    if df.empty:
        return df

    df = df.copy()
    df["source_file"] = path.name
    return df


def read_marker_report_metadata(path: Path) -> dict[str, object]:
    metadata: dict[str, object] = {
        "source_file": path.name,
        "search_query": "",
        "found_total": None,
        "selected_rows": None,
    }
    if path.suffix.lower() not in {".xlsx", ".xls", ".xlsm"}:
        return metadata

    try:
        params = pd.read_excel(path, sheet_name="Параметры поиска", dtype=str)
    except (ValueError, OSError) as exc:
        # ValueError covers "Worksheet not found" / wrong format; OSError covers
        # missing / unreadable files. Other errors must propagate.
        logger.info("Marker report metadata not loaded from %s: %s", path, exc)
        return metadata

    if params.empty or len(params.columns) < 2:
        return metadata

    left = params.iloc[:, 0].fillna("").astype(str).str.strip()
    right = params.iloc[:, 1].fillna("").astype(str).str.strip()
    pairs = dict(zip(left, right))

    metadata["search_query"] = pairs.get("Текстовое поле", "") or pairs.get("Текст запроса", "")
    metadata["found_total"] = pairs.get("Найдено публикаций всего*: ", "") or pairs.get("Найдено публикаций всего*:", "")
    metadata["selected_rows"] = pairs.get("Выбрано публикаций", "")
    return metadata


def summarize_marker_export(path: Path) -> dict[str, object]:
    meta = read_marker_report_metadata(path)
    df = read_marker_export(path)
    if df.empty:
        meta.update({"exported_rows": 0, "columns": ""})
        return meta

    meta.update(
        {
            "exported_rows": int(len(df)),
            "columns": " | ".join(df.columns.astype(str).tolist()),
        }
    )
    return meta


def summarize_marker_exports(raw_dir: Path | None = None) -> pd.DataFrame:
    rows = [summarize_marker_export(path) for path in list_marker_export_files(raw_dir)]
    return pd.DataFrame(rows)


def read_all_marker_exports(raw_dir: Path | None = None) -> pd.DataFrame:
    frames = []
    for path in list_marker_export_files(raw_dir):
        df = read_marker_export(path)
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True, sort=False)
