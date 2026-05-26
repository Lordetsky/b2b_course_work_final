from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .settings import get_settings


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class Config:
    project_root: Path = field(default_factory=_project_root)

    excel_path: Path = field(
        default_factory=lambda: _project_root()
        / "data"
        / "raw"
        / "Реестр Контроль - Результаты поиска 27.02.26 02-21.xlsx"
    )
    sheet_results: str = "Результаты поиска"
    sheet_params: str = "Параметры поиска"

    data_raw: Path = field(default_factory=lambda: _project_root() / "data" / "raw")
    data_interim: Path = field(default_factory=lambda: _project_root() / "data" / "interim")
    data_processed: Path = field(default_factory=lambda: _project_root() / "data" / "processed")
    reports_dir: Path = field(default_factory=lambda: _project_root() / "reports")
    reports_figures: Path = field(default_factory=lambda: _project_root() / "reports" / "figures")
    docs_dir: Path = field(default_factory=lambda: _project_root() / "docs")
    logs_dir: Path = field(default_factory=lambda: _project_root() / "logs")
    reference_data_dir: Path = field(default_factory=lambda: _project_root() / "data" / "raw" / "reference")
    supplier_catalogs_raw_dir: Path = field(
        default_factory=lambda: _project_root() / "data" / "raw" / "supplier_catalogs"
    )

    marker_allowed_ext: tuple[str, ...] = (".csv", ".tsv", ".xlsx", ".xls", ".xlsm")
    marker_login_url: str = "https://accounts.marker-zakupki.ru/"

    marker_purchases_parquet: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_purchases.parquet"
    )
    marker_purchases_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_purchases.csv"
    )
    marker_interactions_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_interactions.csv"
    )
    marker_suppliers_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_suppliers.csv"
    )
    marker_items_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_items.csv"
    )
    marker_export_stats_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_export_stats.csv"
    )
    marker_models_dir: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "marker_models"
    )
    supplier_offers_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "supplier_offers.csv"
    )
    procurement_runs_jsonl: Path = field(
        default_factory=lambda: _project_root() / "data" / "processed" / "procurement_runs.jsonl"
    )
    marker_quality_report: Path = field(
        default_factory=lambda: _project_root() / "reports" / "marker_data_quality.md"
    )
    marker_evaluation_report: Path = field(
        default_factory=lambda: _project_root() / "reports" / "marker_evaluation.md"
    )
    data_gap_report: Path = field(
        default_factory=lambda: _project_root() / "reports" / "data_gap_analysis.md"
    )
    procurement_demo_offers_csv: Path = field(
        default_factory=lambda: _project_root()
        / "data"
        / "raw"
        / "supplier_catalogs"
        / "demo_material_offers.csv"
    )
    okei_csv: Path = field(
        default_factory=lambda: _project_root() / "data" / "raw" / "reference" / "okei.csv"
    )

    random_state: int = 42

    @property
    def marker_raw_dir(self) -> Path:
        return get_settings().marker_raw_dir  # type: ignore[return-value]

    @property
    def operational_db(self) -> Path:
        return get_settings().operational_db  # type: ignore[return-value]

    @property
    def service_demo_db(self) -> Path:
        return get_settings().service_demo_db  # type: ignore[return-value]

    @property
    def live_retrieval_index_path(self) -> Path:
        return get_settings().live_retrieval_index_path  # type: ignore[return-value]


CFG = Config()
