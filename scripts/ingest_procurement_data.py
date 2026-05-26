from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("src"))

from b2b.config import CFG
from b2b.live_ingestion import ingest_from_connector
from b2b.procurement_connectors import (
    ClearspendingConnector,
    MarkerAPIConnector,
    MarkerExcelConnector,
    MockLiveConnector,
)


def build_connector(args: argparse.Namespace):
    if args.source == "clearspending":
        return ClearspendingConnector()
    if args.source == "marker_excel":
        if not args.path:
            raise ValueError("--path is required for marker_excel")
        return MarkerExcelConnector(args.path)
    if args.source == "marker_api":
        return MarkerAPIConnector()
    if args.source == "mock":
        return MockLiveConnector()
    raise ValueError(f"Unsupported source: {args.source}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest procurement data into the operational SQLite database.")
    parser.add_argument(
        "--source",
        required=True,
        choices=["clearspending", "marker_excel", "marker_api", "mock"],
    )
    parser.add_argument("--path", help="Path to Marker CSV/XLSX export for marker_excel source.")
    parser.add_argument(
        "--db-path",
        default=str(CFG.operational_db),
        help="Operational database path. Defaults to the configured MVP operational DB.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    connector = build_connector(args)
    summary = ingest_from_connector(
        connector=connector,
        source=args.source,
        db_path=Path(args.db_path),
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
