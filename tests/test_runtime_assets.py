from __future__ import annotations

import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from b2b.runtime_assets import ensure_packaged_data_unpacked, load_marker_history


class RuntimeAssetsTests(unittest.TestCase):
    def test_load_marker_history_falls_back_to_csv_when_parquet_engine_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "marker_purchases.csv"
            parquet_path = root / "marker_purchases.parquet"
            expected = pd.DataFrame([{"purchase_id": "p-1", "item_text": "demo"}])
            expected.to_csv(csv_path, index=False)
            parquet_path.write_bytes(b"not-a-real-parquet-file")

            with mock.patch("pandas.read_parquet", side_effect=ImportError("pyarrow missing")):
                actual = load_marker_history(
                    parquet_path=parquet_path,
                    csv_path=csv_path,
                    project_root=root,
                )

            pd.testing.assert_frame_equal(actual, expected)

    def test_ensure_packaged_data_unpacked_restores_missing_processed_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_dir = root / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            archive_path = data_dir / "processed.zip"
            payload = "purchase_id,item_text\np-1,demo\n"

            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("processed/marker_purchases.csv", payload)

            restored = ensure_packaged_data_unpacked(project_root=root)

            self.assertEqual(restored["processed"], 1)
            self.assertEqual((data_dir / "processed" / "marker_purchases.csv").read_text(encoding="utf-8"), payload)

    def test_ensure_packaged_data_unpacked_replaces_placeholder_operational_db(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_dir = root / "data"
            processed_dir = data_dir / "processed"
            processed_dir.mkdir(parents=True, exist_ok=True)
            archive_path = data_dir / "processed.zip"
            target_db = processed_dir / "operational_demo.sqlite3"

            with sqlite3.connect(target_db) as conn:
                conn.execute("CREATE TABLE supplier_offers (id INTEGER PRIMARY KEY, offer_title TEXT)")

            source_db = root / "seed.sqlite3"
            with sqlite3.connect(source_db) as conn:
                conn.execute("CREATE TABLE supplier_offers (id INTEGER PRIMARY KEY, offer_title TEXT)")
                conn.execute("INSERT INTO supplier_offers (offer_title) VALUES ('Seed offer')")

            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.write(source_db, arcname="processed/operational_demo.sqlite3")

            restored = ensure_packaged_data_unpacked(project_root=root)

            self.assertEqual(restored["processed"], 1)
            with sqlite3.connect(target_db) as conn:
                count = conn.execute("SELECT COUNT(*) FROM supplier_offers").fetchone()[0]
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
