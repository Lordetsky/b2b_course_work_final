from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("src"))

from b2b.config import CFG
from b2b.live_retrieval import LiveSupplierRetrievalService


def main() -> int:
    service = LiveSupplierRetrievalService(
        db_path=CFG.operational_db,
        index_path=CFG.live_retrieval_index_path,
    )
    result = service.rebuild_index()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
