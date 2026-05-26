from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath("src"))

from b2b.live_demo import run_live_demo_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a live operational demo query.")
    parser.add_argument("--query", required=True, help="Free-form procurement request.")
    parser.add_argument("--buyer-inn", default="7700000000")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--category")
    parser.add_argument("--region")
    parser.add_argument("--quantity", type=float)
    parser.add_argument("--quality-threshold", choices=["low", "medium", "high"])
    parser.add_argument("--no-llm", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_live_demo_query(
        query_text=args.query,
        buyer_inn=args.buyer_inn,
        top_k=args.top_k,
        category=args.category,
        region=args.region,
        quantity=args.quantity,
        quality_threshold=args.quality_threshold,
        use_llm=not args.no_llm,
    )
    serializable = dict(result)
    if hasattr(serializable.get("retrieval_results"), "to_dict"):
        serializable["retrieval_results"] = serializable["retrieval_results"].to_dict("records")
    if hasattr(serializable.get("candidates"), "to_dict"):
        serializable["candidates"] = serializable["candidates"].to_dict("records")
    if hasattr(serializable.get("strategy_variants"), "to_dict"):
        serializable["strategy_variants"] = serializable["strategy_variants"].to_dict("records")
    print(json.dumps(serializable, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
