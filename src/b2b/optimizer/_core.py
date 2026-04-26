from __future__ import annotations

import logging
import warnings
from typing import Literal

import numpy as np
import pandas as pd

from .explanations import (
    HIGH_QUALITY_THRESHOLD,
    build_historical_explanation,
    build_market_explanation,
)
from .logistics import inn_to_zone, logistics_cost
from .parsing import (
    extract_contract_amount,
    extract_unit,
    quality_tier_label,
    safe_float,
    safe_unit,
    strategy_variant_label,
)

logger = logging.getLogger(__name__)

QUALITY_THRESHOLDS = {"low": 0.20, "medium": 0.45, "high": 0.70}
MODEL_LOGISTICS_MARKUP = 1.0


class ProcurementOptimizer:
    def __init__(
        self,
        max_supplier_share: float = 1.0,
        logistics_weight: float = 0.30,
    ):
        self.max_supplier_share = max_supplier_share
        self.logistics_weight = logistics_weight
        self.supplier_profiles_: pd.DataFrame | None = None

    def build_profiles(
        self,
        interactions: pd.DataFrame,
        items: pd.DataFrame | None = None,
    ) -> "ProcurementOptimizer":
        df = interactions.copy()
        df["buyer_inn"] = df["buyer_inn"].astype(str)
        df["supplier_inn"] = df["supplier_inn"].astype(str)

        grp = df.groupby("supplier_inn").agg(
            num_contracts=("item_id", "count"),
            unique_buyers=("buyer_inn", "nunique"),
        ).reset_index()

        if items is not None and "bids_submitted" in items.columns:
            merged = df.merge(
                items[["item_id", "bids_submitted"]].drop_duplicates("item_id"),
                on="item_id",
                how="left",
            )
            competition = (
                merged.groupby("supplier_inn")["bids_submitted"]
                .mean()
                .reset_index()
                .rename(columns={"bids_submitted": "avg_competition"})
            )
            grp = grp.merge(competition, on="supplier_inn", how="left")
            grp["avg_competition"] = grp["avg_competition"].fillna(1.0)
        else:
            grp["avg_competition"] = 1.0

        for col in ["num_contracts", "unique_buyers", "avg_competition"]:
            mx = grp[col].max()
            grp[f"{col}_norm"] = (grp[col] / mx).clip(0, 1) if mx > 0 else 0.0

        grp["quality_score"] = (
            0.50 * grp["num_contracts_norm"]
            + 0.30 * grp["unique_buyers_norm"]
            + 0.20 * grp["avg_competition_norm"]
        ).clip(0, 1)

        if items is not None and "item_text" in items.columns:
            item_amounts = df.merge(
                items[["item_id", "item_text"]].drop_duplicates("item_id"),
                on="item_id",
                how="left",
            )
            item_amounts["contract_amount"] = item_amounts["item_text"].apply(extract_contract_amount)
            price_by_supplier = (
                item_amounts.groupby("supplier_inn")["contract_amount"]
                .median()
                .reset_index()
                .rename(columns={"contract_amount": "median_amount"})
            )
            grp = grp.merge(price_by_supplier, on="supplier_inn", how="left")
            grp["median_amount"] = grp["median_amount"].fillna(grp["median_amount"].median())
            mx = grp["median_amount"].max()
            grp["price_index"] = (
                (grp["median_amount"] / mx).clip(0, 1) * 0.8 + 0.2
            ) if mx > 0 else 1.0
        else:
            grp["price_index"] = (0.5 + 0.5 * grp["quality_score"]).clip(0.5, 1.5)

        grp["region_code"] = grp["supplier_inn"].apply(lambda x: str(x).strip()[:2])
        grp["zone"] = grp["supplier_inn"].apply(inn_to_zone)

        self.supplier_profiles_ = grp[
            ["supplier_inn", "num_contracts", "unique_buyers",
             "quality_score", "price_index", "region_code", "zone"]
        ].set_index("supplier_inn")

        return self

    def build_profiles_from_marker(self, purchases: pd.DataFrame) -> "ProcurementOptimizer":
        df = purchases.copy()
        if df.empty:
            self.supplier_profiles_ = pd.DataFrame(
                columns=[
                    "supplier_inn",
                    "num_contracts",
                    "unique_buyers",
                    "quality_score",
                    "price_index",
                    "median_amount",
                    "region_code",
                    "zone",
                    "top_category",
                    "top_region",
                ]
            ).set_index("supplier_inn")
            return self

        df["customer_inn"] = df["customer_inn"].astype(str)
        df["supplier_inn"] = df["supplier_inn"].astype(str)
        df["contract_amount"] = (
            pd.to_numeric(df.get("final_price"), errors="coerce")
            .fillna(pd.to_numeric(df.get("initial_price"), errors="coerce"))
            .fillna(0.0)
        )

        def top_value(series: pd.Series) -> str:
            vals = series.dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            return vals.value_counts().index[0] if not vals.empty else ""

        grp = df.groupby("supplier_inn").agg(
            num_contracts=("purchase_id", "nunique"),
            unique_buyers=("customer_inn", "nunique"),
            median_amount=("contract_amount", "median"),
            top_category=("okpd2_name", top_value),
            top_region=("region", top_value),
        ).reset_index()

        grp["category_diversity"] = (
            df.groupby("supplier_inn")["okpd2_code"].nunique().reindex(grp["supplier_inn"]).values
        )
        for col in ["num_contracts", "unique_buyers", "category_diversity"]:
            mx = grp[col].max()
            grp[f"{col}_norm"] = (grp[col] / mx).clip(0, 1) if mx and mx > 0 else 0.0

        grp["quality_score"] = (
            0.55 * grp["num_contracts_norm"]
            + 0.30 * grp["unique_buyers_norm"]
            + 0.15 * grp["category_diversity_norm"]
        ).clip(0, 1)

        median_amount = grp["median_amount"].fillna(grp["median_amount"].median()).fillna(0.0)
        mx_amount = median_amount.max()
        grp["price_index"] = (median_amount / mx_amount).clip(0, 1) * 0.8 + 0.2 if mx_amount > 0 else 1.0
        grp["median_amount"] = median_amount
        grp["region_code"] = grp["supplier_inn"].astype(str).str[:2]
        grp["zone"] = grp["supplier_inn"].apply(inn_to_zone)

        self.supplier_profiles_ = grp[
            [
                "supplier_inn",
                "num_contracts",
                "unique_buyers",
                "quality_score",
                "price_index",
                "median_amount",
                "region_code",
                "zone",
                "top_category",
                "top_region",
            ]
        ].set_index("supplier_inn")
        return self

    def optimize(
        self,
        candidate_inns: list[str],
        buyer_inn: str,
        demand: float = 100.0,
        quality_threshold: Literal["low", "medium", "high"] = "medium",
        item_text: str = "",
    ) -> dict:
        try:
            from scipy.optimize import linprog
        except ImportError:
            return {"error": "scipy не установлен. Запустите: pip install scipy"}

        if self.supplier_profiles_ is None:
            return {"error": "Сначала вызовите build_profiles()"}

        candidates = [str(s) for s in candidate_inns]
        known = [s for s in candidates if s in self.supplier_profiles_.index]
        if not known:
            return {"error": "Нет профилей для кандидатов в базе"}

        prof = self.supplier_profiles_.loc[known].copy()
        n = len(prof)

        prof["logistics"] = prof.index.map(lambda s: logistics_cost(s, buyer_inn))
        prof["total_cost"] = prof["price_index"] + self.logistics_weight * prof["logistics"]

        unit, unit_factor = extract_unit(item_text)
        q_min = QUALITY_THRESHOLDS[quality_threshold]

        c = prof["total_cost"].values.astype(float)
        q = prof["quality_score"].values.astype(float)

        A_eq = np.ones((1, n))
        b_eq = np.array([1.0])
        A_ub = (-q).reshape(1, n)
        b_ub = np.array([-q_min])
        bounds = [(0.0, self.max_supplier_share)] * n

        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

        feasible = result.success
        if feasible:
            shares = result.x
        else:
            warnings.warn(
                "LP не сошёлся (возможно, нельзя удовлетворить quality constraint). "
                "Используется quality-weighted fallback.",
                UserWarning,
            )
            shares = q / q.sum()

        strategy = []
        for i, (inn, row) in enumerate(prof.iterrows()):
            share = float(shares[i])
            if share < 0.01:
                continue
            volume = round(share * demand * unit_factor, 2)
            strategy.append({
                "rank": 0,
                "supplier_inn": inn,
                "share_pct": round(share * 100, 1),
                "volume": volume,
                "unit": unit,
                "quality_score": round(float(row["quality_score"]), 3),
                "quality_tier": quality_tier_label(float(row["quality_score"])),
                "price_index": round(float(row["price_index"]), 3),
                "logistics_cost": round(float(row["logistics"]), 3),
                "total_cost_index": round(float(row["total_cost"]) * share, 4),
                "region_code": row["region_code"],
                "num_contracts": int(row["num_contracts"]),
                "unique_buyers": int(row["unique_buyers"]),
            })

        strategy = sorted(strategy, key=lambda x: -x["share_pct"])
        for i, s in enumerate(strategy):
            s["rank"] = i + 1

        weighted_quality = sum(s["quality_score"] * s["share_pct"] / 100 for s in strategy)
        total_cost_index = sum(s["total_cost_index"] for s in strategy)
        is_split = len(strategy) > 1
        num_regions = len({s["region_code"] for s in strategy})

        explanation = build_historical_explanation(
            strategy, quality_threshold, q_min,
            weighted_quality, is_split, num_regions, unit, feasible,
        )

        return {
            "strategy": strategy,
            "totals": {
                "weighted_quality": round(weighted_quality, 3),
                "total_cost_index": round(total_cost_index, 4),
                "is_split_strategy": is_split,
                "num_active_suppliers": len(strategy),
                "num_regions": num_regions,
            },
            "params": {
                "demand": demand,
                "unit": unit,
                "quality_threshold": quality_threshold,
                "q_min": q_min,
                "buyer_inn": buyer_inn,
                "feasible": feasible,
            },
            "explanation": explanation,
        }

    def compare_suppliers(
        self,
        candidate_inns: list[str],
        buyer_inn: str,
        demand: float = 100.0,
        item_text: str = "",
    ) -> pd.DataFrame:
        if self.supplier_profiles_ is None:
            raise ValueError("Сначала вызовите build_profiles() или build_profiles_from_marker().")

        candidates = [str(x) for x in candidate_inns]
        known = [s for s in candidates if s in self.supplier_profiles_.index]
        if not known:
            return pd.DataFrame()

        unit, unit_factor = extract_unit(item_text)
        prof = self.supplier_profiles_.loc[known].copy()
        prof["supplier_inn"] = prof.index.astype(str)
        prof["logistics_cost"] = prof["supplier_inn"].map(lambda s: logistics_cost(s, buyer_inn))
        prof["total_cost_index"] = prof["price_index"] + self.logistics_weight * prof["logistics_cost"]
        prof["expected_total_cost"] = prof["total_cost_index"] * demand * unit_factor
        prof["quality_tier"] = prof["quality_score"].map(quality_tier_label)
        prof["unit"] = unit

        cols = [
            "supplier_inn",
            "quality_score",
            "quality_tier",
            "price_index",
            "logistics_cost",
            "total_cost_index",
            "expected_total_cost",
            "median_amount",
            "top_category",
            "top_region",
            "num_contracts",
            "unique_buyers",
            "unit",
        ]
        return prof[cols].sort_values(
            ["total_cost_index", "quality_score"], ascending=[True, False]
        ).reset_index(drop=True)

    def optimize_market_offers(
        self,
        offers: pd.DataFrame,
        buyer_inn: str,
        request: dict,
    ) -> dict:
        try:
            from scipy.optimize import linprog
        except ImportError:
            return {"error": "scipy не установлен. Запустите: pip install scipy"}

        if offers is None or offers.empty:
            return {"error": "Нет предложений поставщиков для оптимизации."}

        demand = max(safe_float(request.get("quantity"), 0.0), 0.0)
        if demand <= 0:
            return {"error": "Не удалось определить объём закупки."}

        quality_threshold = str(request.get("quality_threshold") or "medium")
        q_min = QUALITY_THRESHOLDS.get(quality_threshold, QUALITY_THRESHOLDS["medium"])
        req_unit = safe_unit(request.get("unit"))
        req_materials = {str(x).strip().lower() for x in request.get("materials", []) if str(x).strip()}
        critical_share = min(max(safe_float(request.get("critical_share"), 0.0), 0.0), 1.0)
        max_lead_days = request.get("max_lead_days")
        priorities = {str(x).strip().lower() for x in request.get("priorities", []) if str(x).strip()}
        strategy_mode = str(request.get("strategy_mode") or "balanced").strip().lower()
        supplier_share_cap = 0.65 if strategy_mode == "split_strategy" else float(self.max_supplier_share)

        prof = offers.copy()
        prof["supplier_inn"] = prof["supplier_inn"].astype(str)
        prof["price_per_unit"] = prof["price_per_unit"].map(lambda x: safe_float(x, default=np.nan))
        prof["available_quantity"] = prof["available_quantity"].map(lambda x: safe_float(x, default=0.0))
        prof["min_order_quantity"] = prof["min_order_quantity"].map(lambda x: safe_float(x, default=0.0))
        prof["quality_score"] = prof["quality_score"].map(lambda x: min(max(safe_float(x, default=0.6), 0.0), 1.0))
        prof["lead_days"] = prof["lead_days"].map(lambda x: safe_float(x, default=14.0))
        prof["unit"] = prof["unit"].map(safe_unit)
        prof["material"] = prof["material"].fillna("").astype(str)
        prof["region"] = prof["region"].fillna("").astype(str)
        prof["product_name"] = prof["product_name"].fillna("").astype(str)
        prof = prof.dropna(subset=["price_per_unit"])

        if req_unit:
            unit_mask = prof["unit"] == req_unit
            if unit_mask.any():
                prof = prof[unit_mask].copy()

        if req_materials:
            material_mask = prof["material"].astype(str).str.lower().isin(req_materials)
            offer_text_mask = prof["offer_text"].fillna("").astype(str).str.lower().apply(
                lambda text: any(material in text for material in req_materials)
            )
            combined_mask = material_mask | offer_text_mask
            if combined_mask.any():
                prof = prof[combined_mask].copy()

        if prof.empty:
            return {"error": "После фильтрации по материалу и единице не осталось подходящих предложений."}

        if max_lead_days not in [None, ""] and not pd.isna(max_lead_days):
            max_lead_days_f = safe_float(max_lead_days, default=0.0)
            lead_mask = prof["lead_days"] <= max_lead_days_f
            if lead_mask.any():
                prof = prof[lead_mask].copy()

        if prof["available_quantity"].sum() < demand:
            return {
                "error": (
                    f"Недостаточный суммарный объём предложений: доступно "
                    f"{prof['available_quantity'].sum():.2f}, требуется {demand:.2f}."
                )
            }

        prof["logistics_cost"] = prof["supplier_inn"].map(lambda s: logistics_cost(s, buyer_inn))
        max_lead = max(float(prof["lead_days"].max()), 1.0)
        prof["lead_penalty"] = prof["lead_days"] / max_lead

        logistics_weight_eff = self.logistics_weight + (0.15 if "logistics" in priorities else 0.0)
        lead_weight = 0.15 if "speed" in priorities else 0.05
        quality_bonus = 0.08 if "quality" in priorities else 0.03
        if strategy_mode == "cheapest":
            logistics_weight_eff = 0.20 + (0.10 if "logistics" in priorities else 0.0)
            lead_weight = 0.03
            quality_bonus = 0.02
        elif strategy_mode == "fastest":
            logistics_weight_eff = 0.45
            lead_weight = 0.55
            quality_bonus = 0.05
        elif strategy_mode == "highest_quality":
            logistics_weight_eff = 0.25
            lead_weight = 0.08
            quality_bonus = 0.22
            q_min = max(q_min, QUALITY_THRESHOLDS["high"])

        prof["effective_cost"] = (
            prof["price_per_unit"]
            + logistics_weight_eff * prof["logistics_cost"]
            + lead_weight * prof["lead_penalty"]
            - quality_bonus * prof["quality_score"]
        )

        n = len(prof)
        c = prof["effective_cost"].values.astype(float)
        q = prof["quality_score"].values.astype(float)

        A_eq = np.ones((1, n))
        b_eq = np.array([demand])

        a_rows = [(-q).reshape(1, n)[0]]
        b_rows = np.array([-q_min * demand])

        supplier_groups = prof.groupby("supplier_inn").indices
        if supplier_share_cap < 0.999999:
            for _supplier_inn, idxs in supplier_groups.items():
                row = np.zeros(n)
                row[list(idxs)] = 1.0
                a_rows.append(row)
                b_rows = np.append(b_rows, supplier_share_cap * demand)

        if critical_share > 0:
            high_quality_mask = (prof["quality_score"] >= HIGH_QUALITY_THRESHOLD).astype(float).values
            if high_quality_mask.sum() > 0:
                a_rows.append(-high_quality_mask)
                b_rows = np.append(b_rows, -critical_share * demand)

        A_ub = np.vstack(a_rows) if a_rows else None
        b_ub = b_rows if len(b_rows) else None
        bounds = [(0.0, max(safe_float(avail, 0.0), 0.0)) for avail in prof["available_quantity"].values]

        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

        feasible = bool(result.success)
        if feasible:
            allocations = result.x
        else:
            warnings.warn(
                "LP не сошёлся для рыночных офферов. Используется quality-weighted fallback.",
                UserWarning,
            )
            fallback_weights = np.maximum(q, 1e-6)
            allocations = demand * fallback_weights / fallback_weights.sum()
            allocations = np.minimum(allocations, prof["available_quantity"].values.astype(float))
            scale = demand / max(allocations.sum(), 1e-6)
            allocations = allocations * scale

        strategy: list[dict] = []
        total_goods_cost = 0.0
        total_logistics_cost = 0.0
        for i, (_, row) in enumerate(prof.iterrows()):
            quantity = float(allocations[i])
            if quantity <= 1e-6:
                continue
            goods_cost = float(quantity * row["price_per_unit"])
            logistics_cost_estimate = float(goods_cost * row["logistics_cost"] * MODEL_LOGISTICS_MARKUP)
            total_cost = goods_cost + logistics_cost_estimate
            total_goods_cost += goods_cost
            total_logistics_cost += logistics_cost_estimate
            strategy.append({
                "rank": 0,
                "offer_id": row.get("offer_id", f"offer_{i+1}"),
                "supplier_inn": row["supplier_inn"],
                "supplier_name": row.get("supplier_name", ""),
                "product_name": row.get("product_name", ""),
                "material": row.get("material", ""),
                "unit": row.get("unit", req_unit or "шт"),
                "allocated_quantity": round(quantity, 2),
                "share_pct": round(100.0 * quantity / demand, 1),
                "price_per_unit": round(float(row["price_per_unit"]), 2),
                "goods_cost": round(goods_cost, 2),
                "estimated_logistics_cost": round(logistics_cost_estimate, 2),
                "expected_cost": round(total_cost, 2),
                "quality_score": round(float(row["quality_score"]), 3),
                "quality_tier": quality_tier_label(float(row["quality_score"])),
                "lead_days": round(float(row["lead_days"]), 1),
                "logistics_cost": round(float(row["logistics_cost"]), 3),
                "region": row.get("region", ""),
                "available_quantity": round(float(row["available_quantity"]), 2),
                "certifications": row.get("certifications", ""),
            })

        strategy = sorted(strategy, key=lambda item: (-item["share_pct"], item["expected_cost"]))
        for idx, row in enumerate(strategy, start=1):
            row["rank"] = idx

        weighted_quality = sum(row["quality_score"] * row["allocated_quantity"] / demand for row in strategy)
        weighted_lead_days = sum(row["lead_days"] * row["allocated_quantity"] / demand for row in strategy)
        unique_materials = len({row["material"] for row in strategy if row["material"]})
        explanation = build_market_explanation(
            strategy=strategy,
            request=request,
            demand=demand,
            feasible=feasible,
            weighted_quality=weighted_quality,
            weighted_lead_days=weighted_lead_days,
        )

        return {
            "strategy": strategy,
            "totals": {
                "demand": round(demand, 2),
                "estimated_goods_cost": round(total_goods_cost, 2),
                "estimated_logistics_cost": round(total_logistics_cost, 2),
                "estimated_total_cost": round(total_goods_cost + total_logistics_cost, 2),
                "weighted_quality": round(weighted_quality, 3),
                "weighted_lead_days": round(weighted_lead_days, 2),
                "num_active_suppliers": len({row["supplier_inn"] for row in strategy}),
                "num_active_offers": len(strategy),
                "unique_materials": unique_materials,
                "is_split_strategy": len(strategy) > 1,
            },
            "params": {
                "buyer_inn": buyer_inn,
                "quality_threshold": quality_threshold,
                "q_min": q_min,
                "critical_share": critical_share,
                "requested_unit": req_unit,
                "requested_materials": sorted(req_materials),
                "max_lead_days": max_lead_days,
                "priorities": sorted(priorities),
                "strategy_mode": strategy_mode,
                "feasible": feasible,
            },
            "explanation": explanation,
        }

    def compare_market_offers(
        self,
        offers: pd.DataFrame,
        buyer_inn: str,
        request: dict,
    ) -> pd.DataFrame:
        if offers is None or offers.empty:
            return pd.DataFrame()

        prof = offers.copy()
        prof["supplier_inn"] = prof["supplier_inn"].astype(str)
        prof["price_per_unit"] = prof["price_per_unit"].map(safe_float)
        prof["available_quantity"] = prof["available_quantity"].map(safe_float)
        prof["quality_score"] = prof["quality_score"].map(
            lambda x: min(max(safe_float(x, 0.6), 0.0), 1.0)
        )
        prof["lead_days"] = prof["lead_days"].map(lambda x: safe_float(x, 14.0))
        prof["unit"] = prof["unit"].map(safe_unit)
        prof["logistics_cost"] = prof["supplier_inn"].map(lambda s: logistics_cost(s, buyer_inn))
        prof["quality_tier"] = prof["quality_score"].map(quality_tier_label)
        qty = max(safe_float(request.get("quantity"), 0.0), 0.0)
        prof["expected_goods_cost"] = prof["price_per_unit"] * qty
        prof["expected_logistics_cost"] = (
            prof["expected_goods_cost"] * prof["logistics_cost"] * MODEL_LOGISTICS_MARKUP
        )
        prof["expected_total_cost"] = prof["expected_goods_cost"] + prof["expected_logistics_cost"]
        cols = [
            "offer_id",
            "supplier_inn",
            "supplier_name",
            "product_name",
            "material",
            "unit",
            "price_per_unit",
            "available_quantity",
            "quality_score",
            "quality_tier",
            "lead_days",
            "logistics_cost",
            "expected_goods_cost",
            "expected_logistics_cost",
            "expected_total_cost",
            "region",
            "certifications",
        ]
        return prof[cols].sort_values(
            ["price_per_unit", "quality_score", "lead_days"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

    def compare_strategy_variants(
        self,
        offers: pd.DataFrame,
        buyer_inn: str,
        request: dict,
    ) -> pd.DataFrame:
        if offers is None or offers.empty:
            return pd.DataFrame()

        base_request = dict(request)
        base_priorities = list(base_request.get("priorities", []))
        scenario_defs = [
            (
                "balanced",
                strategy_variant_label("balanced"),
                {**base_request, "strategy_mode": "balanced", "priorities": base_priorities},
            ),
            (
                "cheapest",
                strategy_variant_label("cheapest"),
                {
                    **base_request,
                    "strategy_mode": "cheapest",
                    "priorities": sorted(set(base_priorities + ["price"])),
                },
            ),
            (
                "fastest",
                strategy_variant_label("fastest"),
                {
                    **base_request,
                    "strategy_mode": "fastest",
                    "priorities": sorted(set(base_priorities + ["speed", "logistics"])),
                },
            ),
            (
                "highest_quality",
                strategy_variant_label("highest_quality"),
                {
                    **base_request,
                    "strategy_mode": "highest_quality",
                    "quality_threshold": "high",
                    "critical_quality_threshold": "high",
                    "priorities": sorted(set(base_priorities + ["quality"])),
                },
            ),
        ]

        rows: list[dict] = []
        for variant_id, variant_label, variant_request in scenario_defs:
            result = self.optimize_market_offers(offers, buyer_inn=buyer_inn, request=variant_request)
            if "error" in result:
                rows.append(
                    {
                        "variant_id": variant_id,
                        "variant_label": variant_label,
                        "status": "unavailable",
                        "status_label": "Нужно уточнение",
                        "estimated_total_cost": np.nan,
                        "estimated_goods_cost": np.nan,
                        "estimated_logistics_cost": np.nan,
                        "weighted_quality": np.nan,
                        "weighted_lead_days": np.nan,
                        "num_active_suppliers": np.nan,
                        "is_split_strategy": np.nan,
                        "top_supplier_inn": "",
                        "top_product_name": "",
                        "notes": str(result["error"]),
                    }
                )
                continue

            totals = result.get("totals", {})
            strategy = result.get("strategy", [])
            top = strategy[0] if strategy else {}
            rows.append(
                {
                    "variant_id": variant_id,
                    "variant_label": variant_label,
                    "status": "ok",
                    "status_label": "Готово",
                    "estimated_total_cost": totals.get("estimated_total_cost"),
                    "estimated_goods_cost": totals.get("estimated_goods_cost"),
                    "estimated_logistics_cost": totals.get("estimated_logistics_cost"),
                    "weighted_quality": totals.get("weighted_quality"),
                    "weighted_lead_days": totals.get("weighted_lead_days"),
                    "num_active_suppliers": totals.get("num_active_suppliers"),
                    "is_split_strategy": totals.get("is_split_strategy"),
                    "top_supplier_inn": top.get("supplier_inn", ""),
                    "top_product_name": top.get("product_name", ""),
                    "notes": result.get("explanation", ""),
                }
            )

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        base_row = out[out["variant_id"] == "balanced"].head(1)
        base_cost = (
            float(base_row["estimated_total_cost"].iloc[0])
            if not base_row.empty and pd.notna(base_row["estimated_total_cost"].iloc[0])
            else np.nan
        )
        base_lead = (
            float(base_row["weighted_lead_days"].iloc[0])
            if not base_row.empty and pd.notna(base_row["weighted_lead_days"].iloc[0])
            else np.nan
        )
        if pd.notna(base_cost):
            out["delta_vs_balanced_cost"] = out["estimated_total_cost"] - base_cost
        else:
            out["delta_vs_balanced_cost"] = np.nan
        if pd.notna(base_lead):
            out["delta_vs_balanced_lead_days"] = out["weighted_lead_days"] - base_lead
        else:
            out["delta_vs_balanced_lead_days"] = np.nan
        return out
