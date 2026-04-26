from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..optimizer import ProcurementOptimizer
from ..recommender import MarkerTextRecommender
from ..similarity import BM25Similarity
from ..text_utils import normalize_text as _normalize_text
from .llm import _openai_chat_text


def _lazy(name: str):
    from .. import procurement_copilot as _pc

    return getattr(_pc, name)


@dataclass
class ProcurementStrategyEngine:
    purchases: pd.DataFrame | None = None
    supplier_offers: pd.DataFrame | None = None
    use_llm: bool = True

    def __post_init__(self):
        self.optimizer = ProcurementOptimizer(logistics_weight=0.30)
        if self.purchases is not None and not self.purchases.empty:
            self.optimizer.build_profiles_from_marker(self.purchases)
        normalize_supplier_offers = _lazy("normalize_supplier_offers")
        offers = self.supplier_offers if self.supplier_offers is not None else pd.DataFrame()
        self.offers_df = normalize_supplier_offers(offers)
        self.retriever: MarkerTextRecommender | None = None
        self._fit_retriever()

    def _fit_retriever(self) -> None:
        if self.offers_df.empty:
            self.retriever = None
            return
        items = self.offers_df.copy()
        items["item_id"] = items["offer_id"].astype(str)
        items["supplier_id"] = items["supplier_inn"].astype(str)
        items["item_text"] = items["offer_text"].fillna("").astype(str)
        self.retriever = MarkerTextRecommender(
            BM25Similarity(ngram_range=(1, 2), min_df=1),
            item_col="item_id",
            supplier_col="supplier_id",
        ).fit(items, text_col="item_text")

    def set_offers(self, offers: pd.DataFrame) -> None:
        normalize_supplier_offers = _lazy("normalize_supplier_offers")
        self.offers_df = normalize_supplier_offers(offers)
        self._fit_retriever()

    def append_offers(self, offers: pd.DataFrame) -> None:
        normalize_supplier_offers = _lazy("normalize_supplier_offers")
        merged = pd.concat([self.offers_df, normalize_supplier_offers(offers)], ignore_index=True)
        merged = merged.drop_duplicates(
            subset=["supplier_inn", "product_name", "material", "unit", "price_per_unit"],
            keep="last",
        ).reset_index(drop=True)
        self.offers_df = merged
        self._fit_retriever()

    def search_offers(self, query_text: str, request: dict[str, Any], top_k: int = 30) -> pd.DataFrame:
        if self.offers_df.empty or self.retriever is None:
            return pd.DataFrame()
        _product_type_match_score = _lazy("_product_type_match_score")
        _normalize_unit = _lazy("_normalize_unit")
        normalize_text = _lazy("_normalize_text")

        neighbors = self.retriever.sim.query_similar_text(query_text, top_k=max(top_k * 6, 60))
        if neighbors is None or neighbors.empty:
            return pd.DataFrame()
        valid_offer_ids = set(self.offers_df["offer_id"].astype(str))
        neighbors = neighbors[neighbors["item_id"].astype(str).isin(valid_offer_ids)].copy()
        if neighbors.empty:
            return pd.DataFrame()

        recs = (
            neighbors.groupby("item_id", as_index=False)["similarity"]
            .max()
            .rename(columns={"item_id": "offer_id", "similarity": "text_score"})
        )

        offers = self.offers_df.copy()
        scored = offers.merge(recs, on="offer_id", how="left")
        scored["text_score"] = scored["text_score"].fillna(0.0)

        scored["product_match"] = scored["offer_text"].map(
            lambda text: _product_type_match_score(str(text), request.get("product_types", []))
        )
        if request.get("product_types") and scored["product_match"].max() > 0:
            scored = scored[scored["product_match"] > 0].copy()

        if request.get("materials"):
            request_materials = {_normalize_text(m) for m in request["materials"]}
            scored["material_match"] = scored["material"].map(
                lambda m: 1.0 if _normalize_text(m) in request_materials else 0.0
            )
            if scored["material_match"].max() > 0:
                scored = scored[scored["material_match"] > 0].copy()
        else:
            scored["material_match"] = 0.5

        req_unit = _normalize_unit(request.get("unit", ""))
        if req_unit:
            scored["unit_match"] = (scored["unit"].map(_normalize_unit) == req_unit).astype(float)
            if scored["unit_match"].max() > 0:
                scored = scored[scored["unit_match"] > 0].copy()
        else:
            scored["unit_match"] = 0.5

        request_region = normalize_text(request.get("delivery_region", ""))
        scored["region_match"] = scored["region"].fillna("").astype(str).map(
            lambda value: 0.55
            if not request_region
            else 1.0
            if normalize_text(value) == request_region
            else 0.35
            if request_region and request_region in normalize_text(value)
            else 0.0
        )
        if request_region and (scored["region_match"] >= 0.99).any():
            scored = scored[scored["region_match"] >= 0.99].copy()

        max_lead_days = request.get("max_lead_days")
        if max_lead_days not in [None, ""]:
            try:
                max_lead_days = float(max_lead_days)
            except (TypeError, ValueError):
                max_lead_days = None
        else:
            max_lead_days = None
        scored["deadline_fit"] = scored["lead_days"].map(
            lambda value: 0.55
            if max_lead_days is None or pd.isna(value)
            else 1.0
            if float(value) <= max_lead_days
            else max(0.0, 1.0 - ((float(value) - max_lead_days) / max(max_lead_days, 1.0)))
        )

        requested_quantity = float(request.get("quantity") or 0.0)
        scored["quantity_fit"] = scored["available_quantity"].map(
            lambda value: 0.5
            if pd.isna(value) or requested_quantity <= 0
            else max(0.0, min(1.0, float(value) / max(requested_quantity, 1.0)))
        )

        quality_threshold = normalize_text(request.get("quality_threshold", "medium"))
        min_quality = {"low": 0.45, "medium": 0.60, "high": 0.82}.get(quality_threshold, 0.60)
        scored["quality_fit"] = scored["quality_score"].astype(float).map(
            lambda value: 0.55
            if pd.isna(value)
            else 1.0
            if float(value) >= min_quality
            else max(0.0, float(value) / max(min_quality, 1e-9))
        )

        query_terms = [normalize_text(term) for term in request.get("search_terms", []) if normalize_text(term)]
        if not query_terms:
            query_terms = [normalize_text(query_text)] if normalize_text(query_text) else []
        scored["query_term_score"] = scored["offer_text"].fillna("").astype(str).map(normalize_text).map(
            lambda text: 0.5
            if not query_terms
            else max(0.0, min(1.0, sum(1 for term in query_terms if term and term in text) / max(min(len(query_terms), 6), 1)))
        )

        if scored.empty:
            return pd.DataFrame()

        scored["signal_strength"] = (
            scored["text_score"].astype(float)
            + scored["product_match"].astype(float)
            + scored["material_match"].astype(float)
            + scored["query_term_score"].astype(float)
        )
        scored = scored[scored["signal_strength"] > 0].copy()
        if scored.empty:
            return pd.DataFrame()

        max_price = max(float(scored["price_per_unit"].max()), 1.0)
        scored["price_norm"] = 1.0 - (scored["price_per_unit"] / max_price).clip(0, 1)
        scored["ranking_score"] = (
            0.22 * scored["text_score"].astype(float)
            + 0.16 * scored["product_match"].astype(float)
            + 0.12 * scored["material_match"].astype(float)
            + 0.10 * scored["unit_match"].astype(float)
            + 0.10 * scored["query_term_score"].astype(float)
            + 0.10 * scored["region_match"].astype(float)
            + 0.07 * scored["deadline_fit"].astype(float)
            + 0.06 * scored["quantity_fit"].astype(float)
            + 0.04 * scored["quality_fit"].astype(float)
            + 0.03 * scored["quality_score"].astype(float)
            + 0.10 * scored["price_norm"].astype(float)
        )
        return (
            scored.sort_values(
                ["ranking_score", "region_match", "quantity_fit", "quality_score"],
                ascending=False,
            )
            .head(top_k)
            .reset_index(drop=True)
        )

    def explain_strategy(
        self,
        request: dict[str, Any],
        optimization: dict[str, Any],
        top_candidates: pd.DataFrame,
        strategy_variants: pd.DataFrame | None = None,
    ) -> str:
        build_plain_language_explanation = _lazy("build_plain_language_explanation")
        strategy = optimization.get("strategy", [])
        if not strategy:
            return optimization.get("error", "Не удалось построить стратегию.")

        llm_text = None
        if self.use_llm:
            llm_text = _openai_chat_text(
                system_prompt=(
                    "You are a B2B procurement copilot for Russian users. "
                    "Write in natural Russian, like a smart procurement analyst. "
                    "Explain what was understood from the request, what the recommended strategy is, "
                    "what the estimated total cost is, how goods cost differs from logistics, "
                    "what trade-offs exist, and how alternative strategies compare. "
                    "Be concrete, not robotic. Do not mention JSON or internal scores."
                ),
                user_prompt=json.dumps(
                    {
                        "request": request,
                        "strategy": strategy[:5],
                        "totals": optimization.get("totals", {}),
                        "top_candidates": top_candidates.head(5).to_dict("records"),
                        "strategy_variants": strategy_variants.to_dict("records")
                        if strategy_variants is not None and not strategy_variants.empty
                        else [],
                    },
                    ensure_ascii=False,
                ),
            )
        if llm_text:
            return llm_text
        return build_plain_language_explanation(request, optimization, top_candidates, strategy_variants)

    def recommend_strategy(
        self,
        query_text: str,
        buyer_inn: str,
        quantity: float | None = None,
        unit: str | None = None,
        quality_threshold: str | None = None,
    ) -> dict[str, Any]:
        if not str(query_text or "").strip():
            return {
                "error": "Опиши, пожалуйста, что именно нужно купить или собрать.",
                "request": {
                    "raw_query": "",
                    "clarification_questions": [
                        "Что именно нужно: товар, комплект, работы или полный проект?",
                        "Какой объём нужен и в каких единицах?",
                        "Куда нужна поставка?",
                    ],
                },
                "status": "clarification_needed",
                "assistant_message": (
                    "Сейчас в запросе слишком мало данных для подбора стратегии. "
                    "Если опишешь цель, объём и место поставки, я смогу собрать кандидатов "
                    "и объяснить логику выбора."
                ),
                "clarification_questions": [
                    "Что именно нужно: товар, комплект, работы или полный проект?",
                    "Какой объём нужен и в каких единицах?",
                    "Куда нужна поставка?",
                ],
            }
        parse_user_query = _lazy("parse_user_query")
        _normalize_unit = _lazy("_normalize_unit")
        request = parse_user_query(query_text, use_llm=self.use_llm)
        if quantity is not None:
            request["quantity"] = float(quantity)
        if unit:
            request["unit"] = _normalize_unit(unit)
        if quality_threshold:
            request["quality_threshold"] = quality_threshold

        request["assumed_defaults"] = []
        if not request.get("quantity"):
            request["quantity"] = 100.0
            request["assumed_defaults"].append("quantity=100")
        request["quantity"] = float(request.get("quantity") or 100.0)
        if not request.get("unit"):
            request["assumed_defaults"].append("unit=не указан")

        candidates = self.search_offers(query_text, request, top_k=30)
        if candidates.empty:
            return {
                "error": "Не найдено подходящих предложений поставщиков.",
                "request": request,
                "clarification_questions": request.get("clarification_questions", []),
                "status": "clarification_needed" if request.get("needs_clarification") else "no_candidates",
                "assistant_message": (
                    "Я понял запрос слишком широко или у нас не хватает подходящих офферов. "
                    "Ниже вопросы, которые помогут сузить подбор."
                ),
            }

        candidate_units = sorted(
            {
                _normalize_unit(unit)
                for unit in candidates["unit"].fillna("").astype(str).tolist()
                if _normalize_unit(unit)
            }
        )
        if not request.get("unit") and len(candidate_units) > 1:
            return {
                "request": request,
                "candidates": self.optimizer.compare_market_offers(candidates, buyer_inn=buyer_inn, request=request),
                "optimization": {
                    "error": (
                        "Сейчас среди кандидатов смешаны разные единицы измерения: "
                        + ", ".join(candidate_units)
                        + ". Для точного расчёта нужно уточнить, считаем ли мы материалы, "
                        "комплект, монтаж или отдельные позиции."
                    )
                },
                "explanation": (
                    "Чтобы не смешивать в одной стратегии, например, метры материалов и часы монтажа, "
                    "сначала нужно уточнить состав закупки и единицы расчёта."
                ),
                "assistant_message": (
                    "Я уже нашёл релевантные категории и предложения, но не хочу строить некорректный "
                    "split по разным единицам. " + request.get("summary", "")
                ),
                "clarification_questions": request.get("clarification_questions", []),
                "status": "clarification_needed",
            }

        comparison = self.optimizer.compare_market_offers(candidates, buyer_inn=buyer_inn, request=request)
        optimization = self.optimizer.optimize_market_offers(candidates, buyer_inn=buyer_inn, request=request)
        if "error" in optimization:
            return {
                "request": request,
                "candidates": comparison,
                "optimization": optimization,
                "explanation": optimization["error"],
                "assistant_message": (
                    "Я нашёл релевантные предложения, но пока не могу честно посчитать точный split "
                    "без дополнительных вводных. " + request.get("summary", "")
                ),
                "clarification_questions": request.get("clarification_questions", []),
                "status": "clarification_needed" if request.get("needs_clarification") else "draft_only",
            }
        strategy_variants = self.optimizer.compare_strategy_variants(candidates, buyer_inn=buyer_inn, request=request)
        explanation = self.explain_strategy(request, optimization, comparison, strategy_variants)
        status = "clarification_needed" if request.get("needs_clarification") else "ok"
        assistant_message = explanation
        if status == "clarification_needed":
            assistant_message = (
                "Я могу построить черновую стратегию по допущениям, но для точного расчёта "
                "лучше сначала уточнить несколько вещей.\n\n" + request.get("summary", "")
            )

        return {
            "request": request,
            "candidates": comparison,
            "optimization": optimization,
            "strategy_variants": strategy_variants,
            "explanation": explanation,
            "assistant_message": assistant_message,
            "clarification_questions": request.get("clarification_questions", []),
            "status": status,
        }
