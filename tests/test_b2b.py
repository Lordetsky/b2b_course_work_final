import math

import numpy as np
import pandas as pd
import pytest

from b2b.evaluation import (
    build_leave_one_out_splits,
    build_temporal_holdout_splits,
    coverage_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    knn_recommendations,
)
from b2b.factorization import BuyerSupplierNMF
from b2b.recommender import CustomerSimilarityRecommender


@pytest.fixture
def simple_interactions():
    return pd.DataFrame({
        "buyer_inn":    ["1", "1", "2", "2", "3", "3"],
        "supplier_inn": ["10", "11", "10", "12", "11", "13"],
    })


@pytest.fixture
def interactions_with_dates():
    return pd.DataFrame({
        "buyer_inn":    ["1", "1", "1", "2", "2"],
        "supplier_inn": ["10", "11", "12", "20", "21"],
        "publish_dt":   ["2024-01-01", "2024-04-01", "2024-03-01",
                         "2024-01-15", "2024-02-15"],
    })

class TestSplits:
    def test_loo_produces_targets(self, simple_interactions):
        train, targets = build_leave_one_out_splits(
            simple_interactions, seed=42, min_suppliers_per_buyer=2
        )
        assert set(targets.keys()) == {"1", "2", "3"}
        assert len(train) == len(simple_interactions) - 3

    def test_loo_target_not_in_train(self, simple_interactions):
        train, targets = build_leave_one_out_splits(simple_interactions, seed=42)
        for buyer, target_sup in targets.items():
            buyer_train_sups = train[train["buyer_inn"] == buyer]["supplier_inn"].tolist()
            assert target_sup not in buyer_train_sups, (
                f"Target {target_sup} for buyer {buyer} leaked into train!"
            )

    def test_temporal_holds_out_latest(self, interactions_with_dates):
        train, targets = build_temporal_holdout_splits(
            interactions_with_dates, min_suppliers_per_buyer=2
        )
        assert targets["1"] == "11"
        assert targets["2"] == "21"

    def test_temporal_target_not_in_train(self, interactions_with_dates):
        train, targets = build_temporal_holdout_splits(interactions_with_dates)
        for buyer, target_sup in targets.items():
            buyer_train_sups = train[train["buyer_inn"] == buyer]["supplier_inn"].tolist()
            assert target_sup not in buyer_train_sups

    def test_temporal_fallback_on_missing_dates(self, simple_interactions):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            train, targets = build_temporal_holdout_splits(simple_interactions)
        assert len(w) == 1
        assert "fallback" in str(w[0].message).lower()
        assert len(targets) > 0


class TestMetrics:
    def test_hit_at_k_exact(self):
        recs = {"a": ["s1", "s2", "s3"], "b": ["s3", "s4"]}
        targets = {"a": "s2", "b": "s4"}
        assert hit_at_k(recs, targets, k=3) == 1.0  # оба попали
        assert hit_at_k(recs, targets, k=1) == 0.0  # ни один не первый

    def test_hit_at_k_partial(self):
        recs = {"a": ["s1", "s2"], "b": ["s3"]}
        targets = {"a": "s2", "b": "s4"}
        assert hit_at_k(recs, targets, k=2) == 0.5

    def test_coverage_at_k(self):
        recs = {"a": ["s1"], "b": [], "c": ["s2", "s3"]}
        assert coverage_at_k(recs, k=1) == pytest.approx(2 / 3)

    def test_mrr_at_k_first_position(self):
        recs = {"a": ["s2", "s1"]}
        targets = {"a": "s2"}
        assert mrr_at_k(recs, targets, k=2) == pytest.approx(1.0)

    def test_mrr_at_k_second_position(self):
        recs = {"a": ["s1", "s2"]}
        targets = {"a": "s2"}
        assert mrr_at_k(recs, targets, k=2) == pytest.approx(0.5)

    def test_mrr_at_k_miss(self):
        recs = {"a": ["s1", "s3"]}
        targets = {"a": "s2"}
        assert mrr_at_k(recs, targets, k=2) == 0.0

    def test_ndcg_at_k_first_position(self):
        recs = {"a": ["s2"]}
        targets = {"a": "s2"}
        expected = 1.0 / math.log2(2)  # rank=1 → 1/log2(2) = 1.0
        assert ndcg_at_k(recs, targets, k=1) == pytest.approx(expected)

    def test_ndcg_at_k_second_position(self):
        recs = {"a": ["s1", "s2"]}
        targets = {"a": "s2"}
        expected = 1.0 / math.log2(3)  # rank=2 → 1/log2(3)
        assert ndcg_at_k(recs, targets, k=2) == pytest.approx(expected)

    def test_ndcg_at_k_miss(self):
        recs = {"a": ["s1", "s3"]}
        targets = {"a": "s2"}
        assert ndcg_at_k(recs, targets, k=2) == 0.0

    def test_mrr_better_than_hit_when_rank_matters(self):
        recs_good = {"a": ["s2", "s1", "s3", "s4", "s5"]}
        recs_bad  = {"a": ["s1", "s3", "s4", "s5", "s2"]}
        targets = {"a": "s2"}
        assert hit_at_k(recs_good, targets, 5) == hit_at_k(recs_bad, targets, 5)
        assert mrr_at_k(recs_good, targets, 5) > mrr_at_k(recs_bad, targets, 5)


class TestCustomerSimilarityRecommender:
    def test_fit_creates_matrix(self, simple_interactions):
        model = CustomerSimilarityRecommender().fit(simple_interactions)
        assert model.binary_matrix is not None
        assert model.binary_matrix.shape == (3, 4)  # 3 buyers, 4 suppliers

    def test_filters_seen_suppliers(self, simple_interactions):
        model = CustomerSimilarityRecommender(top_neighbors=2).fit(simple_interactions)
        recs = model.recommend_for_buyer("1", top_k=5, filter_seen=True)
        seen = {"10", "11"}
        for s in recs["supplier_inn"].tolist():
            assert s not in seen, f"Seen supplier {s} leaked into recommendations!"

    def test_returns_dataframe_with_expected_cols(self, simple_interactions):
        model = CustomerSimilarityRecommender().fit(simple_interactions)
        recs = model.recommend_for_buyer("2", top_k=3)
        assert set(recs.columns) == {"supplier_inn", "score", "seen_in_train"}

    def test_cold_start_buyer_returns_popularity(self, simple_interactions):
        model = CustomerSimilarityRecommender().fit(simple_interactions)
        recs = model.recommend_for_buyer("99", top_k=3, filter_seen=False)
        assert len(recs) > 0

    def test_explain_buyer_returns_neighbors(self, simple_interactions):
        model = CustomerSimilarityRecommender(top_neighbors=2).fit(simple_interactions)
        explanation = model.explain_buyer("1")
        assert "neighbors" in explanation
        assert isinstance(explanation["neighbors"], list)

    def test_explain_unknown_buyer(self, simple_interactions):
        model = CustomerSimilarityRecommender().fit(simple_interactions)
        explanation = model.explain_buyer("999")
        assert "error" in explanation

class TestNMF:
    def test_nmf_recommendations_have_scores(self, simple_interactions):
        model = BuyerSupplierNMF(n_components=2, random_state=42, max_iter=500)
        model.fit(simple_interactions)
        recs = model.recommend_for_buyer("1", top_k=3, filter_seen=True)
        assert list(recs.columns) == ["supplier_inn", "score", "seen_in_train"]
        assert recs["score"].notna().all()

    def test_nmf_filters_seen(self, simple_interactions):
        model = BuyerSupplierNMF(n_components=2, random_state=42, max_iter=500)
        model.fit(simple_interactions)
        recs = model.recommend_for_buyer("1", top_k=5, filter_seen=True)
        seen = {"10", "11"}
        for s in recs["supplier_inn"].tolist():
            assert s not in seen

    def test_knn_wrapper_works(self, simple_interactions):
        model = CustomerSimilarityRecommender(top_neighbors=2).fit(simple_interactions)
        buyers = ["1", "2", "3"]
        recs = knn_recommendations(model, buyers, k=3)
        assert set(recs.keys()) == {"1", "2", "3"}
        for rec_list in recs.values():
            assert isinstance(rec_list, list)
