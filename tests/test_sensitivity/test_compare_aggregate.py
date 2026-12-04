"""Tests for cross-fit aggregate score construction (py_sensitivity.compare).

Covers F-027: ``_build_aggregate_scores`` must report ``n_samples_used`` as the
typical PER-FIT sample size (mean across fits), not the sum across fits. Summing
reported N_fits x per-fit count, which consumers misread as evidential weight.

These tests use only module-level helper functions (prefixed ``_f027_``) and no
pytest fixtures, so they cannot collide with fixtures in
``tests/test_sensitivity/conftest.py``.
"""

from __future__ import annotations

import pandas as pd

from py_sensitivity.compare import _build_aggregate_scores


def _f027_make_score_df(n_fits, features=("x1", "x2"), n_samples=100, label="model_id"):
    """Build a long per-fit score frame where every feature appears in every fit.

    Each (fit, feature) row carries ``n_samples_used == n_samples``.
    """
    rows = []
    for fit_idx in range(n_fits):
        fit_id = f"fit_{fit_idx}"
        for feat in features:
            rows.append(
                {
                    "baked_feature": feat,
                    "feature": feat,
                    "importance": 0.5 + 0.01 * fit_idx,
                    "n_samples_used": n_samples,
                    label: fit_id,
                }
            )
    return pd.DataFrame(rows)


def _f027_call_build(df, n_fits, aggregate="mean", label="model_id", allow_partial=False):
    return _build_aggregate_scores(
        df,
        label=label,
        aggregate=aggregate,
        method="permutation",
        fits={},
        n_fits_succeeded=n_fits,
        allow_partial=allow_partial,
    )


class TestNSamplesUsedAggregation:
    """F-027: n_samples_used is reported as the per-fit mean, not the sum."""

    def test_n_samples_used_is_per_fit_mean_not_sum(self):
        n_fits = 4
        per_fit_n = 100
        df = _f027_make_score_df(n_fits=n_fits, features=("x1", "x2"), n_samples=per_fit_n)

        result, dropped = _f027_call_build(df, n_fits=n_fits, aggregate="mean")

        assert dropped == []
        assert not result.empty
        # Each feature appears in all n_fits fits with n_samples_used=per_fit_n.
        # Mean across fits == per_fit_n; the old (buggy) sum would be n_fits*per_fit_n.
        for _, row in result.iterrows():
            assert row["n_samples_used"] == per_fit_n
            assert row["n_samples_used"] != n_fits * per_fit_n

    def test_n_samples_used_mean_with_varying_sizes(self):
        # x1 appears in 2 fits with 80 and 120 samples -> mean 100 (not sum 200).
        rows = [
            {
                "baked_feature": "x1",
                "feature": "x1",
                "importance": 0.5,
                "n_samples_used": 80,
                "model_id": "fit_0",
            },
            {
                "baked_feature": "x1",
                "feature": "x1",
                "importance": 0.6,
                "n_samples_used": 120,
                "model_id": "fit_1",
            },
        ]
        df = pd.DataFrame(rows)

        result, dropped = _f027_call_build(df, n_fits=2, aggregate="mean")

        assert dropped == []
        x1_n = int(result.loc[result["feature"] == "x1", "n_samples_used"].iloc[0])
        assert x1_n == 100  # mean(80, 120), not the sum 200

    def test_n_samples_used_independent_of_aggregate_choice(self):
        # The importance aggregation method must not change n_samples_used: it is
        # always the per-fit mean.
        n_fits = 3
        per_fit_n = 50
        df = _f027_make_score_df(n_fits=n_fits, features=("x1",), n_samples=per_fit_n)

        for agg in ("mean", "median", "max"):
            result, dropped = _f027_call_build(df, n_fits=n_fits, aggregate=agg)
            assert dropped == []
            n_used = int(result.loc[result["feature"] == "x1", "n_samples_used"].iloc[0])
            assert n_used == per_fit_n
            assert n_used != n_fits * per_fit_n


class TestAggregateRowRanking:
    """The aggregate ('__aggregate__') rows must carry their own rank /
    importance_category, sorted by the just-computed aggregate importance —
    not left blank (NaN) for SensitivityResult._normalize_scores to skip,
    and not inherited from whatever order groupby("feature", sort=False)
    first saw each feature name in.
    """

    def test_rank_column_is_populated(self):
        df = _f027_make_score_df(n_fits=2, features=("x1", "x2", "x3"), n_samples=100)
        result, dropped = _f027_call_build(df, n_fits=2, aggregate="mean")

        assert dropped == []
        assert "rank" in result.columns
        assert result["rank"].notna().all()
        assert sorted(result["rank"].tolist()) == [1, 2, 3]

    def test_rank_follows_aggregate_importance_not_first_fit_order(self):
        # Feature-name insertion order (from the first fit) is x1, x2, x3, but
        # the *aggregate* importance ranks them x3 > x1 > x2. Before the fix,
        # rank was left as NaN and unrelated to importance; a naive fix that
        # merely copies the first fit's order would also fail this test.
        rows = [
            # fit_0: x1 highest, x2 mid, x3 lowest (establishes insertion order)
            {
                "baked_feature": "x1",
                "feature": "x1",
                "importance": 0.8,
                "n_samples_used": 100,
                "model_id": "fit_0",
            },
            {
                "baked_feature": "x2",
                "feature": "x2",
                "importance": 0.5,
                "n_samples_used": 100,
                "model_id": "fit_0",
            },
            {
                "baked_feature": "x3",
                "feature": "x3",
                "importance": 0.1,
                "n_samples_used": 100,
                "model_id": "fit_0",
            },
            # fit_1: x3 dominates by a wide margin, x1 still matters, x2 is weak
            {
                "baked_feature": "x1",
                "feature": "x1",
                "importance": 0.7,
                "n_samples_used": 100,
                "model_id": "fit_1",
            },
            {
                "baked_feature": "x2",
                "feature": "x2",
                "importance": 0.05,
                "n_samples_used": 100,
                "model_id": "fit_1",
            },
            {
                "baked_feature": "x3",
                "feature": "x3",
                "importance": 2.0,
                "n_samples_used": 100,
                "model_id": "fit_1",
            },
        ]
        df = pd.DataFrame(rows)

        result, dropped = _f027_call_build(df, n_fits=2, aggregate="mean")

        assert dropped == []
        # mean importance: x1=0.75, x2=0.275, x3=1.05 -> true order x3, x1, x2
        by_feature = result.set_index("feature")
        assert by_feature.loc["x3", "rank"] == 1
        assert by_feature.loc["x1", "rank"] == 2
        assert by_feature.loc["x2", "rank"] == 3
        # rows must also be physically sorted by rank (top_n relies on this)
        assert result["feature"].tolist() == ["x3", "x1", "x2"]

    def test_importance_category_is_populated(self):
        df = _f027_make_score_df(n_fits=2, features=("x1", "x2", "x3"), n_samples=100)
        result, dropped = _f027_call_build(df, n_fits=2, aggregate="mean")

        assert dropped == []
        assert "importance_category" in result.columns
        assert result["importance_category"].notna().all()
        assert set(result["importance_category"]).issubset({"critical", "moderate", "minor"})
