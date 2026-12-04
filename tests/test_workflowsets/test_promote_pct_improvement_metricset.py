"""
Tests for three WorkflowSetResults ergonomic additions (_md/forecast_operator_enhancements_2026-08-10.md):

- promote(metric, threshold, direction) -- SS 2.6, model-promotion gating helper.
- pct_improvement_over_baseline(metric, baseline_wflow_id) -- SS 4.5, %-improvement-over-baseline.
- MetricSet -- SS 4.7, a reusable named {metric: weight} bundle with a flagged primary.

All three are validated against a REAL collect_metrics() frame produced by fitting a
WorkflowSet (linear_reg + decision_tree + rand_forest, over two formulas) on a real
slice of refinery_margins.csv, not synthetic/mock metrics.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_workflowsets.workflowset import (
    MetricSet,
    WorkflowSetResults,
    _resolve_primary_metric,
    _is_lower_better,
)
from py_parsnip import linear_reg, decision_tree, rand_forest
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# ---------------------------------------------------------------------------
# Real-data fixtures
# ---------------------------------------------------------------------------

_DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "_md",
    "__data",
    "refinery_margins.csv",
)


@pytest.fixture(scope="module")
def refinery_df():
    """Germany cracking-margin slice of the real refinery_margins dataset."""
    if not os.path.exists(_DATA_PATH):
        pytest.skip(f"refinery_margins.csv not found at {_DATA_PATH}")
    df = pd.read_csv(_DATA_PATH)
    df = df[df["country"] == "Germany"].copy()
    df = df.dropna(subset=["brent_cracking_nw_europe", "brent", "dubai", "wti"])
    df = df.rename(columns={"brent_cracking_nw_europe": "y"})
    df = df[["y", "brent", "dubai", "wti"]].reset_index(drop=True)
    assert len(df) > 30, "expected a non-trivial slice of real data"
    return df


@pytest.fixture(scope="module")
def fitted_results(refinery_df):
    """A fitted WorkflowSetResults from a real 2x3 cross of preprocessors/models."""
    formulas = ["y ~ brent", "y ~ brent + dubai"]
    models = [linear_reg(), decision_tree(), rand_forest(trees=10)]
    ws = WorkflowSet.from_cross(formulas=formulas, models=models)
    folds = vfold_cv(refinery_df, v=3, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = ws.fit_resamples(folds, metrics=metric_set(rmse, mae, r_squared))
    return results


@pytest.fixture(scope="module")
def wflow_ids(fitted_results):
    return fitted_results.collect_metrics()["wflow_id"].unique().tolist()


# ---------------------------------------------------------------------------
# Sanity: the real fitted results are well formed
# ---------------------------------------------------------------------------


def test_real_fitted_results_shape(fitted_results):
    cm = fitted_results.collect_metrics(summarize=True)
    assert cm["wflow_id"].nunique() == 6  # 2 formulas x 3 models
    assert set(cm["metric"].unique()) >= {"rmse", "mae", "r_squared"}


# ---------------------------------------------------------------------------
# MetricSet (SS 4.7)
# ---------------------------------------------------------------------------


class TestMetricSet:
    def test_construction_and_mapping_protocol(self):
        ms = MetricSet({"rmse": 0.5, "mae": 0.3, "r_squared": 0.2})
        assert dict(ms) == {"rmse": 0.5, "mae": 0.3, "r_squared": 0.2}
        assert len(ms) == 3
        assert set(ms) == {"rmse", "mae", "r_squared"}
        assert ms["rmse"] == 0.5
        assert "rmse" in ms

    def test_default_primary_is_first_key(self):
        ms = MetricSet({"rmse": 0.5, "mae": 0.3})
        assert ms.primary == "rmse"

    def test_explicit_primary(self):
        ms = MetricSet({"rmse": 0.5, "mae": 0.3}, primary="mae")
        assert ms.primary == "mae"

    def test_empty_metrics_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            MetricSet({})

    def test_invalid_primary_raises(self):
        with pytest.raises(ValueError, match="primary"):
            MetricSet({"rmse": 0.5}, primary="mae")

    def test_as_dict_returns_plain_dict_copy(self):
        ms = MetricSet({"rmse": 0.5, "mae": 0.3})
        d = ms.as_dict()
        assert type(d) is dict
        d["rmse"] = 999.0
        assert ms["rmse"] == 0.5  # copy, not a live view

    def test_resolve_primary_metric_unwraps_metricset(self):
        ms = MetricSet({"rmse": 0.5, "mae": 0.3}, primary="mae")
        assert _resolve_primary_metric(ms) == "mae"
        assert _resolve_primary_metric("rmse") == "rmse"

    def test_reused_across_multiple_rank_results_calls(self, fitted_results):
        """The whole point: build once, pass unmodified into >1 call."""
        ms = MetricSet({"rmse": 0.6, "mae": 0.2, "r_squared": 0.2}, primary="rmse")

        ranked_1 = fitted_results.rank_results(metrics=ms, n=10)
        ranked_2 = fitted_results.rank_results(metrics=ms, n=10)

        assert list(ranked_1["wflow_id"]) == list(ranked_2["wflow_id"])
        assert "composite_score" in ranked_1.columns
        assert len(ranked_1) == 6

    def test_metric_set_ranking_matches_equivalent_plain_dict(self, fitted_results):
        """A MetricSet must produce IDENTICAL output to the plain dict it wraps --
        it's documentation-only sugar, not a reimplementation of the ranking math."""
        weights = {"rmse": 0.5, "mae": 0.3, "r_squared": 0.2}
        ms = MetricSet(weights)

        via_dict = fitted_results.rank_results(metrics=weights, n=10)
        via_metricset = fitted_results.rank_results(metrics=ms, n=10)

        pd.testing.assert_frame_equal(
            via_dict.reset_index(drop=True), via_metricset.reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# promote() (SS 2.6)
# ---------------------------------------------------------------------------


class TestPromote:
    def test_promote_minimize_filters_correctly(self, fitted_results):
        ranked_all = fitted_results.rank_results(metric="rmse", n=10)
        median_rmse = float(ranked_all["rmse_mean"].median())

        promoted = fitted_results.promote(
            metric="rmse", threshold=median_rmse, direction="minimize"
        )
        assert (promoted["rmse_mean"] < median_rmse).all()
        # every promoted wflow_id really is below threshold in the full ranking
        full_below = ranked_all[ranked_all["rmse_mean"] < median_rmse]
        assert set(promoted["wflow_id"]) == set(full_below["wflow_id"])

    def test_promote_maximize_filters_correctly(self, fitted_results):
        ranked_all = fitted_results.rank_results(metric="r_squared", n=10)
        median_r2 = float(ranked_all["r_squared_mean"].median())

        promoted = fitted_results.promote(
            metric="r_squared", threshold=median_r2, direction="maximize"
        )
        assert (promoted["r_squared_mean"] > median_r2).all()

    def test_promote_same_column_shape_as_rank_results(self, fitted_results):
        ranked_all = fitted_results.rank_results(metric="rmse", n=10)
        promoted = fitted_results.promote(metric="rmse", threshold=1e9)
        assert list(promoted.columns) == list(ranked_all.columns)

    def test_promote_reranks_from_one(self, fitted_results):
        promoted = fitted_results.promote(metric="rmse", threshold=1e9)  # everything passes
        assert promoted["rank"].tolist() == list(range(1, len(promoted) + 1))
        assert len(promoted) == 6

    def test_promote_impossible_threshold_returns_empty(self, fitted_results):
        promoted = fitted_results.promote(metric="rmse", threshold=-1e9, direction="minimize")
        assert len(promoted) == 0
        assert "wflow_id" in promoted.columns

    def test_promote_default_direction_is_minimize(self, fitted_results):
        ranked_all = fitted_results.rank_results(metric="mae", n=10)
        threshold = float(ranked_all["mae_mean"].median())
        default_dir = fitted_results.promote(metric="mae", threshold=threshold)
        explicit_dir = fitted_results.promote(
            metric="mae", threshold=threshold, direction="minimize"
        )
        assert list(default_dir["wflow_id"]) == list(explicit_dir["wflow_id"])

    def test_promote_invalid_direction_raises(self, fitted_results):
        with pytest.raises(ValueError, match="minimize.*maximize|direction"):
            fitted_results.promote(metric="rmse", threshold=1.0, direction="sideways")

    def test_promote_accepts_metricset_primary(self, fitted_results):
        ms = MetricSet({"rmse": 1.0, "mae": 0.5}, primary="rmse")
        by_str = fitted_results.promote(metric="rmse", threshold=1e9)
        by_metricset = fitted_results.promote(metric=ms, threshold=1e9)
        assert list(by_str["wflow_id"]) == list(by_metricset["wflow_id"])

    def test_promote_unknown_metric_raises(self, fitted_results):
        with pytest.raises(ValueError):
            fitted_results.promote(metric="does_not_exist", threshold=1.0)

    def test_promote_is_thin_wrapper_not_reimplementation(self, fitted_results):
        """promote() must not compute its own aggregates -- every surviving row's
        <metric>_mean must equal what rank_results() independently reports."""
        ranked_all = fitted_results.rank_results(metric="rmse", n=10).set_index("wflow_id")
        promoted = fitted_results.promote(metric="rmse", threshold=1e9).set_index("wflow_id")
        for wf_id in promoted.index:
            assert promoted.loc[wf_id, "rmse_mean"] == pytest.approx(
                ranked_all.loc[wf_id, "rmse_mean"]
            )


# ---------------------------------------------------------------------------
# pct_improvement_over_baseline() (SS 4.5)
# ---------------------------------------------------------------------------


class TestPctImprovementOverBaseline:
    def test_baseline_row_is_zero(self, fitted_results, wflow_ids):
        baseline = wflow_ids[0]
        ranked = fitted_results.pct_improvement_over_baseline(
            metric="rmse", baseline_wflow_id=baseline
        )
        baseline_row = ranked[ranked["wflow_id"] == baseline]
        assert len(baseline_row) == 1
        assert baseline_row["rmse_pct_improvement"].iloc[0] == pytest.approx(0.0)

    def test_formula_matches_manual_computation_minimize_metric(self, fitted_results, wflow_ids):
        baseline = wflow_ids[0]
        ranked = fitted_results.pct_improvement_over_baseline(
            metric="rmse", baseline_wflow_id=baseline
        )
        baseline_rmse = float(ranked.loc[ranked["wflow_id"] == baseline, "rmse_mean"].iloc[0])
        for _, row in ranked.iterrows():
            expected = (baseline_rmse - row["rmse_mean"]) / abs(baseline_rmse) * 100.0
            assert row["rmse_pct_improvement"] == pytest.approx(expected)

    def test_formula_matches_manual_computation_maximize_metric(self, fitted_results, wflow_ids):
        assert _is_lower_better("r_squared") is False
        baseline = wflow_ids[0]
        ranked = fitted_results.pct_improvement_over_baseline(
            metric="r_squared", baseline_wflow_id=baseline
        )
        baseline_r2 = float(ranked.loc[ranked["wflow_id"] == baseline, "r_squared_mean"].iloc[0])
        for _, row in ranked.iterrows():
            expected = (row["r_squared_mean"] - baseline_r2) / abs(baseline_r2) * 100.0
            assert row["r_squared_pct_improvement"] == pytest.approx(expected)

    def test_positive_means_better_than_baseline_for_minimize_metric(
        self, fitted_results, wflow_ids
    ):
        ranked_all = fitted_results.rank_results(metric="rmse", n=10)
        worst_wf = ranked_all.iloc[-1]["wflow_id"]  # highest rmse => worst
        best_wf = ranked_all.iloc[0]["wflow_id"]  # lowest rmse => best

        ranked = fitted_results.pct_improvement_over_baseline(
            metric="rmse", baseline_wflow_id=worst_wf
        )
        best_row = ranked[ranked["wflow_id"] == best_wf]
        assert (best_row["rmse_pct_improvement"] > 0).all()

    def test_positive_means_better_than_baseline_for_maximize_metric_with_negative_baseline(
        self,
    ):
        """Regression test: a negative baseline value must not flip the sign of
        pct_improvement for maximize-goal metrics (e.g. r_squared). Before the
        fix, dividing by the raw (negative) baseline_value flipped the sign so
        a strictly-better candidate (-0.5 -> 0.5) was reported as a -200%
        "regression" instead of a +200% improvement."""
        info = pd.DataFrame(
            {
                "wflow_id": ["baseline", "candidate_better", "candidate_worse_but_still_better"],
                "preprocessor": ["p1", "p1", "p1"],
                "model": ["naive", "good", "mediocre"],
            }
        )
        wf_set = WorkflowSet(workflows={}, info=info)

        def _metrics(r2):
            return pd.DataFrame({"metric": ["r_squared"], "value": [r2]})

        results = [
            {"wflow_id": "baseline", "metrics": _metrics(-0.5)},
            {"wflow_id": "candidate_better", "metrics": _metrics(0.5)},
            {"wflow_id": "candidate_worse_but_still_better", "metrics": _metrics(-0.2)},
        ]
        wsr = WorkflowSetResults(results=results, workflow_set=wf_set, metrics=None)

        ranked = wsr.pct_improvement_over_baseline(metric="r_squared", baseline_wflow_id="baseline")
        ranked = ranked.set_index("wflow_id")

        # -0.5 -> 0.5 is a strict improvement: must be positive, not -200.0.
        assert ranked.loc["candidate_better", "r_squared_pct_improvement"] == pytest.approx(200.0)
        # -0.5 -> -0.2 is also a strict improvement (closer to a good fit):
        # must be positive, not negative.
        assert ranked.loc[
            "candidate_worse_but_still_better", "r_squared_pct_improvement"
        ] == pytest.approx(60.0)
        assert ranked.loc["baseline", "r_squared_pct_improvement"] == pytest.approx(0.0)

    def test_adds_column_alongside_existing_metric_columns(self, fitted_results, wflow_ids):
        ranked = fitted_results.pct_improvement_over_baseline(
            metric="rmse", baseline_wflow_id=wflow_ids[0]
        )
        assert "rmse_mean" in ranked.columns
        assert "rmse_pct_improvement" in ranked.columns
        assert "wflow_id" in ranked.columns
        assert len(ranked) == 6

    def test_unknown_baseline_raises(self, fitted_results):
        with pytest.raises(ValueError, match="not found"):
            fitted_results.pct_improvement_over_baseline(
                metric="rmse", baseline_wflow_id="does_not_exist_wflow"
            )

    def test_accepts_metricset_primary(self, fitted_results, wflow_ids):
        ms = MetricSet({"rmse": 1.0, "mae": 0.5}, primary="rmse")
        via_str = fitted_results.pct_improvement_over_baseline(
            metric="rmse", baseline_wflow_id=wflow_ids[0]
        )
        via_metricset = fitted_results.pct_improvement_over_baseline(
            metric=ms, baseline_wflow_id=wflow_ids[0]
        )
        pd.testing.assert_frame_equal(
            via_str.reset_index(drop=True), via_metricset.reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# Regression: mase/rmsse are scale-free, lower-is-better TS metrics that were
# missing from _MINIMIZE_METRICS, silently defaulting to "higher is better"
# and inverting rank_results()/pct_improvement_over_baseline() for them.
# ---------------------------------------------------------------------------


class TestScaleFreeTsMetricDirection:
    """mase/rmsse < 1 beats the naive-forecast baseline; lower is always
    better. A workflow with mase=0.5 (beats naive) must outrank one with
    mase=2.0 (much worse than naive), and must be reported as an
    *improvement* over it, not a regression."""

    @staticmethod
    def _build_results(metric_name, good_value, bad_value):
        info = pd.DataFrame(
            {
                "wflow_id": ["A_good", "B_bad"],
                "preprocessor": ["p1", "p1"],
                "model": ["lm_simple", "lm_extra"],
            }
        )
        wf_set = WorkflowSet(workflows={}, info=info)

        def _metrics(value):
            return pd.DataFrame({"metric": [metric_name], "value": [value]})

        results = [
            {"wflow_id": "A_good", "metrics": _metrics(good_value)},
            {"wflow_id": "B_bad", "metrics": _metrics(bad_value)},
        ]
        return WorkflowSetResults(results=results, workflow_set=wf_set, metrics=None)

    @pytest.mark.parametrize("metric_name", ["mase", "rmsse"])
    def test_rank_results_puts_lower_value_first(self, metric_name):
        results = self._build_results(metric_name, good_value=0.5, bad_value=2.0)
        ranked = results.rank_results(metric=metric_name, n=10)
        assert ranked.iloc[0]["wflow_id"] == "A_good"
        assert ranked.iloc[0]["rank"] == 1
        assert ranked.iloc[1]["wflow_id"] == "B_bad"

    @pytest.mark.parametrize("metric_name", ["mase", "rmsse"])
    def test_pct_improvement_over_baseline_sign_is_correct(self, metric_name):
        results = self._build_results(metric_name, good_value=0.5, bad_value=2.0)
        # Baseline is the GOOD (lower) workflow; the BAD (higher) workflow is
        # objectively worse, so its pct-improvement must be negative, never
        # the +300% a "higher is better" inversion would report.
        ranked = results.pct_improvement_over_baseline(
            metric=metric_name, baseline_wflow_id="A_good"
        ).set_index("wflow_id")
        pct_col = f"{metric_name}_pct_improvement"
        assert ranked.loc["A_good", pct_col] == pytest.approx(0.0)
        assert ranked.loc["B_bad", pct_col] < 0
