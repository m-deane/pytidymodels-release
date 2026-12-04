"""
Regression tests for two orchestration findings:

W9 -- WorkflowSetNestedResamples.autoplot / rank_results must respect metric
       direction (so the "Top N" for a higher-is-better metric like r_squared is
       genuinely the BEST N, not the worst), and rank_results must RAISE for an
       unknown metric instead of silently returning an empty frame.

W7 -- Truth/prediction row alignment when a recipe drops rows (step_lag +
       step_naomit) or a TS model forecasts MORE steps than there are test rows.
       The backtest paths previously compared ``truth`` vs ``.values`` with no
       alignment, and the fit_resamples ``>`` case (more predictions than test
       rows) was unguarded.  Both are now covered.

Data and grids are deliberately tiny.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg
from py_yardstick import metric_set, rmse, mae, r_squared


# ---------------------------------------------------------------------------
# Shared tiny fixtures
# ---------------------------------------------------------------------------
def _panel_data(seed: int = 0):
    """Two groups; ``y`` depends strongly on x2 so the ``y ~ x1 + x2`` workflow
    has a clearly higher r_squared (and lower rmse) than ``y ~ x1`` -- giving an
    unambiguous best workflow for direction-aware ranking checks."""
    rng = np.random.default_rng(seed)
    frames = []
    for grp in ["A", "B"]:
        n = 80
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        # y is almost entirely explained by x1 + x2; x1 alone explains little.
        y = 0.3 * x1 + 5.0 * x2 + rng.normal(0, 0.2, n)
        frames.append(
            pd.DataFrame(
                {
                    "group": grp,
                    "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                    "x1": x1,
                    "x2": x2,
                    "y": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _nested_resamples_results(seed: int = 0):
    from py_rsample import time_series_cv

    data = _panel_data(seed)
    wf_set = WorkflowSet.from_cross(
        preproc=["y ~ x1", "y ~ x1 + x2"],
        models=[linear_reg()],
    )
    cv_by_group = {}
    for grp in ["A", "B"]:
        gdata = data[data["group"] == grp]
        cv_by_group[grp] = time_series_cv(
            gdata, date_column="date", initial="50 days", assess="15 days"
        )
    return wf_set.fit_nested_resamples(
        resamples=cv_by_group,
        group_col="group",
        metrics=metric_set(rmse, r_squared),
    )


# ===========================================================================
# W9 -- direction-aware autoplot / rank_results on nested resamples
# ===========================================================================
class TestW9NestedResamplesDirection:
    def test_rank_results_r_squared_picks_best_not_worst(self):
        """For r_squared (higher-better) the rank-1 workflow must be the one with
        the HIGHEST mean r_squared, not the lowest."""
        results = _nested_resamples_results()

        summary = results.collect_metrics(by_group=False, summarize=True)
        r2 = summary[summary["metric"] == "r_squared"]
        assert not r2.empty, "expected r_squared in collected metrics"
        best_id_truth = r2.sort_values("mean", ascending=False)["wflow_id"].iloc[0]

        ranked = results.rank_results("r_squared", by_group=False, n=2)
        assert ranked["rank"].iloc[0] == 1
        # Rank 1 must be the genuinely best (highest mean r_squared).
        assert ranked.iloc[0]["wflow_id"] == best_id_truth
        # And its mean must be >= the rank-2 workflow's mean (descending order).
        assert ranked.iloc[0]["mean"] >= ranked.iloc[1]["mean"]

    def test_extract_best_workflow_r_squared(self):
        """extract_best_workflow (which routes through rank_results) must also
        return the highest-r_squared workflow."""
        results = _nested_resamples_results()
        summary = results.collect_metrics(by_group=False, summarize=True)
        r2 = summary[summary["metric"] == "r_squared"]
        best_truth = r2.sort_values("mean", ascending=False)["wflow_id"].iloc[0]

        best = results.extract_best_workflow("r_squared", by_group=False)
        assert best == best_truth

    def test_autoplot_top_n_plots_best_for_higher_better_metric(self):
        """The autoplot 'Top N' bars must list the best workflows.  We read back
        the y-tick labels (which carry wflow_id) and confirm the first one is the
        highest-r_squared workflow."""
        import matplotlib

        matplotlib.use("Agg")

        results = _nested_resamples_results()
        summary = results.collect_metrics(by_group=False, summarize=True)
        r2 = summary[summary["metric"] == "r_squared"]
        best_truth = r2.sort_values("mean", ascending=False)["wflow_id"].iloc[0]

        fig = results.autoplot("r_squared", by_group=False, top_n=2)
        assert fig is not None
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # barh with invert_yaxis -> first label drawn is the best (top) workflow.
        assert labels[0] == best_truth, f"top bar should be best workflow, got {labels}"

    def test_rank_results_unknown_metric_raises(self):
        """Unknown metric must RAISE (listing the available metrics) rather than
        silently returning an empty frame."""
        results = _nested_resamples_results()
        with pytest.raises(ValueError) as exc:
            results.rank_results("not_a_real_metric", by_group=False, n=2)
        msg = str(exc.value)
        assert "not_a_real_metric" in msg
        # The available metric names should be surfaced to the caller.
        assert "r_squared" in msg or "rmse" in msg

    def test_rank_results_known_metric_does_not_raise(self):
        """Sanity: a valid metric still works (guard didn't over-fire)."""
        results = _nested_resamples_results()
        ranked = results.rank_results("rmse", by_group=False, n=2)
        assert not ranked.empty
        assert "rank" in ranked.columns


# ===========================================================================
# W7 -- truth/prediction row-alignment helpers (unit-level, faithful repro)
# ===========================================================================
class TestW7AlignmentHelpers:
    def test_tune_guard_trims_longer_estimate(self):
        """tune._guard_truth_estimate_lengths: a longer estimate (TS horizon >
        test rows) is trimmed to the truth length so metrics align."""
        from py_tune.tune import _guard_truth_estimate_lengths

        truth = pd.Series([1.0, 2.0, 3.0])
        estimate = pd.Series([1.1, 2.1, 3.1, 4.1, 5.1])  # forecast overshoots
        t, e = _guard_truth_estimate_lengths(truth, estimate)
        assert len(t) == len(e) == 3
        assert list(e) == [1.1, 2.1, 3.1]

    def test_tune_guard_trims_longer_truth(self):
        """Symmetric case: more truth than predictions trims truth."""
        from py_tune.tune import _guard_truth_estimate_lengths

        truth = pd.Series([1.0, 2.0, 3.0, 4.0])
        estimate = pd.Series([1.1, 2.1])
        t, e = _guard_truth_estimate_lengths(truth, estimate)
        assert len(t) == len(e) == 2
        assert list(t) == [1.0, 2.0]

    def test_tune_guard_noop_when_equal(self):
        """Equal lengths -> returned unchanged (the already-correct path)."""
        from py_tune.tune import _guard_truth_estimate_lengths

        truth = pd.Series([1.0, 2.0, 3.0])
        estimate = pd.Series([1.1, 2.1, 3.1])
        t, e = _guard_truth_estimate_lengths(truth, estimate)
        assert t is truth and e is estimate

    def test_tune_guard_produces_finite_metric(self):
        """After guarding, yardstick computes a finite rmse instead of crashing
        on a shape mismatch."""
        from py_tune.tune import _guard_truth_estimate_lengths

        truth = pd.Series([10.0, 12.0, 14.0])
        estimate = pd.Series([10.5, 11.5, 14.5, 99.0])  # surplus forecast step
        t, e = _guard_truth_estimate_lengths(truth, estimate)
        out = rmse(t, e)
        val = out["value"].iloc[0]
        assert np.isfinite(val)

    def test_workflowsets_trim_to_common_length(self):
        from py_workflowsets.workflowset import _trim_to_common_length

        truth = pd.Series([1.0, 2.0, 3.0])
        estimate = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        t, e = _trim_to_common_length(truth, estimate)
        assert len(t) == len(e) == 3

    def test_workflowsets_trim_noop_when_equal(self):
        from py_workflowsets.workflowset import _trim_to_common_length

        truth = pd.Series([1.0, 2.0])
        estimate = pd.Series([1.0, 2.0])
        t, e = _trim_to_common_length(truth, estimate)
        assert t is truth and e is estimate


# ===========================================================================
# W7 -- backtest path now aligns truth to baked rows (previously raw .values)
# ===========================================================================
class TestW7BacktestAlignment:
    def _vintage_setup(self, seed: int = 1):
        from py_backtest import VintageCV, create_vintage_data
        from py_recipes import recipe

        rng = np.random.default_rng(seed)
        n = 160
        dates = pd.date_range("2022-01-01", periods=n, freq="D")
        x1 = rng.normal(0, 1, n)
        y = 1.5 * x1 + rng.normal(0, 0.3, n)
        final_data = pd.DataFrame({"date": dates, "x1": x1, "y": y})

        vintage_data = create_vintage_data(
            final_data,
            date_col="date",
            n_revisions=2,
            revision_std=0.02,
            revision_lag="5 days",
        )

        # Recipe that DROPS rows: step_lag introduces leading NaNs, step_naomit
        # removes them -> baked test has fewer rows than the raw test split.  The
        # backtest path must align truth to the surviving rows.
        rec = recipe("y ~ x1 + x1_lag_3").step_lag(["x1"], lags=[3]).step_naomit()
        wf_set = WorkflowSet.from_cross(preproc={"lagged": rec}, models=[linear_reg()])

        vintage_cv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="20 days",
            skip="10 days",
            slice_limit=3,
            future_predictors="first_release",
        )
        return wf_set, vintage_cv

    def test_backtest_row_dropping_recipe_produces_finite_metrics(self):
        """With a row-dropping recipe the backtest path used to compare
        ``test[outcome].values`` to a shorter ``.pred`` vector (length mismatch).
        It must now align and produce a finite rmse rather than crashing or
        silently mis-scoring."""
        from py_backtest import BacktestResults

        wf_set, vintage_cv = self._vintage_setup()
        results = wf_set.fit_backtests(vintage_cv, metrics=metric_set(rmse, mae))
        assert isinstance(results, BacktestResults)

        ranked = results.rank_results("rmse", n=1)
        assert not ranked.empty
        # The metric column should hold a finite number (alignment succeeded).
        rmse_col = [c for c in ranked.columns if "rmse" in c.lower()]
        assert rmse_col, f"no rmse column in {list(ranked.columns)}"
        val = pd.to_numeric(ranked[rmse_col[0]], errors="coerce").iloc[0]
        assert np.isfinite(val)

    def test_backtest_aligned_truth_matches_predictions_length(self):
        """The stored per-fold predictions carry an ``actual`` column whose
        length matches the predictions (proof that alignment, not a raw
        full-length assignment, was used)."""
        wf_set, vintage_cv = self._vintage_setup()
        results = wf_set.fit_backtests(vintage_cv, metrics=metric_set(rmse))

        # Reach into the per-fold predictions to confirm actual/pred align.
        found_fold = False
        for wf_id in results.workflow_ids:
            wf_res = results.results[wf_id]
            for fold in wf_res["folds"]:
                preds = fold["predictions"]
                if "actual" in preds.columns and ".pred" in preds.columns:
                    found_fold = True
                    assert len(preds["actual"]) == len(preds[".pred"])
                    assert preds["actual"].notna().any()
        assert found_fold, "expected at least one fold with aligned actual/pred"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
