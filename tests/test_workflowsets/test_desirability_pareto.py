"""
Tests for WorkflowSetResults.desirability() and WorkflowSetResults.pareto().

Both methods are validated against a REAL collect_metrics() frame produced by
fitting a WorkflowSet on refinery_margins.csv (Germany cracking margin series),
not synthetic/mock metrics.

desirability(): Derringer-Suich absolute-target desirability with a geometric
    mean composite (zero-tolerance: any metric scoring 0 zeroes the overall).
pareto(): NSGA-II non-dominated sorting over chosen metrics, reusing the
    refactored module-level fast_non_dominated_sort from py_recipes.utils.nsga2.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_workflowsets.workflowset import WorkflowSetResults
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
    """A fitted WorkflowSetResults from a real 3x3 cross of preprocessors/models."""
    formulas = ["y ~ brent", "y ~ brent + dubai", "y ~ brent + dubai + wti"]
    models = [linear_reg(), decision_tree(), rand_forest(trees=20)]
    ws = WorkflowSet.from_cross(formulas=formulas, models=models)
    folds = vfold_cv(refinery_df, v=3, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = ws.fit_resamples(folds, metrics=metric_set(rmse, mae, r_squared))
    return results


@pytest.fixture(scope="module")
def metrics_frame(fitted_results):
    """The real summarized collect_metrics() frame the methods consume."""
    return fitted_results.collect_metrics(summarize=True)


# ---------------------------------------------------------------------------
# Sanity: the real metrics frame is well formed
# ---------------------------------------------------------------------------


def test_real_collect_metrics_shape(metrics_frame):
    assert {"wflow_id", "metric", "mean", "preprocessor", "model"}.issubset(metrics_frame.columns)
    assert metrics_frame["wflow_id"].nunique() == 9  # 3 formulas x 3 models
    assert set(metrics_frame["metric"].unique()) >= {"rmse", "mae", "r_squared"}


# ---------------------------------------------------------------------------
# desirability()
# ---------------------------------------------------------------------------


class TestDesirability:
    def test_returns_ranked_frame_with_expected_columns(self, fitted_results):
        d = fitted_results.desirability(
            targets={
                "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                "r_squared": {"goal": "maximize", "low": -1.5, "high": 0.1},
            }
        )
        assert list(d.columns)[:5] == [
            "rank",
            "wflow_id",
            "preprocessor",
            "model",
            "desirability",
        ]
        assert "d_rmse" in d.columns
        assert "d_r_squared" in d.columns
        assert len(d) == 9

    def test_desirability_in_unit_interval(self, fitted_results):
        d = fitted_results.desirability(
            targets={
                "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                "r_squared": {"goal": "maximize", "low": -1.5, "high": 0.1},
            }
        )
        assert (d["desirability"] >= 0.0).all()
        assert (d["desirability"] <= 1.0).all()
        for col in ("d_rmse", "d_r_squared"):
            assert (d[col] >= 0.0).all() and (d[col] <= 1.0).all()

    def test_rank_is_sorted_descending_by_desirability(self, fitted_results):
        d = fitted_results.desirability(
            targets={
                "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                "r_squared": {"goal": "maximize", "low": -1.5, "high": 0.1},
            }
        )
        # rank 1..n monotone increasing
        assert d["rank"].tolist() == list(range(1, len(d) + 1))
        # desirability monotone non-increasing
        vals = d["desirability"].values
        assert np.all(np.diff(vals) <= 1e-12)

    def test_absolute_target_floor(self, fitted_results):
        """A workflow at/above the unacceptable bound on a metric scores d=0 there."""
        d = fitted_results.desirability(
            targets={"rmse": {"goal": "minimize", "low": 2.4, "high": 4.0}}
        )
        # rmse means on this slice top out below 4.0, so d_rmse should be > 0;
        # tighten the unacceptable bound to below the best rmse -> all d_rmse 0.
        cm = fitted_results.collect_metrics()
        best_rmse = cm[cm["metric"] == "rmse"]["mean"].min()
        d_floor = fitted_results.desirability(
            targets={
                "rmse": {
                    "goal": "minimize",
                    "low": best_rmse - 1.0,
                    "high": best_rmse - 0.01,
                }
            }
        )
        assert (d_floor["d_rmse"] == 0.0).all()
        assert (d_floor["desirability"] == 0.0).all()

    def test_zero_tolerance_geometric_mean(self, fitted_results):
        """If any metric is unachievable (d=0), overall desirability collapses to 0."""
        # r_squared on this slice is all <= ~0; demand r2 >= 0.9 -> impossible.
        d = fitted_results.desirability(
            targets={
                "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                "r_squared": {"goal": "maximize", "low": 0.9, "high": 0.99},
            }
        )
        # d_rmse can be > 0 but the zero r_squared must zero the composite.
        assert (d["d_r_squared"] == 0.0).all()
        assert (d["desirability"] == 0.0).all()

    def test_zero_weight_excludes_metric_from_zero_tolerance_gate(self, fitted_results):
        """A metric explicitly weighted to 0 must not veto the composite via the
        zero-tolerance gate, even when its own d-score is 0 (unachievable target).

        Regression test: the gate previously ORed in every metric's (d <= 0)
        unconditionally, ignoring weight, so a weight-0 metric could still force
        the whole desirability to 0 -- contradicting the weighted geometric mean's
        own log_sum term, which already contributes exactly 0 for weight 0.
        """
        targets = {
            "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
            # r_squared on this slice tops out well below 0.9 -> always d=0.
            "r_squared": {"goal": "maximize", "low": 0.9, "high": 0.99},
        }
        zero_weighted = fitted_results.desirability(
            targets, weights={"rmse": 1.0, "r_squared": 0.0}
        )
        rmse_only = fitted_results.desirability({"rmse": targets["rmse"]})

        assert (zero_weighted["d_r_squared"] == 0.0).all()
        # despite d_r_squared == 0 everywhere, the 0-weighted metric must not
        # zero out every workflow's composite.
        assert (zero_weighted["desirability"] > 0.0).any()

        merged = zero_weighted.set_index("wflow_id")["desirability"].align(
            rmse_only.set_index("wflow_id")["desirability"]
        )
        assert np.allclose(merged[0].values, merged[1].values)

    def test_non_zero_when_targets_achievable(self, fitted_results):
        d = fitted_results.desirability(
            targets={
                "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                "r_squared": {"goal": "maximize", "low": -1.5, "high": 0.1},
            }
        )
        assert (d["desirability"] > 0.0).any()

    def test_exponent_makes_ramp_stricter(self, fitted_results):
        """A larger exponent on a minimize metric lowers interior desirabilities."""
        base = fitted_results.desirability(
            targets={"rmse": {"goal": "minimize", "low": 2.4, "high": 4.0}}
        ).set_index("wflow_id")["d_rmse"]
        strict = fitted_results.desirability(
            targets={"rmse": {"goal": "minimize", "low": 2.4, "high": 4.0, "exponent": 3.0}}
        ).set_index("wflow_id")["d_rmse"]
        base, strict = base.align(strict)
        interior = (base > 0.0) & (base < 1.0)
        assert interior.any()
        assert (strict[interior] <= base[interior] + 1e-9).all()
        assert (strict[interior] < base[interior]).any()

    def test_weights_change_ranking_vs_equal(self, fitted_results):
        targets = {
            "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
            "mae": {"goal": "minimize", "low": 1.8, "high": 3.5},
        }
        equal = fitted_results.desirability(targets)
        weighted = fitted_results.desirability(targets, weights={"rmse": 0.9, "mae": 0.1})
        # Both produce valid composites in [0, 1]; weighting is honoured (the
        # composite for at least one workflow differs from the equal-weight run).
        merged = equal.set_index("wflow_id")["desirability"].align(
            weighted.set_index("wflow_id")["desirability"]
        )
        assert not np.allclose(merged[0].values, merged[1].values)

    def test_missing_metric_warns_and_skips(self, fitted_results):
        with pytest.warns(UserWarning, match="not found"):
            d = fitted_results.desirability(
                targets={
                    "rmse": {"goal": "minimize", "low": 2.4, "high": 4.0},
                    "does_not_exist": {"goal": "minimize", "low": 0.0, "high": 1.0},
                }
            )
        assert "d_rmse" in d.columns
        assert "d_does_not_exist" not in d.columns

    def test_empty_targets_raises(self, fitted_results):
        with pytest.raises(ValueError, match="non-empty"):
            fitted_results.desirability(targets={})

    def test_invalid_goal_raises(self, fitted_results):
        with pytest.raises(ValueError, match="minimize.*maximize|goal"):
            fitted_results.desirability(
                targets={"rmse": {"goal": "lower", "low": 1.0, "high": 2.0}}
            )

    def test_missing_bounds_raises(self, fitted_results):
        with pytest.raises(ValueError, match="low.*high|bounds"):
            fitted_results.desirability(targets={"rmse": {"goal": "minimize", "low": 1.0}})

    def test_equal_bounds_raises(self, fitted_results):
        with pytest.raises(ValueError, match="low != high"):
            fitted_results.desirability(
                targets={"rmse": {"goal": "minimize", "low": 2.0, "high": 2.0}}
            )

    def test_no_requested_metric_present_raises(self, fitted_results):
        with pytest.raises(ValueError, match="None of the requested"):
            fitted_results.desirability(
                targets={"ghost": {"goal": "minimize", "low": 0.0, "high": 1.0}}
            )


# ---------------------------------------------------------------------------
# pareto()
# ---------------------------------------------------------------------------


class TestPareto:
    def test_returns_frame_with_pareto_rank(self, fitted_results):
        p = fitted_results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})
        assert "pareto_rank" in p.columns
        assert {"wflow_id", "preprocessor", "model"}.issubset(p.columns)
        # raw metric means are surfaced for readability
        assert "rmse" in p.columns and "r_squared" in p.columns
        assert len(p) == 9

    def test_pareto_ranks_non_negative_and_zero_present(self, fitted_results):
        p = fitted_results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})
        assert (p["pareto_rank"] >= 0).all()
        assert (p["pareto_rank"] == 0).any()  # there is always a front

    def test_sorted_by_rank_then_first_minimize_metric(self, fitted_results):
        p = fitted_results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})
        # pareto_rank non-decreasing
        assert p["pareto_rank"].is_monotonic_increasing
        # within rank 0, rmse non-decreasing
        front = p[p["pareto_rank"] == 0]
        assert front["rmse"].is_monotonic_increasing

    def test_return_all_false_returns_only_front(self, fitted_results):
        front = fitted_results.pareto(
            metrics={"rmse": "minimize", "r_squared": "maximize"},
            return_all=False,
        )
        assert (front["pareto_rank"] == 0).all()
        full = fitted_results.pareto(
            metrics={"rmse": "minimize", "r_squared": "maximize"},
            return_all=True,
        )
        assert len(front) == (full["pareto_rank"] == 0).sum()
        assert len(front) <= len(full)

    def test_non_dominated_definition_holds(self, fitted_results):
        """No rank-0 workflow is dominated (rmse lower AND r2 higher) by another."""
        full = fitted_results.pareto(
            metrics={"rmse": "minimize", "r_squared": "maximize"},
            return_all=True,
        )
        front = full[full["pareto_rank"] == 0].reset_index(drop=True)
        for i in range(len(front)):
            ri = front.loc[i, "rmse"]
            qi = front.loc[i, "r_squared"]
            for j in range(len(front)):
                if i == j:
                    continue
                rj = front.loc[j, "rmse"]
                qj = front.loc[j, "r_squared"]
                # j dominates i iff rj<=ri and qj>=qi with at least one strict
                dominated = rj <= ri and qj >= qi and (rj < ri or qj > qi)
                assert not dominated, f"front workflow {i} dominated by {j}"

    def test_dominated_workflows_have_higher_rank(self, fitted_results):
        """Every dominated workflow must have a dominator on a strictly lower rank."""
        full = fitted_results.pareto(
            metrics={"rmse": "minimize", "r_squared": "maximize"},
            return_all=True,
        ).reset_index(drop=True)
        for i in range(len(full)):
            if full.loc[i, "pareto_rank"] == 0:
                continue
            ri, qi = full.loc[i, "rmse"], full.loc[i, "r_squared"]
            has_dominator = False
            for j in range(len(full)):
                if i == j:
                    continue
                rj, qj = full.loc[j, "rmse"], full.loc[j, "r_squared"]
                if rj <= ri and qj >= qi and (rj < ri or qj > qi):
                    assert full.loc[j, "pareto_rank"] < full.loc[i, "pareto_rank"]
                    has_dominator = True
            assert has_dominator

    def test_single_objective_pareto(self, fitted_results):
        """A single-metric pareto degenerates to a total order by that metric."""
        p = fitted_results.pareto(metrics={"rmse": "minimize"})
        assert "pareto_rank" in p.columns
        # ranks track the rmse ordering (best rmse -> rank 0)
        p_sorted = p.sort_values("pareto_rank")
        assert p_sorted["rmse"].is_monotonic_increasing

    def test_all_maximize_metrics(self, fitted_results):
        p = fitted_results.pareto(
            metrics=(
                {"r_squared": "maximize", "mda": "maximize"}
                if "mda" in fitted_results.collect_metrics()["metric"].unique()
                else {"r_squared": "maximize"}
            )
        )
        assert (p["pareto_rank"] >= 0).all()
        assert (p["pareto_rank"] == 0).any()

    def test_missing_metric_warns_and_skips(self, fitted_results):
        with pytest.warns(UserWarning, match="not found"):
            p = fitted_results.pareto(metrics={"rmse": "minimize", "ghost": "maximize"})
        assert "rmse" in p.columns
        assert "ghost" not in p.columns

    def test_empty_metrics_raises(self, fitted_results):
        with pytest.raises(ValueError, match="non-empty"):
            fitted_results.pareto(metrics={})

    def test_invalid_direction_raises(self, fitted_results):
        with pytest.raises(ValueError, match="minimize.*maximize|direction"):
            fitted_results.pareto(metrics={"rmse": "down"})

    def test_no_requested_metric_present_raises(self, fitted_results):
        with pytest.raises(ValueError, match="None of the requested"):
            fitted_results.pareto(metrics={"ghost": "minimize"})


# ---------------------------------------------------------------------------
# pareto() + NaN metrics (a workflow missing one objective must never be
# parked on the non-dominated front just because NaN comparisons degrade
# fast_non_dominated_sort's dominates() to False on that axis)
# ---------------------------------------------------------------------------


class TestParetoNaNHandling:
    @staticmethod
    def _make_results(rows):
        """Build a minimal WorkflowSetResults from (wflow_id, rmse, r_squared) rows."""
        info = pd.DataFrame(
            {
                "wflow_id": [r[0] for r in rows],
                "preprocessor": ["p1"] * len(rows),
                "model": [f"m{i}" for i in range(len(rows))],
            }
        )
        wf_set = WorkflowSet(workflows={}, info=info)
        results = [
            {
                "wflow_id": wflow_id,
                "metrics": pd.DataFrame({"metric": ["rmse", "r_squared"], "value": [rmse, r2]}),
            }
            for wflow_id, rmse, r2 in rows
        ]
        return WorkflowSetResults(results=results, workflow_set=wf_set, metrics=None)

    def test_nan_metric_workflow_is_not_falsely_non_dominated(self):
        """Regression test for the bug where a workflow with a NaN metric was
        unconditionally assigned pareto_rank == 0 even though another
        workflow strictly dominated it on every metric they share.

        A (rmse=5.0, r_squared=NaN) is the worst rmse of the three and has an
        unknown r_squared; C (rmse=3.0, r_squared=0.5) is strictly better than
        A on rmse and has a defined r_squared, so C must dominate A. Before the
        fix, np.nan comparisons in dominates() (<=/<) always evaluate False,
        so A could never be found dominated and sat at pareto_rank == 0.
        """
        results = self._make_results([("A", 5.0, np.nan), ("B", 1.0, 0.9), ("C", 3.0, 0.5)])
        with pytest.warns(UserWarning, match="r_squared"):
            out = results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})
        by_id = out.set_index("wflow_id")
        assert by_id.loc["A", "pareto_rank"] > by_id.loc["C", "pareto_rank"], (
            "A (dominated by C on every shared metric) must not share or beat " "C's pareto_rank."
        )
        assert by_id.loc["A", "pareto_rank"] > 0, (
            "A must not be on the non-dominated front (rank 0) when C "
            "dominates it on every metric they both report."
        )
        assert by_id.loc["B", "pareto_rank"] == 0

    def test_all_nan_on_one_metric_ties_but_does_not_crash(self):
        """When every workflow is NaN on one metric, that axis contributes no
        differentiating information (all mapped to the same worst value), and
        ranking falls back to the remaining well-defined metric."""
        results = self._make_results([("A", 5.0, np.nan), ("B", 1.0, np.nan), ("C", 3.0, np.nan)])
        with pytest.warns(UserWarning):
            out = results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})
        by_id = out.set_index("wflow_id")
        # rmse still strictly orders the ranks since r_squared ties everywhere.
        assert by_id.loc["B", "pareto_rank"] == 0
        assert by_id.loc["C", "pareto_rank"] > by_id.loc["B", "pareto_rank"]
        assert by_id.loc["A", "pareto_rank"] > by_id.loc["C", "pareto_rank"]

    def test_no_nan_no_warning(self, fitted_results):
        """The new NaN warning must not fire when metrics are fully populated."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted_results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"})


# ---------------------------------------------------------------------------
# nsga2 refactor: standalone fast_non_dominated_sort is the shared engine
# ---------------------------------------------------------------------------


class TestNSGA2Refactor:
    def test_standalone_matches_class_method(self):
        from py_recipes.utils.nsga2 import (
            fast_non_dominated_sort,
            NSGAII,
            NSGA2Config,
        )

        obj = np.array(
            [
                [1.0, 5.0],
                [2.0, 4.0],
                [3.0, 1.0],
                [4.0, 6.0],
                [2.5, 4.5],
            ]
        )
        fronts, ranks = fast_non_dominated_sort(obj)

        cfg = NSGA2Config(population_size=4, generations=1)
        nsga = NSGAII(
            n_features=2,
            objective_functions=[lambda x: x[0], lambda x: x[1]],
            config=cfg,
        )
        m_fronts, m_ranks = nsga.fast_non_dominated_sort(obj)
        assert m_fronts == fronts
        assert (m_ranks == ranks).all()
        # rank-0 front is the true non-dominated set
        assert set(fronts[0]) == {0, 1, 2}

    def test_genetic_algorithm_path_intact(self):
        """The GA's NSGAII.evolve() still runs after extracting the sort routine."""
        from py_recipes.utils.nsga2 import NSGAII, NSGA2Config

        nsga = NSGAII(
            n_features=6,
            objective_functions=[
                lambda c: float(np.sum(c)),
                lambda c: float(1.0 / (np.sum(c) + 1)),
            ],
            config=NSGA2Config(population_size=8, generations=3, random_state=0),
        )
        pareto_pop, pareto_obj, pareto_idx = nsga.evolve()
        assert len(pareto_pop) >= 1
        assert pareto_obj.shape[1] == 2

    def test_empty_input(self):
        from py_recipes.utils.nsga2 import fast_non_dominated_sort

        fronts, ranks = fast_non_dominated_sort(np.zeros((0, 2)))
        assert fronts == [[]]
        assert len(ranks) == 0
