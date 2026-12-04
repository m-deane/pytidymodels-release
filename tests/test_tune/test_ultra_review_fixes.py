"""
Regression tests for two ultra-review fixes in py_tune:

- F-019: ``tune_sim_anneal`` accepts a ``seed`` parameter and uses a local
  ``np.random.default_rng(seed)`` so two runs with the same seed produce an
  identical search trajectory and result (no reliance on global np.random).

- F-089: ``TuneResults.select_best`` / ``show_best`` infer the optimization
  direction from the metric name when ``maximize`` is not passed explicitly,
  so ``select_best('rmse')`` returns the config with the LOWEST rmse instead
  of silently returning the worst config.
"""

import numpy as np
import pandas as pd
import pytest

from py_tune.tune import TuneResults
from py_tune.sim_anneal import tune_sim_anneal, control_sim_anneal
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data():
    """Deterministic regression data for SA integration tests."""
    rng = np.random.default_rng(0)
    n = 80
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 2 * x1 + 3 * x2 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def sample_workflow():
    spec = linear_reg(penalty=0.1, mixture=0.5)
    return workflow().add_formula("y ~ x1 + x2").add_model(spec)


@pytest.fixture
def param_info():
    return {
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    }


# ---------------------------------------------------------------------------
# FIX A — F-019: tune_sim_anneal seed reproducibility
# ---------------------------------------------------------------------------


class TestSimAnnealSeedReproducibility:
    """Same seed -> identical trajectory and result; different seeds differ."""

    def test_same_seed_identical_grid_and_metrics(self, sample_workflow, sample_data, param_info):
        folds = vfold_cv(sample_data, v=3)
        ctrl = control_sim_anneal(max_iter=8, no_improve=8)

        res1 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=123
        )
        res2 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=123
        )

        # Identical evaluated configurations (trajectory) ...
        pd.testing.assert_frame_equal(
            res1.grid.reset_index(drop=True),
            res2.grid.reset_index(drop=True),
        )
        # ... and identical metric values.
        pd.testing.assert_frame_equal(
            res1.metrics.reset_index(drop=True),
            res2.metrics.reset_index(drop=True),
        )

    def test_same_seed_identical_best(self, sample_workflow, sample_data, param_info):
        folds = vfold_cv(sample_data, v=3)
        ctrl = control_sim_anneal(max_iter=8, no_improve=8)

        best1 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=7
        ).select_best("rmse")
        best2 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=7
        ).select_best("rmse")

        assert best1 == best2

    def test_different_seeds_diverge(self, sample_workflow, sample_data, param_info):
        folds = vfold_cv(sample_data, v=3)
        ctrl = control_sim_anneal(max_iter=10, no_improve=10)

        g1 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=1
        ).grid
        g2 = tune_sim_anneal(
            sample_workflow, folds, param_info=param_info, control=ctrl, seed=999
        ).grid

        # The two trajectories should not be byte-for-byte identical.
        same_shape = g1.shape == g2.shape
        identical = same_shape and g1.reset_index(drop=True).equals(g2.reset_index(drop=True))
        assert not identical

    def test_seed_none_still_runs(self, sample_workflow, sample_data, param_info):
        """Default (seed=None) preserves random behaviour and still works."""
        folds = vfold_cv(sample_data, v=3)
        res = tune_sim_anneal(
            sample_workflow,
            folds,
            param_info=param_info,
            control=control_sim_anneal(max_iter=4),
        )
        assert res is not None
        assert res.method == "sim_anneal"
        assert len(res.metrics) > 0


# ---------------------------------------------------------------------------
# FIX B — F-089: select_best / show_best metric-aware direction
# ---------------------------------------------------------------------------


def _make_results():
    """Three configs: config_001 has the LOWEST rmse and the HIGHEST r_squared."""
    metrics = pd.DataFrame(
        {
            ".config": [
                "config_001",
                "config_001",
                "config_002",
                "config_002",
                "config_003",
                "config_003",
            ],
            "metric": ["rmse"] * 6,
            "value": [1.0, 1.2, 2.0, 2.2, 3.0, 3.1],
        }
    )
    metrics_r2 = pd.DataFrame(
        {
            ".config": [
                "config_001",
                "config_001",
                "config_002",
                "config_002",
                "config_003",
                "config_003",
            ],
            "metric": ["r_squared"] * 6,
            "value": [0.9, 0.92, 0.7, 0.72, 0.4, 0.41],
        }
    )
    all_metrics = pd.concat([metrics, metrics_r2], ignore_index=True)
    grid = pd.DataFrame(
        {
            ".config": ["config_001", "config_002", "config_003"],
            "penalty": [0.1, 0.5, 0.9],
        }
    )
    return TuneResults(metrics=all_metrics, grid=grid, method="grid")


class TestSelectBestMetricAware:
    """select_best/show_best infer minimize for rmse, maximize for r_squared."""

    def test_select_best_rmse_returns_lowest(self):
        res = _make_results()
        # No explicit maximize -> should infer minimize -> lowest rmse wins.
        best = res.select_best("rmse")
        assert best["penalty"] == 0.1  # config_001, the lowest-rmse config

    def test_show_best_rmse_orders_ascending(self):
        res = _make_results()
        ranked = res.show_best("rmse", n=3)
        assert list(ranked[".config"]) == ["config_001", "config_002", "config_003"]
        # Best (lowest) rmse first.
        assert ranked.iloc[0][".config"] == "config_001"

    def test_select_best_r_squared_returns_highest(self):
        res = _make_results()
        # r_squared is a maximize metric -> highest r2 wins (also config_001 here).
        best = res.select_best("r_squared")
        assert best["penalty"] == 0.1

    def test_explicit_maximize_overrides_inference(self):
        res = _make_results()
        # Force maximize on rmse -> deliberately picks the WORST (highest) rmse.
        best = res.select_best("rmse", maximize=True)
        assert best["penalty"] == 0.9  # config_003, the highest-rmse config

    def test_explicit_minimize_still_works(self):
        res = _make_results()
        best = res.select_best("rmse", maximize=False)
        assert best["penalty"] == 0.1

    def test_unknown_metric_defaults_to_minimize(self):
        """Unknown metric falls through to minimize (safe regression default)."""
        metrics = pd.DataFrame(
            {
                ".config": ["config_001", "config_002", "config_003"],
                "metric": ["aic", "aic", "aic"],
                "value": [10.0, 20.0, 30.0],
            }
        )
        grid = pd.DataFrame(
            {
                ".config": ["config_001", "config_002", "config_003"],
                "penalty": [0.1, 0.5, 0.9],
            }
        )
        res = TuneResults(metrics=metrics, grid=grid, method="grid")
        best = res.select_best("aic")
        assert best["penalty"] == 0.1  # lowest aic


# ---------------------------------------------------------------------------
# FIX C — show_best/select_best previously inverted ranking for f_meas,
# bal_accuracy, adjusted_r_squared, mda, rsq_trad (missing from both
# _TUNE_MAXIMIZE_ALIASES and racing._MAXIMIZE_METRICS, so they silently fell
# through to the unknown-metric "minimize" default even though every one of
# them is a higher-is-better metric).
# ---------------------------------------------------------------------------


def _make_results_for_metric(metric_name):
    """config_GOOD has a near-perfect score; config_BAD is terrible."""
    rows = []
    for resample in ("Fold01", "Fold02", "Fold03"):
        rows.append(
            {".config": "config_GOOD", "metric": metric_name, "value": 0.95, ".resample": resample}
        )
        rows.append(
            {".config": "config_BAD", "metric": metric_name, "value": 0.10, ".resample": resample}
        )
    metrics = pd.DataFrame(rows)
    grid = pd.DataFrame({".config": ["config_GOOD", "config_BAD"], "penalty": [0.1, 0.9]})
    return TuneResults(metrics=metrics, grid=grid, method="grid")


class TestSelectBestPreviouslyUnrecognizedMaximizeMetrics:
    """f_meas/bal_accuracy/adjusted_r_squared/mda/rsq_trad must rank higher-is-better."""

    @pytest.mark.parametrize(
        "metric_name", ["f_meas", "bal_accuracy", "adjusted_r_squared", "mda", "rsq_trad"]
    )
    def test_select_best_picks_highest_value(self, metric_name):
        res = _make_results_for_metric(metric_name)
        best = res.select_best(metric_name)
        assert best["penalty"] == 0.1  # config_GOOD (value=0.95), not config_BAD (value=0.10)

    @pytest.mark.parametrize(
        "metric_name", ["f_meas", "bal_accuracy", "adjusted_r_squared", "mda", "rsq_trad"]
    )
    def test_show_best_ranks_highest_first(self, metric_name):
        res = _make_results_for_metric(metric_name)
        ranked = res.show_best(metric_name, n=2)
        assert ranked.iloc[0][".config"] == "config_GOOD"
        assert ranked.iloc[-1][".config"] == "config_BAD"

    @pytest.mark.parametrize(
        "metric_name", ["f_meas", "bal_accuracy", "adjusted_r_squared", "mda", "rsq_trad"]
    )
    def test_select_by_one_std_err_favors_highest(self, metric_name):
        res = _make_results_for_metric(metric_name)
        best = res.select_by_one_std_err(metric_name)
        assert best["penalty"] == 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
