"""
Regression tests for a critical bug (ultra-review, verified 2026-08-15):
racing/search methods inverted optimization direction for several
classification/regression metrics because ``racing._MAXIMIZE_METRICS``
used stale/misspelled names that don't match what py_yardstick actually
emits in its ``metric`` column.

Concretely: py_yardstick's ``roc_auc()`` (py_yardstick/metrics.py) returns
``metric == 'roc_auc'``, but the fallback set only contained the wrong
name ``'auc_roc'``. Since none of py_yardstick's real metric functions
carry a ``direction`` attribute, ``_is_maximize_metric``'s dynamic
resolution path (step 1) always falls through to the static set (step 2),
so ``_is_maximize_metric('roc_auc')`` silently returned ``False``
(minimize) instead of ``True`` (maximize). That made
``filter_parameters_anova`` / ``filter_parameters_bt`` (consumed directly
by ``tune_race_anova``/``tune_race_win_loss``) treat the objectively BEST
roc_auc configuration as the one to eliminate, and made
``sim_anneal.py``/``genetic.py``/``bayes.py`` (which also call
``racing._is_maximize_metric`` directly) hill-climb toward the WORST
configuration.

These tests are intentionally fast (no model fitting, no MCMC) and pin
the metric-name contract against the literal strings py_yardstick emits.
"""

import pandas as pd
import pytest

from py_tune.racing import _is_maximize_metric, filter_parameters_anova
from py_tune.tune import TuneResults


class TestIsMaximizeMetricMatchesYardstickNames:
    """_is_maximize_metric must agree with py_yardstick's literal 'metric' column values."""

    @pytest.mark.parametrize(
        "metric_name",
        [
            "roc_auc",  # py_yardstick.metrics.roc_auc() -> metric == 'roc_auc'
            "f_meas",  # py_yardstick.metrics.f_meas() -> metric == 'f_meas'
            "bal_accuracy",  # py_yardstick.metrics.bal_accuracy() -> metric == 'bal_accuracy'
            "adjusted_r_squared",  # py_yardstick.metrics.adjusted_r_squared()
            "mda",  # py_yardstick.metrics.mda()
        ],
    )
    def test_maximize_metrics_resolve_true(self, metric_name):
        assert _is_maximize_metric(metric_name) is True

    @pytest.mark.parametrize("metric_name", ["rmse", "mae", "mape"])
    def test_minimize_metrics_resolve_false(self, metric_name):
        assert _is_maximize_metric(metric_name) is False


class TestFilterParametersAnovaDirection:
    """Reproduces the exact repro from the bug report: filter_parameters_anova
    must keep the higher-roc_auc config, not eliminate it."""

    def test_higher_roc_auc_config_is_kept_not_eliminated(self):
        rows = []
        for r in ["Fold01", "Fold02", "Fold03"]:
            rows.append({"metric": "roc_auc", "value": 0.90, ".resample": r, ".config": "config_A"})
            rows.append({"metric": "roc_auc", "value": 0.55, ".resample": r, ".config": "config_B"})
        results = TuneResults(
            metrics=pd.DataFrame(rows), grid=pd.DataFrame({".config": ["config_A", "config_B"]})
        )

        filtered = filter_parameters_anova(results, alpha=0.05, metric_name="roc_auc")
        filtered = filtered.set_index(".config")

        assert filtered.loc["config_A", "pass"] == True  # noqa: E712 - the better (0.90) config
        assert filtered.loc["config_B", "pass"] == False  # noqa: E712 - the worse (0.55) config
