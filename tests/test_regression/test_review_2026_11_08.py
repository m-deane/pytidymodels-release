"""Regressions from the 2026-11-08 review of PRs #481-#487."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest.backtest_results import _worsening_pct
from py_yardstick.directions import TARGET_VALUED_METRICS, resolve_metric_direction

# Every scalar metric name py_yardstick writes to a ``metric`` column that ranks by an extreme.
EMITTED_RANKABLE = (
    "adjusted_r_squared aic bic hqic brier_score crps expected_calibration_error gini "
    "interval_width log_loss mae mape mase mda mse pinball_loss quantile_score r_squared "
    "rank_ic rmse rmsse roc_auc rse rsq_trad smape wape winkler_score pr_auc"
).split()


@pytest.mark.parametrize("name", EMITTED_RANKABLE)
def test_every_emitted_metric_resolves_without_warning(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_metric_direction(name)


@pytest.mark.parametrize("name", sorted(TARGET_VALUED_METRICS))
def test_target_valued_metrics_refuse_to_rank(name):
    with pytest.raises(ValueError, match="closest to"):
        resolve_metric_direction(name)


def test_mcp_is_minimize_uses_shared_table():
    pytest.importorskip("fastmcp")
    from py_mcp.tools.tuning import _is_minimize

    for name in ("mase", "rmsse", "mdae", "aic", "bic", "wape", "hqic"):
        assert _is_minimize(name), name
    assert not _is_minimize("r_squared")


def test_negative_baseline_minimise_metric_worsening_is_positive():
    # AIC -100 -> -80 is worse for a minimise metric.
    assert _worsening_pct(-100.0, -80.0, maximize=False) == pytest.approx(20.0)
    assert _worsening_pct(-100.0, -120.0, maximize=False) == pytest.approx(-20.0)
    assert _worsening_pct(10.0, 12.0, maximize=False) == pytest.approx(20.0)
    assert _worsening_pct(0.0, 1.0, maximize=False) == np.inf


def test_rank_results_missing_metric_raises_without_direction_warning():
    from py_backtest.backtest_results import BacktestResults

    res = BacktestResults.__new__(BacktestResults)
    res.collect_metrics = lambda **kw: pd.DataFrame(  # type: ignore[assignment]
        {"wflow_id": ["a"], "metric": ["rmse"], "mean": [1.0], "value": [1.0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="not found"):
            res.rank_results("nonexistent_metric")
