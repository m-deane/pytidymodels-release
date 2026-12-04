"""Regression tests for four defects found while writing the textbook chapters.

1. test_stability unpacked five values from statsmodels' breaks_cusumolsresid,
   which returns three, so it always came back inconclusive.
2. SignalAssessor's default reference_price was the median over the whole panel,
   so rows after the assessment date moved expected_return.
3. HistoricalContext.similar_cohorts counted panel rows, not cohorts.
4. walk_forward_test skipped under-populated windows without saying so.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.analysis import validation as val
from py_signals.assessment.signal_assessor import SignalAssessor, assess_signal


def _panel_df(n_dates: int = 250, horizons=(1, 3, 6), seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            fv = 100.0 + rng.normal() * 5
            fw = fv + rng.normal() * 2
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_stability_returns_a_statistic_not_an_unpacking_error():
    panel = DivergencePanel(_panel_df())
    result = val.test_stability(panel, window=60)
    assert "error" not in result.details, result.details
    assert result.details["test_method"].startswith("CUSUM")
    assert 0.0 <= result.p_value <= 1.0
    assert result.statistic > 0.0
    for key in ("critical_10pct", "critical_5pct", "critical_1pct"):
        assert np.isfinite(result.details[key])


def test_default_reference_price_ignores_later_rows():
    df = _panel_df()
    as_of = df["observation_date"].sort_values().unique()[150]
    horizon_rows = df[(df["observation_date"] == as_of) & (df["relative_horizon"] == 3)]
    target = horizon_rows["target_period"].iloc[0]

    def run(frame: pd.DataFrame) -> float:
        a = SignalAssessor(DivergencePanel(frame))
        return a.assess(pd.Timestamp(as_of), target).expected_return

    base = run(df)
    shifted = df.copy()
    later = shifted["observation_date"] > as_of
    shifted.loc[later, "forward_value"] += 500.0
    shifted.loc[later, "fundamental_value"] += 500.0
    assert run(shifted) == pytest.approx(base)


def test_explicit_reference_price_is_respected():
    df = _panel_df()
    as_of = df["observation_date"].sort_values().unique()[150]
    target = df[(df["observation_date"] == as_of) & (df["relative_horizon"] == 3)][
        "target_period"
    ].iloc[0]
    low = SignalAssessor(DivergencePanel(df), reference_price=50.0).assess(
        pd.Timestamp(as_of), target
    )
    high = SignalAssessor(DivergencePanel(df), reference_price=200.0).assess(
        pd.Timestamp(as_of), target
    )
    assert low.expected_return == pytest.approx(high.expected_return * 4.0)


def test_similar_cohorts_counts_cohorts_not_rows():
    df = _panel_df()
    as_of = df["observation_date"].sort_values().unique()[200]
    target = df[(df["observation_date"] == as_of) & (df["relative_horizon"] == 3)][
        "target_period"
    ].iloc[0]
    result = assess_signal(DivergencePanel(df), target, as_of=pd.Timestamp(as_of))
    n_hist_rows = (
        (df["relative_horizon"] == 3)
        & (df["target_period"] < target)
        & (df["observation_date"] <= as_of)
    ).sum()
    n_hist_cohorts = df[
        (df["relative_horizon"] == 3)
        & (df["target_period"] < target)
        & (df["observation_date"] <= as_of)
    ]["target_period"].nunique()
    assert result.historical_context.similar_cohorts <= n_hist_cohorts
    assert n_hist_cohorts < n_hist_rows


def test_walk_forward_reports_skipped_windows():
    panel = DivergencePanel(_panel_df(n_dates=300))
    with pytest.warns(UserWarning, match="min_train_cohorts"):
        result = val.walk_forward_test(
            panel, train_window=60, test_window=20, min_train_cohorts=500
        )
    assert result.details["windows_skipped_few_cohorts"] > 0
    assert result.details["min_train_cohorts"] == 500
    assert "max_train_cohorts_seen" in result.details


def test_walk_forward_does_not_warn_when_nothing_is_skipped():
    panel = DivergencePanel(_panel_df(n_dates=300))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        val.walk_forward_test(panel, train_window=120, test_window=20, min_train_cohorts=1)
