"""Stacked ``group`` series must not move another series' statistics.

``as_cohorts`` already refuses a panel that stacks more than one series.
Rolling z-scores, half-lives and rank autocorrelations were still keyed
only on date or ``target_period``, so a second series changed the first
series' numbers. A panel with one group, or with no ``group`` column,
keeps the historical result.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.analysis.convergence import convergence_by_quantile, detect_regime_breaks
from py_signals.analysis.mean_reversion import half_life_by_target
from py_signals.analysis.validation import (
    signal_divergence_autocorrelation,
    signal_rank_autocorrelation,
    test_cointegration,
    test_stability,
    walk_forward_test,
)
from py_signals.exceptions import ConfigurationError
from py_signals.explanation.shap_explainer import DivergenceExplainer


def _panel_frame(group, values, targets):
    rows = []
    for i, (div, tp) in enumerate(zip(values, targets)):
        obs = pd.Timestamp("2023-01-02") + pd.offsets.BDay(i)
        row = dict(
            observation_date=obs,
            target_period=tp,
            relative_horizon=3,
            fundamental_value=50.0 + float(div),
            forward_value=50.0,
            divergence=float(div),
            data_vintage=obs,
            settlement_value=np.nan,
        )
        if group is not None:
            row["group"] = group
        rows.append(row)
    return pd.DataFrame(rows)


def _alternating(level, n, target="2024-06"):
    values = [level if i % 2 == 0 else -level for i in range(n)]
    return _panel_frame(None, values, [target] * n)


def _with_group(frame, group):
    out = frame.copy()
    out["group"] = group
    return out


def _align(left, right):
    keys = ["observation_date", "target_period", "relative_horizon"]
    return left.merge(right, on=keys, suffixes=("_alone", "_stacked"))


def test_one_group_matches_a_panel_with_no_group_column():
    """A single series label is not a second series."""
    bare = DivergencePanel(_alternating(1.0, 16))
    labelled = DivergencePanel(_with_group(_alternating(1.0, 16), "A"))
    z_bare = bare.z_score(window=4, within="target_period").to_dataframe()
    z_lab = labelled.z_score(window=4, within="target_period").to_dataframe()
    merged = _align(z_bare, z_lab)
    both = merged.dropna(subset=["divergence_zscore_alone", "divergence_zscore_stacked"])
    assert len(both) > 0
    assert np.allclose(both["divergence_zscore_alone"], both["divergence_zscore_stacked"])


def test_z_score_of_series_a_ignores_series_b():
    n = 20
    frame_a = _with_group(_alternating(1.0, n), "A")
    frame_b = _with_group(_alternating(100.0, n), "B")
    alone = DivergencePanel(frame_a)
    stacked = DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True))
    z_alone = alone.z_score(window=4, within="target_period").to_dataframe()
    z_stacked = stacked.z_score(window=4, within="target_period").to_dataframe()
    z_a = z_stacked[z_stacked["group"] == "A"]
    merged = _align(z_alone, z_a)
    both = merged.dropna(subset=["divergence_zscore_alone", "divergence_zscore_stacked"])
    assert len(both) >= 10
    assert np.allclose(
        both["divergence_zscore_alone"], both["divergence_zscore_stacked"], atol=1e-10
    )


def test_percentile_rank_of_series_a_ignores_series_b():
    n = 20
    frame_a = _with_group(_alternating(1.0, n), "A")
    frame_b = _with_group(_alternating(100.0, n), "B")
    alone = DivergencePanel(frame_a)
    stacked = DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True))
    p_alone = alone.percentile_rank(window=4, within="target_period").to_dataframe()
    p_stacked = stacked.percentile_rank(window=4, within="target_period").to_dataframe()
    p_a = p_stacked[p_stacked["group"] == "A"]
    merged = _align(p_alone, p_a)
    both = merged.dropna(subset=["divergence_percentile_alone", "divergence_percentile_stacked"])
    assert len(both) >= 10
    assert np.allclose(
        both["divergence_percentile_alone"],
        both["divergence_percentile_stacked"],
        atol=1e-10,
    )


def test_deseasonalize_uses_each_series_own_month_mean():
    # Two January targets, two levels. A pooled month mean sits between them.
    rows = []
    for group, level in (("A", 2.0), ("B", 20.0)):
        for i, tp in enumerate(("2024-01", "2025-01")):
            obs = pd.Timestamp("2023-06-01") + pd.offsets.BDay(i)
            rows.append(
                dict(
                    observation_date=obs,
                    target_period=tp,
                    relative_horizon=3,
                    fundamental_value=50.0 + level,
                    forward_value=50.0,
                    divergence=level,
                    data_vintage=obs,
                    settlement_value=np.nan,
                    group=group,
                )
            )
    stacked = DivergencePanel(pd.DataFrame(rows))
    alone = DivergencePanel(pd.DataFrame([r for r in rows if r["group"] == "A"]))
    d_alone = alone.deseasonalize(freq="month").to_dataframe()
    d_stacked = stacked.deseasonalize(freq="month").to_dataframe()
    d_a = d_stacked[d_stacked["group"] == "A"]
    merged = _align(d_alone, d_a)
    assert np.allclose(
        merged["divergence_deseasonalized_alone"],
        merged["divergence_deseasonalized_stacked"],
        atol=1e-10,
    )
    metrics = stacked.seasonal_metrics(freq="month")
    assert "group" in metrics.columns
    january = metrics[metrics["period"] == 1]
    assert set(january["group"]) == {"A", "B"}
    assert january.loc[january["group"] == "A", "mean"].iloc[0] == pytest.approx(2.0)


def test_half_life_counts_rows_inside_the_series():
    def ar1(group, shock):
        rng = np.random.default_rng(1 if group == "A" else 2)
        x = 0.0
        values = []
        for _ in range(24):
            x = 0.3 * x + shock * float(rng.normal())
            values.append(x)
        return _with_group(_panel_frame(None, values, ["2024-06"] * 24), group)

    frame_a = ar1("A", 0.5)
    frame_b = ar1("B", 5.0)
    alone = half_life_by_target(DivergencePanel(frame_a), ci=False, min_obs=8)
    stacked = half_life_by_target(
        DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True)),
        ci=False,
        min_obs=8,
    )
    row = stacked[stacked["group"] == "A"].iloc[0]
    assert int(row["n"]) == int(alone.iloc[0]["n"])
    assert row["half_life"] == pytest.approx(float(alone.iloc[0]["half_life"]))
    assert "group" not in alone.columns


def test_rank_autocorrelation_is_computed_inside_each_series():
    dates_n = 8
    targets = ["2024-01", "2024-02", "2024-03", "2024-04"]
    rows = []
    for group in ("A", "B"):
        for di in range(dates_n):
            obs = pd.Timestamp("2023-01-31") + pd.offsets.MonthEnd(di)
            for ti, tp in enumerate(targets):
                sign = 1 if group == "A" or di % 2 == 0 else -1
                div = float(sign * (ti + 1))
                rows.append(
                    dict(
                        observation_date=obs,
                        target_period=tp,
                        relative_horizon=2,
                        fundamental_value=10.0 + div,
                        forward_value=10.0,
                        divergence=div,
                        data_vintage=obs,
                        settlement_value=np.nan,
                        group=group,
                    )
                )
    frame = pd.DataFrame(rows)
    alone = signal_rank_autocorrelation(DivergencePanel(frame[frame["group"] == "A"]), lags=[1])
    stacked = signal_rank_autocorrelation(DivergencePanel(frame), lags=[1])
    got = stacked[stacked["group"] == "A"].iloc[0]
    assert got["autocorrelation"] == pytest.approx(float(alone.iloc[0]["autocorrelation"]))
    assert "group" not in alone.columns


def test_divergence_autocorrelation_is_computed_inside_each_series():
    n = 16
    # A is a slow ramp (autocorrelation near 1). B alternates with a much
    # larger amplitude on the same dates, so a daily mean follows B.
    frame_a = _with_group(_panel_frame(None, list(range(n)), ["2024-06"] * n), "A")
    frame_b = _with_group(_alternating(50.0, n), "B")
    alone = signal_divergence_autocorrelation(DivergencePanel(frame_a), lags=3)
    stacked = signal_divergence_autocorrelation(
        DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True)), lags=3
    )
    got = stacked[stacked["group"] == "A"][["lag", "autocorrelation"]]
    expect = alone[["lag", "autocorrelation"]]
    assert got.reset_index(drop=True).equals(expect.reset_index(drop=True))
    assert "group" not in alone.columns


def test_pooled_statistics_refuse_stacked_groups():
    frame_a = _with_group(_alternating(1.0, 12), "A")
    frame_b = _with_group(_alternating(4.0, 12), "B")
    stacked = DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True))
    alone = DivergencePanel(frame_a)
    for fn, label in (
        (test_cointegration, "test_cointegration"),
        (test_stability, "test_stability"),
        (walk_forward_test, "walk_forward_test"),
        (convergence_by_quantile, "convergence_by_quantile"),
        (detect_regime_breaks, "detect_regime_breaks"),
    ):
        with pytest.raises(ConfigurationError, match=label) as exc:
            fn(stacked)
        message = str(exc.value)
        assert "'A'" in message and "'B'" in message
    # One series still runs. Short samples may be inconclusive; they must not
    # be refused for stacking.
    assert test_cointegration(alone).test_name == "cointegration"
    assert test_stability(alone, window=8, min_periods=4).test_name == "stability"


def test_shap_rolling_feature_stays_inside_the_series():
    n = 12
    frame_a = _with_group(_alternating(1.0, n), "A")
    frame_b = _with_group(_alternating(100.0, n), "B")
    alone = DivergenceExplainer(DivergencePanel(frame_a))
    stacked = DivergenceExplainer(DivergencePanel(pd.concat([frame_a, frame_b], ignore_index=True)))
    ma_alone = alone._df["divergence_ma5"].to_numpy()
    ma_a = stacked._df.loc[stacked._df["group"] == "A", "divergence_ma5"].to_numpy()
    assert len(ma_alone) == len(ma_a)
    assert np.allclose(ma_alone, ma_a, equal_nan=True)
