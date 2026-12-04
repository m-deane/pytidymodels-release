"""Textbook gap fixes (chapters 76 to 78): one test per behaviour change."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from py_signals import ForwardCurve, Settlements, VintagedForecast, align
from py_signals.analysis.carry import carry_adjusted_divergence
from py_signals.analysis.convergence import convergence_by_quantile
from py_signals.analysis.inference import hac_slope_test, stationary_block_bootstrap
from py_signals.exceptions import ConfigurationError


def _month_diff(target: pd.Period, obs: pd.Timestamp) -> int:
    return (target.year - obs.year) * 12 + target.month - obs.month


def weekly_panel(n_weeks: int = 26, seed: int = 11):
    """Synthetic panel with several weekly observations per target month and horizon."""
    rng = np.random.default_rng(seed)
    obs_dates = pd.date_range("2023-01-06", periods=n_weeks, freq="W-FRI")
    fair_rows, fwd_rows = [], []
    for d in obs_dates:
        for h in range(4):
            tp = str(d.to_period("M") + h)
            fair_rows.append(
                {
                    "observation_date": d,
                    "target_period": tp,
                    "value": 20 + rng.normal(0, 2),
                    "data_vintage": d,
                }
            )
            fwd_rows.append(
                {
                    "observation_date": d,
                    "target_period": tp,
                    "value": 19 + 0.5 * h + rng.normal(0, 1),
                }
            )
    months = sorted({r["target_period"] for r in fair_rows})
    last_obs = obs_dates.max().to_period("M")
    settle = pd.DataFrame(
        {
            "settlement_period": [m for m in months if pd.Period(m) <= last_obs],
            "settlement_value": 20
            + rng.normal(0, 1, sum(pd.Period(m) <= last_obs for m in months)),
        }
    )
    vf = VintagedForecast.from_dataframe(
        pd.DataFrame(fair_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        data_vintage="data_vintage",
    )
    fc = ForwardCurve.from_dataframe(
        pd.DataFrame(fwd_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    st = Settlements.from_dataframe(
        settle, settlement_period="settlement_period", value_col="settlement_value"
    )
    return align(vf, fc, st)


# ---- convergence_by_quantile: one observation per target (ch77) -------------


def test_convergence_by_quantile_counts_each_target_once_on_weekly_data():
    panel = weekly_panel()
    df = panel.to_dataframe()
    h = 2
    n_targets = df[(df.relative_horizon == h) & df.divergence.notna()].target_period.nunique()
    out = convergence_by_quantile(panel, n_quantiles=2, horizons=[h])
    assert out.n_cohorts.sum() == n_targets


# ---- stationary_block_bootstrap keeps rows together (ch78) ------------------


def test_block_bootstrap_resamples_rows_of_a_two_column_array():
    rng = np.random.default_rng(0)
    a = rng.normal(size=120)
    data = np.column_stack([a, a + 5.0])
    boot = stationary_block_bootstrap(
        data, lambda r: float(np.mean(r[:, 1] - r[:, 0])), n_resamples=50, rng=1
    )
    assert boot.shape == (50,)
    assert np.allclose(boot, 5.0)


def test_block_bootstrap_one_dimensional_input_is_unchanged():
    x = np.random.default_rng(2).normal(size=80)
    boot = stationary_block_bootstrap(x, np.mean, n_resamples=40, rng=3)
    assert boot.shape == (40,) and np.isfinite(boot).all()


def test_block_bootstrap_rejects_three_dimensional_input():
    with pytest.raises(ConfigurationError):
        stationary_block_bootstrap(np.zeros((5, 2, 2)), np.mean, n_resamples=5, rng=0)


# ---- hac_slope_test allows maxlags=0 (ch78) ---------------------------------


def test_hac_slope_test_maxlags_zero_is_the_plain_ols_standard_error():
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    x = rng.normal(size=100)
    y = 0.4 * x + rng.normal(size=100)
    res = hac_slope_test(x, y, maxlags=0)
    ols = sm.OLS(y, sm.add_constant(x)).fit()
    assert res["maxlags"] == 0
    assert res["hac_se"] == pytest.approx(float(ols.bse[1]))
    assert res["slope"] == pytest.approx(float(ols.params[1]))


def test_hac_slope_test_negative_maxlags_still_raises():
    rng = np.random.default_rng(5)
    with pytest.raises(ConfigurationError):
        hac_slope_test(rng.normal(size=30), rng.normal(size=30), maxlags=-1)


# ---- check_backend message order (ch77) -------------------------------------


def test_check_backend_message_lists_names_in_a_fixed_order():
    code = (
        "from py_signals.visualization.config import check_backend\n"
        "try:\n    check_backend('nope')\nexcept Exception as e:\n    print(e)\n"
    )
    messages = set()
    for seed in range(6):
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)},
        )
        messages.add(out.stdout.strip())
    assert len(messages) == 1
    assert "matplotlib, plotly" in messages.pop()


# ---- apply_style / reset_config (ch77) --------------------------------------


def test_reset_config_restores_matplotlib_rcparams():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import apply_style, reset_config

    reset_config()
    before = {k: plt.rcParams[k] for k in ("axes.titlesize", "axes.labelsize", "lines.linewidth")}
    apply_style()
    assert plt.rcParams["axes.titlesize"] == 14
    reset_config()
    after = {k: plt.rcParams[k] for k in before}
    assert after == before


# ---- carry sign (ch78): documents the shipped arithmetic -------------------


def test_positive_carry_lowers_divergence_by_expected_carry():
    panel = weekly_panel()
    out = carry_adjusted_divergence(panel, carry_rate=0.1)
    a, b = panel.to_dataframe(), out.to_dataframe()
    ok = a.divergence.notna()
    assert np.allclose(b.divergence[ok], (a.divergence - b.expected_carry)[ok])
    assert (b.expected_carry[ok & (a.relative_horizon > 0)] > 0).all()


def test_docstrings_describe_the_shipped_behaviour():
    from py_signals.analysis import carry, convergence, validation

    assert "becomes more negative" in carry.carry_adjusted_divergence.__doc__
    assert "reduces the raw" not in carry.carry_adjusted_divergence.__doc__
    assert "expanding mean" in convergence.detect_regime_breaks.__doc__
    assert "rolling mean compression" not in convergence.detect_regime_breaks.__doc__
    assert "largely mechanical" in validation.test_hac_slope.__doc__


# ---- bridge (py_signals only) ------------------------------------------------
# Everything below needs py_tidymodels2 (workflows, py_yardstick) and has no
# counterpart in the standalone package.


def _bridge_case(date_col="date", pub_col="publication_date"):
    rng = np.random.default_rng(21)
    months = pd.date_range("2019-01-01", "2022-12-01", freq="MS")
    stocks = np.zeros(len(months))
    for i in range(1, len(months)):
        stocks[i] = 0.8 * stocks[i - 1] + rng.normal()
    price = 100 - 5 * stocks + rng.normal(0, 2, len(months))
    drivers = pd.DataFrame({date_col: months, "stocks": stocks, "price": price})
    drivers[pub_col] = months + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15)
    vintages = list(pd.date_range("2021-01-01", "2022-06-01", freq="MS"))
    fwd = []
    for v in vintages:
        for h in range(4):
            m = v.to_period("M") + h
            fwd.append(
                {
                    "observation_date": v,
                    "target_period": str(m),
                    "forward_value": float(price[months.get_loc(m.to_timestamp())])
                    + 0.5 * h
                    + rng.normal(0, 1),
                }
            )
    settle = pd.DataFrame(
        {
            "settlement_period": [
                f"{m:%Y-%m}" for m in months[(months >= "2021-01-01") & (months <= "2022-06-01")]
            ],
            "settlement_value": price[(months >= "2021-01-01") & (months <= "2022-06-01")],
        }
    )
    calls = []

    def frames_for(v, pub_filter=True):
        calls.append(v)
        fit = drivers[drivers[pub_col] <= v] if pub_filter else drivers[drivers[date_col] <= v]
        last = fit.iloc[-1]
        m0 = v.to_period("M").to_timestamp()
        pred = pd.DataFrame(
            {
                date_col: [m0 + pd.DateOffset(months=h) for h in range(4)],
                "stocks": last.stocks,
                pub_col: last[pub_col],
            }
        )
        return fit, pred

    return vintages, frames_for, pd.DataFrame(fwd), settle, calls


def _wf():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    return workflow().add_formula("price ~ stocks").add_model(linear_reg())


def test_signal_metrics_survive_several_rows_per_target_and_horizon():
    from py_signals.tidymodels import convergence_hit_rate, signal_ic

    panel = weekly_panel()
    df = panel.to_dataframe().sort_values("observation_date")
    h = 1
    entry = df[df.relative_horizon == h].groupby("target_period").first()
    exit_ = df[df.relative_horizon == 0].groupby("target_period").last()
    common = entry.index.intersection(exit_.index)
    move = exit_.loc[common, "forward_value"] - entry.loc[common, "forward_value"]
    div = entry.loc[common, "divergence"]
    hit = convergence_hit_rate(panel, h).iloc[0]
    ic = signal_ic(panel, h).iloc[0]
    assert ic.n == len(common) and hit.n == len(common)
    assert hit.value == pytest.approx(float((np.sign(div) == np.sign(move)).mean()))
    assert ic.value == pytest.approx(float(div.corr(move, method="spearman")))


def test_signals_from_workflow_scores_requested_horizons():
    from py_signals.tidymodels import signals_from_workflow

    vintages, frames_for, fwd, settle, _ = _bridge_case()
    res = signals_from_workflow(
        _wf(),
        vintages,
        frames_for,
        fwd,
        settle,
        predictors=["stocks"],
        outcome="price",
        product_type="outright",
        horizons=(1, 2, 3),
    )
    assert list(res.metrics.horizon) == [1, 1, 2, 2, 3, 3]
    assert list(res.metrics.metric) == ["signal_ic", "convergence_hit_rate"] * 3
    default = signals_from_workflow(
        _wf(),
        vintages,
        frames_for,
        fwd,
        settle,
        predictors=["stocks"],
        outcome="price",
        product_type="outright",
    )
    assert list(default.metrics.horizon) == [1, 1]


def test_signals_from_workflow_passes_date_and_publication_columns():
    from py_signals.tidymodels import signals_from_workflow

    vintages, frames_for, fwd, settle, _ = _bridge_case(date_col="month", pub_col="published")
    res = signals_from_workflow(
        _wf(),
        vintages,
        frames_for,
        fwd,
        settle,
        predictors=["stocks"],
        outcome="price",
        product_type="outright",
        date_col="month",
        pub_col="published",
    )
    assert res.panel.to_dataframe().observation_date.nunique() == len(vintages)


def test_look_ahead_fails_on_the_first_refit_not_after_all_of_them():
    from py_signals.exceptions import VintageIntegrityError
    from py_signals.tidymodels import signals_from_workflow

    vintages, frames_for, fwd, settle, calls = _bridge_case()
    with pytest.raises(VintageIntegrityError):
        signals_from_workflow(
            _wf(),
            vintages,
            lambda v: frames_for(v, pub_filter=False),
            fwd,
            settle,
            predictors=["stocks"],
            outcome="price",
            product_type="outright",
        )
    assert len(calls) == 1
