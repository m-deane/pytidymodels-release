"""
Regression tests for confirmed review findings.

- PIT-1: rolling_predictive_power must be point-in-time: the IC dated d must not
  depend on data observed after d.
- STAT-1: predictive_power_by_horizon must not call scipy on constant input
  (no ConstantInputWarning), matching rolling_predictive_power.
- F04: CohortCollection.mean_path() on an empty result keeps numeric dtypes so
  downstream plotting (matplotlib fill_between) does not fail.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning

from py_signals.analysis.validation import (
    predictive_power_by_horizon,
    rolling_predictive_power,
)
from py_signals.core.cohort import CohortCollection
from py_signals.core.divergence_panel import DivergencePanel

from .test_rolling_validation import make_panel


def test_rolling_ic_is_point_in_time():
    """Changing data observed after d must not change the rolling IC at d."""
    # Long enough span that the rolling window has >= min_periods pairs.
    panel = make_panel(n_dates=400, horizons=[1, 2, 3, 4], seed=7)
    df = panel.to_dataframe()
    dates = sorted(df["observation_date"].unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])

    # Perturb only the divergence observed strictly after the cutoff.
    rng = np.random.default_rng(0)
    df_pert = df.copy()
    later = df_pert["observation_date"] > cutoff
    df_pert.loc[later, "divergence"] = df_pert.loc[later, "divergence"] + rng.normal(
        0.0, 5.0, later.sum()
    )

    base = rolling_predictive_power(DivergencePanel(df), window=12, horizons=[2, 3, 4])
    pert = rolling_predictive_power(DivergencePanel(df_pert), window=12, horizons=[2, 3, 4])

    base_at = base[base["observation_date"] <= cutoff].reset_index(drop=True)
    pert_at = pert[pert["observation_date"] <= cutoff].reset_index(drop=True)
    assert len(base_at) == len(pert_at) > 0
    # Guard against a vacuous pass: real (non-NaN) IC values must exist before cutoff.
    assert base_at["ic"].notna().sum() > 0
    np.testing.assert_allclose(base_at["ic"].to_numpy(), pert_at["ic"].to_numpy(), equal_nan=True)
    np.testing.assert_array_equal(
        base_at["n_observations"].to_numpy(), pert_at["n_observations"].to_numpy()
    )


def test_predictive_power_by_horizon_no_constant_input_warning():
    """Horizon 1 has identically-zero convergence; no scipy warning, IC is NaN."""
    panel = make_panel(n_dates=60, horizons=[1, 2, 3], seed=3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = predictive_power_by_horizon(panel, horizons=[1, 2, 3])

    assert not any(issubclass(w.category, ConstantInputWarning) for w in caught)
    row = result[result["horizon"] == 1].iloc[0]
    assert np.isnan(row["ic"])
    assert row["conclusion"] == "INCONCLUSIVE"


def test_cohort_mean_path_empty_has_numeric_dtypes():
    """Empty mean_path() keeps numeric column dtypes (not object)."""
    df = CohortCollection([]).mean_path()

    assert len(df) == 0
    assert list(df.columns) == [
        "relative_horizon",
        "mean_divergence",
        "std_divergence",
        "n_cohorts",
    ]
    assert pd.api.types.is_numeric_dtype(df["relative_horizon"])
    assert pd.api.types.is_float_dtype(df["mean_divergence"])
    assert pd.api.types.is_float_dtype(df["std_divergence"])
    assert pd.api.types.is_numeric_dtype(df["n_cohorts"])


# ---------------------------------------------------------------------------
# ROOT-0: align() warns when no cohort can be complete; nb17: the Bayesian
# posterior names the missing-M+0 cause instead of a generic 0-complete error.
# ---------------------------------------------------------------------------

import pytest  # noqa: E402

from py_signals.analysis.bayesian import (  # noqa: E402
    posterior_convergence_probability,
)
from py_signals.core.alignment import align  # noqa: E402
from py_signals.core.forward_curve import ForwardCurve  # noqa: E402
from py_signals.core.settlements import Settlements  # noqa: E402
from py_signals.core.vintaged_forecast import VintagedForecast  # noqa: E402
from py_signals.exceptions import InsufficientDataError  # noqa: E402


def _align_inputs(horizons, fwd_horizons=None, seed=0):
    """Monthly fair values / forwards at the given relative horizons."""
    rng = np.random.default_rng(seed)
    obs = pd.date_range("2024-01-01", periods=18, freq="MS") + pd.Timedelta(days=14)
    fwd_horizons = horizons if fwd_horizons is None else fwd_horizons
    f_rows, w_rows = [], []
    for o in obs:
        for h in sorted(set(horizons) | set(fwd_horizons)):
            t = str(o.to_period("M") + h)
            if h in horizons:
                f_rows.append([o, t, 50 + rng.normal(), o - pd.Timedelta(days=5)])
            if h in fwd_horizons:
                w_rows.append([o, t, 50 + rng.normal()])
    f = pd.DataFrame(f_rows, columns=["observation_date", "target_period", "value", "data_vintage"])
    w = pd.DataFrame(w_rows, columns=["observation_date", "target_period", "price"])
    periods = sorted(set(f["target_period"]))
    s = pd.DataFrame({"period": periods, "price": 50.0})
    fv = VintagedForecast.from_dataframe(
        f,
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        data_vintage="data_vintage",
    )
    fc = ForwardCurve.from_dataframe(
        w,
        observation_date="observation_date",
        target_period="target_period",
        value_col="price",
    )
    st = Settlements.from_dataframe(s, settlement_period="period", value_col="price")
    return fv, fc, st


def _messages(caught):
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_align_warns_when_settlements_match_but_no_m0_rows():
    fv, fc, st = _align_inputs([1, 2, 3])
    with pytest.warns(UserWarning, match="no relative_horizon<=0 rows exist"):
        panel = align(fv, fc, st)
    assert panel.as_cohorts().n_complete == 0


def test_align_no_m0_warning_when_delivery_month_present():
    fv, fc, st = _align_inputs([0, 1, 2, 3])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel = align(fv, fc, st)
    assert not any("relative_horizon<=0" in m for m in _messages(caught))
    assert panel.as_cohorts().n_complete > 0


def test_align_warns_when_forward_m0_rows_dropped():
    # Forwards carry M+0 rows, fair values stop at M+1: the inner join drops them.
    fv, fc, st = _align_inputs([1, 2, 3], fwd_horizons=[0, 1, 2, 3])
    with pytest.warns(UserWarning, match="dropped .* forward-curve rows at M\\+0"):
        align(fv, fc, st)


def test_posterior_names_missing_m0_rows():
    # Hand-built panel with settlement_value on a post-settlement (h == -1) row
    # and no h == 0 row: the cohorts are complete but unscorable.
    rows = []
    for i, tgt in enumerate(pd.period_range("2022-01", periods=12, freq="M")):
        for h in (3, 2, -1):
            obs = (tgt - h).to_timestamp() + pd.Timedelta(days=14)
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": str(tgt),
                    "fundamental_value": 50.0 + i,
                    "forward_value": 49.0,
                    "divergence": 1.0 + i,
                    "relative_horizon": h,
                    "data_vintage": obs,
                    "settlement_value": 50.0 if h == -1 else np.nan,
                }
            )
    panel = DivergencePanel(pd.DataFrame(rows))
    assert panel.as_cohorts().n_complete == 12
    with pytest.raises(InsufficientDataError, match="none has a relative_horizon==0"):
        posterior_convergence_probability(panel, horizon=3)


# ---------------------------------------------------------------------------
# Item D: rolling_predictive_power reports the non-mechanical exit_ic /
# exit_slope (Spearman(|entry|, |exit|) and OLS slope of |exit| on |entry|),
# computed per window from the same point-in-time pair set as ``ic``.
# ---------------------------------------------------------------------------


def test_rolling_reports_non_mechanical_exit_ic_and_slope_columns():
    panel = make_panel(n_dates=400, horizons=[1, 2, 3, 4], seed=7)
    r = rolling_predictive_power(panel, window=12)
    assert list(r.columns)[:4] == ["observation_date", "ic", "ic_std", "n_observations"]
    assert {"exit_ic", "exit_slope"} <= set(r.columns)
    assert r["exit_ic"].notna().sum() > 0
    assert r["exit_slope"].notna().sum() > 0


def test_rolling_exit_ic_matches_manual_recompute():
    from scipy import stats as _stats

    panel = make_panel(n_dates=400, horizons=[1, 2, 3, 4], seed=7)
    window, horizons = 12, [2, 3, 4]
    r = rolling_predictive_power(panel, window=window, horizons=horizons)
    row = r[r["exit_ic"].notna()].iloc[len(r[r["exit_ic"].notna()]) // 2]
    d = pd.Timestamp(row["observation_date"])
    start = d - pd.DateOffset(months=window)

    entry, exit_ = [], []
    for cohort in panel.as_cohorts():
        path = cohort.convergence_path
        m1 = path["relative_horizon"] == 1
        if not m1.any() or cohort.divergence_at_horizon(1) is None:
            continue
        exit_date = pd.Timestamp(path.loc[m1, "observation_date"].iloc[-1])
        for h in horizons:
            mh = path["relative_horizon"] == h
            if not mh.any() or cohort.divergence_at_horizon(h) is None:
                continue
            obs = pd.Timestamp(path.loc[mh, "observation_date"].iloc[-1])
            if start <= obs <= d and exit_date <= d:
                entry.append(abs(float(cohort.divergence_at_horizon(h))))
                exit_.append(abs(float(cohort.divergence_at_horizon(1))))

    entry, exit_ = np.asarray(entry), np.asarray(exit_)
    assert len(entry) == row["n_observations"]
    np.testing.assert_allclose(row["exit_ic"], _stats.spearmanr(entry, exit_)[0])
    np.testing.assert_allclose(row["exit_slope"], np.polyfit(entry, exit_, 1)[0])


def test_rolling_exit_ic_is_point_in_time():
    panel = make_panel(n_dates=400, horizons=[1, 2, 3, 4], seed=7)
    df = panel.to_dataframe()
    dates = sorted(df["observation_date"].unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    rng = np.random.default_rng(0)
    df_pert = df.copy()
    later = df_pert["observation_date"] > cutoff
    df_pert.loc[later, "divergence"] = df_pert.loc[later, "divergence"] + rng.normal(
        0.0, 5.0, later.sum()
    )
    base = rolling_predictive_power(DivergencePanel(df), window=12)
    pert = rolling_predictive_power(DivergencePanel(df_pert), window=12)
    base_at = base[base["observation_date"] <= cutoff].reset_index(drop=True)
    pert_at = pert[pert["observation_date"] <= cutoff].reset_index(drop=True)
    assert len(base_at) == len(pert_at) > 0
    assert base_at["exit_ic"].notna().sum() > 0
    for col in ("exit_ic", "exit_slope"):
        np.testing.assert_allclose(base_at[col].to_numpy(), pert_at[col].to_numpy(), equal_nan=True)


def test_rolling_exit_ic_constant_entry_is_nan_without_warning():
    panel = make_panel(n_dates=400, horizons=[1, 2, 3, 4], seed=7)
    df = panel.to_dataframe()
    df.loc[df["relative_horizon"] != 1, "divergence"] = 2.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = rolling_predictive_power(DivergencePanel(df), window=12)
    assert not any(issubclass(w.category, ConstantInputWarning) for w in caught)
    assert (r["n_observations"] >= 6).any()
    assert r["exit_ic"].isna().all()
    assert r["exit_slope"].isna().all()


def test_rolling_empty_result_has_exit_columns():
    df = make_panel(n_dates=20, horizons=[1, 2], seed=1).to_dataframe()
    r = rolling_predictive_power(DivergencePanel(df), window=12, horizons=[5])
    assert {"exit_ic", "exit_slope"} <= set(r.columns)


def test_cohort_with_settlement_only_before_m0_is_incomplete():
    # Settlement on the h == 1 row only (no M+0 / post-settlement row): not complete,
    # so the posterior reports too few complete cohorts rather than a missing-M+0 mismatch.
    rows = []
    for i, tgt in enumerate(pd.period_range("2022-01", periods=12, freq="M")):
        for h in (3, 2, 1):
            obs = (tgt - h).to_timestamp() + pd.Timedelta(days=14)
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": str(tgt),
                    "fundamental_value": 50.0 + i,
                    "forward_value": 49.0,
                    "divergence": 1.0 + i,
                    "relative_horizon": h,
                    "data_vintage": obs,
                    "settlement_value": 50.0 if h == 1 else np.nan,
                }
            )
    panel = DivergencePanel(pd.DataFrame(rows))
    assert panel.as_cohorts().n_complete == 0
    with pytest.raises(InsufficientDataError, match="found only 0 complete cohort"):
        posterior_convergence_probability(panel, horizon=3)
