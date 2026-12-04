"""Regression tests for review follow-ups N3, N7 and N8 (py_backtest).

- N3: VintageSplit validates ``future_predictors``. The default is now
  "unavailable" (planned 1.2.0 migration). Docs record that flip.
- N8: ``collect_predictions_by_horizon(zero_based=...)`` -- opt-in "0M ahead"
  labels for same-month (M+0) predictions; legacy "1M ahead" default now emits a
  FutureWarning only when relabelling actually happens.
- N7: ``BacktestResults.diebold_mariano_test`` -- per-prediction loss
  differentials, Newey-West (Bartlett) variance at lag h-1, HLN factor.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from py_backtest import BacktestResults, VintageCV
from py_backtest.vintage_split import VintageSplit


# --------------------------------------------------------------------- N3
def _vsplit_kwargs(**over):
    kw = dict(
        data=pd.DataFrame({"x": [1]}),
        in_id=np.array([0]),
        out_id=np.array([0]),
        id="V1",
        vintage_date=pd.Timestamp("2023-01-15"),
        training_start=pd.Timestamp("2022-01-01"),
        training_end=pd.Timestamp("2023-01-01"),
        test_start=pd.Timestamp("2023-01-16"),
        test_end=pd.Timestamp("2023-02-01"),
        as_of_col="as_of_date",
        date_col="date",
        vintage_selection="latest",
    )
    kw.update(over)
    return kw


def test_vintage_split_rejects_unknown_future_predictors_policy():
    with pytest.raises(ValueError, match="future_predictors"):
        VintageSplit(**_vsplit_kwargs(future_predictors="strict"))


def test_vintage_split_default_policy_is_unavailable():
    assert VintageSplit(**_vsplit_kwargs()).future_predictors == "unavailable"
    assert (
        VintageSplit(**_vsplit_kwargs(future_predictors="first_release")).future_predictors
        == "first_release"
    )


def test_future_predictors_docs_record_default_flip():
    assert "flipped" in VintageSplit.__doc__
    assert "flipped" in VintageCV.__init__.__doc__
    assert "unavailable" in VintageSplit.__doc__
    assert "unavailable" in VintageCV.__init__.__doc__


# --------------------------------------------------------------------- N8
def _horizon_results(vintage, pred_dates):
    preds = pd.DataFrame(
        {
            "date": pd.to_datetime(pred_dates),
            "actual": 1.0,
            ".pred": 0.0,
        }
    )
    fold = {
        "vintage_info": {"vintage_date": pd.Timestamp(vintage)},
        "predictions": preds,
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [1.0]}),
    }
    return BacktestResults({"wf": {"wflow_id": "wf", "folds": [fold]}})


def test_zero_based_labels_same_month_as_0m():
    res = _horizon_results("2023-01-01", ["2023-01-20", "2023-02-01", "2023-03-01"])
    labels = res.collect_predictions_by_horizon(zero_based=True)["relative_horizon"]
    assert labels.tolist() == ["0M ahead", "1M ahead", "2M ahead"]


def test_legacy_default_clamps_and_warns_on_same_month():
    res = _horizon_results("2023-01-01", ["2023-01-20", "2023-02-01"])
    with pytest.warns(FutureWarning, match="zero_based=True"):
        labels = res.collect_predictions_by_horizon()["relative_horizon"]
    assert labels.tolist() == ["1M ahead", "1M ahead"]


def test_explicit_legacy_is_silent_and_no_m0_is_silent():
    res = _horizon_results("2023-01-01", ["2023-01-20", "2023-02-01"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        labels = res.collect_predictions_by_horizon(zero_based=False)["relative_horizon"]
        assert labels.tolist() == ["1M ahead", "1M ahead"]
        res2 = _horizon_results("2023-01-01", ["2023-02-01", "2023-03-01"])
        res2.collect_predictions_by_horizon()


def test_compute_horizon_metrics_forwards_zero_based():
    from py_yardstick import rmse

    res = _horizon_results("2023-01-01", ["2023-01-10", "2023-01-20", "2023-02-01", "2023-02-15"])
    hm = res.compute_horizon_metrics(metrics_list=[rmse], zero_based=True)
    assert set(hm["relative_horizon"]) == {"0M ahead", "1M ahead"}


# --------------------------------------------------------------------- N7
def _dm_results(e_a, e_b, steps=1):
    """Build results where each vintage makes ``steps`` predictions."""
    n = len(e_a)
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    out = {}
    for name, errs in (("a", e_a), ("b", e_b)):
        folds = []
        for v in range(0, n, steps):
            idx = slice(v, v + steps)
            preds = pd.DataFrame(
                {"date": dates[idx], "actual": 0.0, ".pred": -np.asarray(errs[idx], float)}
            )
            folds.append(
                {
                    "vintage_info": {"vintage_date": dates[v] - pd.Timedelta(days=1)},
                    "predictions": preds,
                    "metrics": pd.DataFrame({"metric": ["rmse"], "value": [1.0]}),
                }
            )
        out[name] = {"wflow_id": name, "folds": folds}
    return BacktestResults(out)


def _ma_errors(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n + 2)
    return u[2:] + 0.6 * u[1:-1] + 0.3 * u[:-2]


def test_dm_matches_newey_west_hac_and_hln_formula():
    e_a, e_b = _ma_errors(60, 1), 1.2 * _ma_errors(60, 2)
    h = 3
    res = _dm_results(e_a, e_b)
    out = res.diebold_mariano_test("a", "b", h=h)

    d = e_a**2 - e_b**2
    T = len(d)
    ols = sm.OLS(d, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": h - 1})
    dm_ref = d.mean() / np.sqrt(ols.cov_params()[0, 0])
    hln_ref = dm_ref * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p_ref = 2 * stats.t.sf(abs(hln_ref), df=T - 1)

    assert out["n_obs"] == T and out["nw_lags"] == h - 1
    assert out["dm_statistic"] == pytest.approx(dm_ref, rel=1e-10)
    assert out["statistic"] == pytest.approx(hln_ref, rel=1e-10)
    assert out["p_value"] == pytest.approx(p_ref, rel=1e-10)


def test_dm_without_hln_uses_normal():
    e_a, e_b = _ma_errors(40, 3), _ma_errors(40, 4)
    out = _dm_results(e_a, e_b).diebold_mariano_test("a", "b", h=1, hln=False)
    d = e_a**2 - e_b**2
    dm = d.mean() / np.sqrt(np.var(d) / len(d))
    assert out["statistic"] == pytest.approx(dm, rel=1e-10)
    assert out["p_value"] == pytest.approx(2 * stats.norm.sf(abs(dm)), rel=1e-10)


def test_dm_absolute_loss_and_winner():
    rng = np.random.default_rng(5)
    e_b = rng.normal(size=80) * 3.0
    e_a = rng.normal(size=80) * 0.5
    out = _dm_results(e_a, e_b).diebold_mariano_test("a", "b", h=1, loss="absolute")
    assert out["is_significant"] and out["winner"] == "a" and out["statistic"] < 0
    assert out["mean_loss_diff"] == pytest.approx(np.mean(np.abs(e_a) - np.abs(e_b)))


def test_dm_default_h_is_steps_per_vintage():
    e_a, e_b = _ma_errors(48, 6), _ma_errors(48, 7)
    out = _dm_results(e_a, e_b, steps=4).diebold_mariano_test("a", "b")
    assert out["h"] == 4 and out["nw_lags"] == 3


def test_dm_errors():
    res = _dm_results(_ma_errors(10, 8), _ma_errors(10, 9))
    with pytest.raises(ValueError, match="not found"):
        res.diebold_mariano_test("a", "zzz")
    with pytest.raises(ValueError, match="loss"):
        res.diebold_mariano_test("a", "b", loss="huber")
    with pytest.raises(ValueError, match="smaller than"):
        res.diebold_mariano_test("a", "b", h=10)


def test_model_significance_docstring_is_accurate():
    doc = BacktestResults.test_model_significance.__doc__
    assert "NOT a full Diebold-Mariano test" in doc
    assert "diebold_mariano_test" in doc
    assert "does not correct for autocorrelation" in doc
