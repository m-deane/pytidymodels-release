import numpy as np
import pandas as pd
import pytest

from scipy import stats

from py_yardstick import interval_coverage, pit_histogram, pit_values, reliability_data
from ._gas import germany, ols_errors


def test_known_answer():
    q = pd.DataFrame({".pred_q25": [0.0, 0.0], ".pred_q50": [1.0, 1.0], ".pred_q75": [2.0, 2.0]})
    p = pit_values([1.0, 0.5], q)
    assert p == pytest.approx([0.5, 0.375])
    assert pit_values([-5.0, 9.0], q).tolist() == [0.0, 1.0]
    rel = reliability_data([1.0, 0.5, 1.5, 3.0], q.iloc[[0, 1, 0, 1]].reset_index(drop=True))
    assert rel["observed"].tolist() == pytest.approx([0.0, 0.5, 0.75])
    h = pit_histogram([1.0, 0.5], q, bins=4)
    assert h["count"].sum() == 2 and h["density"].sum() == pytest.approx(4.0)


def test_real_data_calibration():
    df = germany()
    y, pred = ols_errors(df, ["temperature", "lag7"])
    alphas = [0.1, 0.25, 0.5, 0.75, 0.9]
    X = df[df["date"] < "2022-01-01"]
    ytr, ptr = None, None
    tr_y = X["gas_demand"].to_numpy()
    A = np.column_stack([np.ones(len(X)), X["temperature"], X["lag7"]])
    beta = np.linalg.lstsq(A, tr_y, rcond=None)[0]
    rq = np.quantile(tr_y - A @ beta, alphas)
    q = pd.DataFrame({f".pred_q{int(a*100)}": pred + r for a, r in zip(alphas, rq)})
    rel = reliability_data(y, q)
    assert len(rel) == 5 and rel["observed"].between(0, 1).all()
    h = pit_histogram(y, q, bins=10)
    assert h["count"].sum() == len(y)
    # reliability of a manual column
    assert rel["observed"].iloc[2] == pytest.approx(np.mean(y <= q[".pred_q50"]))
    # independent cross-check: central 50% interval coverage via interval_coverage
    cov = interval_coverage(pd.Series(y), q[".pred_q25"], q[".pred_q75"])["value"].iloc[0]
    assert cov == pytest.approx(rel["observed"].iloc[3] - rel["observed"].iloc[1], abs=1e-12)


def test_plot_function():
    from py_visualize.calibration import plot_calibration

    q = pd.DataFrame({".pred_q25": [0.0, 0.0], ".pred_q50": [1.0, 1.0], ".pred_q75": [2.0, 2.0]})
    for t in ("reliability", "pit"):
        assert len(plot_calibration([1.0, 0.5], q, plot_type=t).data) >= 1


_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]


def _quantiles(n, sd):
    return pd.DataFrame(
        {f".pred_q{int(a*100)}": np.full(n, stats.norm.ppf(a, scale=sd)) for a in _LEVELS}
    )


def test_calibrated_forecasts_give_uniform_pit_and_diagonal_reliability():
    n = 20000
    y = np.random.default_rng(0).normal(0, 1, n)
    q = _quantiles(n, 1.0)
    rel = reliability_data(y, q)
    assert np.abs(rel["observed"].to_numpy() - np.array(_LEVELS)).max() < 0.015
    h = pit_histogram(y, q, bins=5)
    # inner PIT knots are 5 quantile levels so only the shape matters: mass within the
    # [0.25, 0.75] band is ~0.5
    p = pit_values(y, q)
    assert abs(np.mean((p > 0.25) & (p < 0.75)) - 0.5) < 0.02
    assert h["count"].sum() == n


def test_overconfident_quantiles_overpopulate_outer_pit_bins():
    n = 20000
    y = np.random.default_rng(1).normal(0, 1, n)
    p = pit_values(y, _quantiles(n, 0.5))  # claimed sd is half the truth
    outer = np.mean((p <= 0.1) | (p >= 0.9))
    inner = np.mean((p > 0.25) & (p < 0.75))
    assert outer > 0.3 and inner < 0.4  # calibrated would be ~0.2 and ~0.5
    rel = reliability_data(y, _quantiles(n, 0.5))
    assert rel["observed"].iloc[0] > 0.1 + 0.1 and rel["observed"].iloc[-1] < 0.9 - 0.1
