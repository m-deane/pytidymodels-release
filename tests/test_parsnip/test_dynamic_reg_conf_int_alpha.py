"""Fast unit tests for dynamic_reg conf_int alpha + OOS variance (N1).

Uses a mocked ModelFit / fit_data so these do not require PyMC MCMC.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from py_parsnip.engines.pymc_dynamic_reg import PymcDynamicRegEngine


def _mock_fit(exog_vars=None, sigma_drift_means=None):
    exog_vars = exog_vars or []
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    fitted = np.array([1.0, 1.1, 1.2, 1.3, 1.4], dtype=float)
    last_state_mean = {"Intercept": 1.4}
    last_state_std = {"Intercept": 0.2}
    for col in exog_vars:
        last_state_mean[f"beta_{col}"] = 0.5
        last_state_std[f"beta_{col}"] = 0.1
    if sigma_drift_means is None:
        sigma_drift_means = {"Intercept": 0.3}
        for col in exog_vars:
            sigma_drift_means[f"beta_{col}"] = 0.2
    fit_data = {
        "exog_vars": exog_vars,
        "date_col": "date",
        "dates": dates.values,
        "fitted": fitted,
        "last_state_mean": last_state_mean,
        "last_state_std": last_state_std,
        "sigma_drift_means": sigma_drift_means,
        "sigma_mean": 1.0,
    }
    return SimpleNamespace(fit_data=fit_data)


def test_conf_int_honors_alpha_width_ratio():
    engine = PymcDynamicRegEngine()
    fit = _mock_fit()
    # One in-sample + one OOS row
    new_data = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-05"), pd.Timestamp("2020-01-06")],
        }
    )
    wide = engine.predict_raw(fit, new_data, type="conf_int", alpha=0.05)
    narrow = engine.predict_raw(fit, new_data, type="conf_int", alpha=0.20)
    wide_w = (wide[".pred_upper"] - wide[".pred_lower"]).iloc[-1]
    narrow_w = (narrow[".pred_upper"] - narrow[".pred_lower"]).iloc[-1]
    expected = norm.ppf(1 - 0.05 / 2) / norm.ppf(1 - 0.20 / 2)
    assert wide_w > narrow_w
    assert wide_w / narrow_w == pytest.approx(expected, rel=1e-6)


def test_conf_int_uses_sigma_drift_and_x_weighting():
    engine = PymcDynamicRegEngine()
    fit = _mock_fit(exog_vars=["x1"], sigma_drift_means={"Intercept": 0.0, "beta_x1": 1.0})
    # Two OOS rows with different |x| — larger |x| must widen the interval
    new_data = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-07")],
            "x1": [1.0, 4.0],
        }
    )
    out = engine.predict_raw(fit, new_data, type="conf_int", alpha=0.05)
    w0 = out[".pred_upper"].iloc[0] - out[".pred_lower"].iloc[0]
    w1 = out[".pred_upper"].iloc[1] - out[".pred_lower"].iloc[1]
    # steps_ahead also grows (1 vs 2), and X^2 is 1 vs 16 — width must increase
    assert w1 > w0


def test_conf_int_rejects_invalid_alpha():
    engine = PymcDynamicRegEngine()
    fit = _mock_fit()
    new_data = pd.DataFrame({"date": [pd.Timestamp("2020-01-06")]})
    with pytest.raises(ValueError, match="alpha"):
        engine.predict_raw(fit, new_data, type="conf_int", alpha=0.0)
