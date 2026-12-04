"""Sensitivity defaults on time-series fits and datetime formula columns."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg, linear_reg
from py_sensitivity.exceptions import SensitivityError
from py_workflows import workflow

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(1)
    n = 120
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    df["y"] = 10 + 2 * df.x + rng.normal(size=n) * 0.5
    return df.iloc[:100], df.iloc[100:]


@pytest.fixture(scope="module")
def ts_fit(frames):
    return (
        workflow()
        .add_formula("y ~ date + x + z")
        .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
        .fit(frames[0])
    )


@pytest.fixture(scope="module")
def lm_fit(frames):
    return workflow().add_formula("y ~ date + x + z").add_model(linear_reg()).fit(frames[0])


@pytest.mark.parametrize("method,kw", [("pfi", {"n_repeats": 3}), ("ale", {})])
def test_ts_default_perturb_is_raw(ts_fit, frames, method, kw):
    r = ts_fit.sensitivity(frames[1], method=method, **kw)
    assert r.perturb == "raw"
    assert len(r.scores) > 0


def test_explicit_baked_wins_on_non_ts_fit(lm_fit, frames):
    r = lm_fit.sensitivity(frames[1], method="pfi", perturb="baked", n_repeats=3)
    assert r.perturb == "baked"


def test_non_ts_default_unchanged(lm_fit, frames):
    r = lm_fit.sensitivity(frames[1], method="pfi", n_repeats=3)
    assert r.perturb == "baked"


def test_datetime_not_a_variable(ts_fit, lm_fit, frames):
    ts = set(
        ts_fit.sensitivity(frames[1], method="pfi", perturb="raw", n_repeats=3).scores["feature"]
    )
    lm = set(lm_fit.sensitivity(frames[1], method="pdp", grid_resolution=4).scores["feature"])
    assert "date" not in ts and {"x", "z"} <= ts
    assert "date" not in lm and {"x", "z"} <= lm


def test_oat_runs_and_scores_x_z(ts_fit, lm_fit, frames):
    for fit in (ts_fit, lm_fit):
        feats = set(fit.sensitivity(frames[1], method="oat").scores["feature"])
        assert feats == {"x", "z"}


def test_naming_datetime_variable_errors(lm_fit, frames):
    with pytest.raises(SensitivityError, match="not perturbable"):
        lm_fit.sensitivity(frames[1], method="pdp", variables=["date"], grid_resolution=4)
