"""L-8: adaptive conformal inference (Gibbs & Candes) via conformal_predict(method='aci')."""

import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.conformal import aci_intervals
from py_workflows.workflow import NestedWorkflowFit, WorkflowFit

DATA = (
    Path(__file__).resolve().parents[2] / "_md" / "__data" / "european_gas_demand_weather_data.csv"
)
FORMULA = "gas_demand ~ temperature + wind_speed + doy_s + doy_c"


# ---------------------------------------------------------------- pure recursion
def test_gamma_zero_keeps_alpha_and_first_interval_is_split_conformal():
    rng = np.random.default_rng(1)
    cal = np.abs(rng.normal(size=199))
    y, p = rng.normal(size=50), np.zeros(50)
    lo, hi, path = aci_intervals(y, p, cal, alpha=0.1, gamma=0.0, window=None)
    q = np.quantile(cal, np.ceil(200 * 0.9) / 199, method="higher")
    assert hi[0] == pytest.approx(q) and lo[0] == pytest.approx(-q)
    assert np.allclose(path, 0.1)  # gamma=0: miscoverage level never moves


def test_alpha_update_known_answer():
    # calibration scores all 1 -> q=1 while alpha_t in (0,1). Miss at t0 (|y|=5>1).
    cal = np.ones(20)
    lo, hi, path = aci_intervals([5.0, 0.0, 0.0], [0.0] * 3, cal, alpha=0.1, gamma=0.1, window=None)
    assert path[0] == pytest.approx(0.1)
    assert path[1] == pytest.approx(0.1 + 0.1 * (0.1 - 1.0))  # miss -> alpha falls
    assert path[2] == pytest.approx(path[1] + 0.1 * (0.1 - 0.0))  # cover -> alpha rises
    assert hi[1] >= hi[0]  # lower alpha_t -> no narrower interval


def test_aci_repairs_a_level_shift():
    rng = np.random.default_rng(2)
    cal = np.abs(rng.normal(size=500))
    y = np.r_[rng.normal(size=300), 3 * rng.normal(size=1200)]  # variance triples
    p = np.zeros(len(y))
    lo, hi, path = aci_intervals(y, p, cal, alpha=0.1, gamma=0.02, window=500)
    assert np.mean((y[300:] >= lo[300:]) & (y[300:] <= hi[300:])) > 0.85
    assert path[300:600].min() < 0.1  # alpha_t was pushed down to widen intervals
    # a miscalibrated static interval would cover only ~0.67 of the shifted data
    q = np.quantile(cal, 0.9)
    assert np.mean(np.abs(y[300:]) <= q) < 0.75


def test_aci_input_validation():
    with pytest.raises(ValueError):
        aci_intervals([1.0], [0.0], [1.0], alpha=1.5)
    with pytest.raises(ValueError):
        aci_intervals([1.0], [0.0], [], alpha=0.1)
    with pytest.raises(ValueError):
        aci_intervals([1.0], [0.0], [1.0], alpha=0.1, gamma=-1)


# ---------------------------------------------------------- both definitions
def test_same_signature_on_both_definitions():
    a = inspect.signature(WorkflowFit.conformal_predict).parameters
    b = inspect.signature(NestedWorkflowFit.conformal_predict).parameters
    assert "gamma" in a and "gamma" in b and a["gamma"].default == b["gamma"].default


@pytest.fixture(scope="module")
def gas():
    if not DATA.exists():
        pytest.skip("gas data not available")
    d = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["country", "date"])
    d["doy_s"] = np.sin(2 * np.pi * d.date.dt.dayofyear / 365.25)
    d["doy_c"] = np.cos(2 * np.pi * d.date.dt.dayofyear / 365.25)
    return d[["date", "country", "gas_demand", "temperature", "wind_speed", "doy_s", "doy_c"]]


def _split(df):
    tr = df[df.date < "2022-01-01"].reset_index(drop=True)
    te = df[(df.date >= "2022-01-01") & (df.date < "2023-01-01")].reset_index(drop=True)
    return tr, te


def test_aci_vs_static_coverage_by_quarter_germany_2022(gas):
    """frontier.md Proof 9: static split drifts across quarters; ACI repairs it."""
    tr, te = _split(gas[gas.country == "Germany"].drop(columns="country"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(tr)
        out = fit.conformal_predict(te, alpha=0.1, method="aci", gamma=0.02)
    assert {".pred", ".pred_lower", ".pred_upper", ".conf_method"} <= set(out.columns)
    assert (out[".conf_method"] == "aci").all() and len(out) == len(te)
    y = te["gas_demand"].to_numpy()
    p = fit.predict(te)[".pred"].to_numpy()
    resid = fit.extract_outputs()[0].query("split == 'train'")["residuals"].abs().to_numpy()
    static_cov = np.abs(y - p) <= np.quantile(resid[-365:], 0.9)  # last 365 train days
    aci_cov = ((y >= out[".pred_lower"]) & (y <= out[".pred_upper"])).to_numpy()
    q = te.date.dt.quarter.to_numpy()
    by_q = lambda c: np.array([c[q == i].mean() for i in (1, 2, 3, 4)])
    s_q, a_q = by_q(static_cov), by_q(aci_cov)
    # static coverage drifts well below nominal in the mid-shock quarters
    assert s_q[:2].min() < 0.85
    # ACI repairs them and lands closer to the 90% target overall
    assert a_q[:2].min() > s_q[:2].min() + 0.05
    assert abs(aci_cov.mean() - 0.9) <= abs(static_cov.mean() - 0.9) + 0.01
    assert 0.86 <= aci_cov.mean() <= 0.94


def test_aci_nested_per_group(gas):
    sub = gas[gas.country.isin(["Germany", "France"])]
    tr, te = _split(sub)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = (
            workflow()
            .add_formula(FORMULA)
            .add_model(linear_reg())
            .fit_nested(tr, group_col="country")
        )
        out = nested.conformal_predict(te, alpha=0.1, method="aci", gamma=0.02)
    assert set(out["country"]) == {"Germany", "France"}
    assert (out[".conf_method"] == "aci").all()
    assert (out[".pred_upper"] >= out[".pred_lower"]).all()
    cov = ((out["country"].map(te.groupby("country").size()) > 0)).all()
    assert cov and len(out) == len(te)
