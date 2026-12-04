"""Influence diagnostics: known-answer tests against statsmodels OLSInfluence."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_yardstick import influence_diagnostics

ATOL = 1e-8


def _data(n=60, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["y"] = 1.0 + 2.0 * d.x1 - 1.5 * d.x2 + rng.normal(size=n)
    d.loc[5, "y"] += 12.0  # outlier
    d.loc[9, ["x1", "x2"]] = [8.0, -7.0]  # high leverage
    return d


def _reference(X, y):
    infl = sm.OLS(y, X).fit().get_influence()
    return infl


def _check_against_statsmodels(out, X, y):
    infl = _reference(X, y)
    np.testing.assert_allclose(out["leverage"], infl.hat_matrix_diag, atol=ATOL)
    np.testing.assert_allclose(out["cooks_d"], infl.cooks_distance[0], atol=ATOL)
    np.testing.assert_allclose(
        out["student_resid_internal"], infl.resid_studentized_internal, atol=ATOL
    )
    np.testing.assert_allclose(
        out["student_resid_external"], infl.resid_studentized_external, atol=ATOL
    )
    np.testing.assert_allclose(out["dffits"], infl.dffits[0], atol=ATOL)


def test_raw_arrays_match_statsmodels():
    d = _data()
    X = sm.add_constant(d[["x1", "x2"]].to_numpy())
    y = d["y"].to_numpy()
    out = influence_diagnostics(X, y)
    assert len(out) == len(d)
    _check_against_statsmodels(out, X, y)


def test_dataframe_input_keeps_index_and_add_intercept():
    d = _data()
    d.index = pd.RangeIndex(100, 100 + len(d))
    out = influence_diagnostics(d[["x1", "x2"]], d["y"], add_intercept=True)
    assert out.index.equals(d.index)
    _check_against_statsmodels(out, sm.add_constant(d[["x1", "x2"]]), d["y"])


def test_flags_use_stated_thresholds_and_catch_planted_points():
    d = _data()
    X = sm.add_constant(d[["x1", "x2"]])
    out = influence_diagnostics(X, d["y"])
    n, p = X.shape
    thr = out.attrs["thresholds"]
    assert thr["leverage"] == pytest.approx(2 * p / n)
    assert thr["cooks_d"] == pytest.approx(4 / n)
    assert thr["outlier"] == 2.0
    assert out.loc[9, "high_leverage"]
    assert out.loc[5, "outlier"]
    assert out.loc[5, "influential"] or out.loc[9, "influential"]
    expect = (
        (out.leverage > 2 * p / n) | (out.cooks_d > 4 / n) | (out.student_resid_external.abs() > 2)
    )
    assert (out["flagged"] == expect).all()


def test_threshold_overrides():
    d = _data()
    X = sm.add_constant(d[["x1", "x2"]])
    out = influence_diagnostics(
        X, d["y"], cooks_threshold=1e9, leverage_threshold=1e9, outlier_threshold=1e9
    )
    assert not out["flagged"].any()


@pytest.mark.parametrize("engine", ["statsmodels", "sklearn"])
def test_modelfit_ols_engines_match_statsmodels(engine):
    d = _data()
    fit = linear_reg().set_engine(engine).fit(d, "y ~ x1 + x2")
    out = influence_diagnostics(fit)
    X = sm.add_constant(d[["x1", "x2"]])
    _check_against_statsmodels(out, X, d["y"])


def test_workflowfit_supported():
    d = _data()
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("statsmodels"))
    out = influence_diagnostics(wf.fit(d))
    _check_against_statsmodels(out, sm.add_constant(d[["x1", "x2"]]), d["y"])


def test_sklearn_without_intercept():
    d = _data()
    fit = linear_reg(intercept=False).set_engine("sklearn").fit(d, "y ~ x1 + x2 - 1")
    out = influence_diagnostics(fit)
    _check_against_statsmodels(out, d[["x1", "x2"]], d["y"])


def test_unsupported_engine_raises_not_implemented():
    d = _data()
    fit = rand_forest(trees=5).set_mode("regression").fit(d, "y ~ x1 + x2")
    with pytest.raises(NotImplementedError, match="linear"):
        influence_diagnostics(fit)


def test_penalised_sklearn_raises_not_implemented():
    d = _data()
    fit = linear_reg(penalty=0.5, mixture=0.0).set_engine("sklearn").fit(d, "y ~ x1 + x2")
    with pytest.raises(NotImplementedError, match="penal|Ridge|unpenali"):
        influence_diagnostics(fit)


def test_empty_design_raises():
    with pytest.raises(ValueError, match="empty"):
        influence_diagnostics(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError, match="empty"):
        influence_diagnostics(np.empty((5, 0)), np.arange(5.0))


def test_singular_design_raises():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(30, 1))
    X = np.column_stack([np.ones(30), a, 2.0 * a])
    with pytest.raises(ValueError, match="rank"):
        influence_diagnostics(X, rng.normal(size=30))


def test_too_few_observations_raises():
    X = np.column_stack([np.ones(3), [0.0, 1.0, 2.0]])
    with pytest.raises(ValueError, match="observations"):
        influence_diagnostics(X, np.array([1.0, 2.0, 4.0]))


def test_nan_and_shape_mismatch_raise():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    y = np.arange(10.0)
    y_bad = y.copy()
    y_bad[2] = np.nan
    with pytest.raises(ValueError, match="NaN|finite"):
        influence_diagnostics(X, y_bad)
    with pytest.raises(ValueError, match="rows"):
        influence_diagnostics(X, y[:9])
    with pytest.raises(ValueError, match="y"):
        influence_diagnostics(X)


def test_perfect_leverage_point_does_not_crash():
    # one observation alone carries a dummy -> h = 1, residual 0
    n = 12
    x = np.arange(n, dtype=float)
    dummy = np.zeros(n)
    dummy[3] = 1.0
    X = np.column_stack([np.ones(n), x, dummy])
    y = np.sin(x) + 0.1 * x
    out = influence_diagnostics(X, y)
    assert out.loc[3, "leverage"] == pytest.approx(1.0, abs=1e-8)
    assert out.loc[3, "high_leverage"]
    assert np.isfinite(out.loc[[i for i in range(n) if i != 3], "cooks_d"]).all()
