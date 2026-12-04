"""Influence diagnostics (leverage / Cook's D / externally studentized residuals).

Gap 3 of the 2026-11-03 R-package gap review: R's ``influence.measures`` /
``performance::check_outliers`` equivalents on linear models.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

from py_parsnip import glm, linear_reg
from py_parsnip.utils.influence import (
    INFLUENCE_COLUMNS,
    hat_values_from_design,
    influence_outliers,
)

BASE_COLS = [
    "actuals",
    "fitted",
    "forecast",
    "residuals",
    "split",
    "model",
    "model_group_name",
    "group",
]


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    n = 80
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 1.5 + 2.0 * df["x1"] - 0.7 * df["x2"] + rng.normal(scale=0.5, size=n)
    return df


@pytest.fixture
def reference(data):
    X = sm.add_constant(data[["x1", "x2"]])
    res = sm.OLS(data["y"], X).fit()
    infl = OLSInfluence(res)
    return {
        "leverage": np.asarray(infl.hat_matrix_diag),
        "cooks_d": np.asarray(infl.cooks_distance[0]),
        "student_resid": np.asarray(infl.resid_studentized_external),
    }


def _train(outputs):
    return outputs[outputs["split"] == "train"]


@pytest.mark.parametrize("engine", ["statsmodels", "sklearn"])
def test_linear_reg_matches_statsmodels_olsinfluence(data, reference, engine):
    fit = linear_reg().set_engine(engine).fit(data, "y ~ x1 + x2")
    outputs, _, _ = fit.extract_outputs()
    tr = _train(outputs)
    for col in INFLUENCE_COLUMNS:
        np.testing.assert_allclose(tr[col].to_numpy(), reference[col], rtol=0, atol=1e-8)


def test_existing_columns_unchanged_and_influence_appended(data):
    for engine in ["statsmodels", "sklearn"]:
        fit = linear_reg().set_engine(engine).fit(data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert list(outputs.columns) == BASE_COLS + INFLUENCE_COLUMNS


def test_glm_gaussian_matches_ols(data, reference):
    fit = glm(family="gaussian").fit(data, "y ~ x1 + x2")
    outputs, _, _ = fit.extract_outputs()
    tr = _train(outputs)
    assert list(outputs.columns)[-3:] == INFLUENCE_COLUMNS
    np.testing.assert_allclose(tr["leverage"], reference["leverage"], atol=1e-8)
    np.testing.assert_allclose(tr["cooks_d"], reference["cooks_d"], atol=1e-8)
    np.testing.assert_allclose(tr["student_resid"], reference["student_resid"], atol=1e-8)


def test_glm_poisson_matches_statsmodels_glminfluence():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y"] = rng.poisson(np.exp(0.3 + 0.6 * df["x"]))
    fit = glm(family="poisson").fit(df, "y ~ x")
    tr = _train(fit.extract_outputs()[0])

    res = sm.GLM(df["y"], sm.add_constant(df[["x"]]), family=sm.families.Poisson()).fit()
    infl = res.get_influence()
    h = np.asarray(infl.hat_matrix_diag)
    np.testing.assert_allclose(tr["leverage"], h, atol=1e-8)
    np.testing.assert_allclose(tr["cooks_d"], np.asarray(infl.cooks_distance[0]), atol=1e-8)
    # R's rstudent.glm (Williams 1987) for poisson: no sigma scaling.
    dev = np.asarray(res.resid_deviance)
    pear = np.asarray(res.resid_pearson)
    expected = np.sign(dev) * np.sqrt(dev**2 + h * pear**2 / (1 - h))
    np.testing.assert_allclose(tr["student_resid"], expected, atol=1e-8)


def test_test_rows_are_nan(data):
    train, test = data.iloc[:60], data.iloc[60:]
    for spec in [
        linear_reg().set_engine("statsmodels"),
        linear_reg().set_engine("sklearn"),
        glm(family="gaussian"),
    ]:
        fit = spec.fit(train, "y ~ x1 + x2").evaluate(test)
        outputs, _, _ = fit.extract_outputs()
        te = outputs[outputs["split"] == "test"]
        assert len(te) == 20
        for col in INFLUENCE_COLUMNS:
            assert te[col].isna().all()
            assert _train(outputs)[col].notna().all()


def test_hat_values_handles_intercept_and_rank_deficiency(data):
    X = data[["x1", "x2"]].to_numpy()
    h_with = hat_values_from_design(X, add_intercept=True)
    h_ref = OLSInfluence(sm.OLS(data["y"], sm.add_constant(X)).fit()).hat_matrix_diag
    np.testing.assert_allclose(h_with, h_ref, atol=1e-10)
    assert h_with.sum() == pytest.approx(3.0)
    # Duplicated column: rank stays 3, trace of H stays 3.
    X_dup = np.column_stack([X, X[:, 0]])
    h_dup = hat_values_from_design(X_dup, add_intercept=True)
    np.testing.assert_allclose(h_dup, h_with, atol=1e-10)
    # No intercept
    h_noint = hat_values_from_design(X, add_intercept=False)
    assert h_noint.sum() == pytest.approx(2.0)


def test_sklearn_no_intercept_matches_statsmodels(data):
    fit = linear_reg(intercept=False).set_engine("sklearn").fit(data, "y ~ x1 + x2")
    tr = _train(fit.extract_outputs()[0])
    res = sm.OLS(data["y"], data[["x1", "x2"]]).fit()
    infl = OLSInfluence(res)
    np.testing.assert_allclose(tr["leverage"], infl.hat_matrix_diag, atol=1e-8)
    np.testing.assert_allclose(tr["cooks_d"], infl.cooks_distance[0], atol=1e-8)
    np.testing.assert_allclose(tr["student_resid"], infl.resid_studentized_external, atol=1e-8)


def _planted(data):
    df = data.copy()
    # High-leverage point far out in x1 with a response off the true line.
    df.loc[len(df)] = {"x1": 8.0, "x2": 0.0, "y": -10.0}
    return df


@pytest.mark.parametrize("engine", ["statsmodels", "sklearn"])
def test_planted_high_leverage_outlier_flagged(data, engine):
    df = _planted(data)
    fit = linear_reg().set_engine(engine).fit(df, "y ~ x1 + x2")
    flagged = influence_outliers(fit)
    planted_pos = len(df) - 1
    assert planted_pos in flagged.index
    row = flagged.loc[planted_pos]
    assert row["flag_cooks"]
    assert row["cooks_d"] > 4 / len(df)
    assert row["leverage"] == _train(fit.extract_outputs()[0])["leverage"].max()
    # Clean data flags only a handful of rows (no false explosion).
    assert len(flagged) < 0.15 * len(df)


def test_influence_outliers_accepts_outputs_and_thresholds(data):
    df = _planted(data)
    fit = linear_reg().set_engine("statsmodels").fit(df, "y ~ x1 + x2")
    outputs = fit.extract_outputs()[0]
    a = influence_outliers(outputs)
    b = influence_outliers(fit)
    pd.testing.assert_frame_equal(a, b)
    # Numeric thresholds: huge thresholds flag nothing
    none = influence_outliers(outputs, cooks_threshold=1e9, resid_threshold=1e9)
    assert none.empty
    assert {"flag_cooks", "flag_resid", "flag_leverage"} <= set(none.columns)
    # k/n string form and leverage rule
    lev = influence_outliers(
        outputs, cooks_threshold=1e9, resid_threshold=1e9, leverage_threshold="3p/n"
    )
    assert (len(df) - 1) in lev.index
    assert lev["flag_leverage"].all()


def test_influence_outliers_workflow_fit(data):
    from py_workflows import workflow

    df = _planted(data)
    wf_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(df)
    flagged = influence_outliers(wf_fit)
    assert (len(df) - 1) in flagged.index


def test_influence_outliers_errors():
    with pytest.raises(ValueError, match="leverage"):
        influence_outliers(pd.DataFrame({"actuals": [1.0], "split": ["train"]}))
    out = pd.DataFrame(
        {
            "split": ["train"] * 3,
            "leverage": [0.1] * 3,
            "cooks_d": [0.1] * 3,
            "student_resid": [0.0] * 3,
        }
    )
    with pytest.raises(ValueError, match="cooks_threshold"):
        influence_outliers(out, cooks_threshold="abc")
    with pytest.raises(TypeError):
        influence_outliers(42)
