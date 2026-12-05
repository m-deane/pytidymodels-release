"""Nested fits keep the recipe's formula and the outcome lags a step names.

Audit cluster C2: ``fit_nested`` prepped a multivariate group's recipe on the
predictors only (so ``step_lag(["y"])`` had nothing to lag) and built the model
formula from every baked column (so ``recipe("y ~ x1")`` fitted on x1, x2, x3).
``Workflow.fit`` does neither; the nested paths must agree with it.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import all_numeric, recipe
from py_workflows import workflow


def _panel(n_per_group: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for g in ("A", "B"):
        dates = pd.date_range("2020-01-01", periods=n_per_group, freq="D")
        x1 = rng.normal(size=n_per_group)
        x2 = rng.normal(size=n_per_group)
        x3 = rng.normal(size=n_per_group)
        y = np.zeros(n_per_group)
        for t in range(1, n_per_group):
            y[t] = 0.7 * y[t - 1] + 0.5 * x1[t] + rng.normal(scale=0.1)
        frames.append(
            pd.DataFrame({"date": dates, "country": g, "x1": x1, "x2": x2, "x3": x3, "y": y})
        )
    return pd.concat(frames, ignore_index=True)


def _terms(model_fit) -> list:
    _, coefs, _ = model_fit.extract_outputs()
    return sorted(v for v in coefs["variable"] if v != "Intercept")


def _wf(rec):
    return workflow().add_recipe(rec).add_model(linear_reg())


@pytest.mark.parametrize("per_group_prep", [True, False])
def test_nested_keeps_recipe_formula_and_outcome_lags(per_group_prep):
    data = _panel()
    rec = recipe(data.drop(columns=["country"]), "y ~ x1").step_lag(["y"], lags=[1, 2])
    rec = rec.step_naomit()

    single = _wf(rec).fit(data[data["country"] == "A"].drop(columns=["country"]))
    expected = ["x1", "y_lag_1", "y_lag_2"]
    assert _terms(single.fit) == expected

    nested = _wf(rec).fit_nested(data, group_col="country", per_group_prep=per_group_prep)
    for group in ("A", "B"):
        assert _terms(nested.group_fits[group].fit) == expected, group

    # Prediction and evaluation run on the lagged recipe without error.
    test = _panel(80).groupby("country", group_keys=False).tail(20)
    preds = nested.predict(test)
    assert preds[".pred"].notna().any()
    nested.evaluate(test)


def test_nested_formula_rebuild_keeps_only_declared_predictors():
    """A step that removes a declared predictor does not pull in undeclared columns."""
    data = _panel()
    rec = (
        recipe(data.drop(columns=["country"]), "y ~ x1")
        .step_lag(["y", "x1"], lags=[1])
        .step_rm(["x1"])
        .step_naomit()
    )
    single = _wf(rec).fit(data[data["country"] == "A"].drop(columns=["country"]))
    expected = ["x1_lag_1", "y_lag_1"]
    assert _terms(single.fit) == expected

    nested = _wf(rec).fit_nested(data, group_col="country")
    assert _terms(nested.group_fits["A"].fit) == expected


def test_nested_all_numeric_selector_lags_outcome():
    data = _panel()
    rec = recipe(data.drop(columns=["country"]), "y ~ x1").step_lag(all_numeric(), lags=[1])
    rec = rec.step_naomit()
    nested = _wf(rec).fit_nested(data, group_col="country")
    assert "y_lag_1" in _terms(nested.group_fits["A"].fit)


def test_nested_default_selector_still_excludes_outcome():
    """Leak protection: the omitted selector on a multivariate group never lags y."""
    data = _panel()
    rec = recipe(data.drop(columns=["country"]), "y ~ x1 + x2").step_lag(lags=[1])
    rec = rec.step_naomit()
    terms = _terms(_wf(rec).fit_nested(data, group_col="country").group_fits["A"].fit)
    assert "y_lag_1" not in terms
    assert {"x1_lag_1", "x2_lag_1"} <= set(terms)


def test_nested_formulaless_all_numeric_step_keeps_outcome_out_of_pca():
    """all_numeric() brings the outcome into prep; a later PCA still leaves it alone."""
    from py_recipes import all_numeric_predictors

    # A formula-less recipe takes the first numeric column as the outcome.
    data = _panel().rename(columns={"y": "sales"})[["country", "sales", "x1", "x2", "x3"]]
    rec = (
        recipe()
        .step_impute_median(all_numeric())
        .step_normalize(all_numeric_predictors())
        .step_pca(num_comp=2)
    )
    nested = workflow().add_recipe(rec).add_model(linear_reg())
    nested = nested.fit_nested(data, group_col="country")
    fit_a = nested.group_fits["A"]
    assert fit_a.formula.split("~")[0].strip() == "sales"
    assert _terms(fit_a.fit) == ["PC1", "PC2"]
