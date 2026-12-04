"""Regression tests for forge() handling of functional/transform formula terms.

Pre-existing bug (found during the TODO autopilot run, 2026-05-31): forge()'s
_validate_columns required functional design columns such as ``I(dubai * wti)``
to be present as literal columns in new_data, instead of letting formulaic
recompute them from the base columns at predict time. This broke the documented
``I(x1*x2)`` / ``I(x1**2)`` formula feature on the plain predict path.

Fix: _validate_columns now derives the required base columns from
``model_spec.required_variables`` (the true base-variable set), which excludes
transforms and the intercept, while still requiring genuine base predictors and
categorical columns.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflows.workflow import Workflow
from py_parsnip import linear_reg


def _frame(seed=0, n=80):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "dubai": rng.standard_normal(n).cumsum() + 50,
            "wti": rng.standard_normal(n).cumsum() + 55,
            "cat": np.where(rng.random(n) > 0.5, "A", "B"),
        }
    )
    df["brent"] = (
        0.5 * df["dubai"]
        + 0.4 * df["wti"]
        + 0.01 * df["dubai"] * df["wti"]
        + rng.standard_normal(n)
    )
    return df.iloc[:60], df.iloc[60:]


def test_interaction_term_predicts():
    """I(a*b) interaction: fit + predict must succeed and return horizon rows."""
    train, test = _frame()
    wf = Workflow().add_formula("brent ~ dubai + wti + I(dubai*wti)").add_model(linear_reg())
    fit = wf.fit(train)
    preds = fit.predict(test)
    assert len(preds) == len(test)


def test_polynomial_term_predicts():
    """I(a**2) polynomial: fit + predict must succeed."""
    train, test = _frame(seed=1)
    wf = Workflow().add_formula("brent ~ dubai + wti + I(dubai**2)").add_model(linear_reg())
    fit = wf.fit(train)
    preds = fit.predict(test)
    assert len(preds) == len(test)


def test_multiple_functional_terms_predict():
    """Mixed interaction + polynomial in one formula."""
    train, test = _frame(seed=2)
    wf = (
        Workflow()
        .add_formula("brent ~ dubai + wti + I(dubai*wti) + I(dubai**2)")
        .add_model(linear_reg())
    )
    fit = wf.fit(train)
    preds = fit.predict(test)
    assert len(preds) == len(test)


def test_categorical_still_requires_its_base_column():
    """The fix must NOT weaken validation: a categorical predictor that is
    genuinely absent from new_data must still raise."""
    train, test = _frame(seed=3)
    wf = Workflow().add_formula("brent ~ wti + cat").add_model(linear_reg())
    fit = wf.fit(train)
    bad = test.drop(columns=["cat"])
    with pytest.raises(ValueError, match="missing from new_data"):
        fit.predict(bad)


def test_genuinely_missing_plain_predictor_still_raises():
    """A genuinely missing plain numeric predictor must still raise."""
    train, test = _frame(seed=4)
    wf = Workflow().add_formula("brent ~ dubai + wti").add_model(linear_reg())
    fit = wf.fit(train)
    bad = test.drop(columns=["wti"])
    with pytest.raises(ValueError, match="missing from new_data"):
        fit.predict(bad)
