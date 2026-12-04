"""G6: WorkflowFit.evaluate(inplace=) and the FutureWarning on the default."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow


@pytest.fixture()
def fit_and_test():
    rng = np.random.default_rng(1307)
    n = 120
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = 3 + 2 * df["a"] - df["b"] + rng.normal(0, 0.5, n)
    train, test = df.iloc[:90].reset_index(drop=True), df.iloc[90:].reset_index(drop=True)
    fit = workflow().add_formula("y ~ a + b").add_model(linear_reg()).fit(train)
    return fit, test


def test_g6_inplace_false_leaves_the_fit_untouched(fit_and_test):
    fit, test = fit_and_test
    scored = fit.evaluate(test, inplace=False)
    assert scored is not fit
    assert fit.fit.evaluation_data.get("test_data") is None
    outputs, _, _ = scored.extract_outputs()
    assert set(outputs["split"]) == {"train", "test"}
    base_outputs, _, _ = fit.extract_outputs()
    assert set(base_outputs["split"]) == {"train"}


def test_g6_inplace_false_twice_does_not_warn_about_overwrite(fit_and_test):
    fit, test = fit_and_test
    first = fit.evaluate(test, inplace=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        second = first.evaluate(test.iloc[:10], inplace=False)
    assert len(first.fit.evaluation_data["test_data"]) == len(test)
    assert len(second.fit.evaluation_data["test_data"]) == 10


def test_g6_inplace_true_mutates_and_returns_self(fit_and_test):
    fit, test = fit_and_test
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = fit.evaluate(test, inplace=True)
    assert out is fit
    assert fit.fit.evaluation_data["test_data"] is not None


def test_g6_default_is_inplace_with_a_future_warning(fit_and_test):
    fit, test = fit_and_test
    with pytest.warns(FutureWarning, match="inplace"):
        out = fit.evaluate(test)
    assert out is fit
    assert fit.fit.evaluation_data["test_data"] is not None
