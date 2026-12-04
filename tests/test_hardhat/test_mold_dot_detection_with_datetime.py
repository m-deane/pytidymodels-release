"""mold() must treat only a standalone ``.`` as dot notation.

With a datetime column in the data, any ``.`` on the right-hand side (a decimal
such as ``0.5``, or an attribute such as ``np.log``) used to be read as dot
notation, and the whole right-hand side was replaced by every non-datetime
column. ``y ~ I(x1*0.5)`` silently became ``y ~ x1 + x2 + x3``, and
``y ~ . - x3`` lost its ``- x3``.
"""

import numpy as np
import pandas as pd
import pytest

from py_hardhat import mold


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    plain = pd.DataFrame(
        {
            "x1": rng.normal(size=30) + 3,
            "x2": rng.normal(size=30) + 3,
            "x3": rng.normal(size=30),
        }
    )
    plain["y"] = plain["x1"] * 2 - plain["x2"]
    dated = plain.assign(date=pd.date_range("2024-01-01", periods=30))
    return plain, dated


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ I(x1*0.5)",
        "y ~ np.log(x1)",
        "y ~ x1 + I(x2**1.5)",
        "y ~ x1 + I(x2 * .5)",
        "y ~ .",
        "y ~ . - x3",
        "y ~ x1 + x2",
    ],
)
def test_datetime_column_does_not_change_the_design_matrix(frames, formula):
    plain, dated = frames
    without = mold(formula, plain).predictors
    with_date = mold(formula, dated).predictors
    assert list(with_date.columns) == list(without.columns)
    np.testing.assert_allclose(with_date.to_numpy(), without.to_numpy())


def test_decimal_term_is_evaluated_not_replaced(frames):
    _, dated = frames
    X = mold("y ~ I(x1*0.5)", dated).predictors
    assert list(X.columns) == ["Intercept", "I(x1 * 0.5)"]
    np.testing.assert_allclose(X["I(x1 * 0.5)"].to_numpy(), dated["x1"].to_numpy() * 0.5)


def test_dot_still_excludes_the_datetime_column(frames):
    _, dated = frames
    X = mold("y ~ .", dated).predictors
    assert list(X.columns) == ["Intercept", "x1", "x2", "x3"]


def test_dot_minus_term_keeps_the_removal(frames):
    _, dated = frames
    X = mold("y ~ . - x3", dated).predictors
    assert list(X.columns) == ["Intercept", "x1", "x2"]
