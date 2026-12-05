"""Review fix #2: a transformed LHS with ``.`` must never leak the raw outcome.

Before the fix, ``mold("np.log(y) ~ .", data)`` on a frame with a datetime
column put ``y`` in the predictors, because the dot expansion excluded the
literal string ``np.log(y)`` rather than the column ``y``.
"""

import numpy as np
import pandas as pd
import pytest

from py_hardhat import forge, mold


def _frame(with_date: bool) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 40
    data = pd.DataFrame(
        {
            "y": rng.uniform(1.0, 5.0, n),
            "y2": rng.uniform(1.0, 5.0, n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    if with_date:
        data.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq="D"))
    return data


@pytest.mark.parametrize("with_date", [True, False])
@pytest.mark.parametrize(
    "formula",
    ["np.log(y) ~ .", "I(y * 2) ~ .", "np.sqrt(y) ~ . - z", "y ~ ."],
)
def test_raw_outcome_never_a_predictor(formula, with_date):
    molded = mold(formula, _frame(with_date))
    predictors = list(molded.predictors.columns)
    assert "y" not in predictors
    assert "date" not in predictors
    assert "x" in predictors
    assert "y2" in predictors


@pytest.mark.parametrize("with_date", [True, False])
def test_transformed_outcome_values(with_date):
    data = _frame(with_date)
    molded = mold("np.log(y) ~ .", data)
    np.testing.assert_allclose(molded.outcomes.iloc[:, 0].to_numpy(), np.log(data["y"]))


@pytest.mark.parametrize("with_date", [True, False])
@pytest.mark.parametrize("formula", ["y + y2 ~ .", "np.log(y) + y2 ~ ."])
def test_multi_outcome_dot(formula, with_date):
    molded = mold(formula, _frame(with_date))
    assert list(molded.predictors.columns) == ["Intercept", "x", "z"]
    assert molded.outcomes.shape[1] == 2


def test_forge_matches_mold_columns_with_date():
    data = _frame(True)
    molded = mold("np.log(y) ~ .", data.iloc[:30])
    forged = forge(data.iloc[30:], molded.blueprint)
    assert list(forged.predictors.columns) == list(molded.predictors.columns)
    assert "y" not in forged.predictors.columns
