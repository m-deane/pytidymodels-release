"""Regression tests for BUG-002: output date misalignment with lag + naomit.

When a recipe applies ``step_lag`` followed by ``step_naomit``, the leading rows
(NaN-padded lag values) are dropped, so the baked/surviving rows correspond to
the LAST N rows of the original data. The ``_add_date_column`` helpers previously
stamped dates with a LEADING slice ``train_dates[:train_count]``, which shifted
every observation-level date earlier by the lag horizon. The fix stamps a TAIL
slice ``train_dates[-train_count:]`` to match the surviving baked index (the same
tail-alignment used for truth/prediction at workflow.py:1872).

Covers all three affected engine code paths:
  * linear_reg (sklearn)           -> sklearn_linear_reg.py
  * gen_additive_mod (pygam)       -> pygam_gam.py
  * boost_tree (gradient boosting) -> gradient_boosting_utils._add_date_column
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_workflows import workflow
from py_parsnip import (
    linear_reg,
    gen_additive_mod,
    boost_tree,
    glm,
    huber_reg,
    bayesian_ridge,
    robust_reg,
)


def _make_lagged_data(n=30):
    """30-row daily series; step_lag([1,2,3]) + step_naomit drops first 3 rows."""
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "date": dates,
            "x": np.arange(n, dtype=float),
            "y": rng.standard_normal(n),
        }
    )


def _surviving_baked_dates(rec, df):
    """The dates of the rows that survive lag + naomit (the LAST N rows)."""
    prepped = rec.prep(df)
    baked = prepped.bake(df)
    return list(baked["date"])


@pytest.mark.parametrize(
    "model_factory",
    [
        pytest.param(lambda: linear_reg(), id="linear_reg_sklearn"),
        pytest.param(
            lambda: gen_additive_mod(),
            id="gen_additive_mod_pygam",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("pygam") is None,
                reason='pygam is not installed. Install with: pip install "py-tidymodels[gam]"',
            ),
        ),
        pytest.param(lambda: boost_tree(trees=5), id="boost_tree_gbm"),
        # Theme-R recurrence siblings (same leading-slice pattern):
        pytest.param(lambda: glm(), id="glm_statsmodels"),
        pytest.param(lambda: huber_reg(), id="huber_reg_sklearn"),
        pytest.param(lambda: bayesian_ridge(), id="bayesian_ridge_sklearn"),
        pytest.param(lambda: robust_reg(), id="robust_reg_statsmodels"),
    ],
)
def test_output_dates_match_surviving_baked_dates(model_factory):
    """Output train dates must equal the surviving baked dates (last N), not leading N.

    Fail-before / pass-after: with the old leading slice the output dates would be
    2020-01-01..27; the surviving baked dates are 2020-01-04..30. This asserts the
    latter.
    """
    df = _make_lagged_data(30)

    rec = recipe("y ~ x", df).step_lag(["x"], [1, 2, 3]).step_naomit()
    expected_dates = _surviving_baked_dates(rec, df)

    # Sanity: lag(3) + naomit drops the first 3 rows, leaving the last 27.
    assert len(expected_dates) == 27
    assert expected_dates[0] == pd.Timestamp("2020-01-04")
    assert expected_dates[-1] == pd.Timestamp("2020-01-30")

    wf = workflow().add_recipe(rec).add_model(model_factory())
    fit = wf.fit(df)
    outputs, _, _ = fit.extract_outputs()

    assert "date" in outputs.columns, "date column should be present for TS data"

    train_outputs = outputs[outputs["split"] == "train"].reset_index(drop=True)
    assert len(train_outputs) == len(expected_dates)

    actual_dates = [pd.Timestamp(d) for d in train_outputs["date"].tolist()]

    # The leading-slice bug would have produced 2020-01-01..27 here.
    assert actual_dates == expected_dates, (
        "Output train dates must be the TAIL of the original dates "
        "(surviving baked rows), not the leading prefix"
    )

    # Guard against the specific regression: first/last must be the tail bounds.
    assert train_outputs["date"].iloc[0] == pd.Timestamp("2020-01-04")
    assert train_outputs["date"].iloc[-1] == pd.Timestamp("2020-01-30")
    # And must NOT be the (wrong) leading prefix.
    assert train_outputs["date"].iloc[0] != pd.Timestamp("2020-01-01")
