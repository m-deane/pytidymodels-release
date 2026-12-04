"""Regression test for R-1 (ultra review 2026-06-10) — fit() vs fit_nested() parity.

Before the fix, an identical workflow with ``step_pls(...)`` fit on PLS1/PLS2
under ``wf.fit()`` but on raw x1/x2/x3 under ``wf.fit_nested()`` — silently,
zero warnings — because nested per-group prep stripped the outcome and StepPls
no-opped without it.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow


@pytest.fixture
def grouped_df():
    rng = np.random.default_rng(7)
    frames = []
    for grp in ["a", "b"]:
        n = 40
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        x3 = rng.normal(size=n)
        y = 2 * x1 - x2 + 0.5 * x3 + rng.normal(scale=0.1, size=n)
        frames.append(pd.DataFrame({"group": grp, "y": y, "x1": x1, "x2": x2, "x3": x3}))
    return pd.concat(frames, ignore_index=True)


def _coef_variables(fit_obj):
    _, coefficients, _ = fit_obj.extract_outputs()
    return set(coefficients["variable"].astype(str))


def test_fit_and_fit_nested_both_use_pls_components(grouped_df):
    rec = recipe("y ~ x1 + x2 + x3", grouped_df.drop(columns=["group"])).step_pls(
        columns=["x1", "x2", "x3"], outcome="y", num_comp=2
    )
    wf = workflow().add_recipe(rec).add_model(linear_reg())

    fit_plain = wf.fit(grouped_df.drop(columns=["group"]))
    vars_plain = _coef_variables(fit_plain)
    assert any(
        "PLS" in v for v in vars_plain
    ), f"wf.fit() did not fit on PLS components: {vars_plain}"

    fit_nested = wf.fit_nested(grouped_df, group_col="group", min_group_size=5)
    vars_nested = _coef_variables(fit_nested)
    assert any(
        "PLS" in v for v in vars_nested
    ), f"wf.fit_nested() did not fit on PLS components (R-1 regression): {vars_nested}"
    # No raw predictors should appear in either model
    for raw in ("x1", "x2", "x3"):
        assert raw not in vars_plain
        assert raw not in vars_nested
