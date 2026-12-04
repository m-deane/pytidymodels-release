"""Nested per-group evaluate with a group_by lag must keep the test rows.

Regression: the per-group evaluate() path concatenated the raw training history
(which still carries the nested group column) with test rows whose group column
had been stripped. The lag step then grouped the test rows under a NaN key,
step_naomit removed all of them, and evaluation failed with "0 samples".
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import initial_time_split
from py_workflows import workflow


def _panel():
    rng = np.random.default_rng(42)
    frames = []
    for g, base in [("A", 5.0), ("B", 20.0)]:
        dates = pd.date_range("2021-01-03", periods=100, freq="W")
        a = rng.normal(size=100)
        b = rng.normal(size=100)
        y = base + 2 * a - b + rng.normal(scale=0.3, size=100)
        frames.append(pd.DataFrame({"date": dates, "grp": g, "a": a, "b": b, "y": y}))
    return pd.concat(frames).sort_values(["date", "grp"]).reset_index(drop=True)


@pytest.mark.parametrize("per_group_prep", [True, False])
def test_group_by_lag_nested_evaluate_keeps_test_rows(per_group_prep):
    split = initial_time_split(_panel(), prop=0.8)
    train, test = split.training(), split.testing()
    rec = recipe(train, "y ~ a + b").step_lag(["a"], lags=[1, 2], group_by="grp").step_naomit()
    wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))

    nested = wf.fit_nested(train, group_col="grp", per_group_prep=per_group_prep, min_group_size=5)
    outputs, _, _ = nested.evaluate(test).extract_outputs()

    assert (outputs["split"] == "test").sum() == len(test)
