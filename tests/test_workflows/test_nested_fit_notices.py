"""``NestedWorkflowFit.notices`` names every group a nested fit leaves out or pools.

Warnings alone are lost when the fit runs in a loky worker or another thread
captures them, and a group with no training rows never reached a warning at
all. The notices are the same text, kept on the result as data.
"""

import warnings

import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import Workflow
from py_workflowsets import WorkflowSet


def _panel(sizes) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for group, n in sizes.items():
        x = rng.normal(0, 1, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                    "group": group,
                    "x1": x,
                    "y": 3.0 * x + rng.normal(0, 0.1, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _wf() -> Workflow:
    return Workflow().add_recipe(Recipe("y ~ x1").step_normalize(["x1"])).add_model(linear_reg())


def test_skipped_group_is_recorded():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = _wf().fit_nested(_panel({"BIG": 80, "SMALL": 10}), group_col="group")
    assert [(n["kind"], n["group"]) for n in nested.notices] == [("skipped_undersized", "SMALL")]
    assert "Skipping this group" in nested.notices[0]["message"]


def test_pooled_fallback_group_is_recorded():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nested = _wf().fit_nested(
            _panel({"BIG": 80, "SMALL": 10}), group_col="group", allow_pooled_fallback=True
        )
    assert "SMALL" in nested.group_fits
    notice = nested.notices[0]
    assert (notice["kind"], notice["group"]) == ("pooled_fallback", "SMALL")
    assert notice["message"] in [str(w.message) for w in caught]


def test_notices_survive_loky_workers():
    wfset = WorkflowSet.from_workflows([_wf(), _wf()])
    results = wfset.fit_nested(_panel({"BIG": 80, "SMALL": 10}), group_col="group", n_jobs=2)
    for result in results.results:
        assert [n["group"] for n in result["nested_fit"].notices] == ["SMALL"]


def test_test_group_with_no_training_rows_is_recorded_once():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = _wf().fit_nested(_panel({"A": 60, "B": 60}), group_col="group")
    test = _panel({"A": 5, "LATE": 7})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nested = nested.evaluate(test)
    late = [n for n in nested.notices if n["group"] == "LATE"]
    assert len(late) == 1 and late[0]["kind"] == "no_training_rows"
    assert "7 test rows" in late[0]["message"]
    assert any("LATE" in str(w.message) for w in caught)
    nested.evaluate(test)
    assert len([n for n in nested.notices if n["group"] == "LATE"]) == 1


def test_skipped_group_in_test_data_is_not_noted_twice():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = _wf().fit_nested(_panel({"BIG": 80, "SMALL": 10}), group_col="group")
        nested.evaluate(_panel({"BIG": 5, "SMALL": 5}))
    assert [n["group"] for n in nested.notices] == ["SMALL"]
