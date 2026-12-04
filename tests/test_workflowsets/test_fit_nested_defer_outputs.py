"""WorkflowSet.fit_nested(defer_outputs=True) gives the same results after evaluate().

With the flag, the train-only ``extract_outputs()`` at fit time is skipped;
``evaluate()`` extracts from the evaluated fit as before. A workflow whose
evaluation fails gets its train-only outputs then, so results match the
default path either way.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet


def _data(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for g in ("A", "B", "C"):
        n = 60
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = 1.5 * x1 - 0.5 * x2 + rng.normal(scale=0.2, size=n)
        frames.append(pd.DataFrame({"g": g, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(frames, ignore_index=True)


def _set() -> WorkflowSet:
    return WorkflowSet.from_cross(preproc=["y ~ x1", "y ~ x1 + x2"], models=[linear_reg()])


def _split(data):
    train = data.groupby("g", group_keys=False).head(45)
    test = data.drop(train.index)
    return train, test


def _assert_same_results(a, b):
    assert [r["wflow_id"] for r in a.results] == [r["wflow_id"] for r in b.results]
    for ra, rb in zip(a.results, b.results):
        for key in ("outputs", "coefs", "stats"):
            pd.testing.assert_frame_equal(
                ra[key].reset_index(drop=True), rb[key].reset_index(drop=True), check_exact=True
            )
        assert "outputs_deferred" not in rb


def test_deferred_then_evaluated_matches_default():
    train, test = _split(_data())
    default = _set().fit_nested(train, group_col="g").evaluate(test)
    deferred = _set().fit_nested(train, group_col="g", defer_outputs=True)
    assert all(r["outputs"] is None and r["outputs_deferred"] for r in deferred.results)
    deferred = deferred.evaluate(test)
    _assert_same_results(default, deferred)


def test_failed_evaluation_still_gets_train_outputs():
    train, _ = _split(_data())
    broken_test = pd.DataFrame({"g": ["A"], "y": [1.0]})  # no predictor columns
    with pytest.warns(UserWarning, match="evaluate\\(\\) failed"):
        default = _set().fit_nested(train, group_col="g").evaluate(broken_test)
    with pytest.warns(UserWarning, match="evaluate\\(\\) failed"):
        deferred = _set().fit_nested(train, group_col="g", defer_outputs=True).evaluate(broken_test)
    _assert_same_results(default, deferred)
    assert all("evaluate_error" in r for r in deferred.results)


def test_default_is_unchanged():
    train, _ = _split(_data())
    results = _set().fit_nested(train, group_col="g")
    assert all(r["outputs"] is not None and "outputs_deferred" not in r for r in results.results)
