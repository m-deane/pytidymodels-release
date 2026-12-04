"""augment() on results that cover several groups.

A stacked nested ``optimize_inputs`` result and an ``optimize_shared`` result both
report a NaN top-line ``predicted``. ``augment()`` must still return the candidate
table and mark the recommendation.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_inputs, optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

DECISION = {"spend": (0.0, 5.0)}
BASELINE = {"spend": 0.0, "p": 0.0}


@pytest.fixture(scope="module")
def nested_fit():
    rng = np.random.default_rng(0)
    frames = []
    for store, slope in (("A", 2.0), ("B", 1.0)):
        spend = np.linspace(0.0, 5.0, 40)
        p = rng.normal(size=40)
        frames.append(
            pd.DataFrame({"store": store, "y": slope * spend + 0.5 * p, "spend": spend, "p": p})
        )
    data = pd.concat(frames, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            workflow()
            .add_formula("y ~ spend + p")
            .add_model(linear_reg())
            .fit_nested(data, group_col="store", min_group_size=30)
        )


@pytest.mark.parametrize("method", ["auto", "differential_evolution"])
def test_stacked_nested_augment_marks_one_best_row_per_group(nested_fit, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = optimize_inputs(
            nested_fit, BASELINE, DECISION, method=method, seed=1, max_evals=20
        )
    assert np.isnan(result.predicted)

    frame = result.augment()

    assert list(frame.columns)[:2] == ["group", ".eval"]
    assert len(frame) == len(result.history)
    assert frame[".best"].dtype == bool
    assert frame.groupby("group")[".best"].sum().to_dict() == {"A": 1, "B": 1}
    by_group = result.by_group.set_index("group")
    for group, row in frame[frame[".best"]].set_index("group").iterrows():
        assert row["spend"] == pytest.approx(result.best_inputs[group]["spend"])
        assert row[".pred"] == pytest.approx(by_group.loc[group, "predicted"])


@pytest.mark.parametrize("method", ["auto", "differential_evolution"])
def test_shared_budget_augment_marks_the_recommended_assignment(nested_fit, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = optimize_shared(
            nested_fit,
            BASELINE,
            DECISION,
            [{"coef": {"spend": 1.0}, "ub": 5.0}],
            method=method,
            seed=1,
            max_evals=20,
        )
    assert np.isnan(result.predicted)

    frame = result.augment()

    assert len(frame) == len(result.history)
    assert int(frame[".best"].sum()) == 1
    best = frame[frame[".best"]].iloc[0]
    for column in [name for name in frame.columns if name.startswith("spend[")]:
        group = column.split(":", 1)[1].rstrip("]")
        assert best[column] == pytest.approx(result.best_inputs[group]["spend"], abs=1e-6)
