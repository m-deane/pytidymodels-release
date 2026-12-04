"""Gaps found while extending textbook chapter 47 (supervised filter steps)."""

import inspect

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


def _regression_frame(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
    y = 2.0 * X["x0"] - 1.0 * X["x1"] + 0.5 * X["x2"] + rng.normal(scale=0.5, size=n)
    return X.assign(y=y)


@pytest.mark.parametrize("method", ["step_filter_rf_importance", "step_filter_mutual_info"])
def test_recipe_method_accepts_random_state(method):
    """The Recipe methods dropped random_state, so scores changed run to run."""
    assert (
        "random_state"
        in inspect.signature(getattr(recipe(_regression_frame(), "y ~ ."), method)).parameters
    )


@pytest.mark.parametrize("method", ["step_filter_rf_importance", "step_filter_mutual_info"])
def test_recipe_method_random_state_makes_scores_repeatable(method):
    data = _regression_frame()
    scores = []
    for _ in range(2):
        rec = getattr(recipe(data, "y ~ ."), method)(outcome="y", top_n=3, random_state=11).prep(
            data
        )
        scores.append(rec.prepared_steps[-1].scores_)
    pd.testing.assert_frame_equal(scores[0], scores[1])


def _string_frame(seed=0, n=400):
    rng = np.random.default_rng(seed)
    signal = rng.choice(["low", "high"], size=n)
    noise = rng.choice(["a", "b", "c"], size=n)
    flip = rng.random(n) < 0.1
    y = np.where((signal == "high") ^ flip, "spike", "calm")
    return pd.DataFrame(
        {
            "signal": pd.array(signal, dtype="string"),
            "noise": pd.array(noise, dtype="string"),
            "y": pd.array(y, dtype="string"),
        }
    )


def test_chisq_scores_string_dtype_columns_as_categorical():
    """pandas string dtype was treated as numeric: every chi-square score came out 0.0."""
    from py_recipes.steps.filter_supervised import StepFilterChisq

    data = _string_frame()
    scores = StepFilterChisq(outcome="y", top_n=1).prep(data).scores_.set_index("variable")["score"]
    assert scores["signal"] > scores["noise"]
    assert scores["signal"] > 0


def test_roc_auc_handles_string_dtype_outcome():
    """A string-dtype outcome was treated as numeric and every column scored 0.5."""
    from py_recipes.steps.filter_supervised import StepFilterRocAuc

    rng = np.random.default_rng(3)
    n = 400
    x_good = rng.normal(size=n)
    y = np.where(x_good + rng.normal(scale=0.5, size=n) > 0, "spike", "calm")
    data = pd.DataFrame(
        {"x_good": x_good, "x_noise": rng.normal(size=n), "y": pd.array(y, dtype="string")}
    )
    scores = (
        StepFilterRocAuc(outcome="y", top_n=1).prep(data).scores_.set_index("variable")["score"]
    )
    assert scores["x_good"] > 0.75
    assert scores["x_good"] > scores["x_noise"]
