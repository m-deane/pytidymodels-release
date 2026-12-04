"""'variance' entry in the filter-score registry (population variance, ddof=0)."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.filter_scores import (
    FILTER_SCORES,
    compute_filter_scores,
    score_filter,
)
from py_recipes.steps.predictor_retain import StepPredictorRetain


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    n = 80
    return pd.DataFrame(
        {
            "a": rng.normal(scale=1.0, size=n),
            "b": rng.normal(scale=3.0, size=n),
            "cat": rng.choice(["u", "v"], size=n),
            "w": rng.uniform(0.5, 2.0, size=n),
            "y": rng.normal(scale=10.0, size=n),
        }
    )


def test_registered_and_shape(data):
    assert "variance" in FILTER_SCORES
    assert FILTER_SCORES["variance"].direction == "maximize"
    out = score_filter("variance", data, "y", ["a", "b", "cat"])
    assert list(out.columns) == ["variable", "score", "direction"]
    assert list(out["variable"]) == ["a", "b", "cat"]
    assert set(out["direction"]) == {"maximize"}


def test_known_answer_population_variance(data):
    out = score_filter("variance", data, "y", ["a", "b"]).set_index("variable")["score"]
    assert out["a"] == pytest.approx(np.var(data["a"].to_numpy(), ddof=0))
    assert out["b"] == pytest.approx(np.var(data["b"].to_numpy(), ddof=0))


def test_outcome_and_non_numeric_ignored(data):
    out = score_filter("variance", data, "y").set_index("variable")["score"]
    assert "y" not in out.index
    assert np.isnan(out["cat"])


def test_case_weights(data):
    out = score_filter("variance", data, "y", ["a"], case_weights="w").set_index("variable")
    w = data["w"].to_numpy()
    a = data["a"].to_numpy()
    m = np.sum(w * a) / np.sum(w)
    assert out.loc["a", "score"] == pytest.approx(np.sum(w * (a - m) ** 2) / np.sum(w))
    assert "w" not in score_filter("variance", data, "y", case_weights="w")["variable"].tolist()


def test_through_compute_and_predictor_retain(data):
    table = compute_filter_scores(data, "y", ["variance"], columns=["a", "b"])
    assert table.loc["b", "variance"] > table.loc["a", "variance"]
    cutoff = float((table.loc["a", "variance"] + table.loc["b", "variance"]) / 2)
    step = StepPredictorRetain(expression=f"variance > {cutoff}", outcome="y").prep(
        data[["a", "b", "y"]]
    )
    baked = step.bake(data[["a", "b", "y"]])
    assert list(baked.columns) == ["b", "y"]
