"""Review fix #8: StepSelectGrouped must actually run built-in inner steps.

Before the fix, ``_fit_step`` called ``step.prep(X, y)``. Built-in recipe steps
have the signature ``prep(data, training=True)``, so the outcome Series landed
in ``training`` and ``if self.skip or not training`` raised ValueError. The
error was caught and turned into "keep every feature", so the grouped step was
a silent no-op for every built-in selector except StepSelectCorr.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.feature_selection_advanced import StepVip
from py_recipes.steps.grouped_selection import StepSelectGrouped, _fit_step
from py_recipes.steps.lasso_selection import StepSelectLasso

SIGNALS = ["x0", "x1", "x2"]
NOISE = ["x3", "x4", "x5", "x6", "x7"]


@pytest.fixture
def panel():
    """3 groups x 120 rows; y depends on x0, x1, x2 only; x3..x7 are pure noise."""
    rng = np.random.default_rng(0)
    frames = []
    for g in "ABC":
        n = 120
        X = rng.standard_normal((n, 8))
        y = 3 * X[:, 0] + 2 * X[:, 1] - 2 * X[:, 2] + 0.5 * rng.standard_normal(n)
        d = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
        d["g"] = g
        d["y"] = y
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _kept(df):
    return sorted(c for c in df.columns if c.startswith("x"))


def test_recipe_lasso_global_and_local_drop_noise(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no silent fallback warning
        prepped = (
            recipe("y ~ .", panel)
            .step_select_grouped(
                "y",
                "g",
                StepSelectLasso(outcome="y", cv=3),
                local_step=StepSelectLasso(outcome="y", cv=3, threshold=0.1),
            )
            .prep(panel)
        )
    out = prepped.bake(panel)
    assert _kept(out) == SIGNALS
    assert "g" in out.columns and "y" in out.columns
    step = [s for s in prepped.prepared_steps if isinstance(s, StepSelectGrouped)][0]
    assert sorted(step._global_selected) == SIGNALS
    for g in "ABC":
        assert sorted(step._group_selections[g]) == SIGNALS


def test_global_matches_plain_inner_step(panel):
    """The grouped global phase selects what the inner step selects on pooled data."""
    plain = StepSelectLasso(outcome="y", cv=3).prep(panel.drop(columns="g"))
    step = StepSelectGrouped("y", "g", StepSelectLasso(outcome="y", cv=3), pool_mode="pooled_only")
    step.prep(panel)
    assert sorted(step._selected_features) == sorted(plain._selected_features) == SIGNALS


def test_prepared_dataclass_step_selection_is_read(panel):
    """PreparedStepVip exposes ``selected_features`` (no underscore)."""
    step = StepSelectGrouped("y", "g", StepVip(outcome="y", num_comp=3), pool_mode="pooled_only")
    step.prep(panel)
    assert sorted(step._selected_features) == SIGNALS


def test_inner_step_error_is_raised_not_swallowed(panel):
    class Broken:
        outcome = "y"

        def prep(self, data, training=True):
            raise ValueError("inner boom")

    step = StepSelectGrouped("y", "g", Broken(), pool_mode="pooled_only")
    with pytest.raises(RuntimeError, match="inner boom") as info:
        step.prep(panel)
    assert isinstance(info.value.__cause__, ValueError)


def test_local_step_error_names_group(panel):
    class BrokenLocal:
        def prep(self, data, training=True):
            raise ValueError("local boom")

    step = StepSelectGrouped("y", "g", StepSelectLasso(outcome="y", cv=3), local_step=BrokenLocal())
    with pytest.raises(RuntimeError, match=r"group 'A'.*local boom"):
        step.prep(panel)


def test_fit_step_calling_conventions(panel):
    seen = {}

    class TwoArg:
        def prep(self, X, y):
            seen["two"] = (type(X).__name__, type(y).__name__)
            self._selected_features = ["x0"]
            return self

    class OneArg:
        def prep(self, data):
            seen["one"] = type(data).__name__
            self._selected_features = ["x1"]

    class RecipeStyle:
        def prep(self, data, training=True):
            seen["recipe"] = training
            self._selected_features = ["x2"]
            return self

    X = panel.drop(columns="g")
    _fit_step(TwoArg(), X, X["y"])
    _fit_step(OneArg(), X, X["y"])
    _fit_step(RecipeStyle(), X, X["y"])
    assert seen == {"two": ("DataFrame", "Series"), "one": "DataFrame", "recipe": True}
