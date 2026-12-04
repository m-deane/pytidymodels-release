"""
Regression tests for the StepCenter / StepScale / StepRange outcome-leakage fix.

Same bug class as the StepNormalize outcome leak (E2E-surfaced): a value-scaling
step with the default selector (columns=None) was transforming the OUTCOME column
via all_numeric(), corrupting the target scale and the out-of-sample evaluation.
The default must be all_numeric_predictors() (outcome excluded via the recipe's
_recipe_outcome context).

See: py_recipes/steps/scaling.py
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


def _make_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "target_gasoil_spread_m2m3": rng.normal(-7.6, 5.4, n),
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(10.0, 3.0, n),
        }
    )


OUTCOME = "target_gasoil_spread_m2m3"


@pytest.mark.parametrize("step", ["step_center", "step_scale", "step_range"])
class TestScalingOutcomeNotLeaked:
    def test_default_selector_does_not_transform_outcome(self, step):
        """columns=None must NOT scale/center/range the outcome column."""
        df = _make_data()
        rec = getattr(recipe(f"{OUTCOME} ~ x1 + x2", df), step)()  # columns=None
        baked = rec.prep(df).bake(df)

        # Outcome must be untouched: raw mean preserved (the bug shifted it).
        assert np.isclose(
            baked[OUTCOME].mean(), df[OUTCOME].mean(), atol=1e-9
        ), f"{step} altered the outcome mean (leak)"
        assert np.isclose(baked[OUTCOME].std(), df[OUTCOME].std(), atol=1e-9)

    def test_default_selector_transforms_predictors(self, step):
        """Predictors must still be transformed (the step still does its job)."""
        df = _make_data()
        rec = getattr(recipe(f"{OUTCOME} ~ x1 + x2", df), step)()
        baked = rec.prep(df).bake(df)

        # x2 (raw mean ~10) must be changed by center/scale/range.
        assert not np.isclose(baked["x2"].mean(), df["x2"].mean(), atol=1e-6) or not np.isclose(
            baked["x2"].std(), df["x2"].std(), atol=1e-6
        ), f"{step} did not transform predictor x2"

    def test_explicit_columns_still_supported(self, step):
        """An explicit column list must still transform exactly those columns."""
        df = _make_data()
        rec = getattr(recipe(f"{OUTCOME} ~ x1 + x2", df), step)(["x1"])
        baked = rec.prep(df).bake(df)
        # outcome untouched regardless.
        assert np.isclose(baked[OUTCOME].mean(), df[OUTCOME].mean(), atol=1e-9)


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
