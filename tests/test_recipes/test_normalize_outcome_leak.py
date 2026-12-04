"""
Regression tests for StepNormalize outcome-leakage fix.

Confirmed dashboard E2E finding: step_normalize with the default selector
(columns=None, which the dashboard executor produces for the
"all_numeric_predictors" selector string) was standardizing the OUTCOME column,
leaking the target and corrupting the out-of-sample evaluation.

The default selector must be all_numeric_predictors() (which excludes the
outcome via the recipe's _recipe_outcome context), NOT all_numeric().

See: py_recipes/steps/normalize.py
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
            # Non-conventional outcome name (not in {'y','target','outcome'}),
            # mirroring the E2E fixture (target_gasoil_spread_m2m3).
            "target_gasoil_spread_m2m3": rng.normal(-7.6, 5.4, n),
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(10.0, 3.0, n),
        }
    )


class TestNormalizeOutcomeNotLeaked:
    def test_default_selector_does_not_normalize_outcome(self):
        """columns=None must NOT standardize the outcome column."""
        df = _make_data()
        outcome = "target_gasoil_spread_m2m3"

        rec = recipe(f"{outcome} ~ x1 + x2", df).step_normalize()  # columns=None
        baked = rec.prep(df).bake(df)

        # Outcome must be untouched: raw mean/std preserved.
        assert np.isclose(baked[outcome].mean(), df[outcome].mean(), atol=1e-9)
        assert np.isclose(baked[outcome].std(), df[outcome].std(), atol=1e-9)
        # And explicitly NOT z-scored (the bug produced mean~0, std~1).
        assert abs(baked[outcome].mean()) > 1.0  # raw mean is ~ -7.6

    def test_default_selector_normalizes_predictors(self):
        """Predictors must still be standardized (mean~0, std~1)."""
        df = _make_data()
        outcome = "target_gasoil_spread_m2m3"

        rec = recipe(f"{outcome} ~ x1 + x2", df).step_normalize()
        baked = rec.prep(df).bake(df)

        for col in ("x1", "x2"):
            assert abs(baked[col].mean()) < 1e-6
            assert abs(baked[col].std(ddof=0) - 1.0) < 1e-6

    def test_explicit_columns_still_supported(self):
        """An explicit column list must still scale exactly those columns."""
        df = _make_data()
        outcome = "target_gasoil_spread_m2m3"

        rec = recipe(f"{outcome} ~ x1 + x2", df).step_normalize(["x1"])
        baked = rec.prep(df).bake(df)

        # x1 normalized, x2 untouched, outcome untouched.
        assert abs(baked["x1"].mean()) < 1e-6
        assert np.isclose(baked["x2"].mean(), df["x2"].mean(), atol=1e-9)
        assert np.isclose(baked[outcome].mean(), df[outcome].mean(), atol=1e-9)

    def test_zero_numeric_predictors_does_not_normalize_outcome(self):
        """
        Regression test: a scale_sensitive predictor set that resolves to ZERO
        numeric columns (e.g. only categorical predictors) must NOT trigger the
        univariate auto-detection fallback for step_normalize. That fallback
        exists so lag/rolling steps can derive autoregressive features from a
        bare outcome series -- but step_normalize overwrites in place, so
        letting it fire silently z-scores the outcome (mean->0, std->1),
        corrupting out-of-sample predictions back on the raw scale.

        Confirmed via get_default_recipe('linear_reg', ...): a categorical-only
        predictor set (all_numeric_predictors() -> []) previously fell back to
        all_numeric() (-> [outcome]) inside resolve_step_columns(), so
        step_normalize(all_numeric_predictors()) standardized the outcome with
        zero warnings.
        """
        rng = np.random.default_rng(2)
        n = 60
        df = pd.DataFrame(
            {
                "y": rng.normal(500.0, 80.0, n),
                "cat1": rng.choice(["a", "b", "c"], n),
            }
        )

        rec = recipe("y ~ cat1", df).step_normalize()  # columns=None
        baked = rec.prep(df).bake(df)

        # Outcome must be untouched: raw mean/std preserved, not z-scored.
        assert np.isclose(baked["y"].mean(), df["y"].mean(), atol=1e-9)
        assert np.isclose(baked["y"].std(), df["y"].std(), atol=1e-9)
        assert abs(baked["y"].mean()) > 1.0  # raw mean is ~500, not ~0

    def test_zero_numeric_predictors_via_default_recipe_end_to_end(self):
        """
        End-to-end regression test at the reported call site: get_default_recipe
        for a scale_sensitive model (linear_reg) with only a categorical
        predictor must yield predictions on the outcome's real scale, not a
        standardized (mean~0, std~1) scale.
        """
        from py_parsnip import linear_reg
        from py_workflows import Workflow
        from py_workflows.default_recipes import get_default_recipe

        rng = np.random.default_rng(0)
        n = 60
        df = pd.DataFrame(
            {
                "y": rng.normal(500.0, 80.0, n),
                "cat1": rng.choice(["a", "b", "c"], n),
            }
        )

        rec = get_default_recipe("linear_reg", df, "y ~ cat1")
        wf_fit = Workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
        preds = wf_fit.predict(df)

        # Predictions must land near the outcome's real range, not near [0, 1]
        # (the telltale sign of a standardized outcome leaking through).
        assert preds[".pred"].min() > 100.0
        assert preds[".pred"].max() < 900.0

    def test_no_formula_excludes_conventional_outcome_names(self):
        """
        Without a formula the selector cannot know the true outcome and falls
        back to excluding the conventional names. It must therefore leave a
        column literally named 'target' untouched (and warn the user).
        """
        rng = np.random.default_rng(1)
        df = pd.DataFrame(
            {
                "target": rng.normal(-7.6, 5.4, 50),
                "x1": rng.normal(0.0, 1.0, 50),
            }
        )
        rec = recipe().step_normalize()  # no formula -> no _recipe_outcome
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # all_numeric_predictors leakage warning
            baked = rec.prep(df).bake(df)

        # 'target' is in the conventional exclusion set -> not normalized.
        assert np.isclose(baked["target"].mean(), df["target"].mean(), atol=1e-9)
        # x1 is normalized.
        assert abs(baked["x1"].mean()) < 1e-6


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
