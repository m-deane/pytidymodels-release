"""
Regression test for the StepSafeV2 / StepSafe categorical label-encoding leak.

Before the fix, ``_transform_categorical_variable`` called ``pd.factorize(X_col)``
inside bake(), which assigns integer codes by first-appearance order in *the data
it receives*. The same category could therefore get a different code at predict
time than during prep(), silently corrupting the interaction features on OOS data.

The fix derives a stable code map from the frozen training levels stored in
``var['levels']`` via ``_safe_label_encode``.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.feature_extraction import _safe_label_encode


class TestSafeLabelEncode:
    def test_codes_follow_training_level_order_not_input_order(self):
        """A category gets the same code regardless of its order in the input."""
        var = {"levels": ["a", "b", "c"]}
        train_like = pd.Series(["a", "b", "c", "a"])
        # Test batch where 'c' appears first — pd.factorize would code it 0 here.
        test_like = pd.Series(["c", "b", "a"])

        train_codes = _safe_label_encode(train_like, var)
        test_codes = _safe_label_encode(test_like, var)

        # 'a' -> 0, 'b' -> 1, 'c' -> 2 in BOTH, anchored to var['levels'].
        assert list(train_codes) == [0, 1, 2, 0]
        assert list(test_codes) == [2, 1, 0]

    def test_differs_from_naive_factorize_on_reordered_input(self):
        """Pin the bug: naive factorize would disagree across batches; the fix won't."""
        var = {"levels": ["a", "b", "c"]}
        reordered = pd.Series(["c", "b", "a"])
        naive = pd.factorize(reordered)[0]  # [0, 1, 2] — 'c' wrongly coded 0
        fixed = _safe_label_encode(reordered, var)
        assert list(naive) != list(fixed)
        assert list(fixed) == [2, 1, 0]

    def test_unknown_category_maps_to_minus_one(self):
        var = {"levels": ["a", "b"]}
        codes = _safe_label_encode(pd.Series(["a", "z", "b"]), var)
        assert list(codes) == [0, -1, 1]

    def test_falls_back_to_factorize_without_levels(self):
        """When no training levels were stored, degrade to factorize (no crash)."""
        codes = _safe_label_encode(pd.Series(["a", "b", "a"]), {})
        assert list(codes) == [0, 1, 0]

    def test_returns_ndarray(self):
        out = _safe_label_encode(pd.Series(["a", "b"]), {"levels": ["a", "b"]})
        assert isinstance(out, np.ndarray)


class TestSafeV2EndToEndConsistency:
    def test_bake_encoding_stable_across_row_order(self):
        """End-to-end: prep then bake on a row-reordered copy must give identical
        SAFE features for the same rows (no order-dependent label codes)."""
        pytest.importorskip("ruptures")
        from py_recipes.recipe import recipe
        from sklearn.ensemble import GradientBoostingRegressor

        rng = np.random.default_rng(0)
        n = 60
        cats = np.array(["x", "y", "z"])
        cat_col = cats[rng.integers(0, 3, n)]
        num = rng.standard_normal(n)
        y = num + (cat_col == "z") * 2.0 + rng.standard_normal(n) * 0.1
        df = pd.DataFrame({"cat": cat_col, "num": num, "y": y})

        surrogate = GradientBoostingRegressor(n_estimators=20, random_state=0)
        rec = recipe(df, "y ~ .").step_safe(
            surrogate_model=surrogate, outcome="y", feature_type="both"
        )
        prepared = rec.prep(df)

        baked = prepared.bake(df)
        # Reverse row order, bake, then restore order — features must match exactly.
        shuffled = df.iloc[::-1].reset_index(drop=True)
        baked_shuffled = prepared.bake(shuffled).iloc[::-1].reset_index(drop=True)

        common = [c for c in baked.columns if c in baked_shuffled.columns]
        assert len(common) == len(baked.columns), "bake produced different columns by row order"
        for c in common:
            if pd.api.types.is_numeric_dtype(baked[c]):
                np.testing.assert_allclose(
                    baked[c].to_numpy(),
                    baked_shuffled[c].to_numpy(),
                    err_msg=f"column {c} depends on row order (label-encoding leak)",
                )
