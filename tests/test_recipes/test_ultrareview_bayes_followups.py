"""Regression tests for the 2026-10-24 Bayesian ultra-review follow-up fixes."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


def _frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "pos": rng.uniform(1.0, 5.0, 60),
            "mixed": rng.normal(0.0, 1.0, 60),
            "y": rng.normal(size=60),
        }
    )


class TestBoxCoxWarnsOnSkippedColumns:
    def test_non_positive_column_is_reported(self):
        df = _frame()
        rec = recipe(df, "y ~ pos + mixed").step_boxcox(["pos", "mixed"])
        with pytest.warns(UserWarning, match="mixed"):
            prepped = rec.prep(df)
        baked = prepped.bake(df)
        assert "pos_boxcox" in baked.columns
        assert "mixed_boxcox" not in baked.columns

    def test_all_positive_columns_do_not_warn(self):
        df = _frame()
        rec = recipe(df, "y ~ pos").step_boxcox(["pos"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            rec.prep(df)


class TestStepCutBreaksValidation:
    def test_list_breaks_raise_a_clear_error(self):
        df = _frame()
        rec = recipe(df, "y ~ pos").step_cut(["pos"], breaks=[0.0, 2.0, 6.0])
        with pytest.raises(TypeError, match="dict mapping column name"):
            rec.prep(df)

    def test_column_without_breaks_warns(self):
        df = _frame()
        rec = recipe(df, "y ~ pos + mixed").step_cut(
            ["pos", "mixed"], breaks={"pos": [0.0, 2.0, 6.0]}
        )
        with pytest.warns(UserWarning, match="mixed"):
            rec.prep(df)

    def test_dict_breaks_still_bin_the_column(self):
        df = _frame()
        rec = recipe(df, "y ~ pos").step_cut(["pos"], breaks={"pos": [0.0, 2.0, 6.0]})
        baked = rec.prep(df).bake(df)
        assert set(baked["pos"].astype(str).unique()) <= {"bin_1", "bin_2"}
