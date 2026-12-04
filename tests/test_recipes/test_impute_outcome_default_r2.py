"""Regression tests for R-2 (ultra review 2026-06-10).

All classic impute steps (mean/median/mode/knn/linear/roll/bag) defaulted to
imputing EVERY column with missing values — including the OUTCOME — violating
the default-selector policy. Imputed targets were then scored as real
observations on test folds (silent wrong metrics).

Fix: omitted ``columns`` now routes through
``py_recipes.selectors.resolve_step_columns`` (numeric predictors, outcome
excluded, univariate fallback) intersected with has-NaN — mirroring
``impute_mice.py``. Explicit selections (named columns, ``all_numeric()``)
keep working, including explicitly naming the outcome.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selectors import all_numeric


@pytest.fixture
def df_with_nan_outcome():
    """Multivariate frame: NaN in both the outcome and a predictor."""
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, np.nan, 4.0, 5.0],
            "x1": [10.0, np.nan, 30.0, 40.0, 50.0],
            "x2": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


@pytest.fixture
def df_with_nan_categorical():
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, np.nan, 4.0, 5.0],
            "x1": [10.0, np.nan, 30.0, 40.0, 50.0],
            "cat": ["a", "b", None, "a", "a"],
        }
    )


class TestDefaultExcludesOutcome:
    """Omitted columns must NOT impute the outcome (multivariate case)."""

    @pytest.mark.parametrize(
        "step_name",
        [
            "step_impute_mean",
            "step_impute_median",
            "step_impute_mode",
            "step_impute_knn",
            "step_impute_linear",
            "step_impute_roll",
        ],
    )
    def test_outcome_nan_preserved_predictor_imputed(self, df_with_nan_outcome, step_name):
        rec = recipe("y ~ x1 + x2", df_with_nan_outcome)
        rec = getattr(rec, step_name)()
        baked = rec.prep(df_with_nan_outcome).bake(df_with_nan_outcome)

        # Outcome NaN must survive — fabricated actuals were the R-2 bug
        assert (
            baked["y"].isna().sum() == 1
        ), f"{step_name}: outcome 'y' was imputed by default — R-2 regression"
        # Predictor NaN must be imputed
        assert not baked["x1"].isna().any(), f"{step_name}: predictor 'x1' not imputed"

    def test_bag_outcome_nan_preserved(self, df_with_nan_outcome):
        rec = recipe("y ~ x1 + x2", df_with_nan_outcome).step_impute_bag(trees=5, seed_val=42)
        baked = rec.prep(df_with_nan_outcome).bake(df_with_nan_outcome)
        assert baked["y"].isna().sum() == 1, "step_impute_bag imputed the outcome by default"
        assert not baked["x1"].isna().any()

    def test_mode_still_imputes_categorical_predictors(self, df_with_nan_categorical):
        rec = recipe("y ~ x1 + cat", df_with_nan_categorical).step_impute_mode()
        baked = rec.prep(df_with_nan_categorical).bake(df_with_nan_categorical)
        assert not baked["cat"].isna().any(), "mode default no longer imputes categoricals"
        assert not baked["x1"].isna().any()
        assert baked["y"].isna().sum() == 1

    def test_knn_does_not_overwrite_outcome(self, df_with_nan_outcome):
        """KNN bake wrote back ALL numeric columns (incl. outcome) — must not."""
        rec = recipe("y ~ x1 + x2", df_with_nan_outcome).step_impute_knn()
        baked = rec.prep(df_with_nan_outcome).bake(df_with_nan_outcome)
        assert baked["y"].isna().sum() == 1
        # Observed outcome values untouched
        obs = df_with_nan_outcome["y"].notna()
        pd.testing.assert_series_equal(baked.loc[obs, "y"], df_with_nan_outcome.loc[obs, "y"])


class TestExplicitSelectionsHonored:
    def test_explicit_outcome_column_still_imputed(self, df_with_nan_outcome):
        rec = recipe("y ~ x1 + x2", df_with_nan_outcome).step_impute_mean(columns=["y"])
        baked = rec.prep(df_with_nan_outcome).bake(df_with_nan_outcome)
        assert not baked["y"].isna().any()
        expected = df_with_nan_outcome["y"].mean()
        assert baked["y"].iloc[2] == pytest.approx(expected)

    def test_explicit_all_numeric_includes_outcome(self, df_with_nan_outcome):
        rec = recipe("y ~ x1 + x2", df_with_nan_outcome).step_impute_median(columns=all_numeric())
        baked = rec.prep(df_with_nan_outcome).bake(df_with_nan_outcome)
        assert not baked["y"].isna().any()
        assert not baked["x1"].isna().any()

    def test_no_formula_recipe_unchanged(self):
        """Without a formula there is no outcome context — all numeric columns
        are imputed (modulo the hardcoded-name fallback, so avoid 'y'/'target')."""
        df = pd.DataFrame(
            {
                "a": [1.0, np.nan, 3.0, 4.0],
                "b": [np.nan, 2.0, 3.0, 4.0],
            }
        )
        rec = recipe().step_impute_mean()
        baked = rec.prep(df).bake(df)
        assert not baked.isna().any().any()


class TestBagDegenerateCase:
    def test_bag_raises_when_no_imputation_predictors_remain(self):
        """Every non-outcome column needs imputing -> loud error, not an
        opaque sklearn crash (and not a silent outcome leak)."""
        df = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0],
                "x1": [10.0, np.nan, 30.0, 40.0],
                "cat": ["a", None, "a", "b"],
            }
        )
        rec = recipe("y ~ x1 + cat", df).step_impute_bag(trees=3, seed_val=1)
        with pytest.raises(ValueError, match="no predictor columns left"):
            rec.prep(df)


class TestUnivariateFallback:
    def test_univariate_outcome_imputed_by_fallback(self):
        """No numeric predictors -> fallback to all_numeric() imputes the outcome."""
        df = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, 4.0],
                "cat": ["a", "b", "a", "b"],
            }
        )
        rec = recipe("y ~ cat", df).step_impute_mean()
        baked = rec.prep(df).bake(df)
        assert not baked["y"].isna().any()


class TestBakeTimeNaNInTrainCleanColumn:
    """Regression test: a column with ZERO NaN in the TRAINING frame is still
    a legitimate default-selector target. Pre-fix, ``_resolve_impute_columns``
    intersected the default candidate set with ``data[c].isna().any()`` at
    ``prep()`` time, so no fill statistic/model was ever computed for a
    training-clean column -- and every sibling ``Prepared*.bake()`` only ever
    loops over that frozen list. A NaN that only appears later (predict /
    forecast / serving data -- e.g. an external regressor with gaps only near
    the forecast horizon) then silently passed straight through ``bake()``
    completely untouched, with no warning and no error.
    """

    @pytest.fixture
    def train_clean_x2(self):
        """x1 has train-time NaN (drives the pre-fix candidate set); x2 does
        not -- it is the column the bug made permanently un-fillable."""
        return pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "x1": [10.0, np.nan, 30.0, 40.0, 50.0],
                "x2": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )

    @pytest.mark.parametrize(
        "step_name",
        [
            "step_impute_mean",
            "step_impute_median",
            "step_impute_mode",
            "step_impute_knn",
            "step_impute_linear",
            "step_impute_roll",
            "step_impute_locf",
        ],
    )
    def test_bake_time_nan_in_train_clean_column_is_imputed(self, train_clean_x2, step_name):
        rec = recipe("y ~ x1 + x2", train_clean_x2)
        rec = getattr(rec, step_name)()
        prepared = rec.prep(train_clean_x2)

        new_data = train_clean_x2.copy()
        new_data.loc[2, "x2"] = np.nan
        baked = prepared.bake(new_data)

        assert not baked["x2"].isna().any(), (
            f"{step_name}: bake-time NaN in a training-clean default-selector "
            f"column was left completely unimputed"
        )

    def test_mean_no_missing_columns_stay_byte_for_byte_unchanged(self):
        """Widening the default candidate set must not perturb a column that
        never has a NaN at either prep() or bake() time (no dtype upcast from
        a needless fillna/imputer round-trip)."""
        data = pd.DataFrame({"x1": [1, 2, 3, 4, 5], "x2": [10, 20, 30, 40, 50]})
        rec = recipe().step_impute_mean()
        baked = rec.prep(data).bake(data)
        pd.testing.assert_frame_equal(baked, data)

    def test_knn_no_missing_columns_stay_byte_for_byte_unchanged(self):
        """Same guarantee for KNN, whose bake() previously overwrote the
        whole target column unconditionally (silent int -> float upcast)."""
        data = pd.DataFrame({"x1": [1, 2, 3, 4, 5], "x2": [10, 20, 30, 40, 50]})
        rec = recipe().step_impute_knn()
        baked = rec.prep(data).bake(data)
        pd.testing.assert_frame_equal(baked, data)

    def test_bag_predictor_reservation_invariant_unaffected(self, train_clean_x2):
        """StepImputeBag deliberately keeps require_train_nan=True: it fits a
        supervised model per target column using every OTHER column as a
        predictor, so widening its target set to a training-clean column
        would remove that column from the predictor pool of every other
        target. Confirm this fix left Bag's existing (tested) behavior --
        x1 imputed using x2 as a predictor -- unchanged."""
        rec = recipe("y ~ x1 + x2", train_clean_x2).step_impute_bag(trees=5, seed_val=42)
        baked = rec.prep(train_clean_x2).bake(train_clean_x2)
        assert not baked["x1"].isna().any()
