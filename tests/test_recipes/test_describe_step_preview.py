"""
Tests for Recipe.describe_step() and Recipe.preview() -- §3.1 pre-execution
introspection.

describe_step() must NEVER run prep()/bake() (verified by monkeypatching both
to raise); preview() DOES run a real prep()+bake(), but only against a small
sample.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import Recipe, StepDescription, RecipePreview
from py_recipes.recipe import PreparedRecipe
from py_recipes.selectors import all_numeric_predictors


@pytest.fixture
def ts_data():
    n = 30
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "sales": np.arange(n, dtype=float),
            "price": np.arange(n, dtype=float) * 2.0 + 10.0,
        }
    )


# ---------------------------------------------------------------------------
# describe_step(): must not touch data
# ---------------------------------------------------------------------------


def test_describe_step_never_calls_prep_or_bake(ts_data, monkeypatch):
    rec = Recipe().step_lag(["sales"], lags=[1, 7])

    def _boom(*args, **kwargs):
        raise AssertionError("describe_step() must not call prep()/bake()")

    step = rec.steps[0]
    monkeypatch.setattr(type(step), "prep", _boom, raising=True)

    # Should not raise -- describe_step() never invokes the patched prep().
    desc = rec.describe_step(0)
    assert isinstance(desc, StepDescription)


def test_describe_step_lag_known_columns():
    rec = Recipe().step_lag(["sales", "price"], lags=[1, 7])
    desc = rec.describe_step(0)

    assert desc.index == 0
    assert desc.step_type == "StepLag"
    assert desc.input_columns == ["sales", "price"]
    assert desc.input_columns_determined is True
    assert desc.input_columns_note is None
    assert desc.output_columns == [
        "sales_lag_1",
        "sales_lag_7",
        "price_lag_1",
        "price_lag_7",
    ]
    assert desc.output_columns_determined is True
    assert desc.params["lags"] == [1, 7]
    assert "columns" not in desc.params


def test_describe_step_rolling_known_columns():
    rec = Recipe().step_rolling(["sales"], window=[3, 7], stats=["mean", "std"])
    desc = rec.describe_step(0)

    assert desc.step_type == "StepRolling"
    assert desc.output_columns_determined is True
    expected = {
        "sales_rolling_3_mean",
        "sales_rolling_3_std",
        "sales_rolling_7_mean",
        "sales_rolling_7_std",
    }
    assert set(desc.output_columns) == expected


def test_describe_step_diff_and_pct_change_naming():
    rec = (
        Recipe()
        .step_diff(["sales"], lag=1)
        .step_diff(["sales"], lag=2, differences=2)
        .step_pct_change(["sales"], periods=3)
    )
    d0 = rec.describe_step(0)
    d1 = rec.describe_step(1)
    d2 = rec.describe_step(2)

    assert d0.output_columns == ["sales_diff_lag_1"]
    assert d1.output_columns == ["sales_diff_lag_2_order_2"]
    assert d2.output_columns == ["sales_pct_change_3"]


def test_describe_step_unresolvable_selector_columns():
    # columns=None -> depends on the DataFrame at prep() time
    rec = Recipe().step_normalize()
    desc = rec.describe_step(0)

    assert desc.input_columns is None
    assert desc.input_columns_determined is False
    assert "cannot be resolved without data" in desc.input_columns_note

    assert desc.output_columns is None
    assert desc.output_columns_determined is False
    assert "cannot be determined without data" in desc.output_columns_note


def test_describe_step_explicit_runtime_selector_unresolvable():
    rec = Recipe().step_normalize(all_numeric_predictors())
    desc = rec.describe_step(0)

    assert desc.input_columns_determined is False
    assert "selector=" in desc.input_columns_note


def test_describe_step_in_place_transform_known_columns():
    rec = Recipe().step_normalize(["sales", "price"])
    desc = rec.describe_step(0)

    assert desc.input_columns == ["sales", "price"]
    assert desc.output_columns == ["sales", "price"]
    assert desc.output_columns_determined is True


def test_describe_step_value_changing_transform_suffix_default():
    rec = Recipe().step_log(["sales"])
    desc = rec.describe_step(0)

    assert desc.output_columns == ["sales_log"]
    assert desc.params["inplace"] is False


def test_describe_step_value_changing_transform_inplace_true():
    rec = Recipe().step_log(["sales"], inplace=True)
    desc = rec.describe_step(0)

    assert desc.output_columns == ["sales"]


def test_describe_step_cumcount_sign_keep_original_true_no_note():
    rec = Recipe().step_cumcount_sign(["sales"])
    desc = rec.describe_step(0)

    assert desc.output_columns == ["sales_signrun"]
    assert desc.output_columns_determined is True
    assert desc.output_columns_note is None


def test_describe_step_cumcount_sign_keep_original_false_flags_dropped_source(ts_data):
    # keep_original=False drops the source column entirely (see
    # PreparedStepCumcountSign.bake()) -- output_columns must not silently
    # imply 'sales' survives, and preview() must agree with the note.
    rec = Recipe().step_cumcount_sign(["sales"], keep_original=False)
    desc = rec.describe_step(0)

    assert desc.output_columns == ["sales_signrun"]
    assert desc.output_columns_determined is True
    assert desc.output_columns_note is not None
    assert "sales" in desc.output_columns_note
    assert "keep_original=False" in desc.output_columns_note

    preview = rec.preview(ts_data, n=len(ts_data))
    assert preview.columns_removed == ["sales"]
    assert set(desc.output_columns) <= set(preview.columns_after)
    assert "sales" not in preview.columns_after


def test_describe_step_unregistered_step_type_is_honest():
    # step_dummy's produced one-hot column names depend on categories seen
    # in the data -- describe_step() must say "not determined", not guess.
    rec = Recipe().step_dummy(["category"])
    desc = rec.describe_step(0)

    assert desc.input_columns == ["category"]
    assert desc.input_columns_determined is True
    assert desc.output_columns is None
    assert desc.output_columns_determined is False
    assert "preview()" in desc.output_columns_note


def test_describe_step_singular_column_field_not_conflated_with_default_selector():
    # StepDate uses a REQUIRED singular `column` field (no `columns` at all)
    # -- it must NOT be reported as the data-dependent all_numeric_predictors()
    # default-selector case just because getattr(step, "columns", None) is
    # also None for a step with no such attribute.
    rec = Recipe().step_date("date", features=["year", "month"])
    desc = rec.describe_step(0)

    assert desc.input_columns == ["date"]
    assert desc.input_columns_determined is True
    assert desc.input_columns_note is None
    assert desc.output_columns == ["date_year", "date_month"]
    assert desc.output_columns_determined is True


def test_describe_step_date_matches_preview(ts_data):
    rec = Recipe().step_date("date", features=["year", "month"])
    desc = rec.describe_step(0)
    preview = rec.preview(ts_data, n=5)

    assert set(desc.output_columns) == set(preview.columns_added)
    assert "date" in preview.columns_removed


def test_describe_step_harmonic_known_columns(ts_data):
    rec = Recipe().step_harmonic("sales", frequency=2, period=12)
    desc = rec.describe_step(0)
    preview = rec.preview(ts_data, n=10)

    assert desc.input_columns == ["sales"]
    assert desc.input_columns_determined is True
    assert desc.output_columns == ["sales_sin_1", "sales_cos_1", "sales_sin_2", "sales_cos_2"]
    assert desc.output_columns_determined is True
    assert set(desc.output_columns) == set(preview.columns_added)


def test_describe_step_cyclic_encode_known_columns(ts_data):
    rec = Recipe().step_cyclic_encode("date", features=["month", "dayofweek"])
    desc = rec.describe_step(0)
    preview = rec.preview(ts_data, n=10)

    assert desc.input_columns == ["date"]
    assert desc.input_columns_determined is True
    assert desc.output_columns == [
        "date_month_sin",
        "date_month_cos",
        "date_dayofweek_sin",
        "date_dayofweek_cos",
    ]
    assert set(desc.output_columns) == set(preview.columns_added)


def test_describe_step_bs_and_ns_known_columns(ts_data):
    bs_desc = Recipe().step_bs("sales", degree=3, df=7).describe_step(0)
    assert bs_desc.input_columns == ["sales"]
    assert bs_desc.input_columns_determined is True
    assert bs_desc.output_columns == [f"sales_bs_{i}" for i in range(1, 8)]
    assert bs_desc.output_columns_determined is True

    ns_desc = Recipe().step_ns("sales", df=6).describe_step(0)
    assert ns_desc.input_columns == ["sales"]
    assert ns_desc.output_columns == [f"sales_ns_{i}" for i in range(1, 7)]
    assert ns_desc.output_columns_determined is True


def test_describe_step_by_int_index_negative():
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["sales"], window=3)
    desc_last = rec.describe_step(-1)
    assert desc_last.index == 1
    assert desc_last.step_type == "StepRolling"


def test_describe_step_by_type_name_string():
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["sales"], window=3)
    desc = rec.describe_step("StepRolling")
    assert desc.index == 1

    desc_ci = rec.describe_step("steprolling")
    assert desc_ci.index == 1


def test_describe_step_by_instance():
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["sales"], window=3)
    step_obj = rec.steps[1]
    desc = rec.describe_step(step_obj)
    assert desc.index == 1


def test_describe_step_invalid_index_raises():
    rec = Recipe().step_lag(["sales"], lags=[1])
    with pytest.raises(IndexError):
        rec.describe_step(5)


def test_describe_step_invalid_type_name_raises():
    rec = Recipe().step_lag(["sales"], lags=[1])
    with pytest.raises(ValueError):
        rec.describe_step("StepDoesNotExist")


def test_describe_step_to_dict():
    rec = Recipe().step_lag(["sales"], lags=[1])
    desc = rec.describe_step(0)
    d = desc.to_dict()
    assert d["step_type"] == "StepLag"
    assert d["output_columns"] == ["sales_lag_1"]


# ---------------------------------------------------------------------------
# preview(): a REAL prep()+bake() against a small sample
# ---------------------------------------------------------------------------


def test_preview_returns_recipe_preview_and_real_data(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1, 7])
    result = rec.preview(ts_data, n=10)

    assert isinstance(result, RecipePreview)
    assert result.n_rows == 10
    assert list(result.before.columns) == ["date", "sales", "price"]
    assert "sales_lag_1" in result.after.columns
    assert "sales_lag_7" in result.after.columns
    assert len(result.after) == 10


def test_preview_columns_added_and_removed(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rm(["price"])
    result = rec.preview(ts_data, n=10)

    assert "sales_lag_1" in result.columns_added
    assert "price" in result.columns_removed
    assert "sales_lag_1" not in result.columns_before
    assert "sales_lag_1" in result.columns_after


def test_preview_missingness_introduced(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1, 7])
    result = rec.preview(ts_data, n=10)

    # lag=1 on 10 rows -> 1/10 NaN = 10%; lag=7 -> 7/10 NaN = 70%
    assert result.missingness_pct_before["sales"] == 0.0
    assert result.missingness_pct_after["sales_lag_1"] == pytest.approx(10.0)
    assert result.missingness_pct_after["sales_lag_7"] == pytest.approx(70.0)
    assert result.missingness_introduced_pct["sales_lag_1"] == pytest.approx(10.0)
    assert result.missingness_introduced_pct["sales_lag_7"] == pytest.approx(70.0)
    # Untouched columns introduce no missingness
    assert result.missingness_introduced_pct["price"] == pytest.approx(0.0)


def test_preview_uses_only_first_n_rows(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1])
    result = rec.preview(ts_data, n=5)

    assert len(result.before) == 5
    assert result.before["sales"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_preview_invalid_n_raises(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1])
    with pytest.raises(ValueError):
        rec.preview(ts_data, n=0)


def test_preview_to_dict_excludes_dataframes(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1])
    result = rec.preview(ts_data, n=10)
    d = result.to_dict()
    assert "before" not in d
    assert "after" not in d
    assert "columns_added" in d
