"""
Tests for §4.4 "Apply at inference = False" graceful degradation.

Scope (documented, not a retrofit of all 164 steps): step_lag() and
step_rolling() gain an opt-in apply_at_inference=False flag. Default True
preserves the existing strict F-021 behavior (raise ValueError when a column
present at prep() time is missing at bake() time). False degrades gracefully:
the step's output columns for the missing source column are NaN-filled
instead of raising.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import Recipe


@pytest.fixture
def train_data():
    n = 20
    return pd.DataFrame(
        {
            "sales": np.arange(n, dtype=float),
            "promo_flag": np.arange(n, dtype=float) % 2,
        }
    )


# ---------------------------------------------------------------------------
# step_lag
# ---------------------------------------------------------------------------


def test_step_lag_default_is_strict(train_data):
    rec = Recipe().step_lag(["promo_flag"], lags=[1])
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    with pytest.raises(ValueError, match="not found in data at bake time"):
        prepared.bake(new_data)


def test_step_lag_apply_at_inference_false_degrades_gracefully(train_data):
    rec = Recipe().step_lag(["promo_flag"], lags=[1, 3], apply_at_inference=False)
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    result = prepared.bake(new_data)

    assert "promo_flag_lag_1" in result.columns
    assert "promo_flag_lag_3" in result.columns
    assert result["promo_flag_lag_1"].isna().all()
    assert result["promo_flag_lag_3"].isna().all()
    assert "sales" in result.columns


def test_step_lag_apply_at_inference_false_still_computes_when_present(train_data):
    rec = Recipe().step_lag(["promo_flag"], lags=[1], apply_at_inference=False)
    prepared = rec.prep(train_data)

    result = prepared.bake(train_data)

    assert not result["promo_flag_lag_1"].isna().all()
    expected = train_data["promo_flag"].shift(1)
    pd.testing.assert_series_equal(result["promo_flag_lag_1"], expected, check_names=False)


def test_step_lag_mixed_present_and_missing_columns(train_data):
    rec = Recipe().step_lag(["sales", "promo_flag"], lags=[1], apply_at_inference=False)
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    result = prepared.bake(new_data)

    assert not result["sales_lag_1"].isna().all()
    assert result["promo_flag_lag_1"].isna().all()


def test_step_lag_apply_at_inference_default_is_true():
    from py_recipes.steps.timeseries import StepLag

    step = StepLag(columns=["x"], lags=[1])
    assert step.apply_at_inference is True


# ---------------------------------------------------------------------------
# step_rolling
# ---------------------------------------------------------------------------


def test_step_rolling_default_is_strict(train_data):
    rec = Recipe().step_rolling(["promo_flag"], window=3, stats=["mean"])
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    with pytest.raises(ValueError, match="not found in data at bake time"):
        prepared.bake(new_data)


def test_step_rolling_apply_at_inference_false_degrades_gracefully(train_data):
    rec = Recipe().step_rolling(
        ["promo_flag"], window=[3, 5], stats=["mean", "std"], apply_at_inference=False
    )
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    result = prepared.bake(new_data)

    for col in (
        "promo_flag_rolling_3_mean",
        "promo_flag_rolling_3_std",
        "promo_flag_rolling_5_mean",
        "promo_flag_rolling_5_std",
    ):
        assert col in result.columns
        assert result[col].isna().all()
    assert "sales" in result.columns


def test_step_rolling_apply_at_inference_false_still_computes_when_present(
    train_data,
):
    rec = Recipe().step_rolling(["promo_flag"], window=3, stats=["mean"], apply_at_inference=False)
    prepared = rec.prep(train_data)

    result = prepared.bake(train_data)

    assert not result["promo_flag_rolling_3_mean"].isna().all()


def test_step_rolling_apply_at_inference_default_is_true():
    from py_recipes.steps.timeseries import StepRolling

    step = StepRolling(columns=["x"], window=3)
    assert step.apply_at_inference is True


def test_step_rolling_mixed_present_and_missing_columns(train_data):
    rec = Recipe().step_rolling(
        ["sales", "promo_flag"], window=3, stats=["mean"], apply_at_inference=False
    )
    prepared = rec.prep(train_data)
    new_data = train_data.drop(columns=["promo_flag"])

    result = prepared.bake(new_data)

    assert not result["sales_rolling_3_mean"].isna().all()
    assert result["promo_flag_rolling_3_mean"].isna().all()


# ---------------------------------------------------------------------------
# describe_step() surfaces the new param
# ---------------------------------------------------------------------------


def test_describe_step_surfaces_apply_at_inference():
    rec = Recipe().step_lag(["sales"], lags=[1], apply_at_inference=False)
    desc = rec.describe_step(0)
    assert desc.params["apply_at_inference"] is False
