"""StepEIX(fit_in_prep=True): an UNFITTED sklearn-API booster is cloned and
fitted inside prep() on exactly the rows prep receives, so held-out rows never
reach the booster. The default (pre-fitted model required) is unchanged."""

import numpy as np
import pandas as pd
import pytest

xgboost = pytest.importorskip("xgboost")
from xgboost import XGBRegressor  # noqa: E402

from py_recipes import Recipe  # noqa: E402
from py_recipes.steps.interaction_detection import StepEIX  # noqa: E402


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 2 * x1 + x1 * x2 + 0.1 * rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def test_unfitted_booster_is_fitted_on_prep_rows_only():
    df = _data()
    train = df.iloc[:140]
    unfitted = XGBRegressor(n_estimators=20, max_depth=3, random_state=0, n_jobs=1)
    step = StepEIX(tree_model=unfitted, outcome="y", fit_in_prep=True)
    rec = Recipe().add_step(step)
    prepped = rec.prep(train)

    fitted_steps = [s for s in prepped.prepared_steps if isinstance(s, StepEIX)]
    assert len(fitted_steps) == 1
    eix = fitted_steps[0]
    assert eix._n_fit_rows == len(train) == 140
    assert eix._fit_feature_names == ["x1", "x2", "x3"]
    # The passed estimator is never mutated (it stays unfitted).
    assert getattr(unfitted, "_Booster", None) is None

    # Same booster fitted by hand on the training rows -> identical trees, so
    # the in-prep fit used exactly (and only) the training split.
    manual = XGBRegressor(n_estimators=20, max_depth=3, random_state=0, n_jobs=1)
    manual.fit(train[["x1", "x2", "x3"]], train["y"])
    pd.testing.assert_frame_equal(
        eix._fitted_tree_model.get_booster().trees_to_dataframe(),
        manual.get_booster().trees_to_dataframe(),
    )
    ref = Recipe().add_step(StepEIX(tree_model=manual, outcome="y")).prep(train)
    test = df.iloc[140:]
    pd.testing.assert_frame_equal(prepped.bake(test), ref.bake(test))
    assert "x1" in prepped.bake(test).columns  # strongest variable kept


def test_default_still_requires_a_fitted_model():
    with pytest.raises(ValueError, match="tree_model must be fitted"):
        StepEIX(tree_model=XGBRegressor(), outcome="y")


def test_fit_in_prep_rejects_non_sklearn_api_model():
    with pytest.raises(TypeError, match="sklearn-API"):
        StepEIX(tree_model=object(), outcome="y", fit_in_prep=True)


def test_fit_in_prep_non_numeric_outcome_raises():
    df = _data()
    df["y"] = np.where(df["y"] > 0, "a", "b")
    step = StepEIX(tree_model=XGBRegressor(n_estimators=5), outcome="y", fit_in_prep=True)
    with pytest.raises(ValueError, match="numeric outcome"):
        step.prep(df)


def test_columns_restricts_the_boosters_candidate_predictors():
    df = _data()
    df["row_id"] = np.arange(len(df), dtype=float)  # numeric id, not a real predictor
    train = df.iloc[:140]
    step = StepEIX(
        tree_model=XGBRegressor(n_estimators=20, max_depth=3, random_state=0, n_jobs=1),
        outcome="y",
        fit_in_prep=True,
        columns=["x1", "x2", "x3"],
    )
    eix = Recipe().add_step(step).prep(train).prepared_steps[0]
    assert eix._fit_feature_names == ["x1", "x2", "x3"]
    assert "row_id" in eix.bake(df.iloc[140:]).columns  # excluded column passes through

    everything = StepEIX(
        tree_model=XGBRegressor(n_estimators=20, max_depth=3, random_state=0, n_jobs=1),
        outcome="y",
        fit_in_prep=True,
    )
    all_eix = Recipe().add_step(everything).prep(train).prepared_steps[0]
    assert "row_id" in all_eix._fit_feature_names
