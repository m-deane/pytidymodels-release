"""step_eix: columns that are not EIX inputs (outcome, ids, dates, columns the tree
model was not trained on) must pass through bake unchanged."""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe

xgb = pytest.importorskip("xgboost")


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "store_id": ["a", "b"] * (n // 2),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "other": rng.normal(size=n),  # numeric, never seen by the booster
        }
    )
    df["y"] = df["x1"] * df["x2"] + df["x3"] + rng.normal(scale=0.1, size=n)
    return df


def _fit_models(df):
    X, y = df[["x1", "x2", "x3"]], df["y"]
    models = {"xgb": xgb.XGBRegressor(n_estimators=20, max_depth=3, random_state=0).fit(X, y)}
    try:
        import lightgbm as lgb

        models["lgb"] = lgb.LGBMRegressor(
            n_estimators=20, max_depth=3, random_state=0, verbose=-1
        ).fit(X, y)
    except ImportError:
        pass
    return models


@pytest.mark.parametrize("keep_original_cols", [False, True])
def test_non_eix_columns_pass_through(data, keep_original_cols):
    for name, model in _fit_models(data).items():
        rec = (
            recipe(data, "y ~ .")
            .step_eix(tree_model=model, outcome="y", keep_original_cols=keep_original_cols)
            .prep(data)
        )
        baked = rec.bake(data)
        for col in ("y", "date", "store_id", "other"):
            assert col in baked.columns, f"{name}: {col} dropped"
            pd.testing.assert_series_equal(baked[col], data[col], obj=f"{name}:{col}")
        # EIX features came from the model's inputs only
        assert "other_x_x1" not in baked.columns


def test_keep_original_cols_scoped_to_eix_inputs(data):
    """keep_original_cols=False may still drop unselected EIX inputs (x-columns),
    but never the pass-through columns."""
    model = _fit_models(data)["xgb"]
    rec = (
        recipe(data, "y ~ .")
        .step_eix(tree_model=model, outcome="y", option="variables", top_n=1)
        .prep(data)
    )
    baked = rec.bake(data)
    kept_inputs = [c for c in ("x1", "x2", "x3") if c in baked.columns]
    assert len(kept_inputs) == 1
    assert {"y", "date", "store_id", "other"} <= set(baked.columns)

    rec_keep = (
        recipe(data, "y ~ .")
        .step_eix(
            tree_model=model, outcome="y", option="variables", top_n=1, keep_original_cols=True
        )
        .prep(data)
    )
    assert {"x1", "x2", "x3", "y", "date", "store_id", "other"} <= set(rec_keep.bake(data).columns)


def test_unnamed_model_treats_numeric_as_inputs(data):
    """A booster trained on a numpy array has no column names; non-numeric columns
    (date, id) still pass through."""
    X = data[["x1", "x2", "x3"]].to_numpy()
    model = xgb.XGBRegressor(n_estimators=10, max_depth=2, random_state=0).fit(X, data["y"])
    baked = recipe(data, "y ~ .").step_eix(tree_model=model, outcome="y").prep(data).bake(data)
    assert {"y", "date", "store_id"} <= set(baked.columns)
