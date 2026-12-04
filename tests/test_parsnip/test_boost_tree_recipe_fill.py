"""boost_tree plus an explicit recipe fill, against XGBRegressor.

Strategy Lab fills missing predictors with ``fillna(0)`` before
``XGBRegressor``. This comparison does not. One path bakes
``step_impute_median`` and fits ``XGBRegressor`` on that matrix. The other
fits ``boost_tree(engine="xgboost")`` through a workflow that uses the same
recipe. ``trees``, ``tree_depth`` and ``learn_rate`` match ``n_estimators``,
``max_depth`` and ``learning_rate``. Predictions on the baked rows agree.
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from py_hardhat import mold
from py_parsnip import boost_tree
from py_recipes import recipe
from py_workflows import workflow

TREES = 25
TREE_DEPTH = 3
LEARN_RATE = 0.1
SEED = 7


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=48)
    missing = np.zeros(48, dtype=bool)
    missing[::6] = True
    x = x.astype(float)
    x[missing] = np.nan
    y = 1.4 * np.where(missing, 0.0, x) + rng.normal(scale=0.05, size=48)
    return pd.DataFrame({"y": y, "x": x})


def _median_recipe(frame: pd.DataFrame):
    return recipe("y ~ .", frame).step_impute_median(["x"])


def test_boost_tree_matches_xgbregressor_on_median_filled_rows():
    frame = _frame()
    assert int(frame["x"].isna().sum()) == 8

    baked = _median_recipe(frame).prep(frame).bake(frame)
    assert not baked["x"].isna().any()
    # The workflow molds the baked frame, so the direct booster sees that
    # design matrix, including the intercept column mold adds.
    molded = mold("y ~ .", baked)
    y = molded.outcomes
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    direct = XGBRegressor(
        n_estimators=TREES,
        max_depth=TREE_DEPTH,
        learning_rate=LEARN_RATE,
        random_state=SEED,
        n_jobs=1,
    )
    direct.fit(molded.predictors, y)
    direct_pred = np.asarray(direct.predict(molded.predictors), dtype=float)

    spec = boost_tree(
        trees=TREES,
        tree_depth=TREE_DEPTH,
        learn_rate=LEARN_RATE,
        seed=SEED,
        engine="xgboost",
    ).set_inner_n_jobs(1)
    fitted = workflow().add_recipe(_median_recipe(frame)).add_model(spec).fit(frame)
    workflow_pred = fitted.predict(baked)[".pred"].to_numpy(dtype=float)

    assert workflow_pred.shape == direct_pred.shape
    assert np.allclose(workflow_pred, direct_pred)
