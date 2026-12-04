"""recipe_tune must fit each grid config and score it on the held-out rows.

Regression: every config was fitted as a plain linear_reg(), so the grid values were ignored and
each "tuned" fit was identical; nothing was scored on the assessment rows.
"""

import numpy as np
import pandas as pd
import pytest

from py_skills_ai import run_workflow


def _frame(rows=60, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 4)), columns=["a", "b", "c", "d"])
    frame["y"] = 3 * frame["a"] - 2 * frame["b"] + rng.normal(scale=0.5, size=rows)
    return frame


def test_each_config_reaches_the_model():
    frame = _frame()
    grid = [{"penalty": 0.001}, {"penalty": 10.0}]
    result = run_workflow("recipe_tune", frame=frame, outcome="y", grid=grid, folds=3)
    new = frame.head(5)
    small, large = (f.predict(new)[".pred"].to_numpy() for f in result["fits"])
    assert not np.allclose(small, large)


def test_scores_each_config_on_the_held_out_rows_and_picks_the_lowest_rmse():
    frame = _frame()
    grid = [{"penalty": 0.001}, {"penalty": 50.0}]
    result = run_workflow("recipe_tune", frame=frame, outcome="y", grid=grid, folds=3)
    scores = result["scores"]
    assert list(scores["config"]) == [0, 1]
    assert scores["n_assess"].iloc[0] == len(frame) - result["train_rows"]
    # A huge ridge penalty shrinks the real effects away, so it scores worse on new rows.
    assert scores["rmse"].iloc[0] < scores["rmse"].iloc[1]
    assert result["best"] == {"penalty": 0.001}


def test_unknown_config_key_is_refused_before_fitting():
    with pytest.raises(ValueError, match="trees"):
        run_workflow("recipe_tune", frame=_frame(), outcome="y", grid=[{"trees": 10}])


def test_empty_config_fits_the_default_model():
    result = run_workflow("recipe_tune", frame=_frame(), outcome="y", grid=[{}])
    assert result["best"] == {}
    assert np.isfinite(result["scores"]["rmse"]).all()
