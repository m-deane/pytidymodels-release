"""step_eix runs from a dashboard config and fits its booster on the TRAINING
split only.

Before 2026-10-25 the executor raised _RecipeStepConfigError for step_eix
(a JSON config cannot carry a pre-fitted booster). The executor now adds
StepEIX(tree_model=<unfitted booster>, fit_in_prep=True), so a clone is fitted
inside recipe.prep() on the rows prep receives. This test runs a real config
end-to-end (real data split, real XGBoost fit, real model fit) and checks that
the booster saw exactly the training-split row count.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_recipes.steps.interaction_detection import StepEIX  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402

N_ROWS = 150


def _write_csv(tmp_path):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=N_ROWS)
    x2 = rng.normal(size=N_ROWS)
    x3 = rng.normal(size=N_ROWS)
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "y": 2 * x1 + 1.5 * x1 * x2 + 0.1 * rng.normal(size=N_ROWS),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _config(engine="xgboost"):
    return {
        "column_roles": {"target": "y", "predictors": ["x1", "x2", "x3"]},
        "split": {"type": "initial_split", "prop": 0.8},
        "recipes": [
            {
                "name": "eix",
                "formula": "y ~ .",
                "steps": [
                    {
                        "type": "step_eix",
                        "params": {
                            "engine": engine,
                            "trees": 30,
                            "tree_depth": 3,
                            "option": "both",
                            "top_n": 6,
                            "min_gain": 0.0,
                            "create_interactions": True,
                            "keep_original_cols": False,
                        },
                        "columns": {},
                    }
                ],
            }
        ],
        "models": [
            {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }


def _prepared_eix_steps(executor):
    found = []
    for fit in executor._fitted_workflows.values():
        blueprint = getattr(fit, "pre", None)
        steps = getattr(blueprint, "prepared_steps", None) or []
        found.extend(s for s in steps if isinstance(s, StepEIX))
    return found


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_step_eix_runs_and_fits_booster_on_training_rows_only(tmp_path, engine):
    if engine == "lightgbm":
        pytest.importorskip("lightgbm")
    path = _write_csv(tmp_path)
    ex = WorkflowExecutor(data_path=str(path), config=_config(engine), results_dir=tmp_path)
    results = ex.execute()
    assert results.get("status") == "completed", results.get("workflow_errors")

    outputs = pd.DataFrame(results.get("outputs") or [])
    assert not outputs.empty
    n_train = int((outputs["split"].astype(str).str.lower() == "train").sum())
    n_test = int((outputs["split"].astype(str).str.lower() == "test").sum())
    assert n_train > 0 and n_test > 0 and n_train + n_test == N_ROWS

    eix_steps = _prepared_eix_steps(ex)
    assert eix_steps, "no prepared StepEIX found on the fitted workflow"
    for step in eix_steps:
        assert step.fit_in_prep is True
        # No leakage: the booster was fitted on exactly the training rows.
        assert step._n_fit_rows == n_train
        assert set(step._fit_feature_names) == {"x1", "x2", "x3"}
        # The step selected EIX features (variables and/or parent_x_child).
        assert step._selected_features
        assert step._importance_table is not None and len(step._importance_table) > 0


def test_step_eix_interaction_columns_reach_the_model(tmp_path):
    path = _write_csv(tmp_path)
    ex = WorkflowExecutor(data_path=str(path), config=_config(), results_dir=tmp_path)
    results = ex.execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    step = _prepared_eix_steps(ex)[0]
    created = [i["name"] for i in step._interactions_to_create]
    coef_vars = {str(r.get("variable")) for r in (results.get("coefficients") or [])}
    expected = set(step._selected_features) | set(created)
    assert expected, "EIX selected nothing"
    # Every EIX output column is a model term (the model was fit on EIX output).
    assert expected <= coef_vars, (expected, coef_vars)


def test_step_eix_unknown_engine_is_a_config_error(tmp_path):
    path = _write_csv(tmp_path)
    cfg = _config(engine="catboost")
    ex = WorkflowExecutor(data_path=str(path), config=cfg, results_dir=tmp_path)
    with pytest.raises(ValueError, match="step_eix engine"):
        ex._create_recipe(cfg["recipes"][0])
