"""Report row 11: UI-offered step params that the explicit branch in
recipe_build.py used to drop. Each case builds the step through the real
executor with a non-default value and asserts the library step received it."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor(tmp_path):
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "cat": np.where(rng.random(n) > 0.5, "a", "b"),
            "y": rng.normal(0, 1, n).cumsum() + 50,
        }
    )
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    cfg = {"column_roles": {"target": "y"}, "execution": {"strict_recipe_steps": True}}
    return WorkflowExecutor(data_path=str(path), config=cfg, results_dir=tmp_path)


# (step, columns, params sent by UI, {library attribute: expected value})
CASES = [
    ("step_select_corr", None, {"method": "target_corr", "corr_method": "spearman", "drop_policy": "higher_corr"},
     {"method": "target_corr", "corr_method": "spearman", "drop_policy": "higher_corr"}),
    ("step_select_ridge", None, {"top_n": 1}, {"top_n": 1}),
    ("step_select_stepwise", None, {"criterion": "bic"}, {"criterion": "bic"}),
    ("step_select_stability", None, {"sample_fraction": 0.7}, {"sample_fraction": 0.7}),
    ("step_select_probe", None, {"threshold_percentile": 90}, {"threshold_percentile": 90}),
    ("step_select_smart_corr", None, {"method": "spearman"}, {"method": "spearman"}),
    ("step_filter_roc_auc", None, {"top_n": 1, "threshold": None}, {"top_n": 1}),
    ("step_best_lag", ["x1"], {"alpha": 0.01}, {"alpha": 0.01}),
    ("step_best_normalize", ["x1"], {"cv_type": "timeseries"}, {"cv_type": "timeseries"}),
    ("step_detrend", ["x1"], {"breakpoints": 2}, {"breakpoints": 2}),
    ("step_integer", ["cat"], {"zero_based": False}, {"zero_based": False}),
    ("step_novel", ["cat"], {"novel_label": "unseen"}, {"novel_label": "unseen"}),
]


@pytest.mark.parametrize("step,cols,params,expected", CASES, ids=[c[0] for c in CASES])
def test_ui_param_reaches_library_step(tmp_path, step, cols, params, expected):
    ex = _executor(tmp_path)
    cfg = {"name": "r", "steps": [{"type": step, "params": params, "columns": {"all_of": cols} if cols else {}}]}
    recipe = ex._create_recipe(cfg)
    assert len(recipe.steps) == 1
    for attr, val in expected.items():
        assert getattr(recipe.steps[0], attr) == val, f"{step}.{attr}"


@pytest.mark.parametrize("step,cols", [(c[0], c[1]) for c in CASES], ids=[c[0] for c in CASES])
def test_library_defaults_kept_when_unset(tmp_path, step, cols):
    import inspect
    from py_recipes import Recipe

    ex = _executor(tmp_path)
    cfg = {"name": "r", "steps": [{"type": step, "params": {}, "columns": {"all_of": cols} if cols else {}}]}
    recipe = ex._create_recipe(cfg)
    sig = inspect.signature(getattr(Recipe, step))
    expected = next(c[3] for c in CASES if c[0] == step)
    for attr in expected:
        default = sig.parameters[attr].default
        # Executor-supplied historical defaults (threshold etc.) are not in `expected`.
        assert getattr(recipe.steps[0], attr) == default, f"{step}.{attr} default drifted"
