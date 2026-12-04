"""Sprint S4 regressions: classification threshold rejection and step_eix bake preview."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi import HTTPException  # noqa: E402

from api.routes.recipes import _apply_step_to_recipe, _bake_supported_step_types  # noqa: E402
from api.routes.workflow import _validate_postprocessor  # noqa: E402
from py_recipes import Recipe  # noqa: E402


def _wf(post, model_type, params=None):
    return SimpleNamespace(
        postprocessor=SimpleNamespace(model_dump=lambda: post),
        models=[SimpleNamespace(model_type=model_type, params=params or {})],
    )


@pytest.mark.parametrize(
    "model_type,params",
    [
        ("logistic_reg", {}),
        ("glm", {"family": "binomial"}),
        ("naive_bayes", {}),
        ("discrim_linear", {}),
        ("discrim_quad", {}),
        ("rand_forest", {"mode": "classification"}),
    ],
)
def test_threshold_rejected_for_classification_models(model_type, params):
    with pytest.raises(HTTPException) as exc:
        _validate_postprocessor(_wf({"threshold": 0.3}, model_type, params))
    assert exc.value.status_code == 400
    assert "classification" in exc.value.detail


def test_threshold_still_allowed_for_regression_and_clip_for_classification():
    _validate_postprocessor(_wf({"threshold": 0.5}, "linear_reg"))
    _validate_postprocessor(_wf({"round": 2}, "logistic_reg"))


def test_step_eix_is_supported_and_bakes():
    pytest.importorskip("xgboost")
    assert "step_eix" in _bake_supported_step_types()
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"x{i}": rng.normal(size=120) for i in range(4)})
    df["y"] = df.x0 * df.x1 + df.x2 + rng.normal(scale=0.1, size=120)
    recipe = Recipe(formula="y ~ .", template=df)
    recipe = _apply_step_to_recipe(
        recipe, "step_eix", ["x0", "x1", "x2", "x3"], {"trees": 20, "top_n": 2}
    )
    baked = recipe.prep(df).bake(df)
    assert "y" in baked.columns
    assert len(baked) == len(df)


def test_step_eix_bake_preview_honours_the_selected_columns():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({f"x{i}": rng.normal(size=120) for i in range(3)})
    df["row_id"] = np.arange(120, dtype=float)
    df["y"] = df.x0 * df.x1 + rng.normal(scale=0.1, size=120)
    recipe = Recipe(formula="y ~ .", template=df)
    recipe = _apply_step_to_recipe(recipe, "step_eix", ["x0", "x1", "x2"], {"trees": 20})
    eix = recipe.prep(df).prepared_steps[0]
    assert eix._fit_feature_names == ["x0", "x1", "x2"]
