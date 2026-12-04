"""End-to-end Recipe-grid tests: UNIVARIATE auto-fallback + SKIP/None stage.

These exercise the dashboard WorkflowExecutor (react-dashboard/backend/services/
workflow_executor.py) the way the frontend Recipe-grid feature would, on REAL CSVs
under _md/__data/. No mocks, no synthetic data — every asserted number is read back
out of execute()'s returned dict.

PART A — UNIVARIATE (gdist_univariate_target.csv: only the target is numeric).
  A grid varying step_lag lags ([[1]] vs [[1,2,3]]) crossed with >=1 model. Per the
  project's univariate-fallback policy (CLAUDE.md, py_recipes/selectors.py), when a
  predictors-style selector (all_numeric_predictors) resolves to ZERO columns the
  selection falls back to all_numeric() so the lags build autoregressive features
  from the TARGET itself. We assert:
    - count parity: distinct wflow_ids == n_recipes * n_models (no silently-collapsed grid)
    - every variant fits and reports a finite metric (rmse/mae/r_squared)
    - the two lag variants produce DIFFERENT fitted predictions + metrics
    - the fitted features are genuinely autoregressive lags of the TARGET column

PART B — SKIP / None (preem.csv: multivariate, 7+ numeric predictors).
  A stage with step_pca(num_comp=3) vs a None/skip alternative (the stage omitted) →
  2 recipes. We assert:
    - both fit and report DISTINCT, finite metrics
    - the with-step recipe's baked feature set (PC1..PC3) DIFFERS from the
      without-step one (the raw predictors) — i.e. the skip genuinely drops the stage,
      it doesn't silently run the same recipe twice.
"""

import sys
import tempfile
from pathlib import Path

import math
import numpy as np
import pandas as pd
import pytest

# repo root is two parents up from react-dashboard/tests/<thisfile>
REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from services.workflow_executor import WorkflowExecutor  # noqa: E402

GDIST_CSV = REPO / "_md/__data/gdist_univariate_target.csv"
PREEM_CSV = REPO / "_md/__data/preem.csv"


# ---------------------------------------------------------------------------
# small readers over execute()'s returned dict
# ---------------------------------------------------------------------------
def _metric_train(result, wfid, metric="rmse"):
    """In-sample (split=='train') value of `metric` for a workflow id, or None."""
    rows = [
        r
        for r in result["stats"]
        if r.get("wflow_id") == wfid
        and str(r.get("metric")).lower() == metric.lower()
        and str(r.get("split", "train")).lower() == "train"
    ]
    return float(rows[0]["value"]) if rows else None


def _fitted_train(result, wfid):
    """Observation-level fitted vector (split=='train') for a workflow id."""
    return [
        float(o["fitted"])
        for o in result["outputs"]
        if o.get("wflow_id") == wfid and o.get("split") == "train"
    ]


def _coef_vars(result, wfid):
    """Set of variable names in the fitted model's coefficients — the baked feature set."""
    return sorted(
        {
            c.get("variable")
            for c in result["coefficients"]
            if c.get("wflow_id") == wfid and c.get("variable") not in (None, "Intercept")
        }
    )


def _wflow_ids(result):
    return sorted({r.get("wflow_id") for r in result["stats"]})


# ---------------------------------------------------------------------------
# config builders
# ---------------------------------------------------------------------------
TARGET_UNI = "target_gasoil_spread_m2m3"


def _uni_recipe(lags):
    """Univariate recipe: only step_lag on all_numeric_predictors (auto-falls-back to target)."""
    return {
        "name": f"lags_{'_'.join(map(str, lags))}",
        "formula": f"{TARGET_UNI} ~ .",
        "steps": [
            {
                "type": "step_lag",
                "columns": "all_numeric_predictors",
                "params": {"lags": lags},
                "enabled": True,
            }
        ],
    }


def _config_univariate(models):
    # grid: step_lag lags [[1]] vs [[1,2,3]]  ×  models
    return {
        "column_roles": {"target": TARGET_UNI, "date": "date"},
        "recipes": [_uni_recipe([1]), _uni_recipe([1, 2, 3])],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


def _with_pca_recipe():
    return {
        "name": "with_pca",
        "formula": "target ~ .",
        "steps": [
            {
                "type": "step_pca",
                "columns": "all_numeric_predictors",
                "params": {"num_comp": 3},
                "enabled": True,
            }
        ],
    }


def _without_pca_recipe():
    # the None / skip alternative: the PCA stage is dropped entirely.
    return {"name": "no_pca", "formula": "target ~ .", "steps": []}


def _config_skip_none():
    return {
        "column_roles": {"target": "target", "date": "date"},
        "recipes": [_with_pca_recipe(), _without_pca_recipe()],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


def _run(csv_path, config):
    results_dir = Path(tempfile.mkdtemp())
    ex = WorkflowExecutor(data_path=str(csv_path), config=config, results_dir=results_dir)
    return ex.execute()


# ---------------------------------------------------------------------------
# module-scoped fixtures so each grid executes once
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def uni_result():
    if not GDIST_CSV.is_file():
        pytest.skip(f"missing dataset: {GDIST_CSV}")
    models = [
        {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
        {
            "name": "rf",
            "model_type": "rand_forest",
            "engine": "sklearn",
            "params": {"trees": 40, "min_n": 3},
        },
    ]
    return _run(GDIST_CSV, _config_univariate(models))


@pytest.fixture(scope="module")
def skip_result():
    return _run(PREEM_CSV, _config_skip_none())


# ===========================================================================
# PART A — UNIVARIATE auto-fallback grid
# ===========================================================================
class TestUnivariateLagGrid:
    def test_completes_without_errors(self, uni_result):
        assert uni_result["status"] == "completed", uni_result["workflow_errors"]
        assert uni_result["workflow_errors"] == []

    def test_count_parity(self, uni_result):
        # 2 recipes (lags [1] / [1,2,3]) × 2 models == 4 workflows; no collapse.
        wfids = _wflow_ids(uni_result)
        assert len(wfids) == 4, wfids
        md = uni_result["metadata"]
        assert md["n_recipes"] == 2
        assert md["n_models"] == 2
        assert md["n_workflows"] == 4
        assert len(wfids) == md["n_recipes"] * md["n_models"]
        # positional ids since every recipe carries steps
        assert set(wfids) == {
            "recipe_1_linear_reg",
            "recipe_1_rand_forest",
            "recipe_2_linear_reg",
            "recipe_2_rand_forest",
        }

    def test_every_variant_has_finite_metrics(self, uni_result):
        for wfid in _wflow_ids(uni_result):
            for metric in ("rmse", "mae", "r_squared"):
                val = _metric_train(uni_result, wfid, metric)
                assert val is not None, f"{wfid} missing {metric}"
                assert math.isfinite(val), f"{wfid} {metric} not finite: {val}"
            # rmse/mae are non-negative
            assert _metric_train(uni_result, wfid, "rmse") >= 0.0

    def test_features_are_autoregressive_on_target(self, uni_result):
        # lags [1]  -> only <target>_lag_1
        v1 = _coef_vars(uni_result, "recipe_1_linear_reg")
        assert v1 == [f"{TARGET_UNI}_lag_1"], v1
        # lags [1,2,3] -> <target>_lag_1/_2/_3 (autoregressive, built from the TARGET)
        v2 = _coef_vars(uni_result, "recipe_2_linear_reg")
        assert v2 == [f"{TARGET_UNI}_lag_{k}" for k in (1, 2, 3)], v2
        # every feature is derived from the target column (univariate fallback)
        for v in v1 + v2:
            assert v.startswith(TARGET_UNI), v

    def test_lag_variants_differ_in_metric(self, uni_result):
        for model in ("linear_reg", "rand_forest"):
            r1 = _metric_train(uni_result, f"recipe_1_{model}", "rmse")
            r2 = _metric_train(uni_result, f"recipe_2_{model}", "rmse")
            assert r1 is not None and r2 is not None
            assert abs(r1 - r2) > 1e-9, f"{model}: {r1} vs {r2}"

    def test_lag_variants_differ_in_fitted_vector(self, uni_result):
        # stronger than a single scalar metric: the observation-level fits differ.
        f1 = _fitted_train(uni_result, "recipe_1_linear_reg")
        f2 = _fitted_train(uni_result, "recipe_2_linear_reg")
        assert f1 and f2
        # lags=[1] keeps one more row than lags=[1,2,3] (fewer leading NaNs dropped)
        assert len(f1) != len(f2) or not np.allclose(np.array(f1), np.array(f2))


# ===========================================================================
# PART B — SKIP / None stage
# ===========================================================================
class TestSkipNoneStage:
    def test_completes_without_errors(self, skip_result):
        assert skip_result["status"] == "completed", skip_result["workflow_errors"]
        assert skip_result["workflow_errors"] == []

    def test_both_recipes_present(self, skip_result):
        wfids = _wflow_ids(skip_result)
        # with-step routes through the recipe path, skip routes through the formula
        # fallback path; both carry the config name. Two distinct workflows.
        assert len(wfids) == 2, wfids
        assert set(wfids) == {"with_pca_lr", "no_pca_lr"}

    def test_both_fit_finite_and_distinct_metrics(self, skip_result):
        with_v = _metric_train(skip_result, "with_pca_lr", "rmse")
        without_v = _metric_train(skip_result, "no_pca_lr", "rmse")
        assert with_v is not None and without_v is not None
        assert math.isfinite(with_v) and math.isfinite(without_v)
        # the two recipes are NOT the same model: distinct metrics.
        assert abs(with_v - without_v) > 1e-9, (with_v, without_v)

    def test_baked_feature_sets_differ(self, skip_result):
        with_feats = _coef_vars(skip_result, "with_pca_lr")
        without_feats = _coef_vars(skip_result, "no_pca_lr")
        # with-step: PCA components only
        assert with_feats == ["PC1", "PC2", "PC3"], with_feats
        # without-step: the raw numeric predictors (no PC* present)
        assert all(not f.startswith("PC") for f in without_feats), without_feats
        assert len(without_feats) >= 5, without_feats
        # the skip genuinely DROPS the stage -> feature sets are disjoint/different
        assert set(with_feats) != set(without_feats)
        assert set(with_feats).isdisjoint(set(without_feats))

    def test_fitted_vectors_differ(self, skip_result):
        f_with = _fitted_train(skip_result, "with_pca_lr")
        f_without = _fitted_train(skip_result, "no_pca_lr")
        assert f_with and f_without
        assert len(f_with) != len(f_without) or not np.allclose(
            np.array(f_with), np.array(f_without)
        )
