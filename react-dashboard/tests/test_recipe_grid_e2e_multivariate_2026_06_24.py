"""End-to-end MULTIVARIATE test for the Recipe-grid feature (2026-06-24).

This test proves that the 2x2 Recipe grid discovered upstream
(step_lag lags [[1,2],[1,2,3]] x step_pca num_comp [3,5] -> 4 RecipeConfigs),
crossed with 2 sklearn models, runs cleanly through the dashboard
``WorkflowExecutor`` on REAL multivariate data (``_md/__data/preem.csv``) and
that the four parameter-only-differing recipes produce genuinely DIFFERENT
fitted results.

Three headline guarantees are asserted, all computed from ``execute()`` output:

1. COUNT PARITY -- exactly 4 recipes x 2 models = 8 workflows, and the recipe
   count (4) matches ``count_recipe_combinations`` for the equivalent
   ``StepGroup`` grid [[lag12, lag123], [pca3, pca5]].

2. EVERY workflow is ``status == "completed"`` with a FINITE primary metric
   (train RMSE non-NaN, non-inf) in ``stats``.

3. PARAMETER VARIANTS DIFFER (headline) -- for the same model:
     - num_comp=3 vs num_comp=5 (same lags) -> different train RMSE + fitted vec
     - lags [1,2] vs [1,2,3] (same num_comp) -> different train RMSE
   i.e. the grid is not silently collapsing distinct recipes into one fit.

A second multivariate dataset (european_gas_demand, grouped/nested) runs as a
smoke case.

Per the discovery SETUP, the executor lives at
``react-dashboard/backend/services/workflow_executor.py`` and imports
``services.workflow_executor`` and ``py_rsample.*`` as top-level, so the
``backend`` directory must be on ``sys.path`` BEFORE the import.

KEY wflow_id MAPPING (load-bearing -- from_cross discards config ``name`` and
assigns POSITIONAL ids recipe_1, recipe_2, ... in config order, crossed with
the model_type):

    recipe_1_<model>  -> lags [1,2],   num_comp=3
    recipe_2_<model>  -> lags [1,2],   num_comp=5
    recipe_3_<model>  -> lags [1,2,3], num_comp=3
    recipe_4_<model>  -> lags [1,2,3], num_comp=5
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# repo root is two parents up from react-dashboard/tests/<thisfile>
REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from services.workflow_executor import WorkflowExecutor  # noqa: E402

# count_recipe_combinations is the library function the grid count must match.
from py_workflowsets import count_recipe_combinations  # noqa: E402


PREEM_CSV = REPO / "_md" / "__data" / "preem.csv"
GAS_CSV = REPO / "_md" / "__data" / "european_gas_demand_weather_data.csv"


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------
def _recipe(name, lags, num_comp):
    """A grid-equivalent RecipeConfig the executor accepts.

    PCA BEFORE lag: step_lag introduces leading NaNs and sklearn PCA rejects
    NaN; the executor only auto-appends step_naomit at the END, so PCA-after-lag
    would fail. PCA-first (on raw predictors) then lag is clean.

    Only ``type`` / ``columns`` / ``params`` are read by the executor; ``name``
    labels errors only and is DISCARDED by from_cross(recipes=[LIST]).
    """
    return {
        "name": name,
        "formula": "target ~ .",
        "steps": [
            {
                "type": "step_pca",
                "columns": {"selector": "all_numeric_predictors"},
                "params": {"num_comp": num_comp},
                "enabled": True,
            },
            {
                "type": "step_lag",
                "columns": {"selector": "all_numeric_predictors"},
                "params": {"lags": lags},
                "enabled": True,
            },
        ],
    }


# The 2x2 recipe grid, in POSITIONAL order (drives recipe_1..recipe_4 ids).
GRID_RECIPES = [
    _recipe("lag12_pca3", [1, 2], 3),  # -> recipe_1_*
    _recipe("lag12_pca5", [1, 2], 5),  # -> recipe_2_*
    _recipe("lag123_pca3", [1, 2, 3], 3),  # -> recipe_3_*
    _recipe("lag123_pca5", [1, 2, 3], 5),  # -> recipe_4_*
]

GRID_MODELS = [
    {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
    {
        "name": "rf",
        "model_type": "rand_forest",
        "engine": "sklearn",
        "params": {"trees": 40, "min_n": 3},
    },
]


def _preem_config():
    return {
        "column_roles": {"target": "target", "date": "date"},
        "recipes": GRID_RECIPES,
        "models": GRID_MODELS,
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


# ---------------------------------------------------------------------------
# Execute helpers
# ---------------------------------------------------------------------------
def _run(data_path, config):
    results_dir = Path(tempfile.mkdtemp())
    ex = WorkflowExecutor(
        data_path=str(data_path),
        config=config,
        results_dir=results_dir,
    )
    return ex.execute()


def _rmse_train(result, wfid):
    rows = [
        r
        for r in result["stats"]
        if r.get("wflow_id") == wfid
        and str(r.get("metric")).lower() == "rmse"
        and str(r.get("split", "train")).lower() == "train"
    ]
    assert rows, f"no train rmse row for {wfid}"
    return float(rows[0]["value"])


def _fitted_train(result, wfid):
    return [
        float(o["fitted"])
        for o in result["outputs"]
        if o.get("wflow_id") == wfid and o.get("split") == "train" and o.get("fitted") is not None
    ]


# ---------------------------------------------------------------------------
# Module-scoped fixture: run the preem grid ONCE, reuse across assertions.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def preem_result():
    assert PREEM_CSV.exists(), f"missing dataset: {PREEM_CSV}"
    return _run(PREEM_CSV, _preem_config())


# ===========================================================================
# (1) COUNT PARITY
# ===========================================================================
def test_count_parity_grid_matches_library_and_executor(preem_result):
    """8 workflows == 4 recipes x 2 models, and 4 == count_recipe_combinations."""
    result = preem_result
    assert result["status"] == "completed", result["workflow_errors"]

    # The grid expressed as StepGroups: group1 = {lag12, lag123}, group2 = {pca3, pca5}.
    # count_recipe_combinations multiplies group sizes -> 2 * 2 = 4.
    # Use sentinel option lists of the right CARDINALITY (the function only reads len).
    step_groups = [
        [object(), object()],  # 2 lag alternatives
        [object(), object()],  # 2 num_comp alternatives
    ]
    expected_recipes = count_recipe_combinations(step_groups)
    assert expected_recipes == 4
    assert len(GRID_RECIPES) == expected_recipes

    expected_workflows = expected_recipes * len(GRID_MODELS)
    assert expected_workflows == 8

    # Executor metadata must agree.
    meta = result["metadata"]
    assert meta["n_recipes"] == expected_recipes, meta
    assert meta["n_models"] == len(GRID_MODELS), meta
    assert meta["n_workflows"] == expected_workflows, meta

    # And the realized set of wflow_ids in stats must be exactly the 8 expected.
    wflow_ids = {r.get("wflow_id") for r in result["stats"]}
    models = ["linear_reg", "rand_forest"]
    expected_ids = {f"recipe_{i}_{m}" for i in range(1, 5) for m in models}
    assert expected_ids.issubset(wflow_ids), (
        f"missing wflow_ids: {expected_ids - wflow_ids}; got {sorted(wflow_ids)}"
    )
    # Guard against a silently-collapsed grid: exactly 8 distinct recipe_* ids.
    realized = {w for w in wflow_ids if str(w).startswith("recipe_")}
    assert len(realized) == 8, f"expected 8 workflow ids, got {sorted(realized)}"

    # No errors on the clean preem grid.
    assert result["workflow_errors"] == [], result["workflow_errors"]


# ===========================================================================
# (2) ALL WORKFLOWS COMPLETED with a FINITE primary metric
# ===========================================================================
def test_all_workflows_completed_finite_rmse(preem_result):
    result = preem_result
    assert result["status"] == "completed", result["workflow_errors"]

    models = ["linear_reg", "rand_forest"]
    for i in range(1, 5):
        for m in models:
            wfid = f"recipe_{i}_{m}"
            rmse = _rmse_train(result, wfid)
            assert np.isfinite(rmse), f"{wfid} train rmse not finite: {rmse}"
            assert rmse >= 0.0, f"{wfid} rmse negative: {rmse}"


# ===========================================================================
# (3) PARAMETER VARIANTS DIFFER  (HEADLINE)
# ===========================================================================
def test_num_comp_variants_differ(preem_result):
    """num_comp=3 vs num_comp=5 (same lags [1,2]) -> different fitted results."""
    result = preem_result
    assert result["status"] == "completed", result["workflow_errors"]

    for model in ("linear_reg", "rand_forest"):
        r_pca3 = _rmse_train(result, f"recipe_1_{model}")  # pca=3, lags[1,2]
        r_pca5 = _rmse_train(result, f"recipe_2_{model}")  # pca=5, lags[1,2]
        assert abs(r_pca3 - r_pca5) > 1e-6, (
            f"{model}: num_comp 3 vs 5 produced identical train rmse "
            f"({r_pca3} == {r_pca5}) -- grid not varying num_comp"
        )

    # Stronger: observation-level fitted vectors differ for linear_reg.
    f3 = _fitted_train(result, "recipe_1_linear_reg")
    f5 = _fitted_train(result, "recipe_2_linear_reg")
    assert f3 and f5, "empty fitted vectors"
    differ = (len(f3) != len(f5)) or (not np.allclose(np.asarray(f3), np.asarray(f5)))
    assert differ, "linear_reg fitted vectors identical across num_comp 3 vs 5"


def test_lag_variants_differ(preem_result):
    """lags [1,2] vs [1,2,3] (same num_comp) -> different fitted results."""
    result = preem_result
    assert result["status"] == "completed", result["workflow_errors"]

    for model in ("linear_reg", "rand_forest"):
        # recipe_1 (lags[1,2], pca3) vs recipe_3 (lags[1,2,3], pca3)
        r_lag12 = _rmse_train(result, f"recipe_1_{model}")
        r_lag123 = _rmse_train(result, f"recipe_3_{model}")
        assert abs(r_lag12 - r_lag123) > 1e-6, (
            f"{model}: lags [1,2] vs [1,2,3] (num_comp=3) identical train rmse "
            f"({r_lag12} == {r_lag123})"
        )
        # recipe_2 (lags[1,2], pca5) vs recipe_4 (lags[1,2,3], pca5)
        r2 = _rmse_train(result, f"recipe_2_{model}")
        r4 = _rmse_train(result, f"recipe_4_{model}")
        assert abs(r2 - r4) > 1e-6, (
            f"{model}: lags [1,2] vs [1,2,3] (num_comp=5) identical train rmse "
            f"({r2} == {r4})"
        )


def test_all_four_recipes_distinct_for_linear(preem_result):
    """All 4 recipe variants give 4 distinct train RMSEs for linear_reg.

    This is the strongest no-op guard: if the grid silently collapsed any two
    recipes, two of these RMSEs would coincide.
    """
    result = preem_result
    rmses = [_rmse_train(result, f"recipe_{i}_linear_reg") for i in range(1, 5)]
    for v in rmses:
        assert np.isfinite(v)
    # All pairwise distinct beyond tolerance.
    for a in range(4):
        for b in range(a + 1, 4):
            assert abs(rmses[a] - rmses[b]) > 1e-6, (
                f"recipe_{a + 1} and recipe_{b + 1} produced identical rmse {rmses[a]}"
            )


# ===========================================================================
# SMOKE CASE: second multivariate dataset (european_gas_demand, GROUPED/nested)
# ===========================================================================
@pytest.fixture(scope="module")
def gas_csv_sorted():
    """european_gas_demand pre-sorted globally by date (raw file is group-then-date,
    which initial_time_split rejects). Returns a temp CSV path or None if missing."""
    if not GAS_CSV.exists():
        return None
    df = pd.read_csv(GAS_CSV)
    # date col parsed by the executor loader; sort here on the raw string is fine
    # but parse to be safe for a true chronological global sort.
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "country"]).reset_index(drop=True)
    tmp = Path(tempfile.mkdtemp()) / "european_gas_sorted.csv"
    df.to_csv(tmp, index=False)
    return tmp


def test_smoke_grouped_multivariate_gas(gas_csv_sorted):
    """Grouped/nested grid on european_gas_demand: lags vary x num_comp=2.

    2 numeric predictors (temperature, wind_speed) so PCA max num_comp = 2.
    Vary lags across 2 recipes (kept the same num_comp) crossed with linear_reg.
    Assert completion, finite per-group RMSEs, and that the two lag variants
    differ for at least one group.
    """
    if gas_csv_sorted is None:
        pytest.skip("european_gas_demand_weather_data.csv not present")

    def _gas_recipe(name, lags):
        return {
            "name": name,
            "formula": "gas_demand ~ .",
            "steps": [
                {
                    "type": "step_pca",
                    "columns": {"selector": "all_numeric_predictors"},
                    "params": {"num_comp": 2},
                    "enabled": True,
                },
                {
                    "type": "step_lag",
                    "columns": {"selector": "all_numeric_predictors"},
                    "params": {"lags": lags},
                    "enabled": True,
                },
            ],
        }

    config = {
        "column_roles": {"target": "gas_demand", "date": "date", "group": "country"},
        "recipes": [
            _gas_recipe("lag12", [1, 2]),  # -> recipe_1_*
            _gas_recipe("lag123", [1, 2, 3]),  # -> recipe_2_*
        ],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "nested", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }

    result = _run(gas_csv_sorted, config)
    assert result["status"] == "completed", result["workflow_errors"]

    # Count parity: 2 recipes x 1 model = 2 workflows.
    assert result["metadata"]["n_recipes"] == 2, result["metadata"]
    assert result["metadata"]["n_workflows"] == 2, result["metadata"]

    # Per-group, per-recipe train RMSEs must be finite.
    def _group_rmse(wfid, group):
        rows = [
            r
            for r in result["stats"]
            if r.get("wflow_id") == wfid
            and r.get("group") == group
            and str(r.get("metric")).lower() == "rmse"
            and str(r.get("split", "train")).lower() == "train"
        ]
        return float(rows[0]["value"]) if rows else None

    groups = sorted(
        {r.get("group") for r in result["stats"] if r.get("group") is not None}
    )
    assert groups, "no groups present in stats -- nested fit did not produce per-group rows"

    finite_seen = False
    differ_seen = False
    for g in groups:
        r1 = _group_rmse("recipe_1_linear_reg", g)
        r2 = _group_rmse("recipe_2_linear_reg", g)
        if r1 is not None:
            assert np.isfinite(r1), f"group {g} recipe_1 rmse not finite"
            finite_seen = True
        if r2 is not None:
            assert np.isfinite(r2), f"group {g} recipe_2 rmse not finite"
        if r1 is not None and r2 is not None and abs(r1 - r2) > 1e-6:
            differ_seen = True

    assert finite_seen, "no finite per-group RMSE found"
    assert differ_seen, (
        "lags [1,2] vs [1,2,3] gave identical RMSE for every group -- grid not varying lags"
    )
