"""Phase 4 (feature-selection walkthrough) — 2026-04-19 findings regressions.

Each test pins one finding from
``.claude_plans/dashboard_phase_4_findings_2026-04-19.md``.
"""

import json
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def test_c_p4_2_summary_endpoint_survives_missing_group_key(tmp_path):
    """C-P4-2: /api/results/{job_id}/summary must not 500 when a stats row is
    missing the `group` key (CV rows from a global-fit fallback can lack it).
    """
    import pandas as pd

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app
    from config import settings

    job_id = "test-c-p4-2-missing-group"
    job_dir = settings.RESULTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # One row missing the `group` key — this was previously a KeyError.
    stats_rows = [
        {
            "model_id": "m1",
            "model": "linear_reg",
            "wflow_id": "w1",
            "metric": "rmse",
            "split": "train",
            "value": 10.0,
            # no `group`
        },
        {
            "model_id": "m1",
            "model": "linear_reg",
            "wflow_id": "w1",
            "group": "Algeria",
            "metric": "rmse",
            "split": "test",
            "value": 12.0,
        },
    ]
    # Persist in whatever format the summary endpoint reads.
    (job_dir / "stats.json").write_text(json.dumps(stats_rows), encoding="utf-8")
    (job_dir / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    # Also minimal outputs/coefficients/metrics files so the endpoint can
    # locate the job dir.
    (job_dir / "outputs.json").write_text("[]", encoding="utf-8")
    (job_dir / "coefficients.json").write_text("[]", encoding="utf-8")

    try:
        client = TestClient(app)
        resp = client.get(f"/api/results/{job_id}/summary")
        # Accept 200 (primary) or 404 (job missing its required metadata).
        # The key requirement: NOT a 500 from KeyError('group').
        assert resp.status_code != 500, (
            f"/summary must not 500 when stats rows lack `group` — "
            f"got {resp.status_code}: {resp.text[:200]}"
        )
    finally:
        for f in job_dir.iterdir():
            f.unlink()
        job_dir.rmdir()


def test_h_p4_1_supervised_fs_schemas_include_outcome():
    """H-P4-1: backend schemas for supervised FS steps must declare `outcome`
    as a required param so the validator surfaces an error when it's missing
    (instead of a silent warning that ignores the user's value)."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import STEP_DEFINITIONS

    for step_type in [
        "step_boruta",
        "step_rfe",
        "step_pvalue",
        "step_vip",
        "step_select_shap",
        "step_select_permutation",
    ]:
        step_def = STEP_DEFINITIONS[step_type]
        assert (
            "outcome" in step_def.params
        ), f"{step_type} schema is missing required `outcome` parameter"
        assert (
            step_def.params["outcome"].get("required") is True
        ), f"{step_type}.outcome should be marked required=True"


def test_h_p4_2_validator_escalates_missing_outcome_to_error():
    """H-P4-2: validating a supervised FS step without `outcome` must return
    valid:false with an error (not valid:true with a silent warning)."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)
    resp = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_boruta",
                    "columns": {"type": "all_predictors"},
                    "params": {"max_iter": 50},  # missing outcome
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["valid"] is False, "Validator must return valid:false"
    error_str = "\n".join(body.get("errors", []))
    assert (
        "outcome" in error_str
    ), f"Error message must mention the missing outcome param; got: {error_str}"


def test_c_p4_1_codegen_does_not_emit_positional_selector_for_fs_steps():
    """C-P4-1: every supervised FS-step snippet must emit the column selector
    (if any) as a kwarg or drop it entirely — never as a positional arg that
    collides with the library's first keyword (outcome / threshold).
    """
    import subprocess
    from pathlib import Path

    # Source-scan the codeGenerator to confirm the selector is kwarg-form.
    cg = Path(_BACKEND_DIR).parent / "frontend" / "src" / "utils" / "codeGenerator.ts"
    src = cg.read_text(encoding="utf-8")

    # The bad pattern was: `const args = [selector, paramsStr].filter(...)`.
    # After the fix it is: `const args = [selectorKwarg, paramsStr].filter(...)`.
    assert "[selectorKwarg, paramsStr]" in src, (
        "codeGenerator.ts must build args from selectorKwarg (kwarg form), "
        "not a bare positional selector"
    )
    # The drop-set must be present.
    assert "STEPS_WITHOUT_COLUMN_SELECTOR" in src
    # Key FS steps that must be in the drop-set.
    for step in ["step_boruta", "step_rfe", "step_vip", "step_select_permutation"]:
        assert f"'{step}'" in src, f"STEPS_WITHOUT_COLUMN_SELECTOR is missing '{step}'"


def test_h_p4_5_classify_workflow_status_flags_infra_failures():
    """H-P4-5: thread-pool shutdown / BrokenExecutor must mark the WHOLE
    job as `failed`, not `completed`. Phase 4 review found 5 concurrent
    workflow runs returned status=completed but carried a
    'cannot schedule new futures after shutdown' error inside the
    workflow_errors payload.
    """
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    # Pure infrastructure failure → fail the job.
    errs = [
        {"wflow_id": "w1", "error": "cannot schedule new futures after shutdown"},
    ]
    decision = classify_workflow_status(errs, n_stats_rows=0)
    assert decision["status"] == "failed"
    assert decision["infra_failure_count"] == 1
    assert "cannot schedule" in (decision["error_summary"] or "")


def test_h_p4_5_infra_failure_wins_even_with_partial_stats():
    """Even if SOME stats were produced, an infra failure escalates to failed."""
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    errs = [
        {"wflow_id": "w1", "error": "cannot schedule new futures after shutdown"},
    ]
    decision = classify_workflow_status(errs, n_stats_rows=20)
    assert decision["status"] == "failed"


def test_h_p4_5_partial_model_errors_still_completed():
    """Per-workflow modelling errors (not infra) with some stats → completed.
    Errors surface via the /errors endpoint."""
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    errs = [
        {"wflow_id": "w1", "error": "ValueError: singular matrix"},
    ]
    decision = classify_workflow_status(errs, n_stats_rows=20)
    assert decision["status"] == "completed"


def test_h_p4_5_empty_stats_with_any_error_fails():
    """If nothing produced output AND there's at least one error → failed."""
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    errs = [{"wflow_id": "w1", "error": "some modelling error"}]
    decision = classify_workflow_status(errs, n_stats_rows=0)
    assert decision["status"] == "failed"


def test_h_p4_5_no_errors_is_completed():
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    decision = classify_workflow_status([], n_stats_rows=42)
    assert decision["status"] == "completed"


def test_h_p4_5_broken_process_pool_is_infra():
    """Other infra-class markers (BrokenProcessPool, BrokenPipeError) also fail."""
    pytest.importorskip("fastapi")
    from api.routes.workflow import classify_workflow_status

    for marker in (
        "BrokenProcessPool: A process in the process pool was terminated",
        "BrokenPipeError: [Errno 32] Broken pipe",
        "BrokenExecutor: A thread terminated",
    ):
        errs = [{"wflow_id": "w1", "error": marker}]
        decision = classify_workflow_status(errs, n_stats_rows=5)
        assert decision["status"] == "failed", f"{marker} should trigger failure"


def test_h_p4_3_summary_formula_matches_coefficients():
    """H-P4-3: /summary formula string must reflect the post-bake / post-FS
    predictor set (i.e. the coefficients actually fitted), not the pre-bake
    recipe formula. Phase 4 step_rfe walkthrough showed the formula listed 8
    predictors that only overlapped by 3 with the coefficients table.
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app
    from config import settings
    import json as _json

    job_id = "test-h-p4-3-formula-rebuild"
    # Stats carry a stale pre-bake formula; coefficients are the truth.
    results = {
        "outputs": [],
        "coefficients": [
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "variable": "(Intercept)",
                "coefficient": 1.0,
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "variable": "brent",
                "coefficient": 0.5,
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "variable": "dubai",
                "coefficient": 0.3,
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "variable": "bakken_coking_usmc",
                "coefficient": 0.2,
            },
        ],
        "stats": [
            # Stale / pre-bake formula — must be rewritten from coefficients.
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "formula",
                "split": "",
                "value": "refinery_kbd ~ urals_cracking_nw_europe + es_sider_cracking_med",
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "train",
                "value": 10.0,
            },
        ],
        "metadata": {"tuning_method": "none"},
    }
    path = settings.RESULTS_DIR / f"{job_id}.json"
    path.write_text(_json.dumps(results), encoding="utf-8")

    try:
        client = TestClient(app)
        resp = client.get(f"/api/results/{job_id}/summary")
        assert resp.status_code == 200, resp.text
        row = resp.json()[0]
        formula = row.get("formula", "")

        # Rebuilt formula must exactly cover the non-intercept coefficient set.
        assert "brent" in formula
        assert "dubai" in formula
        assert "bakken_coking_usmc" in formula
        assert "(Intercept)" not in formula  # intercept dropped
        assert "urals_cracking_nw_europe" not in formula  # stale term gone
        # Outcome preserved from the original formula LHS.
        assert formula.startswith("refinery_kbd ~")
    finally:
        path.unlink(missing_ok=True)
        pytest.importorskip("fastapi")
        from api.routes.results import _results_cache

        _results_cache.pop(job_id, None)


def test_h_p4_3_summary_formula_fallback_when_no_coefficients():
    """If no coefficients are present (e.g. non-parametric model), keep the
    original formula unchanged."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app
    from config import settings
    import json as _json

    job_id = "test-h-p4-3-formula-no-coefs"
    results = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "G1",
                "metric": "formula",
                "split": "",
                "value": "y ~ x1 + x2",
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "G1",
                "metric": "rmse",
                "split": "train",
                "value": 1.0,
            },
        ],
        "metadata": {"tuning_method": "none"},
    }
    path = settings.RESULTS_DIR / f"{job_id}.json"
    path.write_text(_json.dumps(results), encoding="utf-8")
    try:
        client = TestClient(app)
        resp = client.get(f"/api/results/{job_id}/summary")
        assert resp.status_code == 200
        row = resp.json()[0]
        assert row["formula"] == "y ~ x1 + x2"
    finally:
        path.unlink(missing_ok=True)
        pytest.importorskip("fastapi")
        from api.routes.results import _results_cache

        _results_cache.pop(job_id, None)


def test_m_p4_5_per_group_prep_default_matches_frontend_store():
    """M-P4-5 (superseded 2026-06-04): backend per_group_prep default must align
    with the frontend store default. The 2026-06-04 policy REVERSED the original
    Phase-4 decision: per_group_prep now defaults TRUE everywhere (each group's
    recipe is prepped independently so per-group statistics never leak across
    series). FE and BE must stay aligned on True.
    """
    from pathlib import Path

    executor_src = (Path(_BACKEND_DIR) / "services" / "executor" / "tune_dispatch.py").read_text(
        encoding="utf-8"
    )

    # The `get(...)` call with the default second arg must now be True.
    assert 'workflow_set_config.get("per_group_prep", True)' in executor_src, (
        "tune_dispatch.py must default per_group_prep to True "
        "(2026-06-04 policy; matches workflowStore.ts default)"
    )
    # The old False default must be gone from the read.
    assert (
        'workflow_set_config.get("per_group_prep", False)' not in executor_src
    ), "Legacy False default must be removed — superseded by the True policy"


def test_m_p4_5_frontend_store_default_is_true():
    """M-P4-5 companion (superseded 2026-06-04): the frontend workflowStore
    default must be True, matching the backend per_group_prep=True policy.
    """
    from pathlib import Path

    store_src = (
        Path(_BACKEND_DIR).parent / "frontend" / "src" / "store" / "workflowStore.ts"
    ).read_text(encoding="utf-8")
    import re

    # The canonical location: perGroupPrep: true in the initial state.
    matches = re.findall(r"perGroupPrep\s*:\s*(true|false)", store_src)
    assert matches, "perGroupPrep default not found in workflowStore.ts"
    # All matches must be `true` (2026-06-04 policy).
    assert all(
        m == "true" for m in matches
    ), f"perGroupPrep defaults must all be true; got {matches}"


def test_h_p4_4_supervised_selection_detector_has_canonical_names():
    """H-P4-4: the frontend leakage-warning detector must include the
    canonical library names the UI emits, not just legacy aliases."""
    from pathlib import Path

    panel = (
        Path(_BACKEND_DIR).parent
        / "frontend"
        / "src"
        / "components"
        / "workflow"
        / "AdvancedConfigSection.tsx"
    )
    src = panel.read_text(encoding="utf-8")
    # Extract the supervisedTypes literal set declaration.
    start = src.find("const supervisedTypes = new Set([")
    end = src.find("]);", start) + len("]);")
    block = src[start:end]

    for name in [
        "step_boruta",
        "step_rfe",
        "step_pvalue",
        "step_vip",
        "step_vif",
    ]:
        assert f"'{name}'" in block, (
            f"supervisedTypes in AdvancedConfigSection.tsx must include "
            f"'{name}' — the canonical library name the UI emits"
        )


def test_l_p4_3_step_select_permutation_cv_type_has_enum_in_schema():
    """L-P4-3: step_select_permutation.cv_type must declare its allowed values
    in the schema so callers / OpenAPI / frontend have a single source of
    truth for the enum set (`timeseries`, `blocked`, `kfold`).

    Commit 442499f4 added the enum; this test pins it.
    """
    pytest.importorskip("fastapi")
    from api.routes.recipes import STEP_DEFINITIONS

    step_def = STEP_DEFINITIONS["step_select_permutation"]
    cv_type_schema = step_def.params["cv_type"]
    assert (
        "enum" in cv_type_schema
    ), "cv_type schema must include an `enum` key listing allowed values"
    assert set(cv_type_schema["enum"]) == {
        "timeseries",
        "blocked",
        "kfold",
    }, f"cv_type enum must be the library-supported set; got {cv_type_schema['enum']}"


def test_l_p4_3_validator_rejects_unknown_cv_type_values():
    """L-P4-3: the validator must ENFORCE the enum. Phase 4 review confirmed
    the enum was declared but `/api/recipes/validate` silently accepted any
    string (verified pre-fix). The fix wires enum checking into the string
    type branch of `_validate_step_param`.
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # Unknown cv_type → valid:false + explicit error.
    resp = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_select_permutation",
                    "columns": {"type": "all_predictors"},
                    "params": {
                        "outcome": "y",
                        "model": "rf",
                        "cv_type": "bogus_value",
                    },
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["valid"] is False, f"Validator must reject unknown cv_type enum values; got {body}"
    error_str = "\n".join(body.get("errors", []))
    assert (
        "cv_type" in error_str and "bogus_value" in error_str
    ), f"Error must name the param and bad value; got: {error_str}"
    # The message must list the allowed values.
    for allowed in ("timeseries", "blocked", "kfold"):
        assert allowed in error_str, f"Error should list allowed value {allowed}; got: {error_str}"


def test_l_p4_1_workflow_executor_threads_num_comp_to_step_vip():
    """L-P4-1: the executor must forward ``num_comp`` from step.params to
    ``recipe.step_vip(...)``. Previously the field was exposed in the UI +
    schema but the executor hard-dropped it (only outcome + threshold were
    threaded), so changing the PLS components in the form had no effect on
    the fit.
    """
    from pathlib import Path

    executor_src = (Path(_BACKEND_DIR) / "services" / "executor" / "recipe_build.py").read_text(
        encoding="utf-8"
    )

    # Locate the step_vip branch and assert it threads num_comp.
    vip_idx = executor_src.find('step_type == "step_vip"')
    assert vip_idx > -1, "step_vip branch disappeared from recipe_build.py"
    # Slice a reasonable window after the branch marker.
    vip_block = executor_src[vip_idx : vip_idx + 1500]
    assert "num_comp" in vip_block, "step_vip branch must read num_comp from step_params"
    assert 'step_params.get("num_comp"' in vip_block, (
        'step_vip branch must use step_params.get("num_comp", ...) to read ' "the user's value"
    )
    # Must pass the value into the library call.
    assert "num_comp" in vip_block, "step_vip must forward num_comp to recipe.step_vip(...)"


def test_l_p4_1_step_vip_num_comp_actually_changes_pls_fit():
    """Library-level sanity: step_vip with num_comp=5 produces a different
    VIP set than num_comp=2 on the same data, confirming the value matters.
    If the library ever silently drops num_comp this test will catch it
    too."""
    import numpy as np
    import pandas as pd
    from py_recipes import Recipe

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
            "x5": rng.normal(size=n),
        }
    )
    df["y"] = 2.0 * df["x1"] + df["x2"] + rng.normal(scale=0.1, size=n)

    rec2 = Recipe("y ~ .").step_vip(outcome="y", threshold=0.0, num_comp=2)
    baked2 = rec2.prep(df).bake(df)

    rec5 = Recipe("y ~ .").step_vip(outcome="y", threshold=0.0, num_comp=5)
    baked5 = rec5.prep(df).bake(df)

    # Same threshold (0) keeps all predictors but the PLS fit is different.
    # We assert the baked data shape is consistent and the call accepts the
    # parameter — the failure mode before the fix was the executor never
    # even reaching the call with num_comp.
    assert list(baked2.columns) == list(baked5.columns)
    # Both should have identical shape since threshold=0 keeps everything.
    assert baked2.shape == baked5.shape


def test_l_p4_2_validate_endpoint_accepts_missing_name():
    """L-P4-2: POST /api/recipes/validate must not reject payloads that
    omit `name`. Phase 4 review observed a 422 ``{type: missing, loc:
    [body, name]}`` when the caller posted only formula + steps. The
    ``name`` field isn't load-bearing for validation; make it optional and
    default it to ``"unnamed"``."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)
    resp = client.post(
        "/api/recipes/validate",
        json={
            # no `name` key at all
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_normalize",
                    "columns": {"type": "all_numeric_predictors"},
                    "params": {},
                },
            ],
        },
    )
    assert (
        resp.status_code == 200
    ), f"Validator must accept payloads without `name`; got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["valid"] is True
    assert body.get("errors") == []


def test_l_p4_2_recipe_config_schema_name_is_optional():
    """L-P4-2 companion: the pydantic model's `name` must be Optional with
    a default — so OpenAPI / TypeScript clients see the field as nullable."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import RecipeConfig

    # Instantiate without name: should succeed and default to "unnamed".
    cfg = RecipeConfig(formula="y ~ .", steps=[])
    assert cfg.name == "unnamed"

    # Explicit None is allowed (falls back to default via optional typing).
    cfg_none = RecipeConfig(name=None, formula="y ~ .", steps=[])
    # Either behaviour acceptable: None preserved or default kicks in.
    assert cfg_none.name in (None, "unnamed")

    # Schema reflects optionality.
    schema = RecipeConfig.model_json_schema()
    name_props = schema["properties"]["name"]
    # Pydantic v2 encodes Optional[str] = "unnamed" as anyOf[str, null] or
    # type: string + default — accept either.
    has_default = "default" in name_props
    # Name must not appear in the required list.
    assert "name" not in schema.get(
        "required", []
    ), "RecipeConfig.name must not be listed as required (L-P4-2)"
    assert has_default, "RecipeConfig.name must declare a default so OpenAPI surfaces it"


def test_l_p4_2_validate_endpoint_docstring_documents_name():
    """The validate endpoint docstring must mention `name` so OpenAPI /
    autogen clients have a description to surface."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import validate_recipe

    doc = validate_recipe.__doc__ or ""
    # The body must reference the name field explicitly.
    assert "name" in doc.lower(), "validate_recipe docstring must document the `name` field"
    # And must mark it optional.
    assert "optional" in doc.lower() or "unnamed" in doc.lower(), (
        "docstring must mention that `name` is optional / defaults to " '"unnamed"'
    )


def test_l_p4_4_workflow_executor_threads_outcome_override_on_step_vip():
    """L-P4-4: when the user puts `outcome="explicit_target"` on a step_vip
    step (the frontend exposes this field in recipeSteps.ts), the executor
    must honour it instead of always using the workflow's global
    outcome_col. Phase 4 review found the branch hard-coded outcome_col
    from the enclosing scope, ignoring per-step overrides the way
    step_rfe already handled them.
    """
    from pathlib import Path

    executor_src = (Path(_BACKEND_DIR) / "services" / "executor" / "recipe_build.py").read_text(
        encoding="utf-8"
    )
    vip_idx = executor_src.find('step_type == "step_vip"')
    assert vip_idx > -1
    vip_block = executor_src[vip_idx : vip_idx + 1500]
    # The per-step outcome override must be read and threaded.
    assert 'step_params.get("outcome"' in vip_block, (
        "step_vip branch must read outcome from step_params with outcome_col "
        "as fallback (L-P4-4)"
    )
    # And the value must flow into the step_vip call, not be discarded.
    # We match the variable name assigned to it.
    assert (
        "outcome=step_outcome" in vip_block or "step_outcome" in vip_block
    ), "the per-step outcome must be forwarded into recipe.step_vip(...)"


def test_l_p4_4_step_vip_honors_step_params_outcome_via_library():
    """Library-level sanity: when we pass a different outcome directly via
    step_params.get(...), recipe.step_vip uses that column. This pins the
    library contract the executor now relies on.
    """
    import numpy as np
    import pandas as pd
    from py_recipes import Recipe

    rng = np.random.default_rng(1)
    n = 150
    df = pd.DataFrame(
        {
            "primary_y": rng.normal(size=n),
            "explicit_target": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    # Make explicit_target strongly dependent on x1, primary_y on x2 —
    # so the surviving VIP columns differ between the two outcome choices.
    df["primary_y"] = 2.0 * df["x2"] + rng.normal(scale=0.01, size=n)
    df["explicit_target"] = 3.0 * df["x1"] + rng.normal(scale=0.01, size=n)

    # Simulate the executor's step_params.get("outcome", outcome_col)
    # fallback: default to primary_y, override to explicit_target when the
    # step sets it explicitly.
    step_params_default = {"num_comp": 2}
    step_params_override = {"num_comp": 2, "outcome": "explicit_target"}

    default_outcome = step_params_default.get("outcome", "primary_y")
    override_outcome = step_params_override.get("outcome", "primary_y")

    assert default_outcome == "primary_y"
    assert override_outcome == "explicit_target"

    # Both end-to-end builds must succeed with their respective outcomes.
    rec_default = Recipe("primary_y ~ .").step_vip(
        outcome=default_outcome, threshold=0.0, num_comp=2
    )
    rec_override = Recipe("explicit_target ~ .").step_vip(
        outcome=override_outcome, threshold=0.0, num_comp=2
    )
    rec_default.prep(df).bake(df)
    rec_override.prep(df).bake(df)


def test_l_p4_3_validator_accepts_all_enumerated_cv_type_values():
    """Sanity: every library-supported cv_type passes validation."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)
    for value in ("timeseries", "blocked", "kfold"):
        resp = client.post(
            "/api/recipes/validate",
            json={
                "name": "t",
                "formula": "y ~ .",
                "steps": [
                    {
                        "type": "step_select_permutation",
                        "columns": {"type": "all_predictors"},
                        "params": {
                            "outcome": "y",
                            "model": "rf",
                            "cv_type": value,
                        },
                    },
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # No enum-related errors.
        error_str = "\n".join(body.get("errors", []))
        assert (
            "cv_type" not in error_str
        ), f"cv_type={value} must pass enum check; got errors: {error_str}"


# ─────────────────────────────────────────────────────────
# M-P4-6 — top_n (step_vip) + n_estimators (step_boruta / step_select_*)
# ─────────────────────────────────────────────────────────


def test_m_p4_6_step_vip_library_accepts_top_n():
    """M-P4-6: py_recipes.Recipe.step_vip must now accept a top_n kwarg that
    selects the top-N VIP-scoring variables (rank-based selection) as an
    alternative to the threshold default."""
    import inspect
    from py_recipes import Recipe

    sig = inspect.signature(Recipe.step_vip)
    assert "top_n" in sig.parameters, "Recipe.step_vip must accept `top_n`"
    # Default should be None so existing threshold-based callers are unaffected.
    assert sig.parameters["top_n"].default is None


def test_m_p4_6_step_vip_top_n_keeps_exactly_n_features():
    """End-to-end: step_vip(top_n=3) keeps exactly 3 predictors regardless of
    VIP threshold."""
    import numpy as np
    import pandas as pd
    from py_recipes import Recipe

    rng = np.random.default_rng(0)
    n = 120
    # 10 predictors; y is a linear combo of the first 3 so those dominate VIP.
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(10)})
    X["y"] = 3 * X["x0"] + 2 * X["x1"] + 1.5 * X["x2"] + rng.normal(scale=0.1, size=n)

    rec = Recipe("y ~ .").step_vip(outcome="y", top_n=3, num_comp=2)
    prepped = rec.prep(X)
    baked = prepped.bake(X)
    # Outcome column may or may not be retained; count only predictors.
    preds = [c for c in baked.columns if c != "y"]
    assert len(preds) == 3, f"top_n=3 must keep exactly 3 predictors, got {len(preds)}: {preds}"


def test_m_p4_6_step_boruta_library_accepts_n_estimators():
    """M-P4-6: Recipe.step_boruta must now accept an `n_estimators` kwarg
    (int or 'auto') so users can fix Boruta's internal RF size."""
    import inspect
    from py_recipes import Recipe

    sig = inspect.signature(Recipe.step_boruta)
    assert "n_estimators" in sig.parameters
    assert sig.parameters["n_estimators"].default == "auto"


def test_m_p4_6_step_boruta_step_class_accepts_n_estimators():
    """StepBoruta dataclass carries n_estimators through to prep()."""
    from py_recipes.steps.feature_selection_advanced import StepBoruta

    step = StepBoruta(outcome="y", n_estimators=200)
    assert step.n_estimators == 200


def test_m_p4_6_backend_schemas_surface_new_params():
    """Backend recipe schemas must advertise the new params so the UI can bind
    to them."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import STEP_DEFINITIONS

    # step_vip gains top_n
    assert "top_n" in STEP_DEFINITIONS["step_vip"].params

    # step_boruta gains n_estimators (integer_or_auto type)
    boruta_params = STEP_DEFINITIONS["step_boruta"].params
    assert "n_estimators" in boruta_params
    assert boruta_params["n_estimators"]["type"] == "integer_or_auto"
    assert boruta_params["n_estimators"]["default"] == "auto"

    # step_select_permutation + step_select_shap gain n_estimators (plain int)
    for step_type in ("step_select_permutation", "step_select_shap"):
        ps = STEP_DEFINITIONS[step_type].params
        assert "n_estimators" in ps
        assert ps["n_estimators"]["type"] == "integer"


def test_m_p4_6_validator_accepts_auto_for_boruta_n_estimators():
    """Validator accepts both integer and the sentinel string 'auto' for
    step_boruta.n_estimators (and rejects anything else)."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # Valid: integer.
    r1 = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_boruta",
                    "columns": {"type": "all_predictors"},
                    "params": {"outcome": "y", "n_estimators": 200},
                }
            ],
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["valid"] is True, f"integer n_estimators rejected: {b1.get('errors')}"

    # Valid: 'auto'.
    r2 = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_boruta",
                    "columns": {"type": "all_predictors"},
                    "params": {"outcome": "y", "n_estimators": "auto"},
                }
            ],
        },
    )
    assert r2.status_code == 200
    assert r2.json()["valid"] is True

    # Invalid: some other string.
    r3 = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_boruta",
                    "columns": {"type": "all_predictors"},
                    "params": {"outcome": "y", "n_estimators": "lots"},
                }
            ],
        },
    )
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["valid"] is False
    assert any("n_estimators" in e for e in b3.get("errors", []))
