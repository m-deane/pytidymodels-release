"""Phase 3 (feature-engineering walkthrough) — 2026-04-19 findings regressions.

One test per finding that landed in
``.claude_plans/dashboard_phase_3_findings_2026-04-19.md``. Scope: backend
schema corrections only. Frontend regressions live in
``react-dashboard/frontend/src/utils/__tests__/codeGeneratorSelectors.test.ts``.
"""

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def test_c_p3_2_step_detect_regime_schema_matches_library():
    """C-P3-2: backend schema for step_detect_regime must use the param names
    py_recipes.steps.step_regime.StepDetectRegime actually accepts.

    Library: model / n_bkps / penalty / min_size.
    Schema before the fix: method / n_changepoints / pen / min_segment_size
    (ruptures-native names that don't round-trip into py_recipes).
    """
    pytest.importorskip("fastapi")
    from api.routes.recipes import STEP_DEFINITIONS

    step = STEP_DEFINITIONS["step_detect_regime"]
    param_names = set(step.params.keys())

    # Library accepts these
    assert "model" in param_names, "step_detect_regime schema missing `model`"
    assert "n_bkps" in param_names, "step_detect_regime schema missing `n_bkps`"
    assert "penalty" in param_names, "step_detect_regime schema missing `penalty`"
    assert "min_size" in param_names, "step_detect_regime schema missing `min_size`"

    # Library does NOT accept these aliases
    assert (
        "method" not in param_names
    ), "step_detect_regime schema must not advertise `method` — library uses `model`"
    assert "n_changepoints" not in param_names
    assert "pen" not in param_names
    assert "min_segment_size" not in param_names

    # Sanity check on the default model.
    assert step.params["model"].get("default") == "l2"


def test_c_p3_4_step_lag_schema_uses_lags_plural():
    """C-P3-4: backend step_lag schema must use `lags` (library name), not `lag`.

    The executor keeps a `lag` → `lags` fallback for legacy payloads but the
    advertised schema needs to match py_recipes.Recipe.step_lag(..., lags=[...]).
    """
    pytest.importorskip("fastapi")
    from api.routes.recipes import STEP_DEFINITIONS

    step = STEP_DEFINITIONS["step_lag"]
    assert "lags" in step.params, "step_lag schema must advertise `lags` (plural)"
    # Default still an int list.
    assert step.params["lags"].get("default") == [1]
    # `lag` (singular) still accepted by the executor is fine — but it must
    # not be the only name in the public schema.


def test_c_p3_4_time_series_features_template_uses_lags():
    """C-P3-4: the built-in ``time_series_features`` recipe template must use
    the library name `lags` in its params payload so round-trip through
    /api/recipes/validate doesn't warn 'Parameter lags is not defined'."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)
    resp = client.get("/api/recipes/templates")
    assert resp.status_code == 200
    templates = resp.json()

    tmpl = next(t for t in templates if t["id"] == "time_series_features")
    lag_step = next(s for s in tmpl["steps"] if s["type"] == "step_lag")

    assert (
        "lags" in lag_step["params"]
    ), "time_series_features template must use `lags` key, not legacy `lag`"
    assert lag_step["params"]["lags"] == [1, 7, 14]
    assert (
        "lag" not in lag_step["params"]
    ), "template must not ship with both `lag` and `lags` — keep just the library name"


def test_h_p3_2_data_quality_returns_per_group_outliers_when_group_col_set(tmp_path):
    """H-P3-2: /api/data/quality must surface per_group_outliers when group_col
    is supplied. Phase 3 observed that responses with/without group_col looked
    identical at the column level — the D1 M5 fix computes per-group counts
    but the agent couldn't see them."""
    import pandas as pd
    import json

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app
    from config import settings

    # Build a tiny grouped fixture with a known outlier pattern per group.
    fixture = pd.DataFrame(
        {
            "country": ["A"] * 10 + ["B"] * 10,
            "value": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000] + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        }
    )
    file_id = "test-h-p3-2"
    csv_path = settings.UPLOAD_DIR / f"{file_id}.csv"
    meta_path = settings.UPLOAD_DIR / f"{file_id}.meta.json"
    try:
        fixture.to_csv(csv_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "file_id": file_id,
                    "filename": "fixture_h_p3_2.csv",
                    "size_bytes": csv_path.stat().st_size,
                    "rows": len(fixture),
                    "columns": list(fixture.columns),
                }
            ),
            encoding="utf-8",
        )

        client = TestClient(app)

        # Without group_col: per_group_outliers should be absent/None.
        resp = client.post(
            "/api/data/quality",
            json={"file_id": file_id},
        )
        assert resp.status_code == 200, resp.text
        col_value = next(c for c in resp.json()["columns"] if c["column"] == "value")
        assert col_value.get("per_group_outliers") in (
            None,
            {},
        ), "per_group_outliers must be null when group_col is not supplied"

        # With group_col: the field must be present with one entry per group.
        resp_g = client.post(
            "/api/data/quality",
            json={"file_id": file_id, "group_col": "country"},
        )
        assert resp_g.status_code == 200, resp_g.text
        col_value_g = next(c for c in resp_g.json()["columns"] if c["column"] == "value")
        pgo = col_value_g.get("per_group_outliers")
        assert pgo is not None, (
            "per_group_outliers must be populated when group_col is supplied " "(M5 / H-P3-2)"
        )
        assert set(pgo.keys()) == {
            "A",
            "B",
        }, f"per_group_outliers must have one entry per group; got {pgo}"
        # Group A has a clear outlier (1000); group B is uniform.
        assert pgo["A"] >= 1
        assert pgo["B"] == 0
    finally:
        csv_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)


def test_m_p3_4_validator_accepts_library_canonical_selector_names():
    """M-P3-4: /api/recipes/validate must accept the library-canonical
    selector names (`all_numeric_predictors`, `all_nominal_predictors`,
    `all_outcomes`) in addition to the legacy backend shorthand
    (`all_numeric`, `all_nominal`).
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # Library-canonical name — previously rejected as "invalid selector type".
    resp = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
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
    assert resp.status_code == 200, resp.text
    body = resp.json()
    error_str = "\n".join(body.get("errors", []))
    assert (
        "invalid selector type" not in error_str
    ), f"Validator rejected canonical `all_numeric_predictors`: {error_str}"

    # Legacy shorthand must still validate (backward compat).
    resp_legacy = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_normalize",
                    "columns": {"type": "all_numeric"},
                    "params": {},
                },
            ],
        },
    )
    assert resp_legacy.status_code == 200, resp_legacy.text
    error_str_legacy = "\n".join(resp_legacy.json().get("errors", []))
    assert "invalid selector type" not in error_str_legacy


def test_m_p3_4_normalize_selector_type_helper():
    """Unit test for the shorthand→canonical mapping + unknown rejection."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import normalize_selector_type

    # Canonicals pass through.
    assert normalize_selector_type("all_numeric_predictors") == "all_numeric_predictors"
    assert normalize_selector_type("all_nominal_predictors") == "all_nominal_predictors"
    assert normalize_selector_type("all_outcomes") == "all_outcomes"
    assert normalize_selector_type("all_predictors") == "all_predictors"
    assert normalize_selector_type("specific") == "specific"

    # Shorthand maps to canonical.
    assert normalize_selector_type("all_numeric") == "all_numeric_predictors"
    assert normalize_selector_type("all_nominal") == "all_nominal_predictors"

    # Unknown returns None.
    assert normalize_selector_type("all_doubles") is None
    assert normalize_selector_type("") is None
    assert normalize_selector_type(None) is None
    assert normalize_selector_type(123) is None


def _write_results_file(job_id: str, results: dict) -> "Path":  # type: ignore[name-defined]
    """Persist a minimal results JSON for a given job_id and return its path.
    Matches the single-file shape loaded by api.routes.results._load_results."""
    import json as _json
    from config import settings

    path = settings.RESULTS_DIR / f"{job_id}.json"
    path.write_text(_json.dumps(results), encoding="utf-8")
    return path


def test_h_p3_3_summary_emits_cv_alias_when_cv_rows_present():
    """H-P3-3: /summary must emit cv_{split}_{metric} alias keys for CV-origin
    rows so the raw `{split}_{metric}` stays the final-fit value and callers
    can distinguish. Phase 3 found summary.train_rmse disagreed with
    stats.rmse@split=train because CV-reassembly rows overwrote the final-fit
    train rows in the pivot.
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    job_id = "test-h-p3-3-cv-alias"
    # Mixed stats: final-fit train/test + CV row with DIFFERENT value.
    results = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "model_id": "m1",
                "model": "linear_reg",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "train",
                "value": 77.46,
            },
            {
                "model_id": "m1",
                "model": "linear_reg",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "test",
                "value": 120.0,
            },
            {
                "model_id": "m1",
                "model": "linear_reg",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "cv",
                "value": 106.54,
            },
        ],
        "metadata": {"tuning_method": "none"},
    }
    path = _write_results_file(job_id, results)

    try:
        client = TestClient(app)
        resp = client.get(f"/api/results/{job_id}/summary")
        assert resp.status_code == 200, resp.text
        rows = resp.json()
        assert len(rows) == 1
        row = rows[0]

        # Raw train_rmse must be the final-fit value, NOT the CV value.
        assert row.get("train_rmse") == 77.46
        assert row.get("test_rmse") == 120.0
        # cv_rmse is still emitted (backward compat).
        assert row.get("cv_rmse") == 106.54
        # The new cv_cv_rmse alias lets callers see CV-origin explicitly.
        assert row.get("cv_cv_rmse") == 106.54
    finally:
        path.unlink(missing_ok=True)
        # Clear cache to avoid bleed between tests.
        pytest.importorskip("fastapi")
        from api.routes.results import _results_cache

        _results_cache.pop(job_id, None)


def test_h_p3_3_summary_source_cv_marks_cv_alias():
    """If a row has source='cv' with split='train' (resample reassembly),
    the raw train_rmse stays the non-CV value and a cv_train_rmse alias is
    emitted."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    job_id = "test-h-p3-3-source-cv"
    results = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "train",
                "value": 77.46,
            },
            {
                "model_id": "m1",
                "wflow_id": "w1",
                "group": "Algeria",
                "metric": "rmse",
                "split": "train",
                "value": 106.54,
                "source": "cv",
            },
        ],
        "metadata": {"tuning_method": "none"},
    }
    path = _write_results_file(job_id, results)

    try:
        client = TestClient(app)
        resp = client.get(f"/api/results/{job_id}/summary")
        assert resp.status_code == 200
        row = resp.json()[0]
        assert row["train_rmse"] == 77.46
        assert row["cv_train_rmse"] == 106.54
    finally:
        path.unlink(missing_ok=True)
        pytest.importorskip("fastapi")
        from api.routes.results import _results_cache

        _results_cache.pop(job_id, None)


def test_c_p3_4_step_lag_executor_accepts_both_names():
    """C-P3-4: the executor must keep accepting the legacy `lag` key so
    existing saved workflows stay executable."""
    pytest.importorskip("fastapi")
    from api.routes.recipes import _apply_step_to_recipe
    from py_recipes import Recipe

    base = Recipe("y ~ x")

    # Preferred (new) name — library signature.
    out_new = _apply_step_to_recipe(base, "step_lag", ["x"], {"lags": [1, 2]})
    assert out_new is not None

    # Legacy name still wired through.
    out_legacy = _apply_step_to_recipe(base, "step_lag", ["x"], {"lag": [1, 2]})
    assert out_legacy is not None


def test_l_p3_1_upload_tags_outcome_role_for_domain_target_names():
    """L-P3-1: the upload response must tag common outcome/target column
    names with `suggested_role='outcome'` so clients of /api/data/upload
    don't have to wait for the roles-endpoint re-inference (which only fires
    on the Build page). Phase 3 walkthrough observed `refinery_kbd` came
    back tagged `"predictor"` — the test dataset's clearly-numeric target.

    The heuristic must match the frontend's regex in
    DataUploadSection.tsx::autoDetectColumnRoles (/sales|target|value|
    revenue|count|amount/i) while extending it for domain-specific names
    (``kbd``, ``gwh``, ``mwh``, ``demand``, ...).
    """
    import pandas as pd

    pytest.importorskip("fastapi")
    from api.routes.data import _analyze_columns

    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=5, freq="D"),
            "country": ["A"] * 5,
            "refinery_kbd": [1.1, 2.0, 3.3, 4.0, 5.5],  # target — numeric
            "brent": [50.0, 51.0, 52.0, 53.0, 54.0],
        }
    )
    cols = {c.name: c for c in _analyze_columns(df)}

    # Target must be detected as outcome (not predictor).
    assert (
        cols["refinery_kbd"].suggested_role == "outcome"
    ), f"refinery_kbd must be flagged outcome (was {cols['refinery_kbd'].suggested_role})"
    # Regular predictor untouched.
    assert cols["brent"].suggested_role == "predictor"
    assert cols["date"].suggested_role == "date"
    assert cols["country"].suggested_role == "group"


def test_l_p3_1_outcome_heuristic_matches_frontend_regex_tokens():
    """Every token in the frontend regex (sales / target / revenue / count /
    amount) still classifies a numeric column as outcome. Pins the backend
    heuristic to the frontend one so they don't drift."""
    import pandas as pd

    pytest.importorskip("fastapi")
    from api.routes.data import _analyze_columns

    for col_name in ("sales", "monthly_revenue", "unit_count", "order_amount"):
        df = pd.DataFrame({col_name: [1.0, 2.0, 3.0]})
        cols = {c.name: c for c in _analyze_columns(df)}
        assert (
            cols[col_name].suggested_role == "outcome"
        ), f"{col_name} should be tagged outcome (frontend regex parity)"


def test_m_p3_3_unknown_param_with_non_default_value_is_error():
    """M-P3-3: the validator previously returned valid:true + a warning
    ("Parameter 'X' is not defined and will be ignored") for any unknown
    param. When the user supplies a non-default VALUE for that unknown
    param (e.g. a custom lag list on a step that doesn't accept lags), the
    silent-drop hid the fact that the library call would use defaults.

    Now: unknown param + non-trivial value → ERROR (valid:false).
    Unknown param + empty/null/trivial value → still a WARNING.
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # (a) Unknown param with a concrete, non-default value → valid:false + error.
    resp = client.post(
        "/api/recipes/validate",
        json={
            "name": "t",
            "formula": "y ~ .",
            "steps": [
                {
                    "type": "step_normalize",
                    "columns": {"type": "all_numeric_predictors"},
                    "params": {"bogus_param": 42},
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["valid"] is False, f"Unknown param with value must produce valid:false; got {body}"
    error_str = "\n".join(body.get("errors", []))
    assert (
        "bogus_param" in error_str
    ), f"Error message must name the unknown param; got: {error_str}"
    assert (
        "42" in error_str
    ), f"Error message must echo the supplied value so the user can fix it; got: {error_str}"


def test_m_p3_3_unknown_param_with_empty_value_still_warning():
    """Empty/None/blank values for unknown params stay as warnings — they
    can't silently change behaviour."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    for trivial_value in (None, "", "   ", [], {}):
        resp = client.post(
            "/api/recipes/validate",
            json={
                "name": "t",
                "formula": "y ~ .",
                "steps": [
                    {
                        "type": "step_normalize",
                        "columns": {"type": "all_numeric_predictors"},
                        "params": {"bogus_param": trivial_value},
                    },
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Trivial-value unknown params must stay warnings (not escalate).
        assert body["valid"] is True, (
            f"Trivial unknown param value {trivial_value!r} must stay a warning, "
            f"got errors: {body.get('errors')}"
        )
        warn_str = "\n".join(body.get("warnings", []))
        assert (
            "bogus_param" in warn_str
        ), f"Warning must still name the unknown param; got warnings: {warn_str}"


def test_m_p3_3_error_message_is_actionable():
    """The error message must help the user fix the problem — name the
    step number, step type, and param name. (No regression if someone
    trims the error to something generic.)"""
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
                    "type": "step_normalize",
                    "columns": {"type": "all_numeric_predictors"},
                    "params": {},
                },
                {
                    "type": "step_dummy",
                    "columns": {"type": "all_nominal_predictors"},
                    "params": {"legacy_threshold": 0.01},
                },
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    error = "\n".join(body["errors"])
    assert "Step 2" in error  # step number (1-indexed)
    assert "step_dummy" in error
    assert "legacy_threshold" in error


def test_l_p3_1_outcome_heuristic_rejects_non_numeric_names():
    """Only numeric columns should get `outcome` — a string column named
    ``revenue_label`` is still a predictor."""
    import pandas as pd

    pytest.importorskip("fastapi")
    from api.routes.data import _analyze_columns

    df = pd.DataFrame({"revenue_label": ["hi", "lo", "hi"]})
    cols = {c.name: c for c in _analyze_columns(df)}
    # Low cardinality string → predictor (legacy rule), not outcome.
    assert cols["revenue_label"].suggested_role == "predictor"
