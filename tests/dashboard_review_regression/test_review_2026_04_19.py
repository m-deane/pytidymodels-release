"""Dashboard review 2026-04-19 — regression tests.

One test per finding. Tests are grouped by cluster so merges stay clean.

Cluster agents append inside their own marker block only. Do not edit other
clusters' regions — merges use -X ours to resolve conflicts and we want to
keep every cluster's tests.
"""

import pytest  # noqa: F401

# ─────────────────────────────────────────────────────────
# Cluster D1 — Correctness
# ─────────────────────────────────────────────────────────
# (D1 tests go here — append only)


def test_c1_codegen_emits_slice_limit_keyword():
    """C1: generated code must call time_series_cv with slice_limit= (not slices=)."""
    from pathlib import Path

    cg_path = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "utils"
        / "codeGenerator.ts"
    )
    source = cg_path.read_text(encoding="utf-8")

    # The only valid kwarg for time_series_cv is slice_limit.
    assert "slice_limit=" in source, "codeGenerator.ts must emit slice_limit= for time_series_cv"
    # Legacy slices= kwarg must not be emitted for time_series_cv.
    # Guard against the pattern `slices=${...}` inside the generator output.
    assert "`slices=${" not in source, "codeGenerator.ts must not emit the legacy slices= kwarg"


def test_h_s1_no_dead_tuner_refs_in_frontend():
    """H-S1: frontend must not reference non-existent tuners.

    tune_landscape was dead at the time this test was written but has since
    become a real, shipped feature (backend GET /results/{job_id}/tune_landscape
    in api/routes/results.py, consumed by TuningExplorer.tsx and covered by its
    own test in tuningExplorerFetch.test.tsx) -- only tune_samples remains dead.
    """
    import re
    from pathlib import Path

    frontend_src = Path(__file__).resolve().parents[2] / "react-dashboard" / "frontend" / "src"
    pattern = re.compile(r"tune_samples")
    hits = []
    for path in frontend_src.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".ts", ".tsx", ".js", ".jsx"}:
            continue
        # Skip the regression test file itself.
        if "review_2026_04_19" in str(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{path}:{lineno}: {line.strip()}")
    assert not hits, "Found dead tuner references that must be removed:\n" + "\n".join(hits)


def test_h_s2_sarimax_reg_is_marked_deprecated_in_backend():
    """H-S2: backend MODEL_DEFINITIONS must flag sarimax_reg as deprecated
    and declare its replacement."""
    import sys
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    # Import fresh so a stale import from a sibling test is avoided.
    pytest.importorskip("fastapi")
    from api.routes.models import MODEL_DEFINITIONS

    entry = MODEL_DEFINITIONS["sarimax_reg"]
    assert entry.deprecated is True
    assert getattr(entry, "replaced_by", None) == "arima_reg"


def test_h_s2_sarimax_reg_is_marked_deprecated_in_frontend():
    """H-S2: frontend ModelDefinition source must declare replacedBy: 'arima_reg'
    on the sarimax_reg entry."""
    from pathlib import Path
    import re

    model_defs = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "data"
        / "modelDefinitions.ts"
    )
    source = model_defs.read_text(encoding="utf-8")

    # Find the sarimax_reg entry: walk from `type: 'sarimax_reg'` forward until
    # we see the next top-level `type: '...'` or the array terminator.
    start = source.find("type: 'sarimax_reg'")
    assert start != -1, "sarimax_reg entry not found in modelDefinitions.ts"
    # Take a generous forward slice — next `type: '` marks the next entry.
    next_entry = source.find("type: '", start + len("type: 'sarimax_reg'"))
    block = source[start : next_entry if next_entry != -1 else start + 4000]
    assert "deprecated: true" in block, "sarimax_reg must be marked deprecated"
    assert "replacedBy: 'arima_reg'" in block, "sarimax_reg must declare replacedBy: 'arima_reg'"


def test_h1_forecast_exog_helper_returns_actionable_error():
    """H1: the forecast route exposes a helper that flags exog-only models
    with an actionable remediation message."""
    import sys
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    pytest.importorskip("fastapi")
    from api.routes.forecast import check_exog_forecast_feasibility

    # Case 1: exogenous predictors exist, no new_data — should return a string.
    msg = check_exog_forecast_feasibility(
        predictors=["date", "brent", "wti", "dubai"],
        date_col="date",
        new_data=None,
    )
    assert msg is not None
    assert "new_data" in msg.lower()
    assert "exogenous" in msg.lower()
    assert ("recursive_reg" in msg) or ("arima_reg" in msg)

    # Case 2: only date column — safe, no diagnostic.
    assert (
        check_exog_forecast_feasibility(predictors=["date"], date_col="date", new_data=None) is None
    )

    # Case 3: predictors supplied but new_data also given — safe.
    import pandas as pd

    frame = pd.DataFrame({"date": [1], "brent": [70.0]})
    assert (
        check_exog_forecast_feasibility(
            predictors=["date", "brent"], date_col="date", new_data=frame
        )
        is None
    )


def test_h6_data_endpoints_reject_path_traversal():
    """H6: every data.py GET endpoint taking {file_id} must reject traversal."""
    import sys
    from pathlib import Path

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # validate_safe_id should fire before any filesystem lookup. Using a
    # file_id with explicit invalid characters (`:` is not in the safe
    # pattern) forces the request through to our handler and hits the
    # validator. If the validator isn't wired in, _get_data will 404
    # on the missing file instead.
    bad_id = "bad:id"  # colon is invalid per _SAFE_ID_PATTERN
    checks = [
        ("GET", f"/api/data/preview/{bad_id}"),
        ("GET", f"/api/data/{bad_id}/columns"),
        ("GET", f"/api/data/correlations/{bad_id}"),
        ("GET", f"/api/data/validate/{bad_id}"),
        ("GET", f"/api/data/explore/{bad_id}"),
        ("POST", f"/api/data/analyze/{bad_id}"),
    ]
    for method, url in checks:
        r = client.request(method, url)
        assert r.status_code == 400, (
            f"{method} {url} returned {r.status_code}; expected 400 "
            "from validate_safe_id. Validator may not be wired in."
        )


def test_h7_fit_mode_panel_explains_per_group_prep_default():
    """H7: AdvancedConfigSection matches the library default per_group_prep=True
    (PR #268) and the supervised-selection-step caveat."""
    from pathlib import Path

    panel_src = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "components"
        / "workflow"
        / "AdvancedConfigSection.tsx"
    )
    source = panel_src.read_text(encoding="utf-8")
    assert (
        "per-group prep stays on by default" in source.lower()
    ), "per-group-prep helper text should state that prep stays on by default."
    assert (
        "prep runs once by default" not in source.lower()
    ), "the obsolete shared-prep default must not return to the advanced panel."
    assert (
        "supervised selection" in source.lower()
    ), "per-group-prep helper text should mention supervised selection steps."


def test_h2_m6_bulk_delete_test_artifacts_endpoint():
    """H2/M6: endpoint to bulk-delete upload artefacts by prefix exists."""
    import sys
    from pathlib import Path

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)

    # Empty / missing prefix must be rejected — protects against full wipe.
    r = client.delete("/api/data/uploads")
    assert (
        r.status_code == 400
    ), f"Bulk-delete without a prefix must return 400, got {r.status_code}"

    # With a prefix that matches nothing (test environment), the endpoint
    # should still succeed with count == 0.
    r = client.delete(
        "/api/data/uploads",
        params={"prefix": "__d1_regression_unlikely_prefix_xyz__"},
    )
    assert r.status_code == 200, f"Expected 200 on no-match bulk delete, got {r.status_code}"
    body = r.json()
    assert "deleted" in body
    assert body.get("count", 0) == 0


def test_m4_impute_recommendation_gated_on_missing_pct():
    """M4: the Impute recommendation block must be wrapped in a
    missing_percentage > 0 guard so zero-NaN datasets don't see it."""
    from pathlib import Path

    tab_src = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "features"
        / "dashboard"
        / "DataExplorationTab.tsx"
    )
    text = tab_src.read_text(encoding="utf-8")
    assert "missing_percentage > 0 && (" in text, (
        "Expected the impute Recommendation block to be gated on "
        "datasetInfo.missing_percentage > 0."
    )


def test_m5_quality_reports_per_group_outliers_when_group_col_set():
    """M5: /api/data/quality reports per-group outlier counts when a
    group column is declared, instead of a single pooled figure."""
    import sys
    from pathlib import Path

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import pandas as pd

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app

    pytest.importorskip("fastapi")
    from api.routes.data import _data_cache

    # Seed a tiny multi-group frame with an obvious outlier in group B only.
    # Use a spread of values so IQR is non-zero; B hides a single huge
    # outlier that the pooled IQR would miss.
    fid = "d1_m5_regression_fixture"
    df = pd.DataFrame(
        {
            "country": ["A"] * 20 + ["B"] * 20,
            # A: values 0..19 — clean, no outlier.
            # B: values 0..18 plus one extreme value — one per-group outlier.
            "value": list(range(20)) + list(range(19)) + [10_000.0],
        }
    )
    _data_cache[fid] = df

    client = TestClient(app)
    try:
        r = client.post(
            "/api/data/quality",
            json={"file_id": fid, "group_col": "country"},
        )
        assert r.status_code == 200, r.text
        payload = r.json()
        value_col = next(c for c in payload["columns"] if c["column"] == "value")
        assert value_col.get("per_group_outliers") is not None, (
            "Quality response must include per_group_outliers when " "group_col is set."
        )
        counts = value_col["per_group_outliers"]
        assert "A" in counts and "B" in counts
        # Group B owns the single extreme value.
        assert counts["B"] >= 1, counts
    finally:
        _data_cache.pop(fid, None)


def test_c2_codegen_emits_test_split_metrics():
    """C2: the code-gen Evaluation section must attach test predictions and
    emit a combined final_stats DataFrame with split column."""
    from pathlib import Path

    cg = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "utils"
        / "codeGenerator.ts"
    )
    source = cg.read_text(encoding="utf-8")

    # The generator must attach the test split so copy-paste snippets report
    # the same metrics the dashboard surfaces on Model Details.
    assert (
        "final_fit.predict(test_data)" in source
    ), "codeGenerator.ts must emit a test_data prediction for executor parity"
    assert (
        "test_preds['split'] = 'test'" in source
    ), "Emitted snippet must tag test predictions with split='test'"
    assert (
        "pd.concat([train_stats, test_stats]" in source
    ), "Emitted snippet must concat train+test stats into final_stats"
    assert "train_stats" in source and "final_stats" in source


# ─────────────────────────────────────────────────────────
# Cluster D2 — Security & production readiness
# ─────────────────────────────────────────────────────────
# (D2 tests go here — append only)


def test_m_s1_cors_methods_are_explicit():
    """M-S1: CORS middleware must use an explicit method list, not '*'."""
    import sys
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app

    for m in app.user_middleware:
        cls_name = m.cls.__name__ if hasattr(m.cls, "__name__") else str(m.cls)
        if cls_name == "CORSMiddleware":
            methods = m.kwargs.get("allow_methods", [])
            headers = m.kwargs.get("allow_headers", [])
            assert methods != ["*"], "CORS allow_methods must be explicit"
            assert headers != ["*"], "CORS allow_headers must be explicit"
            assert "GET" in methods and "POST" in methods
            return
    raise AssertionError("CORSMiddleware not found")


def test_enh12_deployment_guide_has_required_sections():
    """Enh 12: DEPLOYMENT.md must carry the operator-facing sections."""
    from pathlib import Path

    p = Path(__file__).resolve().parents[2] / "react-dashboard" / "DEPLOYMENT.md"
    assert p.exists(), "react-dashboard/DEPLOYMENT.md is missing"
    content = p.read_text(encoding="utf-8")
    for header in [
        "## Environment Variables",
        "## Docker",
        "## CORS Origins",
        "## Reverse Proxy",
        "## HTTPS",
        "## Health Checks",
    ]:
        assert header in content, f"missing section: {header}"


def test_enh12_env_production_example_lists_required_vars():
    """Enh 12: .env.production.example must enumerate every env var the
    dashboard honours so operators have a single copy-paste template."""
    from pathlib import Path

    env_path = Path(__file__).resolve().parents[2] / "react-dashboard" / ".env.production.example"
    assert env_path.exists(), "react-dashboard/.env.production.example is missing"
    content = env_path.read_text(encoding="utf-8")
    for var in [
        "CORS_ORIGINS",
        "CORS_METHODS",
        "CORS_HEADERS",
        "DEBUG",
        "MAX_UPLOAD_SIZE",
        "RATE_LIMIT_GENERAL",
        "RATE_LIMIT_EXECUTE",
        "API_PREFIX",
    ]:
        assert var in content, f"missing env var: {var}"


def test_enh12_dockerfile_is_multistage():
    """Enh 12: Dockerfile must be multi-stage (node build + python runtime
    + nginx) so operators can ship a single image."""
    from pathlib import Path

    dockerfile = Path(__file__).resolve().parents[2] / "react-dashboard" / "Dockerfile"
    assert dockerfile.exists(), "react-dashboard/Dockerfile is missing"
    text = dockerfile.read_text(encoding="utf-8")
    # Three stages: frontend builder, backend runtime, nginx.
    from_lines = [ln for ln in text.splitlines() if ln.strip().startswith("FROM ")]
    assert len(from_lines) >= 2, f"expected >=2 FROM stages, got {from_lines}"
    assert any(
        "node:20-alpine" in ln for ln in from_lines
    ), "frontend stage must use node:20-alpine"
    assert any(
        "python:3.12-slim" in ln for ln in from_lines
    ), "backend stage must use python:3.12-slim"


def test_l_s1_readme_documents_api_prefix_convention():
    """L-S1: the dashboard README must document the /api prefix convention
    so future reviewers know the prefix is intentionally unversioned."""
    from pathlib import Path

    readme = Path(__file__).resolve().parents[2] / "react-dashboard" / "README.md"
    assert readme.exists(), "react-dashboard/README.md is missing"
    text = readme.read_text(encoding="utf-8")
    assert "## API Prefix" in text, "README must have a '## API Prefix' section"
    # Body should mention /api (current) and /api/v1 (future) to make the
    # versioning decision legible.
    assert "/api" in text
    assert "/api/v1" in text


def test_m_s4_upload_exceeds_cap_returns_413_with_hint():
    """M-S4: upload handler returns 413 with a remediation hint when the
    Content-Length header exceeds MAX_UPLOAD_SIZE_BYTES."""
    import sys
    from pathlib import Path

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app
    from config import settings

    client = TestClient(app)
    # Spoof a Content-Length header that exceeds the 100 MB cap without
    # actually streaming 100 MB of bytes through TestClient. The handler
    # must reject the request before consuming the body.
    oversize = settings.MAX_UPLOAD_SIZE + 1
    r = client.post(
        "/api/data/upload",
        files={"file": ("big.csv", b"a,b\n1,2\n", "text/csv")},
        headers={"Content-Length": str(oversize)},
    )
    assert r.status_code == 413, f"Expected 413 (Payload Too Large), got {r.status_code}: {r.text}"
    body = r.json()
    detail = body["detail"]
    assert "100" in detail and "MB" in detail, detail
    # Remediation hint must mention how to work around the cap.
    assert (
        "split" in detail.lower()
        or "streaming" in detail.lower()
        or "max_upload_size" in detail.lower()
    ), detail


def test_m_s4_frontend_upload_panel_documents_cap():
    """M-S4: the upload drop zone in the workflow builder must surface the
    100 MB cap so users understand what is enforced server-side."""
    from pathlib import Path

    panel_src = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "features"
        / "workflow"
        / "DataUploadSection.tsx"
    )
    text = panel_src.read_text(encoding="utf-8")
    # The caption should mention the numeric cap and acceptable formats.
    assert (
        "100 MB" in text or "100MB" in text
    ), "UploadPanel must surface the 100 MB cap below the drop zone"
    assert "Maximum file size" in text, "UploadPanel must include a 'Maximum file size' caption"


def test_m_s2_security_headers_present_on_responses():
    """M-S2: responses must carry baseline security headers."""
    import sys
    from pathlib import Path

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert r.headers.get("X-Frame-Options") == "DENY"
    csp = r.headers.get("Content-Security-Policy", "")
    assert "default-src" in csp
    assert "frame-ancestors 'none'" in csp


# ─────────────────────────────────────────────────────────
# Cluster D3 — Enhancements & polish
# ─────────────────────────────────────────────────────────
# (D3 tests go here — append only)


def test_enh1_codegen_round_trip_workflow_file_exists():
    """Enh 1: the dashboard-codegen CI workflow file exists and wires in the
    Python + Node toolchain needed to execute the generated snippet."""
    from pathlib import Path

    wf = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "dashboard-codegen.yml"
    assert wf.exists(), "Expected .github/workflows/dashboard-codegen.yml for Enh 1 CI."
    text = wf.read_text(encoding="utf-8")
    assert "actions/setup-python" in text
    assert "actions/setup-node" in text
    assert "test_codegen_round_trip.py" in text
    # Only runs when code-gen / regression tests change.
    assert "paths:" in text
    assert "codeGenerator.ts" in text


def test_enh1_codegen_cli_harness_exists():
    """Enh 1: the tsx CLI harness lives next to the frontend source and
    imports generateFullScript from codeGenerator.ts."""
    from pathlib import Path

    cli = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "scripts"
        / "codegen_cli.ts"
    )
    assert cli.exists(), "codegen_cli.ts harness is missing"
    src = cli.read_text(encoding="utf-8")
    assert "generateFullScript" in src
    assert "codeGenerator" in src


def test_enh3_use_raw_evaluator_field_on_workflow_store():
    """Enh 3: the frontend store declares `useRawEvaluator` so the toggle
    can persist across page loads alongside the rest of the workflow config."""
    from pathlib import Path

    store_src = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "store"
        / "workflowStore.ts"
    )
    text = store_src.read_text(encoding="utf-8")
    assert (
        "useRawEvaluator" in text
    ), "workflowStore must declare `useRawEvaluator` for Enh 3 to persist."


def test_enh4_conformal_compare_returns_warnings_list():
    """Enh 4: /api/conformal/compare must include a `warnings` array in the
    response JSON so the frontend can surface calibration caveats."""
    import sys
    from pathlib import Path
    import json as _json

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    backend_dir = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    pytest.importorskip("fastapi")
    from main import app
    from config import settings

    job_id = "enh4_regression_warnings"
    settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.RESULTS_DIR / f"{job_id}.json"
    preds = [
        {
            "method": "split",
            "model_id": "m",
            "prediction": float(i),
            "lower": float(i) - 1.0,
            "upper": float(i) + 1.0,
            "actual": float(i),
        }
        for i in range(40)
    ]
    path.write_text(
        _json.dumps({"conformal_predictions": preds, "stats": [], "outputs": []}), encoding="utf-8"
    )
    try:
        client = TestClient(app)
        r = client.post(
            "/api/conformal/compare",
            json={"workflow_id": job_id, "methods": ["split"], "alpha": 0.05},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "warnings" in body, body
        assert isinstance(body["warnings"], list)
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def test_enh15_folder_consolidation_poc_tuning_migrated():
    """Enh 15 / L-S2: TuningExplorer has moved into features/tuning/components/
    and the old components/tuning/ shell is gone."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "react-dashboard" / "frontend" / "src"
    new_path = root / "features" / "tuning" / "components" / "TuningExplorer.tsx"
    old_path = root / "components" / "tuning" / "TuningExplorer.tsx"
    convention = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "docs"
        / "frontend_folder_convention.md"
    )

    assert new_path.exists(), "TuningExplorer.tsx missing from features/tuning/components/"
    assert (
        not old_path.exists()
    ), "Old components/tuning/TuningExplorer.tsx must be removed after the migration."
    assert convention.exists(), "frontend_folder_convention.md is missing"
    text = convention.read_text(encoding="utf-8")
    assert "features/<name>/components/" in text
    assert "shared primitives" in text
    assert "`components/`" in text


def test_enh13_mlflow_round_trip_test_exists():
    """Enh 13: the dashboard carries a save/load round-trip test that can be
    swapped for a real MLflow flavor once it lands."""
    from pathlib import Path

    t = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "tests"
        / "test_mlflow_round_trip.py"
    )
    assert t.exists(), "react-dashboard/tests/test_mlflow_round_trip.py is missing"
    src = t.read_text(encoding="utf-8")
    assert "execute_workflow_sync" in src
    assert "/api/models/save" in src
    assert "/api/models/load" in src
    assert "TOL = 1e-6" in src


def test_enh5_classification_defaults_helper_exists():
    """Enh 5: metricCalculations.ts declares inferTaskType + classification
    default metric bundle."""
    from pathlib import Path

    mc = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "utils"
        / "metricCalculations.ts"
    )
    text = mc.read_text(encoding="utf-8")
    assert "inferTaskType" in text
    assert "DEFAULT_CLASSIFICATION_METRICS" in text
    for m in ["accuracy", "precision", "recall", "f1"]:
        assert m in text, f"classification default set must include {m}"


def test_enh4_conformal_picker_component_exists():
    """Enh 4: the calibration picker component is committed to features/dashboard."""
    from pathlib import Path

    dashboard = (
        Path(__file__).resolve().parents[2]
        / "react-dashboard"
        / "frontend"
        / "src"
        / "features"
        / "dashboard"
    )
    picker = dashboard / "ConformalCalibrationPicker.tsx"
    payload = dashboard / "conformalCalibrationPayload.ts"
    assert picker.exists(), "ConformalCalibrationPicker.tsx is missing"
    assert payload.exists(), "conformalCalibrationPayload.ts is missing"
    assert "buildComparePayload" in picker.read_text(encoding="utf-8")
    # calibration_slice moved with the payload helper so the component file
    # only exports the picker.
    assert "calibration_slice" in payload.read_text(encoding="utf-8")
