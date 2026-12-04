"""Backend PERFORMANCE + CORRECTNESS-INVARIANCE tests for the recipe-grid path
(2026-06-25).

This file locks in the phase-2 backend optimisations measured in
``.claude_plans/perf_recipe_grid_2026-06-25/`` so that a future regression that
re-introduces the slow / memory-heavy serialization path, or that silently
changes the data the executor emits, is caught by the test suite.

It EXTENDS the patterns of the sibling end-to-end test
``test_recipe_grid_e2e_multivariate_2026_06_24.py`` (same executor import via
``react-dashboard/backend`` on ``sys.path``, same ``_recipe`` / ``_config``
shape, same ``preem.csv`` real dataset). It does NOT duplicate that file's
count-parity / variant-differ assertions; those stay where they are.

Three concerns are covered:

(1) SCALE + PERF  (``@pytest.mark.performance``)
    Drive ``WorkflowExecutor.execute()`` at >= 100 recipe x model workflows on
    the 56-row real ``preem.csv`` and assert GENEROUS budgets (not flaky tight
    thresholds):
      - all workflows complete, 0 errors;
      - row counts are sane and stable vs the phase-1 baseline shape;
      - ``save_results()`` (orjson C pass) finishes under a generous absolute
        ceiling and writes a file whose size is within a generous factor of the
        in-memory payload;
      - peak RSS during ``execute()`` does NOT exceed ~1.5x the in-memory result
        size on top of the start-RSS baseline (relative budget, not absolute MB).
    A >= 300-workflow case is marked ``@pytest.mark.slow`` and only asserts it
    completes without OOM / error; it is excluded from the fast gate.

(2) CORRECTNESS-INVARIANCE
    For the fixed 4-recipe x 2-model seeded config, assert that
    ``result["stats"]`` / ``result["coefficients"]`` row counts AND a stable
    digest of the non-forest rows in ``result["outputs"]`` match the committed
    reference snapshot at
    ``.claude_plans/perf_recipe_grid_2026-06-25/reference_result.json``. This is
    the proof that the orjson serialization swap did not change emitted data.
    The digest algorithm is the one that produced the snapshot (sorted rows;
    floats rounded to 8 dp; NaN -> 'nan'; sha256 over key=val), applied to
    every row that is not a ``rand_forest`` fit. ``RandomForestRegressor``
    predictions move across scikit-learn releases even with ``random_state=42``,
    so forest stats are checked with a wide band and forest output rows are
    left out of the digest. ``linear_reg`` stays bit-exact.

(3) PROFILER TARGETS  (``@pytest.mark.performance``)
    Promote ``tests/dashboard/profile_performance.py``'s ``PerformanceProfiler``
    into an assertion: build a REAL results.json with the executor, materialise
    the CSVs the profiler consumes, run its load + processing + leak passes, and
    assert its stated targets (<5 s initial load, <500 MB footprint, <100 MB
    leak) hold against real executor output.
"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pytest

# repo root is two parents up from react-dashboard/tests/<thisfile>
REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from services.workflow_executor import WorkflowExecutor  # noqa: E402

PREEM_CSV = REPO / "_md" / "__data" / "preem.csv"
REFERENCE_JSON = REPO / ".claude_plans" / "perf_recipe_grid_2026-06-25" / "reference_result.json"


# ---------------------------------------------------------------------------
# Config builders  (mirrors the e2e sibling + the phase-1 bench harness)
# ---------------------------------------------------------------------------
def _recipe(name, lags, num_comp, normalize=False):
    """A grid-equivalent RecipeConfig the executor accepts.

    PCA BEFORE lag (step_lag introduces leading NaNs; sklearn PCA rejects NaN;
    the executor only auto-appends step_naomit at the END). Optional normalize
    between adds a third varying axis for the heavy grid.
    """
    steps = [
        {
            "type": "step_pca",
            "columns": {"selector": "all_numeric_predictors"},
            "params": {"num_comp": num_comp},
            "enabled": True,
        }
    ]
    if normalize:
        steps.append(
            {
                "type": "step_normalize",
                "columns": {"selector": "all_numeric_predictors"},
                "params": {},
                "enabled": True,
            }
        )
    steps.append(
        {
            "type": "step_lag",
            "columns": {"selector": "all_numeric_predictors"},
            "params": {"lags": lags},
            "enabled": True,
        }
    )
    return {"name": name, "formula": "target ~ .", "steps": steps}


def _config(recipes, models):
    return {
        "column_roles": {"target": "target", "date": "date"},
        "recipes": recipes,
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


# Cheap, deterministic sklearn models. Trees use a fixed internal random_state
# so the run is reproducible across invocations.
_CHEAP_MODELS = [
    {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
    {"name": "dt", "model_type": "decision_tree", "engine": "sklearn", "params": {"tree_depth": 4}},
    {
        "name": "rf",
        "model_type": "rand_forest",
        "engine": "sklearn",
        "params": {"trees": 25, "min_n": 3},
    },
    {
        "name": "knn",
        "model_type": "nearest_neighbor",
        "engine": "sklearn",
        "params": {"neighbors": 5},
    },
    {"name": "hub", "model_type": "huber_reg", "engine": "sklearn", "params": {}},
]


def _grid_recipes(n_target):
    """Build >= ``n_target`` distinct recipes by sweeping lags x normalize x pca.

    preem has 8 numeric predictors (excluding target) so num_comp <= 8 is safe.
    Cardinality of the full sweep below is 3 * 2 * 5 = 30 recipes; we slice to
    the smallest count that yields >= n_target workflows with the 5 cheap models.
    """
    lags_opts = [[1, 2], [1, 2, 3], [1, 3]]
    norm_opts = [False, True]
    nc_opts = [3, 4, 5, 6, 7]
    recipes = []
    for lags in lags_opts:
        for norm in norm_opts:
            for nc in nc_opts:
                nm = f"lag{''.join(map(str, lags))}_norm{int(norm)}_pca{nc}"
                recipes.append(_recipe(nm, lags, nc, normalize=norm))
    # caller decides how many recipes to actually use
    return recipes


# ---------------------------------------------------------------------------
# RSS sampler (peak-RSS during execute) -- mirrors the phase-1 bench sampler
# ---------------------------------------------------------------------------
import threading  # noqa: E402


class _RSSSampler(threading.Thread):
    # NOTE: do NOT name the stop Event ``self._stop`` -- that shadows
    # threading.Thread's internal ``_stop()`` method and breaks join().
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.proc = psutil.Process()
        self.start_rss = self.proc.memory_info().rss
        self.peak_rss = self.start_rss

    def run(self):
        while not self._stop_evt.is_set():
            try:
                rss = self.proc.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2.0)
        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)


def _run(data_path, config, results_dir=None):
    results_dir = results_dir or Path(tempfile.mkdtemp())
    ex = WorkflowExecutor(data_path=str(data_path), config=config, results_dir=results_dir)
    return ex, ex.execute()


# ===========================================================================
# (1) SCALE + PERF  --  >= 100 workflows on real preem.csv
# ===========================================================================
@pytest.fixture(scope="module")
def heavy_result():
    """20 recipes x 5 models = 100 workflows, executed ONCE for the module."""
    assert PREEM_CSV.exists(), f"missing dataset: {PREEM_CSV}"
    recipes = _grid_recipes(100)[:20]  # 20 recipes
    models = _CHEAP_MODELS  # 5 models -> 100 workflows
    config = _config(recipes, models)

    import gc

    gc.collect()
    sampler = _RSSSampler(interval=0.05)
    sampler.start()
    t0 = time.perf_counter()
    ex, result = _run(PREEM_CSV, config)
    execute_wall = time.perf_counter() - t0
    sampler.stop()

    return {
        "ex": ex,
        "result": result,
        "execute_wall": execute_wall,
        "start_rss": sampler.start_rss,
        "peak_rss": sampler.peak_rss,
        "n_recipes": len(recipes),
        "n_models": len(models),
    }


@pytest.mark.performance
def test_scale_100_workflows_complete_no_errors(heavy_result):
    """>= 100 workflows all complete with no workflow errors and sane row counts."""
    result = heavy_result["result"]
    assert result["status"] == "completed", result.get("workflow_errors")
    assert result["workflow_errors"] == [], result["workflow_errors"]

    meta = result["metadata"]
    expected = heavy_result["n_recipes"] * heavy_result["n_models"]
    assert expected >= 100, f"need >=100 workflows, got {expected}"
    assert meta["n_workflows"] == expected, meta
    assert meta["n_recipes"] == heavy_result["n_recipes"], meta
    assert meta["n_models"] == heavy_result["n_models"], meta

    # Every realised workflow id is present in stats (no silent drops).
    wflow_ids = {r.get("wflow_id") for r in result["stats"] if r.get("wflow_id")}
    realised = {w for w in wflow_ids if str(w).startswith("recipe_")}
    assert (
        len(realised) == expected
    ), f"expected {expected} distinct workflow ids, got {len(realised)}"

    # Row outputs scale sanely: at least one output/stat row per workflow.
    assert len(result["outputs"]) >= expected, len(result["outputs"])
    assert len(result["stats"]) >= expected, len(result["stats"])
    # Every train RMSE is finite.
    rmses = [
        float(r["value"])
        for r in result["stats"]
        if str(r.get("metric")).lower() == "rmse"
        and str(r.get("split", "train")).lower() == "train"
    ]
    assert rmses, "no train rmse rows"
    assert all(np.isfinite(v) and v >= 0.0 for v in rmses), "non-finite/negative train rmse"


@pytest.mark.performance
def test_scale_serialization_budget_and_size(heavy_result, tmp_path):
    """save_results() (orjson C pass) is fast and writes a right-sized file.

    GENEROUS, non-flaky budgets:
      - serialization completes under an absolute 5 s ceiling (phase-1 measured
        ~0.01 s with orjson and ~0.24 s with the old stdlib walk; 5 s is a
        ~20x-headroom regression tripwire, not a tight threshold);
      - the written JSON is within a generous factor of a rough in-memory size
        estimate of the payload (catches a serializer that silently drops or
        explodes rows).
    """
    ex = heavy_result["ex"]
    result = heavy_result["result"]

    t0 = time.perf_counter()
    out_path = ex.save_results(result, "perf_scale_save")
    save_wall = time.perf_counter() - t0

    assert out_path.exists(), out_path
    json_bytes = out_path.stat().st_size

    # Generous absolute ceiling -- 5 s. Real orjson save is ~0.01 s here.
    assert save_wall < 5.0, f"save_results too slow: {save_wall:.3f}s (budget 5.0s)"

    # Round-trip the written file: it must be valid JSON with the same row counts
    # as the in-memory result (proves serialization preserved every row).
    reloaded = json.loads(out_path.read_bytes())
    assert len(reloaded["stats"]) == len(result["stats"])
    assert len(reloaded["coefficients"]) == len(result["coefficients"])
    assert len(reloaded["outputs"]) == len(result["outputs"])

    # Size sanity: a rough lower bound is ~30 bytes/row across the 3 arrays
    # (very conservative); upper bound guards against a pathological blow-up.
    n_rows_total = len(result["outputs"]) + len(result["stats"]) + len(result["coefficients"])
    assert (
        json_bytes > 30 * n_rows_total * 0.1
    ), f"written JSON suspiciously small: {json_bytes} bytes for {n_rows_total} rows"
    # Upper bound: < 5 KB/row is extremely generous for these narrow records.
    assert json_bytes < 5000 * max(
        n_rows_total, 1
    ), f"written JSON suspiciously large: {json_bytes} bytes for {n_rows_total} rows"


@pytest.mark.performance
def test_scale_peak_rss_within_relative_budget(heavy_result):
    """Peak RSS during execute() stays within ~1.5x the in-memory result size
    on top of the start-RSS baseline.

    RELATIVE budget (not an absolute MB threshold, which would be machine- and
    interpreter-dependent and therefore flaky). We approximate the in-memory
    result payload by serializing it to JSON once and measuring the byte length,
    then require:

        peak_rss - start_rss  <  1.5 * payload_bytes  + 256 MB headroom

    The fixed 256 MB headroom absorbs allocator slack / fixed framework
    overhead that is independent of payload size; the 1.5x factor is the task's
    stated ceiling on the result-size-proportional component. On the 100-wf
    preem grid the measured delta in phase-1 was ~29 MB against a ~4 MB payload,
    so this passes with large margin while still tripping on a true
    accumulate-the-world regression.
    """
    result = heavy_result["result"]
    start_rss = heavy_result["start_rss"]
    peak_rss = heavy_result["peak_rss"]

    payload_bytes = len(
        json.dumps(
            {
                "outputs": result["outputs"],
                "stats": result["stats"],
                "coefficients": result["coefficients"],
            },
            default=str,
        ).encode("utf-8")
    )

    delta = peak_rss - start_rss
    budget = 1.5 * payload_bytes + 256 * 1024 * 1024  # 256 MB fixed headroom

    assert delta < budget, (
        f"peak RSS delta {delta / 1e6:.1f} MB exceeds budget "
        f"{budget / 1e6:.1f} MB (payload ~{payload_bytes / 1e6:.2f} MB, "
        f"start_rss {start_rss / 1e6:.1f} MB, peak {peak_rss / 1e6:.1f} MB)"
    )


@pytest.mark.slow
@pytest.mark.performance
def test_scale_300_workflows_no_oom():
    """>= 300 workflows complete without OOM / error (NOT in the fast gate).

    30 recipes x 5 models = 150 ... we need >= 300, so use the full 30-recipe
    sweep x 5 models would give 150; double the recipe set by also crossing a
    second lag-pattern axis is overkill -- instead reuse the 30 recipes with a
    10-model list (5 cheap models duplicated under distinct names so from_cross
    keeps them separate) to reach 30 x 10 = 300 workflows on the 56-row data.

    The only assertion is graceful completion: status completed, 0 errors, and a
    full set of distinct workflow ids -- i.e. it did not OOM-kill or silently
    drop work at scale.
    """
    recipes = _grid_recipes(0)  # full 30-recipe sweep
    assert len(recipes) == 30, len(recipes)

    # 10 distinct models (5 cheap specs, each under two names) -> 300 workflows.
    base = _CHEAP_MODELS
    models = []
    for suffix in ("a", "b"):
        for m in base:
            mm = dict(m)
            mm["name"] = f"{m['name']}_{suffix}"
            models.append(mm)
    assert len(models) == 10, len(models)

    config = _config(recipes, models)
    expected = len(recipes) * len(models)  # 300
    assert expected >= 300, expected

    ex, result = _run(PREEM_CSV, config)
    assert result["status"] == "completed", result.get("workflow_errors")
    assert result["workflow_errors"] == [], result["workflow_errors"]
    assert result["metadata"]["n_workflows"] == expected, result["metadata"]

    wflow_ids = {r.get("wflow_id") for r in result["stats"] if r.get("wflow_id")}
    realised = {w for w in wflow_ids if str(w).startswith("recipe_")}
    assert (
        len(realised) == expected
    ), f"expected {expected} distinct workflow ids at scale, got {len(realised)}"

    # Serialization at 300-wf scale also succeeds without error.
    out_path = ex.save_results(result, "perf_scale_300_save")
    assert out_path.exists()
    reloaded = json.loads(out_path.read_bytes())
    assert len(reloaded["stats"]) == len(result["stats"])


# ===========================================================================
# (2) CORRECTNESS-INVARIANCE  --  match the committed reference snapshot
# ===========================================================================
def _norm_val(v):
    """Byte-for-byte the normaliser used by bench_backend._digest_outputs."""
    if isinstance(v, float):
        if v != v:  # NaN
            return "nan"
        return f"{round(v, 8):.8f}"
    if v is None:
        return "null"
    return str(v)


# RandomForestRegressor draws are not bit-stable across scikit-learn releases
# (the oracle was recorded on an older release than a fresh ``.[dev]`` install
# resolves today). A 15% relative / 1.0 absolute band still fails a broken fit
# (the observed sklearn-1.9 drift is ~1% on RMSE and ~8% on a Ljung-Box p-value).
_FOREST_STAT_RTOL = 0.15
_FOREST_STAT_ATOL = 1.0


def _is_rand_forest_id(value) -> bool:
    return "rand_forest" in str(value or "")


def _stable_output_rows(outputs):
    """Rows whose values do not depend on scikit-learn's forest algorithm."""
    return [
        row
        for row in outputs
        if not _is_rand_forest_id(row.get("model")) and not _is_rand_forest_id(row.get("wflow_id"))
    ]


# Columns added to linear-model outputs after the reference snapshot was
# recorded (influence diagnostics). They are left out so the digest still
# proves every original column is emitted byte-for-byte unchanged.
_COLUMNS_ADDED_AFTER_SNAPSHOT = frozenset({"leverage", "cooks_d", "student_resid"})


def _digest_outputs(outputs):
    """Stable, order-independent digest of result['outputs'].

    Identical algorithm to the one that produced reference_result.json:
    sorted rows; floats rounded to 8 dp; NaN -> 'nan'; sha256 over key=val.
    """
    if not outputs:
        return None, 0
    rows = []
    for row in outputs:
        items = sorted(
            (str(k), _norm_val(v)) for k, v in row.items() if k not in _COLUMNS_ADDED_AFTER_SNAPSHOT
        )
        rows.append("|".join(f"{k}={val}" for k, val in items))
    rows.sort()
    blob = "\n".join(rows).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), len(rows)


def _reference_config():
    recipes = [
        _recipe("lag12_pca3", [1, 2], 3),
        _recipe("lag12_pca5", [1, 2], 5),
        _recipe("lag123_pca3", [1, 2, 3], 3),
        _recipe("lag123_pca5", [1, 2, 3], 5),
    ]
    models = [
        {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
        {
            "name": "rf",
            "model_type": "rand_forest",
            "engine": "sklearn",
            "params": {"trees": 40, "min_n": 3},
        },
    ]
    return _config(recipes, models)


@pytest.fixture(scope="module")
def reference_clean_result():
    """Run the reference config and return the SAVED-then-RELOADED result, i.e.
    exactly what the API persists (NaN/Inf -> null, datetimes -> iso). This is
    the artifact the digest + row counts are compared against."""
    assert PREEM_CSV.exists(), f"missing dataset: {PREEM_CSV}"
    ex, result = _run(PREEM_CSV, _reference_config())
    out_path = ex.save_results(result, "perf_reference_check")
    return json.loads(out_path.read_bytes())


def test_reference_snapshot_exists():
    """The correctness oracle must be present (it is committed in the plan dir).

    If it is ever missing this test fails loudly rather than silently skipping
    the invariance check -- documenting that the oracle needs rebuilding via
    .claude_plans/perf_recipe_grid_2026-06-25/bench_backend.py (run_reference).
    """
    assert REFERENCE_JSON.exists(), (
        f"reference snapshot missing: {REFERENCE_JSON}. Rebuild it by running "
        f"`python .claude_plans/perf_recipe_grid_2026-06-25/bench_backend.py` "
        f"(its run_reference() regenerates the oracle from current code)."
    )


def test_correctness_invariance_stats_coeffs_counts(reference_clean_result):
    """Saved result's stats/coefficients row counts match the reference oracle."""
    ref = json.loads(REFERENCE_JSON.read_text())
    clean = reference_clean_result

    assert clean["status"] == ref["status"]
    assert clean["metadata"]["n_workflows"] == ref["metadata"]["n_workflows"]
    assert len(clean["stats"]) == len(
        ref["stats"]
    ), f"stats row count drift: got {len(clean['stats'])}, ref {len(ref['stats'])}"
    assert len(clean["coefficients"]) == len(ref["coefficients"]), (
        f"coefficients row count drift: got {len(clean['coefficients'])}, "
        f"ref {len(ref['coefficients'])}"
    )


def _canon_timestamp(value):
    """pandas 2 writes ns fractions and pandas 3 writes us; both are midnight."""
    if not isinstance(value, str) or "T" not in value:
        return value
    date, sep, frac = value.partition(".")
    if sep and frac.isdigit():
        return f"{date}.{frac.rstrip('0')}"
    return value


def test_correctness_invariance_stats_values_match(reference_clean_result):
    """Per-(wflow_id, split, metric) numeric stat VALUES match the oracle.

    This goes beyond row counts: it proves the serialization swap preserved the
    actual emitted numbers, not just their cardinality.
    """
    ref = json.loads(REFERENCE_JSON.read_text())
    clean = reference_clean_result

    def _key(r):
        return (
            r.get("wflow_id"),
            r.get("group"),
            str(r.get("split")),
            str(r.get("metric")),
        )

    def _index(rows):
        idx = {}
        for r in rows:
            idx[_key(r)] = r.get("value")
        return idx

    ref_idx = _index(ref["stats"])
    got_idx = _index(clean["stats"])

    assert set(got_idx.keys()) == set(ref_idx.keys()), (
        "stat key set drift: "
        f"missing {set(ref_idx) - set(got_idx)}; extra {set(got_idx) - set(ref_idx)}"
    )

    n_numeric = 0
    for k, ref_v in ref_idx.items():
        got_v = got_idx[k]
        if isinstance(ref_v, (int, float)) and not isinstance(ref_v, bool):
            if ref_v != ref_v:  # NaN in oracle -> None after save
                assert got_v is None or (isinstance(got_v, float) and got_v != got_v)
            else:
                assert got_v is not None, f"value vanished for {k}"
                if _is_rand_forest_id(k[0]):
                    rtol, atol = _FOREST_STAT_RTOL, _FOREST_STAT_ATOL
                else:
                    # Same 8-decimal bar as ``_norm_val``. Shapiro-Wilk p-values
                    # move by ~2e-9 across SciPy releases, which fails a 1e-9 band
                    # without changing the rounded stat.
                    rtol, atol = 1e-8, 1e-8
                assert np.isclose(
                    float(got_v), float(ref_v), rtol=rtol, atol=atol
                ), f"stat value drift at {k}: got {got_v}, ref {ref_v}"
                n_numeric += 1
        else:
            assert _canon_timestamp(got_v) == _canon_timestamp(
                ref_v
            ), f"non-numeric stat drift at {k}: {got_v} != {ref_v}"
    assert n_numeric > 0, "no numeric stats compared -- oracle/format mismatch"


def test_correctness_invariance_outputs_digest(reference_clean_result):
    """Stable digest of non-forest result['outputs'] rows matches the committed sha256.

    This is the headline invariance proof for the serialization optimization:
    observation-level data for the closed-form model is byte-identical (to 8 dp)
    to the oracle. Forest rows are excluded; their predictions are not bit-stable
    across scikit-learn releases. The full row count is still locked.
    """
    ref = json.loads(REFERENCE_JSON.read_text())
    clean = reference_clean_result
    outputs = clean.get("outputs", [])
    stable = _stable_output_rows(outputs)

    digest, n_rows = _digest_outputs(stable)
    assert len(outputs) == ref["outputs_digest"]["n_rows_all"], (
        f"outputs row count drift: got {len(outputs)}, "
        f"ref {ref['outputs_digest']['n_rows_all']}"
    )
    assert n_rows == ref["outputs_digest"]["n_rows"], (
        "stable outputs row count drift: " f"got {n_rows}, ref {ref['outputs_digest']['n_rows']}"
    )
    assert digest == ref["outputs_digest"]["sha256"], (
        "outputs digest drift -- the serialization change altered emitted data!\n"
        f"  got: {digest}\n  ref: {ref['outputs_digest']['sha256']}"
    )


# ===========================================================================
# (3) PROFILER TARGETS  --  promote PerformanceProfiler into assertions
# ===========================================================================
def _load_profiler_class():
    """Import PerformanceProfiler from tests/dashboard/profile_performance.py by
    path (the dir is not an importable package)."""
    prof_path = REPO / "tests" / "dashboard" / "profile_performance.py"
    assert prof_path.exists(), f"missing profiler: {prof_path}"
    spec = importlib.util.spec_from_file_location("dashboard_profile_performance", prof_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PerformanceProfiler


@pytest.fixture(scope="module")
def profiler_data_dir():
    """Produce a REAL results.json with the executor, then materialise the CSVs
    (outputs.csv / stats.csv / coefficients.csv) that PerformanceProfiler loads.

    Uses the 100-workflow grid so the profiler exercises a non-trivial row count
    (~hundreds of output rows) rather than a toy 8-row table.
    """
    assert PREEM_CSV.exists(), f"missing dataset: {PREEM_CSV}"
    recipes = _grid_recipes(100)[:20]
    config = _config(recipes, _CHEAP_MODELS)
    results_dir = Path(tempfile.mkdtemp())
    ex, result = _run(PREEM_CSV, config, results_dir=results_dir)

    # Persist the real results.json exactly as the API would (orjson path).
    out_path = ex.save_results(result, "perf_profiler")
    assert out_path.exists()

    # Materialise the CSVs the profiler consumes, from the SAME result payload.
    data_dir = Path(tempfile.mkdtemp())
    pd.DataFrame(result["outputs"]).to_csv(data_dir / "outputs.csv", index=False)
    pd.DataFrame(result["stats"]).to_csv(data_dir / "stats.csv", index=False)
    pd.DataFrame(result["coefficients"]).to_csv(data_dir / "coefficients.csv", index=False)

    return {
        "data_dir": data_dir,
        "json_path": out_path,
        "n_outputs": len(result["outputs"]),
    }


@pytest.mark.performance
def test_profiler_initial_load_under_5s(profiler_data_dir):
    """PerformanceProfiler.profile_data_load() meets its <5 s initial-load target
    against a REAL executor-produced results CSV set."""
    Profiler = _load_profiler_class()
    profiler = Profiler()

    outputs, stats, coefficients, _processed = profiler.profile_data_load(
        profiler_data_dir["data_dir"]
    )

    # The profiler recorded per-file load times; their sum is the initial load.
    total_load = sum(profiler.results["load_times"].values())
    assert total_load < 5.0, (
        f"initial load {total_load:.3f}s exceeds 5.0s target; "
        f"breakdown={profiler.results['load_times']}"
    )
    # Real data actually loaded (not empty frames silently passing).
    assert len(outputs) == profiler_data_dir["n_outputs"]
    assert len(stats) > 0 and len(coefficients) > 0


@pytest.mark.performance
def test_profiler_memory_footprint_under_500mb(profiler_data_dir):
    """The profiler's <500 MB footprint target holds for a FRESH dashboard
    process loading only the data.

    IMPORTANT: ``baseline_memory`` is whole-process RSS, so measuring it inside
    this pytest worker would be dominated by the executor + sklearn + module
    fixtures already resident in the test process (~600 MB), not by the
    dashboard data at all. The profiler's target was written for a clean
    dashboard process. We therefore run ``profile_data_load`` in a FRESH
    subprocess (importing only pandas/numpy + the profiler + the CSVs) and
    assert the baseline footprint there -- which is what the <500 MB target
    actually means.
    """
    import subprocess
    import textwrap

    data_dir = profiler_data_dir["data_dir"]
    prof_path = REPO / "tests" / "dashboard" / "profile_performance.py"

    script = textwrap.dedent(f"""
        import importlib.util, sys, json
        from pathlib import Path
        sys.path.insert(0, {str(REPO)!r})
        spec = importlib.util.spec_from_file_location("pp", {str(prof_path)!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        p = mod.PerformanceProfiler()
        p.profile_data_load(Path({str(data_dir)!r}))
        print("BASELINE_MB=" + repr(p.baseline_memory))
        """)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"profiler subprocess failed:\n{proc.stderr}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("BASELINE_MB=")]
    assert line, f"no baseline emitted; stdout=\n{proc.stdout}\nstderr=\n{proc.stderr}"
    baseline_mb = float(line[0].split("=", 1)[1])

    assert (
        baseline_mb < 500.0
    ), f"fresh-process dashboard footprint {baseline_mb:.1f}MB exceeds 500MB target"

    # Also confirm the processing pass runs cleanly in-process on real data
    # (its py_visualize.dash.utils dependencies must import and execute).
    Profiler = _load_profiler_class()
    profiler = Profiler()
    outputs, stats, coefficients, _ = profiler.profile_data_load(data_dir)
    profiler.profile_data_processing(outputs, stats, coefficients)
    assert "filter_data" in profiler.results["callback_times"]


@pytest.mark.performance
def test_profiler_no_memory_leak(profiler_data_dir):
    """PerformanceProfiler.test_memory_leak() stays under its 100 MB leak target
    over 50 simulated filter cycles on real data."""
    Profiler = _load_profiler_class()
    profiler = Profiler()

    outputs = pd.read_csv(profiler_data_dir["data_dir"] / "outputs.csv")
    # Runs 50 create_model_unique_id + filter cycles and records snapshots.
    profiler.test_memory_leak(outputs)

    assert profiler.results["memory_snapshots"], "no memory snapshots recorded"
    final = profiler.results["memory_snapshots"][-1]
    assert final["increase_mb"] < 100.0, (
        f"memory grew {final['increase_mb']:.1f}MB over 50 cycles "
        f"(target <100MB) -- possible leak"
    )
