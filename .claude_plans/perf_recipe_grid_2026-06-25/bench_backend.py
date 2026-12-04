"""Backend baseline benchmark for a large recipe-grid run (2026-06-25).

Measures the CURRENT cost (no optimization) of:
  - WorkflowExecutor.execute() total wall time
  - PEAK process RSS sampled during execute()
  - save_results() wall time (convert_types walk + json.dump)
  - size of the written {job_id}.json on disk
  - total workflows + total output rows

It crosses MANY cheap recipes x a few fast models on a SMALL-row real
dataset (_md/__data/preem.csv, 56 rows, target='target', date='date',
multivariate, 8 numeric predictors). Per-fit cost is tiny by design so the
bottleneck is orchestration + serialization + payload, which is what the
"hundreds of models loaded" scenario actually stresses.

Run:
    source py-tidymodels2/bin/activate
    python .claude_plans/perf_recipe_grid_2026-06-25/bench_backend.py

Writes:
    baseline_metrics.json     (raw measurements consumed by the report)
    reference_result.json     (correctness oracle: small deterministic config)
    bench_{job_id}.json       (a heavy-run result payload, transient)
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil

REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from services.workflow_executor import WorkflowExecutor  # noqa: E402

PREEM_CSV = REPO / "_md" / "__data" / "preem.csv"


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------
def _recipe(name, lags, normalize, num_comp):
    """A RecipeConfig the executor accepts.

    PCA BEFORE lag (step_lag introduces leading NaNs and sklearn PCA rejects
    NaN; executor only appends step_naomit at the END). Optionally insert a
    step_normalize between to add a third varying axis.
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


def _heavy_recipes():
    """~24 distinct recipes: lags x normalize x num_comp.

    lags:      [1,2], [1,2,3], [1,3]        (3)
    normalize: False, True                  (2)
    num_comp:  3, 5, 6, 7                    (4)
    => 3 * 2 * 4 = 24 recipes
    preem has 8 numeric predictors (excluding target) so num_comp <= 8 is safe.
    """
    lags_opts = [[1, 2], [1, 2, 3], [1, 3]]
    norm_opts = [False, True]
    nc_opts = [3, 5, 6, 7]
    recipes = []
    for lags, norm, nc in itertools.product(lags_opts, norm_opts, nc_opts):
        nm = f"lag{''.join(map(str, lags))}_norm{int(norm)}_pca{nc}"
        recipes.append(_recipe(nm, lags, norm, nc))
    return recipes


# 5 cheap models. All accept a fixed seed where applicable (sklearn engines
# use random_state=42 internally for trees; linear/huber/knn are deterministic).
def _heavy_models():
    return [
        {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
        {
            "name": "dt",
            "model_type": "decision_tree",
            "engine": "sklearn",
            "params": {"tree_depth": 4},
        },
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


# ---------------------------------------------------------------------------
# RSS sampler
# ---------------------------------------------------------------------------
class RSSSampler(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.proc = psutil.Process()
        self.peak_rss = self.proc.memory_info().rss
        self.start_rss = self.peak_rss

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
        # final read
        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)


# ---------------------------------------------------------------------------
# Heavy run
# ---------------------------------------------------------------------------
def run_heavy():
    recipes = _heavy_recipes()
    models = _heavy_models()
    config = _config(recipes, models)
    results_dir = Path(tempfile.mkdtemp())
    job_id = "bench_heavy"

    ex = WorkflowExecutor(data_path=str(PREEM_CSV), config=config, results_dir=results_dir)

    gc.collect()
    sampler = RSSSampler(interval=0.05)
    start_rss = sampler.start_rss
    sampler.start()

    t0 = time.perf_counter()
    result = ex.execute()
    execute_wall = time.perf_counter() - t0

    sampler.stop()
    peak_rss = sampler.peak_rss

    # Time save_results (convert_types walk + json.dump) in isolation.
    t1 = time.perf_counter()
    out_path = ex.save_results(result, job_id)
    save_wall = time.perf_counter() - t1

    json_bytes = out_path.stat().st_size

    n_workflows = result.get("metadata", {}).get("n_workflows", 0)
    n_recipes = result.get("metadata", {}).get("n_recipes", 0)
    n_models = result.get("metadata", {}).get("n_models", 0)
    n_output_rows = len(result.get("outputs", []) or [])
    n_stat_rows = len(result.get("stats", []) or [])
    n_coef_rows = len(result.get("coefficients", []) or [])
    n_errors = len(result.get("workflow_errors", []) or [])
    status = result.get("status")

    metrics = {
        "dataset": str(PREEM_CSV),
        "dataset_rows": 56,
        "n_recipes": n_recipes,
        "n_models": n_models,
        "n_workflows": n_workflows,
        "n_output_rows": n_output_rows,
        "n_stat_rows": n_stat_rows,
        "n_coef_rows": n_coef_rows,
        "n_workflow_errors": n_errors,
        "status": status,
        "execute_wall_s": round(execute_wall, 4),
        "save_results_wall_s": round(save_wall, 4),
        "json_size_bytes": json_bytes,
        "json_size_mb": round(json_bytes / (1024 * 1024), 4),
        "start_rss_bytes": int(start_rss),
        "peak_rss_bytes": int(peak_rss),
        "start_rss_mb": round(start_rss / (1024 * 1024), 2),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "peak_rss_delta_mb": round((peak_rss - start_rss) / (1024 * 1024), 2),
        "rss_sample_interval_s": 0.05,
        "save_path": str(out_path),
    }
    return metrics, result


# ---------------------------------------------------------------------------
# Reference snapshot (SMALL deterministic config: 4 recipes x 2 models)
# ---------------------------------------------------------------------------
def _digest_outputs(outputs):
    """Stable digest of result['outputs'] independent of dict key ordering and
    row ordering. Rounds floats to 8 dp to absorb cross-run FP noise that is not
    a correctness change. Returns (sha256_hex, n_rows)."""
    if not outputs:
        return None, 0

    def norm_val(v):
        if isinstance(v, float):
            if v != v:  # NaN
                return "nan"
            return f"{round(v, 8):.8f}"
        if v is None:
            return "null"
        return str(v)

    rows = []
    for row in outputs:
        items = sorted((str(k), norm_val(v)) for k, v in row.items())
        rows.append("|".join(f"{k}={val}" for k, val in items))
    rows.sort()
    blob = "\n".join(rows).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), len(rows)


def run_reference():
    recipes = [
        _recipe("lag12_pca3", [1, 2], False, 3),
        _recipe("lag12_pca5", [1, 2], False, 5),
        _recipe("lag123_pca3", [1, 2, 3], False, 3),
        _recipe("lag123_pca5", [1, 2, 3], False, 5),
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
    config = _config(recipes, models)
    results_dir = Path(tempfile.mkdtemp())
    ex = WorkflowExecutor(data_path=str(PREEM_CSV), config=config, results_dir=results_dir)
    result = ex.execute()
    # run save_results through convert_types so the snapshot stores
    # JSON-clean values (NaN->None etc.), matching what the API would persist.
    out_path = ex.save_results(result, "bench_reference")
    with open(out_path) as f:
        clean = json.load(f)

    digest, n_rows = _digest_outputs(clean.get("outputs", []))
    ref = {
        "config_summary": {
            "dataset": str(PREEM_CSV),
            "recipes": [r["name"] for r in recipes],
            "models": [m["model_type"] for m in models],
            "n_workflows": clean.get("metadata", {}).get("n_workflows"),
            "fit_mode": "standard",
            "cross": True,
        },
        "status": clean.get("status"),
        "metadata": clean.get("metadata"),
        "stats": clean.get("stats"),
        "coefficients": clean.get("coefficients"),
        "outputs_digest": {
            "sha256": digest,
            "n_rows": n_rows,
            "algo": "sorted-rows; float rounded 8dp; NaN->'nan'; sha256 over key=val joined",
        },
    }
    return ref


def main():
    print("=== HEAVY RUN (recipe grid baseline) ===", flush=True)
    metrics, _heavy_result = run_heavy()
    for k, v in metrics.items():
        print(f"  {k}: {v}", flush=True)
    with open(OUT_DIR / "baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== REFERENCE SNAPSHOT (4 recipes x 2 models) ===", flush=True)
    ref = run_reference()
    print(
        f"  status={ref['status']} n_workflows={ref['config_summary']['n_workflows']} "
        f"stats_rows={len(ref['stats'] or [])} coef_rows={len(ref['coefficients'] or [])} "
        f"outputs_digest={ref['outputs_digest']['sha256']}",
        flush=True,
    )
    with open(OUT_DIR / "reference_result.json", "w") as f:
        json.dump(ref, f, indent=2)

    print("\nWrote:", flush=True)
    print(f"  {OUT_DIR / 'baseline_metrics.json'}", flush=True)
    print(f"  {OUT_DIR / 'reference_result.json'}", flush=True)


if __name__ == "__main__":
    main()
