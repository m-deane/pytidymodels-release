# Backend recipe-grid baseline (2026-06-25)

Real, reproducible BACKEND baseline for a large recipe-grid run through the
dashboard `WorkflowExecutor`. No code was optimized — this measures the current
code so the optimization phase has a before/after anchor and a correctness oracle.

## How to reproduce

```bash
source py-tidymodels2/bin/activate
python .claude_plans/perf_recipe_grid_2026-06-25/bench_backend.py
```

Harness: `.claude_plans/perf_recipe_grid_2026-06-25/bench_backend.py`
Writes: `baseline_metrics.json`, `reference_result.json`.

## Workload (heavy run)

- Dataset: `_md/__data/preem.csv` — **56 rows**, target=`target`, date=`date`,
  multivariate (8 numeric predictors). Small-row REAL data on purpose: per-fit
  cost is tiny so the measured cost is dominated by orchestration + extract +
  serialization + payload, i.e. the "hundreds of models loaded" stress.
- Grid: **24 recipes × 5 models = 120 workflows**, `mode='cross'`, standard fit path.
  - recipes vary `step_lag` lags `{[1,2],[1,2,3],[1,3]}` × `step_normalize` `{off,on}`
    × `step_pca` num_comp `{3,5,6,7}` (3·2·4 = 24).
  - models: `linear_reg`, `decision_tree(tree_depth=4)`, `rand_forest(trees=25,min_n=3)`,
    `nearest_neighbor(neighbors=5)`, `huber_reg` — all cheap sklearn engines, seeded
    where applicable (trees use `random_state=42` internally).
- Execution: `n_jobs=1` (sequential — isolates orchestration cost from parallelism),
  `generate_shap=False`, `cv.v=3` (CV metrics not forced; standard path).

## Measured baseline numbers

| Metric | Value | Unit | Notes |
|---|---|---|---|
| Total workflows | 120 | count | 24 recipes × 5 models, all `status=completed`, 0 errors |
| Total output rows | 6,200 | rows | `len(result["outputs"])` |
| Total stats rows | 2,856 | rows | `len(result["stats"])` |
| Total coefficient rows | 1,728 | rows | `len(result["coefficients"])` |
| **execute() wall** | **9.91** | s | `time.perf_counter()` around `executor.execute()` |
| **save_results() wall** | **0.245** | s | convert_types walk + `json.dump`, timed in isolation |
| **Written JSON size** | **4.61** | MB | `{job_id}.json` on disk (4,832,930 bytes) |
| RSS at execute() start | 571.0 | MB | `psutil.Process().memory_info().rss` |
| **Peak RSS during execute()** | **621.6** | MB | sampled every 50 ms on a daemon thread |
| Peak RSS delta | 50.6 | MB | peak − start; per-workflow accumulation in `workflow_outputs` lists |

Wall time is comfortably under the ~5 min budget (~10 s). Save is sub-second at
this 4.6 MB payload; it scales O(payload) and is the documented hotspot at the
100s-of-MB panel/nested scale (not exercised here).

## Confirmed bottlenecks (current code, file+line+evidence)

1. **Standard fit loop is strictly sequential** —
   `react-dashboard/backend/services/workflow_executor.py:4773`
   `for idx, (wf_id, wf) in enumerate(wf_set.workflows.items()):` runs 120 `wf.fit()` +
   `wf.predict()` + `wf_fit.extract_outputs()` one at a time. With `n_jobs=1` this
   loop *is* the ~9.9 s execute wall. No fan-out at the workflow level on the
   standard path; `n_jobs` is not threaded into this loop.

2. **Full in-memory accumulation then concat + `to_dict("records")`** —
   `workflow_executor.py:4738-4760` (global path) and the standard-path equivalents
   that build `outputs = ...to_dict("records")` (e.g. `:5602`, `:5615`, `:5682`).
   Every workflow's DataFrame is held in a Python list, `pd.concat`-ed, then
   materialized into 6,200 + 2,856 + 1,728 ≈ **10.8k Python dicts**. This is the
   source of the +50 MB peak-RSS delta and grows linearly with workflows × rows.

3. **`save_results()` does a recursive `convert_types` rebuild before `json.dump`** —
   `workflow_executor.py:6281-6318`. `convert_types(results)` (`:6315`) walks and
   *rebuilds* the entire result dict to coerce numpy/NaN/Timestamp, transiently
   ~doubling the payload in memory, then `json.dump(results, f, default=str)`
   (`:6318`). Measured 0.245 s / 4.6 MB here; the in-code docstring (`:6265-6276`)
   documents ~9 s and ~2× RSS at 1M rows. `orjson` / drop-numpy-at-extract /
   streaming are the noted (deferred) mitigations.

## Reference correctness oracle

`reference_result.json` — small DETERMINISTIC config: **4 recipes × 2 models = 8
workflows** (`lag12/lag123 × pca3/pca5`, `linear_reg` + `rand_forest(trees=40,min_n=3)`),
same `preem.csv`, standard cross. Snapshot taken AFTER `save_results()` so values
are JSON-clean (NaN→null), matching what the API persists.

Stored: full `result["stats"]` (204 rows), full `result["coefficients"]` (116 rows),
and a stable digest of `result["outputs"]` (416 rows):

- `outputs_digest.sha256 = ca256bdb247c2147dea9d5014b21018b3606458094cc2d6ca885a0a9708d4c52`
- Digest algo: per-row `key=val` (floats rounded 8dp, NaN→`'nan'`), rows sorted,
  sha256 over the joined blob — order-independent and FP-noise tolerant.

Determinism **verified**: two independent runs produced the identical digest. The
optimization phase MUST keep `stats`, `coefficients`, and this `outputs_digest`
unchanged.

## Constraints honored

- Heavy run ~10 s wall (< 5 min budget). 120 workflows (< 300). 56-row dataset
  (NOT the 123k-row set). No git mutations. No dev servers. Reinstall step not
  needed — no library source was edited; the harness only reads through the
  editable install.
