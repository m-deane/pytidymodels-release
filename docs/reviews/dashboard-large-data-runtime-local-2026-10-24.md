# Dashboard runtime on large frames: local host (round 2)

Follow-up to `docs/reviews/dashboard-large-data-runtime.md`, which was
measured on a 4-core cloud host. This round runs on the developer machine.
Branch `perf/dashboard-large-runtime-local`, cut from `main` at `c8f2b6cef`.

## Host

| Item | Value |
|---|---|
| CPU | Apple M1, 8 cores (4 performance + 4 efficiency) |
| Memory | 16 GiB (`hw.memsize` = 17179869184) |
| OS | macOS 26.5.2, arm64 |
| Python | 3.12.13 (uv-managed venv `py-tidymodels2/`) |
| numpy / pandas / scikit-learn | 1.26.4 / 3.0.6 / 1.9.1 |
| lightgbm / orjson | 4.7.0 / 3.13.0 |

The CPU, core split, and memory come from `sysctl` read with the sandbox
disabled (`hw.ncpu`, `hw.memsize`, `machdep.cpu.brand_string`,
`hw.perflevel0.physicalcpu`, `hw.perflevel1.physicalcpu`). The sandbox
blocks `sysctl`, so the `host` block in the bench JSON shows
`sysctl_available: false` and falls back to `os.cpu_count()` = 8 and
`platform`. The library versions come from the bench JSON.

## Before / after

**Before** is commit `c8f2b6cef`, measured on 2026-10-25. The bench ran
against a clean `git archive c8f2b6cef` export in `$TMPDIR`, selected with
`PYTHONPATH` or `--src-root`. That export does not include the
uncommitted edits in the working tree: sibling sprint edits that had
already started, and the pre-existing uncommitted files listed in the
sprint checkpoint. The JSON `src` block records the import paths.

**Contamination.** Three other agents were running tests and benches on the
same machine during these runs. The executor (a) runs, for example, took
237.1 s, 143.5 s, and 118.3 s. Treat the before column as an upper bound
with wide spread. The before and after values for the comparison are both
re-measured on an idle machine at synthesis.

Three repeats per row. Cells give the median, with the minimum in brackets.

### `scripts/bench_dashboard_large.py`

| Scenario | Before (`c8f2b6cef`, contaminated) | After |
|---|---:|---:|
| A. Standard fit. 60,000 × 16, `step_normalize` + `step_pca(num_comp=5)`, `rand_forest(trees=60)` | 3.366 s (min 3.243); 1 prep, 60,000 rows | not measured |
| B. Nested. 48,000 rows, 6 groups, `step_normalize`, `rand_forest(trees=40)`, `per_group_prep=True`, `n_jobs=1` | 1.594 s (min 1.465); 6 preps, largest 8,000 rows | not measured |
| C. Nested. 80,000 rows, 80 groups, `step_normalize` + `step_pca(num_comp=3)`, `linear_reg` | 3.645 s (min 2.097); 80 preps, largest 1,000 rows | not measured |
| D. Nested. 200 groups × 1,000 rows, 8 predictors, `step_normalize` + `step_lag(lags=[1, 7])` + `step_naomit`, `boost_tree(engine="lightgbm", trees=50)`, `n_jobs=1` | 217.877 s (min 212.037); 200 preps, largest 1,000 rows | not measured |

Scenario runs: A 3.366 / 4.180 / 3.243 s. B 1.749 / 1.594 / 1.465 s.
C 2.097 / 3.645 / 4.322 s. D 212.037 / 238.604 / 217.877 s.

The orchestrator's earlier single run of A to C at the same SHA (in-sandbox,
with the pre-existing uncommitted files in place, also concurrent) gave
A 5.161 s, B 1.865 s, and C 2.28 s.

### `scripts/bench_dashboard_executor.py`

`WorkflowExecutor.execute()` followed by `save_results()` runs in-process.
These are the two calls `execute_workflow_sync` makes for
`POST /api/workflow/run`. `n_jobs` is 1, and SHAP, conformal, and CV are off.

| Workload | Before (`c8f2b6cef`, contaminated) | After |
|---|---:|---:|
| (a) Nested. 150 groups × 2,000 rows (300,000 rows, 8 predictors, 57.7 MB CSV), `step_normalize`, `rand_forest(trees=40)`, `per_group_prep=True` | wall 143.452 s (min 118.307) | not measured |
| (b) Standard. 120,000 rows, 12 predictors (33.0 MB CSV), `step_normalize` + `step_pca(num_comp=4)`, `linear_reg` | wall 9.012 s (min 7.650) | not measured |

Phase split (median, with the minimum in brackets):

| Phase | (a) before | (b) before | (a) after | (b) after |
|---|---:|---:|---:|---:|
| `Workflow.fit_nested` | 101.670 s (85.677) | n/a | not measured | not measured |
| `Workflow.fit` | n/a | 0.249 s (0.197) | not measured | not measured |
| `DataFrame.to_dict` outside fit and save (4 calls) | 11.266 s (5.633) | 1.114 s (0.959) | not measured | not measured |
| Rest of `execute()` | 29.004 s (26.108) | 6.994 s (6.266) | not measured | not measured |
| `save_results` | 1.513 s (0.890) | 0.201 s (0.177) | not measured | not measured |
| Output rows | 300,000 | 120,000 | not measured | not measured |
| Results file | 93,539,401 bytes | 34,785,595 bytes | not measured | not measured |

"Rest of `execute()`" is the `execute()` wall time minus the fit phases and
the `to_dict` calls made outside fit and save. It covers CSV read, the split,
evaluation, output assembly, and stats. Both workloads finished with status
`completed` and 0 workflow errors.

## Hotspots

not measured. The before numbers show where to look:

- Scenario D at about 1.1 s per 1,000-row LightGBM group fit is the largest
  library-side cost (on this concurrently loaded host).
- In executor (b), the linear fit is 0.25 s of a 9.0 s run. Most of the
  time sits outside the fit, in "rest of `execute()`" (7.0 s) and
  `to_dict` (1.1 s).
- In executor (a), the rest of `execute()` adds 29 s and `to_dict`
  11 s on top of the nested fit.

`scripts/bench_dashboard_executor.py --profile DIR` writes one cProfile
`.pstats` per workload from an extra run that is not timed.

## What changed

No wall-time claim is made for this round. The host load average stayed near 30 on 8 cores
for every run, and two back-to-back runs of the same new code differed by up to 2.5x
(scenario C 4.34 s then 1.75 s). Correctness is what was verified.

- `py_parsnip/utils/inner_parallel.py`: `LARGE_FIT_MIN_ROWS` 8000 -> 2000. Direct
  `RandomForestRegressor` timings on this host favoured all cores at every size from 100 rows up
  (50 trees, 16 features; 5,000 rows 1.75 s vs 0.59 s). Workflow-level 2,000 / 5,000 rows:
  0.23 s -> 0.15-0.19 s and 0.68 s -> 0.28-0.35 s. Predictions differ by at most 2.7e-15.
  The old 8,000-row figure in `dashboard-large-data-runtime.md` is superseded.
- `Workflow._group_frames`: `groupby(...).indices` plus `take` (200 groups x 120,000 rows:
  0.025 s vs 0.069 s vs 0.281 s for boolean masks). Fitted values identical. No gain on
  scenarios B and C within noise.
- `workflow_executor.py`: `frame_records` (garbage collector paused while row dicts are built)
  and `compose_model_id` (column-wise instead of four row-wise `apply` calls). Output, stats
  and coefficients identical to the previous executor at atol 1e-8 on the 300,000-row nested
  and 120,000-row series runs. CPU of executor work after fitting, nested panel: 3.66 s -> 2.11 s.
- `results.py`: `orjson` load with `json` fallback, per-job model/group/split row index,
  `orjson`-written `/outputs` body. All timed responses are byte-identical to before.

## Defaults that stayed

`parallelWorkers: 1`, `_exec_cfg.get("n_jobs", 1)`, `per_group_prep=True`,
`allow_pooled_fallback=False`, `min_group_size=30` and the `all_numeric_predictors()` default
did not move.

## Deferred

- Clean before/after timings on an idle machine (the table above holds only the contaminated
  starting-commit numbers).
- `WorkflowFit.extract_outputs` spends about 7 s of a 10 s run on 120,000 rows in
  `statsmodels` `acorr_ljungbox` (non-FFT autocorrelation), called from
  `py_parsnip/utils/metrics_utils.py` line 197.
- The frontend requests every output row at once (`limit=500000`): `resultsStore.ts:1070`,
  `workflowExecutionService.ts:727`, `AutoBuildButton.tsx:179`, `apiClient.ts:378-396`.
  Fetch `/metadata` first and page `/outputs` in 50,000-row pages or per model/group.
- Recipe copy and the PCA bake loop: under 5% of wall time, left unchanged.
- Scenario D (200 groups, LightGBM) costs about 1.1 s per group with more system than user
  CPU time; likely LightGBM threading on tiny fits, not profiled.
- Old results files containing `NaN` return HTTP 500 from `/coefficients` (unchanged).

## Reproduce

Environment. This machine had no venv, so one was created with uv. The
sandbox blocks `~/.cache/uv`, so the cache goes in `$TMPDIR`:

```bash
export UV_CACHE_DIR="$TMPDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/py-tidymodels2/.python"
uv python install 3.12 && uv venv py-tidymodels2 --python 3.12 --allow-existing
uv pip install --python py-tidymodels2/bin/python -e . -r react-dashboard/backend/requirements.txt pytest pytest-xdist orjson httpx black
source py-tidymodels2/bin/activate
```

Before numbers, from the clean commit:

```bash
mkdir -p "$TMPDIR/head_c8f2b6cef" && git archive c8f2b6cef | tar -x -C "$TMPDIR/head_c8f2b6cef"
PYTHONPATH="$TMPDIR/head_c8f2b6cef" python scripts/bench_dashboard_large.py \
    --repeats 3 --sha c8f2b6cef --out "$TMPDIR/bench_before_large.json"
python scripts/bench_dashboard_executor.py --repeats 3 --sha c8f2b6cef \
    --src-root "$TMPDIR/head_c8f2b6cef" --out "$TMPDIR/bench_before_executor.json"
```

The combined before JSON is `$TMPDIR/bench_before_full.json`.

After numbers, from the working tree on an idle machine. Run with the
sandbox disabled so that `sysctl` fills the host block:

```bash
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
pip install -e . --force-reinstall --no-deps
python scripts/bench_dashboard_large.py --repeats 3 --out "$TMPDIR/bench_after_large.json"
python scripts/bench_dashboard_executor.py --repeats 3 --out "$TMPDIR/bench_after_executor.json"
```

Options: `--only A,D` (large bench) and `--only a` (executor) run a subset.
`--regen` rewrites the executor CSVs in `$TMPDIR/bench_dashboard_executor/`.
`--profile DIR` adds the cProfile run. Progress goes to stderr. The large
bench prints one indented JSON object on stdout. The executor bench prints
one JSON object on its last stdout line. Neither script starts a server.
