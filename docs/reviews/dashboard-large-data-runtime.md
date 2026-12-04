# Dashboard runtime on large frames

Measured on 2026-10-23 on a 4-core host (pandas 3.0.6, scikit-learn 1.9.1).
Baseline is `cb95089e`. The React dashboard calls the same `Workflow.fit` /
`Workflow.fit_nested` path with `n_jobs` defaulting to 1
(`workflow_executor.py` `_exec_cfg.get("n_jobs", 1)` and
`workflowStore.ts` `parallelWorkers: 1`). No dashboard process was left running.

## Before / after

`scripts/bench_dashboard_large.py`. Each wall time is one run of that scenario.

| Scenario | Before (`cb95089e`) | After | Change |
|---|---:|---:|---|
| A. Standard fit. 60,000 × 16 predictors, `step_normalize` + `step_pca(num_comp=5)`, `rand_forest(trees=60)` | 5.263s (1 prep, 60,000 rows) | 1.617s (1 prep, 60,000 rows) | about 3.3× |
| B. Nested fit. 48,000 rows, 6 groups of 8,000, `step_normalize`, `rand_forest(trees=40)`, `per_group_prep=True`, `n_jobs=1` | 2.733s (7 preps, one of them the full 48,000-row panel) | 0.979s (6 group preps, largest 8,000 rows) | about 2.8× |
| C. Nested fit. 80,000 rows, 80 groups, `step_normalize` + `step_pca(num_comp=3)`, `linear_reg`, same nested defaults | 1.260s (81 preps, one full-panel) | 1.182s (80 group preps) | about 6%, neutral |

Scenario C is neutral because the unused full-panel prep was 0.02s and the
linear fits dominate. `largest_prep_sec` in the script sums every prep whose
row count equals the maximum, so the after value for C is the sum of 80
equal-sized group preps, not one call.

## Hotspots (measured, not guessed)

1. **Single-threaded sklearn forests on a large lone fit.**
   `cProfile` of `recipe → rand_forest(trees=80)` on 80,000 × 20 rows put
   almost all cumulative time in `sklearn/ensemble/_forest.py` `fit` and
   joblib. Direct `RandomForestRegressor` timings: 200 × 100 trees, 0.072s
   (1 thread) vs 0.083s (`n_jobs=-1`); 10,000 × 50 trees, 0.783s vs 0.280s;
   50,000 × 80 trees, 7.623s vs 2.013s; 80,000 × 100 trees, 16.541s vs
   4.156s. The recipe-wrapped 80,000-row forest was 11.084s with the
   estimator default and 2.895s with `n_jobs=-1`. The engine left `n_jobs`
   unset unless `set_inner_n_jobs()` had been called
   (`sklearn_rand_forest.py` `apply_ensemble_n_jobs`, previously
   `apply_inner_n_jobs`).

2. **Unused full-panel recipe prep inside `fit_nested`.**
   With `per_group_prep=True` and `allow_pooled_fallback=False` the old
   `Workflow.fit_nested` still called `preprocessor.prep` on the whole panel
   before any group fit. That recipe was only used for an undersized group
   when fallback is on, or when a group's own prep raised. Scenario B went
   from 7 prep calls (including 48,000 rows) to 6 group preps. Scenario C
   went from 81 to 80. A separate 40,000-row / 80-group linear nested fit
   spent 0.017s on that first full-panel prep and about 0.006s on each group.

3. **Repeated boolean masks when splitting groups.**
   `data[data[group_col] == group].copy()` once per group. On 200 groups ×
   120,000 rows that was 0.138s; one `groupby(..., sort=False, dropna=False)`
   pass was 0.032s. `dropna=False` keeps a missing label, which
   `Series.unique` also returns.

4. **Outer and inner pools on the same machine.**
   12,000 rows, 40 trees, 4 tasks: outer `n_jobs=1` and inner `n_jobs=-1`
   was 0.905s; outer 4 and inner -1 was 0.934s; outer 4 and inner 1 was
   1.879s (loky startup). The default dashboard path is outer `n_jobs=1`,
   so the win is inner parallelism. The clamp to one thread applies only
   inside a `parallel_map` worker (`parallel_utils.py` `safe_func` →
   `outer_parallel_scope`).

Not hotspots on this host, so left alone:

- `Recipe.prep` / `bake` `.copy()`. Pandas 3 copy-on-write made a 100,000-row
  lag / rolling / date / normalize recipe 0.084s.
- `to_dict("records")` on 80,000 × 13 was 0.233s.
- Unsampled permutation importance on 40,000 × 25 × 3 repeats was 0.299s.
  What-If already caps `sample_size=min(200, len(training_data))`.
- Frontend polling. No evidence it re-posts a finished fit.

## What changed

- `py_parsnip/utils/inner_parallel.py` `resolve_ensemble_n_jobs`. An explicit
  `inner_n_jobs` wins. Inside an outer worker the ensemble uses one thread.
  A lone fit of at least 8,000 rows sets sklearn `n_jobs=-1`. Smaller lone
  fits keep the estimator default (a few hundred rows are slower with a
  pool). Threshold sits between the 2,000-row and 10,000-row measurements.
- `Engine.apply_ensemble_n_jobs` (`engine_registry.py`). `rand_forest`,
  `extra_trees`, and `bag_tree` pass `parallel_when_large=True`. XGBoost,
  LightGBM, and CatBoost already default to every core, so they are only
  clamped to one thread inside an outer worker (`n_jobs` / `num_threads` /
  `thread_count`).
- `Workflow.fit_nested` (`workflow.py` `_nested_needs_eager_global_recipe`,
  `_prep_nested_global_recipe`, `_group_frames`). The pooled recipe is eager
  when prep is shared, or when `allow_pooled_fallback=True` and some but not
  all groups are shorter than `min_group_size`. A group prep that raises
  returns `__deferred_global_prep__`; the parent preps the pooled recipe
  once and retries that group, which keeps the existing
  "Falling back to global recipe" warning. Programming errors
  (`NameError`, `AttributeError`, `ImportError`, `SyntaxError`) still
  propagate. All-short panels still lower `min_group_size` and prep each
  group on its own rows.

Predictions of an 8,000-row forest with `set_inner_n_jobs(1)` and with the
automatic all-cores fit match within `atol=1e-8` (tree reduction order).

## Defaults that stayed

- `Workflow.fit_nested`: `per_group_prep=True`, `allow_pooled_fallback=False`,
  `min_group_size=30`.
- Recipe column default remains `all_numeric_predictors()` (outcome excluded).
- Dashboard `parallelWorkers` stays 1. The result-changing-defaults test
  locks that. The speedup is inside the engines the executor already calls.
- `step_select_shap` / `step_select_permutation` in the executor already
  build their forests with `n_jobs=-1`. Left as-is because the executor's
  outer `n_jobs` default is 1.

## Deferred

- Recipe copy elimination and the PCA bake column loop. Not the measured
  hotspot under pandas 3.
- Permutation-importance copy reuse and SHAP (`py_interpret` untouched;
  the shap extra is not installed here).
- Raising the dashboard `parallelWorkers` default. That would change the
  locked sequential default and nest with the new inner parallelism.
- Capping executor selection-step `n_jobs=-1` when the user sets outer
  `n_jobs` above 1. The default path is already the fast one.
