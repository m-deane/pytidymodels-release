# Verification follow-ups, 2026-11-07

Source: workflow `wf_36dc9706-909` (three agents). Numbers below are the agents' reported results; the orchestrator re-read the diffs but did not re-run the suites.

## Full gate on main (843abd2 + backend.py), `-n 4`, py3.13
12792 passed, 544 skipped, 1 xfailed, 3 failed, 1 collection error (1h52m).

| Item | Status | Evidence / cause |
|---|---|---|
| `test_generated_catalog.py` collection error | Environmental | fastapi absent in gate venv; 13 passed in dashboard venv |
| `test_mcp/test_tuning.py::test_boost_tree_default_grid` | Not reproduced | Timed out at 600 s under xdist; passes alone (5 s) and in serial reruns. Cause unconfirmed (xdist load suspected) |
| `test_race_anova::test_early_stopping` | Not reproduced | Asserted `10 < 10` once; 22 passed + 1 xfailed on rerun. Cause unconfirmed |
| `test_step_front_door` | Real drift + env issue | On py3.11 `step_select_knockoff` default is `'lasso'`, golden file says `'lasso_coef'`. On py3.13 all 180 differ because `ast.dump` omits empty fields. NOT fixed here |
| `tests/test_mlflow` | Environmental | 13 collection errors without mlflow; 210 passed with mlflow 3.17.2 |
| 3 slow dashboard tests | Not covered | Never completed |

No nested-CV or tuning defect found.

## Probes (new tests, 6 passed in 82 s)
- `hybrid_model` prophet_reg + boost_tree[lightgbm], prophet_reg + boost_tree[catboost], arima_reg(auto_arima) + lightgbm: fit, predict (finite `.pred`) and `extract_outputs` work. Pinned in `tests/test_parsnip/test_hybrid_model_routes.py`.
- **Gap found, not fixed:** `fit.sensitivity(method="pfi")` on `survival_reg` raises `SensitivityError: No variables resolved`. The lifelines engine returns a dict blueprint, and PFI scores with R². A fix needs survival-aware binding and a concordance-index scorer. `tests/test_sensitivity/test_pfi_survival_parallel.py` pins the error and says so.
- PFI `n_jobs` is ignored in baked mode, so the n_jobs=2 vs 1 equality test is trivially true; it documents that, it is not evidence of a parallel path.

## `tests/test_bayes` triage
Before: 204 passed, 10 failed, 9 errors. After: 57 passed, 2 failed in the three edited files.

Updated to the current API, behaviour still asserted: `StepPCA(prefix=)` (never existed), `vfold_cv(random_state=)` -> `seed=` (fixed all 9 errors), `collect_metrics(by_group=)` on `fit_global` results, `results[0]['fit']` -> `get_fit(id)`, `show_best` -> `rank_results(n=1)`, unseen hierarchical group now asserts the warning and a finite prediction, empty `WorkflowSet` now asserts it constructs and fits to empty results.

Still failing (not hidden):
1. `test_workflow_bayes_convergence_in_outputs`: seed-sensitive `rhat < 1.01` (seeds 42, 1 fail; 2-5 pass; numpy 2.4.6 / pytensor 2.31.7).
2. `test_workflowset_fit_resamples_logistic`: library gap. `fit_resamples` predicts with `type="numeric"`, which `logistic_bayes` rejects; the test also uses regression metrics on a binary outcome.

## Open items
- `step_select_knockoff` default vs golden file; make the signature test Python-version independent.
- PFI for `survival_reg`.
- Classification-aware `fit_resamples` prediction type.
- Add `psutil` and `pytest-asyncio` to `react-dashboard/backend/requirements.txt` (not done).
