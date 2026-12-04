# Pytidymodels dependency contract

Dashboard work in this run did not edit `py_*`. These are the library facts the dashboard now depends on. No request was sent to another agent.

## Already used, no library change

| Dashboard call | Library symbol | Contract |
|---|---|---|
| `WorkflowExecutor._resolve_primary_metric` returns a canonical name such as `r_squared`, `rmsse`, `mase`, `winkler_score` | `py_tune` `TuneResults.select_best(metric)` | Exact string match on `metrics["metric"]`. The dashboard metric set must compute that same canonical name or finalization keeps the untuned fit. |
| `POST /api/backtest/diebold-mariano` | `BacktestResults.diebold_mariano_test(model_a, model_b, loss, alpha)` | Not `test_model_significance`. `loss` is `squared` or `absolute`. |
| `POST /api/optimize` | `optimize_inputs` | Already returns `converged`, `warnings`, `sign_check`. Linear constraints are `{coef, lb, ub}`. Integer decision vars are `{type: "integer", low, high}`. |
| `fit_nested` script emit | `Workflow.fit_nested` | Already accepts `min_group_size`, `per_group_prep`, `allow_pooled_fallback`. |
| `vfold_cv` script emit | `vfold_cv(..., seed=)` | `time_series_cv` has no `seed` parameter. The script does not invent one. |
| Reconcile | `py_reconcile.reconcile(..., residuals=)` | Residuals are passed only when every forecast series has a residual column of equal usable length. Otherwise the method error is returned to the UI. |

## Not requested

Influence-diagnostics UI, an outer-by-inner nested CV builder, and an “adopt 1-SE” refit were not built. They are not defects in this ledger.

## Blocked

Nothing in the dashboard diff waits on a new library SHA. If WLS still fails because stored residuals are not aligned to hierarchy names, that refusal is shown. A richer residual frame would be a later library or executor change, not a silent `py_*` edit from this run.
