# A3-bound-prediction — metrics-postprocessing-29

## Scope

Gap `metrics-postprocessing-29` only. Add `bound_prediction` to the py_workflows postprocessor (R `probably::bound_prediction` / `tailor::adjust_numeric_range`): truncate numeric `.pred` to `[lower_limit, upper_limit]`. `None` / `NA` leaves that side open (`[0, Inf)` is `(0, None)`).

`clip` stays. It delegates the `.pred` clamp to `bound_prediction` and still truncates the other numeric prediction columns. When both are set, `bound_prediction` owns `.pred`.

Applied on predict / forecast / conformal (existing `apply_postprocessor`) and stamped onto `evaluation_data["test_predictions"]` after `WorkflowFit.evaluate`, so holdout metrics and `fit_resamples` (which calls `predict`) see the bounds.

Out of scope: dashboard, textbook, streamlit_docs, ForecastTask, package renames.

## Shipped

- `py_workflows.bound_prediction` and `Workflow.add_postprocessor(bound_prediction=)`.
- `clip` delegates `.pred` and remains backward compatible.
- Golden fixture `GOLDEN_BOUND_PREDICTION_0_INF`: input `[-1.5, -0.25, 0, 0.5, 2.5, NA]` → `[0, 0, 0, 0.5, 2.5, NA]`.
- Tests: direct ifelse cases, regression predict vs the fixture, evaluate RMSE, `fit_resamples`.

## Test evidence

- py3.12 and py3.10 touched: `test_bound_prediction.py`, `test_postprocessor.py`, `test_calibration.py` — 41 passed.
- py3.10 full gate, same command, 1:04:29: 12405 passed, 497 skipped, 1 xfailed, 7 failed. Five match the main MCP failures above. `test_boost_tree_default_grid` hit the 600s MCP computation timeout under full-suite load. `test_early_stopping` asserted `min_resamples < 10` and saw 10 (known race flake; passed on an immediate rerun).
- py3.12 full gate `pytest tests/ --ignore=tests/test_mlflow/ --ignore=tests/test_bayes/ -n auto`: 11583 passed, 482 skipped, 1 xfailed. 14 failed + 26 errors were `tests/test_mcp` without fastmcp (`ModuleNotFoundError`). With fastmcp, `pytest tests/test_mcp -m "not slow"`: 835 passed, 5 failed. Those 5 fail identically on `origin/main` at `7a51f024` (markdown export, naive-bayes metric list, reconcile labels, tool-use eval, holdout table parse).
- flake8 `--select=E9,F63,F7,F82` on the CI package list: 0.
- black line-length 100 on touched files: clean.
- mypy `py_hardhat py_parsnip`: 8 pre-existing errors on main (smooth_adam, neuralforecast_nhits, parsnip_temporal_hierarchy, hybrid_lm_gam). None in this diff.
