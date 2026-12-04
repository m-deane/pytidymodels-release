# A4-glance-augment checkpoint

Wave: parity Top-15 sprint 20261101-160000-parity, Wave A
Gaps: metrics-postprocessing-43 (broom glance), metrics-postprocessing-44 (broom augment)
Agent: A4-glance-augment
Branch: cursor/glance-augment-8ec0
Base: origin/main 47cf656a (after rebasing onto #359 and #360)

## Shipped

- `py_parsnip/broom.py`: `glance()` and `augment()`, exported from `py_parsnip`.
- Methods on `ModelFit`, `NestedModelFit`, and `WorkflowFit`. Workflow `augment()` goes through workflow `predict()`, so `new_data` is preprocessed and the returned frame keeps the original columns.
- Unpenalized `linear_reg` `glance()` returns the 12 `broom::glance.lm` columns (df is the F numerator). Other fits widen the train rows of `extract_outputs()` stats (test split ignored). Nested fits are one row per group.
- `augment()` adds `.pred` and, when the outcome column is present, `.resid` (`y - .pred`). `.pred_lower` / `.pred_upper` are added when `predict(type="pred_int")` or `predict(type="conf_int")` succeeds. The caller frame is copied.
- `ModelFit.evaluate()` copies `test_data` and `original_test_data` before storing them.

## Golden fixture

`lm(mpg ~ wt + qsec)` on mtcars (32 rows). sklearn and statsmodels both match:

- r.squared 0.8264161273395514
- adj.r.squared 0.8144448257767618
- sigma 2.5961751150002894
- statistic 69.03310579931461
- p.value 9.394764807754636e-12
- df 2
- logLik -74.36024797011348
- AIC 156.72049594022695
- BIC 162.58343955142587
- deviance 195.4636316046562
- df.residual 29
- nobs 32
- Mazda RX4 `.pred` 21.8151085451, `.resid` -0.8151085451 (broom prints 21.8 / -0.815)

## Test evidence

- py3.12 full gate (pre-rebase patch, same diff): 11580 passed, 482 skipped, 1 xfailed, 15 failed, 26 errors in 3348s. Failures are `tests/test_mcp/*` `ModuleNotFoundError: fastmcp` (14 failed + 26 collection errors; CI ignores `test_mcp`) plus `test_public_methods_delegate_to_sibling_modules`, which failed only because `fit.py` was edited after xdist workers had imported it (`inspect.getsource` line drift). Re-run on the stable file: 4 passed.
- py3.12 touched suites after rebase onto 6edb52d5: `tests/test_parsnip` + `tests/test_workflows -m "not slow"` — 2397 passed, 119 skipped.
- py3.10 full gate on that same commit: 11621 passed, 482 skipped, 1 xfailed, 14 failed, 26 errors in 3310s. The 14 failures and 26 errors are the same `test_mcp` / `fastmcp` set. No parsnip failure.
- After rebase onto 47cf656a (`workflow_fit.py` also gained `bound_prediction`): glance + `test_model_spec_split` + `test_bound_prediction` — 29 passed on py3.12 and py3.10.
- black --check on the CI package list: unchanged (py3.12). flake8 `--select=E9,F63,F7,F82`: 0 on py3.12 and py3.10.
- mypy `py_hardhat py_parsnip --ignore-missing-imports`: 8 pre-existing errors on py3.12 (numpy 2.5) in `smooth_adam.py`, `parsnip_temporal_hierarchy.py`, `neuralforecast_nhits.py`, `hybrid_lm_gam.py`; 4 pre-existing on py3.10 in `base_ts_engine.py`, `statsmodels_arima.py`, `pymc_dynamic_reg.py`, `lifelines_survival.py`. None in `broom.py` or the glance/augment methods.

## Out of scope

broom `.hat` / `.cooksd` / `.std.resid`, textbook, dashboard, other Wave A gaps.
