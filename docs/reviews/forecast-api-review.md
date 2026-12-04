# Forecast API review (R23)

Compared with modeltime `modeltime_forecast` as documented on 17 Oct 2026 at
<https://business-science.github.io/modeltime/reference/modeltime_forecast.html>.
Conformal intervals on that function landed in modeltime 1.2.8 (standard
workflow) and 1.3.0 (nested workflow), per
<https://business-science.github.io/modeltime/news/index.html>. modeltime
1.3.5's changelog entry is an ARIMA-XGBoost example fix, not a new conformal
feature.

## Parity with `modeltime_forecast`

| modeltime argument | Meaning on the modeltime page | py-tidymodels | Status |
|---|---|---|---|
| `h` | Horizon. Extends calibration data when there are no exogenous regressors. Phrases such as `"1 year"` are accepted. | `horizon` on `WorkflowFit.forecast` and `NestedWorkflowFit.forecast`. `h` is an alias. `resolve_horizon` (`py_workflows/forecast_args.py`) counts a phrase with a pandas `DateOffset` window at `pd.infer_freq`, including the leap day. A nested phrase is forwarded as `h=` so each group counts from its own last date. | Alias and phrase horizons shipped. |
| `new_data` | Future tibble (date plus exogenous columns). `NULL` forecasts the calibration data. | `new_data` must have `horizon` rows (`WorkflowFit.forecast` in `workflow.py`). Dates are taken from that frame when it has a datetime column. Omitting it builds a future frame of `horizon` rows from the training dates; it does not replay a held-out calibration set. | Future exogenous rows shipped for both paths (tests in `tests/test_workflows/test_forecast.py` `TestForecastWithNewData` and `TestForecastLinearReg`, plus `tests/test_workflows/test_forecast_parity.py`). Calibration-data default is not a modeltime table feature this library stores. |
| `actual_data` | Reference rows combined with the forecast and given `.key = "actual"`. | `prepend_actuals` in `forecast_args.py` stacks the frame and sets `.key` to `actual` or `prediction`. The column is absent when `actual_data` is omitted, so older callers keep their column set. | Shipped. |
| `conf_interval` | Coverage in (0, 1), default 0.95, from calibration residuals. | `conf_level` was already the coverage (`WorkflowFit.forecast` validates it before predicting). `conf_interval` is an alias and `alpha` is `1 - coverage`, both in `resolve_conf_level` in `forecast_args.py`. Disagreeing values raise `ValueError`. | Alias shipped. modeltime's default of always returning an interval is not copied: omitting the argument still returns a point forecast, which is what `conf_level=None` already did. |
| `conf_by_id` | Local intervals by a series id supplied to `modeltime_calibrate(id=)`. | No calibration id is stored. `WorkflowFit.forecast` raises `ValueError` when `conf_by_id` is set. `NestedWorkflowFit.forecast` accepts it only when it equals `group_col`, keeps the per-group split of `new_data` / `actual_data`, and does not forward the argument. | Shipped as a guard. No modeltime calibration table is stored. |
| `conf_method` | `conformal_default` (normal quantile of residuals) or `conformal_split` (Lei et al. 2018). | `None` still tries `conformal_predict` and, on `NotImplementedError`, `predict(type="conf_int")`. `"conformal_split"` calls `conformal_predict(..., method="split")` only. `"conformal_default"` calls `predict(type="conf_int")` only. Any other string raises `ValueError`. A method without `conf_level` / `conf_interval` / `alpha` raises `ValueError`. | Method switch shipped. Omitting it keeps the previous path. |
| `keep_data` | Keep `new_data` and `actual_data` columns beside the forecast. | Default `False` leaves columns unchanged. `True` copies `new_data` columns onto forecast rows and `actual_data` columns onto actual rows, skipping names already present. `.pred`, `date`, and `.key` are not dropped or renamed. | Shipped. Default preserves today's frames. |
| `arrange_index` | Sort by `.key`, model id, and time. Default keeps input order. | Default `False` keeps the `actual_data` stack order. `True` sorts by `.key` (`actual` then `prediction`) and then `date` (by `date` only when `.key` is absent). | Shipped. Default keeps input order. |

Output names differ on purpose. modeltime uses `.index`, `.value`, `.conf_lo`, `.conf_hi`. This library uses `date`, `.pred`, `.pred_lower`, `.pred_upper` (`workflow.py` `forecast` docstring at line 1777). Renaming them would break `plot_forecast` and the existing forecast tests.

## Standard path vs raw path

| Behaviour | Standard path (mold/forge, e.g. `linear_reg`) | Raw path (`fit_raw` / `predict_raw`, e.g. `arima_reg`, `prophet_reg`) |
|---|---|---|
| `new_data` exogenous columns | Required when the formula has predictors. `forecast` calls `predict` on the future frame (`workflow.py` inside `forecast`, after the future frame is built). | Same entry point. The engine consumes the frame via `predict_raw`. Covered by `TestForecastWithNewData` in `tests/test_workflows/test_forecast.py`. |
| Intervals | `conf_level` / `conf_interval` / `alpha` call `conformal_predict` (`workflow.py` line 1981). | Conformal raises `NotImplementedError` for a raw-path blueprint (`py_parsnip/model_spec.py` lines 1430–1440 and 1738–1743). `forecast` then tries `predict(type="conf_int")` (line 1998) and otherwise returns the point forecast with a warning. |
| `explain_plot` | `WorkflowFit.explain` forwards to `ShapEngine.explain` (`workflow.py` line 2540 region, `explain` just above `explain_plot`). | `ShapEngine.explain` raises `NotImplementedError` for raw-path engines (`py_interpret/shap_engine.py` lines 197–233). The message points at `fit.sensitivity(..., method="pfi"|"pdp"|"ale")`. |
| Nested / grouped | `NestedWorkflowFit.forecast` (line 3584) calls each group's `WorkflowFit.forecast` and attaches `group_col`. | Same loop. A group whose `new_data` slice is empty is skipped with a warning; if every group fails, `ValueError` is raised (the block after the loop). |

## Edge cases

1. `horizon <= 0` raises `ValueError` (`resolve_horizon`, `forecast_args.py` line 16; also asserted in `TestForecastInvalidInputs`).
2. `new_data` row count must equal `horizon` (`workflow.py` line 1832).
3. `conf_level` outside (0, 1), including `95`, raises `ValueError` (`forecast_args.py` `_as_coverage` line 48). Tests: `tests/test_workflows/test_forecast_conf_level.py`.
4. `horizon` and `h`, or `conf_level` / `conf_interval` / `alpha`, must agree (`forecast_args.py` lines 16 and 65).
5. Training dates with no inferable frequency warn and fall back to an integer index (the `pd.infer_freq` block inside `WorkflowFit.forecast`).
6. A recipe that drops future rows aligns dates by surviving row label, not by position (`_surviving_predict_index`, `workflow.py`).
7. An auto-built horizon for a lag recipe carries the outcome as NaN and predicts recursively (`_forecast_lag_recipe_recursive`).
8. Nested `actual_data` without `group_col` raises `ValueError` (nested `forecast`, just before the group loop).
9. `explain_plot` on a raw-path fit is `NotImplementedError` (see the matrix). This review does not change that contract.

## What this change does not claim

modeltime intervals are computed from a calibrated out-of-sample residual set (`modeltime_calibrate`). This library's `forecast(..., conf_level=)` uses the conformal helper when the engine supports it, and native `conf_int` otherwise. That is not a claim that every engine now emits split-conformal intervals on the forecast horizon.
