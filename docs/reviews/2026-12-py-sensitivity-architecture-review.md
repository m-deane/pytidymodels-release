# py_sensitivity architecture review, December 2026

Reviewed on `3ae628157` (PR #606) and re-checked after the fixes on `textbook-refresh/ws2-sensitivity-review`.

The package is one dispatcher (`sensitivity` in `py_sensitivity/core.py`) and a dict of engine functions (`ENGINE_REGISTRY` in `py_sensitivity/engines/__init__.py`). `WorkflowFit.sensitivity`, `NestedWorkflowFit.sensitivity` and `WorkflowSet.sensitivity` live outside the package and call that dispatcher, or `compare_sensitivity` when there is one fit per group or workflow. `BacktestResults.sensitivity` does the same through `py_backtest.stored_sensitivity`. I did not need to change those seams.

`PreprocessBridge` (`py_sensitivity/preprocess.py`, 1,163 lines) owns baking, the raw-to-baked name map, and the history buffer. History-dependent steps come from `py_recipes.history_registry` (`py_sensitivity/ts_utils.py:144`). There is one list. `SensitivityResult` (`result.py`) forces one scores schema. `importance_std` means a different thing per method, and the class docstring says which. `plots.py` picks a Plotly figure from `method`. It imports `py_visualize.themes`.

## Findings

| id | severity | file:line | evidence | status |
| --- | --- | --- | --- | --- |
| F1 | high | `py_sensitivity/engines/_common.py:86` and `:187` | A bare `linear_reg(engine="statsmodels")` or `boost_tree(engine="xgboost")` `ModelFit` is trained on an `Intercept` column. `build_feature_matrix` looked for that column in the caller's frame and raised `SensitivityError: ... missing columns ['Intercept']`. Same call through a `Workflow` worked, because `mold` adds the column. Issue 553. | Fixed. A missing intercept is filled with ones. A missing predictor still raises. |
| F2 | high | `py_sensitivity/core.py:452`, `py_sensitivity/preprocess.py:934`, `py_sensitivity/h_statistic.py:154`, `py_sensitivity/engines/pdp_2d.py` and `ale_2d.py` | Formula `y ~ x1 + x2 + x1:x2` fitted `x1:x2` with coefficient 3 and the main effects at 0. PDP of `x1` edited only the baked `x1` column, so the slope was about 0. The marginal effect is `3 * mean(x2)` (11.98 on the probe, means near 2 and 4). H² on that fit was 0. `pdp_2d` and `ale_2d` surfaces were flat to 1e-15. Default PFI put all the importance on the name `x1:x2` (about 2.0) and about 0 on `x1` and `x2`. Tornado already shocked the raw column and matched the closed form `2 * 3 * 0.1 * mean(x2)` = 2.396. | Fixed. Constructed columns stay on raw, and the baked-only pair methods rebuild them. Centered product H² is 0.998. Additive `y ~ x1 + x2` H² stays under 1e-8. |
| F3 | medium | `py_sensitivity/caveats.py:16` | `oat` recorded `correlated_features`. `tornado` and `elasticity` move one input the same way and recorded nothing on a pair correlated at about 1. | Fixed. Both methods now record that caveat. The oat message still contains the word `OAT`. |
| F4 | medium | `py_sensitivity/core.py:298`, `py_sensitivity/engines/pfi.py:120` | `n_jobs=2` on PFI warned and stored `metadata['n_jobs'] == 1`. The same argument on PDP was swallowed by `**_unused` with no warning. No engine in this package runs the sweep in more than one process. | Fixed. A method whose signature does not name `n_jobs` warns. `n_jobs=1` stays quiet. |
| F5 | medium | `py_sensitivity/engines/morris.py:108` and `:168` | A constant column was widened by 1e-9 so SALib would accept the range, and the result carried no caveat. An all-constant variable list returned a near-zero effect. | Fixed. A constant input among varying ones gets caveat code `constant_input`. If every analysed input is constant, `SensitivityError`. |
| F6 | medium | `py_sensitivity/preprocess.py:191` | `history_buffer` used `frame_a or frame_b`. A stored DataFrame has no truth value, so the line raised `ValueError` the first time a bare `ModelFit` was asked whether it had constructed columns. | Fixed. The first present frame is returned. |
| F7 | low | `py_sensitivity/plots.py:101` | `importance_bar` draws `importance_std` as an error bar whenever the column is filled. For PFI that is repeat noise. For OAT it is the spread of the shock grid, and for Morris it is sigma. The default Morris plot is `morris_ee_scatter`, so the bar is what you get only if you ask for `plot_type='importance_bar'`. | Deferred. |
| F8 | note | SALib `analyze/morris.py`, `_compute_elementary_effects` with `scaling=False` | On `y = 1.5 + 2 x1 - 0.5 x2`, PDP slopes matched 2 and -0.5. Morris `sigma` was about 0. `mu*` was 8.80 and 3.41, which is the coefficient times the input range: SALib divides by the unit-hypercube step, not by the step in the original units. | Not a defect. Document it as the unscaled elementary effect. |

## Public API

Exported from `py_sensitivity/__init__.py` (`__all__`). Nothing in this list was renamed or removed.

`sensitivity`, `compare_sensitivity`, `SensitivityResult`, `PreprocessBridge`, `VariableBinding`, `SensitivityError`, `MissingHistoryBufferError`, `UnresolvedVariableError`, `IncompatibleMethodError`, `is_time_series_fit`, `is_raw_path_fit`, `required_history_buffer`, `TIME_SERIES_MODEL_TYPES`, `SUPPORTED_METHODS`, `sensitivity_caveats`, `h_statistic`, `ImportanceStability`, `importance_over_resamples`, `build_importance_resamples`, `plot_importance_stability`, `plot_sensitivity`, `importance_bar`, `curve_line`, `heatmap_2d`, `tornado_chart`, `morris_ee_scatter`.

`SUPPORTED_METHODS`: `pfi`, `pdp`, `pdp_2d`, `ice`, `ale`, `ale_2d`, `oat`, `tornado`, `elasticity`, `morris`, `h_statistic`. There is no `scenario` and no `sobol`.

New methods on the existing class `PreprocessBridge`, not new package-level names: `constructed_columns()` and `has_constructed_columns()`. `engines/_common.py` gained `_prepare_design`, `rebuild_constructed` and `mean_prediction_at`. Those three are not exported.

`importance_over_resamples(..., method="shap")` (`stability.py:464`) is the mean absolute linear contribution `(x - mean_train) * coefficient` from `extract_outputs()`. A tree or a raw-path model raises `SensitivityError`. It does not call the shap package.

## WS4 must update

Behaviour that changed, and the pages that still describe the old behaviour (`docs/user_guide/sensitivity.rst` is the one I checked; the textbook chapters are yours):

1. PDP, ICE, ALE and PFI on a fit whose design rebuilds columns (`x1:x2`, an `I()` term, a recipe column with two parents) run as `perturb='raw'` and say so in a `UserWarning` when the request was baked. The result's `perturb` is `'raw'`. PDP slope of `x1` in `y = b * x1 * x2` equals `b * mean(x2)`.
2. Those constructed names are left out of the default variable list. `variables=["x1:x2"]` still resolves the design column.
3. `h_statistic`, `pdp_2d` and `ale_2d` recompute constructed columns when both names in the pair are raw columns. On a centered product, H² is about 1 (0.998 at `grid_resolution=8`). On an additive linear model it stays about 0. H² on an uncentered product can be small, because most of `x1*x2` is then in the marginals. Say that if a chapter prints H².
4. A bare `ModelFit` from the statsmodels or xgboost engine accepts `sensitivity()`. The old error was `missing columns ['Intercept']`.
5. `tornado` and `elasticity` now include `correlated_features` in `metadata['caveats']` when a pair is correlated at 0.8 or more. `oat` already did.
6. `n_jobs` other than 1 or `None` warns on every method whose engine does not name the parameter. PFI already warned and still records `metadata['n_jobs'] = 1`.
7. Morris adds caveat code `constant_input` when an analysed column is constant. If every analysed column is constant, it raises `SensitivityError`.
8. `docs/user_guide/sensitivity.rst` still says nine engines, PDP columns `value` / `yhat`, PFI column `std`, `n_repeats` default 5, `metric` default `"rmse"`, `plot(kind=...)`, `sample_n=50`, `pct_change=0.01`, and `compare_sensitivity` called on a `SensitivityResult`. The live names are `feature_value` / `effect`, `importance_std`, default `n_repeats=10`, default metric R² (`metric=None`), `plot(plot_type=...)`, `sample_size`, `shock_pct`, and `compare_sensitivity({label: fit}, data)`. The method table omits `pdp_2d`, `ale_2d` and `h_statistic`. OAT's default grid is the proportional shocks `(-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2)`, not ±1 standard deviation. `shock_type="sd"` is the standard-deviation shock.

Tornado numbers on a formula interaction were already the closed form. Only the caveat is new there.

## Deferred

`preprocess.py` should be split into the ancestry walk, the bake adapters, and the outcome probe. I left it as one module. The sweep loops in PDP, ICE, H, `pdp_2d` and both ALE engines still each copy the frame. `quantile_grid` and `bin_edges_from_quantiles` are the shared pieces. Pulling the loops into one evaluator is a larger edit than this review should ship.

`importance_bar` should draw error bars only for PFI (F7).

Morris `mu*` should be described as SALib's unscaled elementary effect (F8). Scaling it by the input range would change every Morris number in the textbook.

## Out of scope

`docs/user_guide/sensitivity.rst`, the textbook chapters, and `WorkflowFit.sensitivity`'s docstring (it lists the methods and skips `h_statistic`) belong to other files. `py_interpret.explain_plot` still raises `NotImplementedError` on a raw-path engine. The user guide already points those fits at `method="pfi"` or `method="pdp"`.

Issue 553 also lists defects in `py_optimize`, `py_signals`, `py_tune` and elsewhere. I did not touch them. The sensitivity item in that issue is F1.
