<!-- Kept in step by hand with docs/api/sensitivity.rst. The sync script named in older copies of this file is not in the repo. -->

# py-sensitivity

Perturbation analysis on a fitted model. Version 1.1.0. Every name in `py_sensitivity.__all__` is listed here.

```text
from py_sensitivity import (
    sensitivity, compare_sensitivity, SensitivityResult,
    PreprocessBridge, VariableBinding,
    SensitivityError, MissingHistoryBufferError,
    UnresolvedVariableError, IncompatibleMethodError,
    is_time_series_fit, is_raw_path_fit, required_history_buffer,
    TIME_SERIES_MODEL_TYPES, SUPPORTED_METHODS, sensitivity_caveats,
    h_statistic, ImportanceStability, importance_over_resamples,
    build_importance_resamples, plot_importance_stability,
    plot_sensitivity, importance_bar, curve_line, heatmap_2d,
    tornado_chart, morris_ee_scatter,
)
```

`SUPPORTED_METHODS` has 11 names: `pfi`, `pdp`, `pdp_2d`, `ice`, `ale`, `ale_2d`, `oat`, `tornado`, `elasticity`, `morris`, `h_statistic`. Anything else raises `SensitivityError`. There is no `sobol` and no `scenario`.

## sensitivity

```text
sensitivity(
    fit, data, method="pfi", variables=None, target=None, perturb=None, *,
    n_repeats=10, sample_size=None, history_buffer=None,
    exclude_deterministic=True, exclude_features=None, random_state=42,
    n_jobs=1, caveats=True, **method_kwargs,
) -> SensitivityResult
```

`n_repeats` defaults to 10. `metric` is not a parameter of this function. Pass it for PFI, where `None` means R squared. The short names `r_squared`, `mse`, `neg_mse`, `rmse` and `neg_rmse` are accepted.

Default `perturb` is baked for `pfi`, `ale`, `ale_2d`, `pdp_2d` and `h_statistic`, and raw for `pdp`, `ice`, `oat`, `tornado`, `elasticity` and `morris`. A raw-path time-series fit defaults to raw except for the three baked-only methods. On a formula workflow with no history-dependent steps, a raw default falls back to baked with no warning. `perturb="raw"` passed by the caller warns, then falls back. `perturb="shuffled"` raises `SensitivityError`.

A keyword the method does not take raises `SensitivityError` and lists the allowed names. A keyword passed as `None` is skipped. PFI accepts `n_jobs` and ignores every value other than 1 or `None`: it warns, and `metadata['n_jobs']` is 1.

`caveats=True` stores `sensitivity_caveats` on `metadata['caveats']` and sets `metadata['caveats_scanned']` to True. `caveats=False` leaves both keys unset.

`fit.sensitivity(...)` on a model fit, a workflow fit, a nested fit and a `WorkflowSet` calls this function. `BacktestResults.sensitivity` is on `py_backtest` and needs `keep_fits=True`.

## SensitivityResult

Attributes: `method`, `perturb`, `scores`, `curves`, `metadata`.

Methods: `top_n`, `filter_variables`, `to_frames`, `confidence_intervals(alpha=0.05)`, `plot(plot_type=None)`. There is no `to_dict()`. `plot_type` is `importance_bar`, `curve_line`, `heatmap`, `tornado_chart` or `morris_ee_scatter`.

`confidence_intervals` fills bounds for PFI only. Aggregate rows and every other method get missing bounds. `importance_std` is shuffle noise for PFI, the spread along the shock grid for OAT, a copy of Morris `sigma`, and the spread of surface cells for a 2-D method.

Curve frames use `feature_value` and `effect`, plus `feature_value_2` on the 2-D methods and `observation_id` on ICE.

## compare_sensitivity

```text
compare_sensitivity(
    fits, data, method="pfi", *,
    label="model_id", aggregate="mean", include_aggregate=True,
    allow_partial_aggregate=False, data_selector=None, **kwargs,
) -> SensitivityResult
```

`fits` is a dict of fitted objects, not a dict of results. Aggregate rows exist for `pfi`, `pdp`, `ice` and `ale`. `metadata['perturb_by_fit']` records each fit. `result.perturb` is `"mixed"` when they differ, with a warning.

## PreprocessBridge and VariableBinding

`PreprocessBridge(fit, history_buffer=None)` maps a user-facing name to baked columns. `resolve_variables` returns `VariableBinding` records (`baked_columns`, `primary_column`, `requires_history`, `origin_steps`). `required_history()` delegates to `required_history_buffer`. A short buffer raises `MissingHistoryBufferError`. An unknown name raises `UnresolvedVariableError`.

## Exceptions

`SensitivityError` is the base. `MissingHistoryBufferError`, `UnresolvedVariableError` and `IncompatibleMethodError` are subclasses.

`IncompatibleMethodError` is what `pdp_2d`, `ale_2d` and `h_statistic` raise on a raw-path fit. The message says "raw-path time-series engine" even when `is_time_series_fit` is False, which is the case for `survival_reg`.

## Time-series predicates

`is_time_series_fit(fit)` is False for an ordinary formula fit and for `survival_reg`. It is True when the engine has `fit_raw` (and the model is not `survival_reg`), or when `spec.model_type` is in `TIME_SERIES_MODEL_TYPES` (37 names, including `arima_reg` and `naive_reg`).

`is_raw_path_fit(fit)` is True for every time-series fit and for `survival_reg`.

`required_history_buffer(prepared_steps)` returns the history rows a raw perturbation needs. An empty list returns 0.

## sensitivity_caveats

```text
sensitivity_caveats(
    method, data, features=None, target=None, n_bins=None,
    corr_threshold=0.8, min_rows=100, min_rows_per_bin=10,
) -> list
```

Codes: `small_sample`, `correlated_features` (for `pfi`, `pdp`, `ice`, `morris` and `oat`), `correlation_scan_skipped` above 500 numeric columns, `sparse_ale_bins` when ALE bins are thin. Morris adds `morris_off_support` from the engine.

## h_statistic

`h_statistic(fit, data, pairs, grid_resolution=20)` returns Friedman's H on the percentile grid, clipped to `[0, 1]`. `method="h_statistic"` stores H squared in `importance`. Unknown pair names are skipped with a warning.

## Stability

`importance_over_resamples(workflow, resamples, method="pfi", groups=None, n_repeats=5, metric=None, random_state=42)` refits each analysis window and scores the assessment rows. `method` is `"pfi"`, `"lofo"` or `"shap"` (linear only). A stored fit is never scored. The return value is an `ImportanceStability` with `.detail` and `.summary`.

`build_importance_resamples(data, max_splits=5)` builds the splits. `plot_importance_stability(result)` draws them.

A point-in-time block whose analysed predictors are all constant or all missing raises `SensitivityError` and names `future_predictors`.

## Plot helpers

`plot_sensitivity` dispatches to `importance_bar`, `curve_line`, `heatmap_2d`, `tornado_chart` or `morris_ee_scatter`. An unknown `plot_type` raises `ValueError` and lists those names. `curve_line` draws at most `max_ice_curves` ICE lines (default 50). `heatmap_2d` needs a `feature_value_2` column.

## Optional extra

Morris needs SALib. Without it, `method="morris"` raises `SensitivityError`. Install with `pip install -e ".[sensitivity]"` (SALib and PyALE).
