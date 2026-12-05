# Parity API homes

These are the teaching homes for the resampling, metric, workflow, recipe, tuning, stack, and forecast APIs that landed after the 2026-10 parity review, plus the horizon search in `py_optimize`. Each link is the section that holds a short example. The calls match the signatures on `main`.

`chronos_reg` is an optional extra. It is not in the dashboard catalog. Fitting it needs `pip install "py-tidymodels[chronos]"` and, unless the weights are already cached, `allow_download=True`. The textbook example does not download weights.

| API | Home |
| --- | --- |
| `initial_validation_split`, `initial_validation_time_split`, `validation_set` | [Chapter 5 — Three-way splits](chapters/05-spending-our-data.md#three-way-splits) |
| `glance`, `augment` | [Chapter 6 — Glance and augment](chapters/06-fitting-models-with-parsnip.md#glance-and-augment) |
| `bound_prediction` | [Chapter 8 — Bounding a point prediction](chapters/07-a-model-workflow.md#bounding-a-point-prediction) |
| `step_arrange`, unsupervised `step_corr`, supervised `step_select_corr` | [Chapter 9 — Arrange rows, then drop a correlated column](chapters/08-feature-engineering-with-recipes.md#arrange-rows-then-drop-a-correlated-column) |
| `weighted_interval_score` | [Chapter 13 — Weighted interval score](chapters/09-judging-model-effectiveness.md#weighted-interval-score) |
| `sliding_window`, `sliding_index`, `sliding_period` | [Chapter 18 — Sliding resamples](chapters/10-resampling-for-evaluating-performance.md#sliding-resamples) |
| `make_splits` | [Chapter 18 — One split from indices](chapters/10-resampling-for-evaluating-performance.md#one-split-from-indices) |
| `internal_calibration_split` (rsample only) | [Chapter 18 — An inner calibration cut](chapters/10-resampling-for-evaluating-performance.md#an-inner-calibration-cut) |
| `last_fit`, including a validation split | [Chapter 21 — Last fit](chapters/13-grid-search.md#last-fit) |
| `finalize_model`, `tunable`, `fit_best`, `add_resample_weights` | [Chapter 21 — Finalize, list, and weight](chapters/13-grid-search.md#finalize-list-and-weight) |
| `Stacks.fit_members` | [Chapter 149 — Refit the members that survived](chapters/20-ensembles-of-models.md#refit-the-members-that-survived) |
| `ForecastTable` | [Chapter 35 — A forecast table](chapters/21-time-series-forecasting.md#a-forecast-table) |
| `chronos_reg` | [Chapter 35 — Chronos-2](chapters/21-time-series-forecasting.md#chronos-2-optional-extra) |
| `optimize_path`, roll-forward, forecast scorer, `optimize_shared`, horizon desirability, MCP `optimize_inputs` | [Chapter 110 — A path of decisions](chapters/50-prescriptive-optimisation.md#a-path-of-decisions) |

Interval metrics in [Chapter 31](chapters/39-panel-guards-and-interval-metrics.md) stay on coverage, width, and the Winkler score. The weighted interval score lives in Chapter 13. The model catalog note for Chronos is in [Chapter 182](chapters/36-the-model-catalog-in-depth.md#chronos-2-is-not-in-the-catalog). The MCP argument list is also in [Chapter 85](chapters/44-mcp-for-modelers.md).

`internal_calibration_split` is only the rsample cut. `py_tune` and `py_workflows` do not call it. A workflow calibrator still uses its own time-ordered tail (`calibration_prop` / `data_calibration`).
