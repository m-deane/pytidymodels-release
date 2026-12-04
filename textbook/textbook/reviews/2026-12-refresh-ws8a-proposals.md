# WS8A proposals: chapters 01-33

Reviewed against the library at `3ae62815`. A row is a section that could be added. The citation is a function that exists. "Implemented" means this refresh added a short, runnable version. Everything else is for WS9 and the maintainer. No files were renamed.

## Implemented in this refresh

| Chapter | Where | What | Citation |
|---|---|---|---|
| 01 | Package tables | Layer 0 and the five extension packages that were missing from the count of 23 | `py_core.catalog.list_models`, `py_core.catalog.list_steps` |
| 03 | After the formula syntax, before mold/forge | What `mold()` evaluates, and the stricter dashboard check | `py_hardhat.formula_safety.check_formula_expressions`, `allow_unsafe_formulas`, `validate_formula` |
| 09 | Under "Comparing Metrics on Different Scales" | Pointer from metric scale to input sensitivity | `py_sensitivity` via `WorkflowFit.sensitivity` (Chapter 34) |
| 18 | "Raw-path time series fits" | `explain()` raises `NotImplementedError`; hybrids and PyMC noted; Part XII linked | `py_interpret.shap_engine.ShapEngine.explain`, `py_sensitivity.ts_utils.is_raw_path_fit`, `py_interpret.hybrid_shap.explain_hybrid` |
| 19 | After the point-prediction opening | Interval width vs which inputs move the point | `WorkflowFit.sensitivity` |
| 30 | Studio tabs, model count, profiler | Tabs match `DASHBOARD_TABS`; catalog count matches `list_models()`; profiler is in the tree | `py_core.catalog.list_models` |

## Still proposed

### Chapter 01

A one-page "which package do I import?" worked example that calls `list_models()` and `list_steps()` and prints the lengths (77 and 184 on this tree). The tables now state the numbers. A live print would keep them from drifting. Place it after the package tables.

### Chapter 02

Column names that are not Python identifiers. `py_hardhat.formula_safety` allows backtick quoting and `Q("name")` inside `check_formula_expressions`. Chapter 2's pandas primer never shows a formula. A 15-line fence after the column-selection section would.

### Chapter 04

`py_rsample.initial_split.initial_time_split` on the gas series the chapter already plots, with `prop=` and a printed `RSplit.describe()`. The chapter argues for a time split and does not call it. Place it after the chronological-split section.

### Chapter 05

`drop_na_target` on `py_rsample.sliding.sliding_period` (and the other splitters that take it). Chapter 5 spends the sample and does not say what happens to a NaN target. One fence, after the first splitter.

### Chapter 06

`py_parsnip.multi_predict.multi_predict` for `nearest_neighbor` (`neighbors=`), `boost_tree` (`trees=`) and penalised `linear_reg` (`penalty=`). The chapter builds specs and never predicts several sub-models from one fit. Place it after `predict()`. Worth its own section; the boost_tree case needs a fitted model, so it is longer than a footnote.

### Chapter 07

`Workflow.fit(fold_context=...)` forwarding to `Recipe.prep`. Chapter 21 and Chapter 28 use `FoldContext` later. The workflow chapter is where the argument belongs, next to `fit()`. `py_recipes.fold_context.FoldContext`.

### Chapter 08

`Recipe.step_log` defaults to `inplace=False` and writes `y_log`. The leakage exercise in this chapter passes `inplace=True` on purpose and never says what you get if you leave the argument out. Four lines under the log-outcome hazard would do it. Same default on `step_sqrt`, `step_boxcox`, `step_yeojohnson`, `step_inverse`.

### Chapter 09

`py_yardstick.directions.TARGET_VALUED_METRICS` and `resolve_metric_direction`. The chapter ranks with RMSE. It does not say that `me` and `interval_coverage` refuse to rank until you register a direction. Place it next to `metric_set()`.

### Chapter 10

`py_rsample.nested_resamples` (outer x inner). The chapter's `time_series_nested_cv` is per-group single-level CV. Readers mix the two names up. A short contrast, with the nested driver left to Chapter 102, belongs after the CV section. `py_tune.nested_tune` is the driver to name, not to re-teach.

### Chapter 11

`WorkflowSetResults.rank_results(type="long")`. The chapter already warns that the default frame is wide. The long shape (`rank`, `wflow_id`, `metric`, `mean`, `std_err`, `n`) is the one people try to index and don't find. A few lines under the `metric=` pitfall.

### Chapter 12

`tune_random(..., size=)` and the deprecated `n=` alias (`py_tune.tune.tune_random`). The overfitting chapter introduces search without showing how a random draw is sized. Place it where the chapter first mentions a search.

### Chapter 13

`TuneResults.select_by_pct_loss` (`py_tune.tune.TuneResults.select_by_pct_loss`). Grid search currently stops at `select_best()`. Percent-loss selection is the rule that keeps a simpler neighbour of the winner. Needs `order_by`. Its own short section after `select_best()`.

### Chapter 14

`IterationState.check_fingerprint` and `on_fingerprint_mismatch` (`py_workflows` / `py_workflowsets.iterative_search`). The chapter runs a search. It does not say what happens when you resume on a different frame. Place it next to `state_path=`.

### Chapter 15

`WorkflowSetResults.pareto` (`py_workflowsets`, using `py_recipes.utils.nsga2.fast_non_dominated_sort`). Desirability is taught. The non-dominated front over several metrics is not. One call after the desirability example, on the same results object.

### Chapter 16

Leave `step_umap` and `step_pca_sparse` where they are (the chapter already points at Chapter 98). Optional: a sentence that `step_pca_sparse` is sklearn `SparsePCA`, so nobody goes looking for a second implementation.

### Chapter 17

Leave the likelihood encodings. The chapter already sends `step_lencode_bayes`, `step_lencode_glm` and `step_lencode_mixed` to Chapter 98.

### Chapter 18

A worked `explain_hybrid()` on `arima_boost` or `prophet_boost`: tree SHAP on the booster, and an honest flag when the trend has no exogenous coefficients (`py_interpret.hybrid_shap.explain_hybrid`). This refresh only says the branch exists. A full run needs `shap` and a hybrid fit, so it stays a proposal.

### Chapter 19

`WorkflowFit.conformal_predict` is the chapter. What it does not show is a raw-path series, where the interval and the sensitivity question come apart. The new paragraph points at Chapter 34. A numeric example on `arima_reg` (coverage on a holdout, then `sensitivity(..., perturb="raw")`) is a later section, not a footnote.

### Chapter 20

`BlendedStack.get_calibration_residuals` and the blocked out-of-fold half-width behind `predict(type="pred_int")` (`py_stacks`). The ensembles chapter blends points. It does not say where the constant half-width comes from when you ask for an interval. Place it after the first blend.

### Chapter 21

`py_parsnip` `temporal_hierarchy` (`method="bottom_up"` or `"average"`). Forecasting covers ARIMA, direct horizons and breaks. It does not show the two-level seasonal-naive reconciler. A short spec next to the seasonal models. Do not describe it as a full thief port.

### Chapter 22

`ModelFit.update` / `WorkflowFit.update` (`py_parsnip.fit.ModelFit.update`, `py_workflows.workflow_fit.WorkflowFit.update`). Moment-matching the current posterior into a new prior, then MCMC on the new batch only. Implemented for the four `py_bayes` PyMC engines. `dynamic_reg` raises `NotImplementedError`. Place it after the first PyMC fit. It is a real section, not an aside, because the reader has to see that the original fit is unchanged.

### Chapter 23

`NestedWorkflowFit.reconcile` already warns when `new_data` is omitted. The chapter shows the call. A one-line note that in-sample reconciliation raises `UserWarning`, and that a fit with no group training data raises `ValueError`, would match the code. `py_workflows` `NestedWorkflowFit.reconcile`.

### Chapter 24

`min_group_size` (default 30) and `allow_pooled_fallback` (default `False`) on `Workflow.fit_nested`. If the chapter still shows the old pooled fallback as the default, correct it. If it already skips undersized groups, add only the warning text: the skip names the other groups' rows. `py_workflows.workflow.Workflow.fit_nested`.

### Chapter 25

`step_select_grouped` takes the page's group column and must be run on the pooled frame. The advanced selection chapter is the library home for it (`py_recipes` front door). One example with two groups and a printed keep-set.

### Chapter 26

`causal_forest` feature importances from `extract_outputs()` measure heterogeneity, and a `rand_forest` importance on the same frame measures outcome prediction. The exercises may already say this. If the body never shows the two frames side by side, that comparison is the missing section. `py_parsnip.models.causal_forest.causal_forest`.

### Chapter 27

`relationships_to_dataframe()` raises `RuntimeError` if you call it before `analyze_relationships()` (`py_story.story.ModelStory`). The chapter generates summaries. The failure mode of the relationships table is easy to hit and currently easy to miss. A five-line pitfall.

### Chapter 28

`VintageCV(..., known_in_advance=)` (`py_backtest.vintage_cv.VintageCV`). The chapter already sets `future_predictors`. It does not exempt a calendar column from blanking. Place it next to the `future_predictors="persistence"` example. Outcome, date, as-of and `group_by` columns are refused.

### Chapter 29

`py_mlflow` flavor log of a `WorkflowFit`, including what is not logged when the extra is absent. The chapter tracks experiments. A reader on a laptop without `mlflow` installed needs the `ImportError` spelled out. `py_mlflow.flavor`.

### Chapter 30

The Feature Selection page and the Recipes page are sections (`MainSection` includes `featureSelection` and `recipes`). The studio section now lists them. A walk through `POST /api/feature-selection/run` (per-group, stability folds, the task cap) is a chapter of its own. Leave it.

### Chapter 31

`garch_reg` `type="conf_int"` is the two-sided `1 - alpha` interval (default `alpha=0.05`). With `ma_order>0`, `.pred_variance` from h=2 is the psi-weighted sum, not the bare innovation variance. `py_parsnip` engine `arch_garch`. The financial chapter is where that sentence belongs, beside the GARCH fit.

### Chapter 32

`cap_workers_for_large_groups` (`py_workflows.parallel_utils`). At 120 groups or more, `n_jobs=-1` is capped and a `UserWarning` is emitted. Production workflows are the right place. The Style A figure `sa_ch32_njobs_cap.png` already exists and should be embedded if the section is written.

### Chapter 33

`step_select_genetic_rl` (`py_recipes`, needs PyTorch) replaces bit-flip mutation with a CQL / IQL / BC policy. Chapter 25 names it. Chapter 33, which is the GA itself, should say when to skip it (`p` small) and that `ga_config=` and `ga_step=` are alternatives. A full fit is heavy. A signature plus the skip rule is enough.

## For WS9 (structure only; nothing renamed here)

- Chapter 1 used to draw a left-to-right package mermaid that contradicted the layer figure. The mermaid is gone. If a diagram is wanted, reuse `images/style-a/sa_ch01_eight_layers.png`. Do not invent a second order.
- Chapter 9's heading "Scale sensitivity" now points at Part XII so the two meanings are not confused. A rename of that heading to "Scale of the metric" would finish the job. That is a heading change, so it is yours if you want it.
- Chapter 30 still teaches Plotly Dash and the React studio in one chapter. Splitting them is a new nav entry. The tab list in the chapter now matches `navigationStore.ts`.
- `chronos_reg` is a spec file and is missing from `generatedCatalog.ts`. That is dashboard work, recorded here so it is not lost.
- Chapters 34 and 63-69 already own sensitivity. Chapters 09, 18, 19 and 30 only link there.
