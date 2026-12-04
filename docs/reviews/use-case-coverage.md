# Use-case coverage

Point-in-time matrix of modelling jobs against the library on `main` (`49b46563`). The October model and recipe review (`docs/reviews/models-recipes-gap-review.md`) scored factories and steps. This file scores jobs.

A row is **covered** when a current function does the job. A gap is recorded only after that search. Line numbers are the definitions read for this pass. User-excluded items are named and not built.

## How to read the ids

Landed on this tree, and cited as covered in the rows below:

- Dashboard data: R1 (keep roles on a filtered dataset, `inheritColumnRoles`), R3 (date-range trim), R4 (fullscreen preview), R5 (save as), R7 (result-changing fit defaults), R9 (as-of dates on preview, explore, recipe, workflow run, forecast, what-if, and backtest).
- Comparison and selection: R8 (side-by-side profiler), R12 (`importance_over_resamples`), R32 (`variable_report`).
- Modelling: R14 (score-blended selection, `step_select_auto`). R16 clip, round, and threshold via `Workflow.add_postprocessor` (#289). Calibration on a separate split and a quantile-regression mode remain open under R16.
- Optimisation: R21 (`optimize_inputs`, #259, #279, #285).

Also landed after the first draft of this matrix: R2 and R29 (theme presets), R11 (expected signs), R13 (feature-selection catalogue), R15 (workflow templates), R17 (SQL scoring), R22 (sensitivity placement), R23 (forecast argument aliases). Phrase horizons, `conf_method`, `keep_data`, `arrange_index`, and `conf_by_id` are still the open R23 leftovers in `TODO.md`.

User-excluded, not built:

- R6 recipe JSON serialisation.
- R10 business loss.
- R18 further hierarchical work. Reconciliation that already exists is listed below and is not this item.
- R19 DeepAR.
- R20 TabPFN.
- R24 further MCP / agentic work. The server that already exists is not this item.
- R25, R26, R27: listed as excluded; their subjects are not stated in the materials read for this review, so no row is assigned to them.
- R28 Higgsfield visuals.
- R30 BMF dashboard merge.

This review's own ids: R22 (sensitivity placement; now in the textbook quickstart), R31 (this file), R16 (2025–26 upstream delta). Clip, round, and threshold from that delta are on this tree. A trained probability calibrator and `set_mode("quantile regression")` are not.

## Matrix

| Use case | Library path today | Gap | Roadmap id | Evidence |
| --- | --- | --- | --- | --- |
| Forecast one series | `WorkflowFit.forecast` in `py_workflows/workflow.py` | `h`, `conf_interval`, `alpha`, and `actual_data` are accepted. Phrase horizons and modeltime `conf_by_id` remain in `TODO.md`. | covered (R23) | `py_workflows/workflow.py:1828` |
| Forecast a panel, one model per group | `Workflow.fit_nested` in `py_workflows/workflow.py`; `panel_reg` for fixed and random effects | None for per-group fits. `min_group_size` defaults to 30 and undersized groups are skipped unless `allow_pooled_fallback=True`. | covered | `py_workflows/workflow.py:1125` |
| Nowcast from a vintage (as-of) | `VintageCV` in `py_backtest/vintage_cv.py`; `select_vintage` in `py_backtest/vintage_utils.py`; Data tab `AsOfCard` | The dashboard sends one vintage column and as-of date through preview, explore, recipe, the workflow run, forecast, what-if, and backtest. | covered (R9) | `py_backtest/vintage_utils.py:238` |
| Prediction intervals | `WorkflowFit.conformal_predict` and `predict(type="pred_int")` | None for distribution-free intervals and residual intervals on the engines that implement them. | covered | `py_workflows/workflow.py:1650` |
| Binary classification | `logistic_reg` in `py_parsnip/models/logistic_reg.py` | None for a sklearn logistic spec. The October review called this missing; the factory is on `main` now. | covered | `py_parsnip/models/logistic_reg.py:13` |
| Calibrate classification probabilities | missing | No post-processor trains on a separate calibration split. Tailor’s `adjust_probability_calibration` needs that split. | R16 | https://tailor.tidymodels.org/reference/adjust_probability_calibration.html |
| Clip or round numeric predictions | `Workflow.add_postprocessor` in `py_workflows/workflow.py` | Clip then round runs after `predict`, `forecast`, and `conformal_predict`. The adjustment is not trained. | covered (R16) | `py_workflows/workflow.py:122` |
| Turn a probability into a class at a cutoff | `Workflow.add_postprocessor` in `py_workflows/workflow.py` | `threshold` writes `.pred_class` after prediction. `predict(type="class")` still uses the estimator’s own cutoff. | covered (R16) | `py_workflows/workflow.py:122` |
| Cost-sensitive or business-loss decisions | missing | No cost matrix and no `class_weight` on the parsnip specs. | R10 (user-excluded) | `py_parsnip/models/logistic_reg.py` |
| Imbalanced classification (resample or reweight) | missing | No upsample, downsample, or SMOTE step. The October review left themis-style row duplication out on purpose. | none in R1–R32 | `docs/reviews/models-recipes-gap-review.md` |
| Estimate a causal effect | `causal_forest` in `py_parsnip/models/causal_forest.py` | None for a causal forest. This is not a what-if slider. | covered | `py_parsnip/models/causal_forest.py:18` |
| What-if shocks on a fitted model | `WorkflowFit.sensitivity` methods `oat`, `tornado`, `elasticity`; dashboard `whatif_predict` | None for a stated shock. Searching the best input is a different job. | covered | `react-dashboard/backend/api/routes/whatif.py:1039` |
| Choose inputs to hit an objective | `optimize_inputs` in `py_optimize/optimize.py` | The search runs on a fitted workflow and predicts through `fit.predict`. Derringer scoring of workflows remains a separate ranking. | covered (R21) | `py_optimize/optimize.py:39` |
| Score a fitted model in a database | `to_sql` in `py_workflows/export/sql.py` | `linear_reg`, gaussian-identity / binomial-logit / poisson-log `glm`, and sklearn `decision_tree`, with normalize, center, scale, mean/median/mode impute, dummy, log, sqrt, raw poly, interact, other, and arithmetic mutate. Another step or model raises `NotImplementedError` and names it. No Spark. | covered (R17) | `py_workflows/export/sql.py` |
| Detect feature drift after deployment | `detect_data_drift` in `py_mlflow/monitoring.py` | None for a statistical comparison of two numeric frames. | covered | `py_mlflow/monitoring.py:176` |
| Reconcile hierarchical forecasts | `HierarchySpec` in `py_reconcile/hierarchy.py`, `NestedWorkflowFit.reconcile` | None for bottom-up, top-down, and MinT-style reconciliation. Further hierarchical work is excluded. | R18 (user-excluded; existing path covered) | `py_reconcile/hierarchy.py:19` |
| Intermittent demand | `croston_reg` in `py_parsnip/models/croston_reg.py` | None for Croston-style intermittent series. | covered | `py_parsnip/models/croston_reg.py:10` |
| Explain a fitted model | `py_sensitivity` via `WorkflowFit.sensitivity`; SHAP via `explain_plot`. User-defined PFI groups are selectable in the What-If importance panels. | SHAP raises `NotImplementedError` on raw-path time-series engines. The supported order is split, fit, evaluate on the test split, `sensitivity()`, then the story. | covered (R22, R12 groups) | `react-dashboard/backend/api/routes/whatif.py` |
| Select features when the series is autocorrelated | `step_select_autocorr_filter` and `step_vif(method="ts")` | None for an autocorrelation filter and HAC VIF. Fold stability of importance is `importance_over_resamples`. Score-blended selection is `step_select_auto`. | covered (R12, R14) | `py_recipes/recipe.py:8497` |
| Quantile regression | `quantile_reg` in `py_parsnip/models/quantile_reg.py`; `boost_tree(quantile=)` on XGBoost and LightGBM; `pinball_loss` | No parsnip-style `set_mode("quantile regression")`. `set_mode` accepts regression, classification, and censored. | R16 | `py_parsnip/model_spec.py:277` |
| Tune and compare several workflows | `tune_grid` in `py_tune/tune.py`; `WorkflowSet` desirability and Pareto | None for grid, random, race, anneal, Bayes, and genetic search, or for a desirability score across workflows. | covered | `py_workflowsets/workflowset.py:3846` |
| Censored survival outcomes | `survival_reg` in `py_parsnip/models/survival_reg.py` | Lifelines is an optional extra. `set_mode("censored")` is accepted. | covered | `py_parsnip/models/survival_reg.py:8` |
| Counts, zero inflation, hurdles | `poisson_reg`, `zero_inflated_reg`, `hurdle_reg` | None for those three specs. | covered | `py_parsnip/models/zero_inflated_reg.py:14` |
| Encode an expected coefficient sign | `Workflow.add_expected_signs` in `py_workflows/workflow.py` | Boosting engines receive the map as monotone constraints. Linear coefficients are checked, not constrained. | covered (R11) | `py_workflows/workflow.py:246` |
| Start from a curated model template | `core_tabular_workflowset` and `hybrid_ts_workflowset` in `py_workflowsets/templates.py` | Two in-memory workflow sets. A missing optional engine is skipped with a warning. This is not recipe JSON. | covered (R15) | `py_workflowsets/templates.py:69` |
| Persist a recipe as JSON | missing | Recipes are Python objects. JSON serialisation is excluded. | R6 (user-excluded) | `py_recipes/recipe.py` |
| DeepAR-style global deep forecast | `neural_forecast_reg` exists; no DeepAR class | A neural extra exists. A DeepAR spec was excluded. | R19 (user-excluded) | `py_parsnip/models/neural_forecast_reg.py` |
| Tabular foundation model (TabPFN) | missing | No TabPFN wrapper. | R20 (user-excluded) | `py_parsnip/models` |
| Keep column roles when a new file is created from an old one | `inheritColumnRoles` in `react-dashboard/frontend/src/store/columnRoles.ts` | Surviving columns keep the parent role. Auto-detect runs only when the parent has no roles. | covered (R1) | `react-dashboard/frontend/src/store/columnRoles.ts:127` |
| Trim every group to a shared date window | `DateWindowCard` in `react-dashboard/frontend/src/features/workflow/DateWindowCard.tsx` | Latest common start, or an inclusive start and end, is applied before the split. Omitting the window leaves the uploaded rows unchanged. | covered (R3) | `react-dashboard/frontend/src/features/workflow/DateWindowCard.tsx` |
| Open the data preview fullscreen | Expand data preview in `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx` | The existing fullscreen modal opens. Escape closes it. The inline table keeps its scroll window. | covered (R4) | `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx:2095` |
| Save a filtered dataset under a new name | Save as on `react-dashboard/frontend/src/features/workflow/FilteredDatasetCard.tsx` | The named copy stores the inherited roles in the dataset library. | covered (R5) | `react-dashboard/frontend/src/features/workflow/FilteredDatasetCard.tsx` |
| See the fit defaults that change a run | `ResultChangingDefaults` in `react-dashboard/frontend/src/components/workflow/ResultChangingDefaults.tsx` | Per-group prep on, pooled fallback off, minimum group size 30, CV metrics off, one worker. | covered (R7) | `react-dashboard/frontend/src/components/workflow/ResultChangingDefaults.tsx` |
| Profile several models on one shared axis | `POST /api/whatif/profiler` | Each selected model is scored with the existing What-If sweep. | covered (R8) | `react-dashboard/backend/api/routes/whatif.py:1719` |
| See whether importance holds across folds | `importance_over_resamples` in `py_sensitivity/stability.py` | PFI, leave-one-feature-out, or linear SHAP is scored on each resample's assessment rows. `plot_importance_stability` draws the spread. | covered (R12) | `py_sensitivity/stability.py:54` |
| Read a one-page report for one variable | `variable_report` in `py_story/variable_report.py` | Distribution, stationarity, ACF, target relationship, and selection votes. The Data Explorer downloads the HTML page. | covered (R32) | `py_story/variable_report.py:33` |

## Notes

- `step_select` is still a live recipe method (`py_recipes/recipe.py:1045`). Upstream recipes 1.3.0 deprecated it. That comparison is in the 2025–26 delta (R16), not a reason to delete the method here.
- Probability calibration still needs a calibration split (https://workflows.tidymodels.org/reference/add_tailor.html). Clip, round, and threshold do not, and they ship as `Workflow.add_postprocessor` (https://tailor.tidymodels.org/reference/adjust_numeric_range.html).
- Sobol indices are not a `sensitivity()` method. Morris is, and it needs the `[sensitivity]` extra. See the R22 placement section for which method to call.
