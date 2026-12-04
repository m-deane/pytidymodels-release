# Diagnostics and rules gap review: lorax + auditor (agent A4, 2026-11-03)

This is a read-only assessment. Nothing under `py_*/`, `tests/` or `react-dashboard/` was modified.

How the probes ran: the repo venv `py-tidymodels2/` is absent, and the system python has no `formulaic`/`sklearn`. So the probes ran in an isolated scratchpad venv at `/tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/a4venv`, with python 3.11, numpy<2.3, pandas, scikit-learn, statsmodels 0.15.0, scipy, formulaic and plotly, and `PYTHONPATH=/home/user/py-tidymodels2`. Nothing was installed into the repo. `imodels` was not installed, so the rule_fit probe is still OPEN.

Priors, stated before any evidence was gathered:
- lorax: material gap, yes. extract_rules and active_predictors are likely absent (medium confidence).
- auditor: material gap, yes. REC, RROC, half-normal and Cook's distance are likely absent (medium confidence).

---

## 1. tidymodels/lorax @ 01b7875dadd8: 9 exports

Reconciliation: **9 exports → 8 rows covering 9 names.**

| export(s) | upstream capability (R/file.R) | status | py-tidymodels2 evidence (file:line or null grep) | gap detail | evidence grade | dashboard |
|---|---|---|---|---|---|---|
| extract_rules | Returns one rule (a logical expression) per terminal node for rpart, party, C5.0, cubist, ranger, randomForest, xgb, lgb, catboost, bart, grf and bagger, with a per-tree `tree` index (R/generics.R, R/rpart.R, R/ranger.R, R/xgb.Booster.R ...) | PARTIAL | `py_parsnip/engines/imodels_rule_fit.py:249` `_extract_rules`, which feeds `extract_outputs` at `:450` (rule_fit only; code read). `py_workflows/export/sql_extra.py:345` `tree_predictor` walks `model.tree_` into nested SQL `CASE WHEN`. The probe printed the full depth-2 tree as SQL. | There is no public `extract_rules()`. For decision_tree, the only path is a SQL string, not a per-node rule table. Nothing exists for rand_forest, bag_tree, extra_trees or boost_tree (xgb/lgb/catboost), and there is no per-ensemble-member indexing. `grep -rnE "extract_rules\|tree_rules\|export_text" --include=*.py py_*` hits only the private rule_fit method. | strong (probe + code) | no. `grep -rli "rule" react-dashboard/frontend/src/components/charts` finds no rule view. |
| active_predictors | The set of predictors actually used in splits, per tree or ensemble member (R/generics.R, R/helpers.R:451) | PARTIAL | Can be derived from `extract_outputs()` importances: the decision_tree probe gave importance 0.0 for unused `x3` and `noise` and >0 for `x1` and `x2`. | There is no API. For ensembles, impurity importance is a mean across trees, so the per-tree active set cannot be read. `grep -rniE "active_predictors\|used_features\|features_used" --include=*.py py_*` returns 0 hits. | strong (probe) | partial: the ModelDetailsTab "Coefficients" view shows importances (`react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx:3,21`) |
| var_imp | Tidy variable-importance tibble (generic re-export; R/ranger.R, R/xgb.Booster.R ...) | COVERED | The `extract_outputs()` coefficients frame holds tree importances: the RF probe gave `x1 .608, x2 .255, x3 .076, noise .061`. `py_parsnip/tidy.py:77` `tidy()` maps them onto `term`/`estimate`; the probe output was valid. | Importances are impurity-based only. Permutation importance lives in `py_sensitivity` (PFI). | strong (probe) | yes (ModelDetailsTab Coefficients) |
| num_ensemble_members | Number of trees or committees in an ensemble (R/generics.R) | PARTIAL | Only raw sklearn access works: `fit.fit_data["model"].estimators_` gave 20 in the probe. | No uniform accessor across sklearn, xgb, lgb and catboost. Very small to add. | strong (probe) | no |
| as.party | Converts a fitted tree to a partykit `party` object (R/helpers_party.R) | NOT-APPLICABLE | partykit is an R backend. The underlying tree structure is reachable through `fit_data["model"].tree_` (`sql_extra.py:347`). | The capability gap (rule/path extraction) is recorded under extract_rules. | strong (code) | n/a |
| rect_split_to_expr, combine_rule_elements | Turn a split (var, op, value) into an R expression and AND the expressions into a path rule (R/helpers_rectangular.R, R/helpers.R:47) | PARTIAL | The internal `_walk` in `py_workflows/export/sql_extra.py` (called at `:360`) emits the split conditions as SQL. | It is private, emits SQL only, and produces no Python/pandas `query` expression per path. | moderate (code read, exercised indirectly by the to_sql probe) | no |
| rule_text | Human-readable rule formatting with digit and category abbreviation (R/helpers.R:189) | PARTIAL | The rule_fit `rule` strings (`imodels_rule_fit.py:262`) and the to_sql output are readable. | No formatter (rounding, level abbreviation, line wrapping). | moderate | no |
| obliq_split_to_expr | Linear-combination split to expression, for ObliqueForest (R/helpers_oblique.R) | NOT-APPLICABLE | `grep -rniE "oblique\|ObliqueForest" --include=*.py py_*` returns 0. There is no oblique-forest model to extract from. | Only relevant if an oblique forest engine is ever added. | strong (null grep) | n/a |

Status counts for lorax: COVERED 1, PARTIAL 5, MISSING 0, NOT-APPLICABLE 2.

---

## 2. ModelOriented/auditor @ 1f2fdc125017: 111 exports

Reconciliation: **111 exports → 37 rows covering 111 names.** Deprecated aliases are grouped with their targets, as confirmed in the R source: `observationInfluence→model_cooksdistance`, `modelFit→model_halfnormal`, `modelResiduals→model_residual`, `modelPerformance→model_performance`, `modelEvaluation→model_evaluation`.

| export(s) | upstream capability (R/file.R) | status | py-tidymodels2 evidence (file:line or null grep) | gap detail | evidence grade | dashboard |
|---|---|---|---|---|---|---|
| audit | Deprecated wrapper that builds a DALEX explainer (R/audit.R:42) | NOT-APPLICABLE | Not needed: every `ModelFit` already carries outputs and residuals via `extract_outputs()` | none | strong | n/a |
| check_residuals | Runs three automated residual checks and prints a verdict (R/check_residuals.R) | PARTIAL | The `extract_outputs()` stats table contains `durbin_watson`, `ljung_box_*`, `breusch_pagan_*` and `shapiro_wilk_*` (linear_reg probe). `py_mcp/tools/modeling.py:7-20` adds interpretation notes. | No outlier or trend checks, and no single pass/fail verdict function. | strong (probe) | yes, the metrics shown in the results stats |
| check_residuals_autocorrelation | Autocorrelation test on residuals and target (R/check_residuals.R) | COVERED | `py_yardstick/metrics.py:446` `durbin_watson`, `:481` `ljung_box`. The stats table gave LB p=0.80 and DW=2.00 in the probe. | **Bug (side finding):** standalone `py_yardstick.ljung_box(residuals)` returns NaN on statsmodels 0.15. `acorr_ljungbox(..., return_df=False)` now returns a DataFrame, so `result[0]` raises KeyError, which is swallowed (`metrics.py:515-521`). The `extract_outputs` path is unaffected. | strong (probe) | yes (`DiagnosticCharts.tsx:180` ACFPACFChart) |
| check_residuals_outliers | Flags the observations with the largest residuals (R/check_residuals.R) | MISSING | `grep -rniE "check_.*outlier\|standardi[sz]ed_resid\|studentized" --include=*.py py_visualize py_yardstick py_parsnip/utils` returns 0 | No residual-based outlier listing | strong (null grep) | no |
| check_residuals_trend | Loess fit of residuals with a measure of distance from flat (R/check_residuals.R) | MISSING | `grep -rniE "residual.*trend\|trend.*residual" --include=*.py py_yardstick py_visualize` returns 0 user-facing hits | The only trend check is visual, through residuals-vs-fitted and residuals-vs-time plots | moderate | no |
| model_residual, modelResiduals | Data frame of y, ŷ, residuals and variables (R/model_residual.R) | COVERED | The `extract_outputs()` outputs frame has `actuals`, `fitted`, `residuals`, `split` (probe) | none | strong (probe) | yes |
| model_performance, modelPerformance | MAE/MSE/REC/RROC score table (R/model_performance.R) | COVERED | The stats frame has rmse, mae, r_squared, mape and so on (probe). `py_yardstick.metric_set` is at `metrics.py:2450`. | The REC and RROC scores are not included (see those rows) | strong (probe) | yes |
| model_evaluation, modelEvaluation | Classification cutoff table used for ROC and LIFT (R/model_evaluation.R) | PARTIAL | `py_yardstick/metrics.py:791` `roc_auc` returns a scalar only (probe value 1.0) | No threshold/TPR/FPR/lift curve data frame | strong (probe) | no |
| model_cooksdistance, observationInfluence, plot_cooksdistance, plotCooksDistance, score_cooksdistance, scoreCooksDistance | Cook's distance per observation, with plot and score (R/model_cooksdistance.R, R/plot_cooksdistance.R, R/score_cooksdistance.R) | MISSING | The probe found no cook or leverage columns in the outputs or stats. The only Cook's code is an internal feature-selection penalty using an approximate formula (`py_recipes/utils/constraints.py:2362-2392`). | No user-facing influence or leverage diagnostics, even though the statsmodels `OLSInfluence` is available underneath | strong (probe + code) | no |
| model_halfnormal, modelFit, plot_halfnormal, plotHalfNormal, score_halfnormal, scoreHalfNormal | Half-normal plot with a simulated envelope, plus a score (R/model_halfnormal.R, R/score_halfnormal.R) | MISSING | `grep -rniE "halfnormal\|half_normal\|half-normal" --include=*.py py_*` returns 0 | Normal QQ exists (`py_visualize/residuals.py:377` `_plot_qq`), but there is no half-normal plot, envelope or score | strong (null grep) | no |
| plot_residual, plotResidual | Residuals vs observed, fitted or a variable (R/plot_residual.R) | COVERED | `py_visualize/residuals.py:15` `plot_residuals` produced a 7-trace Figure in the probe. `residual_plots.py:778` `plot_residuals_vs_predictor` (py_story). | none | strong (probe) | yes (`DiagnosticCharts.tsx:36` ResidualDiagnosticPlots) |
| plot_prediction, plotPrediction | Predicted vs observed or a variable (R/plot_prediction.R) | PARTIAL | `py_visualize.plot_forecast` shows actual vs fitted over time. `py_visualize/partial_residuals.py:28` covers per-predictor views. | A dedicated predicted-vs-observed scatter with y=x line was not verified as a public function | moderate | yes (`DiagnosticCharts.tsx:282` ScatterPlot) |
| plot_scalelocation, plotScaleLocation | √\|std resid\| vs fitted (R/plot_scalelocation.R) | COVERED | `py_story/visualizations/residual_plots.py:395` `plot_scale_location` (import probe OK) | It lives in py_story rather than py_visualize | strong (import probe + code) | yes (DiagnosticCharts.tsx, `grep -il scale.?location`) |
| plot_acf, plotACF | Residual ACF (R/plot_acf.R) | COVERED | `py_visualize/residuals.py:530` `plot_acf`, `:658` `plot_pacf` | none | strong (code + import probe) | yes (`DiagnosticCharts.tsx:180`) |
| plot_autocorrelation, plotAutocorrelation | Scatter of residual i vs residual i+1 (R/plot_autocorrelation.R) | PARTIAL | Lag-1 autocorrelation is covered numerically by ACF and DW | No lag-1 scatter plot | moderate | partial (ACF only) |
| plot_residual_boxplot, plotResidualBoxplot | Boxplot of \|residuals\| per model (R/plot_residual_boxplot.R) | PARTIAL | `plot_residuals(plot_type="hist")` per model (`residuals.py:479`) | No multi-model \|residual\| boxplot comparison | moderate | no |
| plot_residual_density, plotResidualDensity | Residual density by model or split variable (R/plot_residual_density.R) | PARTIAL | Histogram only (`residuals.py:479`) | No KDE overlay across models or variable groups | moderate | partial (histogram) |
| plot_tsecdf, plotTwoSidedECDF | Separate ECDFs of positive and negative residuals (R/plot_tsecdf.R) | MISSING | `grep -rniE "ecdf" --include=*.py py_*` returns 0 | Not available | strong (null grep) | no |
| plot_rec, plotREC, score_rec, scoreREC | Regression Error Characteristic curve and area over it (R/plot_rec.R, R/score_rec.R) | MISSING | `grep -rniE "rec_curve\|regression error char" --include=*.py py_*` returns 0. The probe `dir(py_yardstick)` filter found nothing. | Not available | strong (probe + grep) | no |
| plot_rroc, plotRROC, score_rroc, scoreRROC | Regression ROC (over- vs under-prediction) and its area (R/plot_rroc.R, R/score_rroc.R) | MISSING | `grep -rniE "rroc" --include=*.py py_*` hits only the substring "rRoc" inside `StepFilterRocAuc` (`filter_supervised.py:712`, plus its re-exports in `py_recipes/__init__.py` and `steps/__init__.py`). That is a ROC-AUC feature filter, not RROC and not a model diagnostic [wording corrected by the synthesis spot-check; status unchanged] | No model-level RROC | strong | no |
| plot_roc, plotROC, score_auc, scoreROC | ROC curve and AUC (R/plot_roc.R, R/score_auc.R) | PARTIAL | `roc_auc` scalar at `metrics.py:791` (probe) | No ROC curve points and no plot: `grep -rniE "roc_curve\|plot_roc\|fpr" --include=*.py py_*` returns 0 | strong (probe + grep) | no |
| plot_prc, score_auprc | Precision-recall curve and AUPRC (R/plot_prc.R, R/score_auprc.R) | MISSING | `grep -rniE "average_precision\|auprc\|pr_auc\|pr_curve" --include=*.py py_*` returns 0 | Not available | strong | no |
| plot_lift, plotLIFT | Cumulative gain/LIFT chart (R/plot_lift.R) | MISSING | `grep -rniE "lift" --include=*.py py_yardstick py_visualize` returns 0 | Not available | strong | no |
| plot_correlation, plotModelCorrelation | Pairs matrix of fitted values or residuals across models (R/plot_correlation.R) | MISSING | `grep -rniE "residual.*corr\|corr.*residual" py_visualize/comparison.py` returns 0 | No cross-model residual or prediction correlation plot | moderate | no |
| plot_pca, plotModelPCA | PCA biplot of models' residuals (R/plot_pca.R) | MISSING | `grep -rniE "pca" py_visualize/comparison.py` returns 0 | Not available | moderate | no |
| plot_radar, plotModelRanking | Radar chart of scaled scores across models (R/plot_radar.R) | COVERED | `py_visualize/comparison.py:12` `plot_model_comparison(plot_type="radar")` (doc at `:45`). `rank_results` at `py_workflowsets/auto_ml.py:433` and `workflow_set_nested_resamples.py:96`. | none | moderate (code and docstring, not executed) | not verified |
| plotD3, plotD3ACF, plotD3Autocorrelation, plotD3CooksDistance, plotD3HalfNormal, plotD3LIFT, plotD3Prediction, plotD3REC, plotD3Residual, plotD3ScaleLocation, plotD3_acf, plotD3_autocorrelation, plotD3_cooksdistance, plotD3_halfnormal, plotD3_lift, plotD3_prediction, plotD3_rec, plotD3_residual, plotD3_roc, plotD3_rroc, plotD3_scalelocation (21) | Interactive D3 versions of the ggplot charts (R/plotD3*.R) | NOT-APPLICABLE | Plotly gives interactive output for every covered capability (the `plot_residuals` probe returned a plotly Figure) | Each underlying capability gap (Cook's, half-normal, LIFT, REC, ROC curve, RROC) is recorded in its own row above | strong | n/a |
| plot_auditor | S3 multi-panel plot dispatcher (R/plot.R) | NOT-APPLICABLE | `plot_residuals(plot_type="all")` gives the panel view (`residuals.py:169`) | none | moderate | n/a |
| score | Dispatch a score by name (R/score.R) | COVERED | `py_yardstick.metric_set` (`metrics.py:2450`) | Only the names that exist in py_yardstick can be dispatched | moderate | yes |
| score_one_minus_acc, score_one_minus_auc, score_one_minus_auprc, score_one_minus_f1, score_one_minus_gini, score_one_minus_precision, score_one_minus_recall, score_one_minus_specificity (8) | Loss-oriented (1−x) wrappers for DALEX model_parts (R/score_*.R) | NOT-APPLICABLE | Metric direction is handled by `py_yardstick/directions.py` (minimize/maximize) | The auprc and gini bases are missing (see those rows) | moderate | n/a |
| score_dw, scoreDW | Durbin-Watson (R/score_dw.R) | COVERED | `metrics.py:446`, probe value DW=2.0019 | none | strong (probe) | yes (stats) |
| score_runs, scoreRuns | Wald-Wolfowitz runs test on residual signs (R/score_runs.R) | MISSING | `grep -rniE "runs_test\|wald_wolfowitz\|runstest" --include=*.py py_*` returns 0 | Not available | strong | no |
| score_peak, scorePeak | Peak test for heteroscedasticity (R/score_peak.R) | PARTIAL | Breusch-Pagan statistic and p-value are in the stats table (probe) | Heteroscedasticity is tested by a different test; there is no Peak test | strong (probe) | yes (stats) |
| score_mae, scoreMAE, score_rmse, scoreRMSE, score_r2 | MAE, RMSE, R² (R/score_mae.R, R/score_rmse.R, R/score_r2.R) | COVERED | `metrics.py:154` mae, `:118` rmse, `:353` r_squared; probe values 0.881, 1.475, 0.697 | none | strong (probe) | yes |
| score_mse, scoreMSE | MSE (R/score_mse.R) | PARTIAL | Only rmse is available. `grep -nE "^def mse\b" py_yardstick/*.py` returns 0. | Trivial (rmse²) but there is no named metric | strong (null grep) | partial |
| score_acc, score_precision, score_recall, score_f1, score_specificity | Classification scores (R/score_acc.R ...) | COVERED | `metrics.py:620` accuracy, `:656` precision, `:700` recall, `:744` f_meas, `:836` specificity | none | strong (code) | yes (MetricPicker) |
| score_gini | Gini = 2·AUC−1 (R/score_gini.R) | MISSING | `grep -rniE "def gini" --include=*.py py_*` returns 0 | Trivially derivable from `roc_auc` | strong | no |

Status counts for auditor: COVERED 11, PARTIAL 9, MISSING 13, NOT-APPLICABLE 4 (37 rows).

---

## Capability gaps (effort)

1. **Influence diagnostics: Cook's distance, leverage, standardized and studentized residuals**, with outlier flagging for check_residuals_outliers. **S–M.** statsmodels `OLSInfluence` already sits under the linear and GLM engines; the work is exposing it as `outputs` columns or a `fit.influence()` helper, plus a plot.
2. **Rule extraction and active predictors for trees and ensembles** (`extract_rules`, `active_predictors`, `num_ensemble_members`). **M.** The sklearn `tree_` walker already exists in `sql_extra.py` and could be generalised to a per-node rule DataFrame. xgb, lgb and catboost need their dump formats parsed.
3. **Curve-based evaluation.** For regression: REC, RROC and half-normal with an envelope. For classification: ROC and PR curve points, AUPRC, LIFT/gain and gini. **M.** These are new py_yardstick curve functions plus py_visualize plots. The current yardstick only returns scalars.
4. Smaller residual tests and plots, all **S** each: runs test, residual loess-trend score, two-sided ECDF, lag-1 scatter, multi-model residual box and density plots, cross-model residual correlation and PCA, and an `mse` metric.
5. Side bug, **S**: `py_yardstick.ljung_box` silently returns NaN on statsmodels 0.15 (`metrics.py:515-521`).

## Counter-cases (strongest argument that each MISSING capability is already covered)

- Cook's distance: `py_recipes/utils/constraints.py:2362-2392` computes an approximate Cook's D. However, it is a private feature-selection penalty and is not exposed per observation.
- Half-normal: the normal QQ plot (`residuals.py:377`, dashboard `QQPlotChart.tsx`) covers most of the normality check. The missing parts are the simulated envelope and the score.
- REC, RROC, LIFT and PR curves: the stats frames and yardstick give scalar error metrics, and `py_visualize/calibration.py:10` covers quantile calibration. None of these is a curve.
- check_residuals_outliers: `step_hampel` flags spikes in inputs, not model residuals.
- check_residuals_trend: residuals-vs-fitted and residuals-vs-time plots show trend visually.
- runs test: DW and Ljung-Box cover serial dependence, which is a stronger test than runs.
- gini: equals 2·roc_auc−1, so it can be computed by hand.
- Model correlation and PCA: py_stacks blending may compute prediction correlations internally. This was not verified.
- lorax extract_rules on decision_tree: `to_sql` does give the complete rule set as nested CASE expressions (probe), so it is PARTIAL rather than MISSING.

## Prior → posterior

- **lorax.** Prior: "material gap, likely absent" (medium). Posterior: **material gap confirmed, but smaller than expected; high confidence it is PARTIAL rather than absent.** Two pieces of strong evidence moved it. The executed `to_sql` probe showed a working sklearn tree-walker, and the decision_tree probe showed importance 0 for unused predictors, so active predictors can be derived. The rule_fit `_extract_rules` code read adds moderate support. What remains missing is public APIs, ensemble and boosting coverage, and per-tree indexing.
- **auditor.** Prior: "material gap: REC, RROC, half-normal, Cook's likely absent" (medium). Posterior: **confirmed, high confidence.** The linear_reg probe found no cook or leverage column, and null greps found nothing for halfnormal, rec_curve, rroc, lift, ecdf or runs. Coverage of the basic residual diagnostics is better than the prior assumed: DW, Ljung-Box, Breusch-Pagan and Shapiro are in every linear fit's stats, and residual, QQ, ACF and scale-location plots all exist and are in the dashboard.

## OPEN items

- rule_fit rule extraction was not executed. `imodels` is not installed in the probe venv, so `rule_fit().fit(...)` was not attempted. It needs `pip install imodels` in a scratch venv to confirm `extract_outputs()` returns a rules frame.
- `plot_model_comparison(plot_type="radar")` was not executed, and its dashboard exposure was not verified.
- The ljung_box NaN bug was checked on statsmodels 0.15.0 only. The repo venv is absent, so the version the project actually installs is unknown (pyproject pins `statsmodels>=0.14.0`).

## Probes run (from /home/user/py-tidymodels2, scratch venv)

- `/tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/probes/A4_lorax_probe.py`:
  - decision_tree importances were x1 .726, x2 .274, x3 0, noise 0, so active predictors can be derived.
  - The fit has no rule or active_predictors attributes.
  - `to_sql` emitted the full depth-2 tree as nested CASE WHEN.
  - RF importances came back and `estimators_` had 20 members.
- `/tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/probes/A4_auditor_probe.py`:
  - The linear_reg stats include DW, LB, BP and Shapiro; there are no cook or leverage columns.
  - DW, MAE, RMSE, R² and roc_auc work; py_yardstick has no rec, rroc, lift, gini, auprc or runs names.
  - Standalone `ljung_box` returned NaN.
  - The py_visualize section failed because plotly was not installed; probe2 re-ran it.
- `/tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/probes/A4_auditor_probe2.py`:
  - `plot_residuals` returned a plotly Figure with 7 traces; `plot_acf` and `plot_pacf` exist.
  - `py_story` `plot_scale_location` imports.
  - Standalone `ljung_box` is NaN while the stats-table LB p is 0.80. The root cause is that `acorr_ljungbox(return_df=False)` returns a DataFrame, so `result[0]` raises KeyError.
