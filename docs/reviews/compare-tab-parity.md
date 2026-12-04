# Compare tab parity (R8)

React Model Comparison (`react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx`) against the Dash layout (`py_visualize/dash/layouts/model_comparison.py`) and JMP Pro Model Comparison / Prediction Profiler.

JMP sources, read 17 Oct 2026:

- Model Comparison platform options: https://www.jmp.com/support/help/en/19.2/jmp/model-comparison-platform-options.shtml
- Profiler features: https://www.jmp.com/support/help/en/19.2/jmp/profiler-features-in-jmp.shtml

JMP puts fit measures and a per-model prediction profiler next to each other. The profiler varies one factor, holds the others, and draws one response curve per model on that factor.

## What each surface already has

| Surface | Fit measures | Fitted vs actual | Residuals | ACF/PACF | Scatter | Feature importance | Partial residuals | SHAP over time | Prediction profile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dash `model_comparison` | summary + metrics tables | time-series plot | residuals plot | analysis view | analysis view | SHAP summary button | partial residual button | SHAP temporal button | single-model PDP dropdown |
| React Compare | summary table, ranking, heatmap, parallel coordinates | `ForecastActualsChart` | residuals toggle | `ModelAnalysisSection` | scatter view | feature-importance view | `partial_resid` view | `shap_temporal` view | side-by-side profiler |
| JMP Model Comparison | side-by-side measures | actual-by-predicted | residual plots | no | no | no | no | no | per-model profiler, shared factor |

React analysis views live in `model-comparison/ModelAnalysisSection.tsx` (`actual_vs_fitted`, `resid_vs_fitted`, `residual_diag`, `acf_pacf`, `shap_summary`, `scatterplot`, `partial_resid`, `shap_temporal`). `ModelAnalysisView` names only those views. Library PDP stays on the What-If sensitivity panel; Compare's shared-factor profiler is the prediction profile.

## Ranked fixes

Impact is how often a comparison user needs the view. Effort is the size of a correct implementation. Rank is impact divided by effort, highest first.

| Rank | Gap | Impact | Effort | Status |
| --- | --- | --- | --- | --- |
| 1 | Side-by-side prediction profiler (shared factor, one What-If curve per selected model) | high — JMP's headline, and Dash only profiles one model | medium — reuse `POST /api/whatif/sensitivity` `method="sweep"` | done in this change |
| 2 | Partial residual plot from Dash | medium — one diagnostic button | high — `calculate_partial_residuals` needs the design matrix and component residuals, not the coefficient table alone | done — `py_visualize.partial_residuals.partial_residuals` uses the fitted design matrix; Compare view `partial_resid` |
| 3 | SHAP over time from Dash | medium — useful on a fitted tabular model | high — raw-path time-series engines have no SHAP forge path, and a temporal SHAP frame is not on the result payload | done — `POST /api/results/shap-temporal` aggregates mean \|SHAP\| by period on the named split; raw-path, Bayesian, and missing `shap` return 422 with a link to What-If resample importance. `POST /api/interpret/shap/temporal` still reads a precomputed SHAP payload and is a different route. |
| 4 | Remove leftover comparison chrome (report-export panel, conformal-method tab, summary mini bars) | low — `TODO.md` cleanup, not a missing analysis | low, but several of those panels are already gone | closed — already absent from Compare. Report export is the Reports tab (`ModelComparisonTabNew.tsx` notes MC4/MC7 removed). `ConformalCalibrationPicker` is not mounted. Summary mini-bars are not rendered (`ModelSummaryTable.tsx` B8/MC-E). |

## What this change does

`POST /api/whatif/profiler` calls the existing sweep once per `model_id` with the same feature, bounds, baseline, and `n_points`. The Compare panel plots `values` and `predictions` from that response. A backend test checks those arrays equal a direct `/api/whatif/sensitivity` call for the same body.

The shared slider is an index into that grid. The number shown is `predictions[index]`, not a second interpolation.

Other numeric features are held at the training means reported by `GET /api/whatif/features/{job}`. That is the What-If conditional profile. The library PDP (`method="pdp"`) stays on the What-If sensitivity panel because its grid is an average over rows and is not the shared conditional axis.

The profiler uses `wflow_id`, the key the fitted-workflow store uses, for the models checked in the summary table. It is hidden for an imported result that has no job id.

`TODO.md` "What-If: select a specific model on this page" is ticked. Partial residuals and SHAP over time are in the Compare analysis view. The report-export panel, conformal-method tab, and summary mini bars are already gone from Compare, so those Model Comparison rows are ticked.

## Prompt-H features not on main

Checked `origin/main` at `730d32c8` (22 Oct 2026), which is `0f13f1d4` plus the SHAP skip in #300. These were not in the tree, so Compare and report views were not changed for them:

- grouped permutation importance in What-If
- probability calibration and equivocal zones
- a parsnip quantile-regression mode (existing `boost_tree` quantile fits are unchanged)
- `step_predictors_*`
- a broader `to_sql` export

`quantile_models` on the XGBoost and LightGBM engines is the existing single-model quantile path, not a new Compare band.
