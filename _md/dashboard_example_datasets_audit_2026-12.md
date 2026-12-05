# Dashboard audit on the bundled example datasets (December 2026)

## Result

All ten bundled example datasets were taken through the React dashboard on a local build: data loading, exploration, feature selection, modelling, comparison, explanation, forecasting and reporting. 81 defects were recorded and grouped into 26 root causes. A three-reviewer panel confirmed 25 of the 26 groups and rejected one. Nine fix sets now cover 22 groups, and three follow-up fixes repair defects found on re-running the specs. Each fix has regression tests that fail without it and pass with it, and a separate reviewer re-ran every fix. Four groups stay open.

| Measure | Value |
|---|---|
| Datasets exercised | 10 (7 Playwright spec files under `react-dashboard/frontend/e2e/example-datasets/`) |
| Defects recorded | 81, in 26 root-cause groups |
| Groups confirmed by at least 2 of 3 reviewers | 25 (C24 rejected) |
| Groups fixed | 22 |
| Groups left open | 4: C13, C18, C20, C21 (C23 and C26 are partly open, see below) |
| New regression tests | 88 Python tests in 16 new files, plus Vitest cases in 8 frontend test files (3 new) |

## Datasets

| Dataset | Shape used | Main paths |
|---|---|---|
| airpassengers | univariate monthly | ARIMA, auto_arima, prophet, linear_reg (pymc), SHAP, forecast |
| boston_housing | cross-sectional | random split, linear and tree models, SHAP |
| preem | 57 rows, 8 predictors | feature selection, dynamic_reg (pymc) |
| refinery_margins | 23-country panel | nested and global fits, compare, stacking, What-If |
| jodi_crude_production / jodi_refinery_production | 5 countries | nested fits, Diebold-Mariano, story, forecast |
| european_gas_demand | 3 countries, last 3 years | nested lags, SHAP, export |
| commodity_futures | 3 commodities, last 3 years | panel split, ARIMA with recipe, forecast on trading days |
| gdist_fvm / gdist_fvm_vintage | 2 groups, 3 vintages per row | as-of, backtest, auto_arima with predictors |

PyMC models were run on preem and airpassengers only, with low draw counts.

## Fixed

| Fix | Groups | What was wrong | What changed |
|---|---|---|---|
| F1 | C2, C14 | A nested fit dropped a recipe's outcome lags and rebuilt the model formula from every baked column, so raw columns the formula left out (open/high/low on commodity_futures) came back as predictors. A global fit on a panel lagged across series. | `py_workflows/workflow_spec.py`: a nested group is prepped with its outcome whenever a step names it, and `fit()` plus every nested branch build the formula through one helper, `_recipe_model_formula`. The dashboard sets `group_by` on order-dependent steps in a global or standard fit with a group column, and validation lists each one. |
| F2 | C4 | Panel and as-of splits failed with "Date column is not sorted", or cut by row count through the middle of a date. | `py_rsample.initial_time_split` snaps the cut to a date boundary. The executor splits a date-sorted copy and restores file order. |
| F3 | C3, C19 | Nested SHAP, What-If and the simple ensemble scored every group with the first group's model. SHAP status said a lag-recipe model could be explained, then compute returned a 422. | Readers recognise a nested model by its `<wf_id>__<group>` keys and require a group. SHAP status matches compute. |
| F4 | C5, C7 | Skip and fallback warnings from nested fits were lost or duplicated (the capture was not thread-safe), and Reports and Export never showed them. The Export snapshot keyed metrics by model only, so the last group overwrote the rest. | `NestedWorkflowFit.notices` carries the messages, and the executor records each one once. Export and report tables have one row per model and group, from one named split. |
| F5 | C11, C15, C16 | `auto_arima` passed `exogenous=` to pmdarima 2, which ignored it and fitted without predictors. ARIMA with a recipe had no test rows on business-day data, and nothing said why. Burn-in fitted values were scored. | Pass `X=`, and raise if predictors are dropped. A positional index is used for irregular dates. Burn-in rows are NaN. Evaluation failures reach `workflow_errors`. |
| F6 | C8, C10 | One fit that could not be pickled (dynamic_reg) deleted `_fitted.pkl` for every model. linear_reg (pymc) rejected the sampler settings. | `ModelFit` pickles PyMC objects through cloudpickle. Fits are saved one by one and failures are recorded. linear_reg takes the sampler settings, and the run seed reaches PyMC. |
| F7 | C1, C12, C22, C25 | Loading a saved dataset left the formula as `outcome ~ .`, which blocked Build. Model Comparison overflowed the call stack on a 23-group run. A vintage file fitted without as-of gave no warning. Examples were not marked in the saved list. | Roles are applied through the store action `applyColumnRoles`. Min and max use a loop. Validation and the run warn on repeated dates without as-of. Examples carry a badge, and runs record the data file name. |
| F8 | C6, C17 | The forecast started at the training cut, inside the observed data, without saying so. A nested forecast lost its group. Daily business-day data had no inferable frequency. | The response states `fitted_end` and `observed_end`, and the panel names both. Groups map through the persisted model id. A business-day frequency is inferred. |
| F9 | C9 | Lasso with every coefficient at zero kept every column and voted for it. Columns constant within a group were voted for. | An all-zero lasso warns and casts no vote. Constant candidates are not offered, pooled or per group. |

Three follow-up defects came out of re-running the specs on the fixed build:

| Fix | Cause | What was wrong | What changed |
|---|---|---|---|
| F10 | F5 | Once `auto_arima` passed its predictors (`X=`), `value ~ .` on jodi sent the text columns (category, unit) as predictors, so every country's ARIMA fit failed. | The `auto_arima` engines expand `.` to numeric columns only. A text column named in the formula still raises. 2 regression tests. |
| F11 | F1 | Once nested fits kept the outcome lags, Optimise on a lag recipe failed deep in the recipe bake: one baseline row cannot build lags. | `POST /api/optimize` refuses such a model with a 400 that names the outcome and the reason. 1 regression test. |
| F12 | (found on re-run) | What-If could show "No change" after a value was typed: the first prediction (default values) answered after the newer one and overwrote it. The hook made an AbortController but never passed its signal. | Each request takes a number and only the latest may set state. 1 Vitest regression test. |

## Open

| Group | Defect | Why it is open |
|---|---|---|
| C13 | The Backtest tab refuses the two-series vintage example and offers no group choice. | Needs a group selector on the backtest route and tab. |
| C18 | The Compare podium and summary rank across groups without naming the group. | Needs a design decision on ranking within a group or across the panel. |
| C20 | No pre-run guidance when a univariate file is given a model with no predictors. | One of the three reviewers rated it guidance, not a defect. Not attempted. |
| C21 | Prophet fails on a lag and naomit recipe (length mismatch). | Raw-path index alignment; not attempted in this pass. |
| C23 | Explore picks the wrong decomposition period (72 instead of 12 on airpassengers). | Not attempted. |
| C26 | 21 small label issues (grammar, counts, legends). | Only the items inside other fixes were changed. |
| C24 | Diebold-Mariano p = 0 for near-identical forecasts. | Rejected by 2 of 3 reviewers; not a defect. |

Reviewers also noted follow-ups outside the fixes' scope:
- `WorkflowSet._prep_recipe_for_workflow` still preps on predictors only; it is used only by the opt-in pre-prepped fold path.
- On commodity_futures, a global fit where one series starts after the time cut finishes with no outputs and no error ("New factor levels found").
- dynamic_reg still has no pre-run time estimate.

## Verification

| Check | Result |
|---|---|
| New regression tests | 88 passed |
| Library (`tests/test_workflows`, `test_parsnip`, `test_rsample`, `test_recipes`, `test_workflowsets`, `test_tune`, not slow) | 7623 passed, 2 failed. Both fail on `main` too. |
| Dashboard backend (`react-dashboard/tests`, not slow) | 2570 passed, 5 failed. Two fail on `main` too, one needs the repo's editable install, and two hard-coded the old row-count split (updated to the date-boundary counts, 21 of 21 now pass). |
| Frontend type check | clean |
| Frontend unit tests (Vitest) | 3960 passed in 403 files |
| Playwright, `e2e/example-datasets` (7 files, serial) | 193 tests: 188 passed in the full run; the one failure (a refinery test that expected a notice the date split no longer produces) was rewritten and the refinery file then passed 31 of 31. Tests still named DEFECT are expected failures for the open groups. |
| black 26.10.1 on the changed library and test files | clean |

## Environment limits

- The deployed dashboard image does not install PyMC, so dynamic_reg and linear_reg (pymc) cannot run on the hosted Space. They were tested locally.
- GitHub Actions does not run on this repository at present: the account's payments have failed. The checks above were run locally.
