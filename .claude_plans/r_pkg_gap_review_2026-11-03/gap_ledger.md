# Gap ledger: py-tidymodels2 vs 9 R packages (2026-11-03)

Baseline: py-tidymodels2 @ main d109381. This is a read-only review. Per-repo detail is in `ts_models.md`, `ensembles_boosting.md`, `selection_importance.md`, `diagnostics_rules.md` and `rules_models.md`, all in this directory.

## Executive summary

py-tidymodels2 already covers the core of all nine packages. Most of what is left falls into two groups. The first is missing surface around existing engines: options, outputs and wiring. The second is a few whole model families that have no Python counterpart. The cheapest, highest-value work is in ensembling and in the existing rule_fit model. The review also found that rule_fit currently reports wrong rule coefficients, ignores `max_rules`, and fails on string class labels (see Side findings).

Per-repo verdicts:

- **garchmodels:** Univariate GARCH is partly covered by `garch_reg` (GARCH/GJR only, normal or t errors, no exogenous regressors or MA mean). Multivariate GARCH (DCC, copula, GO-GARCH) is absent.
- **bayesmodels:** Bayesian structural and state-space modelling is partly covered by `dynamic_reg`. Bayesian SARIMA, GARCH, stochastic volatility, ETS, MARS/BART and GAM have no engines.
- **modeltime.ensemble:** Mean and weighted averaging match exactly through `SimpleEnsemble`, and stacking exists but only with an elastic-net meta-learner. There is no median option, no ensemble `forecast(h)`, no ensemble intervals, no refit, and no per-group (nested) ensembles.
- **boostime:** ARIMA- and Prophet-plus-booster hybrids exist with XGBoost only. The CatBoost and LightGBM boosters are a small engine-wiring gap, and the generic `hybrid_model` already offers a workaround.
- **lorax:** Tree importance is covered. Rules can be pulled from a fitted tree only through SQL export, and boosted or ensemble models have no public rule-extraction or active-predictor API.
- **filtro:** Every core filter score exists as a recipe step. The ways to combine scores are narrow: desirability takes no specification, there is no shared score table, and the "count plus cutoff" selection is missing.
- **important:** Permutation importance exists, but at the original-predictor level it cannot roll dummy columns back up to their factor, and it lists the outcome as a feature. `step_predictor_retain` is missing.
- **auditor:** Scalar metrics and the basic residual tests and plots are covered. Influence diagnostics (Cook's distance, leverage), curve-based evaluation (REC, RROC, half-normal, PR and LIFT curves) and several small residual tests are missing.
- **rules:** `rule_fit` exists (through imodels rather than xrf) and is exposed in the dashboard. Cubist and C5.0 rule models are absent, and so is sub-model prediction (`multi_predict`).

## Per-repo status counts

The counts come from grep counts of the exact `| STATUS |` cells in each domain file, split by repo section (re-run after the edits in this pass).

| repo | sha | exports | rows | COVERED | PARTIAL | MISSING | NOT-APPLICABLE |
|---|---|---|---|---|---|---|---|
| garchmodels | 9d130162df0f | 27 | 10 | 0 | 3 | 3 | 4 |
| bayesmodels | 766e69b5ac08 | 61 | 16 | 0 | 4 | 5 | 7 |
| modeltime.ensemble | ace8e091e41e | 15 | 6 | 0 | 4 | 1 | 1 |
| boostime | b06267eb38f1 | 22 | 7 | 0 | 6 | 0 | 1 |
| lorax | 01b7875dadd8 | 9 | 8 | 1 | 5 | 0 | 2 |
| filtro | 8722710f6cbf | 36 | 16 | 4 | 9 | 0 | 3 |
| important | 96cfd679dc62 | 7 | 7 | 1 | 3 | 1 | 2 |
| auditor | 1f2fdc125017 | 111 | 37 | 11 | 9 | 13 | 4 |
| rules | 97996608dfb5 | 12 | 9 | 0 | 3 | 4 | 2 |
| **total** | | **300** | **116** | **17** | **46** | **27** | **26** |

## Ranked capability gaps

The ranking weights all categories equally. Score = user value (H=3, M=2, L=1) × feasibility (effort S=3, S–M=2.5, M=2, M–L=1.5, L=1). Ties are broken by value. Overlapping gaps are merged: rule extraction appears in both lorax and rules; the Bayesian GARCH gap appears in both garchmodels and bayesmodels; desirability appears in both filtro and important.

| rank | capability | source repo(s) | py-tidymodels2 status today | effort | 6-file new-model checklist? | dashboard exposure today | evidence pointer |
|---|---|---|---|---|---|---|---|
| 1 | Time-series-aware simple ensemble: `median`, `forecast(h)`, ensemble intervals, refit of all members, unscaled loadings | modeltime.ensemble | PARTIAL: mean/weighted exact, no forecast/median/refit | S | No | No (`SimpleEnsemble` not in the dashboard; only 2-model `hybrid_model`) | ensembles_boosting.md §1 rows `ensemble_average`, `ensemble_weighted`; gap G2 |
| 2 | Correct rule table from `rule_fit`: real coefficients, linear terms, `unit="columns"` importance | rules, lorax (`rule_text`) | PARTIAL: rule text retrievable via `extract_outputs()`/`tidy()`, but every coefficient is 0.0 (bug) | S | No | Yes (model exposed; generic coefficient table shows the zeros) | rules_models.md row `tidy (tidy.xrf)` + "Probe re-run"; diagnostics_rules.md lorax row `rule_text` |
| 3 | Influence diagnostics: Cook's distance, leverage, studentized residuals, outlier flagging | auditor | MISSING (only a private approximate Cook's D inside a feature-selection constraint) | S–M | No | No (residual/QQ/ACF plots exist) | diagnostics_rules.md auditor rows `model_cooksdistance…`, `check_residuals_outliers`; gap 1 |
| 4 | Per-group (nested) ensembles: average and metric-ranked weighted, group-tagged output, per-group accuracy | modeltime.ensemble | PARTIAL (nested average is row-aligned only, group column dropped) / MISSING (nested weighted) | M | No | No | ensembles_boosting.md rows `ensemble_nested_average`, `ensemble_nested_weighted`; G1 |
| 5 | PFI rolled up to the original predictor (dummy→factor), with the outcome excluded | important | PARTIAL (works only with a hand-built `groups=` map) | M | No | Partial (sensitivity routes exist; no rollup) | selection_importance.md §2; gap G1 |
| 6 | CatBoost/LightGBM engines for `arima_boost` (incl. auto) and `prophet_boost` | boostime | PARTIAL (XGBoost only; `lm_boost` already has all three) | S | Engine items only (engine files, `engines/__init__.py`, dashboard engine lists) | XGBoost engines only | ensembles_boosting.md §2 rows `boost_arima`, `boost_prophet`; G3; orchestrator effort revision M→S |
| 7 | Filter-step public score table, count-plus-cutoff selection, `tune()` on `top_n`/`top_p` | filtro | PARTIAL | S | No | Filter steps exposed; no score table | selection_importance.md gap G5 |
| 8 | Wider univariate `garch_reg`: EGARCH/APARCH/FIGARCH, skew-t/GED, xregs, MA mean | garchmodels | PARTIAL | S–M | No | Yes (garch_reg params) | ts_models.md §1; gap 3 |
| 9 | Desirability spec for score-blend selection (goal, low/high, target, exponent, importance) | filtro, important | PARTIAL (fixed goals, 3 scores) | S–M | No | Not verified | selection_importance.md gap G2 |
| 10 | Rule extraction and active predictors for decision_tree / rand_forest / boost_tree / bag_tree | lorax, rules (cross-check) | PARTIAL (decision tree only via `to_sql`) | M | No | No | diagnostics_rules.md lorax rows `extract_rules`, `active_predictors`, `num_ensemble_members`; rules_models.md cross-check |
| 11 | Curve-based evaluation: REC, RROC, half-normal envelope, PR/AUPRC, LIFT/gain | auditor | MISSING (scalars only) | M | No | No | diagnostics_rules.md rows 47, 56-60; gap 3 |
| 12 | Stacking with an arbitrary or CV-tuned meta-learner, plus `forecast`/refit on `BlendedStack` | modeltime.ensemble | PARTIAL (ElasticNet only) | M | No | Yes (elastic-net stack panel) | ensembles_boosting.md row `ensemble_model_spec`; G4 |
| 13 | Unified filter-score registry (ANOVA, AUC, chi-sq, RF, Spearman, gain ratio, SU, conditional/oblique RF) | filtro | PARTIAL | M | No | Partial | selection_importance.md gap G3 |
| 14 | `step_predictor_retain` (boolean expression over scores, re-scored at prep) | important | MISSING | M | No (new supervised step → `_SUPERVISED_STEP_TYPE_NAMES`) | No | selection_importance.md row 48; G4 |
| 15 | Small residual tests and plots: runs test, trend score, two-sided ECDF, lag-1 scatter, cross-model residual correlation/PCA, `mse`, `gini` | auditor | MISSING | S each | No | No | diagnostics_rules.md rows 42, 55, 61, 62, 69, 74; gap 4 |
| 16 | Cubist rule-based model trees (committees, neighbour correction, rule tidy) | rules, lorax | MISSING | M–L | **Yes** | No | rules_models.md row `cubist_fit`; gap 1 |
| 17 | rule_fit parity with xrf: XGBoost rule generator, boosting args, penalty path | rules | PARTIAL | S–M | No | Yes | rules_models.md row `xrf_fit` |
| 18 | Bayesian SARIMA, Bayesian GARCH (incl. GARCH-M), stochastic volatility | bayesmodels, garchmodels | MISSING | L (M each) | SARIMA/GARCH: engine-only; SV: **Yes** (`stoch_vol_reg`) | No | ts_models.md §2 rows `garch_reg…`, gap 2 |
| 19 | Multivariate GARCH (DCC/CCC, copula, GO-GARCH) | garchmodels | MISSING | L | **Yes** | No | ts_models.md §1 rows 22-24; gap 1 |
| 20 | Further Bayesian engines: ETS (LGT/SGT), MARS/BART, GAM, BSTS breadth on `dynamic_reg` | bayesmodels | MISSING / PARTIAL | M each | No (engines on existing specs) | No | ts_models.md gaps 4-7 |
| 21 | ARFIMA | garchmodels | MISSING | M | Yes (or an arima_reg engine) | No | ts_models.md gap 8 |
| 22 | Case weights in filter scores | filtro | MISSING (no case-weight role in the library) | M | No | No | selection_importance.md G6 |
| 23 | `multi_predict` sub-model prediction (penalty path, neighbours) | rules | PARTIAL (neighbors; xgboost/lightgbm trees; no penalty path) | M | No | No | rules_models.md row `multi_predict` |
| 24 | C5.0 rule classifier | rules | MISSING | L | **Yes** | No | rules_models.md row `c5_fit` |
| 25 | Recursive ensembles (incl. panel) | modeltime.ensemble | MISSING | L | No | No | ensembles_boosting.md G5 |

## Top 5: strongest counter-cases

1. **TS-aware simple ensemble.** `SimpleEnsemble.predict(future_df)` already works on any future frame the user builds. Single workflows already have `conformal_predict`. Median is a one-line change. So the gap is about convenience and consistency with `WorkflowFit.forecast`, not about capability.
2. **rule_fit rule table.** The model's predictions are correct (holdout fit is unaffected), so this defect only affects interpretation. Users who need rules can call `fit.fit_data["model"]._get_rules()` today. This is a bug fix rather than a new feature.
3. **Influence diagnostics.** Time-series users rarely act on Cook's distance. statsmodels `OLSInfluence` is one import away for anyone using the statsmodels engine. Interval and residual diagnostics, which already exist, carry most of the practical value.
4. **Nested ensembles.** `SimpleEnsemble` already averages `NestedWorkflowFit` predictions, and `extract_best_workflow(by_group=True)` does per-group model selection (top-1 weighting). A user can loop over groups by hand. The gap is ergonomics and metadata.
5. **PFI factor rollup.** Passing `groups={"g": [dummy columns]}` gives a correct factor-level importance (probe: 0.551). Most time-series feature sets are numeric, so the rollup matters mainly for categorical-heavy data.

## Implementation roadmap

### Phase 1: quick wins (effort S)

- **rule_fit fixes (gap 2 + side findings B1-B3).**
  - `py_parsnip/engines/imodels_rule_fit.py`: build the coefficient frame from `model._get_rules()`, including the linear terms. Decode a multi-column (one-hot) outcome back to labels, the way the other classification engines do. Pass `alpha` only when `penalty` is set, so that `max_rules` takes effect.
  - Add `rule_fit` to `MODEL_CATEGORIES`/`MODEL_DESCRIPTIONS` in `py_mcp/tools/_model_constants.py`.
  - Tests: `tests/test_parsnip/test_rule_fit.py`. Cover non-zero rule coefficients, a string outcome, and that `max_rules` changes the rule count.
- **TS-aware `SimpleEnsemble` (gap 1).**
  - `py_stacks/stacks.py`: add `type="mean"|"median"`, `scale_loadings`, `forecast(h)` (reuse the `WorkflowFit.forecast` date generation in `py_workflows/workflow_fit.py`), residual-calibrated intervals and `refit(data)`.
  - Tests: `tests/test_stacks/test_simple_ensemble_ts.py`.
- **Booster engines for `arima_boost`/`prophet_boost` (gap 6).**
  - New engine files in `py_parsnip/engines/`: `hybrid_arima_{lightgbm,catboost}`, `hybrid_auto_arima_{lightgbm,catboost}` and `hybrid_prophet_{lightgbm,catboost}`. Use `hybrid_lm_lightgbm.py` and `hybrid_lm_catboost.py` as templates.
  - Import the new engines in `py_parsnip/engines/__init__.py`.
  - Dashboard: add the new engines to the `engines=` lists in `react-dashboard/backend/api/routes/models.py` (~:990, ~:1017) and in `frontend/src/data/modelDefinitions.ts`. These are new engines on existing specs, so checklist items 1, 3 and 5 do not apply.
  - Tests: `tests/test_parsnip/test_arima_boost_engines.py` and `tests/test_parsnip/test_prophet_boost_engines.py`.
- **Filter score table and count-plus-cutoff selection (gap 7).**
  - `py_recipes/steps/filter_supervised.py`: add a public `scores_` table, combined `top_n` + `threshold` selection, and `tune()` support on `top_n`/`top_p` (auto-discovery in `py_tune/tune.py`). These are existing steps, so the supervised set is unchanged.
  - Tests: `tests/test_recipes/test_filter_supervised_scores.py`.
- **Small residual metrics (part of gap 15).**
  - `py_yardstick/metrics.py`: add `mse`, `gini` and a `runs_test`.
  - Tests: `tests/test_yardstick/test_residual_tests.py`.
- **Side-bug fixes.**
  - ljung_box: `py_yardstick/metrics.py:515-521`.
  - RF filter docstring: `py_recipes/steps/filter_supervised.py:283`.
  - Tests in `tests/test_yardstick/` and `tests/test_recipes/`.

### Phase 2: effort M

- **Influence diagnostics (gap 3).**
  - Add `cooks_d`, `leverage` and `student_resid` columns to `outputs` in `py_parsnip/engines/statsmodels_linear_reg.py` and `statsmodels_glm.py`. Use statsmodels `get_influence()`, and compute the hat matrix for `sklearn_linear_reg.py`.
  - Add a plot in `py_visualize/` and a residual-outlier flag.
  - Tests: `tests/test_parsnip/test_influence_diagnostics.py`.
- **Nested ensembles (gap 4).**
  - Add a `NestedEnsemble` (average + metric-ranked weighted) over `NestedWorkflowFit` in `py_stacks/stacks.py`, keeping the group column in the output.
  - Tests: `tests/test_stacks/test_nested_ensemble.py`.
- **PFI rollup (gap 5).**
  - `py_sensitivity/preprocess.py`: map dummy columns to their parent from the prepped recipe, and exclude the outcome.
  - Tests: `tests/test_sensitivity/test_pfi_factor_rollup.py`.
- **garch_reg breadth (gap 8).**
  - `py_parsnip/models/garch_reg.py` and `py_parsnip/engines/arch_garch.py`: add `vol`, `dist`, `x` and MA-mean arguments, plus the dashboard parameter catalog in `api/routes/models.py`.
  - Tests: `tests/test_parsnip/test_garch_reg.py`.
- **Desirability spec, score registry and `step_predictor_retain` (gaps 9, 13, 14).**
  - Work in `py_recipes/` (`select_auto.py`, `selection_regularized.py`, plus a new step file).
  - Each new supervised step must be added to `_SUPERVISED_STEP_TYPE_NAMES` in `py_workflows/workflow.py`.
  - Tests: `tests/test_recipes/test_predictor_retain.py` and `test_predictor_desirability_spec.py`.
- **Tree and boosting rule extraction (gap 10).**
  - Generalise the sklearn `tree_` walker behind `to_sql` (`py_workflows/export/`) into a public `extract_rules(fit, tree=…)` / `active_predictors(fit)`.
  - Parse the xgboost/lightgbm/catboost model dumps.
  - Tests: `tests/test_interpret/test_extract_rules.py`.
- **Curve evaluation (gap 11).**
  - Add curve functions (`rec_curve`, `rroc_curve`, `pr_curve`, `gain_curve`, `halfnormal`) to `py_yardstick/metrics.py`, plus plots in `py_visualize/`.
  - Tests: `tests/test_yardstick/test_curves.py`.
- **Stacking meta-learner (gap 12).**
  - `py_stacks/stacks.py`: `blend_predictions(meta_learner=ModelSpec, grid=…)`.
  - Tests: `tests/test_stacks/test_meta_learner.py`.

### Phase 3: effort L (or M–L)

- **Cubist (gap 16)**: full 6-file checklist.
  1. `py_parsnip/models/cubist_rules.py`.
  2. Engine in `py_parsnip/engines/`.
  3. `py_parsnip/__init__.py`.
  4. `py_parsnip/engines/__init__.py`.
  5. `py_mcp/tools/_model_constants.py`.
  6. Dashboard: `models.py`, `modelDefinitions.ts`, `MODEL_FACTORIES` in `workflow_executor.py`.
  - Tests: `tests/test_parsnip/test_cubist_rules.py`.
- **Bayesian SARIMA/GARCH (gap 18)**: new `pymc` engines on `arima_reg`/`garch_reg` in `py_bayes/engines/`, registered with `py_bayes`.
  - Stochastic volatility is a new spec (`stoch_vol_reg`), so it needs the full 6-file checklist.
  - Tests: `tests/test_bayes/` (needs the `[bayes]` extra).
- **Multivariate GARCH (gap 19)**: full 6-file checklist for `garch_multivariate_reg`, with a raw-path multi-outcome engine (two-step DCC on top of `arch`). Tests: `tests/test_parsnip/test_garch_multivariate_reg.py`.
- **C5.0, recursive ensembles, `multi_predict`, case weights, ARFIMA, further Bayesian engines (gaps 20-25)**: schedule on demand.

## Side findings (bugs found during the review)

| id | finding | location | repro |
|---|---|---|---|
| B1 | rule_fit reports every rule coefficient as 0.0 and drops the linear terms. The code reads `model.coef_`, which imodels 1.4.6 does not have | `py_parsnip/engines/imodels_rule_fit.py:276-279` | `rule_fit(max_rules=10, penalty=0.01).set_mode("regression").fit(df, "y ~ x1 + x2").extract_outputs()[1]`: all coefficients are 0, while `fit.fit_data["model"]._get_rules()` shows `x1 <= -0.00037` = -2.716 and `x2` = 0.529. Probe: `scratchpad/probes/A5_rule_fit_v2.py` |
| B2 | rule_fit classification fails on a string/categorical outcome: `ValueError: y should be a 1d array, got (200, 2)`. `logistic_reg` and `decision_tree` handle the same data. Tests only use a 0/1 int outcome | `imodels_rule_fit.py:63-66` (only a 1-column y is flattened); `tests/test_parsnip/test_rule_fit.py:171-181` | `df["cls"] = np.where(df.y > 0, "pos", "neg"); rule_fit().set_mode("classification").fit(df, "cls ~ x1 + x2")` |
| B3 | `max_rules` has no effect by default. The engine always passes `alpha`, and imodels then warns "Ignoring max_rules parameter since alpha passed explicitly". The dashboard exposes `max_rules` as a tunable | `imodels_rule_fit.py:110-116`; `react-dashboard/backend/api/routes/models.py:1583` | `max_rules=2` and `max_rules=30` both give 2 rules (imodels alpha 0.3) |
| B4 | `rule_fit` is missing from the MCP model constants (new-model checklist item 5) | `py_mcp/tools/_model_constants.py` (`grep -rn rule_fit py_mcp/` returns 0 hits) | grep |
| B5 | `ljung_box` silently returns NaN on statsmodels 0.15. The `acorr_ljungbox(..., return_df=False)` result handling fails, and a bare `except` swallows the error and returns NaN. diagnostics_rules.md has the probe; the exact exception was not re-derived in this pass. statsmodels 0.15 satisfies the `>=0.14.0` pin | `py_yardstick/metrics.py:515-521`; `pyproject.toml:57` | `py_yardstick.ljung_box` on any residual series with statsmodels 0.15.0 returns NaN (diagnostics_rules.md probes) |
| B6 | The `StepFilterRfImportance` docstring says "permutation-based" importance, but the code uses impurity `feature_importances_` | `py_recipes/steps/filter_supervised.py:283` vs `:459` | code read (`sed -n 283p;459p`) |
| B7 | Fisher's exact test on r×c tables silently falls back to chi-squared, and PFI's default metric fails on classification | see selection_importance.md G7 | per selection_importance.md probes |

## OPEN items

- **Bayesian fits not executed.** pymc is not installed in the probe venv (`python -c "import pymc"` gives ModuleNotFoundError). The bayesmodels PARTIAL rows that rest on `dynamic_reg` (trend, damped trend, seasonal, no predictors) are based on code reading only (`py_parsnip/engines/pymc_dynamic_reg.py:97-100, 141-200`). Next step: `pip install -e ".[bayes]"` in a disposable environment, then fit `dynamic_reg(trend=True, seasonal=True, seasonal_period=7)`.
- **Untested hybrid routes.** `hybrid_model(prophet_reg, boost_tree[lightgbm/catboost])` and an auto-ARIMA model1 were not probed.
- **Not exercised.** PFI on survival models and parallel PFI (`n_jobs>1`).
- **Dashboard exposure checked at the route/catalog level only.** No UI was rendered.
- **lorax pkgdown cross-check: resolved.** The fetch of https://lorax.tidymodels.org/reference/index.html succeeded. The reference index lists `active_predictors`, `as.party` (7 classes), `combine_rule_elements`, `extract_rules` (generic plus ObliqueForest, bart, cubist, lgb.Booster, party, rpart, xgb.Booster), `var_imp` (9 classes), `obliq_split_to_expr`, `rect_split_to_expr` and `rule_text`. Every name maps to an existing lorax row in diagnostics_rules.md. `num_ensemble_members` is exported but has no index entry. The site documents no capability beyond the NAMESPACE, so no row changes.

---

## Method appendix

### Evidence grading rule

- **Strong:** an executed probe, or a null grep plus a registry/spec listing.
- **Moderate:** a code read without execution.
- **Weak:** documentation or a CLAUDE.md claim only.

A status is moved only on strong or moderate evidence. Every row cites a file:line or a null-grep command.

### Interview decisions (sprint 20261103-065651)

- Gaps are weighted equally across categories, not forecasting-first.
- An R-backend-only feature is NOT-APPLICABLE unless the capability itself is missing.
- Each gap has a library column and a dashboard-exposure column.
- Output: ledger, roadmap, artifact page, and a commit/PR of the review files.
- Probe depth: code read plus executed probes.
- tidymodels/rules was added as repo #9 after the interview.

### Priors → posteriors

| repo | prior (words) | posterior | direction |
|---|---|---|---|
| garchmodels | gap yes (multivariate absent), medium | gap yes, high. Univariate was downgraded from covered to PARTIAL | toward gap |
| bayesmodels | gap yes, medium | gap yes, high for SARIMA/GARCH/SV/ETS/MARS. Structural/state-space moved to PARTIAL because of `dynamic_reg` | mixed: partly toward covered |
| modeltime.ensemble | partial, low | partial, moderately high. Averaging exact; median/forecast/nested missing | same direction, sharper |
| boostime | no gap, medium | narrow real gap (engine wiring) | toward gap |
| lorax | gap yes, medium | gap smaller than expected: PARTIAL, not absent (`to_sql` walker, zero importance for unused predictors) | **toward covered** |
| filtro | partial, low | partial, moderate-high | same, sharper |
| important | no gap, low | material partial gap (factor rollup, retain, desirability spec) | toward gap |
| auditor | gap yes, medium | gap yes, high. Basic residual tests are better covered than assumed | same, with a covered-side correction |
| rules | gap yes, medium | gap yes, higher. Three rule_fit bugs were also found | toward gap |

### Epistemic check

Not every posterior moved toward "gap". lorax moved toward "covered", and part of bayesmodels did too (structural models). Still, the distribution is skewed: no repo moved from "gap" to "no gap", while two moved from "no gap" to "gap" (boostime, important). So the two weakest MISSING claims were re-examined:

- **auditor `score_gini` (diagnostics_rules.md row 74).** The counter-case is that gini = 2·AUC − 1, which is trivial to compute from `roc_auc` (`py_yardstick/metrics.py:791`). Re-grep: `grep -rniE '\bgini\b' py_yardstick py_visualize` returns 0 hits, and the other hits in py_* are impurity criteria. The row stays **MISSING** as a named metric, but it is ranked low (gap 15, S effort) because it can be derived.
- **important `step_predictor_retain` (selection_importance.md row 48).** The counter-case is that `step_select_aggregator(aggregation="union")` can express `A>=t1 | B>=t2`. Re-check: `grep -rniE "predictor_retain|step_retain" py_*/` returns 0. The aggregator reads already-prepared sub-steps and does not re-score at prep (the A3 probe showed fold leakage on a 50-row re-prep). The row stays **MISSING**. The capability can be approximated, but not in a leak-safe way.
- A third candidate, auditor Cook's distance, was also re-checked. The only Cook's code is the private feature-selection penalty at `py_recipes/utils/constraints.py:2314-2392`. There is no per-observation output. The row stays MISSING.

### Normalisation (task 1)

The status cells in ensembles_boosting.md were wrapped in backticks. They were rewritten to the literal `| STATUS |` form with no other change. Grep counts: modeltime.ensemble PARTIAL 4 / MISSING 1 / NOT-APPLICABLE 1; boostime PARTIAL 6 / NOT-APPLICABLE 1. Both match A2's reported totals.

### Verification appendix (task 3)

Sampled with `random.seed(20261103)` over every COVERED/PARTIAL row (8 picks) and every MISSING row (4 picks) in the five domain files. All commands ran from /home/user/py-tidymodels2.

| # | row | check | result |
|---|---|---|---|
| 1 | ts_models.md:47 `bayesian_structural_reg` (PARTIAL) | `pymc_dynamic_reg.py:97-100` (trend/damped/seasonal args), `:141-143` (sigma_level, sigma_trend priors); `statsmodels_unobs_comp.py:16` `@register_engine("unobs_comp_reg","statsmodels")` | PASS |
| 2 | ensembles_boosting.md:20 `ensemble_model_spec` (PARTIAL) | stacks.py:70 `def add_candidates`, :163 `def blend_predictions`, :504 `def predict`, :215-217 `ElasticNet` | PASS |
| 3 | ensembles_boosting.md:21 `ensemble_nested_average` (PARTIAL) | workflow_spec.py:1266 `def fit_nested(` | PASS |
| 4 | rules_models.md:13 `xrf_fit` (PARTIAL) | rule_fit.py:17-22 args; imodels_rule_fit.py:17 register, :127-129 Regressor/Classifier; `__init__.py`:49, :150; engines/__init__.py:46; pyproject.toml:70 imodels pin | PASS |
| 5 | ensembles_boosting.md:37 `boost_prophet` (PARTIAL) | prophet_boost.py:39 def, :65 default engine; hybrid_prophet_boost.py:27 register | PASS |
| 6 | diagnostics_rules.md:25 lorax `rule_text` (PARTIAL) | imodels_rule_fit.py:262 is `coefficients = []`. The rule string is actually built at :272 and appended at :288 | PASS (line drift of ~10 lines; the claim holds. Note that B1 makes the coefficients beside the rule text wrong) |
| 7 | diagnostics_rules.md:71 `score_mae/rmse/r2` (COVERED) | metrics.py:154 `def mae`, :118 `def rmse`, :353 `def r_squared` | PASS |
| 8 | diagnostics_rules.md:58 `plot_roc/score_auc` (PARTIAL) | metrics.py:791 `def roc_auc` | PASS |
| 9 | ts_models.md:42 Bayesian GARCH (MISSING) | `grep -rniE "bayes.*garch\|garch.*bayes" py_*/` → 0; GARCH-M grep → 0 | PASS |
| 10 | ts_models.md:24 `cgarch` (MISSING) | copula∩garch grep → 0; `cgarch` → 0 | PASS |
| 11 | diagnostics_rules.md:57 RROC (MISSING) | The grep hits are the case-insensitive substring "rRoc" in `StepFilterRocAuc` (filter_supervised.py:712 plus 4 re-export lines), not RROC code | PASS on status. **The row's wording was corrected** (it described the hits as "RROC filter-step code") |
| 12 | ensembles_boosting.md:22 `ensemble_nested_weighted` (MISSING) | grep → 0; workflow_set_nested_results.py:269 `def extract_best_workflow(` | PASS |

Tally: 12/12 status checks pass, with one wording correction (row 11) and one line-drift note (row 6). No status changed from the spot-check.

### Other row edits in this pass

- rules_models.md: appended a "Probe re-run" section (rule_fit probe executed; bugs B1-B3). No status changed. The evidence grade for the `xrf_fit` and `tidy (tidy.xrf)` rows goes from moderate to strong, as stated in that section.
- diagnostics_rules.md:57: wording correction described above.
- ensembles_boosting.md: status-cell normalisation only.

## Status update (2026-11-03, after #389, #397 and the influence module)

The baseline above (main `d109381`) predates #389 (`f277342`, "close R-package feature gaps"). Checked against `main` at `843abd2` by running the tests, not by reading commit messages:

| rank | capability | status now | evidence |
|---|---|---|---|
| 1 | Simple ensemble: median, `forecast(h)`, intervals, refit | CLOSED by #389 | `tests/test_stacks/test_simple_ensemble_ts.py`, 18 pass. Intervals are symmetric split-conformal (constant width across horizon), not member spread |
| 2 | `rule_fit` coefficients, `max_rules`, string labels | CLOSED by #389 | `tests/test_parsnip/test_rule_fit.py::TestRuleFitBugFixes`, 5 pass; each fix fails when reverted. Caveat: the `max_rules` test needs `PYTM_DISABLE_FREQ_DEFAULTS=1`; with the frequency resolver on, a resolver-supplied penalty may still override `max_rules` (not investigated). `rule_fit` is still missing from `py_mcp/tools/_model_constants.py` |
| 3 | Influence diagnostics | CLOSED here | `py_yardstick.influence_diagnostics`: leverage, Cook's distance, internal/external studentized residuals, DFFITS, flags. Known-answer tests against statsmodels `get_influence()` at atol 1e-8. Supports statsmodels OLS and unpenalised sklearn `linear_reg` only |
| 6 | CatBoost/LightGBM for `arima_boost` / `prophet_boost` | CLOSED | engines registered (#389); dashboard backend filtering fixed by regenerating the catalog (#397). The two prophet hybrids are not fit-tested (`prophet` not installed in this environment) |
| 7 | Filter-step score table, count-plus-cutoff | CLOSED by #389 | `scores_` accessor (columns variable/score/rank/selected), `top_n`/`top_p` with `threshold`, `combine='and'\|'or'`; `tests/test_recipes/test_filter_supervised_scores.py`, 19 pass |

Ranks 4, 5, 8-17 were not re-checked here and may also be partly closed by #389.
