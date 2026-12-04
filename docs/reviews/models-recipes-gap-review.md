# Models and recipes gap review

The sections through the appendices are the 2026-10-15 report. They were left as written when the [2025–26 delta](#2025-26-delta) was added on 2026-10-17. That delta cites pages fetched that day and records `Workflow.add_postprocessor`, which landed with it. October line numbers in the headline are not re-checked here; the delta cites the current files.

Date of code read: 2026-10-15. Upstream R indexes were fetched the same day (see Sources). GitHub Actions is on a billing hold, so nothing here waits on CI and no test suite was executed.

## How to read this

Status words used throughout:

- **Present** — a Python factory or `Recipe.step_*` method covers the R item’s job.
- **Partial** — the name exists, and at least one of mode, engine, or argument set is thinner than the R original.
- **Missing** — no factory or step covers it.

Scores are 1–5. **Impact** is how often a tidymodels or Python user would hit the hole. **Effort** is build size (1 = a catalog field, 5 = a new subsystem). **Risk** is chance of API, leakage, or fit/predict breakage. Rank is impact ÷ effort, highest first.

Claims cite a file path or an upstream URL. Items marked **unverified** were not re-read line by line in this pass.

### Method

Local inventory was an AST walk of `py_parsnip/models/*.py` factories, a regex of `@register_engine` in `py_parsnip/engines/` and `py_bayes/engines/`, and an AST walk of `Recipe.step_*` in `py_recipes/recipe.py`. Those counts were cross-checked against:

- `py_parsnip/__init__.py` `__all__`
- `py_mcp/tools/_model_constants.py` (`MODEL_CATEGORIES`, `MODEL_DESCRIPTIONS`, `STEP_CATEGORIES`)
- `py_mcp/tools/tuning.py` `DEFAULT_PARAM_INFO`
- `react-dashboard/frontend/src/data/modelDefinitions.ts`
- `react-dashboard/frontend/src/data/recipeSteps.ts`
- `react-dashboard/backend/api/routes/models.py` `MODEL_DEFINITIONS`
- `react-dashboard/backend/api/routes/recipes.py` `STEP_DEFINITIONS`
- `react-dashboard/backend/services/workflow_executor.py` `MODEL_FACTORIES` and step dispatch
- `react-dashboard/backend/services/catalog_params.py` `coerce_model_params`
- `.github/workflows/test.yml`

An early dashboard-parameter regex treated TypeScript type names (`number`, `select`) as model ids and mis-counted nested option objects. That diff is **not** used below. Parameter mismatches in section 1.3 were read from source.

`tidy` was searched as `def tidy` under `py_parsnip/` and `py_recipes/`. Zero definitions.

“Has docs” in the appendix means the identifier string appears under `docs/` or `textbook/`. That is a name mention (API pages, chapter 35, chapter 36, complete-reference catalogs). It is **not** a worked example. Per-item notebook coverage is **unverified**.

## Headline

The library is a time-series-heavy superset of a tidymodels subset, with three structural holes:

1. **No censored mode.** `ModelSpec.mode` is `"regression" | "classification" | "unknown"` (`py_parsnip/model_spec.py` line 220). `set_mode()` accepts only `"regression"` and `"classification"` (lines 276–286). `survival_reg` is stored as `mode="regression"` (`py_parsnip/models/survival_reg.py` line 89).
2. **No `tidy()`** on model fits or recipe steps. Coefficients come from `extract_outputs()`, which returns `(outputs, coefficients, stats)`.
3. **`tune()` markers live only on `ModelSpec.args`.** `py_tune/tune.py` `_discover_tunables_from_workflow` scans the model spec. Recipe steps do not import `TuneParameter`. Auto ranges are the dict `_DEFAULT_PARAM_RANGES` (penalty, mixture, trees, tree_depth, min_n, learn_rate, stop_iter, loss_reduction, sample_size, mtry, neighbors, cost, rbf_sigma, degree, hidden_units, epochs, dropout, and ARIMA orders). An explicit `param_info` can still tune any model arg. MCP `DEFAULT_PARAM_INFO` covers five models only: `linear_reg`, `boost_tree`, `rand_forest`, `decision_tree`, `svm_rbf` (`py_mcp/tools/tuning.py` lines 42–62).

Counts from the AST walk: **65** model factories (all exported), **75** `@register_engine` pairs, **169** `Recipe.step_*` methods, **304** step classes. `CLAUDE.md` still says 56 active specs and 67 engines; that file was not updated (this review does not edit library docs). The 65 includes the deprecated `sarimax_reg` factory.

MCP model categories, descriptions, and step categories match the library exactly (0 missing either way). The dashboard and the backend recipe route do not.

## 2025–26 delta

Fetched 2026-10-17. This section does not re-score the October inventory. “Small” means a change that fits in one PR without a new package and without the work already assigned to other roadmap items.

| Upstream change | What it added | py-tidymodels on this tree | Recommendation | Size |
|---|---|---|---|---|
| workflows 1.3.0 post stage, CRAN 2025-08-27 ([news](https://workflows.tidymodels.org/news/index.html), [`add_tailor()`](https://workflows.tidymodels.org/reference/add_tailor.html)) | `add_tailor()` / `remove_tailor()` / `update_tailor()` / `extract_postprocessor()` / `.fit_post()`. A tailor that must be trained takes `fit(data_calibration=)` so the calibrator is not fit on in-sample predictions. | `Workflow.add_postprocessor()` clips, rounds, and thresholds after `predict`, `forecast`, and `conformal_predict`. `calibrate="logistic"\|"isotonic"\|"beta"\|"linear"` with `calibration_prop` or `fit(data_calibration=)` trains the calibrator on rows the model did not see (`py_workflows/calibration.py`). `buffer` writes an equivocal class. | Shipped, including the calibration split. | R16 |
| tailor ([home](https://tailor.tidymodels.org/)) | [`adjust_numeric_range()`](https://tailor.tidymodels.org/reference/adjust_numeric_range.html) truncates `.pred` and does not train. [`adjust_probability_threshold()`](https://tailor.tidymodels.org/reference/adjust_probability_threshold.html) changes the class cutoff and does not train. [`adjust_probability_calibration()`](https://tailor.tidymodels.org/reference/adjust_probability_calibration.html) refits probabilities and says a different subset must train it. Equivocal zones are a third class adjustment. | `clip` is the range adjustment. `threshold` is the cutoff adjustment. `round` is decimal places on the numeric prediction columns. `calibrate` is the trained probability adjustment. `buffer` is the equivocal zone. The dashboard post-processing panel and MCP `add_postprocessor` send the same fields. | Shipped. | R16 |
| filtro ([home](https://filtro.tidymodels.org/)) | Supervised filter scores: ANOVA F, correlation, random-forest importance, information gain, ROC AUC, chi-squared / Fisher. The home page does not name a recipe step. | `ScoreResult` plus `score_corr`, `score_variance`, and `score_mutual_info` in `py_recipes/steps/select_auto.py`. `step_select_auto` blends those three on the training rows. | The other filtro scorers (ANOVA, random forest, ROC AUC, chi-squared) stay on their existing steps. | R14 |
| important ([home](https://important.tidymodels.org/index.html)) | `step_predictors_retain()`, `step_predictors_best()`, `step_predictors_desirability()`. The last two keep a tunable proportion of predictors and can blend several scores. Written for censored outcomes as well as ordinary ones. | `step_predictors_best` / `step_predictors_desirability` and the singular spellings delegate to `step_select_auto` and keep the same columns. They are not a second selector. `step_predictors_retain` is not implemented. | Censored-outcome retention stays open. | R14 |
| orbital ([home](https://orbital.tidymodels.org/)) | `orbital(wf_fit)` turns a fitted workflow into equations and `predict()`s them in SQL (the home-page example is SQLite) and Spark. | `to_sql` (`py_workflows/export/sql.py`) scores `linear_reg`, gaussian-identity / binomial-logit / poisson-log `glm`, and sklearn `decision_tree` (nested `CASE WHEN`, with a node and depth guard). Steps include normalize, center, scale, mean/median/mode impute, dummy, log, sqrt, raw poly, interact, other, and arithmetic mutate. Anything else raises `NotImplementedError` and names it. There is no orbital object and no Spark backend. | Spark stays out. | R17 |
| parsnip 1.3.0 quantile-regression mode, CRAN 2025-02-14 ([news](https://parsnip.tidymodels.org/news/index.html)) | Mode `"quantile regression"`, a `linear_reg()` engine `"quantreg"`, quantile levels set via `set_mode()`, predictions in a `hardhat::quantile_pred()` vector. parsnip 1.6.1 on the same page also gives `null_model()` a quantile mode. | `set_mode("quantile regression", quantile_levels=)` is accepted. `quantile_reg` (sklearn) and `boost_tree` (LightGBM, XGBoost, CatBoost) fit it and predict `.pred_q<level>`. Other engines raise `ValueError` at fit and name the supported engines. There is no `linear_reg` quantreg engine and `null_model` has no quantile argument. The October headline above is the pre-R16 inventory. | Shipped for the two factories that support it. MCP `add_model` and `build_and_fit_workflow` pass `mode` and `quantile_levels` through `set_mode`. | R16 |
| recipes 1.3.0 ([blog, 2025-04-23](https://tidyverse.org/blog/2025/04/recipes-1-3-0/)) | `strings_as_factors` moved from `prep()` to `recipe()`. `step_select()` deprecated in favor of tidyselect inside other steps. `step_dummy(contrasts=)`. Tidyselect allowed in more step arguments. `step_impute_bag()` uses less memory. | Selectors stay Python callables (`py_recipes/selectors.py`), not an R tidyselect parser. `step_select` remains. `step_dummy(contrasts=)` accepts `treatment` (full one-hot), `sum`, `helmert`, and `poly`. Domain-constraint, grouped-selection, DoWhy treatment, and IV instrument arguments resolve those callables. | `step_select` is not deprecated. Strings are not converted to categoricals inside `prep()`. | Smaller |

`Workflow.add_postprocessor(clip=(0, None))` is the tailor “range” adjustment for a numeric prediction: values below 0 become 0, and the upper side stays open. `round` is decimal places. `threshold` writes `.pred_class`. `calibrate` with `calibration_prop` or `fit(data_calibration=)` trains on held-out rows. `buffer` writes an equivocal class. The same object is what the MCP tool `add_postprocessor` attaches. The React dashboard model step edits the same controls and sends them on `POST /api/workflow/run`.

## 1. Inventory

Full rows are in [Appendix A](#appendix-a--model-inventory) and [Appendix B](#appendix-b--recipe-step-inventory).

### 1.1 Models

Every factory hard-codes a mode inside `ModelSpec(...)`. The usual literal is `"regression"`. Exceptions read from source:

| Factory | Mode literal | Engines (path) | Notes |
|---|---|---|---|
| `discrim_linear`, `discrim_quad`, `naive_bayes`, `logistic_bayes` | classification | sklearn / pymc | Factory default matches the job |
| `rule_fit` | unknown | imodels | Engine branches on classification; dashboard mode is `both` |
| `survival_reg` | regression | lifelines (raw) | Censored AFT + Cox via `dist=`; see parity |
| every other factory | regression | see appendix | Including trees and SVMs that *can* classify after `set_mode()` |

Engines with a classification branch in the engine file (`classification_branch` in the AST scan): `bag_tree`, `decision_tree`, `extra_trees`, `rand_forest`, `svm_poly` (sklearn), `discrim_linear`, `discrim_quad`, `naive_bayes`, `null_model`, `rule_fit`. Factories for the tree/SVM group still default to regression; `set_mode("classification")` is what flips them.

`boost_tree` engines (`xgboost`, `lightgbm`, `catboost`), `svm_rbf` (SVR), `svm_linear`, `mlp` (MLPRegressor), and `nearest_neighbor` (KNeighborsRegressor) have **no** classification branch. A search for `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`, `MLPClassifier`, `KNeighborsClassifier`, and `SVC(` under `py_parsnip/engines/` returned no matches. The dashboard still labels all five `mode: 'both'` (`modelDefinitions.ts`, `boost_tree` at line 266; the same flag on `svm_rbf`, `svm_linear`, `mlp`, `nearest_neighbor`).

`engine_capabilities.py` records one unsupported pair: `("boost_tree", "catboost")` drops `reg_alpha` and `loss_reduction`.

Auto-tune names (args that also appear in `_DEFAULT_PARAM_RANGES`) are listed per factory in Appendix A. Models whose main knobs are absent from that dict — `glm` family/link, `mars`, `pls` `num_comp`, Prophet scales, ETS components, Croston `method`/`alpha`, most raw-path TS orders beyond ARIMA — do not auto-discover a range. Callers can still pass `param_info`.

### 1.2 Recipe steps

Pattern, confirmed on `StepNormalize` and the class scan: the spec class implements `prep()` and returns a `Prepared*` object; `bake()` lives on that prepared class. A follow-up link of each of the 169 steps to a bake-bearing prepared class found **0** steps without one. The first scan that looked for `def bake` on the spec class (90 “missing”) was a false positive.

**0** steps define `tidy()`.

**0** steps carry `TuneParameter`. Numeric knobs (window, lags, `num_breaks`, `alpha`, GA generations, and so on) are ordinary arguments. They are tunable only if a caller builds `param_info` by hand, and the discovery helper will not see them.

Column policy (`py_recipes/selectors.py`, and the 2026-06-04 note in `recipeSteps.ts`): an omitted column argument resolves through `resolve_step_columns` toward `all_numeric_predictors()` (outcome excluded), with a univariate fallback to `all_numeric()` only when that selector matches nothing. Selectors that exist: `all_numeric`, `all_nominal`, `all_integer`, `all_float`, `all_string`, `all_datetime`, `all_predictors`, `all_outcomes`, `all_numeric_predictors`, `all_nominal_predictors`.

Role selectors present in R recipes and absent here: `all_date`, `all_factor`, `all_logical`, `all_ordered`, `has_role`, `has_type`. Case-weight roles and `check_*` steps are also absent. **Unverified** whether any step invents an extra role string beyond this list.

`Recipe.juice()` exists (`py_recipes/recipe.py` line 8870). R recipes marks `juice()` superseded.

Steps with **no** `.step_x(` call under `tests/` (14):

`step_cut`, `step_fractional_diff`, `step_kpca`, `step_oscillators`, `step_permutation_entropy`, `step_ratio`, `step_risk`, `step_select_knockoff`, `step_select_purged_background_shap`, `step_timeseries_signature`, `step_trend`, `step_volatility`, `step_volatility_ewm`, `step_weight_time_decay`.

A second counter that also required the call to sit in a file whose name contains the step reported 16 steps; the 14 above are the call-site list. Many other steps are tested inside shared files (`test_timeseries.py`, `test_transformations.py`) and have no file named after themselves (141 steps). Absence of a dedicated filename is a weak signal and is **not** treated as “untested”.

### 1.3 Catalog cross-check

#### Aligned

- All 65 factories are in `py_parsnip/__init__.py` `__all__` (plus non-models `ModelFit`, `ModelSpec`, `NestedModelFit`, `add_conformal_intervals`, `load_result_bundle`, `save_result_bundle`).
- MCP `MODEL_CATEGORIES` and `MODEL_DESCRIPTIONS` include all 65.
- MCP `STEP_CATEGORIES` includes all 169 library steps and nothing else.
- `sarimax_reg` stays in the dashboard as `deprecated: true` with `replacedBy: 'arima_reg'`. `coerce_model_params` rewrites the type to `arima_reg` (`catalog_params.py` lines 154–160).

#### Models missing from the dashboard

These five factories are in the library and in MCP, and absent from `modelDefinitions.ts`, backend `MODEL_DEFINITIONS`, and `MODEL_FACTORIES`:

| Factory | Engine | File |
|---|---|---|
| `garch_reg` | arch | `py_parsnip/models/garch_reg.py` |
| `markov_switch_reg` | statsmodels | `py_parsnip/models/markov_switch_reg.py` |
| `neural_forecast_reg` | nhits (neuralforecast) | `py_parsnip/models/neural_forecast_reg.py` |
| `survival_reg` | lifelines | `py_parsnip/models/survival_reg.py` |
| `unobs_comp_reg` | statsmodels | `py_parsnip/models/unobs_comp_reg.py` |

#### Dashboard mode `both` vs engine reality

| Model | Dashboard mode | Engine classification branch | predict class/prob |
|---|---|---|---|
| `decision_tree`, `rand_forest`, `bag_tree`, `extra_trees`, `svm_poly` | both | yes (sklearn) | yes |
| `null_model`, `rule_fit` | both | yes | `rule_fit` has proba; `null_model` class branch has no `predict_proba` in the scan |
| `boost_tree`, `svm_rbf`, `svm_linear`, `mlp`, `nearest_neighbor` | both | no | no |

`mars` and `pls` are dashboard `regression` and engine regression-only. R parsnip documents both modes for both (see section 2). That is a parity gap, and the dashboard does not over-claim it.

#### Parameter mismatches that were read from source

`coerce_model_params` is the intentional translator. Several name differences are reconciled there and are **not** bugs:

- `exp_smoothing` `trend`/`season`/`error` value `"none"` is rewritten to `None` before the factory (`catalog_params.py` lines 162–165). The factory itself raises `ValueError` on the string `"none"` (`py_parsnip/models/exp_smoothing.py` lines 107–112). Dashboard users who pick “None” are safe on the executor path. Direct `exp_smoothing(trend="none")` still raises. Dashboard defaults for trend and season are `'additive'`, and the option list includes `'none'` (`modelDefinitions.ts` lines 499–508).
- `ets_boost`: the engine reads `season` / `season_period`; the factory kwargs are `seasonal` / `seasonal_period`. Coercion maps them (lines 178–192).
- `gam_boost`: engine reads `adjust_deg_free` / `select_splines`; factory kwargs are `n_splines` / `select_features`. Coercion maps them (lines 194–201).
- `adam_reg`: dashboard scalars `non_seasonal_ar` / `differences` / `ma` fold into the factory `orders` dict (lines 220–231). `smooth` requires Python ≥ 3.11 (noted in `py_parsnip/models/adam_reg.py`; **unverified** against the current Space image in this pass).
- `theta_reg` catalog no longer sends `theta`; coercion drops it if it appears (lines 237–243). Matches the factory.
- `panel_reg` `random_effects` `"none"` / bool mapping (lines 258–264).

Mismatches that remain after coercion:

| Item | What the catalog shows | What the factory accepts | Where |
|---|---|---|---|
| `prophet_reg` growth `logistic` | growth, changepoint and seasonality scales, `seasonality_mode` | also `cap`, `floor`, `seasonality_yearly` / `weekly` / `daily` | `modelDefinitions.ts` lines 470–484; factory params from AST; engine applies cap/floor onto the frame (`py_parsnip/engines/prophet_engine.py` lines 112–120) and does not invent a cap when growth is logistic |
| `croston_reg` | method `classic` / `optimized` / `sba` | also `tsb`, and `alpha` | `modelDefinitions.ts` lines 676–682; `py_parsnip/models/croston_reg.py` `_VALID_METHODS` includes `tsb` |
| `dynamic_reg` | drift priors for coef and sigma, trend/season flags, MCMC `draws`/`chains`/`tune`/`target_accept` | also `prior_level_drift`, `prior_trend_drift`, `prior_seasonal_drift` | `modelDefinitions.ts` lines 428–438. MCMC knobs are engine extras via `ENGINE_EXTRA_ARGS`, as `CLAUDE.md` describes |
| `neural_prophet_reg` | growth, changepoints, seasonality mode, epochs, learning rate, `n_lags` | also AR reg, hidden layers, `d_hidden`, batch size, loss, quantiles, device, per-season flags | AST params vs the dashboard block at lines 550+ (**exact dashboard field list unverified** past the summary in the prior read; factory list is from AST) |

`glm` dashboard family/link selects match the statsmodels engine families (gaussian, poisson, gamma, binomial, inverse gaussian, negative binomial, tweedie). Mode stays regression, including `family="binomial"`. There is no `predict_proba` path on `py_parsnip/engines/statsmodels_glm.py`.

#### Recipe catalog

Frontend `recipeSteps.ts` entries that are **not** `Recipe` methods (19). The executor maps the ones that are meant to run:

| Catalog name | Executor target | Source |
|---|---|---|
| `step_one_hot` | `step_dummy(..., one_hot=True)` | `workflow_executor.py` ~2152 |
| `step_ordinal` | `step_integer` | ~2154 |
| `step_target` | `step_target_encode` | ~2156 |
| `step_bin` | `step_discretize` | ~2188 |
| `step_spline` | `step_ns` | ~2219 |
| `step_spline_b` | `step_bs` | ~2225 |
| `step_corr` | `step_select_corr` | ~2435 |
| `step_macd`, `step_rsi` | `step_oscillators` | ~2997–3010 |
| `step_bollinger`, `step_atr` | `step_volatility` | ~3019–3030 |
| `step_adx` | `step_trend` | ~3045 |
| `step_sma` | `step_rolling(stats=["mean"])` | ~3056 |
| `step_ema` | `step_ewm` | ~3063 |

Disabled on purpose, with an explanation in the palette (`recipeSteps.ts` lines 3082–3146): `step_sample`, `step_filter`, `step_slice`, `step_arrange`, `step_shuffle`. The comment states row mutation inside a recipe would break train/test alignment. That is a product decision, not a forgotten binding.

Library steps absent from the frontend catalog (6): `step_degree_days`, `step_eix`, `step_inverse_log`, `step_ragged_edge`, `step_select_corr` (reached only through the `step_corr` alias), `step_temporal_resample`. The frontend header (lines 37–39) lists `step_eix` among removed phantoms, while `Recipe.step_eix` exists. The comment and the library disagree.

Backend `STEP_DEFINITIONS` (`api/routes/recipes.py`) is staler than the frontend. Names in the backend list that are not `Recipe` methods (31) include the frontend aliases **plus** phantoms the frontend header says were removed: `step_bin2factor`, `step_cointegration`, `step_hyperbolic`, `step_select_anova`, `step_select_boruta`, `step_select_genetic`, `step_select_mutual_info`, `step_select_pvalue`, `step_select_rf_importance`, `step_select_rfe`, `step_select_vif`, `step_select_vip`. The live names are `step_boruta`, `step_rfe`, `step_vif`, `step_vip`, `step_pvalue`, `step_filter_*`.

Library steps absent from that backend list (52): `step_best_normalize`, `step_breakpoint_dummies`, `step_cumcount_sign`, `step_cyclic_encode`, `step_degree_days`, `step_dt_pred_features`, `step_fpca`, `step_hampel`, `step_impute_locf`, `step_impute_mice`, `step_inverse_log`, `step_lag_auto`, `step_math_features`, `step_mrmr`, `step_optimal_bin`, `step_outlier`, `step_quantile_encode`, `step_ragged_edge`, `step_relative_features`, `step_remove_original_predictors`, `step_scaled_pca`, `step_select_autocorr_filter`, `step_select_block_permutation`, `step_select_causal_impact`, `step_select_ccm`, `step_select_ci_tests`, `step_select_domain_constraints`, `step_select_dowhy`, `step_select_dynotears`, `step_select_fold_aware_importance`, `step_select_for_model`, `step_select_genetic_rl`, `step_select_ges`, `step_select_grouped`, `step_select_hsic_lasso`, `step_select_iv`, `step_select_knockoff`, `step_select_powershap`, `step_select_purged_background_shap`, `step_select_sage`, `step_select_sgl`, `step_select_shaprfecv`, `step_select_transfer_entropy`, `step_select_ts_stability`, `step_sir`, `step_spectral`, `step_target_encode`, `step_temporal_resample`, `step_tsfresh`, `step_vmd`, `step_wavelet`, `step_woe`.

The UI reads `recipeSteps.ts`. The backend route is a second catalog. `react-dashboard/tests/test_catalog_parity.py` is documented as checking frontend types against `Recipe` methods or executor branches. Whether that test also locks `recipes.py` is **unverified** (file not re-read in this pass).

## 2. Parity with current R tidymodels

Indexes fetched 2026-10-15. Extension engines that do not appear in the short `show_engines()` tibble on a reference page are marked **unverified** when only the index or the page description was available. The censored package reference index returned almost no function list (package docs and `time_to_million` only); censored engines are taken from the parsnip model pages that name them.

### 2.1 parsnip model functions

Source: <https://parsnip.tidymodels.org/reference/index.html>

| R function | Status | Python | What is thinner |
|---|---|---|---|
| `linear_reg` | Partial | `linear_reg` — sklearn, statsmodels, pymc, pymc_hierarchical | R engines include lm, glm, glmnet, stan, brulee, keras/keras3, spark, gee, glmer, gls, lme, lmer, quantreg, h2o. Quantile regression is a separate `quantile_reg` (sklearn), not a `linear_reg` engine |
| `logistic_reg` | Missing | `glm(family="binomial")` stays mode regression; `logistic_bayes` is a different spec | R is classification-only, engines glm, glmnet, LiblineaR, spark, keras, keras3, stan, brulee (show_engines example); page also names gee, glmer, h2o, stan_glmer |
| `poisson_reg` | Partial | statsmodels engine; plus separate `poisson_bayes` | R engines glm, gee, glmer, glmnet, h2o, hurdle, stan, stan_glmer, zeroinfl |
| `boost_tree` | Partial | xgboost, lightgbm, catboost; regression only; xgb/lgb quantile path sets `.pred_lower` | R modes include classification and censored regression. Engines named on the page: xgboost, C5.0, catboost, h2o, lightgbm, mboost, spark. No C5.0, no censored |
| `rand_forest` | Partial | sklearn; regression default; classification via `set_mode` | R also censored and quantile (grf). Engines named: ranger, aorsf, grf, h2o, ordinalForest, partykit, randomForest, randomForestSRC, spark |
| `decision_tree` | Partial | sklearn; classification via `set_mode` | R also censored. Engines: rpart, C5.0, partykit, rpartScore, spark. Full `show_engines()` tibble **unverified** |
| `bag_tree` | Partial | sklearn | R engine list **unverified** beyond the index entry. No censored mode |
| `mars` | Partial | pyearth, regression only | R documents classification and regression; engine earth |
| `mlp` | Partial | sklearn MLPRegressor | R classification and regression; engines nnet, brulee, brulee_two_layer, h2o, keras, keras3, qrnn |
| `svm_rbf` | Partial | sklearn SVR | R classification and regression; engine kernlab |
| `svm_linear` | Partial | sklearn, no SVC in the engine file | Same shape as `svm_rbf`. Full R `show_engines()` **unverified** |
| `svm_poly` | Partial | sklearn, classification branch present | R engine kernlab. Mode default in Python is still regression |
| `nearest_neighbor` | Partial | sklearn regressor | R classification and regression; engine kknn |
| `naive_Bayes` | Partial | `naive_bayes` (sklearn GaussianNB), classification | R engines klaR, h2o, naivebayes |
| `null_model` | Present | parsnip engine, both modes in the engine | R engine list **unverified** |
| `pls` | Partial | sklearn, regression | R classification and regression; engine mixOmics |
| `gen_additive_mod` | Partial | `gen_additive_mod` engine `pygam` (`py_parsnip/engines/pygam_gam.py`) | R engine list **unverified**. Python is regression-only in the mode literal |
| `discrim_linear`, `discrim_quad` | Present | sklearn | Regularized and flexible discriminant specs are missing (below) |
| `discrim_regularized`, `discrim_flexible` | Missing | — | Index only |
| `rule_fit` | Partial | imodels, mode literal `unknown` | R engine xrf / other engines **unverified** |
| `survival_reg` | Partial | lifelines Weibull / lognormal / loglogistic AFT and Cox via `dist=` | R mode is censored regression; engines survival, flexsurv, flexsurvspline. Python has no exponential AFT (factory raises). No prediction-interval columns (`.pred_lower` absent). Not on the dashboard |
| `proportional_hazards` | Partial | `survival_reg(dist="cox")` only | No `proportional_hazards()` spec. R engines survival, glmnet |
| `multinom_reg` | Missing | — | |
| `ordinal_reg` | Missing | — | |
| `glm_grouped` | Missing | `panel_reg` is a different panel-regression spec | Not treated as a port of `glm_grouped` |
| `bag_mars`, `bag_mlp` | Missing | — | |
| `bart` | Missing | — | |
| `cubist_rules`, `C5_rules` | Missing | — | |
| `auto_ml` | Missing | — | agua overlap |
| `tabular_auto_int`, `tabular_chronos`, `tabular_icl`, `tabular_pfn`, `tabular_rln`, `tabular_resnet`, `tabular_saint` | Missing | — | Newer parsnip tabular foundation specs. No TabPFN/Chronos/SAINT wrapper found |

### 2.2 modeltime

Source: <https://business-science.github.io/modeltime/reference/index.html>

| R | Status | Python |
|---|---|---|
| `prophet_reg` | Present | prophet engine, raw path, intervals |
| `prophet_boost` | Partial | hybrid prophet + xgboost. `.pred_lower` not found on that engine. `stop_iter` is dropped by coercion |
| `arima_reg` | Present | statsmodels, auto_arima/pmdarima, statsforecast |
| `arima_boost` | Present | `hybrid_arima_xgboost`, `hybrid_auto_arima_xgboost` |
| `exp_smoothing` | Present | statsmodels. String `"none"` rejected by the factory; dashboard path coerces it |
| `seasonal_reg` | Partial | statsmodels decomposition. R seasonal_reg is the TBATS/STLM interface. Python TBATS is the separate `tbats_reg` (statsforecast) |
| `adam_reg` | Present | smooth engine. Python ≥ 3.11 noted in the factory |
| `window_reg` | Present | regression window model |
| `naive_reg` | Present | comment in the engine likens it to sktime `NaiveForecaster`; it is not a sktime wrapper |
| `nnetar_reg` | Missing | — |
| `temporal_hierarchy` | Missing | — |
| `recursive()` | Partial | `recursive_reg` wraps skforecast `ForecasterRecursive` only (`py_parsnip/engines/skforecast_recursive.py`) |
| Nested forecasting helpers | Partial | `Workflow.fit_nested` / `NestedWorkflowFit` cover a different API. Modeltime’s `modeltime_nested_fit` surface was not diffed function-by-function (**unverified** parity of reconcile/accuracy helpers) |

Python specs with no modeltime/parsnip twin (extensions, not gaps): `dynamic_reg`, `neural_prophet_reg`, `stl_reg`, `theta_reg`, `auto_theta`, `auto_ces`, `croston_reg`, `tbats_reg`, `varmax_reg`, `garch_reg`, `markov_switch_reg`, `unobs_comp_reg`, `neural_forecast_reg`, hybrid boosts (`ets_boost`, `stl_boost`, `gam_boost`, `lm_boost`, `lm_gam`, `hybrid_model`), causal learners, `panel_reg`, `manual_reg`, `bayesian_ridge`, `huber_reg`, `robust_reg`, `quantile_reg`.

### 2.3 agua

Source: <https://agua.tidymodels.org/reference/index.html>

`h2o_train_rf`, `h2o_train_xgboost`, `h2o_train_gbm`, `h2o_train_glm`, `h2o_train_nb`, `h2o_train_mlp`, `h2o_train_rule`, `h2o_train_auto`, and H2O AutoML: **missing**. No H2O engine is registered on any spec.

### 2.4 recipes

Source: <https://recipes.tidymodels.org/reference/index.html>

**Present** (Python name matches, or the job matches): impute bag, knn, linear, mean, median, mode, roll, unknown; Box-Cox, bs, harmonic, inverse, log, mutate, ns, poly, sqrt, Yeo-Johnson; discretize, cut; dummy, indicate_na, integer, novel, other, percentile, unknown; date, holiday; interact; center, normalize, range, scale; ica, kpca, pca, pls, ratio; `step_select_corr` for `step_corr`; filter_missing, lincomb, nzv, rm, zv; lag, naomit.

**Partial:**

- `step_corr` — Python name is `step_select_corr`. Dashboard alias `step_corr` dispatches to it.
- `step_window` — no single step. `step_rolling`, `step_expanding`, `step_ewm` cover the usual jobs.
- `step_kpca` — one step, not separate `kpca_poly` / `kpca_rbf`.
- `juice` — implemented; R marks it superseded.

**Missing from base recipes** (Python may still have a cousin; the R name is absent):

- Impute: `step_impute_lower`
- Transforms: `step_hyperbolic`, `step_invlogit`, `step_logit`, `step_relu`, `step_poly_bernstein`, `step_spline_b`, `step_spline_convex`, `step_spline_monotone`, `step_spline_natural`, `step_spline_nonnegative`. Dashboard `step_spline_b` is an alias of `step_bs`, which is B-splines, not the spline-basis family in that list.
- Date: `step_time`
- Encodings: `step_bin2factor`, `step_count`, `step_dummy_extract`, `step_dummy_multi_choice`, `step_factor2string`, `step_num2factor`, `step_ordinalscore`, `step_regex`, `step_relevel`, `step_string2factor`, `step_unorder`
- Multivariate: `step_classdist`, `step_classdist_shrunken`, `step_depth`, `step_geodist`, `step_isomap`, `step_nnmf`, `step_nnmf_sparse`, `step_spatialsign`
- Rows: `step_arrange`, `step_filter`, `step_sample`, `step_shuffle`, `step_slice` (intentionally unimplemented; see 1.3)
- Other: `step_intercept`, `step_profile`, `step_rename`, `step_rename_at`
- Every `check_*` step

Python steps with no base-recipes twin are the bulk of the selection, financial, and panel catalog (Appendix B categories `selection`, `financial`, `filter_supervised`). Those are extensions.

### 2.5 embed

Source: <https://embed.tidymodels.org/reference/index.html>

| R | Status | Python |
|---|---|---|
| `step_woe` | Present | `step_woe` |
| `step_lencode_bayes`, `step_lencode_glm`, `step_lencode_mixed` | Partial | `step_target_encode` is target/likelihood encoding, not those three estimators |
| `step_discretize_cart` | Partial | `step_dt_discretiser` exists. Algorithm match **unverified** |
| `step_embed` | Missing | |
| `step_feature_hash` | Missing | Deprecated upstream; still absent |
| `step_collapse_cart`, `step_collapse_stringdist` | Missing | |
| `step_discretize_xgb` | Missing | |
| `step_pca_sparse`, `step_pca_sparse_bayes`, `step_pca_truncated` | Missing | `step_scaled_pca` is a different PCA |
| `step_umap` | Missing | |

### 2.6 textrecipes

Source: <https://textrecipes.tidymodels.org/reference/index.html>

**Missing** as a group: tokenize / untokenize, lemma, ngram, pos_filter, stem, stopwords, tokenfilter, tokenmerge, lda, texthash, tf, tfidf, word embeddings, dummy hash, sequence one-hot, textfeature, text normalization, clean levels, clean names. No token role selector.

### 2.7 themis

Source: <https://themis.tidymodels.org/reference/index.html>

**Missing** as a group: upsample, downsample, SMOTE and its variants (bsmote, svmsmote, kmeans_smote, smotenc, smoten), ADASYN, ROSE, nearmiss, tomek, cnn, oss, enn, ncl, instance hardness, cluster centroids, smogn. The row-alignment policy that disabled `step_sample` (section 1.3) applies directly to these: they change the training row count.

### 2.8 timetk recipe steps

Source: <https://business-science.github.io/timetk/reference/index.html>

| R | Status | Python |
|---|---|---|
| `step_timeseries_signature` | Present | same name. No `.step_timeseries_signature(` call under `tests/` |
| `step_fourier` | Present | |
| `step_diff` | Present | |
| `step_box_cox` / Box-Cox | Partial | `step_boxcox` uses scipy/sklearn. Whether it matches `forecast::BoxCox.lambda` **unverified** |
| `step_holiday_signature` | Partial | `step_holiday` |
| `step_slidify`, `step_slidify_augment` | Partial | `step_rolling`, `step_expanding`, `step_ewm` |
| `step_ts_impute`, `recipes::step_rollimpute` | Partial | `step_impute_roll`, `step_impute_locf` |
| `step_ts_clean` | Partial | `step_hampel` and `step_clean_anomalies` (both are `Recipe` methods; algorithm match to timetk’s cleaner **unverified**) |
| `step_smooth` | Missing | no loess smoother step |
| `step_log_interval` | Missing | |
| `step_ts_pad` | Missing | `step_ragged_edge` may overlap; behavior match **unverified** |
| `tk_augment_lags` | Present as recipes `step_lag` | |

## 3. Per-item quality gaps

### Tests

Every factory name appears somewhere under `tests/` or `react-dashboard/tests/` (catalog and e2e files inflate that). Factories with **no test file whose name contains the factory**:

| Factory | Where the behavior actually lives |
|---|---|
| `markov_switch_reg`, `unobs_comp_reg` | `tests/test_parsnip/test_markov_uc.py` |
| `recursive_reg` | `tests/test_parsnip/test_recursive.py` |
| `rlearner_reg`, `slearner_reg`, `tlearner_reg`, `xlearner_reg` | `tests/test_causal/test_meta_learners.py`, `test_meta_learner_workflow.py` |
| `poisson_bayes`, `logistic_bayes` | `tests/test_bayes/` (extract-outputs test; a full fit file per model was **not** enumerated) |
| `causal_forest` | `tests/test_regression/test_review_2026_04_17.py` (`test_m_t6_causal_forest_outputs_have_date_and_no_pred_column`) and `tests/test_causal/test_effects.py`. A dedicated fit test file was not found |

`survival_reg` has `tests/test_parsnip/test_survival_reg.py`. `garch_reg` has `tests/test_parsnip/test_garch_reg.py`.

The 14 steps with no call site are listed in section 1.2. `step_select_knockoff` and `step_select_purged_background_shap` are supervised selectors with no direct test call found.

### Intervals and class probabilities

Engines whose source contains `.pred_lower` are the usual raw-path forecasters (ARIMA family, ETS, Prophet, theta/CES/TBATS/Croston, dynamic_reg, neural prophet, adam, stl, garch, hybrids that inherit a TS interval) plus `boost_tree` xgboost and lightgbm quantile objectives. CatBoost boost_tree does **not** set `.pred_lower` in the scan.

Engines with **no** `.pred_lower` string (35 factories): `bag_tree`, `bayesian_ridge`, `causal_forest`, `decision_tree`, `discrim_linear`, `discrim_quad`, `extra_trees`, `glm`, `huber_reg`, `hybrid_model`, `lm_boost`, `logistic_bayes`, `manual_reg`, `mars`, `mlp`, `naive_bayes`, `naive_reg`, `nearest_neighbor`, `null_model`, `pls`, `prophet_boost`, `quantile_reg`, `rand_forest`, `rlearner_reg`, `robust_reg`, `rule_fit`, `slearner_reg`, `survival_reg`, `svm_linear`, `svm_poly`, `svm_rbf`, `tlearner_reg`, `varmax_reg`, `window_reg`, `xlearner_reg`.

Caveats:

- `varmax_reg` mentions `conf_int` in the engine and does not use the `.pred_lower` column name. Interval columns may exist under another name (**unverified**).
- `robust_reg` confidence intervals in the coefficient table are coefficient CIs.
- `quantile_reg` predicts one quantile. A multi-quantile interval API was not confirmed.
- `survival_reg` `predict_raw` supports types numeric / risk / quantile (lifelines expectation, partial hazard, percentile) in `py_parsnip/engines/lifelines_survival.py` around lines 222–267. That is not a `.pred_lower`/`.pred_upper` interval.
- Classifiers that should return probabilities already do on the sklearn branches that exist (`predict_proba` on trees, `svm_poly`, discrim, naive bayes, rule_fit). The five regression-only “both” models have nowhere to attach `predict_proba`.
- `logistic_bayes` is classification; intervals are the wrong tool. Class/prob output is the pymc engine’s job (**column names unverified** in this pass).

### tune()

See the headline. Recipe steps: no markers. MCP defaults: five models. Dashboard `tunable: true` flags exist on many TS params (Prophet scales, ARIMA orders, tree knobs). Those flags are a UI concern; they do not register `TuneParameter` by themselves. Whether the executor turns `tunable` into `tune()` calls is **unverified** beyond the coercion module.

### tidy()

Absent on engines and on steps. `extract_outputs()` is the coefficient path for models. Recipe steps have no broom-style term table.

### Windows and Python 3.9

`.github/workflows/test.yml` lines 33–45: the main job is ubuntu/macos/windows × Python 3.9–3.12, excluding macOS 3.9 and 3.11, and excluding Windows 3.9 and 3.11. Python 3.9 runs on Ubuntu only. The main pytest command ignores `tests/test_mlflow`, `tests/test_bayes`, `tests/test_mcp`, `tests/test_interpret`, and `tests/test_notebooks` (line 68). Jobs `test-bayes`, `test-mcp`, `test-mlflow`, `test-optional`, and the wheel/lint jobs that were read are `ubuntu-latest` + Python 3.10 (lines 88–103 and the following job headers).

No per-model `skipif` on `sys.platform` or `win32` showed up under `tests/**/conftest.py`. The gap is the matrix, not a scatter of skips. Optional, Bayesian, MCP, and interpret models are not exercised on Windows or on 3.9. Whether they fail there is **unverified**. `adam_reg` documents a `smooth` requirement of Python ≥ 3.11, so a 3.9 job would skip or fail that engine by design.

### Docs and dashboard

Name mentions exist for every model and every step that the string search hit (`n_doc_files` > 0 in the inventory). Worked examples in `textbook/textbook/notebooks/` and `docs/user_guide/` were **not** audited per item.

Dashboard exposure gaps are the five models in section 1.3, the six library steps missing from `recipeSteps.ts`, and the backend route’s 52-step lag.

## 4. Python ecosystem gaps

Searches were for wrappers a user would expect, not for every class name that appears inside a recipe selector.

### scikit-learn

Wrapped today, in some form: linear models (via `linear_reg`), trees, forests, extra trees, gradient boosting through xgboost/lightgbm/catboost rather than `GradientBoostingRegressor`, SVR/SVC-poly, MLPRegressor, KNN regressor, PLS, PCA-family steps, GaussianNB, discriminant analysis.

Not wrapped as a spec or engine (a repo search found `LogisticRegression` only inside recipe selection and `py_causal`, and `GaussianProcessRegressor` only inside `py_tune/bayes.py`):

- `LogisticRegression` / `LogisticRegressionCV` — the `logistic_reg` hole
- `SGDClassifier` / `SGDRegressor`
- `HistGradientBoostingRegressor` / `Classifier`
- `GradientBoostingRegressor` / `Classifier`, `AdaBoost*`
- `TweedieRegressor`, `PoissonRegressor`, `GammaRegressor` (glm families cover some of this at the statsmodels layer)
- `PassiveAggressive*`, `Perceptron`
- `CalibratedClassifierCV`
- `KernelRidge`, `TheilSenRegressor`, `RANSACRegressor`, `ARDRegression`, `Lars`, `MultiTask*`, `OrthogonalMatchingPursuit`
- `NuSVC` / `NuSVR`, `LinearSVC` as its own spec
- `IsotonicRegression`
- `DummyClassifier` is approximated by `null_model` (**strategy parity unverified**)

### statsmodels

Wrapped: OLS/GLM (`linear_reg`, `glm`), ARIMA/SARIMAX, ETS, VARMAX, STL pieces, Markov switching, unobserved components, panel regression.

Not wrapped as specs: `Logit` / `Probit` / `MNLogit` / `OrderedModel`; `ZeroInflated*` and hurdle (R `poisson_reg` engines); `NegativeBinomial` as its own spec (glm family exists); `WLS` / `GLS` / `GEE`; `MixedLM` beyond what `panel_reg` already does (**overlap unverified**); `QuantReg` (sklearn `quantile_reg` exists); `VECM`; `DynamicFactor`; `AutoReg` / `ARDL`; `PHReg` (Cox is lifelines via `survival_reg`).

### skforecast

`recursive_reg` constructs `ForecasterRecursive` only. Upstream 0.20 documents `ForecasterDirect`, `ForecasterRecursiveMultiSeries`, and `ForecasterDirectMultiVariate` (skforecast docs; **exact class paths unverified** against the installed version). None of those names appear under `py_parsnip/engines/`. The engine already branches on `estimator` vs `regressor` because 0.18 (last release that installs on Python 3.9) and later releases disagree (`skforecast_recursive.py` lines 17–34).

### lightgbm, xgboost, catboost

Regression boosters are wrapped, including quantile objectives on xgboost (`reg:quantileerror`) and lightgbm. Absent relative to what those libraries advertise:

- classification and ranking objectives
- survival objectives (XGBoost AFT, LightGBM survival)
- monotone constraints
- native categorical handling called out as a parsnip arg
- DART booster as a selectable option
- CatBoost quantile / interval (no `.pred_lower` on that engine)

### prophet

Factory and engine support `growth` including logistic, and `cap` / `floor` applied to the frame. The dashboard exposes logistic growth and does not expose cap or floor, so that combination cannot be fit from the UI. Holidays, country calendars, extra regressors beyond the formula, and cross-validation helpers: **unverified** (not fully read in `prophet_engine.py`).

### sktime and neuralforecast

No general sktime reducer, classifier, transformer, or hierarchical forecaster. `naive_reg.py` mentions `NaiveForecaster` in a comment. `neural_forecast_reg` is N-HiTS only (one architecture). statsforecast covers auto-ARIMA, theta, auto-theta, auto-CES, TBATS, and Croston inside the existing specs.

### Other

H2O/agua, TabPFN, TabICL, Chronos, SAINT, BART, cubist, C5.0, nnetar: missing, matching section 2.

## 5. Ranked gaps

Impact and effort are integers 1–5. Ratio is impact/effort. Ties break toward higher impact, then lower risk.

| Rank | Gap | I | E | Risk | I/E | Size | Paths |
|---|---|---|---|---|---|---|---|
| 1 | Dashboard `prophet_reg` offers `growth=logistic` and omits `cap`/`floor` | 4 | 1 | 2 | 4.0 | S | `react-dashboard/frontend/src/data/modelDefinitions.ts` ~470; `py_parsnip/engines/prophet_engine.py` 112–120; backend `models.py` prophet entry |
| 2 | Five fitted models absent from dashboard, backend definitions, and `MODEL_FACTORIES` | 4 | 2 | 2 | 2.0 | S | `garch_reg.py`, `markov_switch_reg.py`, `neural_forecast_reg.py`, `survival_reg.py`, `unobs_comp_reg.py`; `workflow_executor.py` `MODEL_FACTORIES`; `modelDefinitions.ts`; `api/routes/models.py` |
| 3 | `croston_reg` catalog omits `tsb` and `alpha` | 2 | 1 | 1 | 2.0 | S | `modelDefinitions.ts` 676–682; `py_parsnip/models/croston_reg.py` |
| 4 | `dynamic_reg` catalog omits three state-drift priors | 2 | 1 | 1 | 2.0 | S | `modelDefinitions.ts` 428–438; `py_parsnip/models/dynamic_reg.py` |
| 5 | `logistic_reg` missing; binomial GLM stays a regression | 5 | 3 | 2 | 1.67 | M | new `py_parsnip/models/logistic_reg.py` + sklearn engine; `py_parsnip/engines/statsmodels_glm.py`; `model_spec.py` `set_mode` |
| 6 | Dashboard `mode: 'both'` on boost_tree, svm_rbf, svm_linear, mlp, nearest_neighbor with regression-only engines | 5 | 3 | 3 | 1.67 | M | `py_parsnip/engines/xgboost_boost_tree.py`, lightgbm and catboost twins, `sklearn_svm_rbf.py`, svm_linear engine, mlp engine, knn engine; `modelDefinitions.ts` |
| 7 | Backend `STEP_DEFINITIONS` lags the library by 52 steps and still lists removed phantoms | 3 | 2 | 2 | 1.5 | S | `react-dashboard/backend/api/routes/recipes.py` |
| 8 | sklearn `HistGradientBoosting*` not wrapped | 3 | 2 | 2 | 1.5 | S | new engine under `py_parsnip/engines/`, or a `boost_tree` engine id |
| 9 | No `proportional_hazards()` ; Cox is only `survival_reg(dist="cox")`; no `.pred_lower` | 3 | 2 | 2 | 1.5 | S | `py_parsnip/models/survival_reg.py`; `py_parsnip/engines/lifelines_survival.py` |
| 10 | Six library steps absent from the frontend catalog (`step_eix` called a phantom in the header) | 2 | 1 | 1 | 2.0 | S | `recipeSteps.ts` header; `py_recipes/recipe.py` methods `step_degree_days`, `step_eix`, `step_inverse_log`, `step_ragged_edge`, `step_temporal_resample` |
| 11 | skforecast direct multi-step forecaster | 4 | 3 | 3 | 1.33 | M | `py_parsnip/engines/skforecast_recursive.py` (pattern); new engine |
| 12 | skforecast multi-series recursive forecaster | 4 | 3 | 3 | 1.33 | M | same |
| 13 | `survival_reg` not on the dashboard; censored mode does not exist | 4 | 3 | 3 | 1.33 | M | `model_spec.py` 220–286; `survival_reg.py` 89; dashboard files in row 2 |
| 14 | 14 steps with no call-site test | 3 | 2 | 1 | 1.5 | S | `tests/test_recipes/`; steps listed in §1.2 |
| 15 | Main CI never runs bayes/MCP/interpret/mlflow on Windows or Python 3.9 | 3 | 2 | 2 | 1.5 | S | `.github/workflows/test.yml` 33–68 and the 3.10 ubuntu optional jobs |
| 16 | `nnetar_reg` | 3 | 3 | 2 | 1.0 | M | new model + engine |
| 17 | Recipe steps cannot be discovered by `tune()` | 3 | 3 | 2 | 1.0 | M | `py_tune/tune.py` `_discover_tunables_from_workflow`; step classes |
| 18 | `tidy()` missing for fits and steps | 4 | 4 | 2 | 1.0 | L | `extract_outputs` in `model_spec.py`; every `Prepared*` step |
| 19 | Prediction intervals on trees, SVM, GLM, prophet_boost | 3 | 3 | 3 | 1.0 | M | engines listed in §3 |
| 20 | themis-style resampling steps | 3 | 3 | 4 | 1.0 | M | conflicts with the row-alignment note in `recipeSteps.ts` 3082–3088 |
| 21 | `mars` / `pls` classification modes | 2 | 3 | 2 | 0.67 | M | `pyearth` engine; sklearn PLS engine |
| 22 | Zero-inflated / hurdle count models | 2 | 3 | 2 | 0.67 | M | new engine next to `statsmodels_glm.py` |
| 23 | VECM / dynamic factor | 2 | 3 | 2 | 0.67 | M | new statsmodels engines |
| 24 | embed `step_umap` / `step_lencode_*` / sparse PCA | 2 | 3 | 2 | 0.67 | M | `py_recipes/steps/` |
| 25 | Tabular foundation models (TabPFN, Chronos, SAINT, …) | 3 | 4 | 3 | 0.75 | L | new specs; heavy optional deps |
| 26 | `temporal_hierarchy` | 2 | 4 | 3 | 0.5 | L | new modeltime port |
| 27 | textrecipes | 2 | 5 | 3 | 0.4 | L | new package surface |
| 28 | agua / H2O engines | 2 | 5 | 4 | 0.4 | L | new optional extra |
| 29 | General sktime wrapper | 2 | 5 | 3 | 0.4 | L | new engine layer |
| 30 | Direct `exp_smoothing(trend="none")` raises; dashboard path already coerces | 2 | 1 | 1 | 2.0 | S | `exp_smoothing.py` 107–112. Library footgun only |

Row 30 ranks high on ratio and low on user impact relative to row 1, because the UI path is already guarded. It stays on the list so the factory error is not mistaken for a dashboard crash.

## 6. Top 10 recommended additions

Ordered by the ratio above, skipping pure test/CI rows and the already-guarded `"none"` footgun. Sizes are S (catalog or one engine branch), M (new spec or a family of engine branches), L (new subsystem).

1. **S — Prophet cap and floor on the dashboard.** Logistic growth is already a select option and the engine already writes `cap`/`floor` onto the frame. Add the two numeric params next to `growth` in `modelDefinitions.ts` and the backend model definition. Without them, logistic fits from the UI have no capacity column.
2. **S — Expose the five hidden models.** Register `garch_reg`, `markov_switch_reg`, `neural_forecast_reg`, `survival_reg`, and `unobs_comp_reg` in `modelDefinitions.ts`, `MODEL_DEFINITIONS`, and `MODEL_FACTORIES`. Survival should ship with a visible note that mode is regression and that quantile predictions are `type="quantile"`, until a censored mode exists.
3. **S — Finish two small catalogs.** Croston: add `tsb` and `alpha`. Dynamic regression: add `prior_level_drift`, `prior_trend_drift`, `prior_seasonal_drift`. Same files as the other catalog edits.
4. **M — `logistic_reg`.** sklearn `LogisticRegression` engine, `set_mode` already allows classification, `predict` types `class` and `prob`. Point `glm(family="binomial")` at the same prediction contract or document it as a regression GLM on a probability scale. This is the largest parsnip hole a classification user hits first.
5. **M — Make `mode: 'both'` true.** Classification branches for `boost_tree` (xgboost, lightgbm, catboost), `svm_rbf`, `svm_linear`, `mlp`, and `nearest_neighbor`, including `predict_proba`. The dashboard already offers the mode. CatBoost’s dropped args in `engine_capabilities.py` need a classification counterpart.
6. **M — `ForecasterDirect`.** Second skforecast engine beside `skforecast_recursive.py`, reusing the estimator/regressor version split. Direct multi-step is the forecast users ask for when recursion drifts.
7. **M — `ForecasterRecursiveMultiSeries`.** Panel forecasts today go through `fit_nested` (one model per group). A global multi-series forecaster is the other skforecast shape, and it does not replace nested workflows.
8. **M — Survival intervals and a Cox entry point.** Either a thin `proportional_hazards()` that builds `survival_reg(dist="cox")`, or a documented alias, plus `.pred_lower` / `.pred_upper` from the lifelines percentile path that already exists. Dashboard exposure is item 2; this item is the prediction contract.
9. **M — `tidy()` for model fits, scoped.** Map `extract_outputs()` coefficients to a broom-like frame (`term`, `estimate`, `std_error`, `statistic`, `p_value`) for linear_reg, glm, and the tree importances. Recipe `tidy()` can follow; doing every step at once is the L version.
10. **S — Sync `api/routes/recipes.py` and add the six frontend-missing steps.** Drop phantom names (`step_select_boruta`, `step_hyperbolic`, `step_bin2factor`, …). Add `step_degree_days`, `step_eix`, `step_inverse_log`, `step_ragged_edge`, `step_temporal_resample`, and either `step_select_corr` or a note that `step_corr` is the alias. Correct the `recipeSteps.ts` header that calls `step_eix` a phantom.

Not in the ten, on purpose: themis (row-count changes fight the alignment policy), textrecipes and H2O (large, and this port’s center is time series), Windows/3.9 matrix expansion (real, and blocked while Actions billing is held).

## Sources

- Parsnip reference index: <https://parsnip.tidymodels.org/reference/index.html>
- modeltime reference index: <https://business-science.github.io/modeltime/reference/index.html>
- agua reference index: <https://agua.tidymodels.org/reference/index.html>
- recipes reference index: <https://recipes.tidymodels.org/reference/index.html>
- embed reference index: <https://embed.tidymodels.org/reference/index.html>
- textrecipes reference index: <https://textrecipes.tidymodels.org/reference/index.html>
- themis reference index: <https://themis.tidymodels.org/reference/index.html>
- timetk reference index: <https://business-science.github.io/timetk/reference/index.html>
- censored reference index (thin page): <https://censored.tidymodels.org/reference/index.html>
- skforecast forecasters: <https://skforecast.org/> (class list cross-checked against search results on 2026-10-15; pin comments in `skforecast_recursive.py`)

Individual parsnip `show_engines()` tibbles were fetched for `linear_reg`, `logistic_reg`, `boost_tree`, `rand_forest`, `poisson_reg`, `mlp`, `decision_tree`, `mars`, `svm_rbf`, `naive_Bayes`, `pls`, `nearest_neighbor`, `survival_reg`, and `proportional_hazards`. Pages where the fetch returned the description and not the full tibble are marked unverified in section 2.1 (`bag_tree`, `gen_additive_mod`, `discrim_*` engine lists, `rule_fit`, `null_model`, `svm_linear`, `svm_poly`).

## Appendix A — Model inventory

Generated from the AST walk. Columns: mode literal; engines as `id (path)`; factory parameter names; names that also sit in `_DEFAULT_PARAM_RANGES`; dashboard mode (`—` means absent); classification branch; `.pred_lower` present; `predict_proba` present.


| Factory | File | Mode | Engines | Params | Auto-tune | Dash | Class | Interval | Proba |
|---|---|---|---|---|---|---|---|---|---|
| `adam_reg` | `py_parsnip/models/adam_reg.py` | regression | `smooth` (raw) | `error`, `trend`, `season`, `distribution`, `orders` | — | regression | no | yes | no |
| `arima_boost` | `py_parsnip/models/arima_boost.py` | regression | `hybrid_auto_arima_xgboost` (raw), `hybrid_arima_xgboost` (raw) | `seasonal_period`, `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry` | `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry` | regression | no | yes | no |
| `arima_reg` | `py_parsnip/models/arima_reg.py` | regression | `auto_arima` (raw), `statsforecast` (raw), `statsmodels` (raw) | `seasonal_period`, `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `with_intercept` | `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma` | regression | no | yes | no |
| `auto_ces` | `py_parsnip/models/auto_ces.py` | regression | `statsforecast` (raw) | `season_length`, `model` | — | regression | no | yes | no |
| `auto_theta` | `py_parsnip/models/auto_theta.py` | regression | `statsforecast` (raw) | `season_length`, `decomposition_type` | — | regression | no | yes | no |
| `bag_tree` | `py_parsnip/models/bag_tree.py` | regression | `sklearn` (standard) | `trees`, `min_n`, `cost_complexity`, `tree_depth` | `trees`, `min_n`, `tree_depth` | both | yes | no | yes |
| `bayesian_ridge` | `py_parsnip/models/bayesian_ridge.py` | regression | `sklearn` (standard) | `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2` | — | regression | no | no | no |
| `boost_tree` | `py_parsnip/models/boost_tree.py` | regression | `lightgbm` (standard), `xgboost` (standard), `catboost` (standard) | `trees`, `tree_depth`, `learn_rate`, `mtry`, `min_n`, `loss_reduction`, `sample_size`, `stop_iter`, `reg_alpha`, `reg_lambda`, `quantile`, `quantiles`, `seed` | `trees`, `tree_depth`, `learn_rate`, `mtry`, `min_n`, `loss_reduction`, `sample_size`, `stop_iter` | both | no | yes | no |
| `causal_forest` | `py_parsnip/models/causal_forest.py` | regression | `econml` (standard) | `n_estimators`, `max_depth`, `min_samples_leaf` | — | regression | no | no | no |
| `croston_reg` | `py_parsnip/models/croston_reg.py` | regression | `statsforecast` (raw) | `method`, `alpha` | — | regression | no | yes | no |
| `decision_tree` | `py_parsnip/models/decision_tree.py` | regression | `sklearn` (standard) | `tree_depth`, `min_n`, `cost_complexity` | `tree_depth`, `min_n` | both | yes | no | yes |
| `discrim_linear` | `py_parsnip/models/discrim_linear.py` | classification | `sklearn` (standard) | `penalty`, `regularization_method` | `penalty` | classification | yes | no | yes |
| `discrim_quad` | `py_parsnip/models/discrim_quad.py` | classification | `sklearn` (standard) | `regularization` | — | classification | yes | no | yes |
| `dynamic_reg` | `py_parsnip/models/dynamic_reg.py` | regression | `pymc` (raw) | `prior_coef_drift`, `prior_sigma`, `trend`, `damped_trend`, `seasonal`, `seasonal_period`, `prior_level_drift`, `prior_trend_drift`, `prior_seasonal_drift` | — | regression | no | yes | no |
| `ets_boost` | `py_parsnip/models/ets_boost.py` | regression | `hybrid_ets_xgboost` (raw) | `error`, `trend`, `seasonal`, `seasonal_period`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | regression | no | yes | no |
| `exp_smoothing` | `py_parsnip/models/exp_smoothing.py` | regression | `statsmodels` (raw) | `seasonal_period`, `error`, `trend`, `season`, `damping` | — | regression | no | yes | no |
| `extra_trees` | `py_parsnip/models/extra_trees.py` | regression | `sklearn` (standard) | `trees`, `min_n`, `mtry` | `trees`, `min_n`, `mtry` | both | yes | no | yes |
| `gam_boost` | `py_parsnip/models/gam_boost.py` | regression | `hybrid_gam_xgboost` (standard) | `select_features`, `n_splines`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | regression | no | yes | no |
| `garch_reg` | `py_parsnip/models/garch_reg.py` | regression | `arch` (raw) | `p`, `q`, `o`, `mean`, `ar_lags`, `distribution`, `return_type` | — | — | no | yes | no |
| `gen_additive_mod` | `py_parsnip/models/gen_additive_mod.py` | regression | `pygam` (standard) | `select_features`, `adjust_deg_free` | — | regression | no | yes | no |
| `glm` | `py_parsnip/models/glm.py` | regression | `statsmodels` (standard) | `family`, `link` | — | regression | no | no | no |
| `huber_reg` | `py_parsnip/models/huber_reg.py` | regression | `sklearn` (standard) | `epsilon`, `penalty` | `penalty` | regression | no | no | no |
| `hybrid_model` | `py_parsnip/models/hybrid_model.py` | regression | `generic_hybrid` (standard) | `model1`, `model2`, `strategy`, `weight1`, `weight2`, `split_point`, `blend_predictions` | — | regression | no | no | no |
| `linear_reg` | `py_parsnip/models/linear_reg.py` | regression | `statsmodels` (standard), `sklearn` (standard), `pymc` (standard), `pymc_hierarchical` (standard) | `penalty`, `mixture`, `intercept` | `penalty`, `mixture` | regression | no | yes | no |
| `lm_boost` | `py_parsnip/models/lm_boost.py` | regression | `hybrid_lm_xgboost` (standard), `hybrid_lm_lightgbm` (standard), `hybrid_lm_catboost` (standard) | `penalty`, `mixture`, `intercept`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | `penalty`, `mixture`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | regression | no | no | no |
| `lm_gam` | `py_parsnip/models/lm_gam.py` | regression | `hybrid_lm_gam` (standard) | `penalty`, `mixture`, `intercept`, `n_splines`, `select_splines` | `penalty`, `mixture` | regression | no | yes | no |
| `logistic_bayes` | `py_parsnip/models/logistic_bayes.py` | classification | `pymc` (standard) | `prior_intercept`, `prior_coefs`, `draws`, `tune`, `chains`, `target_accept`, `random_seed`, `progressbar` | — | classification | no | no | no |
| `manual_reg` | `py_parsnip/models/manual_reg.py` | regression | `parsnip` (standard) | `coefficients`, `intercept` | — | regression | no | no | no |
| `markov_switch_reg` | `py_parsnip/models/markov_switch_reg.py` | regression | `statsmodels` (raw) | `k_regimes`, `order`, `switching_variance`, `switching_exog`, `search_reps` | — | — | no | yes | no |
| `mars` | `py_parsnip/models/mars.py` | regression | `pyearth` (standard) | `num_terms`, `prod_degree`, `prune_method` | — | regression | no | no | no |
| `mlp` | `py_parsnip/models/mlp.py` | regression | `sklearn` (standard) | `hidden_units`, `penalty`, `epochs`, `learn_rate`, `activation`, `early_stopping`, `validation_fraction`, `n_iter_no_change` | `hidden_units`, `penalty`, `epochs`, `learn_rate` | both | no | no | no |
| `naive_bayes` | `py_parsnip/models/naive_bayes.py` | classification | `sklearn` (standard) | `smoothness` | — | classification | yes | no | yes |
| `naive_reg` | `py_parsnip/models/naive_reg.py` | regression | `parsnip` (standard) | `strategy`, `seasonal_period`, `window_size` | — | regression | no | no | no |
| `nearest_neighbor` | `py_parsnip/models/nearest_neighbor.py` | regression | `sklearn` (standard) | `neighbors`, `weight_func`, `dist_power` | `neighbors` | both | no | no | no |
| `neural_forecast_reg` | `py_parsnip/models/neural_forecast_reg.py` | regression | `nhits` (raw) | `horizon`, `input_size`, `max_steps`, `learn_rate`, `n_pool_kernel_size`, `n_freq_downsample`, `scaler_type`, `levels`, `random_seed` | `learn_rate` | — | no | yes | no |
| `neural_prophet_reg` | `py_parsnip/models/neural_prophet_reg.py` | regression | `neuralprophet` (raw) | `growth`, `n_changepoints`, `changepoints_range`, `trend_reg`, `yearly_seasonality`, `weekly_seasonality`, `daily_seasonality`, `seasonality_mode`, `seasonality_reg`, `n_lags`, `ar_reg`, `num_hidden_layers`, `d_hidden`, `epochs`, `learning_rate`, `batch_size`, `loss_func`, `quantiles`, `device`, `random_seed` | `epochs` | regression | no | yes | no |
| `null_model` | `py_parsnip/models/null_model.py` | regression | `parsnip` (standard) | `strategy` | — | both | yes | no | no |
| `panel_reg` | `py_parsnip/models/panel_reg.py` | regression | `statsmodels` (standard) | `random_effects`, `penalty`, `intercept` | `penalty` | regression | no | yes | no |
| `pls` | `py_parsnip/models/pls.py` | regression | `sklearn` (standard) | `num_comp`, `predictor_prop` | — | regression | no | no | no |
| `poisson_bayes` | `py_parsnip/models/poisson_bayes.py` | regression | `pymc` (standard) | `prior_intercept`, `prior_coefs`, `draws`, `tune`, `chains`, `target_accept`, `random_seed`, `progressbar` | — | regression | no | yes | no |
| `poisson_reg` | `py_parsnip/models/poisson_reg.py` | regression | `statsmodels` (standard) | `penalty`, `mixture` | `penalty`, `mixture` | regression | no | yes | no |
| `prophet_boost` | `py_parsnip/models/prophet_boost.py` | regression | `hybrid_prophet_xgboost` (raw) | `growth`, `changepoint_prior_scale`, `seasonality_prior_scale`, `seasonality_mode`, `n_changepoints`, `changepoint_range`, `seasonality_yearly`, `seasonality_weekly`, `seasonality_daily`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry` | `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry` | regression | no | no | no |
| `prophet_reg` | `py_parsnip/models/prophet_reg.py` | regression | `prophet` (raw) | `growth`, `changepoint_prior_scale`, `seasonality_prior_scale`, `seasonality_mode`, `n_changepoints`, `changepoint_range`, `seasonality_yearly`, `seasonality_weekly`, `seasonality_daily`, `cap`, `floor` | — | regression | no | yes | no |
| `quantile_reg` | `py_parsnip/models/quantile_reg.py` | regression | `sklearn` (standard) | `quantile`, `penalty` | `penalty` | regression | no | no | no |
| `rand_forest` | `py_parsnip/models/rand_forest.py` | regression | `sklearn` (standard) | `mtry`, `trees`, `min_n` | `mtry`, `trees`, `min_n` | both | yes | no | yes |
| `recursive_reg` | `py_parsnip/models/recursive_reg.py` | regression | `skforecast` (raw) | `base_model`, `lags`, `differentiation` | — | regression | no | yes | no |
| `rlearner_reg` | `py_parsnip/models/rlearner_reg.py` | regression | `py_causal` (standard) | `base_model`, `n_folds`, `propensity_clip` | — | regression | no | no | no |
| `robust_reg` | `py_parsnip/models/robust_reg.py` | regression | `statsmodels` (standard) | `m_estimator` | — | regression | no | no | no |
| `rule_fit` | `py_parsnip/models/rule_fit.py` | unknown | `imodels` (standard) | `max_rules`, `tree_depth`, `penalty`, `tree_generator` | `tree_depth`, `penalty` | both | yes | no | yes |
| `sarimax_reg` | `py_parsnip/models/sarimax_reg.py` | regression | `statsmodels` (raw) | `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `seasonal_period`, `with_intercept` | `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma` | regression | no | yes | no |
| `seasonal_reg` | `py_parsnip/models/seasonal_reg.py` | regression | `statsmodels` (raw) | `seasonal_period_1`, `seasonal_period_2`, `seasonal_period_3` | — | regression | no | yes | no |
| `slearner_reg` | `py_parsnip/models/slearner_reg.py` | regression | `py_causal` (standard) | `base_model` | — | regression | no | no | no |
| `stl_boost` | `py_parsnip/models/stl_boost.py` | regression | `hybrid_stl_xgboost` (raw) | `season_period`, `trend_deg`, `seasonal_deg`, `robust`, `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry`, `stop_iter` | regression | no | yes | no |
| `stl_reg` | `py_parsnip/models/stl_reg.py` | regression | `statsmodels` (raw) | `seasonal_period`, `trend_deg`, `seasonal_deg`, `low_pass_deg`, `robust` | — | regression | no | yes | no |
| `survival_reg` | `py_parsnip/models/survival_reg.py` | regression | `lifelines` (raw) | `dist`, `penalty` | `penalty` | — | no | no | no |
| `svm_linear` | `py_parsnip/models/svm_linear.py` | regression | `sklearn` (standard) | `cost`, `margin` | `cost` | both | no | no | no |
| `svm_poly` | `py_parsnip/models/svm_poly.py` | regression | `sklearn` (standard) | `cost`, `degree`, `scale_factor`, `margin` | `cost`, `degree` | both | yes | no | yes |
| `svm_rbf` | `py_parsnip/models/svm_rbf.py` | regression | `sklearn` (standard) | `cost`, `rbf_sigma`, `margin` | `cost`, `rbf_sigma` | both | no | no | no |
| `tbats_reg` | `py_parsnip/models/tbats_reg.py` | regression | `statsforecast` (raw) | `seasonal_period`, `use_arma_errors`, `use_box_cox`, `use_trend`, `use_damped_trend` | — | regression | no | yes | no |
| `theta_reg` | `py_parsnip/models/theta_reg.py` | regression | `statsforecast` (raw) | `seasonal_period`, `decomposition_type` | — | regression | no | yes | no |
| `tlearner_reg` | `py_parsnip/models/tlearner_reg.py` | regression | `py_causal` (standard) | `base_model` | — | regression | no | no | no |
| `unobs_comp_reg` | `py_parsnip/models/unobs_comp_reg.py` | regression | `statsmodels` (raw) | `level`, `seasonal_period`, `stochastic_seasonal`, `autoregressive` | — | — | no | yes | no |
| `varmax_reg` | `py_parsnip/models/varmax_reg.py` | regression | `statsmodels` (raw) | `non_seasonal_ar`, `non_seasonal_ma`, `trend` | `non_seasonal_ar`, `non_seasonal_ma` | regression | no | no | no |
| `window_reg` | `py_parsnip/models/window_reg.py` | regression | `parsnip` (raw) | `window_size`, `method`, `weights`, `min_periods` | — | regression | no | no | no |
| `xlearner_reg` | `py_parsnip/models/xlearner_reg.py` | regression | `py_causal` (standard) | `base_model` | — | regression | no | no | no |


## Appendix B — Recipe step inventory

Generated from the AST walk plus the call-site scan. `prep` is on the spec class. `bake` is the count of linked prepared classes that define `bake`. `tidy` is always no. `FE` / `BE` are the frontend catalog and `STEP_DEFINITIONS`. `calls` is the number of test files containing `.step_x(`. `file` is the number of test files whose name contains the step. Knobs omit `skip` and `id`. None of the knobs are `TuneParameter`s.


| Step | MCP category | Knobs | prep | bake classes | tidy | FE | BE | call files | name files |
|---|---|---|---|---|---|---|---|---|---|
| `step_best_lag` | ensemble_selection | `outcome`, `max_lag`, `test`, `alpha`, `add_const` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_best_normalize` | normalization | `cv_folds`, `cv_type`, `normality_test`, `transforms`, `standardize` | yes | 1 | no | yes | no | 1 | 0 |
| `step_boruta` | selection | `outcome`, `max_iter`, `random_state`, `perc`, `alpha`, `n_estimators` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_boxcox` | normalization | `lambdas`, `limits`, `inplace`, `suffix` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_breakpoint_dummies` | timeseries | `n_breakpoints`, `method`, `cost_model`, `min_segment_size`, `penalty`, `encoding`, `drop_original` | yes | 1 | no | yes | no | 2 | 0 |
| `step_bs` | feature_engineering | `column`, `degree`, `df`, `knots` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_center` | normalization | — | yes | 1 | no | yes | yes | 3 | 0 |
| `step_clean_anomalies` | row_ops | `date_column`, `value_columns`, `period`, `trend`, `method`, `decomp`, `clean`, `iqr_alpha` (+2) | yes | 1 | no | yes | yes | 3 | 0 |
| `step_cumcount_sign` | timeseries | `zero_handling`, `nan_handling`, `start_at`, `group_by`, `suffix`, `keep_original` | yes | 1 | no | yes | no | 2 | 0 |
| `step_cut` | discretization | `breaks`, `labels`, `include_lowest` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_cyclic_encode` | encoding | `column`, `features`, `include_original`, `keep_original_date` | yes | 1 | no | yes | no | 2 | 0 |
| `step_date` | timeseries | `column`, `features`, `keep_original_date` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_degree_days` | timeseries | `temperature_column`, `kind`, `base`, `base_grid`, `outcome`, `alpha`, `suffix` | yes | 1 | no | no | no | 1 | 1 |
| `step_deseasonalize` | timeseries | `period`, `model`, `method`, `extrapolate_trend` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_detect_regime` | timeseries | `model`, `n_bkps`, `penalty`, `min_size`, `prefix`, `date_column` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_detrend` | timeseries | `method`, `breakpoints` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_diff` | timeseries | `lag`, `differences`, `lags`, `periods` | yes | 1 | no | yes | yes | 4 | 0 |
| `step_discretize` | discretization | `num_breaks`, `method`, `labels` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_dt_discretiser` | discretization | `outcome`, `cv`, `scoring`, `regression`, `random_state` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_dt_features` | feature_engineering | `outcome`, `features_to_combine`, `cv`, `scoring`, `regression`, `random_state` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_dt_pred_features` | feature_engineering | `outcome`, `variables_per_tree`, `max_depth`, `min_samples_leaf`, `task`, `n_trees`, `random_state`, `drop_original` | yes | 1 | no | yes | no | 1 | 0 |
| `step_dummy` | encoding | `one_hot` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_eix` | feature_engineering | `tree_model`, `outcome`, `option`, `top_n`, `min_gain`, `create_interactions`, `keep_original_cols` | yes | 1 | no | no | yes | 1 | 0 |
| `step_ewm` | timeseries | `span`, `statistics`, `prefix`, `stats` | yes | 1 | no | yes | yes | 3 | 1 |
| `step_expanding` | timeseries | `statistics`, `prefix`, `min_periods`, `exclude_current`, `stats`, `closed` | yes | 1 | no | yes | yes | 3 | 1 |
| `step_filter_anova` | filter_supervised | `outcome`, `threshold`, `top_n`, `top_p`, `use_pvalue` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_filter_chisq` | filter_supervised | `outcome`, `threshold`, `top_n`, `top_p`, `method`, `use_pvalue` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_filter_missing` | filtering | `threshold` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_filter_mutual_info` | filter_supervised | `outcome`, `threshold`, `top_n`, `top_p`, `n_neighbors` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_filter_rf_importance` | filter_supervised | `outcome`, `threshold`, `top_n`, `top_p`, `trees`, `mtry`, `min_n` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_filter_roc_auc` | filter_supervised | `outcome`, `threshold`, `top_n`, `top_p`, `multiclass_strategy` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_fourier` | timeseries | `date_column`, `period`, `K`, `prefix` | yes | 1 | no | yes | yes | 2 | 1 |
| `step_fpca` | feature_engineering | `n_components`, `smooth`, `n_basis` | yes | 1 | no | yes | no | 1 | 0 |
| `step_fractional_diff` | timeseries | `d`, `auto_d`, `d_range`, `stationarity_test`, `alpha`, `threshold`, `window`, `date_col` (+2) | yes | 1 | no | yes | yes | 0 | 0 |
| `step_h_stat` | feature_engineering | `outcome`, `top_n`, `threshold`, `n_estimators`, `max_depth`, `grid_resolution`, `sample_size`, `random_state` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_hampel` | row_ops | `window`, `n_sigmas`, `strategy`, `center`, `suffix`, `group_by` | yes | 1 | no | yes | no | 1 | 0 |
| `step_harmonic` | timeseries | `column`, `frequency`, `period` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_holiday` | timeseries | `date_column`, `country`, `holidays`, `prefix` | yes | 1 | no | yes | yes | 1 | 1 |
| `step_ica` | feature_engineering | `num_comp`, `algorithm`, `max_iter` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_impute_bag` | imputation | `trees`, `seed_val` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_impute_knn` | imputation | `neighbors`, `weights` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_impute_linear` | imputation | `limit`, `limit_direction` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_impute_locf` | imputation | `direction`, `max_gap`, `group_by` | yes | 1 | no | yes | no | 1 | 0 |
| `step_impute_mean` | imputation | — | yes | 1 | no | yes | yes | 5 | 0 |
| `step_impute_median` | imputation | — | yes | 1 | no | yes | yes | 3 | 0 |
| `step_impute_mice` | imputation | `max_iter`, `random_state`, `estimator` | yes | 1 | no | yes | no | 1 | 0 |
| `step_impute_mode` | imputation | — | yes | 1 | no | yes | yes | 2 | 0 |
| `step_impute_roll` | imputation | `window`, `statistic`, `center` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_indicate_na` | imputation | `prefix` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_integer` | encoding | `zero_based` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_interact` | feature_engineering | `interactions`, `separator` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_inverse` | normalization | `offset`, `inplace`, `suffix` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_inverse_log` | timeseries | `smearing`, `residual_column`, `offset`, `suffix`, `inplace` | yes | 1 | no | no | no | 1 | 0 |
| `step_kpca` | feature_engineering | `num_comp`, `kernel`, `gamma` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_lag` | timeseries | `lags`, `lag`, `periods`, `group_by`, `apply_at_inference` | yes | 1 | no | yes | yes | 12 | 0 |
| `step_lag_auto` | timeseries | `outcome`, `max_lag`, `alpha`, `method`, `min_lags`, `max_lags` | yes | 1 | no | yes | no | 1 | 0 |
| `step_lead` | timeseries | `leads`, `prefix`, `lags`, `periods` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_lincomb` | filtering | `threshold` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_log` | normalization | `base`, `offset`, `signed`, `inplace`, `suffix` | yes | 1 | no | yes | yes | 6 | 0 |
| `step_math_features` | feature_engineering | `functions`, `drop_original`, `prefix`, `missing_values` | yes | 1 | no | yes | no | 1 | 0 |
| `step_mrmr` | selection | `outcome`, `n_features`, `relevance_method`, `redundancy_method`, `scheme`, `ts_mode` | yes | 1 | no | yes | no | 2 | 1 |
| `step_mutate` | feature_engineering | `transformations` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_naomit` | row_ops | `min_rows`, `error_on_empty` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_normalize` | normalization | `method` | yes | 1 | no | yes | yes | 42 | 0 |
| `step_novel` | encoding | `novel_label` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_ns` | feature_engineering | `column`, `df`, `knots` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_nzv` | filtering | `freq_cut`, `unique_cut` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_optimal_bin` | discretization | `outcome`, `max_n_bins`, `min_bin_size`, `monotonic_trend`, `strategy`, `output_type` | yes | 1 | no | yes | no | 1 | 0 |
| `step_oscillators` | financial | `date_col`, `close_col`, `group_col`, `rsi_periods`, `macd`, `macd_fast`, `macd_slow`, `macd_signal` (+6) | yes | 1 | no | yes | yes | 0 | 0 |
| `step_other` | encoding | `threshold`, `other_label` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_outlier` | row_ops | `method`, `strategy`, `factor`, `threshold`, `contamination`, `n_neighbors` | yes | 1 | no | yes | no | 1 | 1 |
| `step_outlier_trimmer` | row_ops | `capping_method`, `tail`, `fold`, `quantiles` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_pca` | feature_engineering | `num_comp`, `threshold` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_pct_change` | timeseries | `periods`, `lag`, `lags` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_percentile` | normalization | `num_breaks`, `as_integer` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_permutation_entropy` | timeseries | `window`, `order`, `normalize`, `date_col`, `group_col`, `prefix` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_pls` | feature_engineering | `outcome`, `num_comp` | yes | 1 | no | yes | yes | 1 | 2 |
| `step_poly` | feature_engineering | `degree`, `include_interactions`, `inplace`, `preserve_sign` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_pvalue` | selection | `outcome`, `threshold`, `model_type`, `fdr_method` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_quantile_encode` | encoding | `outcome`, `quantile`, `smoothing`, `handle_unknown`, `min_samples` | yes | 1 | no | yes | no | 1 | 0 |
| `step_ragged_edge` | timeseries | `date_column`, `rule`, `as_of`, `agg`, `group_by`, `date_col`, `time_column` | yes | 1 | no | no | no | 1 | 1 |
| `step_range` | normalization | `min_val`, `max_val` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_ratio` | feature_engineering | `ratios`, `offset`, `separator` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_relative_features` | feature_engineering | `reference`, `functions`, `drop_original`, `fill_value` | yes | 1 | no | yes | no | 1 | 0 |
| `step_remove_original_predictors` | row_ops | `keep`, `numeric_only` | yes | 1 | no | yes | no | 1 | 1 |
| `step_rfe` | selection | `outcome`, `n_features`, `step`, `estimator` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_risk` | financial | `date_col`, `close_col`, `group_col`, `drawdown`, `hurst`, `hurst_window`, `handle_na` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_rm` | row_ops | — | yes | 1 | no | yes | yes | 3 | 1 |
| `step_rolling` | timeseries | `window`, `stats`, `closed`, `statistics`, `exclude_current`, `group_by`, `apply_at_inference` | yes | 1 | no | yes | yes | 8 | 0 |
| `step_safe` | feature_engineering | `surrogate_model`, `outcome`, `penalty`, `pelt_model`, `no_changepoint_strategy`, `feature_type`, `keep_original_cols`, `top_n` (+1) | yes | 1 | no | yes | yes | 2 | 0 |
| `step_safe_v2` | feature_engineering | `surrogate_model`, `outcome`, `penalty`, `top_n`, `max_thresholds`, `keep_original_cols`, `grid_resolution`, `feature_type` (+2) | yes | 1 | no | yes | yes | 2 | 0 |
| `step_scale` | normalization | — | yes | 1 | no | yes | yes | 2 | 0 |
| `step_scaled_pca` | feature_engineering | `outcome`, `n_components`, `scale_method` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select` | row_ops | — | yes | 1 | no | yes | yes | 1 | 15 |
| `step_select_aggregator` | selection | `outcome`, `steps`, `aggregation`, `min_votes`, `weights`, `weighted_threshold`, `top_n` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_autocorr_filter` | selection | `outcome`, `p`, `threshold`, `max_lag_ccf`, `random_state` | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_block_permutation` | selection | `outcome`, `feature_groups`, `block_size`, `n_repeats`, `threshold`, `n_features_to_select`, `fdr_method`, `alpha` (+4) | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_causal_impact` | selection | `outcome`, `intervention_index`, `top_n`, `prior_level_sd`, `n_samples` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_ccm` | selection | `outcome`, `embedding_dim`, `tau`, `lib_sizes`, `top_n`, `n_neighbors` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_ci_tests` | selection | `outcome`, `tests`, `alpha`, `top_n`, `conditioning_set_size` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_cointegration` | selection | `outcome`, `alpha`, `max_lag` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_consensus_boruta` | selection | `outcome`, `n_runs`, `consensus_threshold`, `max_iter`, `perc`, `alpha`, `sample_fraction`, `random_state` (+1) | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_corr` | filtering | `outcome`, `threshold`, `method`, `corr_method`, `drop_policy` | yes | 1 | no | no | yes | 2 | 1 |
| `step_select_corr_cluster` | filtering | `outcome`, `threshold`, `corr_method`, `linkage`, `representative`, `random_state` | yes | 1 | no | yes | yes | 1 | 1 |
| `step_select_domain_constraints` | selection | `must_keep`, `forbidden`, `monotonic_increasing`, `monotonic_decreasing`, `on_violation` | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_dowhy` | selection | `outcome`, `treatment_cols`, `method`, `top_n` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_dynotears` | selection | `outcome`, `max_lag`, `top_n`, `lambda_1`, `lambda_2`, `max_iter` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_elastic_net` | selection | `outcome`, `alpha`, `l1_ratio`, `threshold`, `top_n`, `normalize`, `max_iter` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_ensemble` | selection | `outcome`, `methods`, `aggregation`, `min_votes`, `top_n`, `features_per_method`, `random_state` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_fold_aware_importance` | selection | `outcome`, `method`, `guard`, `n_splits`, `cv_initial`, `cv_assess`, `cv_skip`, `cv_slice_limit` (+6) | yes | 1 | no | yes | no | 2 | 0 |
| `step_select_for_model` | selection | `outcome`, `model_type`, `top_n`, `vif_threshold`, `adf_p_threshold`, `estimator` | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_genetic_algorithm` | selection | `outcome`, `model`, `metric`, `maximize`, `top_n`, `constraints`, `mandatory_features`, `forbidden_features` (+16) | yes | 1 | no | yes | yes | 4 | 0 |
| `step_select_genetic_rl` | selection | `ga_step`, `ga_config`, `rl_policy_class`, `rl_policy_config`, `rl_offline_algorithm`, `rl_offline_train`, `rl_offline_epochs`, `rl_offline_batch_size` (+8) | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_ges` | selection | `outcome`, `score_type`, `top_n`, `max_parents` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_granger` | selection | `outcome`, `max_lag`, `test`, `alpha`, `bidirectional` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_grouped` | selection | `outcome`, `group_col`, `global_step`, `local_step`, `min_global_features`, `min_local_features`, `pool_mode` | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_hsic_lasso` | selection | `outcome`, `n_features`, `B`, `M`, `kernel`, `discrete_x` | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_iv` | selection | `outcome`, `treatment_col`, `instrument_cols`, `top_n`, `min_f_stat` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_knockoff` | selection | `outcome`, `fdr_level`, `ko_type`, `statistic`, `seed` | yes | 1 | no | yes | no | 0 | 1 |
| `step_select_lasso` | selection | `outcome`, `alpha`, `n_alphas`, `cv`, `cv_type`, `cv_initial`, `cv_assess`, `cv_skip` (+5) | yes | 1 | no | yes | yes | 5 | 0 |
| `step_select_lofo` | selection | `outcome`, `threshold`, `top_n`, `top_p`, `estimator`, `cv_folds`, `cv_type`, `cv_gap` (+9) | yes | 1 | no | yes | yes | 3 | 0 |
| `step_select_monotonic` | selection | `outcome`, `threshold`, `direction`, `top_n`, `test_significance`, `alpha` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_pcmci` | selection | `outcome`, `tau_max`, `pc_alpha`, `top_n`, `method`, `algorithm`, `verbosity` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_permutation` | selection | `outcome`, `model`, `threshold`, `top_n`, `top_p`, `n_repeats`, `scoring`, `cv_folds` (+9) | yes | 1 | no | yes | yes | 5 | 0 |
| `step_select_powershap` | selection | `outcome`, `model`, `iterations`, `power_alpha`, `role` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_probe` | selection | `outcome`, `n_probes`, `estimator`, `threshold_percentile`, `random_state` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_psi` | selection | `threshold`, `bins`, `strategy` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_purged_background_shap` | selection | `outcome`, `n_background`, `embargo_rows`, `background_mode`, `rolling_window`, `feature_perturbation`, `threshold`, `n_features_to_select` (+3) | yes | 1 | no | yes | no | 0 | 0 |
| `step_select_regime_aware` | selection | `outcome`, `n_regimes`, `regime_method`, `selection_method`, `top_n_per_regime`, `aggregate`, `min_regime_samples`, `regime_column` (+1) | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_ridge` | selection | `outcome`, `alpha`, `threshold`, `top_n`, `normalize` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_sage` | selection | `outcome`, `estimator`, `loss`, `n_background`, `embargo_rows`, `threshold`, `top_n`, `feature_groups` (+2) | yes | 1 | no | yes | no | 1 | 1 |
| `step_select_screening` | selection | `outcome`, `screening_method`, `screening_top_n`, `screening_top_p`, `refined_method`, `refined_top_n`, `refined_threshold`, `random_state` (+1) | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_seasonal` | selection | `period`, `threshold` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_sgl` | selection | `outcome`, `groups`, `alpha`, `l1_ratio`, `penalization`, `model_type`, `max_iter`, `role` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_shap` | selection | `outcome`, `model`, `threshold`, `top_n`, `top_p`, `cv_folds`, `cv_type`, `cv_gap` (+7) | yes | 1 | no | yes | yes | 3 | 0 |
| `step_select_shaprfecv` | selection | `outcome`, `model`, `step`, `cv`, `cv_initial`, `cv_assess`, `cv_skip`, `cv_slice_limit` (+5) | yes | 1 | no | yes | no | 2 | 0 |
| `step_select_smart_corr` | filtering | `outcome`, `threshold`, `method`, `selection_method` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_stability` | selection | `outcome`, `threshold`, `n_bootstrap`, `sample_fraction`, `estimator`, `n_features_per_bootstrap`, `cv_type`, `block_size` (+2) | yes | 1 | no | yes | yes | 1 | 1 |
| `step_select_stationary` | selection | `alpha`, `max_lag` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_stepwise` | selection | `outcome`, `direction`, `criterion`, `max_steps`, `model_type` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_transfer_entropy` | selection | `outcome`, `k`, `embedding_dim`, `delay`, `top_n`, `significance_level`, `n_permutations` | yes | 1 | no | yes | no | 1 | 0 |
| `step_select_ts_cv` | selection | `outcome`, `cv`, `importance_method`, `threshold`, `n_features_to_select`, `estimator`, `random_state` | yes | 1 | no | yes | yes | 1 | 1 |
| `step_select_ts_stability` | selection | `outcome`, `base_step`, `cv_folds`, `initial`, `assess`, `slice_limit`, `cumulative`, `frequency_threshold` (+1) | yes | 1 | no | yes | no | 2 | 1 |
| `step_select_two_stage` | selection | `first`, `second` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_select_univariate` | selection | `outcome`, `score_func`, `threshold`, `top_n`, `top_p` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_select_variance_threshold` | filtering | `threshold` | yes | 1 | no | yes | yes | 3 | 0 |
| `step_select_varlingam` | selection | `outcome`, `lags`, `top_n`, `prune`, `threshold` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_sir` | feature_engineering | `outcome`, `n_directions`, `n_slices`, `standardize`, `prefix`, `drop_original` | yes | 1 | no | yes | no | 1 | 0 |
| `step_spectral` | timeseries | `fft_coefficients`, `include_phase`, `welch_psd`, `welch_nperseg`, `spectral_entropy`, `dominant_frequencies`, `band_powers` | yes | 1 | no | yes | no | 1 | 0 |
| `step_splitwise` | encoding | `outcome`, `transformation_mode`, `min_support`, `min_improvement`, `criterion`, `feature_type`, `exclude_vars` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_sqrt` | normalization | `inplace`, `suffix` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_stationary` | timeseries | `max_diff`, `test`, `alpha`, `seasonal_diff`, `seasonal_period`, `group_by`, `suffix`, `keep_original` | yes | 1 | no | yes | yes | 4 | 1 |
| `step_target_encode` | encoding | `outcome`, `smooth` | yes | 1 | no | yes | no | 1 | 0 |
| `step_temporal_resample` | timeseries | `date_column`, `rule`, `agg`, `group_by`, `label`, `closed`, `date_col`, `time_column` | yes | 1 | no | no | no | 1 | 1 |
| `step_timeseries_signature` | timeseries | `date_column`, `features`, `prefix` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_trend` | financial | `date_col`, `close_col`, `high_col`, `low_col`, `group_col`, `adx`, `adx_periods`, `handle_na` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_tsfresh` | timeseries | `id_column`, `time_column`, `feature_set`, `select_features`, `outcome`, `fdr_level`, `n_jobs`, `disable_progressbar` | yes | 1 | no | yes | no | 1 | 0 |
| `step_unknown` | encoding | `unknown_label` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_vif` | filtering | `threshold`, `outcome`, `method` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_vip` | selection | `outcome`, `threshold`, `num_comp`, `top_n` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_vmd` | timeseries | `K`, `alpha`, `tau`, `tol`, `max_iter`, `init`, `drop_original`, `prefix` | yes | 1 | no | yes | no | 2 | 0 |
| `step_volatility` | financial | `date_col`, `close_col`, `high_col`, `low_col`, `group_col`, `atr`, `atr_periods`, `bbands` (+3) | yes | 1 | no | yes | yes | 0 | 0 |
| `step_volatility_ewm` | financial | `return_col`, `span`, `use_returns`, `date_col`, `group_col`, `prefix` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_wavelet` | timeseries | `wavelet`, `level`, `features` | yes | 1 | no | yes | no | 1 | 0 |
| `step_weight_time_decay` | timeseries | `date_col`, `decay_rate`, `method`, `base_weight`, `weight_col_name`, `group_col` | yes | 1 | no | yes | yes | 0 | 0 |
| `step_winsorizer` | row_ops | `capping_method`, `tail`, `fold`, `quantiles` | yes | 1 | no | yes | yes | 2 | 0 |
| `step_woe` | encoding | `outcome`, `min_bin_size` | yes | 1 | no | yes | no | 1 | 0 |
| `step_yeojohnson` | normalization | `lambdas`, `limits`, `inplace`, `suffix` | yes | 1 | no | yes | yes | 1 | 0 |
| `step_zv` | filtering | — | yes | 1 | no | yes | yes | 1 | 0 |

