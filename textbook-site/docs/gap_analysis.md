# py-tidymodels Gap Analysis

The live chapter order is the sidebar, recorded in [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md). The rows below are the earlier parity notes. They were not recomputed for that reorder.

# Cross-reference: R tidymodels vs. py-tidymodels

**Date:** 2026-05-04 (updated from 2026-03-04)
**R Reference:** https://www.tmwr.org (Tidy Modeling with R, Kuhn & Silge)
**py-tidymodels Source:** CLAUDE.md + codebase exploration (v1.0.2)

---

## a) Executive Summary

**Overall Parity: ~65%**

py-tidymodels is a comprehensive Python port of the R tidymodels ecosystem with strong coverage of the core modeling workflow. The project covers all 8 primary tidymodels packages plus 11 additional packages (py-bayes, py-interpret, py-backtest, py-mlflow, py-visualize, py-stacks, py-story, py-reconcile, py-causal, py-sensitivity, py-mcp) that go substantially beyond the R ecosystem. As of v1.0.2: 20 packages, 55 models, 66 engines, 140 recipe steps, 468 test files.

**Core parity highlights:**
- **parsnip** (models + engines): ~70% — 55 Python models / 66 engines vs ~28 R parsnip models (py exceeds R in count)
- **recipes** (feature engineering): ~60% — 139 Python steps across 58 step files, but missing some R-standard steps
- **rsample** (resampling): ~70% — all major split/CV methods implemented
- **workflows** (pipelines): ~80% — full workflow interface, extras like fit_nested/fit_global
- **workflowsets** (multi-model): ~75% — comprehensive with additional formula generation utilities
- **tune** (hyperparameter tuning): ~85% — all 8 tune methods implemented
- **yardstick** (metrics): ~60% — regression and classification covered, missing some niche metrics
- **stacks** (ensembling): blend_predictions, fit_members, and predict are implemented
- **dials** (parameter objects): ~20% — no dedicated dials equivalent; parameters set inline
- **broom** (model tidying): ~70% — three-DataFrame pattern covers tidy/glance/augment
- **tidyposterior** (Bayesian comparison): ~10% — no statistical comparison framework
- **probably** (calibration): ~30% — conformal prediction covered, but no calibration methods
- **applicable** (applicability domains): ~0% — not implemented

---

## b) Package-by-Package Parity Table

### parsnip — Model Specifications

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `linear_reg()` | `linear_reg()` in py_parsnip | ✅ | lm, glmnet (ridge/lasso/elasticnet), sklearn |
| `logistic_reg()` | Not as standalone | ⚠️ | Use sklearn classification mode on linear_reg |
| `multinomial_reg()` | Not implemented | ❌ | |
| `decision_tree()` | `decision_tree()` | ✅ | |
| `rand_forest()` | `rand_forest()` | ✅ | |
| `boost_tree()` | `boost_tree()` | ✅ | XGBoost, LightGBM, CatBoost; quantile regression |
| `bag_tree()` | `bag_tree()` | ✅ | |
| `mlp()` | `mlp()` | ✅ | |
| `svm_rbf()` | `svm_rbf()` | ✅ | |
| `svm_linear()` | `svm_linear()` | ✅ | |
| `svm_poly()` | `svm_poly()` | ✅ | |
| `nearest_neighbor()` | `nearest_neighbor()` | ✅ | |
| `naive_Bayes()` | `naive_bayes()` | ✅ | Classification only |
| `mars()` | `mars()` | ✅ | pyearth engine (optional dep) |
| `gen_additive_mod()` | `gen_additive_mod()` | ✅ | pygam engine |
| `pls()` | `pls()` | ✅ | |
| `rule_fit()` | `rule_fit()` | ✅ | |
| `null_model()` | `null_model()` | ✅ | |
| `poisson_reg()` | `poisson_reg()` | ✅ | statsmodels engine |
| `discrim_linear()` | Not implemented | ❌ | |
| `discrim_regularized()` | Not implemented | ❌ | |
| `discrim_flexible()` | Not implemented | ❌ | |
| `discrim_quad()` | Not implemented | ❌ | |
| `survival_reg()` | Not implemented | ❌ | |
| `bag_mars()` | Not implemented | ❌ | |
| `C5_rules()` | Not implemented | ❌ | |
| `cubist_rules()` | Not implemented | ❌ | |
| `set_engine()` | Inline in model spec | ✅ | e.g., `linear_reg(engine="lm")` |
| `set_mode()` | Inline in model spec | ✅ | e.g., `linear_reg(mode="regression")` |
| `fit()` | `ModelSpec.fit()` | ✅ | |
| `fit_xy()` | `fit_raw()` | ✅ | Raw path for TS models |
| `predict()` | `ModelFit.predict()` | ✅ | |
| `augment()` | Via `extract_outputs()` | ✅ | Returns outputs DataFrame |
| `extract_fit_engine()` | `ModelFit.extract_fit_engine()` | ✅ | |
| `extract_fit_parsnip()` | Direct access to ModelFit | ✅ | |
| `translate()` | Not implemented | ❌ | Dev utility only |
| `tidy()` | Via `extract_outputs()` coefficients | ✅ | Three-DataFrame pattern |

**py-tidymodels extras (not in R parsnip):**
- `arima_reg()`, `prophet_reg()`, `neural_prophet_reg()`, `exp_smoothing()`
- `seasonal_reg()`, `varmax_reg()`, `tbats_reg()`, `theta_reg()`, `croston_reg()`, `stl_reg()`
- `arima_boost()`, `prophet_boost()`, `hybrid_model()`
- `panel_reg()`, `recursive_reg()`, `window_reg()`
- `manual_reg()`, `naive_reg()`
- `poisson_bayes()`, `logistic_bayes()`
- `causal_forest()`
- `extra_trees()`

---

### recipes — Feature Engineering

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `recipe()` | `Recipe()` class | ✅ | |
| `prep()` | `recipe.prep()` | ✅ | |
| `bake()` | `recipe.bake()` | ✅ | |
| `tidy()` | Not implemented | ❌ | No per-step summary |
| `juice()` | `recipe.bake(training_data)` | ⚠️ | No shortcut; pass training data |
| `add_role()` | Not implemented | ❌ | Column roles not supported |
| `update_role()` | Not implemented | ❌ | |
| `step_impute_mean()` | `step_impute_mean()` | ✅ | |
| `step_impute_median()` | `step_impute_median()` | ✅ | |
| `step_impute_mode()` | `step_impute_mode()` | ✅ | |
| `step_impute_knn()` | `step_impute_knn()` | ✅ | |
| `step_impute_bag()` | `step_impute_bag()` | ✅ | |
| `step_impute_linear()` | `step_impute_linear()` | ✅ | |
| `step_impute_roll()` | `step_rolling()` | ⚠️ | Rolling stats; not imputation |
| `step_log()` | `step_log()` (in transformations.py) | ✅ | |
| `step_sqrt()` | `step_sqrt()` | ✅ | |
| `step_BoxCox()` | `step_box_cox()` | ✅ | |
| `step_YeoJohnson()` | `step_yeo_johnson()` | ✅ | |
| `step_normalize()` | `step_normalize()` | ✅ | |
| `step_center()` | `step_center()` | ✅ | |
| `step_scale()` | `step_scale()` | ✅ | |
| `step_range()` | `step_range()` | ✅ | |
| `step_mutate()` | `step_mutate()` | ✅ | |
| `step_relu()` | Not implemented | ❌ | |
| `step_logit()` | Not implemented | ❌ | |
| `step_inverse()` | Not implemented | ❌ | |
| `step_invlogit()` | Not implemented | ❌ | |
| `step_hyperbolic()` | Not implemented | ❌ | |
| `step_dummy()` | `step_dummy()` | ✅ | |
| `step_other()` | `step_other()` | ✅ | |
| `step_novel()` | `step_novel()` | ✅ | |
| `step_unknown()` | `step_unknown()` | ✅ | |
| `step_unorder()` | Not implemented | ❌ | |
| `step_ordinalscore()` | `step_integer()` | ⚠️ | Similar mapping |
| `step_integer()` | `step_integer()` | ✅ | |
| `step_bin2factor()` | Not implemented | ❌ | |
| `step_lencode_glm()` | Not implemented | ❌ | Effect encoding not in py |
| `step_lencode_mixed()` | Not implemented | ❌ | |
| `step_lencode_bayes()` | Not implemented | ❌ | |
| `step_dummy_hash()` | Not implemented | ❌ | Feature hashing |
| `step_embed()` | Not implemented | ❌ | Entity embeddings |
| `step_woe()` | Not implemented | ❌ | Weight of evidence |
| `step_poly()` | `step_poly()` | ✅ | |
| `step_ns()` | `step_spline_natural()` | ⚠️ | Different name |
| `step_bs()` | `step_spline_bspline()` | ⚠️ | Different name |
| `step_interact()` | `step_interact()` | ✅ | |
| `step_ratio()` | Not implemented | ❌ | |
| `step_lag()` | `step_lag()` | ✅ | Uses `lags=[1,7]` list param |
| `step_diff()` | `step_diff()` | ✅ | |
| `step_date()` | `step_date()` | ✅ | |
| `step_holiday()` | `step_holiday()` | ✅ | |
| `step_fourier()` | `step_fourier()` | ✅ | |
| `step_window()` | `step_rolling()` | ✅ | |
| `step_pca()` | `step_pca()` | ✅ | |
| `step_pls()` | `step_pls()` | ✅ | |
| `step_ica()` | `step_ica()` | ✅ | |
| `step_umap()` | `step_umap()` | ✅ | |
| `step_kpca_rbf()` | `step_kpca()` | ✅ | |
| `step_kpca_poly()` | `step_kpca()` | ⚠️ | Kernel type param |
| `step_isomap()` | `step_isomap()` | ✅ | |
| `step_nnmf()` | `step_nnmf()` | ✅ | |
| `step_zv()` | `step_zv()` | ✅ | |
| `step_nzv()` | `step_nzv()` | ✅ | |
| `step_corr()` | `step_corr()` | ✅ | |
| `step_lincomb()` | `step_vif()` | ⚠️ | VIF-based collinearity removal |
| `step_filter()` | Not implemented | ❌ | Row-based filter |
| `step_naomit()` | `step_naomit()` | ✅ | |
| `step_rm()` | `step_rm()` | ✅ | |
| `step_select()` | Not implemented | ❌ | |
| `step_rename()` | Not implemented | ❌ | |
| `all_predictors()` | `all_predictors()` | ✅ | Context-aware |
| `all_outcomes()` | `all_outcomes()` | ✅ | |
| `all_numeric_predictors()` | `all_numeric_predictors()` | ✅ | |
| `all_nominal_predictors()` | `all_nominal_predictors()` | ✅ | |
| `step_downsample()` | Not implemented | ❌ | Class imbalance |
| `step_upsample()` | Not implemented | ❌ | Class imbalance |
| `step_smote()` | Not implemented | ❌ | |

**py-tidymodels extras (not in R recipes):**
- `step_lag()`, `step_lead()`, `step_ewm()`, `step_expanding()`, `step_rolling()`
- `step_stationary()`, `step_cointegration()`, `step_seasonal()`
- `step_pct_change()`, `step_fourier()`, `step_holiday()`
- Financial: `step_macd()`, `step_rsi()`, `step_atr()`, `step_bollinger()`, `step_sma()`, `step_ema()`, `step_adx()`
- Selection: `step_vif()`, `step_boruta()`, `step_rfe()`, `step_pvalue()`, `step_vip()`
- Selection: `step_select_shap()`, `step_select_permutation()`, `step_select_genetic_algorithm()`
- Selection: `step_filter_anova()`, `step_filter_mutual_info()`, `step_filter_rf_importance()`
- Causal selection: `step_pcmci()`, `step_varlingam()`, `step_granger()`
- `step_detect_regime()` — changepoint detection
- Ensemble selection: `StepSelectEnsemble`, `StepSelectConsensusBoruta`
- Advanced: `StepSelectMonotonic`, `StepSelectScreening`, `StepSelectRegimeAware`

---

### rsample — Data Splitting and Resampling

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `initial_split()` | `initial_split()` | ✅ | |
| `initial_time_split()` | `initial_time_split()` | ✅ | Plus `target`/`drop_na_target` params |
| `initial_validation_split()` | `initial_validation_split()` | ✅ | Three-way random split |
| `initial_validation_time_split()` | `initial_validation_time_split()` | ✅ | Ordered train / validation / test |
| `training()` | `split.train` attribute | ✅ | |
| `testing()` | `split.test` attribute | ✅ | |
| `validation()` | `validation()` | ✅ | Rows of an `InitialValidationSplit` |
| `vfold_cv()` | `vfold_cv()` | ✅ | |
| `mc_cv()` | Not implemented | ❌ | Monte Carlo CV |
| `loo_cv()` | Not implemented | ❌ | Leave-one-out CV |
| `group_vfold_cv()` | Not implemented | ❌ | |
| `nested_cv()` | Not implemented | ❌ | |
| `apparent()` | Not implemented | ❌ | |
| `validation_set()` | `validation_set()` | ✅ | One-split rset; test rows left behind |
| `analysis()` | Via fold attributes | ⚠️ | |
| `assessment()` | Via fold attributes | ⚠️ | |
| `bootstraps()` | Not implemented | ❌ | |
| `reg_intervals()` | Not implemented | ❌ | Bootstrap CI |
| `int_pctl()` | Not implemented | ❌ | |
| `int_t()` | Not implemented | ❌ | |
| `rolling_origin()` | `time_series_cv()` | ✅ | |
| `sliding_window()` | `sliding_window()` | ✅ | Row positions; a date can straddle the cut |
| `sliding_index()` | `sliding_index()` | ✅ | Index column; integer offset counts days |
| `sliding_period()` | `sliding_period()` | ✅ | Whole periods stay on one side of the cut |

**py-tidymodels extras:**
- `time_series_nested_cv()` — per-group CV for nested modeling
- `time_series_global_cv()` — global CV for panel modeling
- `target` / `drop_na_target` params on all split functions (NaN-aware splitting)

---

### workflows — Model Pipelines

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `workflow()` | `workflow()` factory or `Workflow()` | ✅ | |
| `add_model()` | `Workflow.add_model()` | ✅ | |
| `add_formula()` | `Workflow.add_formula()` | ✅ | |
| `add_recipe()` | `Workflow.add_recipe()` | ✅ | |
| `add_variables()` | Not explicit | ⚠️ | Use add_formula with dot notation |
| `add_case_weights()` | Not implemented | ❌ | |
| `update_model()` | `Workflow.update_model()` | ✅ | |
| `update_formula()` | `Workflow.update_formula()` | ✅ | |
| `update_recipe()` | Not implemented | ❌ | |
| `remove_model()` | `Workflow.remove_model()` | ✅ | |
| `remove_formula()` | `Workflow.remove_formula()` | ✅ | |
| `remove_recipe()` | Not implemented | ❌ | |
| `fit()` | `Workflow.fit()` | ✅ | |
| `fit_resamples()` | `Workflow.fit_resamples()` (via tune) | ✅ | |
| `last_fit()` | `last_fit()` | ✅ | Analysis fit, assessment score; `add_validation_set=` |
| `predict()` | `WorkflowFit.predict()` | ✅ | |
| `augment()` | `augment()` | ✅ | `.pred` and `.resid`; training rows when `new_data` is omitted |
| `extract_fit_parsnip()` | `WorkflowFit.extract_fit_parsnip()` | ✅ | |
| `extract_fit_engine()` | `WorkflowFit.extract_fit_parsnip().engine` | ⚠️ | |
| `extract_recipe()` | `WorkflowFit.extract_preprocessor()` | ✅ | |
| `extract_preprocessor()` | `WorkflowFit.extract_preprocessor()` | ✅ | |
| `extract_spec_parsnip()` | `WorkflowFit.extract_spec_parsnip()` | ✅ | |
| `extract_mold()` | Via blueprint | ⚠️ | Different abstraction |
| `extract_parameter_set_dials()` | Not implemented | ❌ | No dials equivalent |

**py-tidymodels extras:**
- `fit_nested()` — per-group modeling
- `fit_global()` — global model across all groups
- `forecast()` — h-step ahead forecasting with auto date generation
- `conformal_predict()` — 5 conformal prediction interval methods
- `explain()`, `explain_plot()`, `explain_interactions()` — SHAP via py-interpret
- `save_mlflow()` — MLflow experiment tracking
- `reconcile()` — hierarchical time series reconciliation

---

### workflowsets — Multi-Workflow Comparison

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `workflow_set()` | `WorkflowSet.from_cross()` | ✅ | |
| `as_workflow_set()` | Not implemented | ❌ | |
| `workflow_map()` | `WorkflowSet.fit_resamples()` etc. | ✅ | Separate methods |
| `option_add()` | Not implemented | ❌ | Options via method params |
| `option_remove()` | Not implemented | ❌ | |
| `collect_metrics()` | `WorkflowSetResults.collect_metrics()` | ✅ | |
| `collect_predictions()` | Not implemented | ❌ | |
| `rank_results()` | `WorkflowSetResults.rank_results()` | ✅ | |
| `autoplot()` | `WorkflowSetResults.autoplot()` | ✅ | |
| `extract_workflow()` | `WorkflowSet.extract_workflow()` | ✅ | |
| `extract_workflow_set_result()` | Not implemented | ❌ | |

**py-tidymodels extras:**
- `generate_formula_combinations()` — auto formula generation (combination + positional modes)
- `generate_recipe_grid()` — create recipes from step option grids
- `leave_out_formula_vars()` — alias for formula subset generation
- `all_combinations()` — Cartesian product step combinator
- `fit_nested()`, `fit_global()` — grouped model fitting
- `fit_nested_resamples()`, `fit_global_resamples()` — group-aware CV
- `compare_conformal()` — compare conformal intervals across workflows
- Parallel execution with `n_jobs` parameter

---

### tune / finetune — Hyperparameter Tuning

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `tune()` | `tune()` placeholder | ✅ | |
| `tune_grid()` | `tune_grid()` | ✅ | |
| `tune_bayes()` | `tune_bayes()` | ✅ | |
| `tune_sim_anneal()` | `tune_sim_anneal()` | ✅ | |
| `tune_race_anova()` | `tune_race_anova()` | ✅ | |
| `tune_race_win_loss()` | `tune_race_win_loss()` | ✅ | |
| `fit_resamples()` | `fit_resamples()` | ✅ | |
| `control_grid()` | `control_grid()` | ✅ | |
| `control_resamples()` | `control_resamples()` | ✅ | |
| `control_bayes()` | `BayesControl` class | ✅ | |
| `control_sim_anneal()` | `SimAnnealControl` class | ✅ | |
| `control_race()` | `RaceControl` class | ✅ | |
| `show_best()` | `TuneResults.show_best()` | ✅ | |
| `select_best()` | `TuneResults.select_best()` | ✅ | |
| `select_by_one_std_err()` | `TuneResults.select_by_one_std_err()` | ✅ | |
| `select_by_pct_loss()` | Not implemented | ❌ | |
| `collect_metrics()` | `TuneResults.collect_metrics()` | ✅ | |
| `collect_predictions()` | Not implemented | ❌ | |
| `autoplot()` | Not implemented | ❌ | No autoplot for tune results |
| `finalize_workflow()` | `finalize_workflow()` | ✅ | |
| `finalize_model()` | `finalize_model()` | ✅ | Also `tunable()` and `fit_best()` |
| `finalize_recipe()` | Not implemented | ❌ | |

**py-tidymodels extras:**
- `tune_random()` — single-call random search (wraps `grid_random()` + `tune_grid()`)
- `n_jobs` parameter on all tune functions for parallel execution

---

### yardstick — Performance Metrics

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `rmse()` | `rmse()` | ✅ | |
| `mae()` | `mae()` | ✅ | |
| `mape()` | `mape()` | ✅ | |
| `smape()` | `smape()` | ✅ | |
| `mase()` | `mase()` | ✅ | |
| `rsq()` | `r_squared()` | ✅ | |
| `rsq_trad()` | `rsq_trad()` | ✅ | |
| `huber_loss()` | Not implemented | ❌ | |
| `iic()` | Not implemented | ❌ | |
| `rpiq()` | Not implemented | ❌ | |
| `rpd()` | Not implemented | ❌ | |
| `ccc()` | Not implemented | ❌ | Concordance CC |
| `msd()` | Not implemented | ❌ | Mean signed deviation |
| `accuracy()` | `accuracy()` | ✅ | |
| `bal_accuracy()` | `bal_accuracy()` | ✅ | |
| `kap()` | Not implemented | ❌ | Cohen's kappa |
| `mcc()` | `mcc()` | ✅ | |
| `f_meas()` | `f_meas()` | ✅ | |
| `precision()` | `precision()` | ✅ | |
| `recall()` | `recall()` | ✅ | |
| `sensitivity()` | Not as named | ⚠️ | Use `recall()` |
| `specificity()` | `specificity()` | ✅ | |
| `ppv()` | `precision()` | ⚠️ | Same metric, different name |
| `npv()` | Not implemented | ❌ | Negative predictive value |
| `j_index()` | Not implemented | ❌ | Youden's J |
| `roc_auc()` | `roc_auc()` | ✅ | |
| `roc_curve()` | Not as separate function | ❌ | |
| `pr_auc()` | Not implemented | ❌ | |
| `pr_curve()` | Not implemented | ❌ | |
| `gain_curve()` | Not implemented | ❌ | |
| `lift_curve()` | Not implemented | ❌ | |
| `average_precision()` | Not implemented | ❌ | |
| `mn_log_loss()` | `log_loss()` | ✅ | |
| `brier_class()` | `brier_score()` | ✅ | |
| `conf_mat()` | Not implemented | ❌ | No confusion matrix object |
| `metric_set()` | `metric_set()` | ✅ | |
| `autoplot()` | Not implemented | ❌ | |

**py-tidymodels extras:**
- `aic()`, `bic()`, `hqic()` — information criteria
- `crps()` — probabilistic metric
- `pinball_loss()` / `quantile_score()` — quantile regression metrics
- `adjusted_r_squared()`, `rse()`, `mda()`
- `durbin_watson()`, `ljung_box()`, `shapiro_wilk()`, `adf_test()` — diagnostic tests

---

### dials — Parameter Objects and Grids

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `penalty()` | Not as object | ⚠️ | Pass directly to model spec |
| `mixture()` | Not as object | ⚠️ | |
| `hidden_units()` | Not as object | ⚠️ | |
| `trees()` | Not as object | ⚠️ | |
| `min_n()` | Not as object | ⚠️ | |
| `mtry()` | Not as object | ⚠️ | |
| `tree_depth()` | Not as object | ⚠️ | |
| `learn_rate()` | Not as object | ⚠️ | |
| `grid_regular()` | `grid_regular()` in tune | ✅ | |
| `grid_random()` | `grid_random()` in tune | ✅ | |
| `grid_latin_hypercube()` | Not implemented | ❌ | |
| `grid_max_entropy()` | Not implemented | ❌ | |
| `parameters()` | Not as object | ❌ | No dedicated parameter set class |
| `finalize()` | `finalize_model()` | ✅ | Also `finalize_workflow()` and `fit_best()` |
| `update()` | Not implemented | ❌ | |

---

### stacks — Model Ensembling

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `stacks()` | `Stacks()` class | ✅ | |
| `add_candidates()` | `Stacks.add_candidates()` | ✅ | |
| `blend_predictions()` | `Stacks.blend_predictions()` | ✅ | |
| `fit_members()` | `Stacks.fit_members()` | ✅ | Refits members whose blend coefficient is not 0 |
| `predict()` | `Stacks.predict()` after `fit_members()` | ✅ | Requires the member refit when candidates were `model_defs` |
| `autoplot()` | Partial | ⚠️ | Weight visualization only |

---

### broom — Model Tidying

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `tidy()` | `extract_outputs()` → coefficients DataFrame | ✅ | Three-DataFrame pattern |
| `glance()` | `glance()` | ✅ | One row of model statistics, including `r.squared` and `nobs` |
| `augment()` | `augment()` | ✅ | Observation-level `.pred` and `.resid` |

---

### tidyposterior — Bayesian Model Comparison

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `perf_mod()` | Not implemented | ❌ | No Bayesian comparison framework |
| `contrast_models()` | Not implemented | ❌ | |
| `tidy()` | Not implemented | ❌ | |
| `autoplot()` | Not implemented | ❌ | |

---

### probably — Calibration and Equivocal Zones

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `make_two_class_pred()` | Not implemented | ❌ | |
| `is_equivocal()` | Not implemented | ❌ | |
| `reportable_rate()` | Not implemented | ❌ | |
| `cal_estimate_logistic()` | Not implemented | ❌ | |
| `cal_estimate_isotonic()` | Not implemented | ❌ | |
| `cal_apply()` | Not implemented | ❌ | |
| `threshold_perf()` | Not implemented | ❌ | |

**py-tidymodels partially covers this via:**
- `conformal_predict()` — 5 methods for prediction intervals (split, cv+, jackknife+, enbpi, auto)

---

### applicable — Applicability Domains

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `apd_pca()` | Not implemented | ❌ | |
| `apd_similarity()` | Not implemented | ❌ | |
| `score()` | Not implemented | ❌ | |

---

### infer — Hypothesis Testing

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `specify()` | Not implemented | ❌ | |
| `hypothesize()` | Not implemented | ❌ | |
| `generate()` | Not implemented | ❌ | |
| `calculate()` | Not implemented | ❌ | |
| `get_p_value()` | Not implemented | ❌ | |
| `get_confidence_interval()` | Not implemented | ❌ | |

---

### DALEXtra / DALEX — Explainability

| R Function | py-tidymodels Equivalent | Status | Notes |
|---|---|---|---|
| `explain_tidymodels()` | `WorkflowFit.explain()` via py-interpret | ✅ | |
| `predict_parts()` | `explain()` → SHAP values | ✅ | |
| `model_parts()` | `explain()` → global importance | ✅ | |
| `model_profile()` | Via py-story (PDPs, ICE, ALE) | ✅ | |

---

## c) Chapter-by-Chapter Coverage Assessment

| Chapter | Title | Can Be Written? | Coverage | Notes |
|---|---|---|---|---|
| 1 | Software for modeling | ✅ Yes | 95% | Conceptual; py philosophy maps well |
| 2 | Tidyverse Primer | ✅ Yes | 90% | Replace with pandas/polars primer |
| 3 | R Modeling Fundamentals | ✅ Yes | 85% | sklearn + formulaic replaces base R |
| 4 | The Ames Housing Data | ✅ Yes | 100% | modeldata package ports Ames; pandas EDA |
| 5 | Spending our Data | ✅ Yes | 80% | Three-way splits are in. Still missing: bootstraps, mc_cv |
| 6 | Fitting Models with parsnip | ✅ Yes | 95% | All core parsnip patterns covered |
| 7 | A Model Workflow | ✅ Yes | 90% | workflows fully implemented; no case weights |
| 8 | Feature Engineering with recipes | ✅ Yes | 75% | Missing: effect encoding, feature hashing, class imbalance |
| 9 | Judging Model Effectiveness | ✅ Yes | 80% | Missing: kap, j_index, curve plots, conf_mat object |
| 10 | Resampling for Evaluating Performance | ✅ Yes | 80% | Missing: mc_cv, bootstraps, loo_cv |
| 11 | Comparing Models with Resampling | ⚠️ Partial | 50% | Missing: tidyposterior, Bayesian comparison, ROPE |
| 12 | Model Tuning and Overfitting | ✅ Yes | 85% | `finalize_model()` is in. Still missing: dials parameter objects |
| 13 | Grid Search | ✅ Yes | 80% | Missing: latin hypercube grid, autoplot |
| 14 | Iterative Search | ✅ Yes | 90% | All iterative methods implemented |
| 15 | Screening Many Models | ✅ Yes | 85% | workflow_set + workflow_map covered |
| 16 | Dimensionality Reduction | ✅ Yes | 80% | PCA, PLS, ICA, UMAP all in py-recipes |
| 17 | Encoding Categorical Data | ⚠️ Partial | 40% | Missing: effect encoding, feature hashing, entity embeddings |
| 18 | Explaining Models and Predictions | ✅ Yes | 85% | py-interpret covers SHAP, permutation, PDP |
| 19 | Trust Your Predictions | ⚠️ Partial | 40% | conformal intervals cover interval aspect; missing applicable, probably |
| 20 | Ensembles of Models | ✅ Yes | 80% | `blend_predictions`, `fit_members`, and `predict` |
| 21 | Inferential Analysis | ⚠️ Partial | 30% | Poisson covered; missing infer package, bootstrap CI |
| 22 | Bayesian Modeling | Complete | 100% | py-bayes: 4 PyMC engines, hierarchical, diagnostics |
| 23 | Hierarchical Reconciliation | Complete | 100% | py-reconcile: 4 methods, HierarchySpec |
| 24 | Panel Data and Nested Modeling | Complete | 100% | panel_reg, fit_nested, fit_global |
| 25 | Advanced Feature Selection | Complete | 100% | GA, Boruta, RFE, SHAP, Granger, PCMCI |
| 26 | Causal Inference | Complete | 100% | py-causal: causal_forest, econml CausalForestDML |
| 27 | Model Storytelling and Reporting | Complete | 100% | py-story: ModelStory, StorySet, HTML/PDF/PPTX |
| 28 | Vintage Backtesting | Complete | 100% | py-backtest: VintageCV, fit_backtests |
| 29 | Experiment Tracking with MLflow | Complete | 100% | py-mlflow: auto-logging, registry, monitoring |
| 30 | Interactive Visualizations and Dashboards | Complete | 100% | py-visualize + React dashboard |
| 31 | Financial Time Series Analysis | Complete | 100% | MACD, RSI, ATR, Bollinger, SMA, EMA, ADX steps |
| 32 | Production Workflows | Complete | 100% | MCP server (83 tools), deployment patterns |
| 33 | Genetic Algorithm Feature Selection | Complete | 100% | step_select_genetic_algorithm, NSGA-II, ensemble mode |
| 34 | Sensitivity Analysis | Complete | 100% | py-sensitivity: PFI, PDP, ICE, ALE, OAT, tornado, Morris |

**Chapters ready to write: 29/34 (85%)**
**Chapters needing gap fills first: 5/34 (15%)**

---

## d) Critical Gaps

These gaps will block important chapters:

1. **Bootstrap resampling** (`bootstraps()`) — blocks Chapter 18 partial content, Chapter 35
2. **Three-way splits** (`initial_validation_split()`) — landed; Chapter 5 teaches them
3. **Effect/likelihood encoding** (`step_lencode_*`) — blocks Chapter 10 (major chapter focus)
4. **Confusion matrix object** (`conf_mat()`) — blocks Chapter 13 multiclass section
5. **Model stacking `predict()`** — landed after `fit_members()`; Chapter 149 teaches it
6. **Statistical model comparison** (`perf_mod()`, `contrast_models()`) — blocks Chapter 19
7. **`infer` package equivalent** — blocks Chapter 35 hypothesis testing section
8. **Feature hashing** (`step_dummy_hash()`) — blocks Chapter 10 section
9. **Calibration** (`probably` package) — blocks Chapter 29 equivocal zone section
10. **Applicability domains** (`applicable` package) — blocks Chapter 29 section

---

## e) Nice-to-Have Gaps

Lower priority; chapters can be written without these:

1. `mc_cv()` — Monte Carlo cross-validation
2. `loo_cv()` — Leave-one-out CV
3. `grid_latin_hypercube()` — Space-filling grid (Chapter 21)
4. `dials` parameter objects — Named parameter specification (Chapter 20-21)
5. `kap()` — Cohen's kappa metric (Chapter 13)
6. `j_index()` — Youden's J (Chapter 13)
7. `roc_curve()` as standalone function (Chapter 13)
8. `pr_auc()`, `pr_curve()` — Precision-recall curves
9. `lift_curve()`, `gain_curve()` — Lift/gain analysis
10. `autoplot()` for tune results — Visualization in tuning chapters
19. `reg_intervals()` / `int_pctl()` — Bootstrap confidence intervals
12. `collect_predictions()` in workflowsets
13. `select_by_pct_loss()` — Tuning selection utility
14. `step_ratio()` — Feature ratios in recipes
15. `step_filter()` — Row-based filtering

---

## f) py-tidymodels Extras (Features Not in R tidymodels)

py-tidymodels provides 80+ features beyond the R ecosystem:

### Time Series (not in R tidymodels core)
- `arima_reg()`, `arima_boost()` — ARIMA/SARIMAX with XGBoost boost
- `prophet_reg()`, `prophet_boost()` — Facebook Prophet models
- `neural_prophet_reg()` — AR-Net deep learning
- `exp_smoothing()` — ETS models via statsmodels
- `tbats_reg()`, `theta_reg()`, `croston_reg()` — statsforecast models
- `stl_reg()` — STL decomposition forecasting
- `seasonal_reg()`, `varmax_reg()` — Multivariate TS
- `hybrid_model()` — Ensemble TS model
- `recursive_reg()`, `window_reg()` — Recursive forecasting via skforecast
- `naive_reg()` with `seasonal_period` shorthand
- `forecast()` method — h-step ahead forecasting with auto date generation

### Panel and Grouped Modeling
- `panel_reg()` — Fixed/random effects, random slopes (statsmodels)
- `fit_nested()` — Per-group separate models
- `fit_global()` — Single model across all groups
- Nested and global CV methods

### Advanced Feature Engineering
- Full financial feature library (MACD, RSI, ATR, Bollinger, SMA, EMA, ADX)
- Time series transformations (step_rolling, step_expanding with leakage prevention)
- Causal selection (PCMCI, VARLiNGAM, Granger)
- Genetic algorithm feature selection (single/multi-objective NSGA-II)
- Regime detection (step_detect_regime via ruptures)
- Ensemble selection aggregators

### Bayesian Modeling (py-bayes)
- 4 PyMC engines: standard, hierarchical, Poisson, logistic
- Prior specification DSL
- MCMC diagnostics (Rhat, ESS, divergences)
- Prior sensitivity analysis via `compare_priors()`

### Conformal Prediction (production-ready)
- 5 methods: split, cv+, jackknife+, enbpi, auto
- Distribution-free coverage guarantees
- Available on ModelFit, WorkflowFit, NestedWorkflowFit

### Hierarchical Reconciliation (py-reconcile)
- 4 methods: BottomUp, TopDown, MinTrace (ols/wls), OptimalCombination
- HierarchySpec from group columns or summing matrix
- Coherence verification

### Causal Inference (py-causal)
- `causal_forest()` — Heterogeneous treatment effect estimation
- econml CausalForestDML engine

### Model Interpretability (py-interpret)
- Auto-explainer selection (Tree, Linear, Kernel)
- 5 SHAP visualization types
- Per-group SHAP via NestedWorkflowFit

### Model Storytelling (py-story)
- `ModelStory` and `StorySet` for stakeholder explanations
- LLM-enhanced narrative generation
- HTML/PDF/PPTX export

### Experiment Tracking (py-mlflow)
- Auto-logging for tune_grid() and fit_resamples()
- Model registry lifecycle
- Production monitoring with drift detection

### Backtesting (py-backtest)
- VintageCV for point-in-time cross-validation
- 11 visualization functions

### Sensitivity Analysis (py-sensitivity) ✅ New in v0.9.9
- 9 perturbation-based engines: PFI, PDP, ICE, ALE, OAT, tornado, elasticity, scenario, Morris
- Unified `sensitivity()` dispatcher and `.sensitivity()` attachment methods on all fit objects
- `compare_sensitivity()` for cross-model feature ranking comparison
- `WorkflowSet.sensitivity()` to run all models in one call
- Optional extras: `[sensitivity]` (SALib + PyALE)
- No direct equivalent in R tidymodels (DALEXtra/vip cover a subset)

### RL-Based Feature Selection (py-recipes)
- **StepSelectGeneticRL** (`py_recipes.steps.genetic_rl_selection`): RL-based feature selection using CQL/IQL/BC policy trainers. Added v0.9.9. Covered in `docs/user_guide/rl_feature_selection.md`.

### MCP Server (py-mcp)
- 83 tools for AI assistant integration
- No equivalent in R tidymodels

### React Dashboard
- Full-stack interactive dashboard (FastAPI + React + Vite)
- No equivalent in R tidymodels

---

## g) Priority Implementation Roadmap

Listed by impact on textbook chapter coverage:

### Priority 1 — Unblock Blocked Chapters

| Feature | Chapter(s) Unlocked | Effort |
|---|---|---|
| `bootstraps()` resampling | 10, 21 | Low — single rsample function |
| `initial_validation_split()` | 5, 16 | Landed — see Chapter 5 |
| `step_lencode_glm()` / `step_lencode_mixed()` | 17 | Medium — effect encoding |
| `conf_mat()` object + `autoplot()` | 9 | Low — confusion matrix wrapper |
| `stacks.predict()` completion | 20 | Landed — `fit_members()` then `predict()` |
| `perf_mod()` + `contrast_models()` | 11 | High — Bayesian modeling framework |

### Priority 2 — Improve Chapter Coverage

| Feature | Chapter(s) Improved | Effort |
|---|---|---|
| `grid_latin_hypercube()` | 13 | Low |
| `kap()`, `j_index()` metrics | 9 | Low |
| `roc_curve()`, `pr_auc()`, `pr_curve()` | 9 | Low |
| `autoplot()` for tune results | 12, 13, 14 | Medium |
| `mc_cv()` | 10 | Low |
| Feature hashing `step_dummy_hash()` | 17 | Medium |
| Equivocal zones (`probably` equivalent) | 19 | Medium |
| `collect_predictions()` in workflowsets | 15 | Low |
| `select_by_pct_loss()` | 12, 13 | Low |

### Priority 3 — Polish and Completeness

| Feature | Effort |
|---|---|
| `apd_pca()` applicability domains | High |
| `infer` package equivalent | High |
| `step_embed()` entity embeddings | High |
| `step_woe()` weight of evidence | Low |
| `step_smote()`, `step_downsample()` | Medium |
| dials-style data-dependent parameter ranges | Medium |
| `reg_intervals()` bootstrap CIs | Medium |
| `tidy()` on recipe steps | Medium |
| `last_fit()` | Landed — Chapter 21 |
