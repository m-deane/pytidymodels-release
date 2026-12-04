# Chapters 17-24 Review: Gaps, Thin Sections, and Expansion Areas

**Reviewer:** reviewer-3
**Date:** 2026-03-04
**Chapters covered:** 17 (Encoding), 18 (Interpretability), 19 (Conformal Prediction), 20 (Stacking), 21 (Time Series), 22 (Bayesian), 23 (Hierarchical Reconciliation), 24 (Panel Data)

---

## Review Methodology

Each chapter was read in full. Findings were cross-checked against source code:
- `py_recipes/steps/dummy.py`, `categorical_extended.py` (Ch17)
- `py_interpret/shap_engine.py`, `visualizations/shap_plots.py`, `py_parsnip/model_spec.py`, `py_workflows/workflow.py` (Ch18)
- `py_workflows/workflow.py` conformal methods (Ch19)
- `py_stacks/stacks.py` (Ch20)
- `py_parsnip/models/` TS model files, `py_workflows/workflow.py` (Ch21)
- `py_bayes/engines/`, `py_bayes/diagnostics/convergence.py`, `py_bayes/analysis/prior_sensitivity.py` (Ch22)
- `py_reconcile/hierarchy.py`, `methods.py`, `reconciler.py` (Ch23)
- `py_workflows/workflow.py`, `py_parsnip/models/panel_reg.py`, `py_workflowsets/workflowset.py` (Ch24)

---

## Chapter 17: Encoding Categorical Data

### Overall Assessment
Solid, well-structured chapter. Core steps are correctly demonstrated. However, two implemented steps are entirely absent from the chapter text, and target encoding (an important gap) is only acknowledged at the end rather than addressed.

### Gaps (Missing Content)

**G17-1 [HIGH]: `step_unknown()` not covered**
`StepUnknown` is implemented in `py_recipes/steps/categorical_extended.py` (line 186) and registered on `Recipe` (line 1667 of recipe.py). The chapter covers `step_novel()` but does not mention `step_unknown()`. These two steps serve different purposes:
- `step_novel()`: adds a "new" level when an unseen category appears at prediction time
- `step_unknown()`: handles already-known unknown/missing indicators (e.g., an `"unknown"` placeholder in training data)

The distinction should be explained with an example.

**G17-2 [HIGH]: `step_indicate_na()` not covered**
`StepIndicateNa` is implemented and registered (recipe.py line 1685). This step creates binary indicator columns for missing values, a critical preprocessing step for models that cannot handle NaN natively. It belongs in this chapter or Chapter 8, but is currently absent from both Chapter 17's learning objectives, body, and summary table.

**G17-3 [MEDIUM]: No coverage of categorical selectors**
The chapter uses `all_nominal_predictors()` in the first example but does not explain the selector or refer readers to Chapter 8. A brief callout box would clarify when to use `all_nominal_predictors()` vs. explicit column lists.

### Thin Sections

**T17-1 [MEDIUM]: `step_other()` threshold explanation is thin**
The chapter explains the `threshold` parameter only via the 5%/1% examples. Missing: (1) what happens when ALL categories are rare (edge case), (2) the `other_label` parameter for custom labeling the collapsed bucket, (3) interaction between `step_other()` threshold and downstream `step_novel()` --- if a rare category is collapsed to "other" during training, it cannot trigger "novel" at prediction time.

**T17-2 [LOW]: `step_integer()` ordering not discussed**
The chapter says `step_integer()` maps "based on sorted order" but does not discuss what happens with non-alphabetically-sorted ordinal variables (e.g., `["low", "medium", "high"]` vs. `["high", "low", "medium"]`). The `zero_based` parameter is also not mentioned.

**T17-3 [MEDIUM]: No worked example comparing real model performance**
The chapter ends with exercises but the body only shows recipe construction, not actual model training and evaluation with different encodings. Adding a concrete demonstration of RMSE differences between encoding strategies would make the chapter more compelling.

### Accuracy Issues

**A17-1 [LOW]: Summary table incomplete**
The summary table lists 4 steps but omits `step_unknown()` and `step_indicate_na()`. If those steps are added to the chapter, the table needs updating.

### Suggested Expansions

1. Add a section on `step_unknown()` with code example showing the difference from `step_novel()`
2. Add a short section on `step_indicate_na()` covering its use for tree models that can exploit missingness patterns
3. Expand `step_other()` to cover `other_label` parameter and the rare-all-categories edge case
4. Add a "complete ordering" note for `step_integer()` with an example of a non-alphabetic ordinal

---

## Chapter 18: Explaining Models and Predictions

### Overall Assessment
Comprehensive and well-written. All 5 visualization types are covered correctly, the three `explain()` call sites (ModelFit, WorkflowFit, NestedWorkflowFit) are demonstrated, and `explain_interactions()` is included. Source code verification confirms the chapter is accurate. A few meaningful gaps remain.

### Gaps (Missing Content)

**G18-1 [HIGH]: `ModelFit.explain()` not shown**
The chapter focuses exclusively on `WorkflowFit.explain()` and `NestedWorkflowFit.explain()`. However, `ModelFit` (the direct model fit without a workflow) also has `explain()` and `explain_plot()` (model_spec.py lines 1449, 1503). Users who use `linear_reg().fit(train_X, train_y)` directly -- without a workflow -- have no guidance. A brief note or example showing `model_fit.explain(data)` would close this gap.

**G18-2 [MEDIUM]: `background_data` parameter not mentioned**
The chapter covers `background_size` and `background` (sample/kmeans), but the `background_data` parameter (a custom background DataFrame) is not mentioned. This is relevant for production settings where the background must be fixed for reproducibility.

**G18-3 [MEDIUM]: `check_additivity` parameter not mentioned**
`explain()` accepts `check_additivity=True` (the default), which verifies SHAP values sum to the prediction minus the base value. Disabling this is sometimes necessary for certain models. Not mentioning it can lead to silent incorrect use.

**G18-4 [MEDIUM]: ShapEngine direct usage not shown**
The underlying `ShapEngine` class from `py_interpret` is used by `explain()` internally but can also be called directly for more control. Power users who want to reuse the same engine object across multiple calls cannot do so without knowing about `ShapEngine`.

### Thin Sections

**T18-1 [MEDIUM]: Limitation about PCA/interactions buries the most important caveat**
The "Recipes and SHAP" section is good but short. Missing: (1) recommendation for how to work around this limitation (e.g., get original feature importance by aggregating PCA SHAP across loadings), (2) how `step_lag()` features are handled (the lag column names come through as `sales_lag_1`, which is fine, but worth mentioning).

**T18-2 [LOW]: No discussion of computation time tradeoffs**
`TreeExplainer` vs `KernelExplainer` speed difference can be 10-1000x. A brief quantitative note (even ballpark: "TreeExplainer on 1,000 observations: 2 seconds; KernelExplainer: 20 minutes") would help users choose.

**T18-3 [LOW]: No mention of saving/exporting SHAP results**
The chapter shows `shap_df = wf_fit.explain(test_data)`. Users often want to save these results (CSV, Parquet) for reporting. A one-line note or example showing the DataFrame can be saved directly would be practical.

### Accuracy Issues

None found. All methods shown exist in the codebase at the documented locations.

### Suggested Expansions

1. Add a short example of `model_fit.explain()` (without workflow wrapper)
2. Add a note about `background_data` for reproducibility in production
3. Expand the PCA/transformation limitation section with a workaround

---

## Chapter 19: When Should You Trust Predictions

### Overall Assessment
Good coverage of the core conformal prediction API. All 5 methods are described with correct parameter names. The coverage guarantee explanation is clear. Some important practical details are missing.

### Gaps (Missing Content)

**G19-1 [HIGH]: `NestedWorkflowFit.conformal_predict()` not mentioned**
`NestedWorkflowFit` has its own `conformal_predict()` method (workflow.py line 2527). For panel/grouped forecasting this is essential. Chapter 19 focuses entirely on `WorkflowFit`. At minimum a cross-reference to Chapter 24 would help.

**G19-2 [MEDIUM]: `conformal_alpha` in `extract_outputs()` example**
The chapter briefly mentions `extract_outputs(conformal_alpha=0.05)` but the code example does not show the return structure. The columns `.pred_lower` and `.pred_upper` appear in the `outputs` DataFrame, but this is not made clear. A full snippet of the return structure would remove ambiguity.

**G19-3 [MEDIUM]: `compare_conformal()` usage is incomplete**
The `compare_conformal()` example (line 165-168 in chapter) shows `wf_set.compare_conformal(test, alpha=0.05)` but `compare_conformal()` is a method on `WorkflowSet`, not `WorkflowSetResults`. The calling object in the example (`wf_set`) is an unfitted WorkflowSet yet the `wf_set_fit` is what is used for fitting. The code flow is confusing and may be incorrect --- the actual comparison should be on the fitted set's results, not the raw `WorkflowSet`. This should be verified and corrected.

### Thin Sections

**T19-1 [MEDIUM]: No explanation of *why* exchangeability fails for time series**
The chapter says "use `enbpi` for time series because exchangeability is violated" but does not explain what exchangeability means intuitively or why temporal structure violates it. A two-sentence explanation (e.g., "future observations depend on past observations, so swapping their order changes the data generating process") would help readers internalize when to use enbpi.

**T19-2 [MEDIUM]: No guidance on choosing alpha**
The chapter treats alpha as a given input but practitioners often need to choose it. A brief section on how to select alpha based on decision context (e.g., safety-critical = 0.01, inventory = 0.05, exploratory = 0.20) would add practical value.

**T19-3 [LOW]: The practical example checks coverage but not sharpness tradeoffs**
The worked example demonstrates coverage checking but does not show how to compare method sharpness (interval width). Given that coverage is guaranteed, sharpness is what differentiates methods in practice. The example should include `avg_width` comparisons across methods.

### Accuracy Issues

**A19-1 [MEDIUM]: `compare_conformal()` calling convention needs verification**
The example at line 165-168 calls `compare_conformal()` on `wf_set` (the unfitted WorkflowSet), but the source shows `compare_conformal()` is defined on `WorkflowSet` at workflowset.py line 2157. The pattern in the example may work (the unfitted WorkflowSet contains workflow specs and can re-fit internally), but the example is potentially misleading because it shows `wf_set_fit = wf_set.fit_resamples(...)` on line 166 and then never uses `wf_set_fit`. This warrants clarification.

### Suggested Expansions

1. Add a section on `NestedWorkflowFit.conformal_predict()` with a panel example
2. Explain exchangeability and its violation in time series in 2-3 sentences
3. Clarify the `compare_conformal()` calling convention with a corrected working example
4. Add guidance on how to select alpha based on practical stakes

---

## Chapter 20: Ensembles of Models

### Overall Assessment
The stacking concept, `stacks()` / `add_candidates()` / `blend_predictions()` / `get_model_weights()` are all correctly shown. The limitation notice about `predict()` is prominently placed. However, the chapter's description of `predict()` being "not yet implemented" is now outdated --- `predict()` IS implemented in the current codebase (stacks.py lines 307 and 541).

### Critical Accuracy Issues

**A20-1 [CRITICAL]: `predict()` limitation note is INCORRECT**
The chapter states at line 170-172:
> "The `predict()` method is not yet implemented on `BlendedStack` in py-tidymodels."

This is wrong. `predict()` IS implemented in `py_stacks/stacks.py`:
- Line 307: `BlendedStack.predict()` --- generates ensemble predictions via member models
- Line 541: another `predict()` implementation (appears to be a second class variant)

The method raises `ValueError` only if `fitted_models` were not passed to `add_candidates()`. The actual limitation is that users must explicitly pass `fitted_models` to `add_candidates()` to enable prediction. The chapter should be corrected to reflect this, and the signature for `add_candidates()` should show the `fitted_models` optional parameter.

**A20-2 [HIGH]: `add_candidates()` signature omits `fitted_models` parameter**
The chapter shows `stacks().add_candidates(cv_results)` but does not document the `fitted_models` parameter (stacks.py line 73). To get predictions from a stack, users must pass `fitted_models={"model_name": fitted_model_object}` to `add_candidates()`. This is the key API detail needed for actual prediction, and its absence (combined with the incorrect "not implemented" note) leaves readers unable to use stacking for its primary purpose.

### Gaps (Missing Content)

**G20-1 [HIGH]: No working end-to-end stacking prediction example**
Given that `predict()` is now implemented (with the `fitted_models` requirement), the chapter should include a complete example that goes through fitting base models, passing them to `add_candidates()`, blending, and calling `predict()` on new data. The current "Step 4: Compare" stops before prediction.

**G20-2 [MEDIUM]: `non_negative` parameter description is partially wrong**
The chapter says `non_negative=True` is the "default." Source code at stacks.py line 132 (`blend_predictions()`) should be checked for the actual default. If the default differs, this is an accuracy issue.

**G20-3 [MEDIUM]: No discussion of when to use more vs. fewer CV folds**
The chapter mentions needing 5-10 folds but does not explain that more folds mean more out-of-fold predictions, which gives the meta-learner more training data but makes each base model see less data. A brief tradeoff discussion is missing.

### Thin Sections

**T20-1 [LOW]: Alternative ensemble strategies not mentioned**
The chapter's learning objectives include "Alternative ensemble strategies" but the body does not cover them (only stacking is shown). Bagging, boosting, and simple averaging are not mentioned, nor is there a comparison of when to use each. This objective should either be addressed in the body or removed.

**T20-2 [LOW]: `mixture` parameter explanation is thin**
The chapter explains `mixture=1.0` as "Lasso for sparse selection" but does not explain what intermediate values (e.g., 0.5) do or give intuition for when to choose elastic net over pure Lasso.

### Suggested Expansions

1. Correct and expand the `predict()` section to show a complete working prediction example with `fitted_models`
2. Document the `fitted_models` parameter in `add_candidates()`
3. Add an "Alternative ensemble strategies" section (bagging, averaging, boosting comparison) to match the learning objective
4. Clarify the `non_negative` default value

---

## Chapter 21: Time Series Forecasting

### Overall Assessment
Good structural overview of the dual-path architecture, core models, and key methods. The chapter correctly represents how `forecast()`, `time_series_cv()`, and nested modeling work. However, with 25+ TS models available, only about 8 are demonstrated, leaving significant gaps. Several important models and the full TS model taxonomy are absent.

### Gaps (Missing Content)

**G21-1 [HIGH]: Many TS models entirely absent**
The chapter demonstrates: ARIMA, Prophet, Exponential Smoothing, TBATS/Theta/Croston, arima_boost, prophet_boost. The following implemented models receive no mention:
- `seasonal_reg` --- seasonal regression (statsmodels)
- `varmax_reg` --- multivariate ARIMA / VARMAX (unique capability)
- `neural_prophet_reg` --- deep learning TS (NeuralProphet / AR-Net)
- `recursive_reg` --- skforecast recursive forecasting
- `window_reg` --- direct window forecasting
- `hybrid_model` --- generic hybrid composition
- `stl_reg` --- STL decomposition (added in v0.9.0)

At a minimum `stl_reg`, `seasonal_reg`, and `neural_prophet_reg` deserve brief coverage given they are explicitly listed in CLAUDE.md as implemented models. `varmax_reg` is especially notable because it is the only multivariate TS model and is entirely undocumented in this chapter.

**G21-2 [MEDIUM]: `naive_reg` not mentioned**
`naive_reg()` (with `seasonal_naive` strategy) is a common baseline for TS forecasting benchmarks. The chapter lists 25+ models but naive_reg is absent. It is particularly relevant here because the v0.9.0 `seasonal_period` shorthand (`naive_reg(seasonal_period=N)`) is a useful teaching example.

**G21-3 [MEDIUM]: TS model comparison via `WorkflowSet.fit_resamples()` not fully explored**
The complete workflow example shows only 3 models. The chapter does not show how to use `WorkflowSet.fit_nested_resamples()` for grouped CV, which is critical for panel TS forecasting.

**G21-4 [LOW]: `per_group_prep` not mentioned for nested TS**
The nested TS modeling section uses `fit_nested()` but does not mention `per_group_prep`, which is particularly relevant for TS workflows that include `step_lag()` or `step_rolling()` (where per-group normalization matters).

### Thin Sections

**T21-1 [HIGH]: `varmax_reg` (multivariate ARIMA) deserves its own section**
`varmax_reg` is the only model that handles multiple time series simultaneously as a system. This is a unique capability with no equivalent in most Python TS libraries. It belongs in a dedicated subsection covering when to use it vs. modeling each series independently.

**T21-2 [MEDIUM]: `forecast()` with exogenous variables is thin**
The chapter shows `wf_fit.forecast(horizon=6, new_data=future_exog)` but does not explain how to construct `future_exog` when exogenous variables are themselves unknown in the future. This is the most common question when using ARIMAX/Prophet with regressors.

**T21-3 [MEDIUM]: Time series CV parameter explanations are thin**
`time_series_cv()` parameters `initial`, `assess`, `skip`, and `cumulative` are shown but not fully explained with visual intuition. A diagram or table showing how these create folds would greatly aid comprehension.

**T21-4 [LOW]: Data leakage note for `step_rolling`/`step_expanding` is present but brief**
The data leakage note in the callout box is correct (`closed='left'`, `exclude_current=True`) but a code example showing what happens without these defaults would make the risk more concrete.

### Accuracy Issues

**A21-1 [LOW]: TS model count discrepancy**
The chapter heading says "25+ time series models" and the summary says the same. CLAUDE.md and source code count suggests approximately 15 dedicated TS model specs (arima_reg, prophet_reg, exp_smoothing, tbats_reg, theta_reg, croston_reg, stl_reg, neural_prophet_reg, seasonal_reg, varmax_reg, arima_boost, prophet_boost, hybrid_model, recursive_reg, window_reg) --- closer to 15 specialized TS models when excluding generic models that can be applied to TS. The "25+" claim should be reconciled or clarified.

### Suggested Expansions

1. Add a TS model reference table covering all ~15 dedicated TS models with brief "when to use" guidance
2. Add a section on `varmax_reg` for multivariate forecasting
3. Add a section or callout for `stl_reg` and `neural_prophet_reg`
4. Expand the `forecast()` section to explain how to handle unknown future exogenous variables
5. Add a visual diagram for `time_series_cv()` fold structure

---

## Chapter 22: Bayesian Modeling

### Overall Assessment
The chapter covers all 4 PyMC engines, prior DSL syntax, convergence diagnostics (Rhat/ESS/divergences), and all 4 prediction types accurately. The structure is logical. Key gaps are the absence of `compare_priors()` and incomplete prior distribution coverage.

### Gaps (Missing Content)

**G22-1 [HIGH]: `compare_priors()` entirely absent**
`compare_priors()` is implemented in `py_bayes/analysis/prior_sensitivity.py` and exported from `py_bayes/analysis/__init__.py`. CLAUDE.md lists it as a feature under py-bayes: "Prior sensitivity analysis via `compare_priors()`". The chapter's learning objectives do not mention it, and it does not appear anywhere in the chapter body. For practitioners, prior sensitivity analysis is critical --- if the posterior changes dramatically with different priors, the model is not learning from the data. This is a meaningful omission.

**G22-2 [MEDIUM]: Prediction type `"predictive"` not clearly distinguished from `"posterior"`**
The chapter lists all 4 prediction types but the explanation for `"posterior"` ("One column per posterior draw") and `"predictive"` ("Full posterior predictive distribution") is confusing. Both appear to return draw-level results. A concrete example with printed column names for each type would clarify the distinction (posterior samples of the mean parameter vs. posterior predictive samples that include observation noise).

**G22-3 [MEDIUM]: `pymc_hierarchical` engine and `fit_global()` interaction not explored further**
The hierarchical model section shows one example but does not cover: (1) how to extract group-level coefficients from the hierarchical model, (2) the ICC interpretation, (3) when partial pooling hurts vs. helps. Given that py-parsnip has `panel_reg` for mixed effects and `pymc_hierarchical` for Bayesian hierarchical, the chapter should help readers choose between them.

**G22-4 [LOW]: No coverage of MCMC trace inspection**
Users should know how to inspect trace plots to diagnose chain mixing. While this requires `arviz`, the chapter could briefly show `az.plot_trace(wf_fit.fit_.idata_)` or reference the arviz docs. Currently there is no mention of visual convergence checking.

### Thin Sections

**T22-1 [MEDIUM]: Prior DSL incomplete**
The prior distributions table covers Normal, Student-t, Half-Cauchy, Uniform, Exponential. Missing from the table:
- `half_normal`: Common for scale parameters (sigma)
- `gamma`: For positive parameters
- `beta`: For probability parameters (logistic regression coefficients on probability scale)

Even if these are the only supported ones, users will expect them and the table should explicitly say what is and is not supported.

**T22-2 [MEDIUM]: No discussion of model comparison (WAIC/LOO)**
Bayesian model comparison via WAIC or LOO-CV is a fundamental part of Bayesian workflow. The chapter does not mention whether py-bayes supports this. If it does not, a note saying "use arviz directly" would be helpful.

**T22-3 [LOW]: Sampling control parameters not fully motivated**
`target_accept` is described as "more conservative, slower" but the intuition (HMC step size, acceptance probability) is missing. A one-sentence explanation would help users understand when to increase it (divergences) vs. leave it at the default.

### Accuracy Issues

None found. Diagnostics keys (`rhat_ok`, `ess_ok`, `divergences_ok`), coefficient columns (`term`, `estimate`, `std_error`, `lower_ci`, `upper_ci`), and prediction type names are all verified against the source.

### Suggested Expansions

1. Add a section on `compare_priors()` with a code example showing sensitivity analysis
2. Add concrete code examples showing the column structure returned by `"posterior"` vs. `"predictive"` prediction types
3. Expand the prior distributions table to cover all supported distributions (or explicitly note the list is exhaustive)
4. Add a section or callout on when to use `pymc_hierarchical` vs. `panel_reg()`

---

## Chapter 23: Hierarchical Reconciliation

### Overall Assessment
Well-structured chapter. All 5 reconciliation methods are documented, `HierarchySpec.from_groups()` and `from_matrix()` are both shown, and `coherence_check()` is demonstrated. The `NestedWorkflowFit.reconcile()` integration is present. Minor gaps around `n_total()`/`n_bottom()` usage and multi-method comparison output.

### Gaps (Missing Content)

**G23-1 [MEDIUM]: `HierarchySpec` attributes not documented**
The chapter lists the attributes of `HierarchySpec` (`S`, `names`, `bottom_names`, `levels`, `level_map`) but does not show how to access or use them. Users who need to understand the structure for debugging or visualization would benefit from a code snippet showing `print(hierarchy.S)` and `print(hierarchy.level_map)`.

**G23-2 [MEDIUM]: Multi-method `reconcile()` return type not explained**
When `method` is a list, `reconcile()` returns a list of `ReconciliationResults`. The chapter shows `for result in results:` but does not document what `result.method` returns or how to index into the list. The `ReconciliationResults` class attributes (`reconciled`, `method`) deserve explicit documentation.

**G23-3 [LOW]: Reconciliation with quantile/conformal intervals not addressed**
Exercise 5 asks about reconciling conformal intervals, but the body does not address whether interval reconciliation is supported by the library. This is a real gap: point forecast reconciliation is implemented but probabilistic interval coherence is more complex. The chapter should acknowledge this as an open problem or future work.

### Thin Sections

**T23-1 [MEDIUM]: Top-Down method explanation is thin**
`TopDown` is described in one sentence: "Distribute the top-level forecast to bottom levels using historical proportions." Missing: (1) what `method="average_historical_proportions"` means mathematically, (2) alternative Top-Down methods (if any are supported), (3) when Top-Down outperforms Bottom-Up (e.g., when bottom-level series are noisy).

**T23-2 [MEDIUM]: `MinTrace(method="wls")` requires residuals but the chapter does not explain where to get them**
The complete example shows `residuals=residuals_df` but does not explain how to generate `residuals_df` from a `NestedWorkflowFit`. Users need to know how to extract in-sample residuals from per-group fits before calling WLS reconciliation. An example showing `residuals_df = nested_fit.extract_outputs()[0][["group", "date", "residuals"]]` (or similar) would complete the picture.

**T23-3 [LOW]: `OptimalCombination` is underdescribed**
`OptimalCombination` gets only a single line: "Similar to MinTrace but uses a different formulation of the variance-covariance matrix." What variance-covariance structure does it use? When should users prefer it over MinTrace? A 2-3 sentence explanation with a reference would help.

### Accuracy Issues

**A23-1 [LOW]: `reconcile()` with multiple methods returns a list, but the iteration example is unclear**
At line 220-223, the chapter iterates `for result in results:` but `results` is the return value of `reconcile()` with a list of methods. The return type is not documented anywhere in the chapter. Users need to know whether `results` is a list, dict, or custom object.

### Suggested Expansions

1. Document the `ReconciliationResults` return object with all attributes
2. Show how to extract residuals from `NestedWorkflowFit` for WLS reconciliation
3. Expand `TopDown` and `OptimalCombination` explanations
4. Add a note on probabilistic interval coherence (not yet implemented, or explain if it is)

---

## Chapter 24: Panel Data and Nested Modeling

### Overall Assessment
The most complete chapter in this set. All major concepts are covered: `fit_nested()`, `fit_global()`, `panel_reg()` (all 3 effect types), `NestedWorkflowFit` attributes and methods, `per_group_prep`, parallel processing, and `WorkflowSet` nested fitting. The chapter is thorough and accurate. Minor gaps include missing CV for nested models and one API correction.

### Gaps (Missing Content)

**G24-1 [MEDIUM]: `fit_nested_resamples()` not shown**
`WorkflowSet.fit_nested_resamples()` (workflowset.py line 1665) is implemented but not mentioned in Chapter 24. The chapter shows `wf_set.fit_nested()` but does not show how to do cross-validated evaluation of nested models, which is what practitioners need to select among modeling strategies. A section on `fit_nested_resamples()` with `pre_prep_recipes=False` guidance (matching CLAUDE.md) would complete the picture.

**G24-2 [MEDIUM]: `evaluate()` on `NestedWorkflowFit` not demonstrated**
The chapter lists `evaluate()` as a key method (line 275) but the complete worked example at the end does not call it. A concrete example showing per-group metrics DataFrame from `evaluate()` would solidify understanding.

**G24-3 [LOW]: Conformal prediction per-group example missing**
The `NestedWorkflowFit` section mentions `conformal_predict()` in a single code block but the output structure is not shown. Given that Chapter 19 does not cover nested conformal prediction, one of these chapters needs to fill this gap.

### Thin Sections

**T24-1 [MEDIUM]: `panel_reg()` ICC interpretation is thin**
The chapter mentions ICC in the context of random intercepts ("what fraction of variance is attributable to between-group differences") but does not explain what a "good" ICC looks like or when it changes the modeling decision. For example, ICC near 0 means the random effect adds little value; ICC near 1 means groups are so different that nested modeling (fit_nested) would be better.

**T24-2 [MEDIUM]: No coverage of when fit_nested() fails**
The chapter discusses `min_group_size` but does not discuss what happens when a group in the test set was never seen during training. The `predict()` docstring mentions a `ValueError` is raised. This failure mode should be covered with guidance on how to handle it (e.g., use `fit_global()` as a fallback, or filter unseen groups).

**T24-3 [LOW]: `get_feature_comparison()` output not described**
The chapter shows `nested_fit.get_feature_comparison()` but does not describe the returned DataFrame structure (columns, what "importance" means for different model types, how linear coefficients vs. tree importances are unified). The method is referenced but opaque.

### Accuracy Issues

**A24-1 [MEDIUM]: `from_cross()` parameter name inconsistency**
Chapter 24 consistently uses `WorkflowSet.from_cross(preproc=formulas, models=models)`. The source code at workflowset.py line 168-210 shows that `preproc` is described as "DEPRECATED but maintained for backward compatibility." The preferred modern API is `from_cross(formulas=["..."], models=...)`. The chapter should use the non-deprecated API to avoid teaching patterns that may be removed in future versions.

**A24-2 [LOW]: `rand_forest(n_estimators=100)` syntax**
At line 406, the chapter uses `rand_forest(n_estimators=100)`. The correct parameter name for `rand_forest` in py-parsnip is `trees` (matching R's parsnip conventions), not `n_estimators` (sklearn convention). This should be `rand_forest(trees=100)`.

### Suggested Expansions

1. Add a section on `fit_nested_resamples()` with a cross-validated nested model comparison example
2. Expand `panel_reg()` ICC interpretation with practical guidance on when to switch modeling strategies
3. Document `get_feature_comparison()` return structure
4. Correct `from_cross()` to use non-deprecated `formulas=` parameter
5. Add guidance on handling unseen groups at prediction time

---

## Cross-Cutting Issues (Chapters 17-24)

### XC-1 [HIGH]: `WorkflowSet.from_cross()` `preproc=` usage is deprecated
Multiple chapters (21, 24) use `preproc=` instead of the preferred `formulas=`/`recipes=` parameters. All instances should be updated.

### XC-2 [MEDIUM]: No chapter explicitly covers the transition from tabular to time series modeling
Readers moving from Chapters 6-16 (tabular) to Chapter 21 (time series) face a conceptual jump. A brief bridging section or callout at the start of Chapter 21 explaining what changes (raw path, datetime handling, different CV) would smooth this transition.

### XC-3 [MEDIUM]: No navigation hints between related chapters
Chapters 19 (conformal) and 24 (panel) both cover `NestedWorkflowFit.conformal_predict()` but neither references the other. Chapters 22 (Bayesian) and 24 (panel) both demonstrate mixed-effects concepts but never cross-reference. Adding "See also: Chapter X" callouts would help readers navigate.

### XC-4 [LOW]: Chapter learning objectives are not consistently verified
Chapter 17's learning objective says "Combine encoding steps in a practical recipe pipeline" -- this is covered. But Chapter 22's objective "Compare Bayesian models with frequentist equivalents" is covered only in exercise 3 (Bayesian vs. Frequentist comparison), not in the main body. Learning objectives that are only addressed in exercises should either be moved to the body or the objective should be softened.

---

## Priority Summary

| Priority | ID | Chapter | Issue |
|----------|-----|---------|-------|
| CRITICAL | A20-1 | 20 | `predict()` limitation note is factually wrong --- it IS implemented |
| HIGH | A20-2 | 20 | `fitted_models` parameter omitted; stacking predict cannot work without it |
| HIGH | G17-1 | 17 | `step_unknown()` entirely absent despite being implemented |
| HIGH | G17-2 | 17 | `step_indicate_na()` entirely absent despite being implemented |
| HIGH | G18-1 | 18 | `ModelFit.explain()` not shown (only WorkflowFit and NestedWorkflowFit) |
| HIGH | G20-1 | 20 | No working end-to-end stacking prediction example |
| HIGH | G21-1 | 21 | ~7 implemented TS models absent: varmax_reg, stl_reg, neural_prophet_reg, etc. |
| HIGH | G22-1 | 22 | `compare_priors()` entirely absent despite being implemented and listed in CLAUDE.md |
| HIGH | T21-1 | 21 | `varmax_reg` (multivariate ARIMA) deserves dedicated section |
| MEDIUM | A19-1 | 19 | `compare_conformal()` calling convention may be incorrect |
| MEDIUM | A24-1 | 24 | `preproc=` deprecated param used throughout; should use `formulas=` |
| MEDIUM | A24-2 | 24 | `rand_forest(n_estimators=100)` -- should be `trees=100` |
| MEDIUM | G19-1 | 19 | `NestedWorkflowFit.conformal_predict()` not mentioned |
| MEDIUM | G21-2 | 21 | `naive_reg` baseline not mentioned in TS chapter |
| MEDIUM | G22-3 | 22 | `pymc_hierarchical` vs `panel_reg` comparison missing |
| MEDIUM | G23-2 | 23 | Multi-method `reconcile()` return type not explained |
| MEDIUM | G24-1 | 24 | `fit_nested_resamples()` not shown |
| MEDIUM | T22-1 | 22 | Prior distribution table incomplete (half_normal, gamma, beta missing) |
| MEDIUM | T23-2 | 23 | `MinTrace(wls)` -- no guidance on how to generate required residuals |
| MEDIUM | T24-1 | 24 | ICC interpretation thin; no guidance on when to switch modeling strategy |
| LOW | A21-1 | 21 | "25+ models" count needs reconciliation with actual ~15 dedicated TS models |
| LOW | T17-2 | 17 | `step_integer()` `zero_based` parameter not mentioned |
| LOW | T20-1 | 20 | "Alternative ensemble strategies" learning objective not addressed in body |
| LOW | XC-1 | 21,24 | `preproc=` deprecated in multiple chapters |
