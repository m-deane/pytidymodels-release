# Consolidated Action Plan: py-tidymodels Textbook

**Prepared by:** consolidator
**Date:** 2026-03-04
**Sources:** 5 review files (chapters-01-08, chapters-09-16, chapters-17-24, chapters-25-32, cross-cutting)

---

## 1. Critical Fixes (Must Fix -- Code Bugs, Factual Errors)

These will cause runtime errors or produce silently wrong results if a reader types them in.

| # | Ch | Issue | Specific Fix | Est. Effort |
|---|-----|-------|-------------|-------------|
| C1 | 14 | `"lcb"` acquisition function name does not exist; valid values are `"ei"`, `"pi"`, `"ucb"` | Replace `"lcb"` with `"ucb"` everywhere in chapter text and exercises (Exercise 4). Update description from "Lower Confidence Bound" to "Upper Confidence Bound." | ~20 lines |
| C2 | 14 | `SimAnnealControl(restart_threshold=5)` -- parameter does not exist | Replace `restart_threshold` with `restart_after` in code example and surrounding prose. | ~5 lines |
| C3 | 9 | AIC/BIC/HQIC shown without mandatory `n_params` argument | Add `n_params` to all AIC/BIC/HQIC examples: `aic(truth, estimate, n_params=5)`. Update Exercise 3 to warn about this requirement. Add a callout explaining these are not purely "plug and play" with `metric_set()`. | ~30 lines |
| C4 | 10, 13 | `show_best("rmse")` defaults to `maximize=True`, returning worst RMSE first | Add `maximize=False` to every `show_best()` call using error metrics (RMSE, MAE, MAPE). Add a "py-tidymodels Gotcha" callout box in Ch10 explaining the default. | ~15 lines across 4 chapters |
| C5 | 20 | Chapter says `predict()` is "not yet implemented" on `BlendedStack` -- it IS implemented | Remove the incorrect limitation note. Replace with documentation of the `fitted_models` parameter requirement in `add_candidates()`. Add a complete working prediction example. | ~200 words |
| C6 | 28 | `preprocessors=` kwarg in `WorkflowSet.from_cross()` does not exist | Replace `preprocessors={"base": formula}` with `preproc={"base": formula}`. | ~3 lines |
| C7 | 2 | `groupby().transform("mean")` assigned as demeaned value but is actually the group mean | Change to `ames["price_demeaned"] = ames["sale_price"] - ames.groupby("neighborhood")["sale_price"].transform("mean")`. | ~2 lines |
| C8 | 3 | `extract_outputs()` column description omits `fitted` column | Add `fitted` to the outputs DataFrame table. Clarify fitted (training) vs predictions (test). | ~50 words |
| C9 | 10 | `collect_metrics()` described as returning aggregated stats; it returns raw per-fold data | Correct description: `collect_metrics()` returns raw per-fold metrics; `show_best()` aggregates. | ~30 words |
| C10 | 24 | `rand_forest(n_estimators=100)` -- parameter is `trees`, not `n_estimators` | Replace with `rand_forest(trees=100)`. | ~1 line |
| C11 | 30 | `plot_forecast(prediction_intervals=True)` requires conformal prediction setup -- prerequisite not stated | Add prerequisite note explaining conformal prediction must be run first, with cross-reference to Ch19. | ~50 words |

---

## 2. High Priority Expansions (Chapters Graded C/D, Missing Core Topics)

### Ch 8: Feature Engineering with Recipes (Grade: C+)

The weakest chapter in the book relative to the scope it must cover. 120 recipe steps exist; ~20 are demonstrated.

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H1 | No complete step reference table | Add a categorized markdown table of all 120 steps organized by: Imputation, Normalization, Encoding, Feature Engineering, Filtering, Selection (supervised, causal, ensemble, genetic, meta), Regime Detection, Row Operations, Time Series, Financial. Each row: step name, brief description, key parameters. This is the single highest-impact addition. | ~800 |
| H2 | Supervised feature selection steps get 12 lines for 10+ steps | Add a dedicated sub-section demonstrating `step_boruta()` with a model parameter, `step_select_shap()` with `top_n`, and `step_rfe()`. Show how supervised steps differ from filter steps (they require a model internally). Include a worked example. | ~500 |
| H3 | No complete time series recipe example | Add end-to-end example: load time series data, `initial_time_split()`, create recipe with `step_lag([1,7,14])`, `step_rolling(["mean","std"], window=7)`, `step_date()`, `step_fourier(period=365, K=3)`, `step_naomit()`, fit in a workflow. | ~400 |
| H4 | No manual `prep()`/`bake()` example | Show `prepped = rec.prep(train)` and `baked = prepped.bake(test)` with column inspection output. | ~150 |
| H5 | Step parameters never explained | For the 5 most common steps (normalize, dummy, pca, other, lag), add a note on key optional parameters: `one_hot` vs `drop_first` for dummy, `threshold` meaning for other, NaN row handling for lag. | ~250 |

**Total for Ch8: ~2,100 additional words**

### Ch 6: Fitting Models with parsnip (Grade: B, but model table incomplete)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H6 | Only 8 of 40 models shown | Add a complete model reference table organized by category (Baseline, Linear/GLM, Tree-Based, Gradient Boosting, SVM, Instance-Based, Time Series, Hybrid, Panel/Recursive, Bayesian, Causal, Special). Columns: model name, default engine, supported modes (regression/classification), key tunable parameters. | ~400 |
| H7 | Time series models section is thin | Expand with `arima_reg(auto_arima=True)` example, explain `seasonal_order`, explain that forecast horizon is determined by test data rows, explain raw-path difference at practical level. | ~300 |
| H8 | Engine-specific parameters not shown | Show that kwargs pass through to engine: `boost_tree(engine="xgboost", learning_rate=0.05)`. | ~100 |

**Total for Ch6: ~800 additional words**

### Ch 20: Ensembles of Models (Critical factual error + missing prediction example)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H9 | No working stacking prediction example | Add complete example: fit 3 base models with `fit_resamples()`, pass to `add_candidates(cv_results, fitted_models={...})`, call `blend_predictions()`, call `predict(new_data)`. Show output. | ~400 |
| H10 | `fitted_models` parameter undocumented | Document the `fitted_models` parameter signature in `add_candidates()` and explain that it is required for prediction. | ~100 |

**Total for Ch20: ~500 additional words**

### Ch 21: Time Series Forecasting (7 implemented models absent)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H11 | `varmax_reg` (multivariate ARIMA) -- unique capability, entirely absent | Add dedicated sub-section: what VARMAX does (system of equations for multiple correlated series), when to use it (e.g., GDP and unemployment co-movement), code example with 2 endogenous series. | ~400 |
| H12 | `stl_reg`, `neural_prophet_reg`, `seasonal_reg`, `recursive_reg`, `window_reg`, `hybrid_model` absent | Add a TS model reference table (all ~15 dedicated TS models). For `stl_reg` and `neural_prophet_reg`, add brief code examples (3-5 lines each). Others get table entries with "when to use" guidance. | ~500 |
| H13 | `naive_reg` baseline not mentioned | Add a brief example of `naive_reg(seasonal_period=7)` as a baseline for benchmarking. | ~100 |
| H14 | "25+ models" claim is incorrect; ~15 dedicated TS models exist | Correct count or clarify that "25+" includes generic models applied to time series. | ~20 words |

**Total for Ch21: ~1,000 additional words**

### Ch 22: Bayesian Modeling (`compare_priors()` absent)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H15 | `compare_priors()` entirely absent | Add a section demonstrating prior sensitivity analysis: define 3 prior configurations (informative, weakly informative, diffuse), call `compare_priors()`, interpret results. Explain why this matters (if posteriors change dramatically, data is not informative enough). | ~400 |
| H16 | Prior distribution table incomplete | Add `half_normal`, `gamma`, `beta` to the prior DSL table, or explicitly state the table is exhaustive. | ~50 |

**Total for Ch22: ~450 additional words**

### Ch 17: Encoding Categorical Data (2 implemented steps absent)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H17 | `step_unknown()` entirely absent | Add section with code example showing difference from `step_novel()`: `step_novel()` handles unseen categories at predict time; `step_unknown()` handles known unknown/missing placeholders in training data. | ~200 |
| H18 | `step_indicate_na()` entirely absent | Add section showing `step_indicate_na()` for creating binary missingness indicator columns. Explain usefulness for tree models that can exploit missingness patterns. | ~150 |

**Total for Ch17: ~350 additional words**

### Ch 18: Explaining Models (ModelFit.explain() not shown)

| # | What's Missing | Concrete Recommendation | Est. Words |
|---|---------------|------------------------|-----------|
| H19 | `ModelFit.explain()` not shown (only WorkflowFit and NestedWorkflowFit) | Add brief example: `model_fit = linear_reg().fit(X, y)` then `model_fit.explain(data)`. Note that this works without a workflow wrapper. | ~150 |

---

## 3. Structural Reorganization (from Cross-Cutting Review)

### 3.1 Chapter Reordering Recommendation

The current order works well through Chapter 20. Chapters 21-32 should be reorganized for better flow:

**Current order (Chs 17-32):**
17 Encoding -> 18 SHAP -> 19 Conformal -> 20 Ensembles -> 21 Time Series -> 22 Bayesian -> 23 Reconciliation -> 24 Panel -> 25 Advanced Selection -> 26 Causal -> 27 Storytelling -> 28 Backtesting -> 29 MLflow -> 30 Visualization -> 31 Financial TS -> 32 Production

**Recommended order:**
17 Encoding -> **25 Advanced Feature Selection** (move up; builds on Ch16 + Ch18) -> 18 SHAP -> 19 Conformal -> 20 Ensembles -> 21 Time Series -> **31 Financial TS** (move up; natural extension of Ch21) -> 22 Bayesian -> 23 Reconciliation -> 24 Panel -> 26 Causal -> 27 Storytelling -> **30 Visualization** (move before backtesting; tools needed for analysis) -> 28 Backtesting -> 29 MLflow -> 32 Production

**Rationale:**
- Ch25 (Advanced Selection) builds directly on Ch16 (Dimensionality Reduction) and Ch18 (SHAP) -- placing it between them creates a tighter pedagogical arc.
- Ch31 (Financial TS) is a specialized extension of Ch21 (Time Series) -- placing them back-to-back avoids a 10-chapter gap.
- Ch30 (Visualization) provides tools used in Ch28 (Backtesting) and Ch29 (MLflow) analysis.

### 3.2 Content That Should Be Merged or Split

| Action | Details |
|--------|---------|
| **Merge** | Ch32 Sections 32.3-32.4 (Formula Generation, Recipe Grids) duplicate Ch15. Either remove from Ch32 and add cross-reference, or reframe as "production-specific patterns" with NaN-aware splitting examples. |
| **Split** | Ch8 (Recipes) is too thin at ~1,768 words for 120 steps. Consider splitting into Ch8a (Core Recipe Steps: imputation, normalization, encoding, filtering) and Ch8b (Time Series and Domain Recipe Steps: lag, rolling, fourier, financial, regime). |

### 3.3 Missing Chapters / Major Sections Needed

| # | Topic | Recommendation | Est. Words | Priority |
|---|-------|---------------|-----------|----------|
| S1 | **Debugging py-tidymodels** | New appendix covering the 10 most common errors: recipe bake failures, NaN predictions, KeyError in extract_outputs(), infinitely wide conformal intervals, MappingProxyType isinstance failures, tuple column indexing, formula I() edge cases. Include error message, cause, and fix for each. | ~2,000 | HIGH |
| S2 | **Model Selection Decision Guide** | New appendix or section in Ch6: decision tree/table linking problem type (tabular regression, classification, regular TS, irregular TS, panel, causal) to recommended starting models and engines. | ~800 | HIGH |
| S3 | **Part-level introductions** | Add 2-3 sentence framing paragraphs at Ch1 (Part I), Ch5 (Part II), Ch12 (Part III), Ch17 (Part IV), Ch21 or wherever TS begins (Part V), Ch25 (Part VI). Key transition: Ch21 needs explicit "shifting from cross-sectional to sequential data" bridge. | ~600 | MEDIUM |
| S4 | **"py-tidymodels Conventions" sidebar** | After Ch3, add a conventions reference box: canonical imports (`recipe()` lowercase, `workflow()` lowercase), output column names (`.pred`, `metric`/`value`), parameter conventions (`trees` not `n_estimators`). | ~300 | MEDIUM |
| S5 | **Time series running dataset** | Introduce a consistent TS dataset (e.g., monthly retail sales with exogenous features) at Ch21 and use it through Ch32. Replace all `pd.read_csv("mystery_file.csv")` calls with either inline data generation or a `load_*()` utility. | ~500 + code | MEDIUM |
| S6 | **Book roadmap in Ch1** | Add structured overview of 4-6 parts showing how chapters connect. Include a flow diagram: Foundations (Ch 1-8) -> Evaluation (Ch 9-11) -> Tuning (Ch 12-16) -> Advanced (Ch 17-24) -> Extras (Ch 25-32). | ~400 | MEDIUM |

---

## 4. Medium Priority Improvements (Thin Sections Needing 500+ Words)

### Chapter 4: The Ames Housing Data

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| No visualization code in an EDA chapter | Add 3 plots: histogram of raw vs log-transformed sale_price, scatter of gr_liv_area vs log_price, bar chart of neighborhood median prices. Use `plotly.express` or `py_visualize`. | ~400 |
| Duplicate multicollinearity paragraph (lines ~222-228) | Merge the two near-verbatim paragraphs into one clean paragraph. | -50 (net reduction) |
| No date range inspection | Show `sale_date` range, temporal distribution of sales. | ~150 |
| No derived feature examples | Show 3 concrete feature engineering ideas (age_of_home, total_sqft, has_garage) connecting to Ch8. | ~150 |

### Chapter 5: Spending Our Data

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| No forward reference to `time_series_cv()` | Add paragraph noting rolling window CV exists for proper TS evaluation. | ~100 |
| `date_column` behavior not clarified | Note that omitting `date_column` makes split row-order-based. | ~100 |
| Feature selection leakage fix incomplete | Complete the example by showing `step_boruta()` or `step_select_shap()` as recipe-native alternatives to sklearn `SelectKBest`. | ~300 |

### Chapter 7: A Model Workflow

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `fit_nested()` section too brief (3 lines) | Add conceptual explanation of nested vs global fitting, when to choose each, mention `per_group_prep`. | ~250 |
| `forecast()` not explained | Explain what `horizon` means, units, how future dates are generated, output columns. | ~150 |
| No serialization example | Show `pickle.dump(wf_fit, f)` or MLflow `save_model()` for saving/loading a WorkflowFit. | ~200 |

### Chapter 11: Comparing Models

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `compare_conformal()` missing | Add example: `comparison = wf_set.compare_conformal(test_data, alpha=0.05)`. Explain output structure. | ~200 |
| `autoplot()` description thin | Describe what the figure shows, key parameters, how to customize. | ~100 |
| `per_group_prep` default difference undocumented | Add callout: `Workflow.fit_nested()` defaults `per_group_prep=True`; `WorkflowSet.fit_nested()` defaults `per_group_prep=False`. | ~100 |

### Chapter 12: Model Tuning

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| No bias-variance visualization | Add runnable code plotting train vs test RMSE across `tree_depth` values (1, 3, 5, 8, 12, 15). This is the most important concept in the chapter. | ~200 |
| No `tune_random()` forward reference | Add 2 sentences noting `tune_random()` as convenience wrapper, with forward ref to Ch13. | ~50 |

### Chapter 16: Dimensionality Reduction

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| No variance explained / scree plot | Show how to examine variance explained per component after `prep()`. Create a scree plot. | ~200 |
| `num_comp=tune()` example incomplete | Complete the workflow: recipe with tunable `num_comp`, model, `param_info`, `tune_grid()` call. | ~200 |

### Chapter 19: Conformal Prediction

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `NestedWorkflowFit.conformal_predict()` not mentioned | Add section with panel example, or cross-reference to Ch24. | ~200 |
| No explanation of exchangeability | Add 2-3 sentences: "Exchangeability means observations can be reordered without changing the joint distribution. Time series violate this because future depends on past." | ~80 |
| `compare_conformal()` calling convention potentially incorrect | Verify and correct the code flow showing `wf_set` vs `wf_set_fit`. | ~50 |

### Chapter 22: Bayesian Modeling

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `posterior` vs `predictive` prediction types confusing | Add concrete code examples showing column structure for each type. Explain: posterior = draws of mean parameter; predictive = draws including observation noise. | ~200 |
| `pymc_hierarchical` vs `panel_reg` comparison missing | Add brief guidance on when to use each: `pymc_hierarchical` for full Bayesian inference with uncertainty; `panel_reg` for frequentist mixed effects (faster, simpler). | ~150 |

### Chapter 23: Hierarchical Reconciliation

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `MinTrace(wls)` -- no guidance on generating required residuals | Show how to extract residuals from `NestedWorkflowFit.extract_outputs()` for WLS reconciliation. | ~150 |
| Multi-method `reconcile()` return type not explained | Document `ReconciliationResults` attributes: `reconciled`, `method`. Show iteration pattern. | ~100 |
| `TopDown` and `OptimalCombination` explanations thin | Expand each with 2-3 sentences on mathematical approach and when to prefer. | ~150 |

### Chapter 24: Panel Data

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `fit_nested_resamples()` not shown | Add example of cross-validated nested model comparison with `pre_prep_recipes=False` guidance. | ~300 |
| ICC interpretation thin | Explain what "good" ICC values mean: near 0 = random effect adds little; near 1 = groups too different for pooling. | ~150 |
| Unseen groups at prediction time not covered | Document the `ValueError` for unseen groups and recommend `fit_global()` as fallback. | ~100 |
| `from_cross(preproc=...)` deprecated param used | Replace with `from_cross(formulas=...)` throughout Ch24. Also fix in Ch21 and Ch28. | ~10 lines |

### Chapter 26: Causal Inference

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| econml installation instruction missing | Add callout: `pip install econml`. | ~30 |
| `mode="causal"` not explained | Cross-reference to py-parsnip mode system. | ~50 |

### Chapter 27: Model Storytelling

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| PDF/PPTX export dependencies not listed | State `pip install weasyprint` for PDF and `pip install python-pptx` for PPTX. | ~30 |
| `py_story.llm` module not mentioned | Either document LLM narrative generation or note it as experimental. | ~100 |

### Chapter 30: Interactive Visualizations

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `Workflow()` vs `workflow()` inconsistency | Standardize on `workflow()` lowercase factory. | ~5 lines |
| No section on saving figures | Add note on `.write_html()` and `.write_image()` for automated reporting. | ~100 |

### Chapter 31: Financial Time Series

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| `step_trend()` only covers ADX; SMA/EMA not shown | Document the full `step_trend()` signature including SMA and EMA parameters. | ~100 |
| `step_oscillators()` `rsi_periods=None` behavior unclear | Clarify: does `None` mean "skip RSI" or "use default period 14"? | ~50 |
| `Recipe` capital-R inconsistency | Standardize to `recipe()` lowercase throughout. | ~10 lines |

### Chapter 32: Production Workflows

| Issue | Fix | Est. Words |
|-------|-----|-----------|
| Sections 32.3-32.4 duplicate Ch15 | Add explicit cross-reference: "We introduced these tools in Chapter 15. Here we apply them with NaN-aware splitting." Remove duplicated boilerplate. | ~-200 (net reduction) |
| Quantile regression (32.8) belongs in Ch21 | Move or cross-reference: quantile regression is a modeling technique, not a production concern. | ~0 (move) |
| `wf_set.workflows[best_wf_id]` access pattern unverified | Verify against source and correct if needed. | ~5 lines |

---

## 5. Low Priority Polish

### Import Standardization (All Chapters)
- Standardize on `recipe()` lowercase factory (not `Recipe` class) in all chapters: affects Ch29, Ch31, Ch32.
- Standardize on `workflow()` lowercase factory in all chapters: affects Ch30, Ch31.
- Create a "py-tidymodels Conventions" sidebar after Ch3 listing canonical patterns.

### Callout Additions
- Ch8: Add "Common Recipe Errors" box (recipe fails at bake, step order mistakes).
- Ch10: Add "py-tidymodels Gotcha" box for `maximize` default in `show_best()`.
- Ch21: Add data leakage warning box with concrete `step_rolling` example showing what happens without `closed='left'`.
- Ch25: Add computational cost comparison table (VIF: seconds, Boruta: minutes, GA: hours on 100-feature data).
- Ch26: Add callout about econml optional dependency installation.
- Ch28: Add callout about fold failure handling in `fit_backtests()`.

### Exercise Upgrades
- Ch9 Ex3: Add warning about `n_params` requirement when mixing IC metrics in `metric_set()`.
- Ch14 Ex4: Fix `"lcb"` to `"ucb"` (currently broken).
- Ch25-32: Increase exercise count from ~5 to ~8 per chapter to match Parts I-IV average.
- Ch30: Add exercises for ACF/PACF, decomposition, and forecast component plots.

### Transitions and Forward References
- Ch8 -> Ch25: "Chapter 25 covers advanced selection steps that build on what you learn here."
- Ch18 -> Ch25: "In Chapter 25, we use SHAP as a feature selection criterion."
- Ch21 -> Ch28: "In Chapter 28, we extend backtesting to account for data revisions."
- Ch21 -> Ch31: "Chapter 31 applies these TS techniques to financial data with specialized indicator steps."

### Code Output Comments
- Across all chapters: replace generic column name descriptions (`# Returns DataFrame with ".pred" column`) with sample values (`# .pred: [213456.7, 108234.1, 175890.3]`) where practical.

### Three-DataFrame Pattern
- Give it a thorough introduction in Ch3 or Ch6 so that later chapters (9, 21, 26, 27, 28) can reference it in a single sentence rather than re-introducing it.

### Dependency Installation Notes
- Add "install X for this chapter" callout boxes to: Ch22 (pymc, arviz), Ch25 (ruptures for regime detection), Ch26 (econml), Ch27 (weasyprint, python-pptx), Ch29 (mlflow), Ch31 (ruptures).

### `step_detect_regime()` Context
- Ch31 places it in financial context only. Add note that it is a general-purpose time series step available for any domain.

---

## 6. Summary Dashboard

| Chapter | Current Grade | Critical | High | Medium | Low | Est. Additional Words | Priority |
|---------|-------------|----------|------|--------|-----|----------------------|----------|
| 1 | B | 0 | 0 | 1 | 0 | 600 | Medium |
| 2 | B- | 1 (C7) | 0 | 3 | 0 | 900 | Medium |
| 3 | B+ | 1 (C8) | 0 | 2 | 0 | 400 | Low |
| 4 | B | 0 | 0 | 3 | 1 | 700 | Medium |
| 5 | B+ | 0 | 0 | 3 | 0 | 500 | Medium |
| 6 | B | 0 | 3 (H6-H8) | 1 | 0 | 800 | High |
| 7 | B+ | 0 | 0 | 3 | 1 | 600 | Medium |
| 8 | C+ | 0 | 5 (H1-H5) | 1 | 0 | 2,100 | **Highest** |
| 9 | Good | 1 (C3) | 0 | 2 | 0 | 300 | High (bug fix) |
| 10 | Strong | 2 (C4, C9) | 0 | 1 | 0 | 200 | High (bug fix) |
| 11 | Good | 0 | 0 | 3 | 1 | 400 | Medium |
| 12 | Good | 0 | 0 | 2 | 0 | 250 | Medium |
| 13 | Strong | 1 (C4) | 0 | 0 | 1 | 100 | Low (bug fix) |
| 14 | Good | 2 (C1, C2) | 0 | 0 | 0 | 100 | **Critical** (bug fix) |
| 15 | Good | 0 | 0 | 2 | 1 | 250 | Low |
| 16 | Good | 0 | 0 | 2 | 2 | 400 | Medium |
| 17 | Solid | 0 | 2 (H17-H18) | 2 | 1 | 350 | High |
| 18 | Comprehensive | 0 | 1 (H19) | 3 | 2 | 300 | Medium |
| 19 | Good | 0 | 0 | 3 | 1 | 330 | Medium |
| 20 | 7/10 | 1 (C5) | 2 (H9-H10) | 1 | 2 | 500 | **Critical** (factual error) |
| 21 | Good | 0 | 4 (H11-H14) | 2 | 1 | 1,000 | High |
| 22 | Good | 0 | 2 (H15-H16) | 3 | 1 | 450 | High |
| 23 | Well-structured | 0 | 0 | 3 | 2 | 400 | Medium |
| 24 | Most complete | 0 | 0 | 4 | 1 | 550 | Medium |
| 25 | 8/10 | 0 | 0 | 2 | 0 | 200 | Low |
| 26 | 9/10 | 0 | 0 | 2 | 0 | 80 | Low |
| 27 | 7/10 | 0 | 0 | 2 | 0 | 130 | Low |
| 28 | 8/10 | 1 (C6) | 0 | 1 | 0 | 50 | High (bug fix) |
| 29 | 9/10 | 0 | 0 | 1 | 1 | 100 | Low |
| 30 | 7/10 | 1 (C11) | 0 | 2 | 0 | 200 | High (bug fix) |
| 31 | 8/10 | 0 | 0 | 2 | 1 | 150 | Low |
| 32 | 6/10 | 0 | 0 | 3 | 0 | -200 (remove duplication) | Medium |
| **New** | Debugging Appendix | - | - | - | - | 2,000 | High |
| **New** | Model Selection Guide | - | - | - | - | 800 | High |
| **New** | Part Intros + Conventions | - | - | - | - | 900 | Medium |

**Grand total estimated additional words: ~16,000**

---

## 7. Recommended Implementation Order

Implementation is ordered by: (1) critical bugs first, (2) high-impact content gaps, (3) structural improvements, (4) polish. Dependencies are noted.

### Phase 1: Critical Bug Fixes (Day 1)
All can be done in parallel. No dependencies.

1. **Fix Ch14 LCB->UCB** (C1) -- `"lcb"` replaced with `"ucb"` in text, code, and Exercise 4
2. **Fix Ch14 `restart_threshold`->`restart_after`** (C2)
3. **Fix Ch9 AIC/BIC/HQIC `n_params`** (C3) -- add parameter to all examples and Exercise 3
4. **Fix Ch10/13 `show_best()` `maximize` default** (C4) -- add `maximize=False` everywhere + gotcha callout
5. **Fix Ch20 `predict()` limitation note** (C5) -- remove incorrect note, document `fitted_models`
6. **Fix Ch28 `preprocessors=`->`preproc=`** (C6)
7. **Fix Ch2 groupby transform bug** (C7)
8. **Fix Ch3 `extract_outputs()` missing `fitted` column** (C8)
9. **Fix Ch10 `collect_metrics()` description** (C9)
10. **Fix Ch24 `rand_forest(n_estimators=...)`->`trees=`** (C10)
11. **Fix Ch30 `prediction_intervals` prerequisite** (C11)

### Phase 2: Import Standardization (Day 1-2)
Depends on: nothing. Can run in parallel with Phase 1.

12. **Standardize all chapters to `recipe()` lowercase** -- affects Ch29, Ch31, Ch32
13. **Standardize all chapters to `workflow()` lowercase** -- affects Ch30, Ch31
14. **Replace `preproc=` with `formulas=` in Ch24** (deprecated parameter)

### Phase 3: Highest-Impact Content (Day 2-4)
Depends on: Phase 1 complete (so examples build on correct APIs).

15. **Ch8: Add complete step reference table** (H1) -- single highest-impact addition
16. **Ch8: Add supervised feature selection section** (H2)
17. **Ch8: Add complete time series recipe example** (H3)
18. **Ch8: Add manual prep/bake example + step parameter notes** (H4, H5)
19. **Ch6: Add complete model reference table** (H6)
20. **Ch6: Expand time series models section** (H7, H8)
21. **Ch20: Add working stacking prediction example** (H9, H10)

### Phase 4: TS and Bayesian Expansions (Day 4-6)
Depends on: Ch6 model table (Phase 3, item 19) established as reference.

22. **Ch21: Add TS model reference table** (H12)
23. **Ch21: Add `varmax_reg` section** (H11)
24. **Ch21: Add `naive_reg` baseline example** (H13)
25. **Ch21: Fix model count** (H14)
26. **Ch22: Add `compare_priors()` section** (H15)
27. **Ch22: Complete prior distribution table** (H16)
28. **Ch17: Add `step_unknown()` and `step_indicate_na()`** (H17, H18)
29. **Ch18: Add `ModelFit.explain()` example** (H19)

### Phase 5: New Structural Content (Day 6-8)
Depends on: content from Phases 3-4 in place so references are correct.

30. **Create Debugging Appendix** (S1) -- 10 most common errors with fixes
31. **Create Model Selection Decision Guide** (S2) -- problem type -> starting model table
32. **Add Part-level introductions** (S3) -- especially the Ch21 TS transition
33. **Add "py-tidymodels Conventions" sidebar after Ch3** (S4)
34. **Add book roadmap to Ch1** (S6)

### Phase 6: Medium Priority Content (Day 8-12)
Can be parallelized; each chapter is independent.

35. **Ch4: Add visualization code, fix duplicate paragraph, add date inspection**
36. **Ch5: Add `time_series_cv()` forward ref, clarify `date_column`, expand feature selection leakage fix**
37. **Ch7: Expand nested fitting, `forecast()`, add serialization example**
38. **Ch11: Add `compare_conformal()`, expand `autoplot()`, document `per_group_prep`**
39. **Ch12: Add bias-variance visualization**
40. **Ch16: Add scree plot, complete `num_comp=tune()` example**
41. **Ch19: Add nested conformal, explain exchangeability, fix `compare_conformal()` calling convention**
42. **Ch22: Clarify posterior vs predictive, add `pymc_hierarchical` vs `panel_reg` comparison**
43. **Ch23: Add residuals extraction for WLS, document `ReconciliationResults`, expand TopDown/OptimalCombination**
44. **Ch24: Add `fit_nested_resamples()`, expand ICC, document unseen groups**
45. **Ch32: Remove Ch15 duplication, add cross-references, move or cross-ref quantile regression**

### Phase 7: Dataset Consistency (Day 12-14)
Depends on: all content expansions complete so data references are stable.

46. **Introduce a time series running dataset at Ch21** (S5)
47. **Replace `pd.read_csv("mystery_file.csv")` calls** with inline data generation across Ch21-32

### Phase 8: Polish (Day 14-16)
Depends on: all prior phases complete.

48. **Add forward references** (Ch8->Ch25, Ch18->Ch25, Ch21->Ch28, Ch21->Ch31)
49. **Add dependency installation callout boxes** (Ch22, Ch25, Ch26, Ch27, Ch29, Ch31)
50. **Add "Common Errors" boxes** (Ch7, Ch8, Ch10)
51. **Upgrade exercises** (fix Ch14 Ex4, add Ch25-32 exercises, warn about `n_params` in Ch9 Ex3)
52. **Add code output value comments** across all chapters
53. **Evaluate chapter reordering** (Ch25, Ch31 moves) -- this is a structural decision that should be made after all content is in place

---

*End of action plan.*
