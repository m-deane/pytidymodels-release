# Library Cross-Reference Audit: Advanced Packages

**Date:** 2026-03-06
**Auditor:** library-advanced-audit agent
**Scope:** py_reconcile, py_bayes, py_interpret, py_stacks, py_workflows, py_workflowsets, py_causal, quickstart guides, CLAUDE.md

## Reference Materials Consulted

| Reference | Key Topics |
|-----------|------------|
| Forecasting: Principles and Practice (FPP3) | Reconciliation (Ch 11), ETS, ARIMA, cross-validation, metrics |
| Advanced Forecast Reconciliation (Wickramasuriya et al.) | MinTrace, OLS, WLS, GLS, summing matrix, temporal reconciliation |
| Bayesian Analysis with Python 3e | PyMC, MCMC, priors, posterior predictive checks, LOO-CV, WAIC |
| Bayesian Workflow (Gelman et al.) | Prior predictive checks, iterative model building, SBC, LOO-CV, stacking |
| Interpretable ML (Molnar) | SHAP, LIME, ALE, ICE, PDP, counterfactuals, surrogate models |
| Causal Inference and Discovery in Python | Do-calculus, T/S/X-learners, propensity scores, treatment effects |
| VAR Comprehensive Guide | VAR, Granger causality, IRF, FEVD, cointegration |
| ML Interpretability Course | PFI, PDP, ALE, ICE, surrogate models, LIME, SHAP (sections 09-15) |
| Forecasting with ML Course | Regression framing, multistep, multiseries, backtesting, error metrics |

---

## Summary Table

| Package | Correct | Missing Features | Incorrect Impl. | Doc Discrepancies | Severity |
|---------|---------|-----------------|-----------------|-------------------|----------|
| py_reconcile | 4/5 methods | 5 features | 1 issue | 2 | Medium |
| py_bayes | Core correct | 8 features | 2 issues | 1 | High |
| py_interpret | SHAP correct | 6 methods | 0 issues | 2 | High |
| py_stacks | Core correct | 3 features | 1 issue | 1 | Medium |
| py_workflows | Core correct | 0 features | 0 issues | 0 | Low |
| py_workflowsets | Core correct | 0 features | 0 issues | 1 | Low |
| py_causal | Good coverage | 3 features | 0 issues | 3 | Medium |
| Quickstart Guides | Mostly accurate | N/A | N/A | 7 | Medium |
| CLAUDE.md | Mostly accurate | N/A | N/A | 5 | Low |

---

## 1. RECONCILIATION (py_reconcile)

### Reference: Wickramasuriya et al. + FPP3 Ch 11 + Advanced Forecast Reconciliation book

### Correct Implementations

1. **MinTrace (OLS variant)**: Correctly implements `M = (S'W^{-1}S)^{-1} S'W^{-1}` with W = I for OLS. The projection matrix `P = S @ M` is correctly applied. Falls back to pseudo-inverse for singular matrices. **CORRECT per reference.**

2. **MinTrace (WLS variant)**: Uses diagonal W^{-1} = diag(1/var_i) from in-sample residual variances. **CORRECT per Wickramasuriya et al.** who recommend WLS_var as `W_h = diag(hat{W}_1)`.

3. **MinTrace (mint_cov)**: Uses full sample covariance matrix of residuals. **CORRECT per reference** (full GLS approach).

4. **MinTrace (mint_shrink)**: Implements Ledoit-Wolf shrinkage covariance estimator. Shrinks toward diagonal target with optimal shrinkage intensity. **CORRECT per reference** - this is the recommended MinT(shrink) approach.

5. **BottomUp**: Extracts bottom-level forecasts and applies S matrix. **CORRECT.**

6. **TopDown**: Disaggregates top-level forecast using proportions. **CORRECT**, with multiple fallback strategies for proportion computation.

7. **OptimalCombination**: Delegates to MinTrace(ols). **CORRECT** - OLS optimal combination is the Hyndman et al. (2011) approach.

8. **Summing matrix construction** (HierarchySpec.from_groups): Correctly builds S matrix from group columns. Total row is all ones, intermediate levels have appropriate masks, bottom level is identity. **CORRECT.**

9. **Coherence checking**: Present in both HierarchySpec and ReconciliationResults. **CORRECT.**

### Missing Features

| # | Feature | Reference | Severity | Notes |
|---|---------|-----------|----------|-------|
| R-1 | **Temporal reconciliation** | Ch 2-3 of Advanced Reconciliation book | High | No support for reconciling across temporal aggregation levels (daily/weekly/monthly). FPP3 and the reconciliation book both cover this extensively. |
| R-2 | **Cross-temporal reconciliation** | Ch 2-3 of Advanced Reconciliation book | High | Joint cross-sectional + temporal reconciliation is a key advanced method. Not implemented. |
| R-3 | **Probabilistic reconciliation** | Ch 3 of Advanced Reconciliation book | Medium | No support for reconciling prediction intervals or full forecast distributions, only point forecasts. The book dedicates significant space to this. |
| R-4 | **Middle-out method** | FPP3 Ch 11 | Low | Intermediate-level starting point for reconciliation. Not implemented as a named method, though users can manually specify which level to use. |
| R-5 | **GLS with full covariance estimation options** | Wickramasuriya et al. | Low | Only sample covariance and Ledoit-Wolf shrinkage are available. Missing: structured covariance (e.g., AR(1)), cross-validated covariance selection. |

### Incorrect Implementations

| # | Issue | File:Line | Severity | Details |
|---|-------|-----------|----------|---------|
| R-I1 | **TopDown assumes single root** | py_reconcile/methods.py:148 | Medium | `y_total = base_forecasts[0]` assumes the first element is always the total. This is correct for simple hierarchies but will fail for grouped structures where the first row may not be the single aggregation root. The method should identify the total row from the summing matrix (row of all 1s). |

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| R-D1 | CLAUDE.md says "5 reconciliation methods" | CLAUDE.md | Lists BottomUp, TopDown, MinTrace (ols/wls), OptimalCombination. But MinTrace has 4 variants (ols, wls, mint_cov, mint_shrink), so there are really 6 effective methods. The count is misleading. |
| R-D2 | No mention of temporal reconciliation gap | CLAUDE.md, quickstart | Neither CLAUDE.md nor any quickstart guide mentions that temporal and cross-temporal reconciliation are not supported. This is a significant omission given the reference literature. |

---

## 2. BAYESIAN (py_bayes)

### Reference: BAP3 + Bayesian Workflow (Gelman) + PyMC documentation

### Correct Implementations

1. **MCMC sampling via PyMC**: Correctly uses `pm.sample()` with configurable draws, tune, chains, target_accept. **CORRECT.**

2. **Convergence diagnostics**: Uses ArviZ `az.rhat()` and `az.ess()`. Default Rhat threshold 1.01 (stricter than old 1.1 standard). ESS threshold 400. Divergence counting. **CORRECT per Gelman's current recommendations** (Rhat < 1.01 is the modern standard; Gelman et al. updated from 1.1 to 1.01).

3. **Prior specification DSL**: Supports normal, student_t, half_cauchy, exponential, gamma, beta, uniform. **CORRECT** - covers the main distributions used in practice.

4. **Hierarchical model**: PymcHierarchicalEngine implements partial pooling. **CORRECT conceptually.**

5. **Prior sensitivity analysis**: `compare_priors()` and `compare_prior_predictive()` functions. **CORRECT per Gelman's workflow** which emphasizes prior predictive checks.

6. **4 prediction types**: numeric, conf_int, posterior, predictive. **CORRECT.**

### Missing Features

| # | Feature | Reference | Severity | Notes |
|---|---------|-----------|----------|-------|
| B-1 | **LOO-CV (Leave-One-Out Cross-Validation)** | Gelman workflow; BAP3 Ch 5 | High | LOO-CV via PSIS (Pareto-smoothed importance sampling) is the standard Bayesian model comparison tool. ArviZ provides `az.loo()`. Not exposed in py_bayes. |
| B-2 | **WAIC (Widely Applicable Information Criterion)** | BAP3 Ch 5; Gelman | High | ArviZ provides `az.waic()`. Not exposed. This is a standard Bayesian information criterion alongside LOO-CV. |
| B-3 | **Posterior predictive checks** | Gelman workflow; BAP3 Ch 4 | High | `pm.sample_posterior_predictive()` is available in PyMC but not exposed through py_bayes API. Gelman considers this essential to the Bayesian workflow. |
| B-4 | **Model comparison via stacking/loo_compare** | Gelman workflow | Medium | ArviZ `az.compare()` for comparing multiple models via LOO/WAIC. Not exposed. |
| B-5 | **Prior predictive sampling** | Gelman workflow; BAP3 Ch 3 | Medium | `sample_prior_predictive()` exists on PymcLinearRegEngine but is not integrated into the standard workflow or documented in quickstart guides. |
| B-6 | **Simulation-Based Calibration (SBC)** | Gelman workflow | Low | Advanced diagnostic for checking whether the posterior is calibrated. Not implemented (this is cutting-edge). |
| B-7 | **Bayesian R-squared** | Gelman et al. 2019 | Low | `az.r2_score()` for Bayesian R-squared. Not exposed. |
| B-8 | **Variational inference option** | BAP3 Ch 11 | Low | PyMC supports `pm.fit()` for ADVI as a faster alternative to MCMC. Not exposed as an option. |

### Incorrect Implementations

| # | Issue | File:Line | Severity | Details |
|---|-------|-----------|----------|---------|
| B-I1 | **Default priors may be too wide** | py_bayes/priors/prior_spec.py:269 | Medium | Default `normal(0, 10)` for intercept and `normal(0, 5)` for coefficients. Gelman recommends weakly informative priors scaled to the data. For standardized data, `normal(0, 2.5)` is more appropriate per Gelman's workflow paper. The current defaults could lead to poor sampling in many real-world scenarios. BAP3 recommends `normal(0, sd)` where sd is based on prior knowledge of the scale. |
| B-I2 | **ESS extraction may be fragile** | py_bayes/diagnostics/convergence.py:75-80 | Low | The code tries to separate bulk and tail ESS by indexing `ess_array[0]` and `ess_array[1]`, but this depends on ArviZ's internal array ordering. A more robust approach would use `az.ess(trace, method="bulk")` and `az.ess(trace, method="tail")` explicitly. |

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| B-D1 | Missing diagnostic features not documented | CLAUDE.md | CLAUDE.md lists "MCMC diagnostics (Rhat, ESS, divergences)" as if this is comprehensive, but does not mention the absence of LOO-CV, WAIC, and posterior predictive checks, which are considered essential in all Bayesian references consulted. |

---

## 3. INTERPRETABILITY (py_interpret)

### Reference: Molnar IML book + ML Interpretability Course (sections 09-15)

### Correct Implementations

1. **SHAP explainer auto-selection**: TreeExplainer for tree models, LinearExplainer for unregularized linear models, KernelExplainer as fallback. **CORRECT per SHAP documentation** and Molnar's recommendations.

2. **5 visualization types**: summary, waterfall, force, dependence, temporal. **CORRECT** - covers the standard SHAP visualization suite.

3. **SHAP interaction values**: `explain_interactions()` method. **CORRECT.**

4. **Per-group SHAP**: Via NestedWorkflowFit.explain(). **CORRECT and valuable for panel data.**

5. **Model-specific selection**: Tree models correctly use TreeExplainer (exact, polynomial time). Linear models use LinearExplainer. Others fall back to KernelExplainer. **CORRECT per Molnar Ch 6 and SHAP documentation.**

### Missing Features

| # | Feature | Reference | Severity | Notes |
|---|---------|-----------|----------|-------|
| I-1 | **LIME (Local Interpretable Model-agnostic Explanations)** | Molnar Ch 5; Course section 14 | High | LIME is one of the two most important local explanation methods alongside SHAP. The interpretability course dedicates an entire section to it. Not implemented in py_interpret. |
| I-2 | **ALE plots (Accumulated Local Effects)** | Molnar Ch 4; Course section 11 | High | ALE plots are the recommended replacement for PDPs when features are correlated. Molnar explicitly recommends ALE over PDP in many scenarios. The course dedicates section 11 to ALE. py_story has some ALE support but py_interpret does not. |
| I-3 | **ICE plots (Individual Conditional Expectation)** | Molnar Ch 4; Course section 12 | High | ICE plots show individual prediction curves rather than averages. They reveal interaction effects that PDPs miss. The course has a dedicated section. Not in py_interpret. |
| I-4 | **Surrogate models (global)** | Molnar Ch 4; Course section 13 | Medium | Fitting an interpretable model (decision tree, linear) to approximate a black box model. The course covers this in section 13. Not implemented. |
| I-5 | **Permutation Feature Importance (as interpretability tool)** | Molnar Ch 4; Course section 09 | Medium | While py_recipes has step_select_permutation for feature selection, py_interpret does not expose PFI as a standalone interpretability method with visualization. The course's section 09 is dedicated to this. |
| I-6 | **Counterfactual explanations** | Molnar Ch 7 | Low | Molnar dedicates a full chapter to counterfactual explanations as an alternative to feature-attribution methods. Not implemented. |

### Incorrect Implementations

None found. The SHAP implementation is correct.

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| I-D1 | Package described as comprehensive | CLAUDE.md | CLAUDE.md describes py_interpret as "SHAP-based model explanations" which is accurate, but the broader interpretability landscape (LIME, ALE, ICE, surrogates) is not mentioned as missing. Users may expect a more complete interpretability package. |
| I-D2 | py_story overlap not clarified | CLAUDE.md | py_story has PDP, ICE, and ALE plot support, but this is not clearly cross-referenced from py_interpret's documentation. The two packages have overlapping but different interpretability features. |

---

## 4. STACKING (py_stacks)

### Reference: Wolpert (1992), Breiman (1996), Super Learner (van der Laan et al.)

### Correct Implementations

1. **Elastic net meta-learner**: Uses sklearn ElasticNet with configurable penalty and mixture. **CORRECT** - this is the standard approach from R's stacks package.

2. **Non-negative weight constraints**: `positive=True` in ElasticNet. **CORRECT** - ensures interpretable positive contributions.

3. **Meta-feature preparation**: Collects predictions from candidate models into a feature matrix for the meta-learner. **CORRECT conceptually.**

4. **BlendedStack.predict()** and **SimpleEnsemble.predict()**: Both return predictions. **CORRECT.**

### Missing Features

| # | Feature | Reference | Severity | Notes |
|---|---------|-----------|----------|-------|
| S-1 | **Out-of-fold predictions for meta-learner training** | Wolpert (1992); Super Learner | High | The `_prepare_meta_features` method uses candidate predictions directly, but it's unclear if these are guaranteed to be out-of-fold predictions. Proper stacking requires that the meta-learner is trained on out-of-fold predictions (from CV) to avoid overfitting. The code expects candidates to provide `.pred` values but doesn't enforce they come from held-out folds. |
| S-2 | **Weighted averaging ensemble** | Standard ensemble literature | Low | SimpleEnsemble exists but is a basic averaging approach. No support for inverse-variance weighting or performance-based weighting. |
| S-3 | **Multi-level stacking** | Advanced ensemble literature | Low | Only single-level stacking is supported. Multi-level (deep) stacking is an advanced technique. |

### Incorrect Implementations

| # | Issue | File:Line | Severity | Details |
|---|-------|-----------|----------|---------|
| S-I1 | **No enforcement of out-of-fold predictions** | py_stacks/stacks.py:223-279 | Medium | `_prepare_meta_features()` assembles meta-features from candidate DataFrames but does not verify that these predictions are out-of-fold. If users pass in-sample predictions, the stacked model will overfit. The code should either enforce that candidates come from fit_resamples() or at minimum warn if the predictions appear to be in-sample. |

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| S-D1 | No OOF warning in docs | CLAUDE.md | CLAUDE.md mentions "Elastic net meta-learning" and "Non-negative weights" but does not warn users that candidates must provide out-of-fold predictions for valid stacking. |

---

## 5. WORKFLOWS & WORKFLOWSETS (py_workflows, py_workflowsets)

### Reference: R tidymodels workflows/workflowsets packages

### Correct Implementations

1. **Workflow composition**: `add_formula()`, `add_recipe()`, `add_model()` pattern. **CORRECT** - matches R tidymodels API.

2. **Dual-path architecture**: Standard (mold/forge) vs Raw (fit_raw/predict_raw) for time series. **CORRECT and well-designed.**

3. **WorkflowSet.from_cross()**: Creates all combinations of preprocessors x models. **CORRECT** - matches R workflowsets::workflow_set().

4. **fit_nested() / fit_global()**: Per-group and global modeling. **CORRECT** - not in R tidymodels but valuable extension.

5. **forecast()**: H-step ahead forecasting with auto date generation. **CORRECT** - essential for time series workflows.

6. **conformal_predict()**: Distribution-free prediction intervals. **CORRECT** - not in R tidymodels but a valuable addition.

7. **NestedWorkflowFit.reconcile()**: Integration with py_reconcile. **CORRECT** - ties reconciliation into the workflow pattern.

8. **compare_conformal()**: Compare conformal intervals across workflows. **CORRECT.**

### Missing Features

None identified relative to the R tidymodels reference. The Python implementation actually has features beyond R tidymodels (nested/global fitting, conformal prediction, reconciliation integration).

### Incorrect Implementations

None found.

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| W-D1 | per_group_prep default difference | CLAUDE.md | CLAUDE.md correctly documents that `Workflow.fit_nested()` defaults `per_group_prep=True` while `WorkflowSet.fit_nested()` defaults `per_group_prep=False`. This is accurate and well-documented. No issue. |

---

## 6. CAUSAL INFERENCE (py_causal)

### Reference: Causal Inference and Discovery in Python

### Correct Implementations

1. **causal_forest model**: CausalForestDML from econml. **CORRECT** for heterogeneous treatment effect estimation.

2. **T-Learner, S-Learner, X-Learner**: Three standard meta-learner approaches. **CORRECT per reference** - these are the core approaches covered in the causal inference book.

3. **ATE and CATE estimation**: `estimate_ate()` and `estimate_cate()`. **CORRECT.**

4. **Balance checking and overlap diagnostics**: `balance_check()` and `overlap_check()`. **CORRECT** - essential pre-analysis checks.

5. **Refutation tests**: `refutation_test()`. **CORRECT** - important for validating causal estimates.

### Missing Features

| # | Feature | Reference | Severity | Notes |
|---|---------|-----------|----------|-------|
| C-1 | **Propensity score methods** | Causal Inference book Ch 4-5 | Medium | No inverse probability weighting (IPW), propensity score matching, or doubly robust estimation. These are fundamental methods covered extensively in the reference. |
| C-2 | **Instrumental variables** | Causal Inference book Ch 7 | Medium | No IV regression or 2SLS. The reference dedicates a chapter to this. |
| C-3 | **Difference-in-Differences** | Causal Inference book Ch 8 | Low | No DiD estimator. This is an important quasi-experimental method but less relevant for general ML workflows. |

### Documentation Discrepancies

| # | Discrepancy | Location | Details |
|---|-------------|----------|---------|
| C-D1 | CLAUDE.md understates py_causal | CLAUDE.md | CLAUDE.md says py_causal has only "causal_forest() model for heterogeneous treatment effect estimation" and "econml CausalForestDML engine". In reality, py_causal also has T/S/X-Learner meta-learners, ATE/CATE estimation, balance/overlap diagnostics, refutation tests, and visualizations. These are not documented. |
| C-D2 | Missing from package count | CLAUDE.md | The "18 Integrated Packages" count and file organization section list py_causal, but the feature description is minimal compared to the actual implementation. |
| C-D3 | No quickstart guide for causal | quickstart/ | No causal inference quickstart guide exists despite py_causal having substantial functionality (5 modules, 3 meta-learners, diagnostics, visualizations). |

---

## 7. QUICKSTART GUIDE ACCURACY

### Reviewed Guides

| Guide | Status | Issues |
|-------|--------|--------|
| GETTING_STARTED_GUIDE.md | Mostly accurate | Q-1, Q-2 |
| COMPLETE_MODEL_REFERENCE.md | Accurate | Q-3 |
| COMPLETE_RECIPE_REFERENCE.md | Not reviewed (recipes audit scope) | - |
| COMPLETE_TUNING_REFERENCE.md | Not reviewed (tuning audit scope) | - |
| COMPLETE_WORKFLOWSET_REFERENCE.md | Not reviewed in detail | - |
| COMPLETE_WORKFLOW_REFERENCE.md | Not reviewed in detail | - |
| DATA_PREPROCESSING_GUIDE.md | Not reviewed in detail | - |
| FORECASTING_GROUPED_ANALYSIS.md | Not reviewed in detail | - |
| RESAMPLING_GUIDE.md | Not reviewed in detail | - |
| MLFLOW_INTEGRATION_QUICK_START.md | Not reviewed in detail | - |

### Discrepancies Found

| # | Issue | Guide | Details |
|---|-------|-------|---------|
| Q-1 | Test file count inconsistency | GETTING_STARTED_GUIDE.md:4 | Says "288 test files, 18 packages" but CLAUDE.md says "242 Test Files". The actual count has grown but the numbers disagree between documents. |
| Q-2 | Missing Bayesian/Causal quick start | quickstart/ | No guide for py_bayes or py_causal despite both being substantial packages. Users interested in Bayesian modeling or causal inference have no quickstart path. |
| Q-3 | Model count accurate | COMPLETE_MODEL_REFERENCE.md | "40 models with 43 engines" matches CLAUDE.md. Consistent. |
| Q-4 | No reconciliation quickstart | quickstart/ | py_reconcile has no dedicated quickstart guide. The FORECASTING_GROUPED_ANALYSIS.md may cover it partially but there's no standalone reconciliation guide. |
| Q-5 | No stacking quickstart | quickstart/ | py_stacks has no dedicated quickstart guide. |
| Q-6 | No interpretability quickstart | quickstart/ | py_interpret has no dedicated quickstart guide. |
| Q-7 | Missing version info | All guides | Guides reference "288 test files" but don't specify which version/commit they correspond to, making it hard to know if they're current. |

---

## 8. CLAUDE.md ACCURACY

### Discrepancies Found

| # | Issue | Section | Details |
|---|-------|---------|---------|
| CM-1 | Test file count | Overview | Says "242 Test Files" but guides say 288. The actual number has grown; one or both is stale. |
| CM-2 | py_causal description minimal | py_causal section | Lists only causal_forest + econml engine. Misses T/S/X-Learner, ATE/CATE estimation, diagnostics, visualizations. |
| CM-3 | py_bayes missing features not flagged | py_bayes section | Describes 4 engines, prior DSL, diagnostics, prediction types, prior sensitivity. Does not mention absence of LOO-CV, WAIC, posterior predictive checks - standard Bayesian tools. |
| CM-4 | py_interpret described as SHAP-only | py_interpret section | Accurately says "SHAP-based model explanations" but this framing may mislead users into thinking the project has comprehensive interpretability coverage. Missing LIME, ALE, ICE, surrogates are not mentioned as gaps. |
| CM-5 | Reconciliation limitations not stated | py_reconcile section | Does not mention that only cross-sectional reconciliation is supported (no temporal, no cross-temporal, no probabilistic). |

---

## Priority Recommendations

### High Priority (significant gaps vs. reference literature)

1. **Add LOO-CV and WAIC to py_bayes** (B-1, B-2) - These are the standard Bayesian model comparison tools. ArviZ already provides them; just needs API exposure.
2. **Add posterior predictive checks to py_bayes** (B-3) - Gelman considers this essential. PyMC already provides `sample_posterior_predictive()`.
3. **Add LIME to py_interpret** (I-1) - LIME is the second most important local explanation method after SHAP.
4. **Add ALE plots to py_interpret** (I-2) - ALE is the recommended replacement for PDP when features are correlated.
5. **Add temporal reconciliation to py_reconcile** (R-1) - Major gap vs. reference literature.
6. **Enforce out-of-fold predictions in py_stacks** (S-I1) - Without this, stacking results may be invalid.

### Medium Priority

7. **Add ICE plots to py_interpret** (I-3) - Standard complement to PDPs.
8. **Narrow default Bayesian priors** (B-I1) - Current defaults are too wide per Gelman.
9. **Add propensity score methods to py_causal** (C-1) - Fundamental causal inference tools.
10. **Fix TopDown single-root assumption** (R-I1) - Will fail on grouped hierarchies.
11. **Add probabilistic reconciliation to py_reconcile** (R-3) - Growing importance in the literature.
12. **Update CLAUDE.md py_causal description** (CM-2) - Current description is incomplete.

### Low Priority

13. **Add surrogate models to py_interpret** (I-4)
14. **Add IV estimation to py_causal** (C-2)
15. **Add Bayesian R-squared** (B-7)
16. **Add variational inference option** (B-8)
17. **Add middle-out reconciliation method** (R-4)
18. **Create missing quickstart guides** (Q-2, Q-4, Q-5, Q-6) for Bayesian, causal, reconciliation, stacking, interpretability.
19. **Reconcile test file counts** across CLAUDE.md and quickstart guides (CM-1, Q-1).

---

## Appendix: Detailed Method Cross-References

### Reconciliation Methods: Reference vs Implementation

| Method | Reference | py_reconcile | Status |
|--------|-----------|-------------|--------|
| Bottom-up | FPP3 11.3 | BottomUp.reconcile() | Implemented |
| Top-down (proportions) | FPP3 11.3 | TopDown.reconcile() | Implemented |
| Middle-out | FPP3 11.3 | Not implemented | Missing |
| OLS (optimal combination) | Hyndman et al. 2011 | OptimalCombination / MinTrace(ols) | Implemented |
| WLS (variance scaling) | Wickramasuriya et al. | MinTrace(wls) | Implemented |
| MinT (shrinkage) | Wickramasuriya et al. 2019 | MinTrace(mint_shrink) | Implemented |
| MinT (sample covariance) | Wickramasuriya et al. | MinTrace(mint_cov) | Implemented |
| Temporal reconciliation | Athanasopoulos et al. 2017 | Not implemented | Missing |
| Cross-temporal | Kourentzes & Athanasopoulos 2019 | Not implemented | Missing |
| Probabilistic reconciliation | Panagiotelis et al. 2023 | Not implemented | Missing |

### Bayesian Diagnostics: Reference vs Implementation

| Diagnostic | Reference | py_bayes | Status |
|-----------|-----------|----------|--------|
| Rhat | Gelman et al. (< 1.01) | check_convergence() | Implemented (threshold correct) |
| ESS (bulk + tail) | Vehtari et al. (> 400) | check_convergence() | Implemented (threshold correct) |
| Divergences | PyMC/Stan | check_convergence() | Implemented |
| LOO-CV (PSIS) | Vehtari et al. 2017 | Not implemented | Missing |
| WAIC | Watanabe 2010 | Not implemented | Missing |
| Posterior predictive checks | Gelman et al. | Not implemented | Missing |
| Prior predictive checks | Gelman workflow | sample_prior_predictive() (engine only) | Partial |
| SBC | Talts et al. 2018 | Not implemented | Missing (advanced) |

### Interpretability Methods: Reference vs Implementation

| Method | Molnar Chapter | Course Section | py_interpret | py_story | Status |
|--------|---------------|---------------|-------------|----------|--------|
| SHAP (Tree/Linear/Kernel) | Ch 6 | 15 | ShapEngine | - | Implemented |
| SHAP interaction values | Ch 6 | 15 | explain_interactions() | - | Implemented |
| LIME | Ch 5 | 14 | Not implemented | Not implemented | Missing |
| ALE plots | Ch 4 | 11 | Not implemented | ALE plots | Partial (story only) |
| ICE plots | Ch 4 | 12 | Not implemented | ICE plots | Partial (story only) |
| PDP | Ch 4 | 10 | Not implemented | PDP | Partial (story only) |
| Surrogate models | Ch 4 | 13 | Not implemented | Not implemented | Missing |
| PFI | Ch 4 | 09 | Not implemented | Permutation importance | Partial (story only) |
| Counterfactuals | Ch 7 | - | Not implemented | Not implemented | Missing |

### Causal Methods: Reference vs Implementation

| Method | Reference | py_causal | py_parsnip | Status |
|--------|-----------|-----------|-----------|--------|
| Causal Forest (DML) | econml | estimate_cate() | causal_forest() | Implemented |
| T-Learner | Kunzel et al. 2019 | TLearner | - | Implemented |
| S-Learner | Kunzel et al. 2019 | SLearner | - | Implemented |
| X-Learner | Kunzel et al. 2019 | XLearner | - | Implemented |
| ATE estimation | Standard | estimate_ate() | - | Implemented |
| Balance diagnostics | Standard | balance_check() | - | Implemented |
| Overlap diagnostics | Standard | overlap_check() | - | Implemented |
| Refutation tests | Standard | refutation_test() | - | Implemented |
| Propensity score matching | Rosenbaum & Rubin | Not implemented | - | Missing |
| IPW | Standard | Not implemented | - | Missing |
| Doubly robust | Standard | Not implemented | - | Missing |
| Instrumental variables | Standard | Not implemented | - | Missing |
| Difference-in-Differences | Standard | Not implemented | - | Missing |
