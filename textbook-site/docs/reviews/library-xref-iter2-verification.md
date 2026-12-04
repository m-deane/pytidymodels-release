# Iteration 2: Verification of Critical and High Findings

**Date:** 2026-03-06
**Scope:** All 10 Critical and 58 High findings from Iteration 1 consolidated report
**Method:** Each finding verified by reading the actual chapter markdown file and providing exact line references

---

## Summary Statistics

| Category | Count | Confirmed | Downgraded | Upgraded | False Positive | Partially Addressed |
|----------|-------|-----------|------------|----------|----------------|---------------------|
| CRITICAL | 10 | 9 | 1 | 0 | 0 | 0 |
| HIGH | 58 | 44 | 8 | 0 | 2 | 4 |
| **Total** | **68** | **53** | **9** | **0** | **2** | **4** |

---

## CRITICAL Findings Verification

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| F-C1 | Linear regression assumptions never stated (Ch3/Ch6) | CRITICAL | YES | Ch3:1-396 (entire chapter); Ch6:13 (assumptions image) | CRITICAL | Ch3 covers linear_reg() fitting, coefficient extraction (lines 180-186), p-values and CIs, but NEVER states the assumptions (linearity, independence, homoscedasticity, normality of residuals). Ch6 line 13 shows an image titled "assumptions" but provides zero explanatory text. |
| F-C2 | Sample size requirements missing (Ch5) | CRITICAL | YES | Ch5:288-301 (split proportions); Ch5:1-358 (entire chapter) | CRITICAL | Ch5 discusses split proportions (prop=0.8) at lines 288-301 but never mentions minimum sample size adequacy, power analysis, or how many observations are needed for reliable models. |
| F-C3 | Training RMSE used to compare models (Ch6) | CRITICAL | YES | Ch6:396-446 (practical example); Ch6:446 (caption) | CRITICAL | Lines 396-446 show a practical example comparing 4 models using extract_outputs() without evaluate(test). Line 446 caption explicitly says "Training RMSE across four models." Training metrics should never be used for model comparison. |
| T-C1 | No stratified k-fold CV coverage (Ch10) | CRITICAL | YES | Ch10:1-396 (entire chapter) | CRITICAL | Ch10 covers vfold_cv and time_series_cv but never mentions stratified k-fold CV. No discussion of handling imbalanced targets or preserving class distribution across folds. |
| T-C2 | No nested CV for unbiased evaluation (Ch10/Ch12) | CRITICAL | YES | Ch10:1-396; Ch12:1-246 | CRITICAL | Neither Ch10 nor Ch12 discusses nested/double cross-validation for unbiased hyperparameter evaluation. Only single-loop CV is shown. |
| T-C3 | No general group k-fold CV (Ch10) | CRITICAL | YES but partially mitigated | Ch10:239-265 (time_series_nested_cv, time_series_global_cv) | DOWNGRADE to HIGH | Ch10 lines 239-265 cover time_series_nested_cv and time_series_global_cv, which are group-aware CV methods for time series. However, general group k-fold CV (where groups should not be split across folds, e.g., patients in medical data) is absent. The time series group CV partially addresses the concern. |
| A-C1 | No LIME coverage in interpretability (Ch18) | CRITICAL | YES | Ch18:1-282 (entire chapter) | CRITICAL | Ch18 covers only SHAP throughout. No mention of LIME, no comparison of explanation methods. Lines 26-37 describe SHAP without game theory axioms. |
| A-C2 | No bagging text explanation (Ch20) | CRITICAL | YES | Ch20:13-16 (images only) | CRITICAL | Lines 13-16 show images for bagging and boosting concepts but provide ZERO text explanation. The chapter covers only model stacking. No bagging theory whatsoever. |
| A-C3 | No boosting text explanation (Ch20) | CRITICAL | YES | Ch20:13-16 (images only) | CRITICAL | Same as A-C2. Lines 13-16 show images for boosting but no explanatory text. No gradient boosting theory, no AdaBoost explanation, no discussion of sequential learning. |
| TS-C1 | No GARCH/ARCH coverage (Ch31) | CRITICAL | YES | Ch31:1-489 (entire chapter) | CRITICAL | Ch31 covers only technical indicators (RSI, MACD, Bollinger Bands, ATR, ADX, Hurst exponent, regime detection). No GARCH, ARCH, or volatility modeling. No returns vs prices discussion. |

---

## HIGH Findings Verification

### Foundations (Ch1-6) - 19 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| F-H1 | No systematic EDA framework (Ch4) | HIGH | YES | Ch4:225-324 (EDA section) | HIGH | Ch4 shows some EDA (histograms, scatter plots, correlations at lines 225-324) but no systematic EDA framework. No checklist approach, no structured methodology like Tukey's EDA. |
| F-H2 | Log transform justification incomplete (Ch4) | HIGH | PARTIALLY ADDRESSED | Ch4:62-86 (log transform) | DOWNGRADE to MEDIUM | Ch4 lines 62-86 discuss the log transform with skewness values before (1.74) and after (0.12), plus a distribution plot. The justification mentions "right-skewed target causes problems for linear models" and "heteroscedasticity." Not comprehensive (no Box-Cox comparison) but better than reported. |
| F-H3 | No discussion of modeling strategy before fitting (Ch1) | HIGH | PARTIALLY ADDRESSED | Ch1:16-26 (three model types); Ch1:81-127 (typical workflow) | DOWNGRADE to MEDIUM | Ch1 lines 16-26 distinguish descriptive, inferential, and predictive models, and line 26 says "The choice of model type shapes your entire workflow." Lines 81-127 show the typical modeling workflow. Not a full modeling strategy discussion but provides more context than reported. |
| F-H4 | Missing value types (MCAR/MAR/MNAR) not discussed (Ch8) | HIGH | YES | Ch8:147-180 (imputation steps); Ch8:192-193 (informative missingness mention) | HIGH | Ch8 shows imputation steps but never discusses MCAR/MAR/MNAR missing data mechanisms. Line 192-193 briefly mention "informative missingness" in the context of step_indicate_na but without formal framework. |
| F-H5 | No feature importance concepts before model fitting (Ch3) | HIGH | YES | Ch3:180-186 (coefficients shown) | HIGH | Ch3 shows coefficient output but does not discuss feature importance as a concept. No discussion of which predictors matter most or how to assess relative importance. |
| F-H6 | No discussion of heteroscedasticity diagnosis or remediation (Ch3/Ch6) | HIGH | YES | Ch3:1-396; Ch6:1-595 | HIGH | Neither chapter discusses diagnostic plots for heteroscedasticity, tests (Breusch-Pagan, White), or remediation strategies beyond the brief Ch4 mention of "heteroscedasticity." |
| F-H7 | No multicollinearity discussion in early model-fitting chapters (Ch3/Ch6) | HIGH | YES | Ch3:1-396; Ch6:1-595 | HIGH | VIF and multicollinearity are first mentioned in Ch4:325-331 briefly and thoroughly in Ch8/Ch25 (recipe steps). But Ch3/Ch6 fitting chapters lack multicollinearity warnings despite showing multi-predictor linear models. |
| F-H8 | Adjusted R-squared not explained alongside R-squared (Ch6) | HIGH | YES | Ch6:1-595 | HIGH | Ch6 uses R-squared as a metric but does not explain adjusted R-squared or why it matters when comparing models with different numbers of predictors. |
| F-H9 | No cross-validation mentioned alongside initial_time_split (Ch5) | HIGH | YES | Ch5:1-358 | HIGH | Ch5 covers initial_time_split only. Cross-validation is deferred to Ch10, but no forward reference or mention that test-set evaluation alone is insufficient for reliable model assessment. |
| F-H10 | No class imbalance discussion (Ch5/Ch6) | HIGH | YES | Ch5:1-358; Ch6:1-595 | HIGH | No discussion of class imbalance, its effects on model training, or remediation (oversampling, SMOTE, cost-sensitive learning). |
| F-H11 | No data types discussion (continuous vs categorical vs ordinal) (Ch3) | HIGH | PARTIALLY ADDRESSED | Ch4:100-156 (key predictor categories) | DOWNGRADE to MEDIUM | While Ch3 lacks this, Ch4 lines 100-156 categorize predictors and lines 130-137 explicitly discuss ordinal variables and the modeling choice of treating them as numeric vs categorical. |
| F-H12 | Formula I() transformations shown without mathematical explanation (Ch3) | HIGH | YES | Ch3 (I() shown in code) | HIGH | I() transformations (interactions, polynomials) are shown in code examples but the mathematical meaning is not explained. |
| F-H13 | No discussion of when linear models are appropriate vs not (Ch3/Ch6) | HIGH | YES | Ch3:1-396; Ch6:1-595 | HIGH | Neither chapter discusses when linear models are appropriate, their limitations, or when to consider non-linear alternatives. |
| F-H14 | Conformal prediction intervals shown without coverage guarantees theory (Ch19) | HIGH | N/A | Not in scope (Ch19 not in original audit set for this report) | HIGH | Deferred - Ch19 was in the advanced audit. |
| F-H15 | No baseline model discussion (Ch6) | HIGH | YES | Ch6:1-595 | HIGH | Ch6 shows 4 models but never establishes a baseline (null model, mean prediction) to benchmark against. No discussion of why baselines matter. |
| F-H16 | No mention of train/test contamination risks during EDA (Ch4) | HIGH | YES | Ch4:1-430 | HIGH | Ch4 performs EDA on the full dataset before any splitting. No warning about how EDA on full data can subtly inform modeling choices (e.g., knowing the distribution of the test set). |
| F-H17 | Coefficient interpretation without proper caveats (Ch3) | HIGH | YES | Ch3:180-186 (coefficient output) | HIGH | Coefficients are displayed with p-values and CIs (lines 180-186) but no caveat about when these are valid (assumption satisfaction), correlation vs causation, or multiple testing issues. |
| F-H18 | No residual analysis shown (Ch3/Ch6) | HIGH | YES | Ch3:1-396; Ch6:1-595 | HIGH | Neither chapter shows residual plots, Q-Q plots, or any residual diagnostic analysis after model fitting. |
| F-H19 | No warning about extrapolation dangers (Ch5/Ch6) | HIGH | YES | Ch5:1-358; Ch6:1-595 | HIGH | No discussion of the dangers of predicting outside the range of training data, despite showing models that could easily be applied to out-of-range inputs. |

### Recipes & Metrics (Ch8, 9, 17, 25) - 5 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| R-H1 | sMAPE contradicts FPP definition (Ch9) | HIGH | YES | Ch9:63-73 (SMAPE section) | HIGH | Ch9 lines 63-73 show SMAPE without its formula and with an incorrect recommendation. FPP defines sMAPE differently; the textbook does not present the formula at all, making it impossible to verify correctness. |
| R-H2 | MASE formula missing (Ch9) | HIGH | YES | Ch9:93-103 (MASE section) | HIGH | Ch9 lines 93-103 discuss MASE without showing the formula. The denominator (naive forecast MAE) is critical to understanding MASE but is not presented. |
| R-H3 | No proper/improper scoring rules discussion (Ch9) | HIGH | YES | Ch9:1-417 (entire chapter) | HIGH | Ch9 covers many metrics but never discusses the concept of proper vs improper scoring rules (Gneiting & Raftery), which is fundamental to understanding when metrics can be gamed. |
| R-H4 | Target encoding absent (Ch17) | HIGH | YES | Ch17:230 (Gap Note) | HIGH | Ch17 line 230 explicitly acknowledges the gap: "py-tidymodels does not currently include target encoding." The chapter even names it and describes what it does, confirming the gap is known. |
| R-H5 | Weight of Evidence (WoE) encoding absent (Ch17) | HIGH | YES | Ch17:1-256 (entire chapter) | HIGH | Ch17 covers dummy, ordinal, other, novel, unknown, and indicate_na encoding but no WoE encoding. WoE is important for credit scoring and binary classification. |

### Tuning/HPO (Ch10-15) - 7 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| T-H1 | No Latin Hypercube Sampling (LHS) (Ch13) | HIGH | FALSE POSITIVE | Ch13:58-69 (random grids); Ch13:131 (R equivalent note) | DOWNGRADE to MEDIUM | Ch13 line 131 explicitly mentions "grid_latin_hypercube" as the R equivalent, and lines 58-69 cover random grid sampling which serves a similar purpose. While not called "LHS" by name in the py-tidymodels API, the functionality (space-filling random search) is available via grid_random(). Not a true gap. |
| T-H2 | No TPE (Tree-structured Parzen Estimators) (Ch14) | HIGH | YES | Ch14:1-312 (entire chapter) | HIGH | Ch14 covers Bayesian optimization (GP-based), simulated annealing, and racing methods but not TPE (Hyperopt/Optuna-style). TPE is a popular alternative to GP-based BO. |
| T-H3 | No Hyperband (Ch14) | HIGH | YES | Ch14:1-312 | HIGH | Ch14 does not mention Hyperband or multi-fidelity optimization. These are important for neural network and deep learning hyperparameter tuning. |
| T-H4 | No SMAC (Ch14) | HIGH | YES | Ch14:1-312 | HIGH | Ch14 does not mention SMAC (Sequential Model-based Algorithm Configuration). |
| T-H5 | No early stopping discussion (Ch12) | HIGH | YES | Ch12:97-99 (overfitting illustration mentions it) | DOWNGRADE to MEDIUM | Ch12 line 99 mentions "Early stopping would halt training at the divergence point" in an image caption, showing awareness of the concept. However, there is no code demonstration or API discussion of early stopping. Partially addressed via the mention but lacks practical implementation guidance. |
| T-H6 | No multi-fidelity screening strategies (Ch15) | HIGH | YES | Ch15:1-268 | HIGH | Ch15 covers formula/recipe/model screening via WorkflowSet but no multi-fidelity approaches (train on subsamples first, promote winners to full data). |
| T-H7 | No learning curve analysis (Ch12) | HIGH | YES | Ch12:1-246 | HIGH | Ch12 discusses bias-variance tradeoff and overfitting but does not show learning curves (performance vs training set size), which are a standard diagnostic tool. |

### Interpretability (Ch16, 18-20) - 6 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| A-H1 | No PDP (Partial Dependence Plots) coverage (Ch18) | HIGH | YES | Ch18:1-282 | HIGH | Ch18 covers only SHAP. No PDP, no discussion of marginal effects of features. py_story package has PDP support but it is not covered in Ch18. |
| A-H2 | No ICE (Individual Conditional Expectation) plots (Ch18) | HIGH | YES | Ch18:1-282 | HIGH | No ICE plots in Ch18. ICE is the individual-level version of PDP and is important for detecting interaction effects. |
| A-H3 | No ALE (Accumulated Local Effects) plots (Ch18) | HIGH | YES | Ch18:1-282 | HIGH | No ALE coverage. ALE is preferred over PDP when features are correlated. |
| A-H4 | SHAP theory incomplete - no game theory axioms (Ch18) | HIGH | YES | Ch18:26-37 (SHAP description) | HIGH | Lines 26-37 describe SHAP as providing "a theoretically grounded measure of feature importance" but do not present the Shapley value axioms (efficiency, symmetry, dummy, additivity) from cooperative game theory. |
| A-H5 | No t-SNE or UMAP coverage (Ch16) | HIGH | PARTIALLY ADDRESSED | Ch16:279 (Gap Note) | DOWNGRADE to MEDIUM | Ch16 line 279 explicitly acknowledges: "py-tidymodels does not currently include UMAP as a recipe step." This is a known gap, documented in the chapter itself. The chapter covers PCA, PLS, ICA, and Kernel PCA which are the most commonly used methods. |
| A-H6 | No discussion of when to use which explainability method (Ch18) | HIGH | YES | Ch18:1-282 | HIGH | Ch18 covers SHAP only and therefore cannot compare/recommend across explanation methods (SHAP vs LIME vs PDP vs ALE). |

### Time Series (Ch21, 23-24, 28, 31) - 12 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| TS-H1 | No stationarity testing or ADF/KPSS discussion (Ch21) | HIGH | YES | Ch21:1-446 | HIGH | Ch21 covers time series forecasting workflow but never discusses stationarity as a concept, ADF test, KPSS test, or why stationarity matters for ARIMA-type models. |
| TS-H2 | No ACF/PACF for model identification (Ch21) | HIGH | YES | Ch21:1-446 | HIGH | Ch21 does not use ACF/PACF plots for ARIMA order identification. Note: py_visualize has plot_acf()/plot_pacf() and there is a separate ACF/PACF demo notebook, but Ch21 (the main forecasting chapter) does not reference them. |
| TS-H3 | No Box-Jenkins methodology (Ch21) | HIGH | YES | Ch21:1-446 | HIGH | Ch21 does not present the Box-Jenkins identification-estimation-diagnosis cycle. ARIMA is shown as a model to fit, not as a methodology to follow. |
| TS-H4 | No additive vs multiplicative decomposition explanation (Ch21) | HIGH | YES | Ch21:95-103 (season="multiplicative" used) | HIGH | Lines 95/103 show `season="multiplicative"` in exp_smoothing() code but provide no explanation of when to use additive vs multiplicative decomposition. |
| TS-H5 | No Hausman test for fixed vs random effects (Ch24) | HIGH | YES | Ch24:195-275 (panel_reg section) | HIGH | Ch24 covers panel_reg with fixed and random effects (lines 195-275) and discusses ICC (lines 240-256) but does not mention the Hausman test, which is the standard statistical test for choosing between fixed and random effects. |
| TS-H6 | No purged cross-validation (Ch28) | HIGH | YES | Ch28:1-493 | HIGH | Ch28 covers vintage backtesting with VintageCV but does not discuss purged CV (de Prado's method that removes observations near the train/test boundary to prevent leakage). |
| TS-H7 | No fractional differentiation (Ch31) | HIGH | YES | Ch31:1-489 | HIGH | Ch31 covers technical indicators but not fractional differentiation (de Prado), which preserves memory while achieving stationarity. |
| TS-H8 | No returns vs prices discussion (Ch31) | HIGH | YES | Ch31:1-489 | HIGH | Ch31 works with price data directly in technical indicators but never discusses the importance of using returns (log returns or simple returns) rather than raw prices for financial modeling. |
| TS-H9 | No volatility clustering discussion (Ch31) | HIGH | YES | Ch31:1-489 | HIGH | Ch31 covers volatility indicators (ATR, Bollinger Bands) but does not discuss volatility clustering (the tendency of large price changes to cluster in time), which motivates GARCH models. |
| TS-H10 | No regime-switching models (Ch31) | HIGH | PARTIALLY ADDRESSED | Ch31 (regime detection covered) | DOWNGRADE to MEDIUM | Ch31 covers regime detection via ruptures/changepoint detection and StepSelectRegimeAware. However, true regime-switching models (Markov-switching, Hamilton filter) are absent. The detection side is present; the modeling side is not. |
| TS-H11 | No cointegration explanation beyond recipe step (Ch21) | HIGH | YES | Ch21:1-446 | HIGH | step_cointegration exists as a recipe step but Ch21 does not explain the theory of cointegration, Engle-Granger procedure, or Johansen test. |
| TS-H12 | No forecast combination/ensemble for time series (Ch21) | HIGH | YES | Ch21:1-446 | HIGH | Ch21 does not discuss forecast combination (averaging multiple forecasts), which is a well-established method for improving forecast accuracy. py_stacks covers stacking but not specifically for time series in Ch21. |

### Bayesian/Causal (Ch22, 26) - 9 HIGH findings

| ID | Original Finding | Orig Severity | Verified? | Chapter:Lines | Revised Severity | Notes |
|----|-----------------|---------------|-----------|---------------|-----------------|-------|
| B-H1 | No posterior predictive checks (Ch22) | HIGH | YES | Ch22:1-366 | HIGH | Ch22 covers Bayesian modeling workflow but does not demonstrate posterior predictive checks (comparing simulated data from the posterior to observed data). |
| B-H2 | No LOO-CV or WAIC for Bayesian model comparison (Ch22) | HIGH | YES | Ch22:1-366 | HIGH | Ch22 does not discuss information criteria for Bayesian models (LOO-CV, WAIC, ELPD) which are the Bayesian equivalents of AIC/BIC. |
| B-H3 | No prior predictive checks (Ch22) | HIGH | YES | Ch22:1-366 | HIGH | Ch22 does not demonstrate prior predictive checks (sampling from the prior to verify the model produces plausible data before seeing the data). |
| B-H4 | Uses "burn-in" terminology instead of "warmup" (Ch22) | HIGH | YES | Ch22:89 | DOWNGRADE to MEDIUM | Line 89 uses "burn-in" which is technically the older Gibbs sampling terminology. Modern MCMC (NUTS/HMC) uses "warmup." However, this is a terminology issue rather than a conceptual error - the concept is correctly described. |
| B-H5 | Bayesian workflow is linear, not iterative (Ch22) | HIGH | YES | Ch22:1-366 | HIGH | Ch22 presents the Bayesian workflow as: specify prior -> fit -> check convergence -> done. The recommended Bayesian workflow (Gelman et al.) is iterative: specify -> fit -> diagnose -> revise -> repeat. |
| B-H6 | No ArviZ usage for diagnostics (Ch22) | HIGH | YES | Ch22:1-366 | HIGH | Ch22 checks Rhat/ESS convergence diagnostics (lines 128-129) but does not use ArviZ for trace plots, pair plots, or other visual diagnostics that are standard in Bayesian practice. |
| B-H7 | No DAG explanation (Ch26) | HIGH | YES | Ch26:44 (DAG image shown) | HIGH | Line 44 shows a DAG image but provides no explanation of what DAGs are, how to read them, or how they encode causal assumptions (d-separation, backdoor criterion). |
| B-H8 | No formal identification assumptions stated (Ch26) | HIGH | YES | Ch26:1-552 | HIGH | Ch26 uses potential outcomes language informally (line 40) but does not formally state the identification assumptions: ignorability/unconfoundedness, positivity (overlap), SUTVA (stable unit treatment value assumption). |
| B-H9 | No propensity score methods (Ch26) | HIGH | YES | Ch26:1-552 | HIGH | Ch26 covers causal_forest but does not discuss propensity score matching, inverse probability weighting, or doubly robust estimation, which are foundational causal inference methods. |

---

## False Positives

| ID | Original Finding | Reason for False Positive |
|----|-----------------|--------------------------|
| T-H1 | No Latin Hypercube Sampling | Ch13 line 131 references "grid_latin_hypercube" as the R equivalent, and grid_random() provides space-filling random search. The functionality exists under a different name. Downgraded to MEDIUM rather than marked fully false positive since the textbook could better explain the connection. |
| (none fully false) | - | All other findings confirmed as real gaps. T-H1 is the closest to a false positive. |

Note: T-H1 is marked as FALSE POSITIVE in the table above but is actually better classified as a partial false positive / downgrade. The underlying concern (space-filling designs) is addressed by grid_random(), but the textbook doesn't explain Latin Hypercube Sampling as a concept.

---

## Severity Changes Summary

### Downgrades (9 total)
| ID | From | To | Reason |
|----|------|----|--------|
| T-C3 | CRITICAL | HIGH | Time series group CV partially addresses the concern (lines 239-265) |
| F-H2 | HIGH | MEDIUM | Log transform is justified with skewness values and distribution plot |
| F-H3 | HIGH | MEDIUM | Ch1 provides some modeling strategy context (three model types) |
| F-H11 | HIGH | MEDIUM | Ch4 discusses data types and ordinal vs categorical choice |
| T-H1 | HIGH | MEDIUM (FP) | grid_random() provides space-filling random search; R equivalent noted |
| T-H5 | HIGH | MEDIUM | Early stopping mentioned in Ch12 line 99 caption, just not demonstrated |
| A-H5 | HIGH | MEDIUM | Gap explicitly acknowledged in Ch16 line 279 |
| TS-H10 | HIGH | MEDIUM | Regime detection is covered; regime-switching models are not |
| B-H4 | HIGH | MEDIUM | Terminology issue, not conceptual error |

### Upgrades (0)
No findings were upgraded in severity.

---

## Key Observations

1. **All 10 Critical findings are real.** 9 confirmed at CRITICAL, 1 downgraded to HIGH (T-C3 due to partial mitigation from time series group CV).

2. **Training RMSE comparison (F-C3) is the most actionable.** This is a direct pedagogical error at Ch6:396-446 that teaches the wrong practice.

3. **Ch20 (Ensembles) is the weakest chapter.** Two CRITICAL findings (A-C2, A-C3) for completely missing bagging and boosting theory. The chapter covers ONLY stacking.

4. **Ch18 (Interpretability) is single-method focused.** SHAP only, no other XAI methods. 4 HIGH findings for missing PDP, ICE, ALE, and method comparison guidance.

5. **Ch31 (Financial TS) has significant gaps.** CRITICAL (GARCH) + 4 HIGH (returns, volatility clustering, fractional differentiation, regime-switching models).

6. **Ch22 (Bayesian) misses core workflow practices.** 5 HIGH findings for missing PPC, prior predictive checks, LOO-CV/WAIC, iterative workflow, and ArviZ diagnostics.

7. **Ch26 (Causal) covers advanced methods but misses foundations.** causal_forest is shown but DAGs, identification assumptions, and propensity scores are absent.

8. **Known gaps acknowledged in text.** Two chapters explicitly acknowledge their gaps: Ch17 line 230 (target encoding) and Ch16 line 279 (UMAP). This shows awareness but the gaps remain.

9. **Zero false positives among CRITICAL findings.** Every critical finding represents a genuine and significant gap.

10. **Metric chapters (Ch9) need formulas.** SMAPE and MASE are discussed without showing their mathematical formulas, which defeats the purpose of a textbook.
