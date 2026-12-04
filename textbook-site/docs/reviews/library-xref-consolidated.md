# Consolidated Library Cross-Reference Audit Report (Revised)

**Date:** 2026-03-06
**Revision:** 2 (incorporates 5 verification/deepening iterations)
**Scope:** Two-part audit — textbook content quality + library implementation gaps
**Method:** 13 agents across 6 passes: 8 initial cross-reference agents + 5 verification/deepening agents
**Total findings:** 302 textbook + 74 library + 57 alignment = 433

---

## Executive Summary

Thirteen agents audited the py-tidymodels textbook (32 chapters + appendix) and core library (18 packages) against authoritative references including Hyndman's FPP, Harrell's Regression Modeling Strategies, Molnar's Interpretable ML, Gelman's Bayesian Workflow, de Prado's Advances in Financial ML, three Soledad Galli courses (Feature Engineering, Feature Selection, Hyperparameter Optimization), and multiple other books and courses.

**Key finding:** The textbook is strong on practical API usage but consistently weak on theoretical foundations and diagnostics. The library has excellent breadth (40 models, 120 recipe steps, 7 tuning methods) but has notable gaps in advanced tuning (TPE, Hyperband) and some recipe steps (target encoding, MICE).

**Major corrections from verification passes:**
1. **py_bayes LOO-CV, WAIC, and posterior predictive checks are ALL ALREADY IMPLEMENTED** across all 4 PyMC engines — the initial audit searched for standalone functions rather than checking inside engine methods
2. **py_story has ALE and ICE plots** — implemented in `ale_curves.py` and `relationship_plots.py`
3. **51 recipe steps exist but are not documented** in any textbook chapter — notably `step_log`, `step_boxcox`, `step_yeojohnson`
4. **T-C3 (group CV) downgraded** from CRITICAL to HIGH — `time_series_nested_cv` partially addresses group-aware CV
5. **8 HIGH findings downgraded** to MEDIUM after line-level verification
6. **Original library audit overcounted gaps by 38%** (claimed 16 HIGH, actually 10 genuinely missing)

---

## Methodology

### Pass 1: Initial Cross-Reference (8 agents)
| Agent | Scope | Findings |
|-------|-------|----------|
| textbook-foundations | Ch1-6 | 56 |
| textbook-recipes-metrics | Ch8-9, 17, 25 | 31 |
| textbook-tuning | Ch10-15 | 23 |
| textbook-advanced | Ch16, 18-20 | 31 |
| textbook-timeseries | Ch21, 23-24, 28, 31 | 50 |
| textbook-bayesian-causal | Ch22, 26 | 40 |
| library-core-audit | yardstick, recipes, tune, parsnip, rsample | 30 |
| library-advanced-audit | reconcile, bayes, interpret, stacks, workflows, causal | 49 |

### Pass 2: Verification & Deepening (5 agents)
| Agent | Scope | Method | Key Result |
|-------|-------|--------|------------|
| iter1-uncovered | Ch7, 27, 29, 30, 32, Appendix | Audit 6 missed chapters | 36 new findings |
| iter2-verify | All 10C + 58H findings | Line-level verification | 9 downgrades, 0 upgrades |
| iter3-code | 16 claimed library gaps | Source code grep/read | 5 features actually present |
| iter4-alignment | All recipe steps + metrics vs chapters | Systematic inventory | 51 hidden recipe steps |
| iter5-deep | Ch6, 18, 20, 21, 22, 26, 31 | Full re-read of 7 weakest chapters | 35 new findings |

---

## Part 1: Textbook Content Quality

### Revised Severity Distribution

| Source | Chapters | Critical | High | Medium | Low | Total |
|--------|----------|----------|------|--------|-----|-------|
| Foundations | Ch1-6 | 3 | 12 | 29 | 12 | 56 |
| Recipes & Metrics | Ch8-9, 17, 25 | 0 | 5 | 17 | 9 | 31 |
| Tuning | Ch10-15 | 3 | 5 | 11 | 4 | 23 |
| Advanced | Ch16, 18-20 | 2 | 5 | 16 | 8 | 31 |
| Time Series | Ch21, 23-24, 28, 31 | 1 | 11 | 22 | 16 | 50 |
| Bayesian & Causal | Ch22, 26 | 0 | 8 | 21 | 11 | 40 |
| *Uncovered chapters* | *Ch7, 27, 29, 30, 32, Appendix* | *0* | *11* | *18* | *7* | *36* |
| *Deep second pass* | *Ch6, 18, 20, 21, 22, 26, 31* | *0* | *12* | *16* | *7* | *35* |
| **Revised Total** | **All 32 + Appendix** | **9** | **74** | **146** | **73** | **302** |

*Note: First-pass counts reflect iter2 corrections (1 CRITICAL→HIGH, 8 HIGH→MEDIUM). Rows in italics are new from iterations 1 and 5.*

### All Critical Findings (9) — Verified with Line References

| ID | Chapter | Finding | Lines | Source |
|----|---------|---------|-------|--------|
xx| F-C1 | Ch3/Ch6 | **Linear regression assumptions never stated** — No mention of linearity, independence, homoscedasticity, normality of residuals | Ch3:1-396; Ch6:13 | Harrell |
xx| F-C2 | Ch5 | **Sample size requirements missing** — No guidance on minimum samples for reliable modeling | Ch5:288-301 | Harrell |
xx| F-C3 | Ch6 | **Training RMSE used to compare models** — Uses in-sample fit metrics instead of held-out evaluation. Caption explicitly says "Training RMSE across four models." | Ch6:396-446 | FPP, Harrell |
| T-C1 | Ch10 | **No stratified k-fold CV** — Critical for imbalanced classification tasks | Ch10:1-396 | HPO Course |
| T-C2 | Ch10/12 | **No nested CV** — The standard for unbiased model evaluation during HPO | Ch10:1-396; Ch12:1-246 | HPO Course |
xx| A-C1 | Ch18 | **No LIME coverage** — Only SHAP; missing the second most important local explanation method | Ch18:1-282 | Molnar, IML Course |
xx| A-C2 | Ch20 | **No bagging text explanation** — Lines 13-16 show images but ZERO explanatory text; chapter covers only stacking | Ch20:13-16 | Grokking ML, PMLE |
xx| A-C3 | Ch20 | **No boosting text explanation** — Same as A-C2; no gradient boosting theory, no sequential learning discussion | Ch20:13-16 | Grokking ML, PMLE |
xx| TS-C1 | Ch31 | **No GARCH/ARCH volatility models** — The most important financial TS model is entirely absent | Ch31:1-489 | Fin. Econometrics |

### Downgraded from Original Report

| ID | Original Severity | Revised | Reason |
|----|-------------------|---------|--------|
xx| T-C3 | CRITICAL | HIGH | `time_series_nested_cv` and `time_series_global_cv` partially address group-aware CV (Ch10:239-265) |
xx| F-H2 | HIGH | MEDIUM | Ch4 lines 62-86 justify log transform with skewness values and distribution plot |
xx| F-H3 | HIGH | MEDIUM | Ch1 lines 16-26 provide some modeling strategy context (three model types) |
| F-H11 | HIGH | MEDIUM | Ch4 lines 100-156 discuss data types and ordinal vs categorical choice |
xx| T-H1 | HIGH | MEDIUM | `grid_random()` provides space-filling random search; Ch13 line 131 references R equivalent |
xx| T-H5 | HIGH | MEDIUM | Early stopping mentioned in Ch12 line 99 caption (not demonstrated) |
xx| A-H5 | HIGH | MEDIUM | Gap explicitly acknowledged in Ch16 line 279 |
xx| TS-H10 | HIGH | MEDIUM | Regime detection covered; regime-switching models absent |
xx| B-H4 | HIGH | MEDIUM | "Burn-in" vs "warmup" is terminology issue, not conceptual error |

### High-Priority Findings by Theme (74 total)

#### Theory & Foundations (17 HIGH)
xx- **Ch3:** No multicollinearity discussion (F-H7), no feature importance concepts (F-H5), coefficient interpretation without caveats (F-H17), I() transformations without math (F-H12)
xx- **Ch5:** No data leakage conceptual framework, no sample size guidance, no cross-validation forward reference (F-H9), no class imbalance discussion (F-H10)
xx- **Ch6:** No diagnostic plots guidance, null model evaluation misleading (F-H15), no residual analysis (F-H18), no extrapolation warning (F-H19), no heteroscedasticity diagnosis (F-H6), no discussion of when linear models are appropriate (F-H13), adjusted R² not explained (F-H8), no train/test contamination warning during EDA (F-H16)
xx- **Ch6:** *[NEW]* No bias-variance tradeoff discussion anywhere in model comparison (D6-1)

#### Feature Engineering & Selection (5 HIGH)
xx- **Ch8:** No discussion of missing data mechanisms (MCAR/MAR/MNAR) (F-H4)
- **Ch17:** Target encoding absent (R-H4, explicitly acknowledged at line 230), WoE encoding absent (R-H5)
xx- **Ch25:** Feature selection theory gaps (no mRMR, no embedded methods discussion)
xx- **Ch9:** sMAPE contradicts FPP (R-H1), MASE formula missing (R-H2), no proper/improper scoring rules (R-H3)

#### Tuning & Hyperparameter Optimization (5 HIGH)
- **Ch14:** No TPE (T-H2), no SMAC (T-H4)
- **Ch14/15:** No Hyperband/Successive Halving (T-H3, T-H6)
- **Ch12:** No learning curve analysis (T-H7)

#### Interpretability (7 HIGH)
xx- **Ch18:** No PDP coverage (A-H1), no ICE plots (A-H2), no ALE plots (A-H3), SHAP theory incomplete — no game theory axioms (A-H4), no method comparison guidance (A-H6)
xx- **Ch18:** *[NEW]* SHAP axioms (efficiency, symmetry, dummy, additivity) never presented (D18-1), no warning about SHAP values with non-independent features (D18-4)

#### Time Series (13 HIGH)
xx- **Ch21:** No stationarity testing (TS-H1), no ACF/PACF for model identification (TS-H2), no Box-Jenkins methodology (TS-H3), no additive vs multiplicative explanation (TS-H4), no cointegration theory (TS-H11), no forecast combination (TS-H12)
xx- **Ch21:** *[NEW]* No forecast error decomposition or uncertainty discussion (D21-1)
xx- **Ch24:** No Hausman test (TS-H5)
xx- **Ch28:** No purged cross-validation (TS-H6)
xx- **Ch31:** No fractional differentiation (TS-H7), no returns vs prices (TS-H8), no volatility clustering (TS-H9)
xx- **Ch31:** *[NEW]* No look-ahead bias warning for financial indicators (D31-3)

#### Bayesian & Causal (10 HIGH)
xx- **Ch22:** No posterior predictive checks (B-H1), no LOO-CV/WAIC model comparison (B-H2), no prior predictive checks (B-H3), Bayesian workflow is linear not iterative (B-H5), no ArviZ diagnostics (B-H6)
xx- **Ch22:** *[NEW]* Prior predictive checks reinforced with deeper references (D22-1, D22-2, D22-3)
xx- **Ch26:** No DAGs/do-calculus (B-H7), no identification assumptions (B-H8), no propensity scores (B-H9)
- **Ch26:** *[NEW]* No SUTVA/consistency/no-interference assumptions (D26-1)

#### Uncovered Chapters (11 HIGH — NEW from iter1)
xx- **Ch7:** No sklearn Pipeline comparison (B7-1)
xx- **Ch27:** ALE/PDP theory absent from storytelling chapter (B27-1), SHAP theoretical foundation missing (B27-2), causal reasoning lacks formal framework (B27-3)
xx- **Ch29:** No experiment design guidance (B29-1), no concept drift vs data drift distinction (B29-2)
xx- **Ch30:** No visualization design principles (B30-1), ACF/PACF interpretation incomplete (B30-2)
xx- **Ch32:** No CI/CD for ML pipelines (B32-1), memory management/scaling absent (B32-2)
xx- **Appendix:** Missing TS model debugging entries (B-A-1)

#### Ensemble Theory (1 HIGH — NEW from iter5)
xx- **Ch20:** *[NEW]* No discussion of when stacking hurts / meta-learner overfitting (D20-1)

### Cross-Cutting Textbook Issues

xx1. **Theory-practice gap** (ALL chapters): Consistently prioritizes API usage over theoretical understanding. Readers learn *how* but not *why* or *when*.
xx2. **Diagnostics underemphasized** (Ch6, 21, 22, 24): Model fitting without adequate assumption checking or residual diagnostics.
3. **No mathematical foundations** (Ch6, 9, 21, 22, 23): Key formulas (Bayes' theorem, MASE, MinTrace, ARIMA backshift operator) are never shown.
xx4. **Missing "when to use what" guidance** (Ch8, 14, 17, 21): Methods presented without decision frameworks for choosing between alternatives.
xx5. **No chapter provides a "What Can Go Wrong" section** (DXC-2): Every chapter should note common pitfalls, but none do.
xx6. **No chapter links readers to diagnostic plots at point of need** (DXC-1): `py_visualize` has `plot_acf()`, `plot_pacf()`, `plot_residuals()`, `plot_decomposition()` but chapters that need these don't reference them.

---

## Part 2: Library Implementation Gap Analysis (Corrected)

### Revised Severity Distribution

| Agent | Packages | High | Medium | Low | Total |
|-------|----------|------|--------|-----|-------|
| Core Library | yardstick, recipes, tune, parsnip, rsample | 5 | 11 | 13 | 29 |
| Advanced Packages | reconcile, interpret, stacks, workflows, causal, docs | 5 | 19 | 21 | 45 |
| **Revised Total** | **All** | **10** | **30** | **34** | **74** |

*Note: Original audit reported 16 HIGH library gaps. After source code verification (iter3), 5 features were found to already exist and 1 was downgraded to partial. Revised count: 10 genuinely missing HIGH features.*

### Features Incorrectly Reported as Missing (iter3 corrections)

| Feature | Claimed Missing From | Actually Present In | Evidence |
|---------|---------------------|---------------------|----------|
xx| **LOO-CV (PSIS)** | py_bayes | All 4 PyMC engines | `az.loo(trace, scale="deviance")` at `pymc_linear_reg.py:665`, `pymc_hierarchical.py:902`, `pymc_logistic.py:575`, `pymc_poisson.py:568` |
xx| **WAIC** | py_bayes | All 4 PyMC engines | `az.waic(trace, scale="deviance")` at `pymc_linear_reg.py:664`, `pymc_hierarchical.py:901`, `pymc_logistic.py:574`, `pymc_poisson.py:567` |
xx| **Posterior predictive** | py_bayes | All regression engines | `predict(type="predictive")` samples posterior predictive with observation noise. `pymc_linear_reg.py:456-479` |
xx| **ALE plots** | py_interpret | py_story | Full implementation in `py_story/analysis/ale_curves.py` with `compute_ale()`, `compute_ale_all_features()`, `plot_ale()` |
xx| **ICE plots** | py_interpret | py_story | Implemented in `py_story/visualizations/relationship_plots.py:332` (`create_ice_plot()`) and `py_story/analysis/relationships.py:228` |

### P0: Genuinely Missing High-Impact Features (10)

#### py_recipes — Missing Steps
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
xx| **Target encoding** (step_target_encode) | FE-Course, FE-Cookbook | Low | Most commonly used for high-cardinality categoricals; wrap sklearn 1.3+ TargetEncoder (~50 lines) |
xx| **MICE imputation** (step_impute_mice) | FE-Course, FE-Cookbook | Low | Multivariate chained equations; wrap sklearn IterativeImputer (~50 lines) |
xx| **WoE encoding** (step_woe) | FE-Course, FE-Cookbook | Medium | Critical for credit scoring/finance; needs category_encoders or custom (~100 lines) |

#### py_tune — Missing Methods
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
| **TPE** (tune_tpe) | HPO Course | Medium | Default in Optuna/Hyperopt; often more efficient than GP for high-dim (~300 lines) |
| **Hyperband** (tune_hyperband) | HPO Course | Medium | Multi-fidelity early-stopping; state-of-the-art for efficient HPO (~200 lines) |

#### py_yardstick — Missing Metrics
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
xx| **RMSSE** | FPP, FC-Course | Low | M5 competition primary metric (~20 lines) |
xx| **WAPE** | FPP, FC-Course | Low | Weighted absolute percentage error; standard in retail/supply chain (~15 lines) |

#### py_interpret — Missing Methods
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
xx| **LIME** | Molnar Ch5, IML Course | Medium | Second most important local explanation method after SHAP (~200 lines) |

#### py_reconcile — Missing Methods
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
xx| **Temporal reconciliation** | Advanced Reconciliation book | High | Reconcile across temporal aggregation levels (~500+ lines) |

#### py_rsample — Missing Methods
| Feature | Reference | Effort | Notes |
|---------|-----------|--------|-------|
xx| **Group k-fold CV** (group_vfold_cv) | HPO Course | Low | General (non-temporal) group CV; wrap sklearn GroupKFold (~30 lines). Note: `time_series_nested_cv` provides group-aware TS CV but not standard group k-fold. |

### P1: Medium-Priority Gaps (30)

| Package | Feature | Notes |
|---------|---------|-------|
xx| py_recipes | Count/frequency encoding | Common for categoricals |
xx| py_recipes | Robust scaling (RobustScaler) | Median/IQR based, outlier-resistant |
xx| py_recipes | MaxAbs scaling | Preserves sparsity |
xx| py_recipes | mRMR feature selection | Min redundancy, max relevance |
xx| py_recipes | Recursive Feature Addition (RFA) | Forward counterpart to RFE |
| py_recipes | Deduplicate columns step | Remove identical columns |
| py_yardstick | Calibration metrics (ECE) | Expected Calibration Error |
| py_yardstick | Brier Skill Score | Relative to climatological reference |
xx| py_yardstick | Adjusted R-squared | Commonly used; exists in library but not in metrics API |
xx| py_tune | SMAC | Random forest surrogate for Bayesian optimization |
xx| py_parsnip | NNAR model | Neural network autoregression with auto lag selection |
xx| py_bayes | Model comparison (az.compare) | LOO/WAIC comparison across models (individual LOO/WAIC exist but not comparison wrapper) |
xx| py_bayes | Prior predictive sampling (API) | Engines compute it but no user-facing workflow API |
xx| py_interpret | Surrogate models (global) | Fit interpretable model to approximate black box |
xx| py_interpret | Permutation importance (standalone) | As interpretability tool, not just selection |
xx| py_stacks | Enforce out-of-fold predictions | No validation that predictions are OOF; `_prepare_meta_features()` accepts any DataFrame |
xx| py_reconcile | Probabilistic reconciliation | Reconcile prediction intervals, not just point |
xx| py_causal | Propensity score methods (IPW, matching) | Fundamental causal inference tools |
xx| py_causal | Instrumental variables (2SLS) | Handles unmeasured confounding |

### Implementation Issues Found (6)

| ID | Package | Issue | Severity |
|----|---------|-------|----------|
xx| B-I1 | py_bayes | Default priors too wide (Normal(0,10) intercept; Gelman recommends ~2.5 for standardized data) | Medium |
xx| B-I2 | py_bayes | ESS extraction fragile (indexes array instead of using az.ess(method="bulk/tail")) | Low |
xx| R-I1 | py_reconcile | TopDown assumes single root (`base_forecasts[0]`); fails on grouped hierarchies | Medium |
xx| S-I1 | py_stacks | No enforcement of out-of-fold predictions for meta-learner training | Medium |
| Y-I1 | py_yardstick | sMAPE docstring missing FPP's explicit recommendation against using sMAPE | Low |
xx| I-D2 | py_interpret / py_story | Overlapping but undocumented interpretability features (PDP, ICE, ALE in story but not interpret) | Low |

---

## Part 3: Textbook-Library Alignment Gaps (iter4)

### Hidden Library Capabilities Not Documented in Any Chapter

The library defines ~120 recipe step methods. Of these, **51 are never mentioned in any textbook chapter**. The most impactful gaps:

#### HIGH — Standard transformations that should be in Ch8
| Step | What It Does | Notes |
|------|-------------|-------|
xx| `step_log` | Log transform | Basic, widely used; fundamental preprocessing |
xx| `step_boxcox` | Box-Cox power transform | Standard approach for normalizing distributions |
xx| `step_yeojohnson` | Yeo-Johnson transform (handles negatives) | More general than Box-Cox |

#### MEDIUM — Useful capabilities
| Step | What It Does | Category |
|------|-------------|----------|
xx| `step_best_lag` | Auto-select best lag | Time series |
xx| `step_deseasonalize` | Remove seasonal component | Time series |
xx| `step_detrend` | Remove trend component | Time series |
xx| `step_fractional_diff` | Fractional differencing | Financial TS |
xx| `step_select_elastic_net` | Elastic net path selection | Feature selection |
xx| `step_select_lasso` | Lasso path selection | Feature selection |
xx| `step_discretize` | Binning continuous variables | Encoding |
xx| `step_winsorizer` | Winsorize extreme values | Outlier handling |
xx| `step_lincomb` | Remove linear combinations | Filtering |
xx| `step_select_lofo` | Leave-One-Feature-Out | Feature selection |
xx| `step_select_univariate` | Univariate screening | Feature selection |

#### Hidden Metrics (4 — LOW priority)
| Metric | Notes |
|--------|-------|
xx| `adjusted_r_squared` | Most notable omission; commonly used in practice |
xx| `rsq_trad` | Traditional R² formula |
| `bal_accuracy` | Balanced accuracy (mean of per-class recalls) |
xx| `quantile_score` | Quantile regression scoring |

### Overall Alignment Assessment

| Aspect | Coverage | Notes |
|--------|----------|-------|
| Import paths | 100% correct | All `from py_*` imports resolve |
| Function signatures | 100% correct | Parameter names, types, defaults match |
| Return value patterns | 100% correct | DataFrame columns, metric formats match |
| Deprecated API usage | 0 instances | `sarimax_reg`, old `step_select_*` properly avoided |
| Models documented | 40/40 | Complete coverage in Ch6 reference table |
| Engines documented | 43/43 | All covered by name or model+backend |
| Tune methods documented | 7/7 | Across Ch10, 13, 14 |
| rsample functions | 6/6 | Used in appropriate chapters |
| py_visualize plots | 11/11 | Demonstrated in Ch30 |
| py_backtest visualizations | 11/11 | Shown in Ch28 |

---

## Documentation Discrepancies (22)

| ID | Location | Issue |
|----|----------|-------|
| CM-1 | CLAUDE.md | Test file count stale (says 242, guides say 288) |
| CM-2 | CLAUDE.md | py_causal description minimal (misses T/S/X-Learner, ATE/CATE, diagnostics) |
| CM-3 | CLAUDE.md | py_bayes described as if LOO/WAIC/PPC missing — they are actually implemented |
xx| CM-4 | CLAUDE.md | py_interpret framed as comprehensive but only SHAP (ALE/ICE in py_story, not py_interpret) |
xx| CM-5 | CLAUDE.md | py_reconcile limitations not stated (no temporal, cross-temporal, probabilistic) |
xx| Q-1 | GETTING_STARTED | Test file count inconsistent with CLAUDE.md |
xx| Q-2 | quickstart/ | No Bayesian modeling quickstart guide |
xx| Q-3 | quickstart/ | No causal inference quickstart guide |
xx| Q-4 | quickstart/ | No reconciliation quickstart guide |
xx| Q-5 | quickstart/ | No stacking quickstart guide |
xx| Q-6 | quickstart/ | No interpretability quickstart guide |
xx| R-D1 | CLAUDE.md | "5 reconciliation methods" undercounts (6+ effective with MinTrace variants) |
xx| R-D2 | CLAUDE.md | Temporal reconciliation gap not mentioned |
xx| I-D1 | CLAUDE.md | py_interpret described as comprehensive but missing LIME/surrogates |
xx| S-D1 | CLAUDE.md | No OOF warning for stacking candidates |
xx| C-D1 | CLAUDE.md | py_causal features underdocumented |
xx| C-D3 | quickstart/ | No causal inference quickstart despite substantial functionality |

---

## Top 20 Priority Actions (Revised)

### Textbook Fixes (Content)

| # | Action | Chapters | Severity | Effort |
|---|--------|----------|----------|--------|
| 1 | **Add linear regression assumptions section** with diagnostics checklist | Ch6 | CRITICAL | Medium |
| 2 | **Add bagging and boosting theory text** alongside existing diagrams | Ch20 | CRITICAL | Medium |
| 3 | **Add LIME section** to interpretability chapter | Ch18 | CRITICAL | Medium |
| 4 | **Add GARCH/volatility modeling section** to financial TS chapter | Ch31 | CRITICAL | High |
| 5 | **Add nested CV, stratified CV, group CV** with decision framework | Ch10 | CRITICAL | Medium |
| 6 | **Add Box-Jenkins methodology and stationarity testing** | Ch21 | HIGH | Medium |
| 7 | **Add ACF/PACF interpretation rules** (AR/MA identification patterns) | Ch21, Ch30 | HIGH | Low |
| 8 | **Add posterior predictive checks and prior predictive checks** — the library already supports these; the textbook just doesn't show them | Ch22 | HIGH | Medium |
| 9 | **Add DAG explanation, identification assumptions, and propensity scores** | Ch26 | HIGH | Medium |
| 10 | **Add TPE, Hyperband, and early stopping** to tuning chapters | Ch12-15 | HIGH | Medium |
| 11 | **Add `step_log`, `step_boxcox`, `step_yeojohnson`** to Ch8 reference table — these fundamental transformations exist but are not documented | Ch8 | HIGH | Low |
| 12 | **Add bias-variance tradeoff discussion** to model comparison section | Ch6 | HIGH | Low |

### Library Implementations

| # | Action | Package | Severity | Effort |
|---|--------|---------|----------|--------|
| 13 | **Add step_target_encode** wrapping sklearn TargetEncoder | py_recipes | HIGH | Low |
| 14 | **Add step_impute_mice** wrapping sklearn IterativeImputer | py_recipes | HIGH | Low |
| 15 | **Add LIME** to py_interpret | py_interpret | HIGH | Medium |
| 16 | **Add tune_tpe** wrapping Optuna TPESampler | py_tune | HIGH | Medium |
| 17 | **Add tune_hyperband** wrapping sklearn HalvingGridSearchCV | py_tune | HIGH | Medium |
| 18 | **Add rmsse() and wape()** metrics | py_yardstick | HIGH | Low |
| 19 | **Add group_vfold_cv** wrapping sklearn GroupKFold | py_rsample | HIGH | Low |
| 20 | **Document ALE/ICE in py_interpret** or create clear cross-reference to py_story | py_interpret/py_story | MEDIUM | Low |

*Note: Actions 13-14 (LOO-CV, WAIC, PPC) and 16 (ALE/ICE) from the original report were REMOVED because these features already exist in the library.*

---

## Strengths Confirmed by Audit

The audit confirmed many areas where the textbook and library are strong:

1. **Model breadth** — 40 models across statistical, ML, and time series families exceeds most frameworks
2. **Feature selection depth** — 120 recipe steps with exceptional FS coverage (Boruta, SHAP, permutation, genetic, ensemble, regime-aware) exceeds all references
3. **Time series CV** — Expanding/rolling window, lag/gap, skip parameters correctly implement all backtesting variants from FC-Course
4. **Racing methods** — tune_race_anova and tune_race_win_loss are distinctive features not found in most frameworks
5. **Conformal prediction** — Ch19 rated strongest chapter in audit; technically correct and well-structured
6. **Hybrid models** — arima_boost, prophet_boost are unique strengths
7. **Workflow composability** — Dual-path architecture, nested/global fitting, reconciliation integration exceed R tidymodels
8. **SHAP implementation** — Correct auto-selection of explainers, interaction values, per-group SHAP
9. **Quantile regression** — XGBoost/LightGBM quantile support properly implemented
10. **MASE formula** — Verified correct per Hyndman (FPP) with proper seasonal period support
11. **All import paths correct** — Every `from py_*` import resolves to an actual module/function
12. **All function signatures match** — Parameter names, types, and defaults are accurate
13. **No deprecated API usage** — `sarimax_reg`, old `step_select_*` names properly avoided
14. **Bayesian diagnostics stronger than initially reported** — LOO-CV, WAIC, PPC all implemented across all 4 PyMC engines
15. **ALE and ICE already implemented** — py_story provides full ALE and ICE implementations

---

## Weakest Chapters (by finding density)

| Rank | Chapter | CRITICAL | HIGH | Total | Primary Issue |
|------|---------|----------|------|-------|---------------|
| 1 | Ch6: Fitting Models | 1 | 7 | 20+ | Theory-practice gap; uses training metrics |
| 2 | Ch31: Financial TS | 1 | 7 | 15+ | Missing core financial concepts (GARCH, returns) |
| 3 | Ch22: Bayesian | 0 | 8 | 15+ | Missing standard workflow practices (PPC, LOO) |
| 4 | Ch18: Interpretability | 1 | 7 | 14+ | SHAP-only; no PDP/ICE/ALE/LIME |
| 5 | Ch20: Ensembles | 2 | 2 | 10+ | Missing bagging/boosting theory entirely |
| 6 | Ch26: Causal | 0 | 5 | 12+ | Advanced methods without foundations |
| 7 | Ch21: Forecasting | 0 | 7 | 14+ | Missing Box-Jenkins, stationarity, ACF/PACF |

---

## Individual Report Index

| Report | Agent | Pass | File |
|--------|-------|------|------|
| Foundations (Ch1-6) | textbook-foundations | 1 | `library-xref-foundations.md` |
| Recipes & Metrics (Ch8-9, 17, 25) | textbook-recipes-metrics | 1 | `library-xref-recipes-metrics.md` |
| Tuning (Ch10-15) | textbook-tuning | 1 | `library-xref-tuning.md` |
| Advanced (Ch16, 18-20) | textbook-advanced | 1 | `library-xref-advanced.md` |
| Time Series (Ch21, 23-24, 28, 31) | textbook-timeseries | 1 | `library-xref-timeseries.md` |
| Bayesian & Causal (Ch22, 26) | textbook-bayesian-causal | 1 | `library-xref-bayesian-causal.md` |
| Core Library | library-core-audit | 1 | `library-xref-core-audit.md` |
| Advanced Packages | library-advanced-audit | 1 | `library-xref-advanced-audit.md` |
| Uncovered Chapters (Ch7, 27, 29, 30, 32, Appendix) | iter1-uncovered | 2 | `library-xref-iter1-uncovered.md` |
| Verification of C/H Findings | iter2-verify | 2 | `library-xref-iter2-verification.md` |
| Library Gap Code Verification | iter3-code | 2 | `library-xref-iter3-code-verify.md` |
| Textbook-Library Alignment | iter4-alignment | 2 | `library-xref-iter4-alignment.md` |
| Deep Second Pass on Weakest Chapters | iter5-deep | 2 | `library-xref-iter5-deep-dive.md` |
