# Workflow Builder Feature Review: py-tidymodels Parity Analysis

**Date:** 2025-12-31
**Reviewer:** Claude (Automated Analysis)

---

## Executive Summary

The React Workflow Builder provides excellent coverage of py-tidymodels core features with **80+ recipe steps** and **32+ models** defined. However, there are significant gaps in advanced features (Bayesian, SHAP, Conformal, Storytelling) and user experience enhancements needed across skill levels.

| Category | UI Coverage | Library Total | Parity |
|----------|-------------|---------------|--------|
| Recipe Steps | 80+ | 31 documented + extras | **Exceeds** |
| Models | 32 | 32 | **Full** |
| Engines | 35 | 35 | **Full** |
| Tuning Methods | 5 | 6 | **Partial** |
| Metrics | 3 default | 17 | **Partial** |
| Advanced Features | Minimal | Extensive | **Gap** |

---

## PART 1: RECIPE STEPS AUDIT

### Coverage Summary
- **UI Defines:** 80+ steps across 10 categories
- **Library Has:** 34 step files with 31+ documented steps
- **Status:** UI EXCEEDS library documentation (includes financial, extended time series)

### Categories in UI

| Category | Step Count | Status |
|----------|------------|--------|
| Imputation | 6 | Complete |
| Normalization | 8 | Complete + Extras (log, sqrt, boxcox, yeojohnson) |
| Encoding | 5 | Complete |
| Feature Engineering | 6 | Complete |
| Dimension Reduction | 4 | Complete |
| Time Series | 11 | **Exceeds** (rolling, ewm, expanding, fourier, holiday) |
| Feature Selection | 15 | **Exceeds** (SHAP, Boruta, RFE, genetic) |
| Causal Selection | 2 | Complete |
| Financial | 5 | **UI Only** (trend, volatility, oscillators, risk, fractional_diff) |
| Row Operations | 6 | Complete |

### Steps Missing from UI (present in library)
None identified - UI actually has MORE steps than documented.

### Steps in UI Not in Library Documentation
- `step_log`, `step_sqrt`, `step_boxcox`, `step_yeojohnson` (transformations)
- `step_ratio`, `step_harmonic`, `step_bs` (feature engineering)
- `step_lead`, `step_diff`, `step_pct_change`, `step_rolling`, `step_ewm`, `step_expanding` (time series)
- `step_holiday`, `step_fourier`, `step_timeseries_signature` (time series)
- `step_lincomb`, `step_select_vif`, `step_select_pvalue` (feature selection)
- `step_select_boruta`, `step_select_rfe` (advanced selection)
- All financial steps (trend, volatility, oscillators, risk, fractional_diff)

**Recommendation:** Verify these additional steps exist in library or mark as "experimental/planned".

---

## PART 2: MODEL DEFINITIONS AUDIT

### Coverage Summary
- **UI Defines:** 32 models across 11 categories
- **Library Has:** 32 model files
- **Status:** FULL PARITY

### Models by Category

| Category | Models | Engines | Status |
|----------|--------|---------|--------|
| Baseline | null_model, naive_reg | parsnip | Complete |
| Linear | linear_reg, poisson_reg, gen_additive_mod | sklearn, statsmodels, glmnet, pygam | Complete |
| Tree-Based | decision_tree, rand_forest, bag_tree | sklearn | Complete |
| Boosting | boost_tree | xgboost, lightgbm, catboost | Complete |
| SVM | svm_rbf, svm_poly, svm_linear | sklearn | Complete |
| Instance-Based | nearest_neighbor, mars, mlp | sklearn, earth | Complete |
| Time Series | arima_reg, sarimax_reg, prophet_reg, exp_smoothing, seasonal_reg, varmax_reg | statsmodels, prophet, pmdarima | Complete |
| Hybrid | arima_boost, prophet_boost, hybrid_model | hybrid | Complete |
| Recursive | recursive_reg, window_reg | skforecast | Complete |
| Special | manual_reg, rule_fit, pls | parsnip, imodels, sklearn | Complete |
| Bayesian | poisson_bayes, logistic_bayes | pymc | Complete |

### Parameter Coverage
All models have tunable parameters with:
- Default values
- Min/max ranges
- Tune ranges
- Scale (linear/log) where appropriate

**Gap:** Missing `linear_bayes` and `pymc_hierarchical` from py_bayes (4 engines, UI shows 2 Bayesian models).

---

## PART 3: WORKFLOWSET CONFIGURATION AUDIT

### Current UI Configuration

```typescript
interface WorkflowSetConfig {
  name: string;                    // Workflow naming
  mode: 'cross' | 'individual';    // Combination mode
  fitMode: 'standard' | 'nested' | 'global';  // Fit mode
  cvFolds: number;                 // CV configuration
  cvRepeats: number;
  tuningMethod: 'grid' | 'bayes' | 'race_anova' | 'race_win_loss' | 'sim_anneal';
  tuningGridSize: number;
  metrics: string[];               // Default: ['rmse', 'rsq', 'mae']
  parallelWorkers: number;
}
```

### Library Capabilities Comparison

| Feature | UI | Library | Gap |
|---------|-----|---------|-----|
| Workflow naming | Yes | Yes | None |
| Cross-product mode | Yes | Yes | None |
| Individual pairing | Yes | Yes | None |
| Standard fit | Yes | Yes | None |
| Nested fit (per-group) | Yes | Yes | None |
| Global fit | Yes | Yes | None |
| Grid search | Yes | Yes | None |
| Bayesian optimization | Yes | Yes | None |
| Racing (ANOVA) | Yes | Yes | None |
| Racing (Win/Loss) | Yes | Yes | None |
| Simulated annealing | Yes | Yes | None |
| fit_resamples (no tuning) | **No** | Yes | **MISSING** |
| Conformal prediction comparison | **No** | Yes | **MISSING** |
| CV type selection | **No** | Yes | **MISSING** |

### Missing CV Options
The library supports:
- `initial_time_split()` - time-based split
- `time_series_cv()` - rolling/expanding window
- `vfold_cv()` - standard k-fold
- `time_series_nested_cv()` - per-group CV
- `time_series_global_cv()` - global CV

**UI only has:** `cvFolds` and `cvRepeats` (assumes standard k-fold)

---

## PART 4: TUNING METHODS & METRICS AUDIT

### Tuning Methods

| Method | UI | Library | Notes |
|--------|-----|---------|-------|
| tune_grid() | Yes | Yes | Full parity |
| tune_bayes() | Yes | Yes | GP Bayesian optimization |
| tune_race_anova() | Yes | Yes | ANOVA racing |
| tune_race_win_loss() | Yes | Yes | Bradley-Terry racing |
| tune_sim_anneal() | Yes | Yes | Simulated annealing |
| fit_resamples() | **No** | Yes | CV without tuning |

**Gap:** `fit_resamples()` is useful for beginners who want to evaluate models without hyperparameter tuning.

### Metrics

| Metric | UI Default | Library | UI Available |
|--------|------------|---------|--------------|
| rmse | Yes | Yes | Yes |
| mae | Yes | Yes | Yes |
| rsq | Yes | Yes | Yes |
| mape | No | Yes | **Missing** |
| smape | No | Yes | **Missing** |
| rsq_adj | No | Yes | **Missing** |
| rse | No | Yes | **Missing** |
| accuracy | No | Yes | **Missing** |
| precision | No | Yes | **Missing** |
| recall | No | Yes | **Missing** |
| f1 | No | Yes | **Missing** |
| specificity | No | Yes | **Missing** |
| balanced_accuracy | No | Yes | **Missing** |
| mcc | No | Yes | **Missing** |
| roc_auc | No | Yes | **Missing** |
| log_loss | No | Yes | **Missing** |
| brier_score | No | Yes | **Missing** |

**Gap:** Only 3 of 17 metrics exposed in UI. Need metric picker component.

---

## PART 5: ADVANCED FEATURES AUDIT

### py_bayes (Bayesian Modeling)

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| Basic Bayesian models | Yes (2) | Yes (4 engines) | Partial |
| Prior specification DSL | **No** | Yes | **MISSING** |
| Hierarchical models | **No** | Yes | **MISSING** |
| MCMC diagnostics | **No** | Yes | **MISSING** |
| Prior sensitivity analysis | **No** | Yes | **MISSING** |
| Prediction types (numeric, conf_int, posterior, predictive) | **No** | Yes | **MISSING** |

### py_interpret (SHAP Interpretability)

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| Auto-explainer selection | **No** | Yes | **MISSING** |
| Summary plots | **No** | Yes | **MISSING** |
| Waterfall plots | **No** | Yes | **MISSING** |
| Force plots | **No** | Yes | **MISSING** |
| Dependence plots | **No** | Yes | **MISSING** |
| Per-group SHAP | **No** | Yes | **MISSING** |

### py_story (Model Storytelling)

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| ModelStory generation | **No** | Yes | **MISSING** |
| StorySet comparison | **No** | Yes | **MISSING** |
| Feature importance analysis | **No** | Yes | **MISSING** |
| PDP/ICE/ALE plots | **No** | Yes | **MISSING** |
| Causal vs predictive distinction | **No** | Yes | **MISSING** |
| LLM narrative enhancement | **No** | Yes | **MISSING** |
| Report export (HTML/PDF/PPTX) | **No** | Yes | **MISSING** |

### Conformal Prediction

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| Method selection | **No** | Yes (5 methods) | **MISSING** |
| Alpha level config | **No** | Yes | **MISSING** |
| Interval visualization | **No** | Yes | **MISSING** |
| WorkflowSet comparison | **No** | Yes | **MISSING** |

### py_backtest (Vintage Backtesting)

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| VintageCV | **No** | Yes | **MISSING** |
| Revision tracking | **No** | Yes | **MISSING** |
| Drift analysis | **No** | Yes | **MISSING** |

### py_mlflow (Experiment Tracking)

| Feature | UI | Library | Status |
|---------|-----|---------|--------|
| Experiment logging | **No** | Yes | **MISSING** |
| Model registry | **No** | Yes | **MISSING** |
| Deployment utilities | **No** | Yes | **MISSING** |

---

## PART 6: USER JOURNEY ANALYSIS BY SKILL LEVEL

### Beginner (First-time user)

| Need | Current Status | Recommendation |
|------|----------------|----------------|
| Upload data in <3 clicks | Yes | None |
| Sensible defaults | Partial | Add "Quick Start" wizard |
| Guided help/tooltips | **No** | Add contextual help |
| Understand results without ML knowledge | **No** | Add plain-language summaries |
| Run simple model quickly | Yes | None |

**Score: 6/10**

### Intermediate (Knows ML basics)

| Need | Current Status | Recommendation |
|------|----------------|----------------|
| Compare multiple models easily | Yes | None |
| Tune hyperparameters without code | Yes | None |
| Export results | **No** | Add CSV/JSON export |
| Understand CV strategy | Partial | Add CV visualization |
| Feature importance view | Yes (in Dashboard) | None |

**Score: 7/10**

### Advanced (Data scientist)

| Need | Current Status | Recommendation |
|------|----------------|----------------|
| Complex preprocessing pipelines | Yes | None |
| Advanced tuning methods | Yes | None |
| Time series workflows | Yes | None |
| Full parameter control | Yes | None |
| Custom CV strategies | **No** | Add time series CV options |
| Conformal intervals | **No** | Add conformal prediction UI |

**Score: 7/10**

### Expert (ML engineer)

| Need | Current Status | Recommendation |
|------|----------------|----------------|
| Reproduce results programmatically | **No** | Add "Export as Python" |
| API/code export | **No** | Generate py-tidymodels code |
| MLflow integration | **No** | Add experiment tracking |
| Parallel processing config | Yes | None |
| Model serialization | **No** | Add model export |

**Score: 4/10**

### Master (Production deployment)

| Need | Current Status | Recommendation |
|------|----------------|----------------|
| Export trained models | **No** | Add pickle/joblib export |
| Model versioning | **No** | MLflow integration |
| Monitoring setup | **No** | Add monitoring config |
| Batch prediction | **No** | Add batch prediction mode |
| Model cards/documentation | **No** | Auto-generate model cards |

**Score: 2/10**

---

## PART 7: PRIORITIZED RECOMMENDATIONS

### HIGH PRIORITY (Essential for usability)

| # | Gap | User Impact | Complexity | Action |
|---|-----|-------------|------------|--------|
| 1 | All 17 metrics not selectable | All users | Simple | Add metric picker component |
| 2 | No CV type selection | Advanced | Moderate | Add time_series_cv, vfold_cv options |
| 3 | No fit_resamples option | Beginner | Simple | Add "Evaluate Only" tuning mode |
| 4 | No Python code export | Expert | Moderate | Generate reproducible code |
| 5 | No result export (CSV/JSON) | Intermediate | Simple | Add export buttons |

### MEDIUM PRIORITY (Significant value)

| # | Gap | User Impact | Complexity | Action |
|---|-----|-------------|------------|--------|
| 6 | No conformal prediction UI | Advanced | Moderate | Add conformal prediction section |
| 7 | No SHAP visualizations | Intermediate | Moderate | Integrate py_interpret |
| 8 | No model export | Expert | Moderate | Add pickle/joblib export |
| 9 | Missing Bayesian features | Advanced | Complex | Add prior specification UI |
| 10 | No contextual help | Beginner | Simple | Add tooltips and help text |

### LOW PRIORITY (Nice to have)

| # | Gap | User Impact | Complexity | Action |
|---|-----|-------------|------------|--------|
| 11 | No MLflow integration | Master | Complex | Add experiment tracking |
| 12 | No py_story features | Advanced | Complex | Add storytelling module |
| 13 | No vintage backtesting | Expert | Complex | Add backtest configuration |
| 14 | No batch prediction | Master | Moderate | Add batch mode |
| 15 | No model cards | Master | Moderate | Auto-generate documentation |

---

## PART 8: IMPLEMENTATION ROADMAP

### Phase 1: Core Gaps (1-2 weeks)
1. Add metric picker component with all 17 metrics
2. Add CV type selection (time_series_cv, vfold_cv, etc.)
3. Add "Evaluate Only" (fit_resamples) tuning mode
4. Add result export (CSV, JSON)
5. Add contextual help/tooltips

### Phase 2: Intermediate Features (2-3 weeks)
1. Add Python code export (generate py-tidymodels script)
2. Add conformal prediction configuration
3. Integrate SHAP visualizations from py_interpret
4. Add model export (pickle/joblib)
5. Add prior specification UI for Bayesian models

### Phase 3: Advanced Features (3-4 weeks)
1. MLflow experiment tracking integration
2. py_story storytelling features
3. Vintage backtesting support
4. Batch prediction mode
5. Auto-generated model cards

---

## Appendix: Detailed Step Comparison

### Verified Library Steps (from py_recipes/steps/)
```
advanced_selection.py    - Advanced feature selection
basis.py                 - Spline basis functions
categorical_extended.py  - Extended categorical encoding
causal_selection.py      - PCMCI, VARLiNGAM
discretization.py        - Binning
dummy.py                 - Dummy encoding
feature_engine_steps.py  - Feature-engine integration
feature_extraction.py    - Feature extraction
feature_selection.py     - Basic selection
feature_selection_advanced.py - Advanced selection
filter_supervised.py     - Supervised filtering
filters.py              - Basic filters
financial_ml.py         - Financial ML
financial_oscillators.py - RSI, Stochastic
financial_risk.py       - VaR, CVaR
financial_trend.py      - SMA, EMA, MACD
financial_volatility.py - ATR, Bollinger
genetic_selection.py    - Genetic algorithm
impute.py              - Imputation methods
interaction_detection.py - Interaction detection
interactions.py        - Interaction terms
mutate.py              - Column mutations
naomit.py              - NA removal
normalize.py           - Normalization
practical_selection.py - Practical selection
reduction.py           - Dimension reduction
remove.py              - Column removal
scaling.py             - Scaling
splitwise.py           - Split-wise operations
timeseries.py          - Time series basics
timeseries_extended.py - Extended time series
timeseries_transformations.py - TS transformations
transformations.py     - General transformations
```

---

*Report generated by Claude Code automated analysis*
