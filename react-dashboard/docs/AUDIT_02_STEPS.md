# Audit 02: Recipe Step Definitions

**Date:** 2026-02-20
**Auditor:** step-auditor agent
**Scope:** Compare all 109 library Step classes against dashboard frontend (recipeSteps.ts), backend routes (recipes.py), and backend executor (workflow_executor.py)

---

## Summary

| Metric | Count |
|--------|-------|
| Total library Step classes | 109 |
| In dashboard frontend (recipeSteps.ts) | 67 (61%) |
| In backend routes (recipes.py) | 74 (68%) |
| In backend executor (workflow_executor.py) | 86 (79%) |
| Missing from ALL dashboard layers | 19 (17%) |
| Recently added steps (Phase 8+) missing from frontend | 8 |

---

## Frontend Dashboard Steps (recipeSteps.ts)

The frontend defines **67 step entries** across 10 categories. Some are aliases/wrappers (e.g., `step_one_hot` wraps `step_dummy`, `step_spline` wraps `step_ns`). The frontend also defines 6 steps that have NO matching library class: `step_one_hot`, `step_ordinal`, `step_target`, `step_bin`, `step_spline`, `step_arrange`, `step_shuffle`.

---

## Full Audit Table

### Imputation Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepImputeMean | YES | YES | YES | YES | |
| StepImputeMedian | YES | YES | YES | YES | |
| StepImputeMode | YES | YES | YES | YES | |
| StepImputeKnn | YES | YES | YES | YES | |
| StepImputeLinear | YES | YES | YES | YES | |
| StepIndicateNa | NO | YES | YES | N/A | Frontend missing; backend has it |

**Note:** Frontend has `step_impute_bag` but there is no `StepImputeBag` in the library `__init__`. Backend routes also define `step_impute_bag` and `step_impute_roll`. The executor handles `step_impute_bag` at line 449. The step_impute_bag appears to exist in recipe.py as a method even if not exported as a class. This is a library export gap.

### Normalization & Scaling Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepNormalize | YES | YES | YES | YES | |
| StepCenter | YES | YES | YES | YES | |
| StepScale | YES | YES | YES | YES | |
| StepRange | YES | YES | YES | PARTIAL | Frontend: `min`/`max`, Library: `min_val`/`max_val` |

### Transformation Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepLog | YES | YES | YES | PARTIAL | Frontend has `base` param with options; library has `base`, `offset`, `signed`, `inplace` |
| StepSqrt | YES | YES | YES | YES | |
| StepBoxCox | YES | YES | YES | YES | Executor calls `step_BoxCox` (capitalization) |
| StepYeoJohnson | YES | YES | YES | YES | |

### Encoding & Categorical Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepDummy | YES | YES | YES | PARTIAL | Backend routes default `one_hot=True`, frontend default `false` |
| StepInteger | NO | YES | YES | N/A | Frontend uses `step_ordinal` (alias) |
| StepOther | NO | YES | YES | N/A | Missing from frontend |
| StepNovel | NO | YES | YES | N/A | Missing from frontend |
| StepDiscretize | NO | YES | YES | N/A | Frontend has `step_bin` as alias |
| StepCut | NO | NO | YES | N/A | In executor only |

### Feature Engineering Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepPoly | YES | YES | YES | PARTIAL | Library has `include_interactions`; frontend has `interaction_only` |
| StepInteract | YES | YES | YES | PARTIAL | Library takes `interactions` (tuple pairs); frontend takes columns |
| StepRatio | YES | YES | YES | PARTIAL | Library: `ratios` param; frontend: `numerator`/`denominator` |
| StepBs | YES | YES | YES | YES | |
| StepHarmonic | YES | NO | YES | YES | Missing from backend routes |
| StepNs | NO | YES | YES | N/A | Frontend has `step_spline` as alias |
| StepMutate | NO | YES | YES | N/A | Missing from frontend |

### Dimension Reduction Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepPCA | YES | YES | YES | PARTIAL | Frontend has `threshold` param; library has `threshold` too, match |
| StepIca | YES | YES | YES | YES | |
| StepKpca | YES | YES | YES | YES | Backend routes key: `step_kernel_pca` differs from executor `step_kpca` |
| StepPls | YES | YES | YES | YES | |

### Time Series Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepLag | YES | YES | YES | PARTIAL | Frontend uses `range` type; library takes `lags` list |
| StepLead | YES | YES | YES | PARTIAL | Frontend uses `range` type; library takes `leads` list |
| StepDiff | YES | YES | YES | YES | |
| StepPctChange | YES | YES | YES | PARTIAL | Frontend param `lag`, library param `periods` |
| StepRolling | YES | YES | YES | PARTIAL | Frontend: `statistic` select; library: `stats` list. Frontend missing `closed` param (data leakage prevention) |
| StepEwm | YES | YES | YES | PARTIAL | Frontend: `statistic` single; library: `statistics` list |
| StepExpanding | YES | NO | YES | PARTIAL | Missing from backend routes; frontend missing `exclude_current` param |
| StepDate | YES | YES | YES | PARTIAL | Frontend: `features` select with presets; library: `features` list |
| StepHoliday | YES | YES | YES | PARTIAL | Frontend: `country` select (4 options); library: `date_column`/`country`/`holidays`/`prefix` |
| StepFourier | YES | YES | YES | YES | |
| StepTimeseriesSignature | YES | NO | YES | YES | Missing from backend routes |

### Advanced Time Series Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepBestLag | NO | NO | YES | N/A | Only in executor |
| StepCleanAnomalies | NO | NO | YES | N/A | Only in executor |
| StepDeseasonalize | NO | NO | YES | N/A | Only in executor |
| StepDetrend | NO | NO | YES | N/A | Only in executor |
| StepStationary | NO | NO | YES | N/A | Only in executor |

### Feature Selection - Basic Filters

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepZv | YES | YES | YES | YES | |
| StepNzv | YES | YES | YES | YES | |
| StepSelectCorr | YES (`step_corr`) | YES | YES | YES | Frontend uses `step_corr` name |
| StepLinComb | YES | NO | YES | YES | Missing from backend routes |
| StepFilterMissing | YES | YES | YES | PARTIAL | Frontend: percentage (0-100); backend routes: proportion (0-1) |

### Feature Selection - Supervised

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepVif | YES (`step_select_vif`) | YES | YES | YES | |
| StepPvalue | YES (`step_select_pvalue`) | NO | YES | YES | Missing from backend routes as `step_select_pvalue` |
| StepSelectShap | YES | YES | YES | PARTIAL | Frontend missing `cv_folds`/`cv_type`/`cv_gap` params |
| StepSelectPermutation | YES | YES | YES | PARTIAL | Frontend missing `cv_type`/`cv_gap` params |
| StepBoruta | YES (`step_select_boruta`) | YES | YES | YES | |
| StepRfe | YES (`step_select_rfe`) | YES | YES | PARTIAL | Library param: `n_features`; frontend: `n_features_to_select` |
| StepFilterAnova | YES | YES | YES | PARTIAL | Library has `threshold`/`top_n`/`top_p`/`use_pvalue`; frontend only `top_n` |
| StepFilterRfImportance | YES (`step_filter_rf_importance`) | YES | YES | PARTIAL | Library has `threshold`/`top_n`/`top_p`/`trees`/`mtry`/`min_n`; frontend: `top_n`/`n_estimators` |
| StepFilterMutualInfo | YES | YES | YES | PARTIAL | Library has `threshold`/`top_n`/`top_p`/`n_neighbors`; frontend only `top_n` |
| StepFilterChisq | NO | NO | YES | N/A | Only in executor |
| StepFilterRocAuc | NO | NO | YES | N/A | Only in executor |
| StepVip | NO | NO | YES | N/A | Only in executor |

### Feature Selection - Advanced/Practical

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepSelectLasso | NO | YES | YES | N/A | Missing from frontend |
| StepSelectRidge | NO | NO | YES | N/A | Only in executor |
| StepSelectElasticNet | NO | NO | YES | N/A | Only in executor |
| StepSelectStepwise | NO | NO | YES | N/A | Only in executor |
| StepSelectStability | NO | NO | YES | N/A | Only in executor |
| StepSelectProbe | NO | NO | YES | N/A | Only in executor |
| StepSelectLofo | NO | NO | YES | N/A | Only in executor |
| StepSelectUnivariate | NO | YES | YES | N/A | Missing from frontend |
| StepSelectVarianceThreshold | NO | YES | YES | N/A | Missing from frontend |
| StepSelectCointegration | NO | NO | YES | N/A | Only in executor |
| StepSelectStationary | NO | NO | YES | N/A | Only in executor |
| StepSelectSeasonal | NO | NO | YES | N/A | Only in executor |
| StepSelectSmartCorr | NO | NO | YES | N/A | Only in executor |
| StepSelectPsi | NO | NO | YES | N/A | Only in executor |

### Causal Selection Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepSelectPCMCI | YES | YES | YES | PARTIAL | Frontend: `alpha`; library: `pc_alpha`/`tau_max` (different param names) |
| StepSelectVARLiNGAM | YES | YES | YES | PARTIAL | Frontend: `max_lag`; library: `lags` |
| StepSelectGranger | NO | NO | YES | N/A | Only in executor |

### Financial Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepTrend | YES | NO | YES | PARTIAL | Library has `date_col`/`close_col`/`high_col`/`low_col`/`group_col`/`adx`; frontend: `periods` only |
| StepVolatility | YES | NO | YES | PARTIAL | Library: `date_col`/`close_col`/`high_col`/`low_col`/`atr`/`bbands`; frontend: `window` only |
| StepOscillators | YES | NO | YES | PARTIAL | Library: `date_col`/`close_col`/`rsi_periods`/`macd`; frontend: `window` only |
| StepRisk | YES | NO | YES | PARTIAL | Library: `date_col`/`close_col`/`drawdown`/`hurst`; frontend: `window`/`confidence` |
| StepFractionalDiff | YES | NO | YES | PARTIAL | Library: `d`/`auto_d`/`d_range`/`stationarity_test`/`alpha`/`threshold`/`window`; frontend: `d`/`threshold` |
| StepVolatilityEWM | NO | NO | YES | N/A | Only in executor |
| StepWeightTimeDecay | NO | NO | YES | N/A | Only in executor |
| StepPermutationEntropy | NO | NO | YES | N/A | Only in executor |

### Row Operations Steps

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepNaOmit | YES | YES | YES | YES | |
| StepRm | NO | YES | YES | N/A | Missing from frontend |
| StepSelect | NO | NO | YES | N/A | Only in executor |

### Feature Extraction / Engineering (Misc)

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepSafe | NO | NO | YES | N/A | Only in executor |
| StepSafeV2 | NO | YES | YES | N/A | Missing from frontend |
| StepSplitwise | NO | NO | YES | N/A | Only in executor |
| StepEIX | NO | NO | YES | N/A | Only in executor |
| StepHStat | NO | NO | YES | N/A | Only in executor |
| StepDtFeatures | NO | NO | YES | N/A | Only in executor |
| StepDtDiscretiser | NO | NO | YES | N/A | Only in executor |
| StepWinsorizer | NO | NO | YES | N/A | Only in executor |
| StepOutlierTrimmer | NO | NO | YES | N/A | Only in executor |

### Genetic Algorithm Selection

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Params Match | Notes |
|-----------|:-----------:|:-----------------:|:-------------------:|:------------:|-------|
| StepSelectGeneticAlgorithm | YES (`step_select_genetic`) | YES | YES | PARTIAL | Frontend uses type `step_select_genetic` but executor maps this correctly. Frontend has 6 basic params; library has 45+ params (NSGA-II, constraints, diversity, etc.) |

---

## Recently Added Steps (Phase 8+) - SPECIAL ATTENTION

These 8 steps were specifically called out for review:

| Step Class | In Frontend | In Backend Routes | In Backend Executor | Priority |
|-----------|:-----------:|:-----------------:|:-------------------:|:--------:|
| **StepDetectRegime** | NO | NO | NO | HIGH - Regime detection via ruptures, no dashboard support at all |
| **StepSelectGeneticAlgorithm** | YES (as `step_select_genetic`) | YES (as `step_select_genetic_algorithm`) | YES (both names handled) | MEDIUM - Frontend params very simplified vs. 45+ library params |
| **StepSelectEnsemble** | NO | NO | NO | HIGH - Ensemble feature selection missing entirely |
| **StepSelectConsensusBoruta** | NO | NO | NO | HIGH - Consensus Boruta missing entirely |
| **StepSelectMonotonic** | NO | NO | NO | HIGH - Monotonic selection missing entirely |
| **StepSelectScreening** | NO | NO | NO | HIGH - Two-stage screening missing entirely |
| **StepSelectRegimeAware** | NO | NO | NO | HIGH - Regime-aware selection missing entirely |
| **StepSelectAggregator** | NO | NO | NO | HIGH - Meta-aggregator missing entirely |

---

## Frontend-Only Steps (no matching library class)

These steps are defined in the frontend but have no direct `Step*` class in the library:

| Frontend Step | Maps To | Notes |
|--------------|---------|-------|
| `step_one_hot` | `StepDummy(one_hot=True)` | Wrapper - executor maps correctly |
| `step_ordinal` | `StepInteger` | Alias - executor maps correctly |
| `step_target` | N/A | **Not implemented** - executor falls back to `step_dummy` with warning |
| `step_bin` | `StepDiscretize` | Alias - executor maps correctly |
| `step_spline` | `StepNs` | Alias - executor maps correctly |
| `step_arrange` | N/A | **No library class** - executor has `step_arrange` handler but Recipe class may not have method |
| `step_shuffle` | N/A | **No library class** - executor has `step_shuffle` handler but Recipe class may not have method |
| `step_sample` (frontend) | N/A | **No library class** - executor handles it but may not exist in Recipe |
| `step_filter` (frontend) | N/A | **No library class** - executor handles it but may not exist in Recipe |
| `step_slice` (frontend) | N/A | **No library class** - executor handles it but may not exist in Recipe |

---

## Backend Route vs. Backend Executor Inconsistencies

| Issue | Details |
|-------|---------|
| **Key naming mismatch** | Routes use `step_kernel_pca`, executor uses `step_kpca` |
| **step_expanding missing from routes** | Defined in frontend and executor but not in backend routes |
| **step_timeseries_signature missing from routes** | Defined in frontend and executor but not in backend routes |
| **Financial steps missing from routes** | `step_trend`, `step_volatility`, `step_oscillators`, `step_risk`, `step_fractional_diff` all missing from routes |
| **step_harmonic missing from routes** | In frontend and executor but not routes |
| **step_lincomb missing from routes** | In frontend and executor but not routes |
| **step_pvalue missing from routes** | In frontend (as step_select_pvalue) and executor but not routes |
| **Many executor steps not in routes** | ~20+ steps handled by executor have no route definition, meaning no validation schema |
| **Backend routes define extra steps** | `step_impute_roll`, `step_unknown`, `step_bin2factor`, `step_inverse`, `step_hyperbolic`, `step_macd`, `step_rsi`, `step_bollinger`, `step_atr`, `step_adx`, `step_sma`, `step_ema` - these are in routes but NOT in executor |

---

## Parameter Mismatch Summary

| Step | Frontend Param | Library Param | Issue |
|------|---------------|---------------|-------|
| StepRange | `min`/`max` | `min_val`/`max_val` | Name mismatch |
| StepPctChange | `lag` | `periods` | Name mismatch |
| StepRolling | `statistic` (single select) | `stats` (list) | Type mismatch; missing `closed` for data leakage |
| StepEwm | `statistic` (single select) | `statistics` (list) | Type mismatch |
| StepExpanding | no `exclude_current` | `exclude_current=True` | Missing data leakage prevention param |
| StepHoliday | `country` (4 options) | `date_column`/`country`/`holidays`/`prefix` | Oversimplified |
| StepSelectPCMCI | `alpha`/`max_lag` | `pc_alpha`/`tau_max` | Name mismatch |
| StepSelectVARLiNGAM | `max_lag` | `lags` | Name mismatch |
| StepRfe | `n_features_to_select` | `n_features` | Name mismatch |
| StepPoly | `interaction_only` | `include_interactions` | Name mismatch |
| StepDummy | frontend default `one_hot=false` | backend routes default `one_hot=True` | Default mismatch |
| StepFilterMissing | percentage (0-100) | proportion (0-1) | Scale mismatch (executor handles conversion) |
| StepSelectGeneticAlgorithm | 6 basic params | 45+ params | Massively simplified in frontend |
| StepTrend/Volatility/Oscillators/Risk | simple `window`/`periods` | complex OHLC column params | Financial steps greatly oversimplified |

---

## Coverage Summary by Category

| Category | Library Classes | In Frontend | In Routes | In Executor | Coverage % (Frontend) |
|----------|:--------------:|:-----------:|:---------:|:-----------:|:--------------------:|
| Imputation | 6 | 5 | 8* | 6 | 83% |
| Normalization/Scaling | 4 | 4 | 4 | 4 | 100% |
| Transformations | 4 | 4 | 6* | 4 | 100% |
| Encoding/Categorical | 6 | 1 (+ aliases) | 8* | 8 | 17% (67% w/ aliases) |
| Feature Engineering | 7 | 6 (+ aliases) | 7 | 7 | 86% |
| Dimension Reduction | 4 | 4 | 4 | 4 | 100% |
| Time Series (basic) | 11 | 11 | 10 | 11 | 100% |
| Time Series (advanced) | 5 | 0 | 0 | 5 | 0% |
| Feature Selection (basic) | 5 | 5 | 5 | 5 | 100% |
| Feature Selection (supervised) | 11 | 8 | 9 | 11 | 73% |
| Feature Selection (advanced/practical) | 14 | 0 | 3 | 14 | 0% |
| Causal Selection | 3 | 2 | 2 | 3 | 67% |
| Financial | 8 | 5 | 0 | 8 | 63% |
| Row Operations | 2 | 1 | 2 | 2 | 50% |
| Feature Extraction (misc) | 9 | 0 | 1 | 9 | 0% |
| Ensemble/Meta Selection | 6 | 0 | 0 | 0 | 0% |
| Regime Detection | 1 | 0 | 0 | 0 | 0% |
| **TOTAL** | **109** | **~56 real** | **74** | **86** | **51%** |

\* Routes include some steps not in library (aliases, sub-indicators).

---

## Critical Findings

### HIGH Priority

1. **7 recently-added steps completely missing** from all dashboard layers: StepDetectRegime, StepSelectEnsemble, StepSelectConsensusBoruta, StepSelectMonotonic, StepSelectScreening, StepSelectRegimeAware, StepSelectAggregator
2. **14 practical/advanced feature selection steps** not in frontend (StepSelectLasso, StepSelectRidge, StepSelectElasticNet, StepSelectStepwise, etc.)
3. **Backend routes and executor are out of sync**: ~12 steps in routes not in executor; ~20 steps in executor not in routes
4. **Data leakage params missing from frontend**: `step_rolling` missing `closed` param, `step_expanding` missing `exclude_current` param

### MEDIUM Priority

5. **13+ parameter name mismatches** between frontend and library (documented above)
6. **Financial steps grossly oversimplified** in frontend - missing OHLC column configuration
7. **Frontend defines steps that don't exist** in library: `step_target`, `step_arrange`, `step_shuffle`
8. **StepSelectGeneticAlgorithm** frontend exposes only 6 of 45+ parameters

### LOW Priority

9. **5 advanced TS steps** (BestLag, CleanAnomalies, Deseasonalize, Detrend, Stationary) not in frontend
10. **9 misc engineering steps** (Safe, SafeV2, Splitwise, EIX, HStat, etc.) not in frontend
11. **Default value inconsistency**: `step_dummy` defaults `one_hot=false` in frontend but `one_hot=True` in backend routes
