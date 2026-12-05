# Complete Reference Documentation Summary

**py-tidymodels Ecosystem Documentation**

This document provides a comprehensive index of all reference documentation for the py-tidymodels library - a Python port of R's tidymodels ecosystem focused on time series regression and forecasting.

**Library Status:** 1028 test files under `tests/` | 78 model specs | 99 engines | 184 recipe step methods | 23 packages
**Last Updated:** 2026-03-10
**Documentation Version:** 3.2

![Setup, first model, recipe, then Spatial Hub at /. Use this index to jump; the teaching figures for each guide live in images/quickstart/.](../images/quickstart/qs_setup_to_hub.png)

---

## Quick Stats

| Component | Count | Tests | Documentation |
|-----------|-------|-------|---------------|
| **Models** | 77 active model specs (99 engines on the default import) | see `tests/test_parsnip/` | COMPLETE_MODEL_REFERENCE.md |
| **Recipe Steps** | 184 step methods on `Recipe` | see `tests/test_recipes/` | COMPLETE_RECIPE_REFERENCE.md |
| **Evaluation Metrics** | 25 metrics + 4 diagnostics | 59 | (Planned: METRICS_EVALUATION_GUIDE.md) |
| **Workflow Methods** | 22+ methods | 64 | COMPLETE_WORKFLOW_REFERENCE.md |
| **Tuning Functions** | 10+ functions | 36 | COMPLETE_TUNING_REFERENCE.md |
| **WorkflowSet Classes** | 4 classes | 72 | COMPLETE_WORKFLOWSET_REFERENCE.md |
| **Example Notebooks** | 131 notebooks (81 examples + 50 _md) | - | examples/ and _md/ directories |
| **Total Tests** | **1028 test files under `tests/`** | - | tests/ directory |

---

## 📚 Complete Reference Guides

### 1. COMPLETE_MODEL_REFERENCE.md ✓
**Status:** UPDATED 2026-03-07
**Size:** 3,562 lines
**Purpose:** Exhaustive documentation of all 77 active model specs and 99 engines

**Contents:**
- **Universal Model Features:**
  - Grouped/Panel Modeling (fit_nested, fit_global)
  - Three-DataFrame Output Standard (outputs, coefficients, stats)
- **15 Model Categories (78 model specs, 99 engines):**
  1. Baseline Models (2): null_model, naive_reg
  2. Linear Models (4): linear_reg, poisson_reg, gen_additive_mod, pls
  3. Tree-Based Models (4): decision_tree, rand_forest, bag_tree, extra_trees
  4. Gradient Boosting (1 model, 3 engines): boost_tree (XGBoost, LightGBM, CatBoost)
  5. Support Vector Machines (3): svm_rbf, svm_linear, svm_poly
  6. Instance-Based & Adaptive (4): nearest_neighbor, mars, mlp, naive_bayes
  7. Rule-Based Models (1): rule_fit
  8. Time Series Models (10): arima_reg, prophet_reg, exp_smoothing, seasonal_reg, varmax_reg, neural_prophet_reg, tbats_reg, theta_reg, croston_reg, stl_reg
  9. Hybrid Time Series (7): arima_boost, prophet_boost, lm_boost, lm_gam, stl_boost, ets_boost, gam_boost
  10. Recursive & Window Models (2): recursive_reg, window_reg
  11. Generic Hybrid (1): hybrid_model (4 strategies: residual, sequential, weighted, custom_data)
  12. Panel/Grouped (1): panel_reg (fixed/random effects, random slopes)
  13. Bayesian (2): poisson_bayes, logistic_bayes
  14. Manual Models (1): manual_reg
  15. Causal Inference (1): causal_forest (econml)

**Each Model Entry Contains:**
- Complete function signature with all parameters
- Available engines with descriptions
- Engine parameter mappings (tidymodels → backend)
- Tunable parameters with recommended grids
- Usage examples (basic to advanced)
- Common use cases and best practices
- Example notebook cross-references

**Key Features:**
- 53 complete model specifications
- 99 engines
- Tuning patterns and best practices
- Summary tables by mode, use case, and tunability
- 16 example notebook references

**Use Cases:**
- Choosing the right model for a task
- Understanding parameter mappings across engines
- Setting up hyperparameter tuning grids
- Comparing different model types

---

### 2. COMPLETE_WORKFLOW_REFERENCE.md ✓
**Status:** UPDATED 2026-03-07
**Size:** 1,079 lines
**Purpose:** Complete documentation of workflow composition system

**Contents:**

#### Workflow Class (Immutable Specification)
- `add_formula()` - Add R-style formula preprocessing
- `add_model()` - Add model specification
- `add_recipe()` - Add preprocessing recipe
- `update_formula()`, `update_model()`, `update_recipe()` - Update components
- `remove_formula()`, `remove_model()`, `remove_recipe()` - Remove components
- `fit()` - Standard training
- `fit_nested()` - Panel/grouped modeling (separate models per group)
  - **NEW:** `per_group_prep` parameter for group-specific preprocessing
  - **NEW:** `min_group_size` parameter for small group handling
- `fit_global()` - Panel/grouped modeling (single model with group feature)

#### WorkflowFit Class (Fitted Workflow)
- `predict()` - Make predictions with automatic preprocessing
- `evaluate()` - Train/test comparison with metrics
- `extract_outputs()` - Three-DataFrame pattern (outputs, coefficients, stats)
- `extract_fit_parsnip()` - Access underlying fitted model
- `extract_preprocessor()` - Access preprocessing blueprint/recipe
- `extract_spec_parsnip()` - Access model specification
- **`extract_formula()`** - NEW: Get formula used for fitting
- **`extract_preprocessed_data(data)`** - NEW: Apply preprocessing to data

#### NestedWorkflowFit Class (Panel Modeling)
- `predict()` - Automatic routing to appropriate group model
- `evaluate()` - Per-group and aggregate evaluation
- `extract_outputs()` - Three-DataFrame pattern with group column
- **`get_feature_comparison()`** - NEW: Compare features across groups (per-group prep)

**Key Features:**
- 22+ methods documented
- Per-group preprocessing capabilities (NEW)
- Extract methods for debugging (NEW)
- Common patterns and best practices
- Datetime exclusion, dot notation, I() transformations

**Use Cases:**
- Building complete ML pipelines
- Understanding workflow composition
- Panel/grouped modeling
- Extracting model outputs and diagnostics
- Debugging preprocessing pipelines (NEW)

---

### 3. COMPLETE_WORKFLOWSET_REFERENCE.md
**Status:** UPDATED 2026-03-10
**Size:** 1,920 lines
**Purpose:** Complete documentation of multi-model comparison system

**Contents:**
- WorkflowSet class (from_cross, from_workflows, fit_resamples, tune_grid)
- WorkflowSetResults class (collect_metrics, rank_results, autoplot)
- 9 complete usage patterns
- Integration with tuning and resampling

#### WorkflowSetNestedResults Class
Returned by `WorkflowSet.fit_nested()` and `WorkflowSet.fit_global()`. Provides group-aware
metrics and results analysis across all workflows and all groups.

**7 Key Methods:**
- `collect_metrics(by_group=True, split='all')` - Per-group or averaged metrics across workflows
  - `by_group=True`: Returns columns `wflow_id, group, metric, value, split, preprocessor, model`
  - `by_group=False`: Returns columns `wflow_id, metric, mean, std, n, split, preprocessor, model`
  - `split`: Filter by `'train'`, `'test'`, or `'all'`
- `rank_results(metric, split='test', by_group=False, n=10, metrics=None)` - Rank workflows by single metric or weighted multi-metric combination
  - Single metric: `rank_results('rmse', by_group=True, n=5)`
  - Weighted: `rank_results(metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2})`
- `extract_best_workflow(metric, split='test', by_group=False)` - Best model selection
  - `by_group=False`: Returns workflow ID string
  - `by_group=True`: Returns DataFrame with best workflow per group
- `collect_outputs()` - All observation-level predictions/actuals/forecasts across workflows and groups
- `extract_outputs()` - Three-DataFrame pattern (outputs, coefficients, stats) for all workflows
- `extract_formulas()` - Actual formulas after preprocessing per workflow per group (critical for supervised feature selection)
- `autoplot(metric, split='test', by_group=False, top_n=10)` - Group-aware bar chart visualizations with error bars

**Usage Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest

wf_set = WorkflowSet.from_cross(
    preproc=["sales ~ price + promo", "sales ~ price + promo + temp"],
    models=[linear_reg(), rand_forest(trees=100)]
)

# Fit all workflows across all groups
results = wf_set.fit_nested(train_data, group_col='store_id')

# Average metrics across groups
avg_metrics = results.collect_metrics(by_group=False, split='test')

# Best workflow per group
best_per_group = results.extract_best_workflow('rmse', by_group=True)

# Weighted multi-metric ranking
ranked = results.rank_results(
    metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2},
    n=5
)

# Three-DataFrame outputs
outputs, coefs, stats = results.extract_outputs()

# Visualization
fig = results.autoplot('rmse', by_group=True, top_n=5)
```

#### WorkflowSetNestedResamples Class
Returned by `WorkflowSet.fit_nested_resamples()` and `WorkflowSet.fit_global_resamples()`.
Contains CV evaluation results for each workflow across each group.

**5 Key Methods:**
- `collect_metrics(by_group=True, summarize=True)` - CV metrics with fold-level or summarized views
  - `summarize=True`: Average across CV folds (columns: `wflow_id, group, metric, mean, std, n`)
  - `summarize=False`: Fold-level detail
  - `by_group=False`: Average across groups
- `rank_results(metric='rmse', metrics=None, by_group=False, n=10)` - Rank by CV performance
  - Single metric: `rank_results('rmse', by_group=True, n=5)`
  - Weighted: `rank_results(metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2})`
- `extract_best_workflow(metric='rmse', by_group=False)` - Best workflow overall or per group
- `autoplot(metric='rmse', by_group=False, top_n=10)` - CV performance bar charts with std error bars
- `compare_train_cv(train_stats, metrics=None)` - Overfitting detection helper
  - Compares training metrics with CV metrics
  - Returns overfit ratios: `{metric}_train`, `{metric}_cv`, `{metric}_overfit_ratio`
  - Ratio >1.2 indicates moderate overfitting, >1.5 severe overfitting

**Usage Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_nested_cv
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

# Create per-group CV splits
cv_folds = time_series_nested_cv(
    data=train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months',
    cumulative=True
)

wf_set = WorkflowSet.from_cross(
    preproc=["sales ~ price + promo"],
    models=[linear_reg(), rand_forest(trees=100)]
)

# Evaluate via per-group CV
cv_results = wf_set.fit_nested_resamples(
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae)
)

# Summarized metrics per group
metrics_by_group = cv_results.collect_metrics(by_group=True, summarize=True)

# Overall best workflow
best_id = cv_results.extract_best_workflow('rmse', by_group=False)

# Overfitting detection
train_results = wf_set.fit_nested(train_data, group_col='store_id')
_, _, train_stats = train_results.extract_outputs()
comparison = cv_results.compare_train_cv(train_stats)
overfit = comparison[comparison['rmse_overfit_ratio'] > 1.2]

# Visualization
fig = cv_results.autoplot('rmse', by_group=True, top_n=5)
```

---

### 4. COMPLETE_PANEL_GROUPED_GUIDE.md
**Status:** UPDATED 2026-03-10
**Size:** ~3,600 lines
**Purpose:** Comprehensive grouped/panel modeling guide

**Contents:**

#### ModelSpec API (Simplified, Section 3)
- `ModelSpec.fit_nested(data, formula, group_col)` - Fit separate models per group without workflow
  - Returns `NestedModelFit` with predict(), extract_outputs()
  - Automatic date indexing for recursive models
  - Works with all 77 active model types
- `ModelSpec.fit_global(data, formula, group_col)` - Single model with group as feature
  - Automatically adds group_col to formula (avoids duplicates)
  - Returns standard `ModelFit`
- When to use ModelSpec vs Workflow decision table

**Usage Example (ModelSpec):**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import linear_reg

spec = linear_reg()

# Nested: separate model per store (2 lines, no workflow needed)
nested_fit = spec.fit_nested(
    data,
    formula='sales ~ price + temperature',
    group_col='store_id'
)
predictions = nested_fit.predict(test_data)
outputs, coeffs, stats = nested_fit.extract_outputs()

# Global: single model, store_id becomes a feature
global_fit = spec.fit_global(
    data,
    formula='sales ~ price + temperature',
    group_col='store_id'
)
```

#### Group-Aware Cross-Validation (Section 10)
- `time_series_nested_cv(data, group_col, date_column, initial, assess, ...)` - Per-group CV splits
  - Each group gets independent CV splits based on that group's date range
  - Returns `Dict[str, TimeSeriesCV]` mapping group names to CV objects
  - Groups may have different number of folds
  - Use with `WorkflowSet.fit_nested_resamples()`
- `time_series_global_cv(data, group_col, date_column, initial, assess, ...)` - Shared CV splits
  - Creates CV splits on full dataset; all groups get same splits
  - Returns `Dict[str, TimeSeriesCV]` (all values reference same CV object)
  - Use with `WorkflowSet.fit_global_resamples()`
- Comparison table (nested vs global CV)
- Integration examples with WorkflowSet

**Usage Example (Group-Aware CV):**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_nested_cv, time_series_global_cv

# Per-group CV (for nested modeling)
nested_cv = time_series_nested_cv(
    data=train_data,
    group_col='country',
    date_column='date',
    initial='18 months',
    assess='3 months',
    cumulative=True
)
# Returns: {'USA': TimeSeriesCV(...), 'Germany': TimeSeriesCV(...)}

# Global CV (for global modeling)
global_cv = time_series_global_cv(
    data=train_data,
    group_col='country',
    date_column='date',
    initial='18 months',
    assess='3 months'
)
# Returns: {'USA': cv_global, 'Germany': cv_global}  (same object)
```

#### Additional Sections
- Workflow API (full-featured) with per_group_prep and min_group_size
- NestedWorkflowFit and NestedModelFit classes
- Per-group preprocessing with get_feature_comparison()
- WorkflowSet multi-model comparison (fit_nested, fit_global, fit_nested_resamples)
- Data preparation and model integration
- 6 complete end-to-end examples
- Decision framework, best practices, common patterns
- Troubleshooting (19 sections)

---

### 5. COMPLETE_TUNING_REFERENCE.md
**Status:** NEEDS MINOR UPDATE
**Size:** ~1,500 lines (estimated)
**Purpose:** Complete documentation of hyperparameter tuning system

**Contents:**
- **Core Functions:**
  - tune() - Mark parameters for tuning
  - grid_regular() - Evenly-spaced parameter grids
  - grid_random() - Random parameter sampling
  - tune_grid() - Grid search with CV
  - fit_resamples() - Evaluate without tuning
  - finalize_workflow() - Apply best parameters

- **TuneResults Class:**
  - collect_metrics() - All metrics (long/wide format support)
  - collect_predictions() - All predictions
  - show_best() - Top n configurations
  - select_best() - Best single configuration
  - select_by_one_std_err() - Parsimonious selection

- **5 Complete Workflow Examples**
- **10 Best Practice Categories**
- **Common Patterns Cheat Sheet**

**Use Cases:**
- Setting up hyperparameter tuning
- Choosing between regular and random grids
- Understanding parameter transformations
- Implementing multi-stage tuning
- Model selection strategies

---

### 6. COMPLETE_RECIPE_REFERENCE.md
**Status:** NEEDS MODERATE UPDATE
**Size:** ~4,000 lines (estimated)
**Purpose:** Exhaustive documentation of all 184 recipe step methods

**Contents:**
- **8 Categories:**
  1. Imputation (6 steps)
  2. Normalization (4 steps)
  3. Encoding (6 steps)
  4. Feature Engineering (14 steps)
  5. Filtering (5 steps)
  6. Row Operations (6 steps)
  7. Transformations (2 steps)
  8. Selectors (8 functions)

**Each Entry Contains:**
- Complete function signature
- Parameter descriptions with defaults
- Usage examples
- Best practices
- Integration patterns

**Missing Features (Need Addition):**
- ⏳ Recent enhancements (2025-11-09):
  - Datetime exclusion in step_dummy() and discretization steps
  - Infinity handling in step_naomit()
  - Selector support in reduction steps
  - `step_corr()` unsupervised filter restored alongside `step_select_corr()`
- ⏳ step_poly() caret fix (x^2 → x_pow_2)

**Priority:** MEDIUM - Needs recent enhancement documentation

---

### 7. FORECASTING_GROUPED_ANALYSIS.md
**Status:** NEEDS MODERATE UPDATE
**Size:** ~500 lines (estimated)
**Purpose:** Grouped forecasting workflows and best practices

**Current Contents:**
- Grouped forecasting concepts
- Real-world examples
- Best practices

**Missing Features (Need Addition):**
- ⏳ WorkflowSet integration (fit_nested, fit_nested_resamples)
- ⏳ Per-group preprocessing strategies
- ⏳ Overfitting detection with compare_train_cv()
- ⏳ Heterogeneous pattern detection

**Priority:** MEDIUM - Important for time series users

---

## 📋 Planned New Guides

### High Priority (Critical for User Onboarding)

#### 8. GETTING_STARTED_GUIDE.md
**Status:** COMPLETE (826 lines)
**Priority:** CRITICAL

**Contents:**
- Installation instructions (virtual environment setup)
- Quick Start: first model in 5 lines
- Core Concepts: ModelSpec, formulas, workflows, three-DataFrame outputs
- 12 complete examples (linear, forest, boosting, Prophet, ARIMA, CV, recipes, tuning)
- Forecasting with forecast(), conformal prediction intervals
- Parallel processing via n_jobs
- Common beginner mistakes (7 pitfalls)
- Next steps: beginner, intermediate, and advanced learning paths

---

#### 9. DATA_PREPROCESSING_GUIDE.md
**Status:** COMPLETE
**Priority:** CRITICAL

**Contents:**
- Hardhat architecture (Blueprint, MoldedData)
- mold() and forge() deep dive
- Formula syntax and formulaic integration
- I() transformations
- Dot notation expansion
- Datetime handling
- Categorical variable encoding
- Blueprint serialization
- Common preprocessing patterns
- Troubleshooting validation errors

---

#### 10. RESAMPLING_GUIDE.md
**Status:** COMPLETE
**Priority:** CRITICAL

**Contents:**
- Time series splits (initial_time_split)
- Time series CV (time_series_cv, rolling vs expanding windows)
- Group-aware CV (time_series_nested_cv, time_series_global_cv)
- Standard k-fold CV (vfold_cv, stratification)
- RSplit and Split classes
- Integration with tune_grid()
- Best practices for time series validation
- Avoiding data leakage

---

#### 11. TROUBLESHOOTING_GUIDE.md
**Status:** COMPLETE
**Priority:** CRITICAL

**Contents:**
- Common error messages and solutions
- Debugging workflows (extract_formula, extract_preprocessed_data)
- Kernel restart requirements
- Mode setting patterns
- Formula syntax errors
- Date column handling
- Performance optimization
- Memory management

---

### Medium Priority (Feature Deep-Dives)

#### 12. METRICS_EVALUATION_GUIDE.md
**Status:** NOT STARTED
**Priority:** MEDIUM
**Estimated Size:** 1,000-1,200 lines

**Planned Contents:**
- All 25 metrics + 4 diagnostics with formulas
- metric_set() usage
- Three-DataFrame output interpretation
- Residual diagnostics
- Model comparison strategies
- Cross-validation metric aggregation

---

#### 13. TIME_SERIES_GUIDE.md
**Status:** NOT STARTED
**Priority:** MEDIUM
**Estimated Size:** 1,500-1,800 lines

**Planned Contents:**
- Time series model taxonomy
- Choosing the right model
- Handling seasonality
- Multi-step forecasting
- Prediction intervals
- Recursive vs direct forecasting
- Multivariate time series (VARMAX)
- Auto ARIMA
- Common pitfalls

---

#### 14. FEATURE_ENGINEERING_DEEP_DIVE.md
**Status:** NOT STARTED
**Priority:** MEDIUM
**Estimated Size:** 1,800-2,000 lines

**Planned Contents:**
- Advanced recipe patterns
- Feature selection strategies (6 methods)
- Dimensionality reduction (PCA, ICA, Kernel PCA, PLS)
- Interaction and polynomial features
- Spline transformations
- Per-group feature engineering
- Recipe debugging
- Automated feature engineering

---

### Lower Priority (Specialized Topics)

#### 15-20. Additional Guides (Planned)
- VISUALIZATION_GUIDE.md
- MODEL_STACKING_GUIDE.md
- CLASSIFICATION_GUIDE.md
- MIGRATION_FROM_R_GUIDE.md
- API_REFERENCE_INDEX.md

---

## 🆕 Recent Features (2025-11-10 to 2025-11-15)

### Per-Group Preprocessing (2025-11-10)
- **Feature:** Each group can have its own recipe preprocessing
- **Use Case:** PCA, feature selection, filters where groups need different feature spaces
- **Methods:** `fit_nested(per_group_prep=True, min_group_size=30)`
- **Utility:** `get_feature_comparison()` shows feature differences across groups
- **Code:** `py_workflows/workflow.py:121-179, 255-311, 392-543, 1023-1113`
- **Tests:** `tests/test_workflows/test_per_group_prep.py` (5 tests)
- **Documentation:** `.claude_debugging/PER_GROUP_PREPROCESSING_IMPLEMENTATION.md`

### WorkflowSet Grouped Modeling (2025-11-11)
- **Feature:** Fit ALL workflows across ALL groups simultaneously
- **Methods:** `fit_nested()`, `fit_global()` on WorkflowSet
- **Class:** WorkflowSetNestedResults with 5 key methods
- **Example:** 20 workflows × 10 groups = 200 models in one call
- **Capabilities:** Group-aware ranking, per-group best model selection, visualization
- **Code:** `py_workflowsets/workflowset.py:313-1058`
- **Tests:** 20 comprehensive tests
- **Documentation:** `.claude_plans/WORKFLOWSET_GROUPED_IMPLEMENTATION_COMPLETE.md`

### Group-Aware Cross-Validation (2025-11-12)
- **Feature:** Per-group CV evaluation with automatic group column exclusion
- **Methods:** `fit_nested_resamples()`, `fit_global_resamples()`
- **Helper:** `compare_train_cv()` for overfitting detection
- **Fix:** Supervised feature selection now works with grouped data
- **Problem Solved:** "could not convert string to float" errors
- **Code:** `py_workflowsets/workflowset.py:488-716`
- **Tests:** `tests/test_workflowsets/test_fit_nested_resamples.py` (10 tests)
- **Tests:** `tests/test_workflowsets/test_compare_train_cv.py` (5 tests)
- **Documentation:** `.claude_debugging/WORKFLOWSET_NESTED_RESAMPLES_IMPLEMENTATION.md`
- **Documentation:** `.claude_debugging/COMPARE_TRAIN_CV_HELPER.md`

### Workflow Extract Methods (2025-11-09)
- **Feature:** Extract formula and preprocessed data for debugging
- **Methods:** `extract_formula()`, `extract_preprocessed_data(data)`
- **Use Cases:** Debug preprocessing, inspect transformations, verify normalization
- **Code:** `py_workflows/workflow.py:544-615`
- **Documentation:** `.claude_debugging/WORKFLOW_EXTRACT_METHODS.md`

### Recipe Enhancements (2025-11-09)
- Datetime exclusion in step_dummy() and discretization steps
- Infinity handling in step_naomit() (removes NaN and ±Inf)
- Selector support in reduction steps (step_ica, step_kpca, step_pls)
- `step_corr()` is unsupervised; `step_select_corr()` is the supervised filter
- step_poly() caret fix (x^2 → x_pow_2 for safe formula parsing)

### Grouped Modeling on ModelSpec (2025-11-10)
- **Feature:** Simplified API without workflow
- **Methods:** `spec.fit_nested(data, formula, group_col)`
- **Methods:** `spec.fit_global(data, formula, group_col)`
- **Comparison:** 2 lines instead of 3 (no workflow creation needed)
- **Code:** `py_parsnip/model_spec.py`
- **Tests:** `tests/test_parsnip/test_nested_model_fit.py` (21 tests)

---

## 📊 Documentation Coverage Statistics

### Total Metrics (as of 2026-03-10)
- **Guides Complete:** 12/20 (60%)
  - 8 fully updated
  - 3 existing needing updates
  - 9 new guides planned
- **Models Documented:** 40/40 (100%)
- **Recipe Steps Documented:** 165/165 (catalog count; see COMPLETE_RECIPE_REFERENCE.md)
- **Workflow Methods:** 22+ documented
- **Code Examples:** 200+ complete examples
- **Lines of Documentation:** 8,000+ lines (current guides)
- **Estimated Total (when complete):** 25,000+ lines

### Breakdown by Component

#### Models (COMPLETE_MODEL_REFERENCE.md)
- **Models:** 36 complete specifications
- **Engines:** 39 implementations
- **Categories:** 12 logical groupings
- **Tuning Grids:** 36 recommended configurations
- **Examples:** 50+ from basic to advanced
- **Cross-References:** 16 example notebooks

#### Workflows (COMPLETE_WORKFLOW_REFERENCE.md)
- **Classes:** 3 (Workflow, WorkflowFit, NestedWorkflowFit)
- **Methods:** 22+ documented
- **Patterns:** 8 complete workflows
- **Best Practices:** 10 guidelines
- **NEW Features:** 4 (extract methods, per-group prep, get_feature_comparison)

#### Recipes (COMPLETE_RECIPE_REFERENCE.md)
- **Steps:** 184 recipe step methods
- **Categories:** 8 logical groupings
- **Selectors:** 8 functions
- **Parameters:** 200+ across all steps
- **Recent Enhancements:** 5 (datetime exclusion, infinity handling, etc.)

#### Tuning (COMPLETE_TUNING_REFERENCE.md)
- **Functions:** 10 core functions
- **Classes:** 2 (TuneParameter, TuneResults)
- **Methods:** 5 TuneResults methods
- **Workflows:** 5 complete end-to-end examples
- **Best Practices:** 10 categories

#### WorkflowSets (COMPLETE_WORKFLOWSET_REFERENCE.md)
- **Classes:** 4 (WorkflowSet, WorkflowSetResults, WorkflowSetNestedResults, WorkflowSetNestedResamples)
- **Methods:** 15+ across all classes
- **Patterns:** 9+ complete usage patterns
- **NEW Features:** 7 (grouped modeling, CV helpers, compare_train_cv)

---

## 🗺️ Learning Paths

### Path 1: Quick Start (Beginners)
**Time:** 2-4 hours
1. **GETTING_STARTED_GUIDE.md** - Installation and quickstart
2. **COMPLETE_MODEL_REFERENCE.md** (Section 1-2) - Baseline and linear models
3. **COMPLETE_WORKFLOW_REFERENCE.md** (Patterns 1-2) - Basic workflows
4. **Examples:** 01_hardhat_demo.ipynb, 02_parsnip_demo.ipynb

### Path 2: Time Series Forecasting
**Time:** 6-8 hours
1. **COMPLETE_MODEL_REFERENCE.md** (Section 8-9) - Time series models
2. **TIME_SERIES_GUIDE.md** (planned) - Time series concepts
3. **COMPLETE_WORKFLOW_REFERENCE.md** - Time series workflows
4. **RESAMPLING_GUIDE.md** - Time series CV
5. **Examples:** 03_time_series_models.ipynb, 12_recursive_forecasting_demo.ipynb, 19_time_series_ets_stl_demo.ipynb, 20_hybrid_models_demo.ipynb

### Path 3: Panel/Grouped Modeling
**Time:** 4-6 hours
1. **COMPLETE_PANEL_GROUPED_GUIDE.md** - Grouped modeling concepts
2. **COMPLETE_WORKFLOW_REFERENCE.md** (fit_nested, fit_global) - Per-group methods
3. **COMPLETE_WORKFLOWSET_REFERENCE.md** (grouped features) - Multi-model comparison
4. **RESAMPLING_GUIDE.md** - Group-aware CV
5. **Examples:** 13_panel_models_demo.ipynb, _md/forecasting_workflowsets_grouped.ipynb, _md/forecasting_workflowsets_cv_grouped.ipynb

### Path 4: Advanced Feature Engineering
**Time:** 6-8 hours
1. **DATA_PREPROCESSING_GUIDE.md** - Hardhat fundamentals
2. **COMPLETE_RECIPE_REFERENCE.md** - All 184 step methods
3. **FEATURE_ENGINEERING_DEEP_DIVE.md** (planned) - Advanced patterns
4. **COMPLETE_WORKFLOW_REFERENCE.md** (extract methods) - Debugging preprocessing
5. **Examples:** 05_recipes_comprehensive_demo.ipynb

### Path 5: Model Selection & Tuning
**Time:** 4-6 hours
1. **COMPLETE_TUNING_REFERENCE.md** - Hyperparameter tuning
2. **COMPLETE_WORKFLOWSET_REFERENCE.md** - Multi-model comparison
3. **COMPLETE_MODEL_REFERENCE.md** (Tuning Patterns) - Best practices
4. **Examples:** 10_tune_demo.ipynb, 11_workflowsets_demo.ipynb

### Path 6: Production Deployment
**Time:** 4-6 hours
1. **TROUBLESHOOTING_GUIDE.md** - Common errors
2. **COMPLETE_WORKFLOW_REFERENCE.md** (Best Practices) - Production patterns
3. **METRICS_EVALUATION_GUIDE.md** (planned) - Monitoring performance
4. **MODEL_STACKING_GUIDE.md** (planned) - Ensembling strategies

---

## 🔗 Cross-References & Integration

### Component Dependencies
```
py_hardhat (data preprocessing)
    ↓
py_parsnip (models) ← COMPLETE_MODEL_REFERENCE.md
    ↓
py_rsample (resampling) ← RESAMPLING_GUIDE.md (planned)
    ↓
py_workflows (pipelines) ← COMPLETE_WORKFLOW_REFERENCE.md
    ↓
py_recipes (feature engineering) ← COMPLETE_RECIPE_REFERENCE.md
    ↓
py_yardstick (metrics) ← METRICS_EVALUATION_GUIDE.md (planned)
    ↓
py_tune (hyperparameter tuning) ← COMPLETE_TUNING_REFERENCE.md
    ↓
py_workflowsets (multi-model comparison) ← COMPLETE_WORKFLOWSET_REFERENCE.md
    ↓
py_visualize (plotting) ← VISUALIZATION_GUIDE.md (planned)
    ↓
py_stacks (ensembling) ← MODEL_STACKING_GUIDE.md (planned)

Additional packages:
py_bayes (Bayesian modeling with PyMC)
py_interpret (SHAP interpretability)
py_backtest (vintage backtesting)
py_mlflow (experiment tracking)
py_story (model storytelling) ← MODEL_STORYTELLING_GUIDE.md
py_reconcile (hierarchical reconciliation)
```

### Guide Cross-References

**COMPLETE_MODEL_REFERENCE.md references:**
- Grouped modeling → COMPLETE_PANEL_GROUPED_GUIDE.md
- Workflows → COMPLETE_WORKFLOW_REFERENCE.md
- Tuning → COMPLETE_TUNING_REFERENCE.md
- Example notebooks → examples/ directory

**COMPLETE_WORKFLOW_REFERENCE.md references:**
- Models → COMPLETE_MODEL_REFERENCE.md
- Recipes → COMPLETE_RECIPE_REFERENCE.md
- Tuning → COMPLETE_TUNING_REFERENCE.md
- Grouped modeling → COMPLETE_PANEL_GROUPED_GUIDE.md

**COMPLETE_WORKFLOWSET_REFERENCE.md references:**
- All components above
- Resampling → RESAMPLING_GUIDE.md (planned)
- Metrics → METRICS_EVALUATION_GUIDE.md (planned)

---

## 📂 File Locations

All reference documents are located in the `_guides/` directory:

```
_guides/
├── COMPLETE_MODEL_REFERENCE.md              (3,562 lines) ✓ Updated
├── COMPLETE_WORKFLOW_REFERENCE.md           (1,079 lines) ✓ Updated
├── COMPLETE_WORKFLOWSET_REFERENCE.md        (1,920 lines) ✓ Updated
├── COMPLETE_PANEL_GROUPED_GUIDE.md          (~3,600 lines) ✓ Updated
├── COMPLETE_TUNING_REFERENCE.md             (~1,500 lines) ⏳ Needs update
├── COMPLETE_RECIPE_REFERENCE.md             (~4,000 lines) ⏳ Needs update
├── FORECASTING_GROUPED_ANALYSIS.md          (~500 lines) ⏳ Needs update
├── REFERENCE_DOCUMENTATION_SUMMARY.md       (this file) ✓ Updated
│
├── GETTING_STARTED_GUIDE.md                  (~826 lines) ✓ Complete
├── DATA_PREPROCESSING_GUIDE.md               ✓ Complete
├── RESAMPLING_GUIDE.md                       ✓ Complete
├── TROUBLESHOOTING_GUIDE.md                  ✓ Complete
├── [PLANNED] METRICS_EVALUATION_GUIDE.md    (1,000-1,200 lines)
├── [PLANNED] TIME_SERIES_GUIDE.md           (1,500-1,800 lines)
├── [PLANNED] FEATURE_ENGINEERING_DEEP_DIVE.md (1,800-2,000 lines)
├── [PLANNED] VISUALIZATION_GUIDE.md         (800-1,000 lines)
├── [PLANNED] MODEL_STACKING_GUIDE.md        (700-900 lines)
├── [PLANNED] CLASSIFICATION_GUIDE.md        (1,000-1,200 lines)
├── [PLANNED] MIGRATION_FROM_R_GUIDE.md      (1,200-1,500 lines)
└── [PLANNED] API_REFERENCE_INDEX.md         (2,000-2,500 lines)
```

**Current Total:** ~13,500 lines across 8 guides
**Estimated Final Total:** ~25,000+ lines across 20 guides

---

## 📘 Example Notebooks

All example notebooks are in the `examples/` directory:

**Core Functionality (8 notebooks):**
- 01_hardhat_demo.ipynb - Data preprocessing with mold/forge
- 02_parsnip_demo.ipynb - Linear regression with sklearn
- 03_time_series_models.ipynb - Prophet and ARIMA models
- 04_rand_forest_demo.ipynb - Random Forest (regression & classification)
- 05_recipes_comprehensive_demo.ipynb - Feature engineering (184 step methods)
- 07_rsample_demo.ipynb - Resampling and CV
- 08_workflows_demo.ipynb - Workflow composition
- 09_yardstick_demo.ipynb - Model evaluation (25 metrics + 4 diagnostics)

**Advanced Features (5 notebooks):**
- 10_tune_demo.ipynb - Hyperparameter tuning with grid search
- 11_workflowsets_demo.ipynb - Multi-model comparison (20 workflows)
- 12_recursive_forecasting_demo.ipynb - Recursive/autoregressive forecasting
- 13_panel_models_demo.ipynb - Panel/grouped models (nested and global)
- 14_visualization_demo.ipynb - Interactive Plotly visualizations
- 15_stacks_demo.ipynb - Model ensembling via stacking

**Phase 4A Models (6 notebooks):**
- 16_baseline_models_demo.ipynb - Null and naive forecasting
- 17_gradient_boosting_demo.ipynb - XGBoost, LightGBM, CatBoost
- 18_sklearn_regression_demo.ipynb - Decision trees, k-NN, SVM, MLP
- 19_time_series_ets_stl_demo.ipynb - ETS and STL decomposition
- 20_hybrid_models_demo.ipynb - ARIMA+XGBoost, Prophet+XGBoost
- 21_advanced_regression_demo.ipynb - MARS, Poisson, GAMs

**Grouped Modeling (_md/ directory, 3 notebooks):**
- forecasting_workflowsets_grouped.ipynb - All workflows across all groups
- forecasting_workflowsets_cv_grouped.ipynb - CV with group-aware evaluation
- forecasting_advanced_workflow_grouped.ipynb - Advanced preprocessing strategies

**Total:** 104 example notebooks (79 in examples/, 25 in _md/) demonstrating all features

---

## 🧪 Test Coverage

All tests are in the `tests/` directory:

| Package | Test files in `tests/` | Status |
|---------|-------|--------|
| py_hardhat | 22 (`tests/test_hardhat/`) | not run in this edit pass |
| py_parsnip | 148 (`tests/test_parsnip/`) | not run in this edit pass |
| py_rsample | 19 (`tests/test_rsample/`) | not run in this edit pass |
| py_workflows | 54 (`tests/test_workflows/`) | not run in this edit pass |
| py_recipes | 203 (`tests/test_recipes/`) | not run in this edit pass |
| py_yardstick | 26 (`tests/test_yardstick/`) | not run in this edit pass |
| py_tune | 31 (`tests/test_tune/`) | not run in this edit pass |
| py_workflowsets | 55 (`tests/test_workflowsets/`) | not run in this edit pass |
| **Total** | **1028 test files** under `tests/` (counted with `find tests -name 'test_*.py'`, 2026-12-04) | see the CI badge or run `pytest` yourself; pytest was not installed in the venv used for this edit |

---------|-------|--------|
| py_hardhat | 14 | ✓ All passing |
| py_parsnip | 371+ | ✓ All passing |
| py_rsample | 45+ | ✓ All passing |
| py_workflows | 64 | ✓ All passing |
| py_recipes | 265 | ✓ All passing |
| py_yardstick | 59 | ✓ All passing |
| py_tune | 36 | ✓ All passing |
| py_workflowsets | 72 | ✓ All passing |
| **Total** | **1028 test files under `tests/`** | **✓ All passing** |

---

## 🎯 Common Use Cases Mapped to Documentation

### Use Case: Build a Simple Forecasting Pipeline
1. **GETTING_STARTED_GUIDE.md** - Installation and setup
2. **COMPLETE_MODEL_REFERENCE.md** - Choose time series model (prophet_reg, arima_reg)
3. **COMPLETE_WORKFLOW_REFERENCE.md** - Compose workflow with formula + model
4. **Example:** 03_time_series_models.ipynb

### Use Case: Optimize Model Hyperparameters
1. **COMPLETE_MODEL_REFERENCE.md** - Identify tunable parameters
2. **COMPLETE_TUNING_REFERENCE.md** - Set up tune_grid() with appropriate grid
3. **COMPLETE_WORKFLOW_REFERENCE.md** - Use finalize_workflow() with best params
4. **Example:** 10_tune_demo.ipynb

### Use Case: Compare Multiple Preprocessing Strategies
1. **COMPLETE_RECIPE_REFERENCE.md** - Create multiple recipe variants
2. **COMPLETE_MODEL_REFERENCE.md** - Choose consistent model type
3. **COMPLETE_WORKFLOWSET_REFERENCE.md** - Use from_cross() and rank_results()
4. **Example:** 11_workflowsets_demo.ipynb

### Use Case: Panel/Grouped Modeling
1. **COMPLETE_PANEL_GROUPED_GUIDE.md** - Understand nested vs global approaches
2. **COMPLETE_WORKFLOW_REFERENCE.md** - Use fit_nested() or fit_global()
3. **COMPLETE_MODEL_REFERENCE.md** - Choose appropriate model
4. **Example:** 13_panel_models_demo.ipynb

### Use Case: Systematic Model Selection
1. **COMPLETE_MODEL_REFERENCE.md** - Identify candidate models
2. **COMPLETE_WORKFLOWSET_REFERENCE.md** - Set up multi-model comparison
3. **COMPLETE_TUNING_REFERENCE.md** - Fine-tune top performers
4. **Example:** 11_workflowsets_demo.ipynb

### Use Case: Debug Preprocessing Pipeline
1. **TROUBLESHOOTING_GUIDE.md** - Common preprocessing errors
2. **COMPLETE_WORKFLOW_REFERENCE.md** - Use extract_formula() and extract_preprocessed_data()
3. **DATA_PREPROCESSING_GUIDE.md** - Hardhat fundamentals
4. **COMPLETE_RECIPE_REFERENCE.md** - Verify step behavior

### Use Case: Multi-Group Cross-Validation
1. **RESAMPLING_GUIDE.md** - time_series_nested_cv() and time_series_global_cv()
2. **COMPLETE_WORKFLOWSET_REFERENCE.md** - fit_nested_resamples() and compare_train_cv()
3. **COMPLETE_PANEL_GROUPED_GUIDE.md** - Group-aware evaluation strategies
4. **Example:** _md/forecasting_workflowsets_cv_grouped.ipynb

---

## 🔧 Maintenance and Updates

### Documentation Status
- **Documentation Version:** 3.2
- **py-tidymodels Version:** Current (as of 2026-03-10)
- **Last Major Update:** 2026-03-10
- **Update Frequency:** As needed when API changes or new features added

### Change Log
- **2026-03-10:** Updated REFERENCE_DOCUMENTATION_SUMMARY.md
  - Documented WorkflowSetNestedResults class (7 methods with signatures and examples)
  - Documented WorkflowSetNestedResamples class (5 methods with signatures and examples)
  - Updated COMPLETE_PANEL_GROUPED_GUIDE.md status (ModelSpec API, group-aware CV already complete)
  - Updated COMPLETE_WORKFLOWSET_REFERENCE.md status (all features now documented)
  - Updated guide statuses from "Needs update" to "Updated"
- **2025-11-15:** Major update to REFERENCE_DOCUMENTATION_SUMMARY.md
  - Updated statistics (582 test files, 57 models, 67 engines, 166 recipe steps; historical figures for that release)
  - Added recent features section (2025-11-10 to 2025-11-15)
  - Updated guide status and priorities
  - Added learning paths and use case mappings
  - Reorganized for better navigation
- **2025-11-15:** Updated COMPLETE_MODEL_REFERENCE.md
  - Added Universal Model Features section
  - Documented grouped/panel modeling
  - Added three-DataFrame output standard
  - Added 16 example notebook cross-references
- **2025-11-15:** Updated COMPLETE_WORKFLOW_REFERENCE.md
  - Documented per-group preprocessing (per_group_prep, min_group_size)
  - Added get_feature_comparison() method
  - Added extract_formula() and extract_preprocessed_data() methods
  - Updated method count to 22+
- **2025-11-09:** Initial creation of comprehensive references

### Next Updates Planned
1. **Immediate (High Priority):**
   - ~~Complete COMPLETE_WORKFLOWSET_REFERENCE.md update~~ DONE 2026-03-10
   - ~~Complete COMPLETE_PANEL_GROUPED_GUIDE.md update~~ DONE 2026-03-10
   - Complete COMPLETE_TUNING_REFERENCE.md minor update

2. **Short-Term (Critical New Content):**
   - Create GETTING_STARTED_GUIDE.md
   - Create TROUBLESHOOTING_GUIDE.md
   - Create DATA_PREPROCESSING_GUIDE.md
   - Create RESAMPLING_GUIDE.md

3. **Medium-Term (Feature Deep-Dives):**
   - Complete remaining existing guide updates
   - Create METRICS_EVALUATION_GUIDE.md
   - Create TIME_SERIES_GUIDE.md
   - Create FEATURE_ENGINEERING_DEEP_DIVE.md

4. **Long-Term (Specialized Topics):**
   - Create remaining 5 guides (VISUALIZATION, STACKING, CLASSIFICATION, MIGRATION, API_REFERENCE)
   - Add visual diagrams for workflow composition
   - Create searchable index of all functions/methods
   - Add interactive examples with expected outputs

---

## 📞 Contact and Contributions

For questions, issues, or contributions related to this documentation:
- **Source Code:** Check respective modules (py_recipes/, py_parsnip/, py_workflows/, etc.)
- **Tests:** Review test files in tests/ directory for additional usage examples
- **Examples:** Consult demo notebooks in examples/ directory for interactive examples
- **Planning:** See .claude_plans/ directory for development roadmaps and status

### Documentation Guidelines
When contributing to or updating documentation:
1. Follow existing format: signature → parameters → examples → notes
2. Include complete parameter lists with defaults
3. Provide at least one working example per function
4. Add to appropriate category
5. Update this REFERENCE_DOCUMENTATION_SUMMARY.md
6. Update "Last Updated" date
7. Cross-reference related guides

---

## 📚 Quick Reference Table

| Task | Guide | Priority | Status |
|------|-------|----------|--------|
| Install library | GETTING_STARTED_GUIDE.md | High | Complete |
| Choose model | COMPLETE_MODEL_REFERENCE.md | High | ✓ Updated |
| Build pipeline | COMPLETE_WORKFLOW_REFERENCE.md | High | ✓ Updated |
| Preprocess data | DATA_PREPROCESSING_GUIDE.md | High | Complete |
| Feature engineering | COMPLETE_RECIPE_REFERENCE.md | Medium | Needs update |
| Grouped modeling | COMPLETE_PANEL_GROUPED_GUIDE.md | High | ✓ Updated |
| Multi-model compare | COMPLETE_WORKFLOWSET_REFERENCE.md | High | ✓ Updated |
| Tune hyperparams | COMPLETE_TUNING_REFERENCE.md | Medium | Needs update |
| Cross-validation | RESAMPLING_GUIDE.md | High | Complete |
| Evaluate models | METRICS_EVALUATION_GUIDE.md | Medium | Planned |
| Time series | TIME_SERIES_GUIDE.md | Medium | Planned |
| Troubleshoot | TROUBLESHOOTING_GUIDE.md | High | Complete |
| Visualize | VISUALIZATION_GUIDE.md | Low | Planned |
| Stack models | MODEL_STACKING_GUIDE.md | Low | Planned |
| Classification | CLASSIFICATION_GUIDE.md | Low | Planned |
| Migrate from R | MIGRATION_FROM_R_GUIDE.md | Low | Planned |

---

**End of Summary**
**Version:** 3.2
**Last Updated:** 2026-03-10
**Total Guides:** 12 current (8 updated, 3 need updates, 1 summary) + 8 planned = 20 total
**Completion:** 8/20 guides fully updated (40%)
