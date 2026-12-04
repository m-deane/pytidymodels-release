# extract_outputs() Research Documentation

## Executive Summary

The `extract_outputs()` method is the **standardized interface** for extracting comprehensive model results across py-tidymodels. It returns a three-DataFrame tuple: `(outputs, coefficients, stats)` containing observation-level, parameter-level, and aggregate metrics.

**Key Finding for Dashboard**: The current backend (`workflow_executor.py`) uses `collect_predictions()` and `collect_metrics()` from `WorkflowSetResults`, which provides **CV fold-level** data. To get actual **train/test fitted values and forecasts**, we need to:

1. Use `fit_nested()` or `fit_global()` instead of `fit_resamples()`/`fit_nested_resamples()`
2. Call `extract_outputs()` on the resulting `WorkflowSetNestedResults` object
3. This provides the complete observation-level data needed for forecast plots and residual analysis

---

## Class Hierarchy and extract_outputs() Availability

### 1. ModelFit (Base Level)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_parsnip/model_spec.py`
**Lines**: 632-692

```python
def extract_outputs(
    self,
    conformal_alpha: Optional[Union[float, list]] = None,
    conformal_method: str = 'auto'
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

**Returns**: `(outputs, coefficients, stats)`

**Outputs DataFrame columns**:
- `date` (for time series)
- `actuals` - actual y values
- `fitted` - training predictions
- `forecast` - test predictions (if `evaluate()` was called)
- `residuals` - actuals - fitted/forecast
- `split` - 'train' | 'test' | 'forecast'
- `.pred_lower`, `.pred_upper` (if conformal_alpha provided)

**Coefficients DataFrame columns**:
- `variable` - predictor name
- `coefficient` - parameter estimate
- `std_error` - standard error
- `p_value` - statistical significance
- `ci_lower`, `ci_upper` - confidence intervals
- `vif` - variance inflation factor (multicollinearity)

**Stats DataFrame columns**:
- `metric` - metric name (rmse, mae, r_squared, etc.)
- `value` - metric value
- `split` - 'train' | 'test' | 'forecast'
- Model-level diagnostics (AIC, BIC, log-likelihood for statsmodels)

**Usage**:
```python
# Basic usage
fit = linear_reg().fit(train_data, "y ~ x1 + x2")
outputs, coefs, stats = fit.extract_outputs()

# With conformal prediction intervals
outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)

# After evaluation on test set
fit = fit.evaluate(test_data)
outputs, coefs, stats = fit.extract_outputs()  # Now includes test metrics
```

---

### 2. NestedModelFit (Grouped Models)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_parsnip/model_spec.py`
**Lines**: 1642-1763

```python
def extract_outputs(
    self,
    conformal_alpha: Optional[Union[float, list]] = None,
    conformal_method: str = 'auto'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

**Returns**: `(outputs, coefficients, stats)` with **group column added**

**Additional columns**:
- `{group_col}` - the specific group column name (e.g., "store_id", "country")
- `group` - generic group identifier (same as group_col value)

**Key behavior**:
- Combines outputs from all group models
- Preserves `date` column from `group_train_data` and `group_test_data`
- Per-group conformal intervals when `conformal_alpha` provided

**Usage**:
```python
# Fit per-group models
spec = linear_reg()
nested_fit = spec.fit_nested(data, "sales ~ price", group_col="store_id")

# Evaluate on test data
nested_fit = nested_fit.evaluate(test_data)

# Extract with group column
outputs, coefs, stats = nested_fit.extract_outputs()

# Filter to specific group
store_a_outputs = outputs[outputs['store_id'] == 'A']
```

---

### 3. WorkflowFit (Single Workflow)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflows/workflow.py`
**Lines**: 1273-1324

```python
def extract_outputs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

**Returns**: Delegates to underlying `ModelFit.extract_outputs()`

**Usage**:
```python
wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
wf_fit = wf.fit(train_data)
wf_fit = wf_fit.evaluate(test_data)

outputs, coefs, stats = wf_fit.extract_outputs()
```

---

### 4. NestedWorkflowFit (Grouped Workflows)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflows/workflow.py`
**Lines**: 1950-2099

```python
def extract_outputs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

**Returns**: `(outputs, coefficients, stats)` with group columns

**Special handling**:
- Extracts `date` from `group_train_data` and `group_test_data` (lines 2005-2059)
- Adds both specific group column (e.g., "store_id") and generic "group" column
- Handles extraction errors gracefully, continues with successful groups

**Key features**:
- Per-group date preservation for time series
- Robust error handling with warnings for failed groups
- Supports filtering by `outputs['group'] == 'USA'`

**Usage**:
```python
wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
nested_fit = wf.fit_nested(data, group_col="country")
nested_fit = nested_fit.evaluate(test_data)

outputs, coefs, stats = nested_fit.extract_outputs()

# Filter by group
usa_outputs = outputs[outputs['group'] == 'USA']
```

---

### 5. WorkflowSetNestedResults (Multiple Workflows, Grouped)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflowsets/workflowset.py`
**Lines**: 2232-2312

```python
def extract_outputs(self) -> tuple:
```

**Returns**: `(outputs_df, coefs_df, stats_df)` aggregated across **all workflows and groups**

**Additional columns**:
- `wflow_id` - workflow identifier (e.g., "formula_1_linear_reg_2")
- `{group_col}` - specific group column
- `group` - generic group identifier

**Key behavior**:
- Combines outputs from all workflows in the set
- Uses `collect_metrics(by_group=True, split='all')` for stats
- Ensures `group` column matches specific group column (lines 2269-2296)

**Usage**:
```python
wf_set = WorkflowSet.from_cross([formula1, formula2], [model1, model2])
results = wf_set.fit_nested(data, group_col="country")

# Extract all outputs across workflows and groups
outputs, coefs, stats = results.extract_outputs()

# Filter to specific workflow and group
wf1_usa = outputs[
    (outputs['wflow_id'] == 'formula_1_linear_reg_1') &
    (outputs['group'] == 'USA')
]
```

---

### 6. WorkflowSetNestedResamples (CV Results)
**File**: `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflowsets/workflowset.py`
**Lines**: 2628-2837

**CRITICAL**: **NO extract_outputs() method**

**Available methods**:
- `collect_metrics(by_group=True, summarize=True)` - CV fold metrics
- `rank_results(metric='rmse', by_group=True)` - Ranked workflows
- `extract_best_workflow()` - Best workflow ID
- `autoplot()` - Visualization
- `compare_train_cv()` - Compare train vs CV metrics

**Why no extract_outputs()**:
- CV results contain **fold-level predictions**, not final fitted values
- No single fitted model (K models from K folds)
- Designed for **model selection**, not deployment/forecasting

**Dashboard implication**:
- `fit_nested_resamples()` is for **evaluation only** (comparing models)
- Need `fit_nested()` for **actual forecasts** and observation-level outputs

---

## Method Signatures Summary

| Class | extract_outputs() | Returns | Group Column | Date Column | Conformal |
|-------|------------------|---------|--------------|-------------|-----------|
| ModelFit | ✅ | (outputs, coefs, stats) | ❌ | ✅ | ✅ |
| NestedModelFit | ✅ | (outputs, coefs, stats) | ✅ | ✅ | ✅ |
| WorkflowFit | ✅ | (outputs, coefs, stats) | ❌ | ✅ | ❌* |
| NestedWorkflowFit | ✅ | (outputs, coefs, stats) | ✅ | ✅ | ❌* |
| WorkflowSetNestedResults | ✅ | (outputs, coefs, stats) | ✅ | ✅ | ❌* |
| WorkflowSetNestedResamples | ❌ | - | - | - | - |

*Conformal intervals can be added to individual ModelFit objects before workflow creation

---

## Current Backend Implementation Issues

### Problem 1: Using CV Results Instead of Final Fits

**Current code** (`workflow_executor.py` lines 371-377):
```python
# Use nested resamples for per-group evaluation
results = wf_set.fit_nested_resamples(
    resamples=nested_cv,
    group_col=group_column,
    metrics=metrics,
)
```

**Issue**: Returns `WorkflowSetNestedResamples` which has **NO extract_outputs()**

**What we get**:
- CV fold-level metrics (via `collect_metrics()`)
- Workflow rankings (via `rank_results()`)

**What we DON'T get**:
- Observation-level fitted values
- Observation-level forecasts
- Residuals
- Date-aligned predictions
- Coefficients

### Problem 2: Missing Outputs from fit_resamples

**Current code** (lines 378-414):
```python
elif tuning_method in ("fit_resamples", "none") or not has_tunable_params:
    results = wf_set.fit_resamples(
        resamples=cv,
        metrics=metrics,
        control=control,
    )
```

**Issue**: `fit_resamples()` returns `WorkflowSetResults`, which also has **NO extract_outputs()**

**Available**: Only `collect_predictions()` and `collect_metrics()`

### Problem 3: Coefficients and Stats Not Extracted

**Current code** (lines 476-479):
```python
# Coefficients and stats not directly available from WorkflowSetResults
# These would need to be extracted from individual workflow fits
coefficients = []
stats = []
```

**Issue**: Empty arrays returned to frontend - no model parameters or detailed metrics

---

## Recommended Backend Changes

### Option A: Use fit_nested() for Final Models (RECOMMENDED)

```python
# After CV evaluation, fit final models on full data
if use_nested:
    # Step 1: CV evaluation for model selection
    cv_results = wf_set.fit_nested_resamples(
        resamples=nested_cv,
        group_col=group_column,
        metrics=metrics,
    )

    # Get best workflow
    best_wflow_id = cv_results.extract_best_workflow(metric='rmse', by_group=False)

    # Step 2: Fit final model using best workflow
    # Split data into train/test
    from py_rsample import initial_time_split
    if date_column and date_column in self.data.columns:
        split = initial_time_split(self.data, prop=0.8)
        train_data = split.training()
        test_data = split.testing()
    else:
        from sklearn.model_selection import train_test_split
        train_data, test_data = train_test_split(self.data, test_size=0.2, random_state=42)

    # Fit best workflow on train, evaluate on test
    best_wf = wf_set.workflows[best_wflow_id]
    final_results = best_wf.fit_nested(
        data=train_data,
        group_col=group_column
    )
    final_results = final_results.evaluate(test_data)

    # NOW we can extract outputs
    outputs, coefficients, stats = final_results.extract_outputs()

    # Convert to records for JSON
    outputs_list = outputs.to_dict("records")
    coefficients_list = coefficients.to_dict("records")
    stats_list = stats.to_dict("records")

else:
    # Non-grouped modeling
    cv_results = wf_set.fit_resamples(resamples=cv, metrics=metrics, control=control)
    best_wflow_id = cv_results.extract_best_workflow(metric='rmse')

    # Fit final model
    split = initial_time_split(self.data, prop=0.8) if date_column else initial_split(self.data, prop=0.8)
    train_data = split.training()
    test_data = split.testing()

    best_wf = wf_set.workflows[best_wflow_id]
    final_fit = best_wf.fit(train_data)
    final_fit = final_fit.evaluate(test_data)

    outputs, coefficients, stats = final_fit.extract_outputs()
```

### Option B: Fit All Workflows for Comparison

```python
if use_nested:
    # Fit ALL workflows for comparison dashboard
    results = wf_set.fit_nested(
        data=train_data,
        group_col=group_column
    )
    results = results.evaluate(test_data)

    # Extract outputs for ALL workflows
    outputs, coefficients, stats = results.extract_outputs()

    # outputs has columns: date, {group_col}, group, actuals, fitted, forecast, residuals, split, wflow_id
    # Filter in frontend by wflow_id and group
```

### Option C: Hybrid Approach (CV + Final Fit)

```python
# 1. CV evaluation for all workflows
cv_results = wf_set.fit_nested_resamples(...)
cv_metrics = cv_results.collect_metrics(by_group=True, summarize=True)

# 2. Fit top N workflows on full data
top_n = 5
top_workflows = cv_results.rank_results(metric='rmse', by_group=False, n=top_n)

final_results = []
for _, row in top_workflows.iterrows():
    wflow_id = row['wflow_id']
    wf = wf_set.workflows[wflow_id]

    # Fit this workflow
    fit_result = wf.fit_nested(train_data, group_col=group_column)
    fit_result = fit_result.evaluate(test_data)

    # Extract outputs
    outputs, coefs, stats = fit_result.extract_outputs()

    final_results.append({
        'wflow_id': wflow_id,
        'outputs': outputs.to_dict('records'),
        'coefficients': coefs.to_dict('records'),
        'stats': stats.to_dict('records'),
    })

return {
    'cv_metrics': cv_metrics.to_dict('records'),
    'final_results': final_results,
    'best_workflow': top_workflows.iloc[0]['wflow_id']
}
```

---

## Data Flow Architecture

### Current (Broken) Flow
```
WorkflowSet.fit_nested_resamples()
    ↓
WorkflowSetNestedResamples
    ↓
collect_metrics() → CV fold metrics only
    ↓
Backend returns: {model_stats: [...], outputs: [], coefficients: [], stats: []}
    ↓
Frontend: Cannot plot forecasts (no observation-level data)
```

### Recommended Flow
```
WorkflowSet.fit_nested()
    ↓
WorkflowSetNestedResults
    ↓
extract_outputs()
    ↓
(outputs, coefficients, stats) DataFrames
    ↓
Backend returns: {
    outputs: [{date, group, actuals, fitted, forecast, split, wflow_id}, ...],
    coefficients: [{wflow_id, group, variable, coefficient, p_value}, ...],
    stats: [{wflow_id, group, metric, value, split}, ...]
}
    ↓
Frontend: Plot forecasts, residuals, model parameters, grouped comparisons
```

---

## Output DataFrame Schemas

### outputs DataFrame
```python
{
    'date': '2023-01-01',           # datetime (optional, for time series)
    'group': 'USA',                 # group identifier (optional, for nested fits)
    'store_id': 'USA',              # specific group column (optional)
    'wflow_id': 'formula_1_lr_1',   # workflow identifier (WorkflowSet only)
    'actuals': 123.45,              # actual y value
    'fitted': 120.30,               # training prediction (split='train')
    'forecast': 125.10,             # test prediction (split='test')
    'residuals': 3.15,              # actuals - fitted/forecast
    'split': 'train',               # 'train' | 'test' | 'forecast'
    '.pred_lower': 118.0,           # conformal lower bound (optional)
    '.pred_upper': 127.0,           # conformal upper bound (optional)
}
```

### coefficients DataFrame
```python
{
    'wflow_id': 'formula_1_lr_1',   # workflow identifier (WorkflowSet only)
    'group': 'USA',                 # group identifier (optional)
    'variable': 'price',            # predictor name
    'coefficient': -2.35,           # parameter estimate
    'std_error': 0.15,              # standard error
    't_statistic': -15.67,          # t-statistic (statsmodels)
    'p_value': 0.0001,              # statistical significance
    'ci_lower': -2.64,              # 95% CI lower
    'ci_upper': -2.06,              # 95% CI upper
    'vif': 1.23,                    # variance inflation factor
    'importance': 0.45,             # feature importance (tree models)
}
```

### stats DataFrame
```python
{
    'wflow_id': 'formula_1_lr_1',   # workflow identifier (WorkflowSet only)
    'group': 'USA',                 # group identifier (optional)
    'metric': 'rmse',               # metric name
    'value': 12.34,                 # metric value
    'split': 'train',               # 'train' | 'test' | 'forecast'
    # Model diagnostics (statsmodels)
    'aic': 1234.56,
    'bic': 1245.67,
    'log_likelihood': -612.28,
    'df_resid': 95,
}
```

---

## Examples from Codebase

### Example 1: Single Model with Evaluation
```python
# From tests or examples
from py_parsnip import linear_reg

# Fit and evaluate
fit = linear_reg().fit(train_data, "sales ~ price + advertising")
fit = fit.evaluate(test_data)

# Extract outputs
outputs, coefs, stats = fit.extract_outputs()

# outputs has:
# - train rows with split='train', fitted values
# - test rows with split='test', forecast values
# - all with actuals, residuals

# coefs has:
# - price coefficient, p-value, CI
# - advertising coefficient, p-value, CI

# stats has:
# - train RMSE, MAE, R²
# - test RMSE, MAE, R²
```

### Example 2: Grouped Models
```python
# Fit per-country models
spec = linear_reg()
nested_fit = spec.fit_nested(data, "sales ~ price", group_col="country")
nested_fit = nested_fit.evaluate(test_data)

outputs, coefs, stats = nested_fit.extract_outputs()

# outputs has country column:
# date, country, group, actuals, fitted, forecast, residuals, split

# Filter to USA
usa_outputs = outputs[outputs['country'] == 'USA']
```

### Example 3: WorkflowSet with Multiple Workflows and Groups
```python
from py_workflowsets import WorkflowSet

wf_set = WorkflowSet.from_cross(
    formulas=["sales ~ price", "sales ~ price + advertising"],
    models=[linear_reg(), rand_forest()]
)

# Fit nested (one model per workflow per group)
results = wf_set.fit_nested(train_data, group_col="country")
results = results.evaluate(test_data)

outputs, coefs, stats = results.extract_outputs()

# outputs has:
# wflow_id, country, group, date, actuals, fitted, forecast, residuals, split

# Filter to specific workflow and country
wf1_usa = outputs[
    (outputs['wflow_id'] == 'formula_1_linear_reg_1') &
    (outputs['country'] == 'USA')
]
```

---

## Key Insights for Dashboard Development

### 1. Two-Phase Approach
- **Phase 1: Model Selection** via `fit_resamples()` or `fit_nested_resamples()` → CV metrics
- **Phase 2: Final Deployment** via `fit()` or `fit_nested()` → extract_outputs()

### 2. extract_outputs() is the "Final Outputs" Interface
- Available on: ModelFit, NestedModelFit, WorkflowFit, NestedWorkflowFit, WorkflowSetNestedResults
- NOT available on: CV result classes (WorkflowSetResamples, WorkflowSetNestedResamples)

### 3. Grouped Data Handling
- `fit_nested()` fits **separate models per group** (panel/hierarchical modeling)
- `fit_global()` fits **single model with group as feature** (pooled modeling)
- Both support `extract_outputs()` with group column

### 4. Date Column Preservation
- Critical for time series forecasting plots
- Extracted from `group_train_data` and `group_test_data` (NestedWorkflowFit)
- Included in outputs DataFrame automatically

### 5. Conformal Prediction Intervals
- Available on ModelFit and NestedModelFit
- Add `.pred_lower` and `.pred_upper` columns to outputs
- Per-group intervals for nested models

---

## Recommended Backend API Changes

### 1. Add Final Fit Endpoint
```python
@app.post("/api/workflow/fit_final")
async def fit_final_workflow(
    job_id: str,
    workflow_id: str,  # Selected from CV results
    train_test_split: float = 0.8
):
    """
    Fit final model on train/test split for deployment.
    Returns extract_outputs() results.
    """
    # Load best workflow from CV results
    # Split data into train/test
    # Fit workflow
    # Call extract_outputs()
    # Return outputs, coefficients, stats
```

### 2. Modify Execution to Support Both CV and Final Fit
```python
def execute(self, mode='cv'):
    """
    mode='cv': CV evaluation only (current behavior)
    mode='final': Final fit on train/test split
    mode='both': CV evaluation + final fit
    """
```

### 3. Update Response Schema
```python
{
    'cv_results': {
        'metrics': [...],  # CV fold metrics
        'rankings': [...], # Workflow rankings
    },
    'final_results': {
        'outputs': [...],      # Observation-level data
        'coefficients': [...], # Model parameters
        'stats': [...],        # Aggregate metrics
    },
    'metadata': {...}
}
```

---

## References

### Code Files
1. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_parsnip/model_spec.py`
   - ModelFit.extract_outputs() (lines 632-692)
   - NestedModelFit.extract_outputs() (lines 1642-1763)

2. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflows/workflow.py`
   - WorkflowFit.extract_outputs() (lines 1273-1324)
   - NestedWorkflowFit.extract_outputs() (lines 1950-2099)

3. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_workflowsets/workflowset.py`
   - WorkflowSetNestedResults.extract_outputs() (lines 2232-2312)
   - WorkflowSetNestedResamples (lines 2628-2837) - NO extract_outputs()

4. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/backend/services/workflow_executor.py`
   - Current implementation using CV results only

### Documentation
- CLAUDE.md: Project overview and architecture
- .claude_plans/model_outputs.md: Three-DataFrame pattern specification
- examples/: 63 Jupyter notebooks demonstrating usage patterns

---

## Next Steps for Dashboard Implementation

1. **Immediate**: Modify `workflow_executor.py` to support final fit mode
2. **Add**: Train/test split logic for time series and cross-sectional data
3. **Implement**: extract_outputs() extraction and JSON serialization
4. **Frontend**: Update to handle observation-level data for plots
5. **Testing**: Verify date column preservation and group filtering
6. **Enhancement**: Add conformal prediction interval support

---

## Conclusion

The `extract_outputs()` method is **essential** for production model deployment and visualization. The current dashboard backend uses CV evaluation methods that **cannot provide observation-level outputs**.

To enable forecast plots, residual analysis, and model parameter inspection, the backend must:
1. Separate CV evaluation (model selection) from final fitting (deployment)
2. Use `fit_nested()` or `fit()` on train/test splits
3. Call `extract_outputs()` on the resulting fits
4. Serialize the three DataFrames to JSON for frontend consumption

This aligns with the py-tidymodels philosophy: CV for evaluation, final fits for deployment.
