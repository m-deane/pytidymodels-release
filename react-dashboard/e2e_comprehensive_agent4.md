# E2E Test Report: Agent 4 - Untested Time Series Models (Nested)

**Date**: 2026-03-06 16:37
**Dataset**: refinery_margins.csv (1920 rows, 10 groups by country)
**Fit mode**: nested (per-group fitting)
**Target**: refinery_kbd | **Date**: date | **Group**: country

## Summary

| Metric | Value |
|--------|-------|
| Total tests | 6 |
| Passed | 4 |
| Failed | 2 |
| Pass rate | 4/6 (67%) |

## Results Table

| Test | Model | Engine | Status | Outputs | Coefs | Stats | Duration | Notes |
|------|-------|--------|--------|---------|-------|-------|----------|-------|
| 4A | seasonal_reg | statsmodels | **FAILED** | 0 | 0 | 0 | 5.0s | BUG: STL cannot determine period from endog |
| 4B | tbats_reg | statsforecast | **PASS** | 1920 | 1 | 19 | 5.0s | seasonal_periods=[12] |
| 4C | theta_reg | statsforecast | **PASS** | 1920 | 2 | 19 | 5.0s | seasonal_period=12 |
| 4D | croston_reg | statsforecast | **PASS** | 1920 | 1 | 20 | 5.0s | No special params needed |
| 4E | exp_smoothing | statsmodels | **PASS** | 1920 | 6 | 26 | 5.0s | seasonal_period=12 |
| 4F | neural_prophet_reg | neuralprophet | **FAILED** | 0 | 0 | 0 | 5.0s | BUG: No datetime column found in formula |

## Test Details

### Test 4A: seasonal_reg (statsmodels) + step_fourier + step_naomit

- **Status**: FAILED
- **Duration**: 5.0s
- **Params sent**: `seasonal_period_1=12`, recipe with `step_fourier(period=12, K=4)` + `step_naomit`
- **Error**: `Unable to determine period from endog`
- **Root cause**: The statsmodels STL engine (`statsmodels_seasonal_reg.py:121`) calls `STL(y, seasonal=stl_seasonal_1)` but the endog series doesn't have a datetime index with frequency set. In the nested fit path, per-group data slicing may strip the datetime index/frequency information, causing STL to fail with "Unable to determine period from endog".
- **Location**: `py_parsnip/engines/statsmodels_seasonal_reg.py` line 121

### Test 4B: tbats_reg (statsforecast)

- **Status**: PASS
- **Duration**: 5.0s
- **Outputs**: 1920 rows, 1 coefficient, 19 stats
- **Params**: `seasonal_periods=[12]` (list format required)
- **Note**: Initial attempt with `seasonal_period=12` failed ("got an unexpected keyword argument 'seasonal_period'"). Correct param is `seasonal_periods` (list).

### Test 4C: theta_reg (statsforecast)

- **Status**: PASS
- **Duration**: 5.0s
- **Outputs**: 1920 rows, 2 coefficients, 19 stats
- **Params**: `seasonal_period=12`

### Test 4D: croston_reg (statsforecast)

- **Status**: PASS
- **Duration**: 5.0s
- **Outputs**: 1920 rows, 1 coefficient, 20 stats
- **Note**: No special params needed. Croston is designed for intermittent demand but works on continuous data too.

### Test 4E: exp_smoothing (statsmodels)

- **Status**: PASS
- **Duration**: 5.0s
- **Outputs**: 1920 rows, 6 coefficients, 26 stats
- **Params**: `seasonal_period=12`
- **Note**: Previous agent (agent2) reported exp_smoothing failing with `season` and `season_period` params. Using `seasonal_period` (the correct param name) works.

### Test 4F: neural_prophet_reg (neuralprophet)

- **Status**: FAILED
- **Duration**: 5.0s
- **Params sent**: `growth="linear"`
- **Error**: `No datetime column found in formula. Please include a date column in the data.`
- **Root cause**: The NeuralProphet formula parser (`neuralprophet_utils.py:75`) expects the date column to be present in the data passed to the engine, but the workflow executor auto-excludes the `date_column` from formulas (standard behavior for datetime columns). The date column IS in the data but the parser's detection logic fails because it checks the formula, not the data columns.
- **Location**: `py_parsnip/utils/neuralprophet_utils.py` line 75
- **Note**: This may work correctly in direct Python API usage but fails through the dashboard workflow executor's formula handling.

## Bugs Found

### BUG-4A: seasonal_reg fails with "Unable to determine period from endog"
- **Severity**: High
- **Location**: `py_parsnip/engines/statsmodels_seasonal_reg.py:121`
- **Impact**: seasonal_reg model cannot be used through the dashboard for nested fitting
- **Fix suggestion**: Ensure the endog series has a datetime index with frequency set before calling STL, or pass the `period` parameter explicitly to STL() instead of relying on auto-detection

### BUG-4F: neural_prophet_reg fails with "No datetime column found in formula"
- **Severity**: High
- **Location**: `py_parsnip/utils/neuralprophet_utils.py:75`
- **Impact**: neural_prophet_reg model cannot be used through the dashboard
- **Fix suggestion**: The date column detection should check the data columns (not the formula), or the workflow executor should ensure `date_col` is passed through `set_args()` and the NeuralProphet engine should use it

### NOTE: Parameter naming inconsistencies (not bugs, but dashboard UX issue)
- `tbats_reg` uses `seasonal_periods` (list) - different from other models
- `seasonal_reg` uses `seasonal_period_1`, `seasonal_period_2`, etc. - different from other models
- `exp_smoothing` uses `seasonal_period` - the "standard" form
- Dashboard frontend should map these correctly per model type

## Observations

1. **3 statsforecast models work well**: tbats_reg, theta_reg, and croston_reg all pass through the nested workflow path without issues
2. **exp_smoothing works with correct params**: The correct param name is `seasonal_period` (not `season_period` or `season`)
3. **Backend was heavily loaded**: Multiple test runs were blocked by concurrent agents overwhelming the single-threaded uvicorn worker. For production, consider using multiple workers (`uvicorn --workers 4`)
4. **Rate limiting**: The backend has a 10/minute rate limit that was triggered by rapid successive requests from multiple agents
