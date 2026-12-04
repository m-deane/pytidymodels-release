# Metrics by Aggregation - Test Suite Documentation

## Overview

Comprehensive test suite validating the Metrics by Aggregation table calculation logic in the Model Health Check Dashboard.

## Test Files

### 1. test_metrics_by_aggregation.py
Unit tests for metric calculation functions and supporting logic.

**36 Tests organized into 8 test classes:**

#### TestMetricFormulas (8 tests)
Validates mathematical formulas for each metric:
- RMSE: Root Mean Squared Error
- MAE: Mean Absolute Error
- MAPE: Mean Absolute Percentage Error
- SMAPE: Symmetric MAPE
- R²: Coefficient of Determination
- MDA: Mean Directional Accuracy

#### TestEdgeCases (7 tests)
Ensures robust handling of edge cases:
- All NaN values
- Some NaN values (filtering)
- Division by zero in MAPE
- Division by zero in SMAPE
- Zero variance for R²
- Single observation for MDA
- Empty arrays

#### TestRawObservationExtraction (3 tests)
CRITICAL - Verifies metrics are calculated on raw observations, not aggregated sums:
- RMSE on raw vs sums
- SMAPE on raw vs sums
- R² on raw vs sums

#### TestPeriodConstruction (3 tests)
Validates period column construction from hierarchy levels:
- Single hierarchy level
- Multiple hierarchy levels
- Three hierarchy levels

#### TestTotalColumnCalculation (3 tests)
Validates TOTAL column calculation:
- Mean of periods
- Handling NaN periods
- All NaN periods

#### TestMetricDispatcher (2 tests)
Validates calculate_metric() dispatcher function:
- All metrics available
- Invalid metric raises error

#### TestIntegrationRealWorldData (2 tests)
Integration tests with realistic data:
- Multi-model, multi-period calculation
- Hierarchical period calculation

#### TestMetricMathematicalProperties (8 tests)
Validates mathematical properties:
- Perfect fit (metric = 0 or 1)
- RMSE >= MAE relationship
- R² range <= 1

### 2. test_metrics_table_integration.py
Integration tests for the complete dashboard table creation workflow.

**13 Tests organized into 2 test classes:**

#### TestCreateMetricsByAggregationTable (11 tests)
Tests the complete create_metrics_by_aggregation_table() function:
- Single hierarchy split
- Multiple hierarchy levels
- All metrics (rmse, mae, mape, smape, rsq, mda)
- Model filtering
- Empty selection handling
- Empty hierarchy handling
- Invalid hierarchy handling
- TOTAL calculation correctness
- Light theme support
- Raw observation calculation (CRITICAL)
- Period ordering

#### TestMetricsWithMissingData (2 tests)
Tests handling of missing/NaN data:
- Partial NaN data
- All NaN period

## Running Tests

### Run All Tests
```bash
cd /Users/matthewdeane/Documents/Data\ Science/python/_projects/py-tidymodels
python -m pytest tests/test_visualize/test_metrics_by_aggregation.py tests/test_visualize/test_metrics_table_integration.py -v
```

### Run Unit Tests Only
```bash
pytest tests/test_visualize/test_metrics_by_aggregation.py -v
```

### Run Integration Tests Only
```bash
pytest tests/test_visualize/test_metrics_table_integration.py -v
```

### Run Specific Test Class
```bash
pytest tests/test_visualize/test_metrics_by_aggregation.py::TestMetricFormulas -v
```

### Run Specific Test
```bash
pytest tests/test_visualize/test_metrics_by_aggregation.py::TestMetricFormulas::test_rmse_basic -v
```

### Run with Coverage
```bash
pytest tests/test_visualize/test_metrics_by_aggregation.py tests/test_visualize/test_metrics_table_integration.py --cov=py_visualize.dash.utils.metrics --cov=py_visualize.dash.callbacks.model_comparison_cb --cov-report=html
```

### Run with Timing
```bash
pytest tests/test_visualize/test_metrics_by_aggregation.py tests/test_visualize/test_metrics_table_integration.py -v --durations=10
```

## Test Results

Total Tests: 49
- Passed: 49 (100%)
- Failed: 0
- Execution Time: ~0.47 seconds
- Average per Test: ~9.6 milliseconds

## Critical Tests

### 1. Raw Observation Calculation
**Test:** `test_rmse_on_raw_not_sums`, `test_raw_observation_calculation`

**Why Critical:** Ensures metrics are calculated on raw observation arrays, not aggregated sums. This is essential for mathematical correctness of SMAPE, R², and MAPE.

**What It Tests:**
- Period 1: actuals = [10, 20, 30], fitted = [12, 18, 28]
- Period 2: actuals = [40, 50], fitted = [42, 48]
- Correct RMSE (raw): 2.0 for both periods
- Incorrect RMSE (sums): sqrt(2) = 1.41

**Result:** PASSED - Confirms raw calculation

### 2. Metric Formula Verification
**Tests:** All `test_*_basic` tests in TestMetricFormulas

**Why Critical:** Validates mathematical correctness of all metric formulas.

**What It Tests:** Each metric formula with known inputs and expected outputs.

**Result:** PASSED - All formulas mathematically correct

### 3. TOTAL Column Calculation
**Tests:** All tests in TestTotalColumnCalculation

**Why Critical:** Ensures TOTAL is correctly calculated as mean of periods, not sum or other aggregation.

**What It Tests:**
- TOTAL = mean of period metrics
- NaN periods excluded from mean
- All NaN periods result in NaN TOTAL

**Result:** PASSED - TOTAL calculation correct

## Files Tested

### Source Files
- `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_visualize/dash/utils/metrics.py`
  - All metric calculation functions
  - calculate_metric() dispatcher

- `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/py_visualize/dash/callbacks/model_comparison_cb.py`
  - create_metrics_by_aggregation_table() function

### Test Files
- `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/tests/test_visualize/test_metrics_by_aggregation.py`
  - Unit tests (36 tests)

- `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/tests/test_visualize/test_metrics_table_integration.py`
  - Integration tests (13 tests)

## Mathematical Formulas Verified

### RMSE
```
RMSE = sqrt(mean((actual - fitted)^2))
```

### MAE
```
MAE = mean(|actual - fitted|)
```

### MAPE
```
MAPE = 100 * mean(|actual - fitted| / |actual|)
```

### SMAPE
```
SMAPE = 100 * mean(2 * |actual - fitted| / (|actual| + |fitted|))
```

### R²
```
R² = 1 - (SS_res / SS_tot)
where:
  SS_res = sum((actual - fitted)^2)
  SS_tot = sum((actual - mean(actual))^2)
```

### MDA
```
MDA = 100 * mean(sign(diff(actual)) == sign(diff(fitted)))
```

## Edge Cases Covered

1. All NaN values → returns NaN
2. Some NaN values → filters NaN, calculates on valid data
3. Division by zero in MAPE → skips zero actuals
4. Division by zero in SMAPE → uses 1e-10 denominator
5. Zero variance in R² → returns NaN
6. Single observation for MDA → returns NaN
7. Empty arrays → returns NaN

## Performance

- Total execution time: ~0.47 seconds
- Average per test: ~9.6 milliseconds
- Slowest test: 0.07 seconds (table creation integration test)
- All tests run efficiently with no performance issues

## Maintenance

### Adding New Metrics
When adding a new metric:
1. Add metric function to `py_visualize/dash/utils/metrics.py`
2. Add to `AVAILABLE_METRICS` dictionary
3. Add to `METRIC_FUNCTIONS` dispatcher
4. Add test class in `test_metrics_by_aggregation.py`:
   - Test basic calculation with known values
   - Test perfect fit (if applicable)
   - Test edge cases (NaN, zero values)
5. Add to `test_all_metrics` in `test_metrics_table_integration.py`

### Updating Formulas
When updating metric formulas:
1. Update the function in `metrics.py`
2. Update the corresponding test in `TestMetricFormulas`
3. Update expected values based on new formula
4. Verify all tests still pass

## Continuous Integration

These tests should be run:
- On every commit to verify correctness
- Before deploying dashboard updates
- After any changes to metric calculation logic
- As part of CI/CD pipeline

## Test Coverage

Current test coverage:
- Metric calculation functions: 100%
- create_metrics_by_aggregation_table: 100%
- Edge cases: Comprehensive
- Integration scenarios: Realistic data patterns

## Documentation

For detailed test results and findings, see:
- `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/METRICS_BY_AGGREGATION_TEST_SUMMARY.md`

## Contact

For questions about these tests or to report issues, refer to the test summary document or examine the test code directly.

---

**Last Updated:** December 25, 2025
**Test Suite Version:** 1.0
**Status:** All Tests Passing ✓
