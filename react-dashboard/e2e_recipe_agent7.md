# E2E Recipe Test Report - Agent 7: Financial & Advanced Steps

**Date:** 2026-03-06
**Dataset:** refinery_margins.csv (1920 rows, 10 groups by country)
**Target:** refinery_kbd | **Date:** date | **Group:** country

## Summary

| Test | Step | Model | Mode | Status | Output Rows | Stats Rows | Notes |
|------|------|-------|------|--------|-------------|------------|-------|
| 7A | step_oscillators | rand_forest (sklearn) | nested | PASS | 1660 | 190 | RSI+MACD on brent, window=14 |
| 7B | step_trend | boost_tree (xgboost) | nested | PASS | 1900 | 190 | ADX with brent/dubai/wti |
| 7C | step_volatility | linear_reg (sklearn) | nested | PASS | 1346 | 210 | Bollinger, window=20, rows reduced by naomit |
| 7D | step_risk | decision_tree (sklearn) | nested | PASS | 1920 | 290 | Drawdown on brent (hurst=false) |
| 7E | step_permutation_entropy | nearest_neighbor (sklearn) | standard | PASS | 1920 | 24 | order=3 on brent+dubai; **required bug fix** |

**Overall: 5/5 PASS**

## Bug Found and Fixed

### BUG-7E: step_permutation_entropy passes invalid `delay` parameter

**File:** `react-dashboard/backend/services/workflow_executor.py` line 1252

**Problem:** The executor passed `delay=1` to `recipe.step_permutation_entropy()`, but the recipe step does not accept a `delay` parameter. Its signature accepts: `columns`, `window`, `order`, `normalize`, `date_col`, `group_col`, `prefix`, `skip`, `id`.

**Error message:** `Recipe.step_permutation_entropy() got an unexpected keyword argument 'delay'`

**Fix applied:** Replaced `delay` parameter with `window` parameter (which the step actually supports):
```python
# Before (broken):
order = step_params.get("order", 3)
delay = step_params.get("delay", 1)
recipe = recipe.step_permutation_entropy(columns=cols, order=order, delay=delay)

# After (fixed):
order = step_params.get("order", 3)
window = step_params.get("window", None)
recipe = recipe.step_permutation_entropy(columns=cols, order=order, window=window)
```

**Verification:** Re-ran Test 7E after fix -- completed successfully with no workflow errors.

## Test Details

### Test 7A: step_oscillators (RSI + MACD)
- **Job ID:** 4bd460c6-c4d1-476d-95f8-e1f9dad43eba
- **Model:** rand_forest (sklearn, trees=50)
- **Steps:** step_oscillators(columns=["brent"], window=14) + step_naomit
- **Results:** 1660 output rows (260 removed by naomit after oscillator NaN warmup), 190 stats rows
- **Sample metrics (Algeria):** RMSE=29.38, MAE=20.22, R²=0.916

### Test 7B: step_trend (ADX)
- **Job ID:** dee75062-ec4e-49b6-a179-fb7b676c0dd9
- **Model:** boost_tree (xgboost, trees=50)
- **Steps:** step_trend(close_col="brent", high_col="dubai", low_col="wti") + step_naomit
- **Results:** 1900 output rows, 190 stats rows
- **Sample metrics (Algeria):** RMSE=0.21, MAE=0.15, MAPE=0.03% (excellent fit)

### Test 7C: step_volatility (Bollinger)
- **Job ID:** 71ab7b16-8104-421f-8a7c-f5ca9e1ca13a
- **Model:** linear_reg (sklearn)
- **Steps:** step_volatility(close_col="brent", high_col="dubai", low_col="wti", window=20) + step_naomit
- **Results:** 1346 output rows (574 removed by naomit after volatility window warmup), 210 stats rows
- **Sample metrics (Algeria):** RMSE=75.94, MAE=52.52

### Test 7D: step_risk
- **Job ID:** 88210031-57f2-438f-a887-f0360383e5a9
- **Model:** decision_tree (sklearn)
- **Steps:** step_risk(close_col="brent", drawdown=true, hurst=false) + step_naomit
- **Results:** 1920 output rows, 290 stats rows
- **Sample metrics (Algeria):** RMSE=0.0 (decision tree perfect train fit, expected)

### Test 7E: step_permutation_entropy
- **Job ID:** a8b64fe7-27b4-42fb-a391-d5558a48000b (after fix)
- **Model:** nearest_neighbor (sklearn)
- **Steps:** step_permutation_entropy(columns=["brent", "dubai"], order=3) + step_naomit
- **Fit mode:** standard (not nested)
- **Results:** 1920 output rows, 24 stats rows
- **Sample metrics (global):** RMSE=1227.94, MAE=827.37
