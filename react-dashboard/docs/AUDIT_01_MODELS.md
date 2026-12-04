# Audit 01: Model Definitions & Engine Coverage

**Auditor:** model-auditor agent
**Date:** 2026-02-20
**Scope:** Compare `react-dashboard/frontend/src/data/modelDefinitions.ts` against `py_parsnip` library (ENGINE_REGISTRY + model spec signatures), and `react-dashboard/backend/services/workflow_executor.py` (MODEL_FACTORIES).

---

## Library Baseline

The ENGINE_REGISTRY contains **43 entries** across **40 unique models** (some models have multiple engines). The dashboard defines **32 models**. The backend MODEL_FACTORIES map contains **27 models** (+ 2 Bayesian if pymc is installed = 29).

---

## Model-by-Model Audit

| # | Model (library) | In Dashboard | Engines Match | Params Match | Backend Support | Notes |
|---|----------------|-------------|---------------|-------------|----------------|-------|
| 1 | `null_model` | YES | YES | PARTIAL | YES | Library has `strategy` param (mean/mode). Dashboard has no params. Missing `strategy` param. |
| 2 | `naive_reg` | YES | YES | PARTIAL | YES | Library has `strategy`, `seasonal_period`, `window_size`. Dashboard only has `lag` (not a real param). Should be `strategy`/`seasonal_period`/`window_size`. |
| 3 | `linear_reg` | YES | PARTIAL | YES | YES | Library has 4 engines: `sklearn`, `statsmodels`, `pymc`, `pymc_hierarchical`. Dashboard has 3: `sklearn`, `statsmodels`, `glmnet`. Missing `pymc`+`pymc_hierarchical`; `glmnet` does not exist in library. |
| 4 | `poisson_reg` | YES | PARTIAL | PARTIAL | YES | Library engine: `statsmodels` only. Dashboard lists `sklearn`+`statsmodels`. `sklearn` engine does not exist in registry. Dashboard missing `mixture` param. |
| 5 | `gen_additive_mod` | YES | YES | YES | YES | Engine `pygam` matches. Params `adjust_deg_free`, `select_features` match. |
| 6 | `decision_tree` | YES | YES | YES | YES | Engine `sklearn` matches. Params `tree_depth`, `min_n`, `cost_complexity` match. |
| 7 | `rand_forest` | YES | YES | YES | YES | Engine `sklearn` matches. Params `trees`, `mtry`, `min_n` match. |
| 8 | `bag_tree` | YES | YES | PARTIAL | YES | Engine `sklearn` matches. Library also has `cost_complexity` and `tree_depth` params. Dashboard missing both. |
| 9 | `boost_tree` | YES | YES | PARTIAL | YES | Engines `xgboost`, `lightgbm`, `catboost` match. Library also has `stop_iter`, `quantile`, `quantiles` params. Dashboard missing all three. |
| 10 | `svm_rbf` | YES | YES | YES | YES | All match. |
| 11 | `svm_poly` | YES | YES | PARTIAL | YES | Library also has `margin` param. Dashboard missing it. |
| 12 | `svm_linear` | YES | YES | YES | YES | All match. |
| 13 | `nearest_neighbor` | YES | YES | YES | YES | All match. |
| 14 | `mars` | YES | NO | YES | YES | Library engine is `pyearth`. Dashboard says `earth`. Engine name mismatch. |
| 15 | `mlp` | YES | YES | YES | YES | All match. |
| 16 | `arima_reg` | YES | PARTIAL | PARTIAL | YES | Library has 3 engines: `statsmodels`, `auto_arima`, `statsforecast`. Dashboard has 2 (missing `statsforecast`). Library also has `seasonal_ar`, `seasonal_differences`, `seasonal_ma` params. Dashboard missing all three seasonal params. |
| 17 | `sarimax_reg` | YES | YES | YES | YES | **DEPRECATED** in library (use `arima_reg`). Dashboard still lists it without deprecation warning. |
| 18 | `prophet_reg` | YES | YES | PARTIAL | YES | Dashboard missing `seasonality_mode`, `seasonality_yearly`, `seasonality_weekly`, `seasonality_daily` params. Has `holidays_prior_scale` which is not in the library function signature. |
| 19 | `exp_smoothing` | YES | YES | PARTIAL | YES | Library uses `season` (not `seasonal`). Library `damping` default is `False` (boolean), dashboard default is `0.98` (number). Library `error` default is `'additive'`, `trend`/`season` default is `None`. Dashboard `error` uses `'add'`/`'mul'` but library uses `'additive'`/`'multiplicative'`. |
| 20 | `seasonal_reg` | YES | YES | NO | YES | Library params: `seasonal_period_1`, `seasonal_period_2`, `seasonal_period_3`. Dashboard params: `seasonal_period`, `robust`. Complete param mismatch. |
| 21 | `varmax_reg` | YES | YES | NO | YES | Library params: `non_seasonal_ar`, `non_seasonal_ma`, `trend`. Dashboard params: `order`, `seasonal_order`, `seasonal_period`. Complete param name mismatch. |
| 22 | `arima_boost` | YES | YES | PARTIAL | YES | Engine `hybrid_arima_xgboost` matches. Library has additional params: `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `min_n`, `loss_reduction`, `sample_size`, `mtry`. Dashboard missing these. |
| 23 | `prophet_boost` | YES | YES | PARTIAL | YES | Engine `hybrid_prophet_xgboost` matches. Library has additional params: `seasonality_mode`, `seasonality_yearly/weekly/daily`, `min_n`, `loss_reduction`, `sample_size`, `mtry`. Dashboard has `changepoint_range` but missing many others. |
| 24 | `hybrid_model` | YES | NO | NO | YES | Library engine: `generic_hybrid`. Dashboard engine: `hybrid`. Library params: `model1`, `model2`, `strategy`, `weight1`, `weight2`, `split_point`, `blend_predictions`. Dashboard params: `primary_model` (select), `secondary_model` (select). Names differ and library has more params. |
| 25 | `recursive_reg` | YES | YES | PARTIAL | YES | Engine `skforecast` matches. Library params: `lags`, `differentiation`. Dashboard params: `lags`, `base_model`. `base_model` not in library; `differentiation` missing from dashboard. |
| 26 | `window_reg` | YES | NO | NO | YES | Library engine: `parsnip`. Dashboard engine: `skforecast`. Library params: `window_size`, `method`, `weights`, `min_periods`. Dashboard params: `window_size`, `horizon`. Engine mismatch + param mismatch. |
| 27 | `manual_reg` | YES | YES | PARTIAL | YES | Library has `coefficients`, `intercept` params. Dashboard has no params. |
| 28 | `rule_fit` | YES | YES | PARTIAL | YES | Library has `max_rules`, `tree_depth`, `penalty`, `tree_generator`. Dashboard has `max_rules`, `tree_size` (should be `tree_depth`). Missing `penalty`, `tree_generator`. `tree_size` name is wrong. |
| 29 | `pls` | YES | YES | PARTIAL | YES | Library has `num_comp`, `predictor_prop`. Dashboard has `num_comp`, `scale`. `scale` not in library; `predictor_prop` missing from dashboard. |
| 30 | `poisson_bayes` | YES | YES | PARTIAL | YES (conditional) | Library params: `prior_intercept`, `prior_coefs`, `draws`, `tune`, `chains`, `target_accept`, `random_seed`, `progressbar`. Dashboard params: `samples`, `chains`, `prior_scale`. `samples` should be `draws`; `prior_scale` not in library; missing `tune`, `prior_intercept`, `prior_coefs`, `target_accept`. |
| 31 | `logistic_bayes` | YES | YES | PARTIAL | YES (conditional) | Same issues as `poisson_bayes`. `samples` should be `draws`; `prior_scale` not in library. |
| 32 | `neural_prophet_reg` | **NO** | N/A | N/A | **NO** | Not in dashboard or backend. Library engine: `neuralprophet`. 15 tunable params. |
| 33 | `panel_reg` | **NO** | N/A | N/A | **NO** | Not in dashboard or backend. Library engine: `statsmodels`. Params: `random_effects`, `penalty`, `intercept`. |
| 34 | `tbats_reg` | **NO** | N/A | N/A | **NO** | Not in dashboard or backend. Library engine: `statsforecast`. Params: `seasonal_periods`, `use_box_cox`, `use_trend`, `use_arma_errors`. |
| 35 | `theta_reg` | **NO** | N/A | N/A | **NO** | Not in dashboard or backend. Library engine: `statsforecast`. Params: `theta`, `decomposition_type`, `seasonal_period`. |
| 36 | `croston_reg` | **NO** | N/A | N/A | **NO** | Not in dashboard or backend. Library engine: `statsforecast`. Params: `method`. |

---

## Summary

### Missing Models (5 models not in dashboard)

| Model | Category | Engine | Why Important |
|-------|----------|--------|---------------|
| `neural_prophet_reg` | Time Series | neuralprophet | Deep learning time series with AR-Net, 15 params |
| `panel_reg` | Panel/Grouped | statsmodels | Fixed/random effects for panel data |
| `tbats_reg` | Time Series | statsforecast | TBATS for complex seasonality |
| `theta_reg` | Time Series | statsforecast | Theta method forecasting |
| `croston_reg` | Time Series | statsforecast | Intermittent demand forecasting |

### Missing from Backend MODEL_FACTORIES (7 models)

All 5 models above, plus:
- `neural_prophet_reg` - no import or factory entry
- `panel_reg` - no import or factory entry
- `tbats_reg` - no import or factory entry
- `theta_reg` - no import or factory entry
- `croston_reg` - no import or factory entry

### Engine Mismatches (5 models)

| Model | Dashboard Engine | Library Engine | Issue |
|-------|-----------------|---------------|-------|
| `linear_reg` | `sklearn`, `statsmodels`, `glmnet` | `sklearn`, `statsmodels`, `pymc`, `pymc_hierarchical` | `glmnet` does not exist; missing `pymc`/`pymc_hierarchical` |
| `poisson_reg` | `sklearn`, `statsmodels` | `statsmodels` | `sklearn` engine does not exist in registry |
| `mars` | `earth` | `pyearth` | Name mismatch |
| `hybrid_model` | `hybrid` | `generic_hybrid` | Name mismatch |
| `window_reg` | `skforecast` | `parsnip` | Wrong engine entirely |

### Partial Engine Coverage (2 models)

| Model | Dashboard Engines | Library Engines | Missing |
|-------|------------------|----------------|---------|
| `arima_reg` | `statsmodels`, `auto_arima` | `statsmodels`, `auto_arima`, `statsforecast` | `statsforecast` |
| `linear_reg` | `sklearn`, `statsmodels`, `glmnet` | `sklearn`, `statsmodels`, `pymc`, `pymc_hierarchical` | `pymc`, `pymc_hierarchical` (and `glmnet` is phantom) |

### Parameter Mismatches (22 models with issues)

| Severity | Count | Examples |
|----------|-------|---------|
| Complete mismatch | 3 | `seasonal_reg`, `varmax_reg`, `hybrid_model` |
| Wrong param names | 4 | `naive_reg` (`lag`->`strategy`), `rule_fit` (`tree_size`->`tree_depth`), `poisson_bayes`/`logistic_bayes` (`samples`->`draws`) |
| Missing params | 13 | `arima_reg` missing seasonal params, `boost_tree` missing `quantile`/`quantiles`/`stop_iter`, `prophet_reg` missing `seasonality_mode`, etc. |
| Extra phantom params | 4 | `pls` has `scale`, `recursive_reg` has `base_model`, `prophet_reg` has `holidays_prior_scale`, `poisson_reg` missing `mixture` |
| Value mismatches | 1 | `exp_smoothing`: `'add'`/`'mul'` vs `'additive'`/`'multiplicative'`, `damping` type boolean vs number |

### Deprecated Model Still Listed

- `sarimax_reg` is deprecated in library (use `arima_reg` instead) but dashboard lists it without any deprecation notice.

---

## Gap Counts

| Metric | Count |
|--------|-------|
| Library models | 40 |
| Dashboard models | 32 |
| Models missing from dashboard | **5** |
| Models missing from backend | **5** (same 5) |
| Engine mismatches | **5** |
| Partial engine coverage | **2** |
| Parameter mismatches (any) | **22** of 32 |
| Fully correct (engines + params) | **7** of 32 (`gen_additive_mod`, `decision_tree`, `rand_forest`, `svm_rbf`, `svm_linear`, `nearest_neighbor`, `mlp`) |
| Deprecated model still listed | **1** (`sarimax_reg`) |
