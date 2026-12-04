# Audit 05: Backend Workflow Executor & API Route Completeness

**Auditor:** backend-sync-auditor
**Date:** 2026-02-20
**Scope:** `react-dashboard/backend/services/workflow_executor.py` and all route files in `react-dashboard/backend/api/routes/`
**Type:** READ-ONLY research (no code changes)

---

## Table 1: Workflow Executor Capabilities

| Capability | Status | Details |
|---|---|---|
| **Model Instantiation Coverage** | Partial (31/40) | MODEL_FACTORIES contains 29 base models + 2 conditional Bayesian (poisson_bayes, logistic_bayes via try/except pymc import). **Missing 5 models:** `panel_reg`, `neural_prophet_reg`, `tbats_reg`, `theta_reg`, `croston_reg` |
| **Recipe Step Mapping** | Strong (~100+ steps) | Giant if/elif chain in `_create_recipe()` maps frontend step JSON to py_recipes method calls. Covers: row ops, imputation, normalization, time series, encoding, feature engineering, dimension reduction, feature selection (including genetic, ensemble, causal), financial indicators, transformations, regime detection. Very comprehensive. |
| **Dual-Path Architecture** | Handled implicitly | The executor does not explicitly check `hasattr(engine, "fit_raw")`. Instead, it relies on `Workflow.fit()` / `Workflow.fit_nested()` / `Workflow.fit_global()` which internally handle path selection. This is correct -- the dual-path logic lives in the workflow/model layer, not the executor. |
| **extract_outputs() Serialization** | Working | `_serialize_results()` calls `extract_outputs()` on WorkflowFit/NestedWorkflowFit. Returns three DataFrames (outputs, coefficients, stats) serialized to JSON-safe dicts. Numpy types converted via `_convert_numpy_types()`. Handles both standard and nested fits. |
| **Optional Dependency Handling** | Working | `pymc` imported via try/except (lines 52-57) with `HAS_PYMC` flag; Bayesian models conditionally added to MODEL_FACTORIES. `shap` imported via try/except (lines 73-78) with `HAS_SHAP` flag; SHAP generation skipped gracefully when unavailable. |
| **conformal_predict() Integration** | Working | In `execute()`, after fitting, if `conformal_alpha` is in config, calls `workflow_fit.conformal_predict()` with method and alpha from config. Results stored in `conformal_predictions` key of results dict. |
| **Nested/Grouped Workflow Support** | Working | Three fit modes fully implemented: `standard` (Workflow.fit), `nested` (Workflow.fit_nested with group_col), `global` (Workflow.fit_global with group_col). Group column auto-excluded from formula in nested/global modes. Per-group CV splits created via `_create_per_group_cv_splits()`. |
| **WorkflowSet Operations** | Working | `_execute_workflowset()` creates WorkflowSet via `from_cross()`, supports `fit_resamples()`, `fit_nested()`, `fit_global()`, `fit_nested_resamples()`, `fit_global_resamples()`. Collects metrics via `collect_metrics()` and `rank_results()`. |
| **CV / Resampling** | Working | Supports `time_series_cv`, `vfold_cv`, `initial_time_split`. Parameters mapped from frontend config (n_folds, initial_window, step_size, etc.). Per-group CV for nested/global modes. |
| **Tuning Methods** | Working (6 methods) | `tune_grid`, `tune_bayes`, `tune_race_anova`, `tune_race_win_loss`, `tune_sim_anneal`, `fit_resamples`. Each method's control object created from frontend config. Results include `show_best()` and `select_best()`. |
| **SHAP Generation** | Working (optional) | If `generate_shap=True` in config and shap is installed, creates ShapEngine and generates SHAP values. Stored in results as serialized arrays. Handles both standard and nested fits. |
| **Progress Reporting** | Working | `_report_progress()` updates status dict with stage name and percentage. WebSocket endpoint in workflow.py streams progress to frontend. |
| **Error Handling** | Working | Try/except around main execution with error details stored in results. Job status set to "failed" with error message. Individual model/group failures logged but don't crash entire run. |
| **Results Persistence** | Working | `save_results()` writes JSON to disk. `load_results()` reads back. Numpy type conversion handles int64, float64, bool_, ndarray, Timestamp, NaT. Results cached in memory via `_results_cache` dict. |

---

## Table 2: Route Endpoints

### workflow.py (Workflow Execution)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/workflow/validate` | POST | **Working** | Validates workflow config JSON (model type, recipe steps, CV settings, tuning params) |
| `/workflow/estimate` | POST | **Working** | Estimates execution time based on data size, model count, CV folds |
| `/workflow/run` | POST | **Working** | Submits workflow for async execution via thread pool. Returns job_id |
| `/workflow/status/{job_id}` | GET | **Working** | Returns job status (pending/running/completed/failed), progress %, elapsed time |
| `/workflow/cancel/{job_id}` | DELETE | **Working** | Sets cancel flag on job (cooperative cancellation) |
| `/workflow/progress/{job_id}` | WebSocket | **Working** | Streams real-time progress updates via WebSocket |
| `/workflow/metrics` | GET | **Working** | Returns list of available metrics (rmse, mae, mape, etc.) with descriptions |
| `/workflow/save` | POST | **Working** | Saves workflow config + results to disk with metadata |
| `/workflow/list` | GET | **Working** | Lists all saved workflows with metadata |
| `/workflow/get/{workflow_id}` | GET | **Working** | Retrieves saved workflow config + results |
| `/workflow/delete/{workflow_id}` | DELETE | **Working** | Deletes saved workflow from disk |
| `/workflow/update/{workflow_id}` | PUT | **Working** | Updates saved workflow metadata (name, description, tags) |

### models.py (Model Definitions)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/models/list` | GET | **Working** | Returns MODEL_DEFINITIONS dict. **Only 20 of 40 models defined** (see gaps below) |
| `/models/{model_type}` | GET | **Working** | Returns single model definition with parameters, tunable ranges, description |
| `/models/validate` | POST | **Working** | Validates model config including tune() range validation |
| `/models/categories` | GET | **Working** | Returns models grouped by category |

**Model definition gaps (16 missing from MODEL_DEFINITIONS):** `poisson_reg`, `gen_additive_mod`, `bag_tree`, `mars`, `pls`, `rule_fit`, `manual_reg`, `seasonal_reg`, `varmax_reg`, `window_reg`, `hybrid_model`, `panel_reg`, `neural_prophet_reg`, `tbats_reg`, `theta_reg`, `croston_reg`

### recipes.py (Recipe Step Definitions)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/recipes/steps` | GET | **Working** | Returns STEP_DEFINITIONS dict (~65 step types across 12 categories) |
| `/recipes/steps/{step_type}` | GET | **Working** | Returns single step definition with parameters |
| `/recipes/validate` | POST | **Working** | Validates recipe step config (type exists, required params present, types correct) |
| `/recipes/categories` | GET | **Working** | Returns steps grouped by category |
| `/recipes/templates` | GET | **Working** | Returns 3 templates: basic_preprocessing, time_series_features, pca_preprocessing |
| `/recipes/templates/{name}` | GET | **Working** | Returns single template |

### data.py (Data Management)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/data/upload` | POST | **Working** | Uploads CSV/Parquet, validates size, parses dates, returns preview + column analysis |
| `/data/list` | GET | **Working** | Lists all uploaded files (from in-memory cache) |
| `/data/{file_id}/columns` | GET | **Working** | Returns column info (dtype, nullable, unique_count, sample_values, suggested_role) |
| `/data/preview/{file_id}` | GET | **Working** | Returns first N rows + column analysis |
| `/data/analyze/{file_id}` | POST | **Working** | Analyzes columns and suggests roles (date, outcome, predictor, group, id) |
| `/data/samples` | GET | **Working** | Lists 3 sample datasets: air_passengers, retail_sales, energy_demand |
| `/data/samples/{name}/load` | POST | **Working** | Generates and loads sample dataset with realistic synthetic data |
| `/data/roles/{file_id}` | POST | **Working** | Sets column roles (outcome, predictors, date, group). Validates columns exist |

### results.py (Results Access)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/results/{job_id}` | GET | **Working** | Returns full results JSON with LRU caching |
| `/results/{job_id}/outputs` | GET | **Working** | Returns outputs DataFrame (actuals, fitted, residuals, forecast) |
| `/results/{job_id}/coefficients` | GET | **Working** | Returns coefficients DataFrame (term, estimate, std_error, p_value, CI, VIF) |
| `/results/{job_id}/stats` | GET | **Working** | Returns stats DataFrame (model-level metrics) |
| `/results/{job_id}/models` | GET | **Working** | Returns list of model IDs in results |
| `/results/{job_id}/groups` | GET | **Working** | Returns list of group names (for nested/global fits) |
| `/results/{job_id}/workflows` | GET | **Working** | Returns list of workflow IDs (for WorkflowSet results) |
| `/results/{job_id}/shap/{model_id}` | GET | **Working** | Returns SHAP values for specific model (from stored results) |
| `/results/{job_id}/pdp/{model_id}` | GET | **Working** | Returns partial dependence plot data for specific model |
| `/results/{job_id}/summary` | GET | **Working** | Returns summary statistics across all models/groups |
| `/results/{job_id}/cv` | GET | **Working** | Returns cross-validation fold-level results |
| `/results/{job_id}/conformal` | GET | **Working** | Returns conformal prediction interval results |

### conformal.py (Conformal Prediction)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/conformal/methods` | GET | **Working** | Returns 5 methods: split, cv+, jackknife+, enbpi, auto (with descriptions, complexity) |
| `/conformal/predict` | POST | **Working** | Runs conformal prediction on stored workflow fit. Requires job_id with completed results |
| `/conformal/compare` | POST | **Working** | Compares multiple conformal methods side-by-side |
| `/conformal/coverage/{workflow_id}` | GET | **Working** | Returns coverage diagnostics (empirical vs nominal coverage) |

### interpret.py (SHAP / Interpretability)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/interpret/shap/summary` | POST | **Working** | Generates SHAP summary plot data from stored SHAP values |
| `/interpret/shap/force` | POST | **Working** | Generates SHAP force plot data for specific observations |
| `/interpret/shap/waterfall` | POST | **Working** | Generates SHAP waterfall plot data for single observation |
| `/interpret/shap/interactions` | POST | **Working** | Generates SHAP interaction values between features |
| `/interpret/shap/temporal` | POST | **Working** | Generates temporal SHAP plot data (SHAP values over time) |
| `/interpret/shap/dependence` | POST | **Working** | Generates SHAP dependence plot data for feature pairs |

### backtest.py (Vintage Backtesting)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/backtest/vintage-cv` | POST | **Working** | Creates VintageCV object with real py_backtest library. Returns split info |
| `/backtest/run` | POST | **Stub** | Has `TODO: Implement actual backtest execution`. Creates record with status="pending" but never executes. Returns job_id without running anything |
| `/backtest/results/{backtest_id}` | GET | **Mock data** | Returns hardcoded mock results if no real results found. Mock includes fabricated metrics, vintage dates, horizon values |
| `/backtest/drift-analysis/{backtest_id}` | GET | **Mock data** | Returns hardcoded mock drift analysis (drift_score=0.15, feature importances) regardless of input |
| `/backtest/visualize/{backtest_id}/{viz_type}` | GET | **Mock data** | Returns mock visualization data for all 4 types (accuracy_over_time, horizon_comparison, vintage_drift, revision_impact) |
| `/backtest/list` | GET | **Working** | Lists all backtest records from in-memory store |
| `/backtest/delete/{backtest_id}` | DELETE | **Working** | Deletes backtest record |

### export.py (Export / Download)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/export/csv` | POST | **Working** | Generates real CSV from results data (outputs, coefficients, stats, or all) |
| `/export/json` | POST | **Working** | Generates real JSON from results data |
| `/export/parquet` | POST | **Working** | Generates real Parquet from results data |
| `/export/pdf` | POST | **Stub** | Returns structured JSON describing PDF content (sections, tables, charts) but does NOT generate actual PDF file. Would need reportlab/weasyprint integration |
| `/export/pptx` | POST | **Stub** | Returns structured JSON describing PPTX content (slides, layouts) but does NOT generate actual PPTX file. Would need python-pptx integration |
| `/export/html` | POST | **Working** | Generates real HTML report with embedded Plotly charts, styled tables, model comparison |
| `/export/download/{filename}` | GET | **Working** | Serves generated export files from disk |

### stacks.py (Model Stacking / Ensembling)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/stacks/create` | POST | **Working** | Validates that referenced job results exist, stores stack config |
| `/stacks/fit` | POST | **Working** | Calls real `ModelStack.from_results()` and `stack.fit()` from py_stacks |
| `/stacks/predict` | POST | **Mock data** | Returns hardcoded mock predictions (random values). Note: py_stacks.predict() is not yet implemented in the library itself |
| `/stacks/weights/{stack_id}` | GET | **Working** | Returns model weights from fitted stack (real data from py_stacks) |
| `/stacks/list` | GET | **Working** | Lists all stack records |
| `/stacks/delete/{stack_id}` | DELETE | **Working** | Deletes stack record |

### story.py (Model Storytelling)

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/story/create` | POST | **Partial** | Validates inputs (job_id exists, audience level valid), stores config. Does NOT call py_story |
| `/story/{story_id}/summary` | GET | **Mock data** | Returns hardcoded mock summary with fabricated text, key findings, model performance. Does not use py_story.ModelStory |
| `/story/{story_id}/features` | GET | **Mock data** | Returns hardcoded mock feature importance data (5 fake features with fake SHAP values) |
| `/story/{story_id}/relationships` | GET | **Mock data** | Returns hardcoded mock relationship data (3 fake features with fabricated PDP-like curves) |
| `/story/{story_id}/interactions` | GET | **Mock data** | Returns hardcoded mock interaction data (1 fake feature pair) |
| `/story/compare` | POST | **Mock data** | Returns hardcoded mock comparison data regardless of inputs |
| `/story/list` | GET | **Working** | Lists all story records |
| `/story/delete/{story_id}` | DELETE | **Working** | Deletes story record |
| `/story/{story_id}/export/{format}` | GET | **Mock data** | Returns mock export path. Does not generate actual files |

---

## Summary of Backend Gaps

### Critical Gaps

1. **5 models missing from executor MODEL_FACTORIES:**
   - `panel_reg` (fixed/random effects panel model)
   - `neural_prophet_reg` (AR-Net deep learning time series)
   - `tbats_reg` (TBATS via statsforecast)
   - `theta_reg` (Theta via statsforecast)
   - `croston_reg` (Croston intermittent demand via statsforecast)

   These models exist in py_parsnip but cannot be selected through the dashboard.

2. **16 models missing from models.py MODEL_DEFINITIONS:**
   The frontend model picker only shows 20 of 40 available models. Missing: `poisson_reg`, `gen_additive_mod`, `bag_tree`, `mars`, `pls`, `rule_fit`, `manual_reg`, `seasonal_reg`, `varmax_reg`, `window_reg`, `hybrid_model`, `panel_reg`, `neural_prophet_reg`, `tbats_reg`, `theta_reg`, `croston_reg`

### Stub / Mock Endpoints

3. **backtest /run endpoint is a TODO stub** -- creates a record but never executes any backtest. The vintage-cv creation works, but running the actual backtest does nothing.

4. **backtest results/drift/visualization endpoints return mock data** -- hardcoded fabricated metrics regardless of input.

5. **stacks /predict returns mock data** -- this is partially justified since py_stacks.predict() is itself unimplemented, but the mock data gives a false impression of working functionality.

6. **story endpoints are almost entirely mock data** -- /create does minimal validation, but /summary, /features, /relationships, /interactions, /compare, and /export all return hardcoded fake data. None of them call py_story.ModelStory or any real analysis.

7. **export /pdf and /pptx return JSON descriptions, not actual files** -- they describe what the PDF/PPTX would contain but do not generate downloadable documents. Would need reportlab/weasyprint (PDF) and python-pptx (PPTX) integration.

### Minor Gaps

8. **Recipe step definitions (~65) vs executor mapping (~100+):** The route definitions expose fewer step types than the executor can handle. Some advanced steps (e.g., certain genetic/ensemble selection variants) may not appear in the frontend step picker even though the executor supports them.

9. **Sample datasets are limited:** Only 3 sample datasets (air_passengers, retail_sales, energy_demand). Could add more variety for different use cases (classification data, panel data, intermittent demand).

10. **In-memory storage:** All route files use in-memory dicts for job/backtest/stack/story storage. This is acknowledged as demo-only (comments suggest Redis/database for production) but means all state is lost on server restart.

### Working Well

- **Core workflow execution pipeline** is solid: model creation, recipe building, CV splitting, fitting (standard/nested/global), tuning (6 methods), extract_outputs serialization, and results persistence all work.
- **Data management** is complete with upload, preview, analysis, sample loading, and role assignment.
- **Results API** is comprehensive with caching and covers outputs, coefficients, stats, SHAP, PDP, CV, conformal, and summary views.
- **Conformal prediction** and **SHAP interpretability** routes are fully functional, reading from stored results.
- **Real-time progress** via WebSocket is implemented and working.
- **Export** for CSV, JSON, Parquet, and HTML formats generates real files.
