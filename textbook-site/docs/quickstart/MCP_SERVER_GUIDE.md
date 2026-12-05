# py-mcp: MCP Server Guide

**Last Updated:** 2026-12-04
**Status:** Production Ready (114 tools on a running server: 112 `@mcp.tool` decorators plus 2 registered by call in `optimize.py`; 20 modules)
**Audience:** Developers integrating py-tidymodels with LLM-based tooling (Claude Desktop, Claude Code, custom agents)
**Estimated Reading Time:** 20 minutes

---

## Table of Contents

1. [What is py-mcp?](#what-is-py-mcp)
2. [Installation](#installation)
3. [Quick Start: First Analysis in 3 Tool Calls](#quick-start-first-analysis-in-3-tool-calls)
4. [Connecting to Claude Desktop](#connecting-to-claude-desktop)
5. [Transport Options](#transport-options)
6. [Tool Reference by Module](#tool-reference-by-module)
7. [Standard Workflow Patterns](#standard-workflow-patterns)
8. [Configuration](#configuration)
9. [Rate Limiting and Registries](#rate-limiting-and-registries)
10. [Docker Deployment](#docker-deployment)
11. [Common Pitfalls](#common-pitfalls)

---

## What is py-mcp?

py-mcp is a [Model Context Protocol](https://modelcontextprotocol.io/) server that exposes all of py-tidymodels' functionality as structured LLM tools. It allows LLMs (Claude, GPT-4, etc.) to load data, build recipes, fit models, tune hyperparameters, generate forecasts, and produce interpretations — all without writing Python code.

**Key capabilities:**
- 112 tools registered with an `@mcp.tool` decorator, across 20 modules, covering the full py-tidymodels pipeline, including leakage-audited resampling plans (`plan_resamples`), causal effect estimation with assumption checks (`estimate_treatment_effect`), content-hashed dataset snapshots (`snapshot_registered_dataset`), the broom readers (`tidy_model`, `glance_model`, `augment_model`, `multi_predict_model`, `forecast_table_model`), `list_skills` and `explain_partial_effects`. `optimize.py` also calls `mcp.tool()` at import for `optimize_inputs` and `list_optimize_engines`, so a running server exposes 114 tools. Chapter 85 is the narrative companion; Chapter 86 counts the tools mechanically and resolves 112 versus 114, and Chapter 87 drives the server in process; this page is the module index.
- Two transports: **STDIO** (Claude Desktop integration) and **HTTP** (multi-user server)
- Session-scoped registries for datasets, models, and results (IDs carry across tool calls)
- Built-in rate limiting, error handling with structured codes, and Docker deployment

**When to use py-mcp vs. direct Python:**
- Use py-mcp when you want an LLM to drive the analysis (agentic workflows, natural-language data science)
- Use direct Python when you need programmatic control, custom engines, or production pipelines

![py-mcp first analysis: load_dataset → profile_for_modeling → fit/forecast. 114 tools in 20 modules; IDs stay on the session registry.](../images/quickstart/qs_mcp_three_calls.png)

---

## Installation

```bash title="Install fastmcp extra"
# Install py-tidymodels with MCP support
pip install -e ".[mcp]"      # fastmcp>=3.0.0,<4.1 and tabulate

# Optional: verify the server starts
python -m py_mcp --help
```

**Requirements:**
- `fastmcp` >= 3.0.0 and < 4.1. The server refuses other versions at import (`py_mcp requires fastmcp>=3.0.0,<4.1`); a plain `pip install fastmcp` resolved to 4.2.7 on 2026-12-04 and was refused
- `tabulate` (in the `[mcp]` extra). Without it tool responses fall back to plain text tables; the offline tool-use evaluation then scored 7/13 instead of 13/13 (Chapter 87)
- All py-tidymodels dependencies (see `requirements.txt`)

---

## Quick Start: First Analysis in 3 Tool Calls

The minimal pattern for any analysis is: **load → profile → fit**.

**Tool call 1: Load data**
```json title="load_dataset returns a session dataset_id"
load_dataset({
  "file_path": "/path/to/my_data.csv",
  "name": "sales_data"
})
```
Returns: `dataset_id` (e.g., `"ds_abc123"`) — use this in all subsequent calls.

**Tool call 2: Profile the dataset**
```json
profile_for_modeling({
  "dataset_id": "ds_abc123",
  "target": "revenue"
})
```
Returns: Detected data type (`time_series` / `panel` / `cross_sectional`), NaN counts, recommended models, suggested recipe steps, and CV strategy.

**Tool call 3: Fit and evaluate**
```json
build_and_fit_workflow({
  "dataset_id": "ds_abc123",
  "formula": "revenue ~ .",
  "model_type": "boost_tree",
  "test_prop": 0.2
})
```
Returns: `model_id`, train/test RMSE, MAE, R².

---

## Connecting to Claude Desktop

**Step 1:** Start the server in STDIO mode (Claude Desktop uses STDIO):

```bash
python -m py_mcp
```

**Step 2:** Add to your Claude Desktop `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "py-tidymodels": {
      "command": "python",
      "args": ["-m", "py_mcp"],
      "env": {
        "MAX_DATASETS": "10",
        "MAX_MODELS": "20"
      }
    }
  }
}
```

**Step 3:** Restart Claude Desktop. You'll see "py-tidymodels" in the tool list.

**Step 4:** In Claude, say:
> "Load the CSV at ~/data/sales.csv and fit a linear regression model predicting revenue from all other columns."

Claude will chain `load_dataset` → `profile_for_modeling` → `build_and_fit_workflow` automatically.

---

## Transport Options

### STDIO (default — for Claude Desktop)

```bash
python -m py_mcp
# or explicitly:
python -m py_mcp --transport stdio
```

One client per process. State is session-scoped.

### HTTP (for multi-user servers or custom agents)

```bash
python -m py_mcp --transport http --host 0.0.0.0 --port 8001
```

Serves `streamable-http` transport. Multiple clients can connect simultaneously. State is still server-scoped (shared across connections) — use separate server processes per user for isolation.

### Environment variables

All settings can be set via environment variables (see [Configuration](#configuration)):

```bash
MCP_TRANSPORT=http MCP_PORT=8001 python -m py_mcp
```

---

## Tool Reference by Module

### metadata.py — Discovery (12 tools)

These tools answer "what's available?" before you start.

| Tool | Description |
|------|-------------|
| `list_models` | List all 77 model types, optionally filtered by category |
| `get_model_info` | Full parameter spec and engine list for one model type |
| `list_engines` | Available engine backends for a model type |
| `get_available_engines` | Engines + supported parameters for a model type |
| `list_recipe_steps` | All 184 recipe step methods, filtered by category |
| `list_feature_selection_steps` | Feature selection steps categorized by method |
| `list_metrics` | All 31 metrics, filtered by category (regression/classification/ts) |
| `list_conformal_methods` | Conformal prediction methods with complexity tradeoffs |
| `list_forecast_frequencies` | Frequency codes (`D`, `W`, `M`, `Q`, `Y`, etc.) |
| `list_automl_presets` | Available AutoML presets for quick model building |
| `get_engine_capabilities` | JSON capabilities per model/engine: standard vs raw (time series) path, ignored hyperparameters | `model_type`, `engine` |
| `list_skills` | Read-only `py_skills_ai` catalogue. A skill name returns that file. A workflow or hook name raises | `name` |

**Example — discover what engines are available for ARIMA:**
```json
list_engines({"model_type": "arima_reg"})
```

---

### data.py — Dataset Management (6 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `load_dataset` | Load CSV from inline text or file path | `csv_data`, `file_path`, `name`, `date_columns` |
| `explore_dataset` | Summary stats, dtypes, nulls, optional correlations | `dataset_id`, `include_correlations` |
| `profile_for_modeling` | Data-type detection + modeling recommendations | `dataset_id`, `target` |
| `transform_dataset` | Rename, drop, cast, or filter columns on a loaded dataset | `dataset_id`, `rename_columns`, `drop_columns`, `cast_columns`, `filter_expr` |
| `list_registered_datasets` | List all loaded datasets with shapes | — |
| `list_datasets_info` | Detailed per-dataset info including NaN counts | — |

**`profile_for_modeling` is the most important tool in this module.** It returns:
- Detected data type: `time_series`, `panel`, or `cross_sectional`
- NaN summary per column
- Recommended models (e.g., `["arima_reg", "boost_tree", "prophet_reg"]`)
- Suggested recipe steps (e.g., `["step_lag", "step_rolling", "step_naomit"]`)
- Recommended CV strategy (e.g., `time_series_cv` vs `vfold_cv`)
- Target variable statistics

---

### modeling.py — Single Model Fit (8 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `build_and_fit_workflow` | One-shot fit with optional recipe steps and train/test split | `dataset_id`, `formula`, `model_type`, `model_params`, `recipe_steps`, `test_prop` |
| `predict_new_data` | Generate predictions on new data | `model_id`, `dataset_id` |
| `extract_outputs` | Get three-DataFrame outputs (outputs, coefficients, stats) | `model_id` |
| `evaluate_model` | Evaluate on a dataset with custom metrics | `model_id`, `dataset_id`, `metrics` |
| `generate_forecast` | H-step ahead forecast with optional prediction intervals | `model_id`, `horizon`, `frequency`, `include_intervals` |
| `set_model_engine` | Swap the engine of an existing fitted model spec | `model_id`, `engine` |
| `list_registered_models` | List all fitted models in the registry | — |
| `export_workflow_sql` | SQL scoring query for a fitted workflow | `model_id`, `table`, `dialect` |

**Example — fit a Prophet model with a test split:**
```json
build_and_fit_workflow({
  "dataset_id": "ds_abc123",
  "formula": "sales ~ .",
  "model_type": "prophet_reg",
  "test_prop": 0.2,
  "date_column": "date"
})
```

---

### recipes.py — Feature Engineering (9 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `build_recipe` | Create, prep, and preview a recipe in one call | `dataset_id`, `formula`, `steps`, `preview_rows` |
| `prep_recipe` | Fit a recipe and optionally store it | `dataset_id`, `formula`, `steps`, `store_result` |
| `juice_recipe` | Extract transformed training data from a prepped recipe | `recipe_id`, `max_rows` |
| `print_recipe` | Human-readable recipe summary | `recipe_id` |
| `validate_recipe` | Dry-run validation on a sample | `dataset_id`, `formula`, `steps` |
| `recommend_recipe_steps` | Model-aware, intent-aware step recommendations | `dataset_id`, `target`, `model_type`, `intent` |
| `generate_formula` | Auto-generate R-style formula from columns | `dataset_id`, `outcome`, `predictors`, `exclude_columns` |
| `generate_formula_combinations` | Multiple formula combinations for exploration | `outcome`, `predictors`, `mode`, `max_formulas` |
| `validate_workflow` | Dry-run validate workflow config without fitting | `dataset_id`, `formula`, `model_type`, `recipe_steps` |

**Recipe steps are specified as a list of dicts:**
```json
build_recipe({
  "dataset_id": "ds_abc123",
  "formula": "sales ~ .",
  "steps": [
    {"step": "step_lag", "columns": ["sales"], "params": {"lags": [1, 7, 14]}},
    {"step": "step_rolling", "columns": ["sales"], "params": {"stats": ["mean", "std"], "window": 7}},
    {"step": "step_naomit"}
  ]
})
```

**`recommend_recipe_steps` — intelligent step suggestions:**
```json
recommend_recipe_steps({
  "dataset_id": "ds_abc123",
  "target": "sales",
  "model_type": "linear_reg",
  "intent": "inference"
})
```
Returns prioritized steps with explanations (e.g., "step_dummy — linear models require numeric encoding").

Each recommendation also lists **Alternatives** (real `Recipe` steps with a one-sentence "when this is better"), and a separate "Alternatives by Step" JSON block follows the Complete Step List, which stays unchanged so it can be passed straight to `build_recipe`.

---

### tuning.py — Hyperparameter Optimization (3 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `tune_hyperparameters` | Tune with grid, random, race_anova, bayes, or resamples | `dataset_id`, `formula`, `model_type`, `param_grid`, `method`, `cv_folds`, `metric` |
| `compare_workflows` | Compare 2+ model specs with CV (quick head-to-head) | `dataset_id`, `formula`, `model_specs`, `cv_folds`, `metrics` |
| `run_nested_tuning` | Outer × inner CV: tune on each inner resample and score the procedure on the outer split | `dataset_id`, `formula`, `model_type`, `tuner`, `date_column` |

**Tuning methods:**
- `"grid"` — exhaustive grid search
- `"random"` — random search (`n_iter` combos)
- `"race_anova"` — statistical racing, eliminates poor configs early
- `"bayes"` — Gaussian Process Bayesian optimization
- `"resamples"` — evaluate a fixed config across folds (no tuning)

**Example — Bayesian tuning of XGBoost:**
```json
tune_hyperparameters({
  "dataset_id": "ds_abc123",
  "formula": "revenue ~ .",
  "model_type": "boost_tree",
  "engine": "xgboost",
  "param_grid": {
    "trees": [100, 200, 500],
    "learn_rate": [0.01, 0.05, 0.1],
    "tree_depth": [3, 5, 7]
  },
  "method": "bayes",
  "cv_folds": 5,
  "metric": "rmse"
})
```

---

### evaluation.py — Advanced Evaluation (4 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `export_results` | Export outputs/coefficients/stats as CSV or markdown | `model_id`, `content`, `format` |
| `compute_conformal_intervals` | Prediction intervals with coverage guarantee | `model_id`, `dataset_id`, `alpha`, `method` |
| `compare_forecasts` | Side-by-side forecast comparison across models | `model_ids`, `horizon`, `include_summary_stats` |
| `what_if_predict` | Predict with modified feature values | `model_id`, `dataset_id`, `feature_changes` |

**Conformal prediction methods:** `split`, `cv+`, `jackknife+`, `enbpi` (time series), `auto`

**Export content types:** `"outputs"` (actuals/fitted/residuals), `"coefficients"`, `"stats"` (metrics), `"forecast"`

---

### visualization.py — Plots (1 tool)

| Tool | Description | Key Params |
|------|-------------|------------|
| `get_plot` | Generate a diagnostic plot | `model_id`, `plot_type`, `dataset_id`, `width`, `height` |

**Plot types:** `"residuals"`, `"forecast"`, `"acf"`, `"pacf"`, `"comparison"`, `"diagnostics"`

Every result ends with a **Chart facts (JSON)** block (alt text plus key statistics: residual mean/std/skew/lag-1 autocorrelation/Durbin-Watson, or forecast range) so an agent can use the chart without seeing it. Built by `py_visualize.chart_fact_sheet`.

---

### interpretation.py — Model Explanations (2 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `explain_with_shap` | SHAP values with summary, waterfall, or force plot | `model_id`, `dataset_id`, `top_n`, `method`, `plot` |
| `explain_partial_effects` | Partial-effect table from `py_interpret.partial_effects`. Empty `feature` uses every numeric predictor. GAM returns `gam_smooth`; other fits return `pdp` | `model_id`, `feature`, `grid_resolution`, `max_rows` |

Requires: `pip install shap`

The markdown table is followed by a **SHAP fact sheet (JSON)** from `py_interpret.shap_fact_sheet`: rank, mean |SHAP|, share of the total, effect direction (`positive` / `negative` / `mixed`) and an additivity check.

---

### advanced.py — Grouped Models and Advanced Features (8 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `fit_nested_workflow` | Fit per-group models or single global model | `dataset_id`, `formula`, `model_type`, `group_col`, `mode` |
| `forecast_nested` | Per-group forecasts from a nested fit | `model_id`, `horizon`, `include_intervals` |
| `reconcile_forecasts` | Hierarchical reconciliation (BottomUp, MinTrace, etc.) | `model_id`, `group_columns`, `method` |
| `run_backtest` | Rolling-origin time series backtest | `dataset_id`, `formula`, `model_type`, `date_col`, `initial`, `assess` |
| `compare_conformal_methods` | Compare conformal methods across fitted models | `model_ids`, `dataset_id`, `alpha` |
| `generate_model_story` | Stakeholder-friendly model explanation | `model_id`, `dataset_id`, `analyses`, `top_n` |
| `fit_stacks` | Stacked ensemble from multiple fitted models | `model_ids`, `dataset_id`, `penalty`, `mixture` |
| `variable_report` | One-page EDA pack for one column | `dataset_id`, `var`, `target`, `date_col`, `group_col` |

---

### composition.py — Step-by-Step Workflow Assembly (13 tools)

For when you want fine-grained control over workflow construction rather than one-shot fitting.

| Tool | Description |
|------|-------------|
| `create_workflow` | Create an empty workflow, returns `workflow_id` |
| `add_formula` | Add R-style formula to a workflow |
| `add_recipe` | Add formula + preprocessing steps |
| `add_model` | Add a model specification |
| `add_step` | Add one preprocessing step to the recipe |
| `fit_workflow` | Fit the composed workflow on a dataset |
| `bake_preview` | Preview the recipe-transformed data |
| `extract_preprocessed_data` | Get the exact data the model sees |
| `inspect_workflow` | Show workflow structure and components |
| `get_recipe_info` | Detailed recipe step listing |
| `list_selectors` | Available column selectors (`all_numeric_predictors()`, etc.) |
| `list_workflows` | All workflows in the current session |
| `add_postprocessor` | Clip, round, threshold or calibrate a workflow's predictions | `workflow_id`, `clip_lower`, `clip_upper`, `round_digits` |

**Step-by-step pattern:**
```
create_workflow → add_recipe → add_model → bake_preview → fit_workflow
```

---

### workflowsets.py — Multi-Model Comparison (20 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `create_workflowset` | Create WorkflowSet from formulas × models | `formulas`, `model_specs`, `recipe_steps` |
| `from_cross_workflowset` | All combinations via `WorkflowSet.from_cross()` | `formulas`, `model_specs`, `recipe_steps` |
| `fit_workflowset` | Evaluate all workflows with CV | `workflowset_id`, `dataset_id`, `cv_folds`, `metrics` |
| `fit_workflowset_models` | Full fit (no CV) for each workflow | `workflowset_id`, `dataset_id`, `test_prop` |
| `rank_workflowset` | Rank workflows by metric | `workflowset_id`, `metric`, `n` |
| `collect_workflowset_metrics` | All fold-level metrics | `workflowset_id`, `summarize` |
| `collect_predictions_workflowset` | Predictions from all workflows | `workflowset_id`, `split` |
| `autoplot_workflowset` | Comparison plot | `workflowset_id`, `metric` |
| `extract_model_comparison` | Compare outputs/coefficients/stats across models | `model_ids`, `section` |
| `filter_coefficients` | Filter by p-value, VIF, coefficient magnitude | `model_ids`, `p_value_max`, `vif_max` |
| `filter_stats` | Rank by RMSE, MAE, R² thresholds | `model_ids`, `rank_by`, `min_r_squared` |
| `fit_workflowset_nested` | Per-group fit for all workflows | `workflowset_id`, `dataset_id`, `group_col` |
| `fit_workflowset_global` | Global fit for all workflows | `workflowset_id`, `dataset_id`, `group_col` |
| `extract_best_workflow_nested` | Best workflow from nested results | `workflowset_id`, `metric` |
| `compare_conformal_workflowset` | Conformal intervals across all workflows | `workflowset_id`, `dataset_id`, `alpha` |
| `filter_models_combined` | Funnel: coefficient + stats + overfit criteria together | `model_ids`, `p_value_max`, `vif_max`, `rank_by` |
| `model_selection_report` | Ranked PASS/FAIL report with a single recommended model | `model_ids`, `p_value_max`, `vif_max`, `top_n` |
| `generate_recipe_grid` | Grid of recipes from step option combinations | `formulas`, `step_options` |
| `list_workflow_templates` | List the in-memory Core tabular and Hybrid TS templates | none |
| `create_workflow_from_template` | Create a WorkflowSet from a named template | `template_id`, `formula`, `date_col` |

---

### sensitivity.py — Sensitivity Analysis (5 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `sensitivity_run` | Run PFI / PDP / ICE / ALE / Morris / scenario, plus `pdp_2d`, `ale_2d` and `h_statistic` | `model_id`, `method`, `dataset_id`, `variables`, `history_buffer`, `exclude_features`, `random_state`, `n_jobs`, `caveats` |
| `sensitivity_importance` | Variable-importance ranking (PFI / Morris) | `model_id`, `dataset_id`, `top_n` |
| `sensitivity_curves` | PDP / ICE / ALE response curves | `model_id`, `variables`, `grid_resolution` |
| `sensitivity_scenario` | Shock / scenario what-if on named variables | `model_id`, `perturb`, `shock_pct` |
| `importance_stability` | Score predictor importance on each resample split | `model_id`, `dataset_id`, `method`, `groups`, `n_repeats` |

Results carry deterministic **caveats** (markdown section; a `caveats` key with `output_format="json"`): `correlated_features` (permutation importance, PDP and OAT are unreliable; prefer ALE), `small_sample`, `sparse_ale_bins`. Built by `py_sensitivity.sensitivity_caveats`.

---

### governance.py — Backtest, Tracking, Narratives (7 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `run_vintage_backtest` | Point-in-time vintage CV (`initial` / `assess`) | `dataset_id`, `formula`, `model_type`, `date_col`, `as_of_col` |
| `compare_models_diebold_mariano` | Pairwise Diebold-Mariano test. `rmse` and `mse` are squared loss. `mae` is absolute loss. `h` is the horizon, from 1 to 24 | `model_id_a`, `model_id_b`, `metric`, `alpha`, `h` |
| `log_workflow_to_mlflow` | Log a fitted workflow to MLflow | `model_id`, `experiment` |
| `generate_storyset` | Stakeholder narrative from fitted models | `model_ids` |
| `plot_grouped_forecast_summary` | Grouped forecast summary plot | `model_id`, `group_col` |
| `generate_model_card` | Markdown model card for a registered fit (needs the `mlflow` extra) | `model_id`, `dataset_id`, `title` |
| `detect_data_drift` | Per-feature drift p-values between two registered datasets (needs the `mlflow` extra) | `reference_dataset_id`, `current_dataset_id`, `threshold`, `method` |

---

### search.py — Formula Search (2 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `run_formula_search` | Multi-round cross-validated formula search with progress, resume by `search_id` | `dataset_id`, `formulas`, `model_specs`, `search_id`, `resume` |
| `cancel_formula_search` | Stop a running search after its current round (returns the partial result) | `search_id` |

---

### optimize.py — Prescriptive Optimisation (2 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `optimize_inputs` | Search decision-variable bounds on a fitted model (never refits). `new_data` or `horizon` > 1 searches a path and rejects `method="milp"`. `group` and `history` are sent only when you fill them | `model_id`, `decision_vars`, `baseline`, `objective`, `target`, `new_data`, `horizon`, `reduce`, `scorer`, `group`, `history` |
| `list_optimize_engines` | One row per `py_optimize` solver: engine, kind, extra, and whether it is installed | — |

These two tools are registered by calling `mcp.tool()` when the module is imported, rather than with an `@mcp.tool` decorator, so they are outside the 110-decorator count.

---

### planning.py — Resampling Plans with a Leakage Audit (1 tool)

| Tool | Description | Key Params |
|------|-------------|------------|
| `plan_resamples` | Build a resampling scheme (`time_series_cv`, `time_series_nested_cv`, `time_series_global_cv`, `purged_cv`, `vfold_cv`, `group_vfold_cv`) and audit it for leakage. Returns JSON: `audit.ok`, `audit.findings`, fold sizes and date ranges. Nothing is stored. | `dataset_id`, `scheme`, `date_column`, `group_column`, `initial`, `assess`, `lag`, `v`, `purge`, `embargo`, `target_horizon` |

Audit finding codes: `train_test_overlap`, `test_not_after_train`, `unsorted_dates`, `insufficient_gap`, `non_monotonic_folds`, `group_leakage`, `empty_train`, `empty_test`, `random_folds_on_time_series`. Fix every `error` before fitting; `insufficient_gap` is a warning that the label horizon overlaps the test window (raise `lag`, or `purge`/`embargo`).

---

### causal.py — Treatment Effects with Assumption Checks (2 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `check_causal_assumptions` | Testable assumptions: binary treatment, no outcome/treatment leakage into covariates, missing values, arm sizes, covariate balance (SMD), propensity overlap | `dataset_id`, `outcome`, `treatment`, `covariates`, `smd_threshold` |
| `estimate_treatment_effect` | ATE by `aipw` (with standard error and p-value) or `t-learner` / `s-learner` / `x-learner`; refuses to run when the checks have errors and always returns them | `dataset_id`, `outcome`, `treatment`, `covariates`, `method` |

The checks always include an `untestable` note: unconfoundedness, and whether a covariate is a collider or mediator, cannot be tested from data.

---

### lineage.py — Dataset Snapshots (3 tools)

| Tool | Description | Key Params |
|------|-------------|------------|
| `snapshot_registered_dataset` | Freeze a registered dataset as an immutable, content-hashed snapshot (directory: `MCP_SNAPSHOT_DIR`) | `dataset_id`, `name` |
| `list_dataset_snapshots` | List every snapshot of a name (version, hash, shape, columns) | `name` |
| `load_dataset_snapshot` | Reload a snapshot into the registry; the content hash is re-verified | `name`, `version` |

---

### readers.py — Broom readers (5 tools)

Read-only views of a registered fit. None of them replace the stored object. `tidy_model` also serves the static app `ui://py-tidymodels/tidy-model`. The same five names are the reader surface in [Chapter 85](../chapters/44-mcp-for-modelers.md); this table is the parameter index, not a second copy of that chapter.

| Tool | Description | Key Params |
|------|-------------|------------|
| `tidy_model` | Broom `tidy()` table (coefficients or importances) | `model_id` |
| `glance_model` | Broom `glance()` table (one row of fit statistics) | `model_id` |
| `augment_model` | Broom `augment()` rows. Empty `new_data` uses the stored training frame, capped by `max_rows` | `model_id`, `new_data`, `max_rows` |
| `multi_predict_model` | Predictions for several values of one sub-model parameter | `model_id`, `new_data`, `parameter`, `values` |
| `forecast_table_model` | Lists registered fits. It does not predict | `model_ids`, `descriptions` |

`new_data`, `values`, `model_ids` and `descriptions` are JSON strings. Reader tools reject secrets, callables, and empty ids before they call the library.

---

### signals.py — Forward-curve signals (1 tool)

| Tool | Description | Key Params |
|------|-------------|------------|
| `run_signal_workflow` | Refit one registered workflow at each vintage and score fair value against the forward curve. The stored fit is not changed. Point-in-time rows are a fixed rule, not caller code | `model_id`, `data_dataset_id`, `forwards_dataset_id`, `settlements_dataset_id`, `vintages`, `predictors`, `outcome` |

The library function underneath is `signals_from_workflow`. The worked example is in [Examples](../sphinx/examples/signal_assessment.md), and trade simulation is [Chapter 103](../chapters/100-simulating-trades-from-signals.md).

---

## Standard Workflow Patterns

### Pattern 1: Quick model comparison

```
load_dataset → profile_for_modeling → generate_formula → compare_workflows
```

### Pattern 2: Full multi-model analysis

```
load_dataset
  → profile_for_modeling
  → generate_formula_combinations       # multiple formulas
  → from_cross_workflowset              # formulas × models
  → fit_workflowset_models              # full fit with train/test
  → filter_stats                        # rank by RMSE
  → filter_coefficients                 # statistical significance
  → generate_model_story                # narrative explanation
```

### Pattern 3: Time series forecasting

```
load_dataset
  → plan_resamples (scheme="time_series_cv", target_horizon=12)   # fix every error finding
  → build_and_fit_workflow (arima_reg or prophet_reg)
  → generate_forecast (horizon=12, frequency="M")
  → get_plot (plot_type="forecast")
```

### Pattern 4: Panel / grouped modeling

```
load_dataset
  → from_cross_workflowset
  → fit_workflowset_nested (group_col="region")
  → extract_best_workflow_nested
  → forecast_nested (horizon=6)
  → reconcile_forecasts (method="mint_ols")
```

### Pattern 5: Hyperparameter tuning

```
load_dataset
  → tune_hyperparameters (method="race_anova", cv_folds=5)
  → build_and_fit_workflow  (use best params from tuning)
  → extract_outputs
  → export_results (content="stats", format="csv")
```

### Pattern 6: Uncertainty quantification

```
load_dataset
  → build_and_fit_workflow
  → compute_conformal_intervals (alpha=0.05, method="auto")
  → get_plot (plot_type="forecast")
```

### Pattern 7: Smart recipe building

```
load_dataset
  → recommend_recipe_steps (model_type="linear_reg", intent="inference")
  → build_recipe (steps from recommendations)
  → validate_recipe
  → prep_recipe
  → juice_recipe                        # preview transformed data
  → build_and_fit_workflow (with recipe_steps)
```

---

## Configuration

All settings are configurable via environment variables. Defaults are suitable for single-user local use.

| Variable | Default | Description |
|----------|---------|-------------|
| `MCP_TRANSPORT` | `stdio` | Transport: `stdio` or `http` |
| `MCP_HOST` | `127.0.0.1` | HTTP bind address |
| `MCP_PORT` | `8001` | HTTP port |
| `MAX_DATASETS` | `10` | Maximum datasets in registry |
| `MAX_DATASET_MEMORY_MB` | `500` | Max total dataset memory |
| `MAX_MODELS` | `20` | Maximum fitted models in registry |
| `MODEL_PERSIST_DIR` | `""` | Directory to persist models to disk (empty = in-memory only) |
| `MAX_RESULTS` | `50` | Maximum results in registry |
| `COMPUTATION_TIMEOUT_SECONDS` | `600` | Timeout for long-running tools |
| `LOG_LEVEL` | `INFO` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `RATE_LIMIT_MAX_CALLS` | `120` | Max tool calls per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window |
| `MASK_ERROR_DETAILS` | `false` | Hide internal error details (set `true` in production) |
| `MAX_DATAFRAME_ROWS` | `200` | Max rows in markdown table outputs |

**Example for production HTTP deployment:**
```bash
export MCP_TRANSPORT=http
export MCP_HOST=0.0.0.0
export MCP_PORT=8001
export MAX_DATASETS=50
export MAX_MODELS=100
export MODEL_PERSIST_DIR=/var/mcp/models
export MASK_ERROR_DETAILS=true
export LOG_LEVEL=WARNING
python -m py_mcp
```

---

## Rate Limiting and Registries

### Registries

The server maintains three session-scoped registries. IDs returned by tools are used to reference objects in subsequent calls:

| Registry | ID prefix | What it stores | Default max |
|----------|-----------|----------------|-------------|
| DatasetRegistry | `ds_*` | Loaded DataFrames | 10 datasets / 500 MB |
| ModelRegistry | `model_*` | Fitted workflows | 20 models |
| ResultsRegistry | `result_*` | Analysis results | 50 results |

- When a registry is full, the oldest entry is evicted
- Use `list_registered_datasets` / `list_registered_models` to see what's loaded
- Set `MODEL_PERSIST_DIR` to persist fitted models across server restarts

### Rate limiting

Default: 120 calls per 60-second window per server. When exceeded, tools return `RATE_LIMITED` error code. Adjust with `RATE_LIMIT_MAX_CALLS` and `RATE_LIMIT_WINDOW_SECONDS`.

---

## Docker Deployment

A `Dockerfile` and `docker-compose.yml` are included in `py_mcp/`:

```bash
# Build and run
cd py_mcp
docker-compose up

# Or manually
docker build -f py_mcp/Dockerfile -t py-tidymodels-mcp .
docker run -p 8001:8001 \
  -e MCP_TRANSPORT=http \
  -e MASK_ERROR_DETAILS=true \
  py-tidymodels-mcp
```

---

## Common Pitfalls

**1. Always call `profile_for_modeling` first**
It detects whether your data is time series, panel, or cross-sectional and recommends the right models and CV strategy. Skipping it often leads to wrong CV setup.

**2. Date columns must be specified for time series**
```json
build_and_fit_workflow({
  "date_column": "date",   # ← required for time series CV and forecast()
  ...
})
```
Without `date_column`, time series CV falls back to k-fold.

**3. Recipe step params use the correct API names**
```json
{"step": "step_lag", "params": {"lags": [1, 7, 14]}}   # ✓ lags (list)
{"step": "step_lag", "params": {"lag": 1}}              # ✗ wrong param name
{"step": "step_rolling", "params": {"stats": ["mean"]}} # ✓ stats (list)
{"step": "step_lead", "params": {"leads": [1, 2]}}      # ✓ leads (not lags)
```

**4. Use `list_engines` before specifying an engine**
Not all engines are available for every model. `list_engines({"model_type": "boost_tree"})` shows `xgboost`, `lightgbm`, `catboost`.

**5. Dot formula `y ~ .` auto-excludes datetime columns**
No need to manually exclude date columns from formulas — the formula engine handles this automatically.

**6. Check registry IDs carry across tool calls**
Each `load_dataset` returns a new `dataset_id`. Pass the same ID to all downstream tools in the same session. Use `list_registered_datasets` if you've lost track of your IDs.

**7. `generate_formula_combinations` + `from_cross_workflowset` for systematic exploration**
Rather than manually specifying many formulas, generate them programmatically:
```json
generate_formula_combinations({
  "outcome": "sales",
  "predictors": ["price", "promo", "holiday", "lag_1", "lag_7"],
  "mode": "combination",
  "max_predictors": 4,
  "max_formulas": 20
})
```
Then pass the list of formulas to `from_cross_workflowset`.

**8. Panel forecasting requires `group_col`**
```json
fit_workflowset_nested({
  "workflowset_id": "wfs_abc123",
  "dataset_id": "ds_abc123",
  "group_col": "region",        # ← required for nested fit
  "date_column": "date"
})
```

---

## See Also

- [Chapter 85 — MCP for modelers](../chapters/44-mcp-for-modelers.md) — how an MCP host drives a fit; the tool count there is the running server, and this page's nav count is the 110 decorators
- [GETTING_STARTED_GUIDE.md](./GETTING_STARTED_GUIDE.md) — py-tidymodels Python API overview
- [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) — Workflow, fit, predict, forecast
- [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md) — Multi-model comparison
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) — 78 model spec files with param specs
- [COMPLETE_RECIPE_REFERENCE.md](./COMPLETE_RECIPE_REFERENCE.md) — All 184 recipe step methods
- [COMPLETE_TUNING_REFERENCE.md](./COMPLETE_TUNING_REFERENCE.md) — Hyperparameter tuning methods
- [FORECASTING_GROUPED_ANALYSIS.md](./FORECASTING_GROUPED_ANALYSIS.md) — Panel time series guide
- `py_mcp/TESTING.md` — Integration test documentation
