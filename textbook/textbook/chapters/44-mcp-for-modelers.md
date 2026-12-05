# Chapter 85: Driving the Stack from an MCP Host

Chapter 157 opens `py_mcp` with “no home chapter anywhere”. This chapter is that home: how a Model Context Protocol host drives the same 8-layer stack this book teaches in Python, without the host executing your recipe code itself.

The operator manual stays in [MCP_SERVER_GUIDE.md](../quickstart/MCP_SERVER_GUIDE.md). Recount after a module lands, and do not copy a number from memory.

## Learning Objectives

- Install the `[mcp]` extra (`fastmcp>=3.0.0,<4.1`) and start `py_mcp.create_server()` (STDIO or HTTP)
- Run the stateful chain `load_dataset` → `profile_for_modeling` → `build_and_fit_workflow` → `evaluate_model`
- Discover catalogs and guides via `models://catalog`, `steps://catalog`, `guide://leakage` (and the other resources)
- Audit a resampling scheme for leakage with `plan_resamples` before fitting anything
- Ask a causal question with `check_causal_assumptions` and `estimate_treatment_effect`, and say what the data cannot test
- Freeze and reload data with a content hash (`snapshot_registered_dataset`, `load_dataset_snapshot`)
- Treat published tool counts as approximate; recount with `mcp.list_tools()`

## What `py_mcp` is (and is not)

`py_mcp.create_server()` returns the configured `fastmcp.FastMCP` instance (`py_mcp/server.py`). Tools are thin wrappers around the public APIs in Chapters 6–50. The server adds **typed discovery**, **session registries**, and **rate limiting**, and it is no second modeling library.

It is not a `Workflow`, not an LLM client, and not a fourth `extract_outputs()` frame. Claude Desktop / Claude Code (or any MCP host) is the client; `python -m py_mcp` is the server.

![Style A: load (profile_panel) → fit (build_and_fit) → evaluate (evaluate_model). The host drives; the library executes.](../images/style-a/sa_ch44_mcp_chain.png)

```python title="Same object the host talks to"
from py_mcp import create_server

mcp = create_server()  # FastMCP name="py-tidymodels"
```

```bash title="STDIO (Claude Desktop) or HTTP"
python -m py_mcp
python -m py_mcp --transport http --host 0.0.0.0 --port 8001
```

Install the extra, not the pieces: `pip install -e ".[mcp]"`. It pins `fastmcp>=3.0.0,<4.1` (the server refuses a version outside that range at import) and includes `tabulate`; without `tabulate` tool responses fall back to plain text tables (Chapter 87). Claude Desktop config is in the QuickStart.

## Verified counts (this tree)

`py_mcp/server.py` imports **20** tool modules, each isolated in its own `try/except` so a missing optional dep does not take the server down. Counts on this checkout, from the running server (`await mcp.list_tools()`). 112 of the 114 are `@mcp.tool` decorators under `py_mcp/tools/`; `optimize_inputs` and `list_optimize_engines` are registered by a `mcp.tool()(...)` call in `optimize.py`, which is why a decorator grep gives 112 (Chapter 86):

| Module | Tools | Role |
|--------|------:|------|
| `metadata` | 12 | `list_models`, `get_model_info`, `get_engine_capabilities`, `list_skills`, … |
| `data` | 6 | `load_dataset`, `profile_for_modeling`, `transform_dataset`, … |
| `modeling` | 8 | `build_and_fit_workflow`, `evaluate_model`, `generate_forecast`, … |
| `recipes` | 9 | `build_recipe`, `recommend_recipe_steps`, `validate_workflow`, … |
| `tuning` | 3 | `tune_hyperparameters`, `run_nested_tuning`, `compare_workflows` |
| `evaluation` | 4 | `export_results`, `compute_conformal_intervals`, `what_if_predict`, … |
| `visualization` | 1 | `get_plot` |
| `interpretation` | 2 | `explain_with_shap`, `explain_partial_effects` |
| `advanced` | 8 | nested fit, stacks, rolling `run_backtest`, `variable_report`, … |
| `composition` | 13 | atomic `create_workflow` → `add_recipe` → `fit_workflow` |
| `workflowsets` | 20 | `from_cross_workflowset`, rank, nested/global, templates, … |
| `sensitivity` | 5 | `sensitivity_run` / importance / curves / scenario / stability |
| `governance` | 7 | vintage CV, Diebold-Mariano, MLflow, model card, drift, StorySet, grouped plot |
| `search` | 2 | `run_formula_search`, `cancel_formula_search` |
| `optimize` | 2 | `optimize_inputs` (`group`, `history`), `list_optimize_engines` |
| `planning` | 1 | `plan_resamples` (leakage audit) |
| `causal` | 2 | `check_causal_assumptions`, `estimate_treatment_effect` |
| `lineage` | 3 | `snapshot_registered_dataset`, `list_dataset_snapshots`, `load_dataset_snapshot` |
| `signals` | 1 | `run_signal_workflow` |
| `readers` | 5 | `tidy_model`, `glance_model`, `augment_model`, `multi_predict_model`, `forecast_table_model` |
| **Total** | **114** | 114 tools across 20 modules, plus 13 resources (7 catalogs, 4 guides `guide://usage`, `guide://leakage`, `guide://methods`, `guide://coverage`, `health://status` and the `ui://py-tidymodels/tidy-model` app), and 10 `@mcp.prompt()` templates |

![Four groups: Discover 35 tools, Tune 40, Analysis 8 (interpretation is 2 of those), Plan 31. The four groups sum to 114 tools across 20 modules.](../images/sw11_mcp_tool_groups.png)

`tidy_model` also serves the static app `ui://py-tidymodels/tidy-model`. The numbers stay in the tool text result. `py_skills_ai` is the in-repo package for host workflows and safety checks. It is not one of these 20 modules. `list_skills()` prints that catalogue. `list_skills(name="vintage_pit_safety")` returns the skill text. The tool does not run `fit_forecast` or `recipe_tune`.

`explain_partial_effects` calls `py_interpret.partial_effects`. An empty `feature` uses every numeric predictor. A GAM fit returns `gam_smooth`. Every other fit returns `pdp`. `grid_resolution` has to be an integer from 20 to 100.

After you add a tool, run `await mcp.list_tools()`. That list is the source of truth, and this table follows it. `tests/test_mcp/test_annotations_and_counts.py` fails when the documented count drifts from the live server.

`optimize_inputs` still counts as one tool. Pass `new_data` (a JSON list of row objects) or `horizon` greater than 1 and the tool searches a path with `optimize_path` instead of one baseline row. `reduce` is `"sum"`, `"mean"`, or `"last"`. `scorer` is `"predict"` or `"forecast"`. The library calls are [Chapter 110](50-prescriptive-optimisation.md#a-path-of-decisions).

<!-- wave-e-example -->
```python
import inspect
from py_mcp.tools.optimize import _new_data_rows, _object, optimize_inputs

print(_new_data_rows('[{"price": 6}, {"price": 7}]'))
print(_object('{"price": {"low": 5, "high": 10}}', "decision_vars", required=True))
fn = getattr(optimize_inputs, "__wrapped__", optimize_inputs)
print([name for name in inspect.signature(fn).parameters])
```

The parsers return `[{'price': 6}, {'price': 7}]` and `{'price': {'low': 5, 'high': 10}}`. The parameter list ends with `new_data`, `horizon`, `reduce`, `scorer`. This does not call the tool: that needs a registered model id.

Resources (read-only catalogs an agent should consult *before* guessing arguments):

`models://catalog` · `engines://catalog` · `steps://catalog` · `metrics://catalog` · `conformal://methods` · `frequencies://catalog` · `presets://automl`

Guides: `guide://usage` (tool chains and pitfalls), `guide://leakage` (leakage checklist), `guide://methods` (which resampling scheme, reconciliation method and causal estimator to use) and `guide://coverage` (which packages the server exposes, and the gaps).

Prompts: `quick_comparison`, `full_pipeline`, `time_series_forecast`, `panel_analysis`, `uncertainty_quantification`, `smart_recipe`, `split_planning`, `causal_analysis`, `hierarchical_forecast`, `reproducible_experiment`.

## Stateful chain: load, profile, fit, evaluate

IDs live on `AppState` (`ctx.lifespan_context`, not `ctx.app_state`): `DatasetRegistry`, `ModelRegistry`, `ResultsRegistry`, `RateLimiter`. A later tool sees what an earlier tool stored **in the same session**.

```python title="In-process fastmcp.Client — same dispatch a host uses"
import asyncio
import re

import numpy as np
import pandas as pd
from fastmcp import Client
from py_mcp.server import mcp

rng = np.random.default_rng(4)
n = 60
dates = pd.date_range("2024-01-01", periods=n, freq="D")
csv_data = pd.DataFrame({
    "date": dates.strftime("%Y-%m-%d"),
    "sales": (100 + np.cumsum(rng.normal(0.4, 3, n))).round(2),
    "price": (9.99 + rng.normal(0, 0.3, n)).round(2),
}).to_csv(index=False)


def _extract_id(text, prefix):
    return re.search(rf"`({re.escape(prefix)}[a-zA-Z0-9_]*)`", text).group(1)


async def main():
    async with Client(mcp) as client:
        loaded = await client.call_tool(
            "load_dataset",
            {"csv_data": csv_data, "name": "sales", "date_columns": ["date"]},
        )
        ds_id = _extract_id(loaded.content[0].text, "sales")

        await client.call_tool(
            "profile_for_modeling",
            {"dataset_id": ds_id, "target": "sales"},
        )

        fitted = await client.call_tool(
            "build_and_fit_workflow",
            {
                "dataset_id": ds_id,
                "formula": "sales ~ price",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "test_prop": 0.2,
                "date_column": "date",
            },
        )
        model_id = _extract_id(fitted.content[0].text, "linear_reg")

        ev = await client.call_tool(
            "evaluate_model",
            {"model_id": model_id, "dataset_id": ds_id, "metrics": ["rmse", "mae"]},
        )
        print(ev.content[0].text)


asyncio.run(main())
```

IDs are **not** `ds_` / `mdl_` prefixes. A load named `"sales"` comes back as something like `` `sales_90e5_113401` ``; a sklearn linear fit is `` `linear_reg_sklearn_…` ``. Parse the backticked id from the tool's markdown (Chapter 157's executed pattern).

`profile_for_modeling` is the most important data tool: it returns detected type (`time_series` / `panel` / `cross_sectional`), NaN counts, recommended models, suggested recipe steps, and a CV strategy. Skip it and the host will guess `vfold_cv` on a dated series.

> **Warning:** `build_and_fit_workflow(..., test_prop=0.2)` reports held-out metrics. `evaluate_model(model_id, dataset_id)` on the **same** `dataset_id` scores the full frame (mostly in-sample). Chapter 157 observed `r_squared` flipping from negative OOS to a rosy in-sample number. For a real generalization check, load a second CSV as its own `dataset_id`.

**Quantile models.** `build_and_fit_workflow` and `add_model` accept `mode` and `quantile_levels` as explicit fields, or inside `model_params`. `mode="quantile regression"` fits a quantile model. `quantile_levels` takes a comma-separated string of probabilities strictly between 0 and 1. The MCP parameter is typed `str`, so a JSON list is not a valid argument there. The Python helper `parse_quantile_levels` (`py_parsnip/quantile_mode.py`) also accepts a list. The mode works with `quantile_reg` on `engine="sklearn"` and with `boost_tree` on `engine="lightgbm"`, `"xgboost"` or `"catboost"`. Passing `quantile_levels` without the quantile mode raises `ValueError`. The handling lives in `py_mcp/tools/model_params.py` (`build_model_spec`), which applies both fields through `ModelSpec.set_mode` and never as factory arguments. `build_model_spec` removes `mode` and `quantile_levels` from `model_params` before it calls the model factory (`model_params.py:30-31`).

## Plan the split before you fit

A model scored on a leaky split looks better than it is. `plan_resamples` builds any rsample scheme and audits it in one call; nothing is stored.

```python title="Audit a time series CV plan (continuing the chain above)"
import json


async def plan(client, ds_id, lag="0"):
    out = await client.call_tool(
        "plan_resamples",
        {
            "dataset_id": ds_id,
            "scheme": "time_series_cv",
            "date_column": "date",
            "initial": "30",      # first 30 rows train
            "assess": "7",        # next 7 rows test
            "skip": "7",
            "lag": lag,           # rows left between train and test
            "target_horizon": 7,  # the label spans 7 rows
        },
    )
    return out.content[0].text


async def compare_lags():
    async with Client(mcp) as client:
        loaded = await client.call_tool(
            "load_dataset",
            {"csv_data": csv_data, "name": "sales", "date_columns": ["date"]},
        )
        ds_id = _extract_id(loaded.content[0].text, "sales")
        for lag in ("0", "7"):
            audit = json.loads(await plan(client, ds_id, lag))["audit"]
            print("lag", lag, audit["counts"], [(f["fold"], f["code"]) for f in audit["findings"]])


asyncio.run(compare_lags())
```

```text
lag 0 {'error': 0, 'warning': 2, 'info': 0} [('Slice001', 'insufficient_gap'), ('Slice002', 'insufficient_gap')]
lag 7 {'error': 0, 'warning': 0, 'info': 0} []
```

`audit.ok` is true in both runs because it counts errors only. With `lag="0"` each of the two folds carries an `insufficient_gap` warning: a 7-row label overlaps the test window. Setting `lag="7"` removes both warnings.

The audit (`py_rsample.audit_resamples`) reports `train_test_overlap`, `test_not_after_train`, `unsorted_dates`, `insufficient_gap`, `non_monotonic_folds` and `group_leakage`. Fix every `error` before fitting; treat a warning as a likely mistake. `vfold_cv` on a dated series is reported as `random_folds_on_time_series`, because shuffled folds put future rows in training.

> **Tip:** the `split_planning` prompt walks an agent through exactly this loop, and `guide://leakage` is the checklist behind it.

## A causal question, with the assumptions on the table

`estimate_treatment_effect` returns an average treatment effect with a standard error and interval (`method="aipw"`), or a meta-learner estimate. It first runs `check_causal_assumptions` and **refuses to run** when that finds errors (a non-0/1 treatment, the outcome listed as a covariate, missing values, non-numeric covariates).

```mermaid
flowchart LR
    A["estimate_treatment_effect"] --> B["check_causal_assumptions runs first"]
    B --> C{"any error finding?"}
    C -->|"yes"| D["Refuse and report the findings"]
    C -->|"no"| E["Estimate: aipw or a meta-learner"]
    E --> F["Estimate, interval and untestable note"]
```

```python title="Check, then estimate"
# check_causal_assumptions(dataset_id, outcome="y", treatment="treated", covariates=["x1", "x2"])
# estimate_treatment_effect(dataset_id, outcome="y", treatment="treated",
#                           covariates=["x1", "x2"], method="aipw")
```

The checks cover arm sizes, covariate balance (standardised mean difference above 0.1) and propensity overlap. Every report ends with an `untestable` note: **unconfoundedness, and whether a covariate is a collider or mediator, cannot be tested from data.** Write down why you believe your covariates are the right ones; the tool cannot do that for you.

## Reproducible data: snapshots

`snapshot_registered_dataset` writes an immutable, content-hashed copy of a registered dataset (to `MCP_SNAPSHOT_DIR`). `list_dataset_snapshots` shows every version; `load_dataset_snapshot` reloads one into the registry and re-checks the hash, so a modified file is an error rather than silent drift. Record the `version` and `content_hash` next to your results.

## Facts alongside the prose

Three tools append machine-readable facts to their markdown so an agent can quote exact values:

- `explain_with_shap` adds a JSON **fact sheet** (rank, mean |SHAP|, share of the total, effect direction, additivity check).
- `sensitivity_run` and its siblings report **caveats**: correlated features make permutation importance and PDP unreliable (prefer ALE), plus `small_sample` and `sparse_ale_bins`.
- `get_plot` adds **chart facts** (alt text and key statistics).

`generate_formula` also reports column names that cannot be used safely in a formula (spaces, operators, `I()`), with the nearest valid column, instead of printing a formula that fails at fit time.

## Governance

`governance.py` is how an MCP host reaches vintage CV and narratives without importing `py_backtest` itself:

```python title="Point-in-time VintageCV — not rolling-origin run_backtest"
# run_vintage_backtest(dataset_id, formula, model_type, engine,
#                      date_col, as_of_col, initial="365 days", assess="90 days")
```

That is Chapter 52's `VintageCV`; `advanced.run_backtest` (rolling-origin `fit_resamples`) is a different tool.

> **Note:** earlier editions of this chapter described `run_agent_tick`, `register_schedule` and registry-free EDA helpers (`profile_panel_data`, `detect_event_flags`). Those tools are not in `py_mcp` on this checkout, so nothing here starts a scheduler. If you need a recurring check, schedule a call to a tool that exists (for example `run_vintage_backtest`) from your own cron.

## What this chapter does not add

- The argument table: QuickStart.
- An in-process scheduler: the agentic map is [Chapter 89](48-agentic-workflows.md); this chapter does not start a daemon.
- Model-card or drift tools (`py_mlflow` has only `log_workflow_to_mlflow` over MCP) and any `py_signals` tool.
- Approval gates (MCP tool annotations; `OperatorSession` is retired): Chapter 88.

## Exercises

1. Start the server and call `list_models` then `get_model_info` for `ets_boost`. Does the catalog mention `hybrid_ets_xgboost`?
2. Drive the four-call chain above on a tiny CSV. Confirm the backticked `linear_reg_…` id from `build_and_fit_workflow` is accepted by `evaluate_model`.
3. Call `plan_resamples` with `scheme="time_series_cv"`, `lag="0"` and `target_horizon=7` on your CSV. Which finding code appears, and which argument fixes it?
4. Read `models://catalog` (or `list_models`) and name one model Chapter 35 never fits (`lm_gam` or `dynamic_reg`).
5. Read `guide://coverage`. Name one package the MCP server does not expose, then check your answer with `await mcp.list_tools()`.
