# Chapter 86: The MCP Tool Inventory, Counted Mechanically

`py_mcp` is the server an agent host talks to instead of importing Python. This chapter answers one question first: how many tools does it expose? The tool count has been quoted as 102, 112 and 114 in different places. All three came from a real count at some date, so the useful lesson is how to count and what each number measures.

Chapter 85 teaches how to drive the server. This chapter is the inventory behind it: modules, tools, annotations, resources and prompts, every number produced by code you can run here.

## Learning Objectives

- Count the MCP tools three ways (decorator lines, decorators under `py_mcp/tools/`, the live server) and say why they differ
- Resolve the 112 versus 114 discrepancy and know which label is right
- List the tools per module from the running server instead of from a document
- Read the read-only / destructive annotation split that a host uses to decide when to ask
- List the resources and prompts the server registers
- Install the packages the server needs, including the one that fails silently when missing

## Install and requirements

The server needs `fastmcp`, and the library refuses a version outside its tested range. On the day this chapter was run, `pip install fastmcp` resolved to 4.2.7 and `import py_mcp.server` stopped with this message:

```text
py_mcp requires fastmcp>=3.0.0,<4.1 (found 4.2.7). Install a supported release with: pip install "fastmcp>=3.0.0,<4.1" (or pip install -e ".[mcp]").
```

After `pip install "fastmcp>=3.0.0,<4.1"` the server imported, with fastmcp 4.0.11. The `[mcp]` extra in `pyproject.toml` also lists `tabulate`, with the comment "without it dataframe_to_markdown degrades silently". Chapter 87 shows what that degradation costs. Install the extra, not the pieces:

```bash
pip install -e ".[mcp]"
```

## Three ways to count, three answers

A grep for `@mcp.tool` over `py_mcp/` matches text, and not every match is a tool. A grep for the decorator under `py_mcp/tools/` counts the tools registered with the decorator form. The running server counts everything it registered, including tools registered by a call.

```python
import re
from pathlib import Path

root = Path("py_mcp")
raw = 0
raw_by_file = {}
for path in sorted(root.rglob("*.py")):
    n = len(re.findall(r"@mcp\.tool", path.read_text(encoding="utf-8")))
    if n:
        raw_by_file[str(path)] = n
        raw += n
print("raw '@mcp.tool' matches under py_mcp/:", raw)
outside = {k: v for k, v in raw_by_file.items() if not k.startswith("py_mcp/tools/")}
print("matches outside py_mcp/tools/ (comments and docstrings):", outside)

decorated = sum(
    len(re.findall(r"^\s*@mcp\.tool", p.read_text(encoding="utf-8"), flags=re.M))
    for p in (root / "tools").glob("*.py")
)
print("decorator lines under py_mcp/tools/:", decorated)

optimize = (root / "tools" / "optimize.py").read_text(encoding="utf-8")
called = re.findall(r"^\s*(\w+) = mcp\.tool\(\)\(", optimize, flags=re.M)
print("registered by a call in optimize.py:", called)
print("decorators + calls:", decorated + len(called))
```

```text
raw '@mcp.tool' matches under py_mcp/: 118
matches outside py_mcp/tools/ (comments and docstrings): {'py_mcp/rate_limiter.py': 1, 'py_mcp/serialization.py': 1, 'py_mcp/server.py': 3}
decorator lines under py_mcp/tools/: 112
registered by a call in optimize.py: ['optimize_inputs', 'list_optimize_engines']
decorators + calls: 114
```

The three counts, and what each measures:

| Count | Value | What it measures |
|-------|------:|------------------|
| Raw `@mcp.tool` text matches in `py_mcp/` | 118 | Lines that mention the decorator, including the server's own comments and docstrings |
| Decorator lines under `py_mcp/tools/` | 112 | Tools registered with `@mcp.tool` |
| Decorators plus the two `mcp.tool()(...)` calls in `optimize.py` | 114 | Every tool a running server exposes |

`optimize.py` registers `optimize_inputs` and `list_optimize_engines` inside a function with `mcp.tool()(handle_tool_error(...))`, because it wraps them in an error handler first. A decorator grep never sees those two lines.

### The 112 versus 114 label, resolved

`MCP_SERVER_GUIDE.md` says "112 tools registered with an `@mcp.tool` decorator". That is a correct sentence: 112 is the decorator count. The same sentence adds that `optimize.py` calls `mcp.tool()` at import, so a running server exposes 114. Chapter 85 and Chapter 89 say 114 because they describe what a host sees. One older line in Chapter 85 called its per-module table "decorator counts" while totalling 114. That wording is now corrected. The rule to follow:

- Say **114 tools** when you mean what a host can call.
- Say **112 decorated tools plus 2 registered by call** when you mean how the source is written.
- Never take either number from a document. Ask the server.

## Ask the server

`mcp.list_tools()` is the source of truth. Each tool object carries the function that implements it, so the module is `tool.fn.__module__`.

```python
import asyncio
import collections

from py_mcp.server import mcp


async def main():
    tools = await mcp.list_tools()
    by_module = collections.defaultdict(list)
    for tool in tools:
        by_module[tool.fn.__module__.split(".")[-1]].append(tool.name)
    print("tools:", len(tools), "modules:", len(by_module))
    for module in sorted(by_module):
        names = sorted(by_module[module])
        print(f"{module} ({len(names)}): " + ", ".join(names))


asyncio.run(main())
```

```text
tools: 114 modules: 20
advanced (8): compare_conformal_methods, fit_nested_workflow, fit_stacks, forecast_nested, generate_model_story, reconcile_forecasts, run_backtest, variable_report
causal (2): check_causal_assumptions, estimate_treatment_effect
composition (13): add_formula, add_model, add_postprocessor, add_recipe, add_step, bake_preview, create_workflow, extract_preprocessed_data, fit_workflow, get_recipe_info, inspect_workflow, list_selectors, list_workflows
data (6): explore_dataset, list_datasets_info, list_registered_datasets, load_dataset, profile_for_modeling, transform_dataset
evaluation (4): compare_forecasts, compute_conformal_intervals, export_results, what_if_predict
governance (7): compare_models_diebold_mariano, detect_data_drift, generate_model_card, generate_storyset, log_workflow_to_mlflow, plot_grouped_forecast_summary, run_vintage_backtest
interpretation (2): explain_partial_effects, explain_with_shap
lineage (3): list_dataset_snapshots, load_dataset_snapshot, snapshot_registered_dataset
metadata (12): get_available_engines, get_engine_capabilities, get_model_info, list_automl_presets, list_conformal_methods, list_engines, list_feature_selection_steps, list_forecast_frequencies, list_metrics, list_models, list_recipe_steps, list_skills
modeling (8): build_and_fit_workflow, evaluate_model, export_workflow_sql, extract_outputs, generate_forecast, list_registered_models, predict_new_data, set_model_engine
optimize (2): list_optimize_engines, optimize_inputs
planning (1): plan_resamples
readers (5): augment_model, forecast_table_model, glance_model, multi_predict_model, tidy_model
recipes (9): build_recipe, generate_formula, generate_formula_combinations, juice_recipe, prep_recipe, print_recipe, recommend_recipe_steps, validate_recipe, validate_workflow
search (2): cancel_formula_search, run_formula_search
sensitivity (5): importance_stability, sensitivity_curves, sensitivity_importance, sensitivity_run, sensitivity_scenario
signals (1): run_signal_workflow
tuning (3): compare_workflows, run_nested_tuning, tune_hyperparameters
visualization (1): get_plot
workflowsets (20): autoplot_workflowset, collect_predictions_workflowset, collect_workflowset_metrics, compare_conformal_workflowset, create_workflow_from_template, create_workflowset, extract_best_workflow_nested, extract_model_comparison, filter_coefficients, filter_models_combined, filter_stats, fit_workflowset, fit_workflowset_global, fit_workflowset_models, fit_workflowset_nested, from_cross_workflowset, generate_recipe_grid, list_workflow_templates, model_selection_report, rank_workflowset
```

The 20 module names match the `_TOOL_MODULES` list in `py_mcp/server.py`. Each module is imported with its own `try/except`, so a module whose optional package is missing drops out and the count falls. If your count is below 114, look at which module is missing from the listing. That is faster than diffing documents.

### Reading the module list

| Group | Modules | What an agent does with them |
|-------|---------|------------------------------|
| Discover | `metadata`, `data`, `readers`, `lineage` | Catalogues, load and profile, tidy/glance/augment readers, dataset snapshots |
| Build | `recipes`, `composition`, `modeling`, `workflowsets` | Recipes and atomic workflow assembly, fit, forecast, multi-workflow sets |
| Tune and search | `tuning`, `search`, `optimize` | `tune_hyperparameters`, `run_nested_tuning`, `run_formula_search`, `optimize_inputs` |
| Analyse | `evaluation`, `interpretation`, `sensitivity`, `visualization`, `advanced`, `governance` | Conformal intervals, SHAP, sensitivity, plots, backtests, model cards |
| Plan and specialise | `planning`, `causal`, `signals` | Leakage-audited resampling, treatment effects, signal workflows |

`workflowsets` is the largest module (20 tools). `planning`, `visualization` and `signals` have one tool each.

## Annotations: what a host may skip asking about

Every tool carries MCP annotations from one table in `py_mcp/annotations.py`. A host can skip its approval prompt for a read-only tool and ask before one that changes state. The module's own header says the rule: read-only means the tool changes no registry, writes no file and reaches no external system.

```python
import asyncio

from py_mcp.server import mcp


async def main():
    tools = await mcp.list_tools()
    read_only = [t.name for t in tools if t.annotations and t.annotations.read_only_hint]
    mutating = sorted(t.name for t in tools if not (t.annotations and t.annotations.read_only_hint))
    destructive = sorted(t.name for t in tools if t.annotations and t.annotations.destructive_hint)
    open_world = sorted(t.name for t in tools if t.annotations and t.annotations.open_world_hint)
    print("read-only:", len(read_only))
    print("mutating:", len(mutating))
    print("destructive:", len(destructive))
    print("destructive tools:", ", ".join(destructive))
    print("open-world tools:", ", ".join(open_world))


asyncio.run(main())
```

```text
read-only: 90
mutating: 24
destructive: 15
destructive tools: add_formula, add_model, add_postprocessor, add_recipe, build_and_fit_workflow, fit_nested_workflow, fit_workflow, fit_workflowset, fit_workflowset_global, fit_workflowset_models, fit_workflowset_nested, load_dataset, load_dataset_snapshot, run_formula_search, transform_dataset
open-world tools: log_workflow_to_mlflow
```

Of 114 tools, 90 are read-only and 24 mutate state. Fifteen of the 24 are marked destructive, meaning a repeat call can replace something that already exists (`fit_workflow` can evict the least recently used model when the registry is full). `log_workflow_to_mlflow` is the only open-world tool, because it talks to an external tracker.

!!! warning "Hints, not enforcement"
    Annotations are advice to the client. A host set to auto-approve everything runs every tool. Chapter 88 covers where a hard gate has to live.

Chapter 88's figure shows 112 annotated tools (88 read-only, 24 mutating). It was drawn before the two optimize tools were added to the table and is not regenerated here. The live counts are above.

![Horizontal stacked bars of the number of tools in each of the 20 py_mcp modules, split into read-only, mutating but not destructive, and mutating and destructive. workflowsets has 20 tools, composition 13, metadata 12.](../images/ch158_tools_per_module.png)

*Tools per module and annotation class, read from the running server with list_tools() and annotations_for(); 114 tools in total.*

## Resources and prompts

Resources are read-only catalogues an agent should read before guessing arguments. Prompts script a multi-tool workflow.

```python
import asyncio

from py_mcp.server import mcp


async def main():
    resources = await mcp.list_resources()
    prompts = await mcp.list_prompts()
    print("resources:", len(resources))
    for r in resources:
        print("  ", r.uri)
    print("prompts:", len(prompts))
    print("  ", ", ".join(p.name for p in prompts))


asyncio.run(main())
```

```text
resources: 13
   ui://py-tidymodels/tidy-model
   health://status
   models://catalog
   engines://catalog
   steps://catalog
   metrics://catalog
   conformal://methods
   frequencies://catalog
   presets://automl
   guide://usage
   guide://leakage
   guide://methods
   guide://coverage
prompts: 10
   quick_comparison, full_pipeline, time_series_forecast, panel_analysis, uncertainty_quantification, smart_recipe, split_planning, causal_analysis, hierarchical_forecast, reproducible_experiment
```

That is 13 resources: seven catalogues (`models://`, `engines://`, `steps://`, `metrics://`, `conformal://`, `frequencies://`, `presets://`), four guides (`guide://usage`, `leakage`, `methods`, `coverage`), `health://status` and the `ui://py-tidymodels/tidy-model` app that `tidy_model` serves. Chapter 89's table once said 11 resources and the AGENTIC quickstart said 102 tools and 11 resources. Both are corrected to the live counts: 114 tools, 10 prompts, 13 resources.

## Configuration the inventory depends on

`py_mcp/config.py` reads environment variables with defaults. These are the ones that change what the inventory does in practice:

| Variable | Default | Effect |
|----------|---------|--------|
| `MCP_TRANSPORT`, `MCP_HOST`, `MCP_PORT` | `stdio`, `127.0.0.1`, `8001` | How a host connects |
| `MCP_DATA_ROOT` | the working directory at start-up | The filesystem root `load_dataset(file_path=...)` may read from |
| `MAX_DATASETS`, `MAX_MODELS`, `MAX_RESULTS` | 10, 20, 50 | Registry sizes; a full registry evicts the oldest entry |
| `COMPUTATION_TIMEOUT_SECONDS` | 600 | Bound on a long tool call |
| `RATE_LIMIT_MAX_CALLS`, `RATE_LIMIT_WINDOW_SECONDS` | 120, 60 | Rate limit per client and tool |
| `MCP_SEARCH_STATE_DIR`, `MCP_SNAPSHOT_DIR` | unset | Where `run_formula_search` and snapshots write |
| `MCP_AUTH_TOKEN` | empty | Bearer token for HTTP clients; `py_mcp.__main__` refuses to start HTTP on a non-loopback address without it (stated in `config.py`) |

I read these defaults from `py_mcp/config.py` in this session. I did not start the HTTP transport, so I have not verified the authentication behaviour in the last row: treat it as unconfirmed.

## Dashboard

The React dashboard has no MCP station, no tool browser and no skills page. A search of `react-dashboard/backend` and `react-dashboard/frontend/src` for `py_mcp` and `py_skills_ai` finds only the feature-selection catalogue and recipe routes, which import library step names. No dashboard capture exists for this chapter and none is drawn here.

The nearest dashboard feature is run history. The Experiments tab lists stored runs; it is a different record from an MCP session, whose registries live in server memory and vanish when the server stops.

## When to use it

| Use the MCP inventory when | Skip it when |
|-----------------------------|--------------|
| You are writing docs or a host prompt that quotes a tool name or count | You only need to fit a model: call the library in Python |
| A host reports a missing tool and you need to see what registered | You want the dashboard's UI: it does not use MCP |
| You review approval behaviour for a deployment | You need a hard approval gate: annotations are hints |

Pros: the list is generated, so it cannot drift from the code; annotations give hosts a uniform approval signal. Cons: counts depend on optional packages at import time; the tool surface is large (114), so an agent needs the catalogues and prompts to choose well.

## Exercises

1. Run the first block, then add a fake `@mcp.tool` comment to a scratch copy of a module and watch the raw count change while the live count does not.
2. Unset an optional dependency in a throwaway environment, import `py_mcp.server`, and report which modules drop out of the listing.
3. List the 24 mutating tools. For each, say whether you would let a host skip its prompt.
4. Find a document in your own project that quotes a tool count and replace the number with the command that produces it.
