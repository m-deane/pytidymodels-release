# Chapter 178: py_mcp

`py_mcp` is the MCP (Model Context Protocol) server for py-tidymodels. An agent host talks to it over stdio or HTTP instead of importing Python: it loads data, builds and fits workflows, evaluates, tunes, explains, forecasts, runs sensitivity and optimisation, and keeps the results in server-side registries. This page is the package deep dive: layout, a live count of what the server registers, the settings and guards, and one real tool chain driven in-process. Chapters 85 and 86 cover the modeller's workflow and the mechanical tool inventory; this page does not repeat them.

## Learning Objectives

- Place `py_mcp` in the stack and list what the package contains
- Count tools, annotations, prompts and resources from the running server
- Read the settings and the file-access guard
- Drive a tool chain in-process with `fastmcp.Client`, including tools that take JSON as a string
- Know what the server does not expose

## Purpose and layer

`py_mcp` is a consumer of the library, not part of the modelling stack: it imports `py_parsnip`, `py_workflows`, `py_tune`, `py_sensitivity`, `py_optimize`, `py_causal` and others, and wraps them as tools. `py_mcp.__all__` is just `create_server` and `__version__`; the surface is the tool registry.

Requires `pip install -e ".[mcp]"`. The library accepts `fastmcp>=3.0.0,<4.1`; outside that range `import py_mcp.server` exits with an install message (Chapter 86 records the failure seen with fastmcp 4.2.7). This chapter ran with fastmcp 4.0.11 and `py_mcp` 1.1.0.

## Package layout

```python
from pathlib import Path

root = Path("py_mcp")
print("top level:", sorted(p.name for p in root.iterdir() if p.suffix == ".py" or (p.is_dir() and p.name != "__pycache__")))
for sub in ("tools", "registries", "resources", "prompts"):
    files = sorted(p.stem for p in (root / sub).glob("*.py") if p.stem != "__init__")
    print(f"{sub} ({len(files)}):", files)
```

```text
top level: ['__init__.py', '__main__.py', 'annotations.py', 'config.py', 'errors.py', 'evals', 'progress.py', 'prompts', 'rate_limiter.py', 'recommend_engine.py', 'registries', 'resources', 'serialization.py', 'server.py', 'timeouts.py', 'tools']
tools (22): ['_model_constants', 'advanced', 'causal', 'composition', 'data', 'evaluation', 'governance', 'interpretation', 'lineage', 'metadata', 'model_params', 'modeling', 'optimize', 'planning', 'readers', 'recipes', 'search', 'sensitivity', 'signals', 'tuning', 'visualization', 'workflowsets']
registries (3): ['dataset_registry', 'model_registry', 'results_registry']
resources (3): ['apps', 'catalogs', 'guide']
prompts (1): ['workflows']
```

| Part | Role |
|---|---|
| `server.py` | `create_server()`, the `mcp` instance, lifespan state (`AppState`), version guard, middleware |
| `config.py` | `MCPSettings`, a frozen dataclass filled from environment variables |
| `registries/` | `DatasetRegistry`, `ModelRegistry`, `ResultsRegistry`: ids a later tool call can use |
| `tools/` | The tools, grouped by module; model constants in `_model_constants.py` |
| `resources/`, `prompts/` | Read-only catalogs and guides; multi-step workflow prompts |
| `rate_limiter.py`, `timeouts.py`, `errors.py`, `annotations.py` | Guard rails and typing of failures |
| `evals/` | A tool-use evaluation (`tool_use_eval.xml`, `run_eval.py`) |

## What the live server registers

Counting from the running server beats quoting a number. Annotations tell a host which tools are safe to run without asking.

```python
import asyncio
import collections
import warnings
warnings.filterwarnings("ignore")
import py_mcp
from py_mcp.server import mcp

async def inventory():
    tools = await mcp.list_tools()
    by_module = collections.Counter(t.fn.__module__.split(".")[-1] for t in tools)
    read_only = sum(bool(t.annotations and t.annotations.read_only_hint) for t in tools)
    destructive = sum(bool(t.annotations and t.annotations.destructive_hint) for t in tools)
    print("py_mcp version:", py_mcp.__version__)
    print("tools:", len(tools), "| read-only:", read_only, "| destructive:", destructive)
    print("by module:", dict(by_module.most_common()))
    print("prompts:", [p.name for p in await mcp.list_prompts()])
    print("resources:", [str(r.uri) for r in await mcp.list_resources()])

asyncio.run(inventory())
```

```text
py_mcp version: 1.1.0
tools: 114 | read-only: 90 | destructive: 15
by module: {'workflowsets': 20, 'composition': 13, 'metadata': 12, 'recipes': 9, 'modeling': 8, 'advanced': 8, 'governance': 7, 'data': 6, 'sensitivity': 5, 'readers': 5, 'evaluation': 4, 'tuning': 3, 'lineage': 3, 'interpretation': 2, 'search': 2, 'optimize': 2, 'causal': 2, 'visualization': 1, 'planning': 1, 'signals': 1}
prompts: ['quick_comparison', 'full_pipeline', 'time_series_forecast', 'panel_analysis', 'uncertainty_quantification', 'smart_recipe', 'split_planning', 'causal_analysis', 'hierarchical_forecast', 'reproducible_experiment']
resources: ['ui://py-tidymodels/tidy-model', 'health://status', 'models://catalog', 'engines://catalog', 'steps://catalog', 'metrics://catalog', 'conformal://methods', 'frequencies://catalog', 'presets://automl', 'guide://usage', 'guide://leakage', 'guide://methods', 'guide://coverage']
```

The count is 114 on this checkout. The project notes quote 112; Chapter 86 explains the difference. The package-adjacent tools you may want to find by name are `sensitivity_run`, `sensitivity_importance`, `sensitivity_curves`, `sensitivity_scenario`, `optimize_inputs`, `list_optimize_engines`, `check_causal_assumptions`, `estimate_treatment_effect` and `run_signal_workflow`. There is no Bayesian-specific tool: a PyMC model goes through the generic modelling tools (`bayesian` is a model category) and no tool name contains `bayes`.

## Settings and guards

`MCPSettings` is immutable and read from environment variables when the module is imported. Two settings matter for safety: `data_root` limits what `load_dataset(file_path=...)` may read, and `auth_token`/`cors_origins` apply to the HTTP transport.

```python
import dataclasses
from py_mcp.config import settings

for field in dataclasses.fields(settings):
    print(f"{field.name:30s} {getattr(settings, field.name)!r}")
```

```text
transport                      'stdio'
host                           '127.0.0.1'
port                           8001
data_root                      '/home/user/py-tidymodels2'
max_datasets                   10
max_dataset_memory_mb          500
max_models                     20
model_persist_dir              ''
max_results                    50
computation_timeout_seconds    600
search_state_dir               '/tmp/py_mcp_searches'
snapshot_dir                   '/tmp/py_mcp_snapshots'
log_level                      'INFO'
rate_limit_max_calls           120
rate_limit_window_seconds      60
cors_origins                   ''
auth_token                     ''
mask_error_details             False
max_dataframe_rows             200
```

## Drive a chain in-process

`fastmcp.Client(mcp)` calls tools through the same dispatch a host uses, without a subprocess. The data is Algeria's rows from the bundled `refinery_margins` file, passed as `csv_data`. Two points to read from the output: IDs are parsed from the markdown the tools return, and tools that take structured input (`decision_vars`, `baseline`) take a JSON string, not a dict.

```mermaid
flowchart LR
    H["Client or host"] --> L["load_dataset"]
    L -->|"dataset_id"| B["build_and_fit_workflow"]
    B -->|"model_id"| S["sensitivity_importance"]
    B -->|"model_id"| O["optimize_inputs"]
    L -.-> R["dataset and model registries"]
    B -.-> R
```

*The chain driven below: each tool returns markdown carrying the id the next tool needs; the registries keep the objects between calls.*

```python
import asyncio
import json
import re
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from fastmcp import Client
from fastmcp.exceptions import ToolError
from py_mcp.server import mcp

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date")[
    ["date", "brent_cracking_nw_europe", "brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]
]
alg["date"] = alg["date"].dt.strftime("%Y-%m-%d")
csv = alg.to_csv(index=False)

def backticked(text, prefix):
    return re.search(rf"`({re.escape(prefix)}[a-zA-Z0-9_]*)`", text).group(1)

async def main():
    async with Client(mcp) as c:
        r = await c.call_tool("load_dataset", {"csv_data": csv, "name": "alg", "date_columns": ["date"]})
        ds = backticked(r.content[0].text, "alg")
        print(r.content[0].text.split("### Preview")[0].strip())

        r = await c.call_tool("build_and_fit_workflow", {
            "dataset_id": ds,
            "formula": "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe",
            "model_type": "linear_reg", "engine": "sklearn", "test_prop": 0.2, "date_column": "date"})
        mid = backticked(r.content[0].text, "linear_reg")
        print("\n" + r.content[0].text.split("#### Test Metrics")[0].strip().replace(mid, "<model_id>"))
        print(r.content[0].text.split("#### Test Metrics")[1].strip())

        r = await c.call_tool("sensitivity_importance", {"model_id": mid, "dataset_id": ds})
        print("\n" + r.content[0].text.strip())

        # structured arguments are JSON strings
        args = {
            "model_id": mid,
            "decision_vars": json.dumps({"es_sider_cracking_med": {"low": 0.41, "high": 13.64}}),
            "baseline": json.dumps({"brent": 73.07, "es_sider_cracking_med": 2.47, "urals_cracking_nw_europe": 1.94}),
            "seed": 1,
        }
        r = await c.call_tool("optimize_inputs", args)
        print("\n" + r.content[0].text.split("```json")[0].strip())

        try:
            await c.call_tool("optimize_inputs", {**args, "decision_vars": {"es_sider_cracking_med": [0.41, 13.64]}})
        except ToolError as exc:
            print("\nToolError (dict passed instead of a JSON string):", str(exc).splitlines()[0])

        try:
            await c.call_tool("load_dataset", {"file_path": "/etc/passwd", "name": "x"})
        except ToolError as exc:
            print("\nToolError (path outside MCP_DATA_ROOT):", str(exc))

asyncio.run(main())
```

```text
**Dataset loaded**: `alg_2e1a_192020`
**Shape**: 192 rows x 5 columns
**Columns**: date (datetime64[ns]), brent_cracking_nw_europe (float64), brent (float64), es_sider_cracking_med (float64), urals_cracking_nw_europe (float64)

### Model Fitted Successfully

**model_id**: `<model_id>`
**Model**: linear_reg / sklearn
**Formula**: `brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe`
**Train rows**: 153 | **Test rows**: 39
| metric    | value   |
|:----------|:--------|
| rmse      | 0.9413  |
| mae       | 0.7532  |
| r_squared | 0.8407  |

### Sensitivity result
**Method**: `pfi`
**Perturb strategy**: `baked`
**Features analyzed**: 3
**Duration**: 35 ms
**Target**: `brent_cracking_nw_europe`

### Top 15 features by importance

| rank   | feature                  | importance   | importance_std   | importance_category   |
|:-------|:-------------------------|:-------------|:-----------------|:----------------------|
| 1      | es_sider_cracking_med    | 0.6418       | 0.0451           | critical              |
| 2      | urals_cracking_nw_europe | 0.3461       | 0.0352           | moderate              |
| 3      | brent                    | -0.0000      | 0.0001           | minor                 |

**Caveats (read before relying on these numbers):**
- `correlated_features`: Highly correlated features: es_sider_cracking_med~urals_cracking_nw_europe (0.88). permutation importance is split or understated across correlated features, so individual ranks are unreliable.

## Optimised inputs

- **es_sider_cracking_med**: 13.64

Predicted 7.514505599729623 (baseline 1.3241840192146617, improvement 6.190321580514961).
Converged True (solver success True).
Method `linprog`, 2 evaluations.

Warnings:
- The decision bounds for 'es_sider_cracking_med' (0.41 to 13.64) reach outside the training range (1.97 to 13.64), so predictions there extrapolate beyond the data the model saw.
- No expected signs were provided; optimisation used bounds and constraints only.

ToolError (dict passed instead of a JSON string): 1 validation error for call[optimize_inputs]

ToolError (path outside MCP_DATA_ROOT): Error calling tool 'load_dataset': file_path is not permitted. The path is outside the directory this server may read from (MCP_DATA_ROOT). Use a path under the configured data root, or pass the data as csv_data
```

Read the output rather than skim it. The fit reports test metrics from a held-out 20 percent. The sensitivity tool returns the same collinearity caveat that `py_sensitivity` raises in Python (Chapter 176), so a host sees it too. The optimisation answer sits at the upper bound, as the linear-model search does in Chapter 177, and the tool warns that the lower bound (0.41) lies below the training range (1.97 to 13.64), so the search would extrapolate. Passing a dict where a JSON string is expected fails validation before the tool runs, and a `file_path` outside `MCP_DATA_ROOT` is refused with a message that names the setting and offers `csv_data` as the alternative.

## Running the server

The entry points are `python -m py_mcp` (stdio by default, for hosts such as Claude Desktop) and `create_server()`. `py_mcp/__main__.py` documents `--transport http`, `--host` and `--port`; the defaults come from `MCP_TRANSPORT`, `MCP_HOST` and `MCP_PORT`. HTTP on a non-loopback host requires `MCP_AUTH_TOKEN` (the server exits with status 2 otherwise), and `CORS_ORIGINS` enables CORS. I did not start a long-running server in this chapter, so the launch commands are not executed here:

```python
# not executed: each starts a blocking server process
#   python -m py_mcp
#   python -m py_mcp --transport http --port 8001
#   MCP_AUTH_TOKEN=<secret> python -m py_mcp --transport http --host 0.0.0.0
```

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| Passing a dict for `decision_vars` or `baseline` | JSON string: `json.dumps({...})` |
| `{"x": [0.41, 13.64]}` as bounds | Bounds are `{"low": 0.41, "high": 13.64}`; a bare list appears to be read as discrete levels (an earlier run of this chapter's chain, using a list, selected the `enumeration` method and warned that the baseline lay outside the levels) |
| Reading a file outside the working directory | `load_dataset(file_path=...)` is limited to `MCP_DATA_ROOT`; send `csv_data` instead |
| Assuming tool ids look like `ds_1` | Parse the backticked id from the returned markdown |
| Quoting a tool count from a document | Count from `mcp.list_tools()` |
| Expecting a Bayes-specific tool | None exists; use the generic modelling tools |

## Dashboard

None. `py_mcp` and the React dashboard are separate surfaces over the same library: the dashboard has its own FastAPI routes under `/api/`, it does not call the MCP server, and no screenshot applies. I did not verify any link between the two beyond reading their separate entry points.

## When to use it

| Pros | Cons |
|---|---|
| Lets an agent drive the library without writing Python | A stateful session: ids live in server memory and registries are capped (`max_datasets`, `max_models`) |
| Annotations separate read-only from destructive tools | Structured arguments are JSON strings, easy to get wrong |
| Same caveats as the library (collinearity, leakage guides) surface to the host | Tool output is markdown to parse, not typed objects |
| In-process `Client` makes it testable | Needs `fastmcp` in a narrow supported range |

## Related chapters

Chapter 85 (MCP for modelers), Chapter 128 (MCP optimisation tools), Chapter 146 (sensitivity story, dashboard, MCP), Chapter 86 (the MCP tool inventory), Chapter 179 (py_skills_ai, which has an `mcp_host_usage` skill).
