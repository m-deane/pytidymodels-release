# Chapter 87: Driving the MCP Server In Process

An MCP host sends JSON, the server runs library code, and markdown comes back. You can watch that whole exchange without a chat client, because `fastmcp.Client(mcp)` talks to the server object in memory. This chapter drives the server that way: catalogues, a guide, a prompt, a fit-and-evaluate chain, a leakage audit, an error, and the offline tool-use evaluation that ships with the package. Nothing here needs a network or an LLM.

Chapter 86 counted the tools. Chapter 85 explains the stateful chain from a modeller's point of view. Here the goal is the mechanics a host depends on, plus the failure modes I hit while running the examples.

## Learning Objectives

- Open an in-process client against `py_mcp.server.mcp` and call a tool, read a resource and fetch a prompt
- Use `list_skills` to read the in-repo skills catalogue through MCP
- Run the load, fit and evaluate chain and parse ids from tool text
- Run `plan_resamples` and read its audit codes
- Read an error result instead of a stack trace
- Run the package's offline tool-use evaluation and explain what it proves
- Start the server over STDIO or HTTP, and know which of those this chapter did not run

## What the host sees

The client returns a result object per call. A tool result carries `content[0].text` (markdown or JSON text) and an `is_error` flag. A resource read returns text parts. A prompt returns messages. The server state (datasets, models, results) lives in registries on the server's lifespan context, so an id from one call is valid in a later call on the same server instance.

```mermaid
sequenceDiagram
    participant H as Host or in-process Client
    participant S as py_mcp server
    participant R as Registries on the lifespan context
    H->>S: call_tool load_dataset
    S->>R: store the dataset
    S-->>H: text containing the dataset id
    H->>S: call_tool build_and_fit_workflow with that id
    S->>R: read the dataset, store the model
    S-->>H: text containing the model id
    H->>S: call_tool evaluate_model with both ids
    S-->>H: markdown metrics table
```

## Catalogues, a guide and a prompt

```python
import asyncio

from fastmcp import Client
from py_mcp.server import mcp


async def main():
    async with Client(mcp) as client:
        catalogue = await client.call_tool("list_skills", {})
        print(catalogue.content[0].text.split("\n- eval")[0])

        one = await client.call_tool("list_skills", {"name": "mcp_host_usage"})
        print(one.content[0].text)

        guide = await client.read_resource("guide://leakage")
        print(guide[0].text.split("\n")[0])
        print(len(guide[0].text.split("\n")), "lines in guide://leakage")

        prompt = await client.get_prompt("split_planning", {})
        print(prompt.messages[0].content.text.split("\n")[0])


asyncio.run(main())
```

```text
### py_skills_ai catalogue

- skill `vintage_pit_safety` (skills/vintage_pit_safety/SKILL.md)
- skill `mcp_host_usage` (skills/mcp_host_usage/SKILL.md)
- skill `backtest_pit` (skills/backtest_pit/SKILL.md)
- skill `story_safety` (skills/story_safety/SKILL.md)
- skill `interpret_shap_guard` (skills/interpret_shap_guard/SKILL.md)
- workflow `fit_forecast` (workflows/fit_forecast.py)
- workflow `recipe_tune` (workflows/recipe_tune.py)
- hook `pit_leak` (hooks/pit_leak.py)
- hook `host_guard` (hooks/host_guard.py)
- hook `prep_leak` (hooks/prep_leak.py)
# mcp_host_usage

name: mcp_host_usage
description: Allow a catalog call that names a tool and a limit from 1 to 500.

# MCP host usage

A host calls catalog tools and reader tools with plain JSON. `host_guard` allows the call when `tool` is a non-empty string and `limit` is an integer from 1 to 500.

Refuse a callable, including a live function, a secret key, and any Ask Omega token. The guard does not look up a model id. Neither the allowed call nor the refused call fits a model.
# Leakage checklist for py-tidymodels
31 lines in guide://leakage
I need a resampling plan that cannot leak the future into training. Please follow these steps:
```

`list_skills` reads the same five skills Chapter 91 loads with `py_skills_ai.load_skill`. The MCP tool is read-only: it lists skills and returns skill text. It never calls `run_workflow`, `run_hook` or `run_evals`. A host that wants a workflow run has to call library code or the MCP fitting tools.

## The chain: load, fit, evaluate

Tool text is markdown, so a host that needs an id has to parse it. Ids contain a hash and a clock stamp, so the example prints only their stable prefix.

```python
import asyncio
import re

import numpy as np
import pandas as pd
from fastmcp import Client
from py_mcp.server import mcp

rng = np.random.default_rng(4)
n = 60
csv_data = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
    "sales": (100 + np.cumsum(rng.normal(0.4, 3, n))).round(2),
    "price": (9.99 + rng.normal(0, 0.3, n)).round(2),
}).to_csv(index=False)


def backticked_id(text, prefix):
    return re.search(rf"`({re.escape(prefix)}[a-zA-Z0-9_]*)`", text).group(1)


async def main():
    async with Client(mcp) as client:
        loaded = await client.call_tool(
            "load_dataset", {"csv_data": csv_data, "name": "sales", "date_columns": ["date"]}
        )
        dataset_id = backticked_id(loaded.content[0].text, "sales")
        print("dataset id starts with sales_:", dataset_id.startswith("sales_"))

        profile = await client.call_tool(
            "profile_for_modeling", {"dataset_id": dataset_id, "target": "sales"}
        )
        print([ln for ln in profile.content[0].text.split("\n") if "time_series" in ln][:1])

        fitted = await client.call_tool(
            "build_and_fit_workflow",
            {
                "dataset_id": dataset_id,
                "formula": "sales ~ price",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "test_prop": 0.2,
                "date_column": "date",
            },
        )
        model_id = backticked_id(fitted.content[0].text, "linear_reg")
        print("model id starts with linear_reg_sklearn_:", model_id.startswith("linear_reg_sklearn_"))

        scored = await client.call_tool(
            "evaluate_model",
            {"model_id": model_id, "dataset_id": dataset_id, "metrics": ["rmse", "mae"]},
        )
        print(scored.content[0].text.split("### Metrics")[1].strip())


asyncio.run(main())
```

```text
dataset id starts with sales_: True
['**Data type**: time_series']
model id starts with linear_reg_sklearn_: True
| metric   | value   |
|:---------|:--------|
| rmse     | 3.4595  |
| mae      | 2.9182  |
```

!!! warning "Same dataset, in-sample numbers"
    `build_and_fit_workflow(..., test_prop=0.2)` holds out the last 20% to report test metrics. `evaluate_model(model_id, dataset_id)` on the same `dataset_id` scores all 60 rows, most of which the model trained on (the tool output reports "60 used after alignment"). For a generalisation number, register a second CSV under its own id. Chapter 85 shows the `r_squared` flip this causes.

## Audit the split before fitting

`plan_resamples` builds a resampling scheme and audits it without fitting. The audit codes are the part an agent should act on.

```python
import asyncio
import json
import re

import numpy as np
import pandas as pd
from fastmcp import Client
from py_mcp.server import mcp

n = 60
rng = np.random.default_rng(4)
csv_data = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
    "sales": (100 + np.cumsum(rng.normal(0.4, 3, n))).round(2),
}).to_csv(index=False)


async def main():
    async with Client(mcp) as client:
        loaded = await client.call_tool(
            "load_dataset", {"csv_data": csv_data, "name": "sales", "date_columns": ["date"]}
        )
        dataset_id = re.search(r"`(sales[a-zA-Z0-9_]*)`", loaded.content[0].text).group(1)

        for label, args in [
            ("time_series_cv, lag 0, label spans 7 rows",
             {"scheme": "time_series_cv", "date_column": "date", "initial": "30",
              "assess": "7", "skip": "7", "lag": "0", "target_horizon": 7}),
            ("time_series_cv, lag 7",
             {"scheme": "time_series_cv", "date_column": "date", "initial": "30",
              "assess": "7", "skip": "7", "lag": "7", "target_horizon": 7}),
            ("vfold_cv on a dated series",
             {"scheme": "vfold_cv", "date_column": "date"}),
        ]:
            out = await client.call_tool("plan_resamples", {"dataset_id": dataset_id, **args})
            audit = json.loads(out.content[0].text)["audit"]
            codes = sorted({f["code"] for f in audit["findings"]})
            print(f"{label}: ok={audit['ok']} counts={audit['counts']} codes={codes}")


asyncio.run(main())
```

```text
time_series_cv, lag 0, label spans 7 rows: ok=True counts={'error': 0, 'warning': 2, 'info': 0} codes=['insufficient_gap']
time_series_cv, lag 7: ok=True counts={'error': 0, 'warning': 0, 'info': 0} codes=[]
vfold_cv on a dated series: ok=True counts={'error': 0, 'warning': 1, 'info': 0} codes=['random_folds_on_time_series']
```

Read `ok` carefully: it is true in all three rows because none produced an `error` finding. The first and third still carry warnings that matter (`insufficient_gap`, `random_folds_on_time_series`). An agent that stops at `ok` will accept a plan that the audit flagged. The `split_planning` prompt tells the agent to fix every error and treat warnings as likely mistakes.

## An error is a result, not a crash

With `raise_on_error=False` the client returns the failure as a result. The server wraps tool exceptions so the text names the problem and suggests a next call.

```python
import asyncio

from fastmcp import Client
from py_mcp.server import mcp


async def main():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "evaluate_model", {"model_id": "nope", "dataset_id": "nope"}, raise_on_error=False
        )
        print("is_error:", result.is_error)
        print(result.content[0].text)


asyncio.run(main())
```

```text
is_error: True
Error calling tool 'evaluate_model': "Model 'nope' not found. Available: none (use build_and_fit_workflow first)". Resource not found. Use list_registered_models to see fitted model IDs
```

The server also logs a full traceback to stderr when this happens. I kept stderr out of the printed output above, so expect a noisy terminal when you run it. The result text is what a host shows the model.

## Rate limiting

`RateLimiter` is a sliding-window counter keyed by client and tool. The server installs it as middleware with defaults of 120 calls per 60 seconds (`py_mcp/config.py`). The class itself has no network dependency:

```python
from py_mcp.rate_limiter import RateLimiter

limiter = RateLimiter(max_calls=3, window_seconds=60)
print([limiter.check("load_dataset") for _ in range(5)])
print("remaining:", limiter.remaining("load_dataset"))
print("other tool unaffected:", limiter.check("list_models"))
```

```text
[True, True, True, False, False]
remaining: 0
other tool unaffected: True
```

## The offline tool-use evaluation

`python -m py_mcp.evals.run_eval` replays recorded tool sequences from `py_mcp/evals/tool_use_eval.xml` through an in-memory client and checks the value it reads from the final output against the recorded answer. Its docstring says what that proves: each question is answerable with the server's tools today, and the recorded answers are still right. It makes no model call in the default `offline` mode.

```python
import subprocess
import sys

run = subprocess.run(
    [sys.executable, "-W", "ignore", "-m", "py_mcp.evals.run_eval"],
    capture_output=True, text=True,
)
print([ln for ln in run.stdout.splitlines() if ln.startswith("Accuracy")])
print("failures:", [ln for ln in run.stdout.splitlines() if "[FAIL]" in ln])
```

```text
['Accuracy: 13/13']
failures: []
```

This is the check that caught the silent dependency. Before I installed `tabulate`, the same command printed `Accuracy: 7/13` and six failures of the form `ValueError: no table after 'Test Metrics'`. Tool responses fell back to a plain text table, and the evaluator's table parser could not read it. After `pip install tabulate` it printed 13/13. I ran it both ways in this session. The failing run is not reproducible now without uninstalling the package, so that number is reported, not a runnable block.

The other mode, `--mode llm --model <id>`, gives each question to a model with the server's tools. It needs `ANTHROPIC_API_KEY` and the `anthropic` package and makes API calls.

<!-- notrun: needs an Anthropic API key and network access -->
```python
import subprocess
import sys

subprocess.run([sys.executable, "-m", "py_mcp.evals.run_eval", "--mode", "llm", "--model", "<model-id>"])
```

I have not run this mode. Treat its behaviour as unconfirmed beyond what the module docstring states.

## Starting the server

```bash
python -m py_mcp                                          # STDIO, for a desktop host
python -m py_mcp --transport http --host 127.0.0.1 --port 8001
```

I did not start either transport in this session. The commands are from Chapter 85 and `py_mcp/config.py`. Host configuration (for example a Claude Desktop entry) is in [MCP_SERVER_GUIDE.md](../quickstart/MCP_SERVER_GUIDE.md); I have not re-verified that file's host-config snippets here.

## Dashboard

None. The dashboard backend does not call `py_mcp`, so nothing in the React app corresponds to an MCP session, a prompt or a resource. Server state (registered datasets and models) exists only in the MCP process. The dashboard's equivalent of "what did I fit" is stored run results, listed on the Experiments tab. The two do not share storage.

## When to use it, pros and cons

| Use an in-process client when | Use something else when |
|-------------------------------|-------------------------|
| You test a tool change or a host prompt without a chat client | You want to fit one model: call `py_parsnip` directly |
| You want a CI check that recorded tool answers still hold (`run_eval` offline) | You need the dashboard UI: it has its own API |
| You debug what a host receives | You need multi-user state: the registries are per server process |

Pros: the same dispatch a host uses, no network, deterministic with seeded data. Cons: results are markdown to parse, ids carry timestamps, and the registries hold a fixed number of objects (defaults 10 datasets, 20 models) so a long session evicts old entries.

## Exercises

1. Add a call to `list_registered_models` after the fit and confirm the model id appears.
2. Call `plan_resamples` with `scheme="time_series_cv"` and a `lag` below `target_horizon`. Which code appears, and which argument fixes it?
3. Read `guide://methods` and name the resampling scheme it recommends for a series with overlapping labels.
4. Lower `RateLimiter(max_calls=...)` to 1 and write a loop that backs off until `check` returns true.
