# Chapter 89: Agentic Workflows

py-tidymodels does not ship a free-running LLM that fits models while you sleep. **Agentic** here means three composable pieces: search memory (`iterative_search` + `IterationState`), an MCP host (the `py_mcp` tools, prompts and resources an external agent calls), and a scheduled residual check that you wire up yourself. The first two are deterministic library code. The third is a pattern: the library supplies the residuals, and your cron or CI job supplies the schedule. The host (you, cron, or Claude) decides *when* to call each piece.

Chapter 22 teaches `iterative_search`. Chapter 85 teaches the 114 MCP tools. This chapter is the **map**: what the pieces are, how they nest, and when a one-shot `Workflow.fit` is enough. The runnable companions are Chapter 86 (tool inventory), 159 (driving the server in process), 160 to 162 (`py_skills_ai` skills, workflows, hooks, evals and the narrative guard) and 163 (the loops run end to end).

!!! note "What does not exist"
    Earlier editions of this chapter described `run_agent_tick`, `register_schedule`, `ScheduledAgentLoop`, an `OperatorSession` / `Proposal` approve gate and a dashboard Formula Search panel. None of these is in the code base today (the dashboard's formula-search panel and `/api/iteration/*` routes were removed). The approve gate is now the host's own tool-approval prompt plus the read-only planning tools below.

![Style A: search (iterative_search), then the MCP host, then a scheduled check. You own cron and the approval click.](../images/style-a/sa_ch48_four_layers.png)

## Learning Objectives

- Name the pieces and the question each answers
- Run `iterative_search` with `IterationState` / `state_path=` and resume it
- Drive the same search from an MCP host with `run_formula_search` / `cancel_formula_search`
- Use MCP prompts and resources to give an agent a governed workflow
- Schedule a residual check yourself (cron or CI) using tools and methods that exist, without claiming the library ships a scheduler
- Choose one-shot fit vs search vs MCP host vs scheduled check

## What "agentic" means in this library

![Style A: Workflow.fit is one number; iterative_search is rounds of IterationState.](../images/style-a/sa_ch48_oneshot_vs_loop.png)

| Piece | Object | Answers | Does **not** |
|------|--------|---------|--------------|
| 1. Search | `iterative_search` + `IterationState` (library); `run_formula_search` (MCP) | Which formula x model is still worth trying? | Start a final fit for you |
| 2. Host | `py_mcp`: 114 tools / 20 modules, 10 prompts, 13 resources (live count). `py_skills_ai` holds the in-repo workflows and safety checks; the external skills repository is [Chapter 188](90-pytidymodels-skills-standalone.md) | Load, profile, fit, evaluate from a chat client | Own your data store or cron |
| 3. Scheduled check (yours) | cron / CI job calling `run_vintage_backtest` or `NestedWorkflowFit.get_group_residuals()` | Did residuals / drift trip a threshold *this* run? | Exist as a library feature: no scheduler, triage queue or alert delivery ships |

!!! tip "Key Point"
    Agentic does not mean autonomous. The pit of success is: search remembers, the host's user approves tool calls, the library fits, and your own cron runs the check.

## Layer 1: formula × model search

Hyperparameter methods (`tune_bayes`, racing, `tune_genetic`) explore holes *inside* one workflow. When the open question is *which formula / preprocessor*, use `iterative_search`:

```python title="iterative_search remembers the shortlist"
import os
import tempfile

import numpy as np
import pandas as pd

from py_parsnip import linear_reg, rand_forest
from py_rsample import time_series_cv
from py_workflowsets import iterative_search

# seeded synthetic weekly series so the block runs as written
rng = np.random.default_rng(11)
n = 200
train = pd.DataFrame({
    "date": pd.date_range("2020-01-05", periods=n, freq="W"),
    "promo": rng.integers(0, 2, n).astype(float),
    "price": rng.normal(10, 1, n),
})
train["sales"] = 100 + 8 * train["promo"] - 3 * train["price"] + rng.normal(0, 2, n)

result = iterative_search(
    data=train,
    formulas=["sales ~ promo", "sales ~ promo + price"],
    models=[linear_reg(), rand_forest()],
    resamples=time_series_cv(train, date_column="date", initial=90, assess=14, slice_limit=4),
    max_rounds=5,
    candidate_policy="shortlist_expand",  # or "pool_only", or pass candidate_fn=
    state_path=os.path.join(tempfile.mkdtemp(), "search.json"),   # resume next session
    primary_metric="rmse",
    minimize=True,
)
print(result.best_wflow_id, result.best_formula, result.convergence_reason)
```

```text
r1_formula_2_linear_reg sales ~ promo + price no_improvement
```

- `IterationState.update(...)` advances rounds, detects relative improvement `< convergence_threshold` (default `1e-4`), and refreshes `best_wflow_id` / `shortlist_ids`. The run stops on convergence, on `patience` rounds without improvement (`convergence_reason` is `"converged"` or `"no_improvement"`), at `max_rounds`, or when no candidates remain. A search stopped through the cancel path returns `convergence_reason="cancelled"` (`py_workflowsets/iterative_search.py`), including when no round finished.
- Empty metrics after a round raise `RuntimeError` (no silent success).
- `state_path=` resumes a search; a data/resample fingerprint check warns (or raises, via `on_fingerprint_mismatch=`) if the data changed between sessions.
- The result also exposes `best_round`, `best_score`, `best_se`, `n_near_ties` and `score_table`. Selection stays mean-based; standard errors are reported only.
- This is a library API. The React dashboard has no Formula Search panel and no `/api/iteration/*` routes.

Details and `candidate_fn` pitfalls: Chapter 22. Quickstart: [ITERATIVE_WORKFLOW_SEARCH.md](../quickstart/ITERATIVE_WORKFLOW_SEARCH.md).

## Layer 2: the same search from an MCP host

An agent that cannot run Python can still drive the loop. `run_formula_search` (in `py_mcp/tools/search.py`) wraps `iterative_search` for a registered dataset:

```text
run_formula_search(dataset_id, formulas=[...], model_specs=[...],
                   search_id="sales-q3", max_rounds=5, patience=2,
                   candidate_policy="shortlist_expand", primary_metric="rmse")
cancel_formula_search(search_id="sales-q3")      # stop after the current round
run_formula_search(dataset_id, formulas=[...], search_id="sales-q3", resume=True)
```

It is long-running: it sends a progress notification per round, honours MCP request cancellation, and returns the partial result when cancelled. State is saved so `resume=True` continues. If you would rather steer each comparison yourself, use `from_cross_workflowset` + `fit_workflowset`.

Governance in the MCP layer is made of tools that exist today, and there is no separate session object:

| Need | Tool |
|------|------|
| Plan and audit resamples before fitting | `plan_resamples` |
| Reject unsafe formula names | `generate_formula` (formula safety gate) |
| Reproducible inputs | `snapshot_registered_dataset`, `list_dataset_snapshots`, `load_dataset_snapshot` |
| Point-in-time evaluation | `run_vintage_backtest`, `compare_models_diebold_mariano` |
| Audit trail and reporting | `log_workflow_to_mlflow`, `generate_model_card`, `detect_data_drift` |

The human gate is the MCP client's own tool-approval prompt: nothing fits unless the host's user lets the call through.

## Layer 3: MCP host: tools, prompts, resources

An MCP client (Claude, Cursor, a custom host) does not fit models itself. It calls tools: `profile_for_modeling`, `build_and_fit_workflow`, `evaluate_model`, `run_vintage_backtest`, … (114 tools in 20 modules, including `data`, `modeling`, `planning`, `search` and `governance`). `py_skills_ai` is the in-repo piece those workflows can call. Chapter 188 covers the external repository, which is separate from this package.

The server also ships ten prompts (`quick_comparison`, `full_pipeline`, `time_series_forecast`, `panel_analysis`, `uncertainty_quantification`, `smart_recipe`, `split_planning`, `causal_analysis`, `hierarchical_forecast`, `reproducible_experiment`) that script a multi-tool workflow for the agent, and read-only resources such as `guide://usage`, `guide://leakage`, `guide://methods`, `models://catalog`, `engines://catalog`, `steps://catalog` and `metrics://catalog`. An agent should read `guide://leakage` and call `plan_resamples` before it fits anything.

`build_and_fit_workflow` also takes `mode` and `quantile_levels`. Send `mode="quantile regression"` with `quantile_levels="0.1,0.5,0.9"` (a comma-separated string) and the host gets a quantile fit from `quantile_reg` (sklearn) or `boost_tree` (LightGBM, XGBoost, CatBoost). The MCP layer applies both with `set_mode` instead of passing them to the factory (`py_mcp/tools/model_params.py`, `build_model_spec`; `py_mcp/tools/modeling.py:235-250`). Send both arguments together, because `quantile_levels` without the quantile mode is rejected.

![Style A: load / profile → fit → evaluate_model → scheduled check Three boxes: load (profile_panel), fit (build_and_fit), evaluate (evaluate_model); the host drives and the library executes.](../images/style-a/sa_ch44_mcp_chain.png)

Stateful teaching path: Chapter 85. Counts in this tree: **114 tools / 20 modules** (112 `@mcp.tool` decorators under `py_mcp/tools/`, plus `optimize_inputs` and `list_optimize_engines`, which `optimize.py` registers by a `mcp.tool()(...)` call; Chapter 86 shows the count). Recipe-step recommendations for `dynamic_reg` already sit in `py_mcp/tools/recipes.py` `_MODEL_GROUPS`; you do not special-case that model in the host.

## Layer 4: a scheduled check you wire yourself

py-tidymodels has no scheduler, no triage queue and no alert-delivery tool. There is no MCP tool that ticks on a timer and no class that owns a loop. What the library does give you is the data a check needs: `NestedWorkflowFit.get_group_residuals()` returns a `dict` of per-group residual `pd.Series`, and the MCP host exposes `run_vintage_backtest` for point-in-time re-evaluation. Your cron job, GitHub Actions workflow or systemd timer supplies the schedule and decides what to do with a breach.

```python title="A script your own cron runs; the threshold logic is plain pandas"
import numpy as np

def breaches(group_residuals, n_sigmas=3.0):
    """Return {group: [index labels]} where |resid - median| > n_sigmas * 1.4826 * MAD."""
    out = {}
    for group, resid in group_residuals.items():
        med = resid.median()
        mad = (resid - med).abs().median()
        if mad == 0:
            continue
        z = (resid - med).abs() / (1.4826 * mad)
        hits = list(resid.index[z > n_sigmas])
        if hits:
            out[group] = hits
    return out

# nested_fit is a NestedWorkflowFit you refit or reload in the job; here a seeded synthetic one
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(5)
frames = []
for g in ["A", "B", "C"]:
    x = rng.normal(size=60)
    y = 2 * x + rng.normal(0, 0.5, 60)
    if g == "B":
        y[30] += 8  # injected spike
    frames.append(pd.DataFrame({"g": g, "x": x, "y": y}))
data = pd.concat(frames, ignore_index=True)
nested_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit_nested(data, group_col="g")

flagged = breaches(nested_fit.get_group_residuals(), n_sigmas=3.0)
print("flagged:", flagged)
print("exit status:", 1 if flagged else 0)
# in the scheduled job itself: `if flagged: raise SystemExit(f"residual breaches: {flagged}")`
# a non-zero exit fails the CI job
```

```text
flagged: {'B': [30]}
exit status: 1
```

Any scheduler works, for example `0 6 * * *` in crontab or a `schedule:` trigger in GitHub Actions. If you prefer to stay in an MCP host, have the scheduled job call `run_vintage_backtest` and compare its metrics with last week's. The alerting step (email, Slack, a ticket) is also yours. The library will not start a background thread for you.

![Style A: residuals → threshold → alert. Your cron owns the schedule. Three boxes: residuals (group residuals), threshold (n_sigmas x MAD), alert (yours to send).](../images/style-a/sa_ch48_agent_tick.png)

## Dashboard

The React dashboard runs configured workflows (`POST /api/workflow/run`) and shows Monitoring for the last fit. It has no formula-search panel and no approve-gate station. For multi-round search, call `iterative_search` from Python or `run_formula_search` from an MCP host. First session (data → Build → Run): Chapter 82 §30.13 and [REACT_DASHBOARD_STUDIO.md](../quickstart/REACT_DASHBOARD_STUDIO.md).

!!! warning "Warning"
    Monitoring in the dashboard is a **snapshot** of the last fit. It is not a scheduled check. If you need overnight triage, schedule your own job as in Layer 4.

## When to use which

| Situation | Use | Skip |
|-----------|-----|------|
| Known formula, known model, one series | `workflow().fit(train)` | Search |
| Many formulas, you will iterate this week | `iterative_search(..., state_path=)` | Re-running `from_cross` by hand |
| Analyst in a chat client | MCP host (Chapter 85), `run_formula_search` | Pasting notebooks into Slack |
| Need an audit trail | `snapshot_registered_dataset`, `generate_model_card`, `log_workflow_to_mlflow` | Untracked ad-hoc fits |
| Overnight residual breaks | your cron → script over `get_group_residuals()` or `run_vintage_backtest` | Hoping dashboard Monitoring is open |
| Column subset, not formula subset | Chapter 68 selection steps | This chapter's search loop |

A reasonable production compose:

1. Register and snapshot the dataset; run `plan_resamples`.
2. Search with `iterative_search` or `run_formula_search` (resumable via `state_path=` / `search_id`).
3. Fit and evaluate the winner (`build_and_fit_workflow`, `evaluate_model`, `run_vintage_backtest`).
4. Your cron runs a residual check over `NestedWorkflowFit.get_group_residuals()`.

## What this chapter does not add

- Tuning holes inside one spec: Chapters 20–22 (`tune_grid` / `tune_bayes` / `tune_genetic`).
- Column masks: Chapters 77, 78, 68.
- MCP tool encyclopedia: Chapter 85 + [MCP_SERVER_GUIDE.md](../quickstart/MCP_SERVER_GUIDE.md).
- A planner. There is still no in-library LLM client.
- A scheduler, triage queue or alert-delivery tool. Layer 4 is a pattern you build; the library ships no feature for it.

## Agentic stages 4 to 6

QS-Omega stages 4, 5 and 6 are the prompt files `4_plan`, `5_develop` and `6_test` under that repository's `main/agentic-workflow/prompts/`. Stage 4 plans the resampling. Stage 5 is the develop stage, where someone writes the fit by hand. Stage 6 tests what that fit produced. Those prompt files stay in the other repository.

This note does not register a new MCP tool. The tools stay disabled: nothing in this section turns a tool on, adds a prompt, or starts an agent. The map below only names tools the server already ships, in the modules that already hold them.

Stage 4 is `plan_resamples` and the planning tools in `py_mcp.tools.planning`. `plan_resamples` builds a scheme and audits it before any model is fit. Call it, or the same audit from Python, before a search.

Stage 5 is the modeling, recipes and tuning tools a developer would call by hand. `py_mcp.tools.modeling` fits and forecasts (`build_and_fit_workflow`, `predict_new_data`, `generate_forecast`). `py_mcp.tools.recipes` builds the preprocessor (`build_recipe`, `prep_recipe`, `recommend_recipe_steps`). `py_mcp.tools.tuning` searches and compares (`tune_hyperparameters`, `compare_workflows`, `run_nested_tuning`). A developer can call the same library functions without the host.

Stage 6 is the evaluation tools in `py_mcp.tools.evaluation`: `export_results`, `compute_conformal_intervals`, `what_if_predict` and `compare_forecasts`. They score or export a fit that already exists. They do not add a model class.

## Exercises

1. **Resume.** Run `iterative_search` for two rounds with `state_path=`. Kill the process. Resume. Confirm `formulas_tried` did not shrink.
2. **Cancel and resume over MCP.** Start `run_formula_search` with a `search_id`, call `cancel_formula_search`, then re-run with `resume=True` and confirm the saved rounds are kept.
3. **Schedule it yourself.** Put the `breaches` function in a script, run it from a real scheduler (cron or a GitHub Actions `schedule:` trigger) against a `NestedWorkflowFit`, and confirm a non-zero exit when you inject a 10-sigma spike into one group's residuals.
4. **Not monitoring.** In the dashboard, open Monitoring after a run. Write one sentence that distinguishes that snapshot of the last fit from a check your own scheduler runs on a timer.
