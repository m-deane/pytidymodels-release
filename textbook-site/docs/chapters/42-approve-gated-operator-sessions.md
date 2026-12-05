# Chapter 88: Approval Gates: What Exists

![Concept visual: an owl at a hub with spokes to tools and a checkpoint gate, illustrating an agent driving tools.](../images/art/concept-ch42-agent-tool-hub.jpg)

Earlier editions of this chapter taught `OperatorSession` and `Proposal`, a library-level approval record with a `run_block_reason` gate, a `/api/operator/*` route family and a Hub **Operator** panel. None of that is in the code base today. There is no `py_workflows.operator_session`, no `operator_store`, no `/api/operator` router in `react-dashboard/backend/main.py`, and no `OperatorSessionPanel` in the frontend. Code written against those names will fail on import.

!!! warning "Retired API"
    `OperatorSession`, `Proposal`, `run_block_reason`, `maybe_auto_approve_rule_engine`, `require_approval=` and `operator_session_id=` on `POST /api/workflow/run`, and `POST /api/formula-search/run` do not exist. The filename of this chapter is kept only so existing links resolve.

This chapter replaces them with what you can actually use. The short version: **the library has no approval object**. The human gate is the MCP host's own tool-approval prompt, steered by the annotations `py_mcp` puts on every tool. Chapter 89 shows how that gate sits next to search and a scheduled check you run yourself.

## Learning Objectives

- Say which approval features exist and which were retired
- Read the MCP tool annotations that tell a host when to ask before a call
- Use `plan_resamples` (read-only) before any tool that fits or searches
- Record search progress with `IterationState` and resume with `state_path=` or `search_id`
- Know that `POST /api/workflow/run` has no approval gate and what to do about it

## What exists, what does not

| Need | Exists today | Where |
|------|--------------|-------|
| Remember which formulas were tried, detect convergence | Yes | `IterationState`, `iterative_search` (Chapter 22) |
| Ask a human before a state-changing tool call | Yes, in the **host** | MCP annotations in `py_mcp/annotations.py` |
| Look before you fit | Yes | `plan_resamples`, `guide://leakage` |
| Cancel a running search | Yes | `cancel_formula_search`, or cancel the MCP request |
| Typed `Proposal` records with draft / approved / rejected status | No | retired |
| Approval-gated `POST /api/workflow/run` | No | the route runs what it is sent |
| Hub **Operator** panel, formula-search panel | No | not in the frontend |

## The gate is the host's prompt

MCP annotations are hints. A host such as Claude Desktop or Cursor can skip its approval prompt for a read-only tool and still ask before a tool that changes state. `py_mcp` classifies every registered tool in exactly one of two tables, and `tests/test_mcp/test_annotations_and_counts.py` fails if a tool is missing from both.

```python title="Read the annotations a host sees"
from py_mcp.annotations import annotations_for

for name in ["plan_resamples", "fit_workflow", "run_formula_search", "cancel_formula_search"]:
    a = annotations_for(name)
    print(name, a.read_only_hint, a.destructive_hint, a.idempotent_hint)
# plan_resamples True None True
# fit_workflow False True False
# run_formula_search False True False
# cancel_formula_search False False True
```

```mermaid
flowchart LR
    A["Agent proposes a tool call"] --> B{"annotations_for(name)"}
    B -->|"read_only_hint true"| C["Host may run it without asking"]
    B -->|"read_only_hint false"| D["Host asks the human first"]
    D -->|"approved"| E["Tool runs, registry or file changes"]
    D -->|"declined"| F["Nothing runs"]
```

How to read the rows:

- **Read-only** (`plan_resamples`): changes no registry and writes no file. A host may run it without asking. Heavy but stateless computations such as tunes and backtests are read-only too; they are bounded by `COMPUTATION_TIMEOUT_SECONDS` rather than by a prompt.
- **Destructive** (`fit_workflow`, `run_formula_search`): the call can replace something that already exists. `fit_workflow` can evict the least-recently-used entry when the model registry is full. `run_formula_search` writes its state file and, without `resume=True`, replaces it.
- **Mutating but not destructive** (`cancel_formula_search`): changes state, repeating it has no further effect.

![Left: bar chart of the 112 annotated py_mcp tools by class, 88 read-only, 15 mutating and destructive, 9 mutating and non-destructive. Right: a grid of the 24 mutating tools against destructiveHint, idempotentHint and openWorldHint, with fit_workflow marked destructive, cancel_formula_search marked idempotent and log_workflow_to_mlflow the only open-world tool.](../images/ch42_tool_annotation_classes.png)

Figure: the annotation tables in `py_mcp.annotations`, read through `annotations_for`. A host can skip its prompt for the 88 read-only tools and should ask before the other 24.

!!! note "Counts updated"
    The figure was drawn when 112 tools were annotated. The two `optimize.py` tools are registered by call, and on 2026-12-04 the live server reported 114 tools: 90 read-only, 24 mutating, of which 15 are destructive and one (`log_workflow_to_mlflow`) is open-world. Chapter 86 prints these counts from the running server. The image is not regenerated here.

!!! note "Hints, not enforcement"
    Annotations are advice to the client. A host configured to auto-approve everything will run every tool. The library does not check that a human said yes. If you need a hard gate, enforce it in the host configuration or in your own job runner.

## Look before you fit

The cheapest approval is a plan a person can read. `plan_resamples` audits a resampling scheme (leakage, overlap, embargo) without fitting anything, so a host can show the result before a state-changing call.

```text title="Typical host sequence"
profile_for_modeling   (read-only)
plan_resamples         (read-only)   <- show this to the user
run_formula_search     (destructive hint -> host asks)
```

An agent should read `guide://leakage` and call `plan_resamples` before it fits anything (Chapter 89).

## Search memory is still `IterationState`

`IterationState` answers "what has this search tried?", not "may it run?". It is a JSON-backed record you can save and reload atomically.

```python title="Atomic JSON round-trip"
import os
import tempfile
from py_workflows import IterationState

state = IterationState()
state.current_round = 2
state.best_wflow_id = "wf_1"
state.formulas_tried = ["sales ~ promo"]

path = os.path.join(tempfile.mkdtemp(), "search_state.json")
state.save(path)
loaded = IterationState.load(path)
print(loaded.current_round, loaded.best_wflow_id, loaded.formulas_tried)
# 2 wf_1 ['sales ~ promo']
```

`iterative_search(..., state_path=...)` resumes from that file and checks a data and resample fingerprint, governed by `on_fingerprint_mismatch="warn" | "raise" | "ignore"`. Over MCP, `run_formula_search(search_id=..., resume=True)` does the same, saving state after every round. See Chapter 22 for the full loop.

## The dashboard has no approval step

`POST /api/workflow/run` runs the configured workflow. There is no `require_approval` or `operator_session_id` field, and there is no formula-search route (`/api/formula-search/*` and `/api/iteration/*` are not mounted). On Spatial Hub the first session is data, Build, then Run workflow (Chapter 82 §30.13 and the Studio guide). If a shared deployment needs a review step before runs, put it in front of the API (a reverse proxy rule, a review of the saved config, or a separate job runner). The page cannot hold it.

## Exercises

1. In a Python shell, run `import py_workflows; hasattr(py_workflows, "OperatorSession")`. Confirm the answer is `False`.
2. Print `annotations_for(name)` for `list_registered_datasets`, `fit_workflow`, `evaluate_model`, `load_dataset` and `plan_resamples`. Which would a host skip the prompt for?
3. Run `iterative_search` for two rounds with `state_path=`, stop, and rerun. Confirm `current_round` continues instead of restarting.
4. Change a column in your data between two resumed runs and observe the fingerprint warning. Then set `on_fingerprint_mismatch="raise"`.
5. Sketch where you would put a human review step in front of `POST /api/workflow/run` on your own deployment, and what it would inspect.
