# Chapter 90: Agentic Loops in Practice, and Choosing the Pieces

Chapter 89 draws the map: a search with memory, a host that calls tools, and a scheduled check you own. This chapter runs the loops and then gives a decision table. The aim is to show what resumes, what stops, what an agent can and cannot do alone, and where the dashboard fits.

"Agentic" in this library never means autonomous. Every loop below stops at a limit you set, a convergence rule, or a cancel, and every state-changing step in a host passes through the host's approval prompt.

## Learning Objectives

- Run `iterative_search` for one round, then resume it from `state_path`
- Stop a search with `cancel_check` and read `convergence_reason`
- Run the same search over MCP with `run_formula_search` and resume it with `search_id`
- Write and run a residual check you could schedule yourself
- Say which loop pieces exist in the dashboard and which do not
- Choose between a one-shot fit, a search, an MCP host and a scheduled check

## The loop in the library

`iterative_search(data, formulas, models, resamples, ...)` fits every formula against every model in round 1, then adds candidates (by default one predictor at a time to the best formulas so far) and repeats. It stops at `max_rounds`, when no candidates remain, when relative improvement falls below `convergence_threshold`, or after `patience` rounds without improvement. The data below is seeded synthetic: `y` depends on `x1` and `x2`, and `x3` is noise.

```python
import os
import tempfile

import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import iterative_search

rng = np.random.default_rng(3)
n = 120
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 2 * data["x1"] - 1.5 * data["x2"] + rng.normal(0, 0.5, n)
cv = vfold_cv(data, v=4, seed=1)
state_path = os.path.join(tempfile.mkdtemp(), "search.json")

first = iterative_search(
    data, ["y ~ x3", "y ~ x1"], [linear_reg()], cv, max_rounds=1, state_path=state_path
)
print("after call 1:", first.best_formula, "| rmse", round(first.best_score, 4),
      "| stop:", first.convergence_reason)

second = iterative_search(
    data, ["y ~ x3", "y ~ x1"], [linear_reg()], cv, max_rounds=4, state_path=state_path
)
print("after call 2:", second.best_formula, "| rmse", round(second.best_score, 4),
      "| stop:", second.convergence_reason, "| best round:", second.best_round)
print("formulas tried by round:", second.formulas_by_round)
print("near ties within one SE:", second.n_near_ties)
```

```text
after call 1: y ~ x1 | rmse 1.5403 | stop: max_rounds
after call 2: y ~ x1 + x2 | rmse 0.4926 | stop: no_improvement | best round: 2
formulas tried by round: [['y ~ x1 + x3', 'y ~ x1 + x2'], ['y ~ x1 + x2 + x3', 'y ~ x2'], ['y ~ x1 + x2']]
near ties within one SE: 2
```

The second call read the saved state and continued from round 2 instead of starting over. It stopped with `no_improvement`, which is the `patience` rule. `n_near_ties` counts candidates within one standard error of the best. Selection stays mean-based, so a near tie means the ranking among those candidates is not reliable, and the code reports it instead of hiding it.

Cross-validation here is a plain `vfold_cv` on i.i.d. rows. For a dated series use `time_series_cv`, as Chapter 22 does.

```mermaid
flowchart TD
    A["Round r: fit every candidate on the resamples"] --> B["IterationState.update"]
    B --> C{"Stop?"}
    C -->|"relative improvement below convergence_threshold"| D["converged"]
    C -->|"patience rounds without a new best"| E["no_improvement"]
    C -->|"max_rounds reached or no candidates"| F["stopped"]
    C -->|"cancel_check returns true"| G["cancelled"]
    C -->|"no"| H["Expand candidates, save state_path"]
    H --> A
```

![Cross-validated RMSE with one standard error bars for each candidate formula in rounds 1 to 4, with a running best line that drops from about 1.5 to about 0.49 in round 2 and stays flat.](../images/ch163_search_rounds.png)

*iterative_search on seeded synthetic data (y depends on x1 and x2, x3 is noise, 120 rows, 4-fold vfold_cv): every candidate's mean RMSE by round, from the search's score_table.*

### Cancel

`cancel_check` is a callable polled between rounds. Returning true stops the search with the partial result.

```python
import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import iterative_search

rng = np.random.default_rng(3)
n = 120
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = 2 * data["x1"] - 1.5 * data["x2"] + rng.normal(0, 0.5, n)

calls = {"n": 0}


def stop_after_first_round():
    calls["n"] += 1
    return calls["n"] > 1


result = iterative_search(
    data, ["y ~ x1"], [linear_reg()], vfold_cv(data, v=4, seed=1),
    max_rounds=5, cancel_check=stop_after_first_round,
)
print("stop reason:", result.convergence_reason)
print("best so far:", result.best_formula, "| round:", result.best_round)
print("cancel_check polled:", calls["n"], "times")
```

```text
stop reason: cancelled
best so far: y ~ x1 | round: 1
cancel_check polled: 2 times
```

## The same loop over MCP

`run_formula_search` wraps `iterative_search` for a registered dataset. It holds out the last `test_prop` share of rows (default 0.2) and cross-validates on the rest, saves state under `search_id`, and resumes with `resume=True`. The script below needs the `if __name__` guard, because the tool runs its computation in a separate worker process. My first attempt without the guard (from a stdin script) failed with "worker process exited unexpectedly (exit code 1)", and the guard fixed it.

```python
import asyncio
import re

import numpy as np
import pandas as pd
from fastmcp import Client

from py_mcp.server import mcp

rng = np.random.default_rng(3)
n = 120
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 2 * data["x1"] - 1.5 * data["x2"] + rng.normal(0, 0.5, n)


def headline(text):
    keep = ("**Best formula**", "**Best rmse", "**Stopped because**", "**Train rows")
    return [ln for ln in text.splitlines() if ln.startswith(keep)]


async def main():
    async with Client(mcp) as client:
        loaded = await client.call_tool("load_dataset", {"csv_data": data.to_csv(index=False), "name": "toy"})
        dataset_id = re.search(r"`(toy[a-zA-Z0-9_]*)`", loaded.content[0].text).group(1)
        args = {"dataset_id": dataset_id, "formulas": ["y ~ x3", "y ~ x1"],
                "search_id": "demo", "max_rounds": 4, "cv_folds": 4}

        first = await client.call_tool("run_formula_search", args)
        print("first call")
        print("\n".join(headline(first.content[0].text)))

        again = await client.call_tool("run_formula_search", {**args, "resume": True})
        print("resumed call")
        print("\n".join(headline(again.content[0].text)))

        late = await client.call_tool("cancel_formula_search", {"search_id": "demo"}, raise_on_error=False)
        print("cancel after finish -> is_error:", late.is_error)


if __name__ == "__main__":
    asyncio.run(main())
```

```text
first call
**Best formula**: `y ~ x1 + x2`
**Best rmse (CV mean)**: 0.4831 (SE 0.02124)
**Stopped because**: no_improvement after 4 round(s) this call (4 in total)
**Train rows used for CV**: 96
resumed call
**Best formula**: `y ~ x1 + x2`
**Best rmse (CV mean)**: 0.4831 (SE 0.02124)
**Stopped because**: no_improvement after 1 round(s) this call (5 in total)
**Train rows used for CV**: 96
cancel after finish -> is_error: True
```

The MCP result carries the standard error and the near-tie count in the text, and a table of the top candidates with `wflow_id`, formula, round, mean and standard error. Cancelling a search that already finished is an error that says so. To cancel one that is running, the host sends `cancel_formula_search` while the first call is still waiting, or cancels the MCP request. I did not exercise a mid-run cancel over MCP in this session, so that path is described from the tool's docstring, not observed.

!!! note "Holdout rows"
    `run_formula_search` leaves the last `test_prop` rows out of the search entirely. The library call above used all 120 rows for its folds. The two RMSE values are not comparable for that reason.

## A residual check you schedule yourself

The library has no scheduler. What it gives you is the data: `NestedWorkflowFit.get_group_residuals()` returns a dict of per-group residual series. The check below is plain pandas over that dict. Group B has one residual shifted by 8 on purpose, so a breach is expected. Group A and C are generated the same way without the shift.

```python
import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(5)
frames = []
for group in ["A", "B", "C"]:
    x = rng.normal(size=60)
    y = 2 * x + rng.normal(0, 0.5, 60)
    if group == "B":
        y[30] += 8
    frames.append(pd.DataFrame({"g": group, "x": x, "y": y}))
data = pd.concat(frames, ignore_index=True)

nested = workflow().add_formula("y ~ x").add_model(linear_reg()).fit_nested(data, group_col="g")
residuals = nested.get_group_residuals()


def breaches(group_residuals, n_sigmas=3.0):
    """Return {group: [index labels]} where |resid - median| > n_sigmas * 1.4826 * MAD."""
    out = {}
    for group, resid in group_residuals.items():
        median = resid.median()
        mad = (resid - median).abs().median()
        if mad == 0:
            continue
        z = (resid - median).abs() / (1.4826 * mad)
        hits = list(resid.index[z > n_sigmas])
        if hits:
            out[group] = hits
    return out


flagged = breaches(residuals)
print("groups:", sorted(residuals))
print("flagged:", flagged)
print("exit status a cron job would return:", 1 if flagged else 0)
```

```text
groups: ['A', 'B', 'C']
flagged: {'B': [30]}
exit status a cron job would return: 1
```

Wrap that in a script that calls `raise SystemExit(1)` on a breach, and any scheduler (cron, a CI `schedule:` trigger, a systemd timer) can run it. The alert (email, a ticket) is yours too. A rule on a median and MAD flags single large residuals. It will miss slow drift, and on 60 points a 3-sigma rule can flag a fair share of ordinary residuals when the errors are not normal. Tune `n_sigmas` on your own history before alerting anyone.

## Dashboard

The dashboard has no search loop, no MCP station and no scheduler. A search of the backend routes finds no formula-search or iteration route, which matches CLAUDE.md: the Formula search panel and its `/api/iteration/*` routes were removed. Two features sit near the idea:

- **Experiments** lists stored runs and lets you reopen one or load its settings. It is a history of what you ran from the UI. It is not a record of an MCP session or a `iterative_search` state file.
- **Monitoring** in the dashboard is a snapshot of the last fit (Chapter 89). I have no capture of it and show none.

![The Experiments tab: run history table with run id, time, data file, models, set-up, primary metric (RMSE) and status, with Reopen and Load settings actions.](../images/dash/dash_experiments_history.png)

Figure: the Experiments page after the runs described in the screenshot catalog (a real capture, 1600 by 1000 at 2x, dark theme).

To run a multi-round search against the same data, call `iterative_search` from Python or `run_formula_search` from an MCP host, and then load the winning formula into the dashboard's Build page by hand.

## Choosing

| Situation | Use | Skip |
|-----------|-----|------|
| One formula, one model | `workflow().fit(train)` | Search |
| Several formulas, iterating this week | `iterative_search(..., state_path=)` | Re-running `from_cross` by hand |
| An analyst in a chat client | An MCP host with `run_formula_search` and `plan_resamples` | Pasting notebooks into a channel |
| Audit trail of data | `snapshot_registered_dataset` and friends | Untracked fits |
| Overnight residual breaks | Your own scheduler over `get_group_residuals()` | Expecting dashboard Monitoring to watch |
| Column subsets rather than formulas | Feature selection steps (Chapters 69-76) | This chapter's loop |
| Rules an agent must not break | `py_skills_ai` hooks (Chapter 92) | Trusting the prompt alone |

### Pros and cons of the agentic pieces

| Piece | Pros | Cons |
|-------|------|------|
| `iterative_search` | Resumable, fingerprint check on resume, reports near ties | Candidate expansion is one predictor at a time by default; mean-based selection can pick a noise winner |
| MCP host | Lets a non-Python client drive the stack; annotations steer approval | 114 tools to choose from; markdown results to parse; registries are per process |
| Scheduled check | Fully under your control | You build and own it; the library supplies only the residuals |
| `py_skills_ai` | Offline, small, tested | Five skills, two workflows, three hooks: narrow |

## Exercises

1. Run the first block with `max_rounds=1` twice with the same `state_path`. Does the second call add rounds or only reload?
2. Change one value in `data` between the two calls in the first block and read the fingerprint warning. Then set `on_fingerprint_mismatch="raise"`.
3. In the residual block, raise `n_sigmas` to 6. Does group B still flag? Lower `n_sigmas` to 2 and count the flags in A and C.
4. Write the cron line that would run your residual script every morning, and say where the alert goes.
