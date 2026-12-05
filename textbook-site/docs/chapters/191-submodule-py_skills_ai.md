# Chapter 179: py_skills_ai

`py_skills_ai` ships, inside the library, five short skills (Markdown rules for an agent host), two small workflows, three guard hooks and 20 committed eval cases. The skills are text; the hooks, workflows and evals are the code that backs them, so a rule such as "never use a random fold on a dated series" is checked by a function you can call. This page is the code deep dive. Chapter 91 covers the skill files as data and the standalone skills repository's relation to this package, and Chapters 185 and 187 cover that repository.

## Learning Objectives

- List the seeded skills, workflows, hooks and eval cases with `list_items()`
- Call each of the three hooks on events and read the allow/reason decisions
- Run both workflows, and see which refusals happen before any model is fitted
- Use `blank_after_as_of` to build a point-in-time vintage
- Run the committed evals, and know what the package does not do

## Purpose and layer

`py_skills_ai` is a consumer-tier package: it imports `py_parsnip`, `py_workflows`, `py_recipes` and `py_backtest`, and it does not import `py_signals`. Importing it opens no network client, and the eval runner reads no credential. It is part of py-tidymodels, not the separate `pytidymodels-skills-standalone` repository.

## Public API tour

```python
import inspect
from collections import Counter

import py_skills_ai

print("public functions:", [n for n in dir(py_skills_ai) if callable(getattr(py_skills_ai, n)) and not n.startswith("_") and n[0].islower()])
for name in ("list_items", "load_skill", "run_workflow", "run_hook", "run_evals"):
    print(f"  {name}{inspect.signature(getattr(py_skills_ai, name))}")
items = py_skills_ai.list_items()
print(Counter(i["kind"] for i in items))
for kind in ("skill", "workflow", "hook"):
    print(kind + "s:", [i["name"] for i in items if i["kind"] == kind])
```

```text
public functions: ['list_items', 'load_skill', 'run_evals', 'run_hook', 'run_workflow']
  list_items()
  load_skill(name)
  run_workflow(name, **kwargs)
  run_hook(name, event)
  run_evals()
Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})
skills: ['vintage_pit_safety', 'mcp_host_usage', 'backtest_pit', 'story_safety', 'interpret_shap_guard']
workflows: ['fit_forecast', 'recipe_tune']
hooks: ['pit_leak', 'host_guard', 'prep_leak']
```

| Piece | Names | Entry point |
|---|---|---|
| Skills | `vintage_pit_safety`, `mcp_host_usage`, `backtest_pit`, `story_safety`, `interpret_shap_guard` | `load_skill(name)` returns `frontmatter` and `body` |
| Workflows | `fit_forecast`, `recipe_tune` | `run_workflow(name, **kwargs)` |
| Hooks | `pit_leak`, `host_guard`, `prep_leak` | `run_hook(name, event)` returns `{"allow": bool, "reason": str}` |
| Evals | 20 cases in `py_skills_ai/evals/cases.py` | `run_evals()`, `python -m py_skills_ai.evals` |

```mermaid
flowchart TD
    A["What do you need?"] --> B{"Task"}
    B -->|"see what exists"| C["list_items"]
    B -->|"read guidance"| D["load_skill"]
    B -->|"check an event before a call"| E["run_hook"]
    B -->|"fit a forecast or tune a recipe"| F["run_workflow"]
    B -->|"check the package itself"| G["run_evals"]
```

*Which entry point to use for which job.*

## The hooks

A hook takes a plain dict event and returns an allow decision with a reason. Nothing is fitted, which is the point: the check is cheap enough to run before every call. `pit_leak` guards point-in-time rules, `prep_leak` guards preprocessing that would see rows past the training slice, and `host_guard` guards MCP-style host events.

```python
import py_skills_ai

events = [
    ("pit_leak", {"split": "random", "dated": True}),
    ("pit_leak", {"split": "temporal", "dated": True}),
    ("pit_leak", {"outcome": "y", "known_in_advance": ["y"]}),
    ("pit_leak", {"as_of": "2024-03-01", "revision_date": "2024-04-01"}),
    ("pit_leak", {"as_of": "2024-03-01", "revision_date": "2024-02-01"}),
    ("pit_leak", {"as_of": "2024-03-01", "revision_date": "2024-04-01T00:00:00+00:00"}),
    ("prep_leak", {"prep": "full"}),
    ("prep_leak", {"prep_rows": 120, "train_rows": 100}),
    ("prep_leak", {"step": "normalize", "outcome": "y", "columns": ["x", "y"]}),
    ("prep_leak", {"step": "lag", "lags": [0, 1]}),
    ("prep_leak", {"step": "lag", "lags": [1, 7]}),
    ("host_guard", {"tool": "list_models", "limit": 10}),
    ("host_guard", {"tool": "list_models", "limit": 5000}),
    ("host_guard", {"tool": "load_dataset", "api_key": "sk-not-real"}),
    ("host_guard", {"tool": "ask omega"}),
]
for hook, event in events:
    d = py_skills_ai.run_hook(hook, event)
    print(f"{hook:10s} {'ALLOW' if d['allow'] else 'DENY ':5s} {d['reason']}")
try:
    py_skills_ai.run_hook("no_such_hook", {})
except ValueError as exc:
    print("ValueError:", exc)
```

```text
pit_leak   DENY  a random fold on a dated series uses the future as if it were the past
pit_leak   ALLOW no future revision was offered
pit_leak   DENY  y cannot be known in advance
pit_leak   DENY  a revision dated after the as-of date cannot be a predictor
pit_leak   ALLOW the revision is visible at the as-of date
pit_leak   DENY  revision_date and as_of must both be timezone-aware or both be naive
prep_leak  DENY  prep on the full frame, including rows past the training slice, is refused
prep_leak  DENY  prep rows include rows past the training slice
prep_leak  DENY  y is the outcome and cannot be scaled with the predictors
prep_leak  DENY  a lag must be a positive integer; zero or a negative lag reads the current row or a later one
prep_leak  ALLOW prep stays on the training rows
host_guard ALLOW bounded catalog call
host_guard DENY  limit must be an integer from 1 to 500
host_guard DENY  api_key is not accepted
host_guard DENY  Ask Omega is not a tool on this server
ValueError: unknown hook. Use pit_leak, host_guard, prep_leak.
```

Two things to read in that output. The mixed-timezone event is refused rather than guessed (comparing a naive and an aware timestamp has no right answer). And `host_guard` refuses a secret key by name without ever looking at its value; the value in the event above is a fake string, not a credential.

## `blank_after_as_of`

`py_skills_ai.hooks.pit_leak.blank_after_as_of(frame, as_of, date_column="date", value_column="y")` builds an in-memory vintage with `py_backtest.create_vintage_data` and blanks every non-key column on rows whose vintage date is after `as_of`. It does not fit anything.

```python
import pandas as pd
from py_skills_ai.hooks.pit_leak import blank_after_as_of

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").tail(24)
frame = pd.DataFrame({"date": alg["date"].values, "x": alg["brent"].values, "y": alg["brent_cracking_nw_europe"].values})
as_of = frame["date"].iloc[12]
vintage = blank_after_as_of(frame, as_of=as_of)
later = vintage["as_of_date"] > pd.Timestamp(as_of)
print("as_of:", pd.Timestamp(as_of).date(), "| rows:", len(vintage), "| rows published after as_of:", int(later.sum()))
print("non-missing y after as_of:", int(vintage.loc[later, "y"].notna().sum()), "| non-missing y on or before:", int(vintage.loc[~later, "y"].notna().sum()))
print(vintage.columns.tolist())
```

```text
as_of: 2021-01-01 | rows: 48 | rows published after as_of: 23
non-missing y after as_of: 0 | non-missing y on or before: 25
['as_of_date', 'date', 'x', 'y']
```

The revision noise is synthetic (`create_vintage_data` adds seeded noise to the value column), so the vintage is a teaching construction, not a real data-revision history.

## The workflows

`fit_forecast(frame, horizon, date_column, outcome, split="temporal")` sorts by date, fits a `linear_reg` on every row except the last `horizon`, and returns the fit, formula and row counts; `recipe_tune(frame, outcome, grid, folds=3, prep="train")` fits one `linear_reg(**config)` per grid entry on the training slice and scores each on the held-out rows. Refusals raise `ValueError` before any fit.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_skills_ai

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date")
frame = alg[["date", "brent_cracking_nw_europe", "brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].reset_index(drop=True)

out = py_skills_ai.run_workflow("fit_forecast", frame=frame, horizon=6, date_column="date", outcome="brent_cracking_nw_europe")
print("formula:", out["formula"])
print("train rows:", out["train_rows"], "| held-out rows:", out["holdout_rows"])
holdout = frame.iloc[-6:]
pred = out["fit"].predict(holdout)[".pred"].to_numpy()
print("held-out rmse:", round(float(((holdout["brent_cracking_nw_europe"].to_numpy() - pred) ** 2).mean() ** 0.5), 3))

tuned = py_skills_ai.run_workflow(
    "recipe_tune", frame=frame.drop(columns="date"), outcome="brent_cracking_nw_europe",
    grid=[{"penalty": 0.0}, {"penalty": 0.1}, {"penalty": 1.0}], folds=3)
print(tuned["scores"].round(4).to_string(index=False))
print("best config:", tuned["best"], "| train rows:", tuned["train_rows"])

for label, kwargs in {
    "random split on dated data": dict(frame=frame, horizon=6, date_column="date", outcome="brent_cracking_nw_europe", split="random"),
    "horizon above 12": dict(frame=frame, horizon=24, date_column="date", outcome="brent_cracking_nw_europe"),
}.items():
    try:
        py_skills_ai.run_workflow("fit_forecast", **kwargs)
    except ValueError as exc:
        print(f"refused ({label}):", exc)
try:
    py_skills_ai.run_workflow("recipe_tune", frame=frame.drop(columns="date"), outcome="brent_cracking_nw_europe", grid=[{"penalty": 0.1}], prep="full")
except ValueError as exc:
    print("refused (prep on the full frame):", exc)
try:
    py_skills_ai.run_workflow("recipe_tune", frame=frame.drop(columns="date"), outcome="brent_cracking_nw_europe", grid=[{"depth": 3}])
except ValueError as exc:
    print("refused (unknown grid key):", exc)
```

```text
formula: brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe
train rows: 186 | held-out rows: 6
held-out rmse: 0.594
 config   rmse  n_assess
      0 0.8368        64
      1 0.8368        64
      2 0.8369        64
best config: {'penalty': 0.0} | train rows: 128
refused (random split on dated data): a random fold on a dated series uses the future as if it were the past
refused (horizon above 12): horizon must be an integer from 1 to 12
refused (prep on the full frame): prep on the full frame, including the assessment rows, is refused
refused (unknown grid key): grid keys ['depth'] are not linear_reg arguments; use ['intercept', 'mixture', 'penalty']
```

Read these as guard-rail demonstrations, not as tuning advice. `recipe_tune` scores on one trailing slice (`len(frame) // folds` rows), not on repeated folds, and `penalty` values here are on a model whose predictors are unscaled, so the penalties are not comparable across predictors.

## The skills

`load_skill(name)` returns the file's frontmatter and body. The body is the rule; the failure modes name the code path that breaks it.

```python
import py_skills_ai

for name in ("story_safety", "mcp_host_usage"):
    skill = py_skills_ai.load_skill(name)
    print("---", name)
    print(skill["frontmatter"])
    print(skill["body"][:420].rstrip(), "...")
try:
    py_skills_ai.load_skill("nope")
except ValueError as exc:
    print("ValueError:", exc)
```

```text
--- story_safety
name: story_safety
description: Headline the held-out split, and compute relationships before exporting them.
# Story safety

Use this when a `py_story.ModelStory` is about to be shown to someone who will read the first number as the result.

1. Construct `py_story.ModelStory` on a fitted model.
2. Call `py_story.ModelStory.generate_executive_summary`. The default `split` is `"test"`. `"train"` headlines the in-sample fit. `"all"` does not pool the splits: the narrator quotes the first matching row, which is the train row on ...
--- mcp_host_usage
name: mcp_host_usage
description: Allow a catalog call that names a tool and a limit from 1 to 500.
# MCP host usage

A host calls catalog tools and reader tools with plain JSON. `host_guard` allows the call when `tool` is a non-empty string and `limit` is an integer from 1 to 500.

Refuse a callable, including a live function, a secret key, and any Ask Omega token. The guard does not look up a model id. Neither the allowed call nor the refused call fits a model. ...
ValueError: unknown skill nope. Use vintage_pit_safety, mcp_host_usage, backtest_pit, story_safety, interpret_shap_guard.
```

## The evals

```python
import py_skills_ai

result = py_skills_ai.run_evals()
print({k: (v if not isinstance(v, list) else f"list of {len(v)}") for k, v in result.items()})
```

```text
{'passed': 20, 'failed': 0, 'cases': 'list of 20'}
```

The same cases run from the command line, and the process exits 0 only when every case passes:

```python
import subprocess
import sys

done = subprocess.run([sys.executable, "-m", "py_skills_ai.evals"], capture_output=True, text=True)
print("exit code:", done.returncode)
print(done.stdout.strip())
```

```text
exit code: 0
20 passed, 0 failed
```

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| `load_skills(...)` | `load_skill(name)`, singular; an unknown name raises `ValueError` listing the five |
| Treating a hook allow as proof the data is clean | Hooks check the event you describe, not your data; `pit_leak` cannot see a leak you did not report |
| Mixing naive and tz-aware timestamps in a PIT event | Refused with an explicit message |
| Expecting a hook to need a model or network | None is used; the decision comes from the event dict |
| `fit_forecast` with `horizon` above 12 | `ValueError` ("horizon must be an integer from 1 to 12") before any fit |
| Reading `blank_after_as_of` as real revision history | Revision noise is seeded and synthetic |

## Dashboard

None. `py_skills_ai` has no route in the React dashboard backend and no page; the skills are for agent hosts (and the MCP server's host-guard rule is mirrored by `mcp_host_usage`). No screenshot applies.

## When to use it

| Pros | Cons |
|---|---|
| Cheap, deterministic checks that run before a fit | Narrow: three hooks, two workflows, five skills |
| Rules and their backing code live together and are eval-tested | The workflows are intentionally small (linear model, one trailing slice) |
| No network, no credentials | Hooks trust the event you build; they do not inspect data |

## Related chapters

Chapter 188 (the standalone skills repository), Chapter 185 (using the skills), Chapter 187 (how the skills are built and verified), Chapter 57 (point-in-time policies), Chapter 91 (in-repo skills files).
