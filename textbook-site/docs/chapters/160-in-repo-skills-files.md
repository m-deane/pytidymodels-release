# Chapter 91: In-Repo Skills Files and `py_skills_ai`

A skill is a short Markdown file with a name, a one-line description and instructions. A host loads it so the model starts a task knowing the rules. `py_skills_ai` ships five of them inside the library, with the code that backs each rule. This chapter covers the skills files and how to list, load and check them. Chapter 92 covers the workflows and hooks, and Chapter 93 the evals.

## Scope: what is in this repository

`py_skills_ai` is part of py-tidymodels. It is not the standalone repository `m-deane/pytidymodels-skills-standalone`, which holds 28 skills and its own checking scripts (Chapters 188, 185 and 187 describe that repository). That repository is not attached to this checkout. I did not read it for this chapter. Everything below describes only what is in `py_skills_ai/`, and what Chapter 188 reports about the other repository is cited from that chapter, not re-verified.

## Learning Objectives

- List the seeded skills, workflows, hooks and eval cases with `list_items()`
- Load a skill with `load_skill(name)` and read its frontmatter and body
- Say what an unknown name does
- Read a `SKILL.md` as data and check its code references against the installed library
- State what the package does not do: it starts no network client and calls no model

## The five skills

The loader is `load_skill`, singular. There is no `load_skills`; `hasattr(py_skills_ai, "load_skills")` is `False` (checked in this session).

`py_skills_ai.list_items()` returns every item as a dict with `kind`, `name` and `path`.

```python
from collections import Counter

import py_skills_ai

items = py_skills_ai.list_items()
print(Counter(i["kind"] for i in items))
for item in items:
    if item["kind"] != "eval":
        print(f'{item["kind"]:9s} {item["name"]:22s} {item["path"]}')
```

```text
Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})
skill     vintage_pit_safety     skills/vintage_pit_safety/SKILL.md
skill     mcp_host_usage         skills/mcp_host_usage/SKILL.md
skill     backtest_pit           skills/backtest_pit/SKILL.md
skill     story_safety           skills/story_safety/SKILL.md
skill     interpret_shap_guard   skills/interpret_shap_guard/SKILL.md
workflow  fit_forecast           workflows/fit_forecast.py
workflow  recipe_tune            workflows/recipe_tune.py
hook      pit_leak               hooks/pit_leak.py
hook      host_guard             hooks/host_guard.py
hook      prep_leak              hooks/prep_leak.py
```

The skills live at `py_skills_ai/skills/<name>/SKILL.md`. They ship in the wheel because `pyproject.toml` lists `skills/*/SKILL.md` as package data for `py_skills_ai`.

```mermaid
flowchart TD
    P["py_skills_ai"] --> S["skills/: markdown guidance"]
    P --> W["workflows/: fit_forecast, recipe_tune"]
    P --> H["hooks/: pit_leak, host_guard, prep_leak"]
    P --> E["evals/: committed cases"]
    L["list_items()"] -.-> P
    S --- LS["load_skill(name)"]
    W --- RW["run_workflow(name)"]
    H --- RH["run_hook(name, event)"]
    E --- RE["run_evals()"]
```

## Load one

`load_skill(name)` returns `name`, `frontmatter` and `body`. It splits on the first two `---` markers, so a file without frontmatter raises `ValueError`.

```python
import py_skills_ai

skill = py_skills_ai.load_skill("backtest_pit")
print(sorted(skill))
print(skill["frontmatter"])
print("---")
print(skill["body"])
```

```text
['body', 'frontmatter', 'name']
name: backtest_pit
description: Score a vintage backtest on revisions published by the forecast date.
---
# Backtest point-in-time

Use this when a later release must not enter the test predictors.

1. Build the vintage with `py_backtest.create_vintage_data` on an in-memory frame, or start from a frame that already has `as_of_date`.
2. Build folds with `py_backtest.VintageCV`. Leave `future_predictors` at `"unavailable"`, so a test key with no revision by the vintage date is blank. `"first_release"` fills those keys with a value published after the forecast date and warns. `"persistence"` carries the last training value forward and needs `outcome_col`.
3. Pass `outcome_col`. Put calendar columns that are known ahead in `known_in_advance`. The date column and the as-of column are rejected. The outcome is rejected when `outcome_col` names it. `py_backtest.VintageCV` raises `ValueError` for those names, and it raises `ValueError` when several rows share an observation date and a vintage and `group_col` is missing.

Failure modes:

- `"first_release"` looks filled in. It is not point-in-time.
- Omitting `outcome_col` lets an outcome name through `known_in_advance`, because the constructor cannot tell it from a predictor.
- A panel with no `group_col` would collapse to one row per date. The constructor raises before a fit.
```

Every skill follows one shape: a title, a "Use this when" sentence, numbered steps that name real calls, and a "Failure modes" list. Compare that with the template the standalone repository uses (When to use, Requires, Workflow, Example, Gotchas): the in-repo files are much shorter and have no runnable example section.

## What each skill is for

```python
import py_skills_ai

for name in ["vintage_pit_safety", "mcp_host_usage", "backtest_pit", "story_safety", "interpret_shap_guard"]:
    skill = py_skills_ai.load_skill(name)
    description = [ln for ln in skill["frontmatter"].splitlines() if ln.startswith("description:")][0]
    lines = skill["body"].count("\n") + 1
    print(f"{name} ({lines} body lines)\n  {description.removeprefix('description: ')}")
```

```text
vintage_pit_safety (10 body lines)
  Blank later vintage columns, then refuse a revision dated after the as-of date.
mcp_host_usage (5 body lines)
  Allow a catalog call that names a tool and a limit from 1 to 500.
backtest_pit (13 body lines)
  Score a vintage backtest on revisions published by the forecast date.
story_safety (12 body lines)
  Headline the held-out split, and compute relationships before exporting them.
interpret_shap_guard (12 body lines)
  Stop SHAP on a raw-path time-series fit and on a PyMC fit.
```

| Skill | Guard behind it | Library call it protects |
|-------|-----------------|--------------------------|
| `vintage_pit_safety` | `pit_leak` hook, `blank_after_as_of` | `py_backtest.create_vintage_data` |
| `mcp_host_usage` | `host_guard` hook | MCP catalogue and reader tools |
| `backtest_pit` | `pit_leak` also refuses a `known_in_advance` name that is the outcome, date, as-of or group column (read from `check`; the skill file does not name the hook) | `py_backtest.VintageCV` |
| `story_safety` | no hook | `py_story.ModelStory` |
| `interpret_shap_guard` | no hook | `ModelFit.explain`, `ModelFit.explain_plot` |

Three of the five skills describe a failure the code raises on its own (`RuntimeError`, `NotImplementedError`, `ValueError`). They tell a host what to expect before it makes the call.

## Unknown names fail with the list

```python
import py_skills_ai

try:
    py_skills_ai.load_skill("not_a_skill")
except ValueError as error:
    print(type(error).__name__ + ":", error)
```

```text
ValueError: unknown skill not_a_skill. Use vintage_pit_safety, mcp_host_usage, backtest_pit, story_safety, interpret_shap_guard.
```

## Check a skill against the library

A skill that names a function that does not exist is worse than no skill. The standalone repository runs an API-surface checker for this. `py_skills_ai` ships nothing like it, so this block is a small check of my own: pull every backticked `py_*` dotted name out of each body and resolve it with `importlib` and `getattr`.

```python
import importlib
import re

import py_skills_ai


def resolves(dotted):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:
            continue
        try:
            for part in parts[i:]:
                obj = getattr(obj, part)
            return True
        except AttributeError:
            return False
    return False


for name in ["vintage_pit_safety", "mcp_host_usage", "backtest_pit", "story_safety", "interpret_shap_guard"]:
    body = py_skills_ai.load_skill(name)["body"]
    refs = sorted(set(re.findall(r"`(py_[a-z_]+(?:\.[A-Za-z_]+)+)`", body)))
    bad = [r for r in refs if not resolves(r)]
    print(f"{name}: {len(refs)} dotted names, unresolved: {bad}")
```

```text
vintage_pit_safety: 1 dotted names, unresolved: []
mcp_host_usage: 0 dotted names, unresolved: []
backtest_pit: 2 dotted names, unresolved: []
story_safety: 4 dotted names, unresolved: []
interpret_shap_guard: 3 dotted names, unresolved: []
```

This only checks that names exist. It does not check argument names or behaviour. For example, the `backtest_pit` skill says `VintageCV` takes `group_col`; I confirmed with `inspect.signature` that `VintageCV.__init__` has both `group_col` and a keyword-only `group_by`, so the statement holds. A claim such as "the constructor raises when several rows share a date and a vintage" needs a test, and Chapter 93 shows the eval cases that cover some of these.

## Through MCP

`list_skills` is the MCP tool for the same catalogue (Chapter 87 calls it). With `name=` it returns the skill text. It does not run workflows or hooks, so a host cannot use it to bypass a guard.

## Adding a skill

I did not add one, so the steps below come from reading `py_skills_ai/__init__.py` and are unconfirmed by a run. `list_items()` and `load_skill()` both read a hard-coded tuple, `_SKILLS`, and `list_items()` repeats the skill entries by hand. A new skill needs a directory with a `SKILL.md` that starts with `---` frontmatter, an entry in `_SKILLS`, and an entry in `list_items()`. Dropping a file into `skills/` alone will not make it loadable. `pyproject.toml` already globs `skills/*/SKILL.md` for packaging.

## Dashboard

None. The dashboard does not load these skills. A search of the dashboard backend and frontend for `py_skills_ai` finds no import. There is no capture for this chapter.

## When to use it, pros and cons

| Use the in-repo skills when | Use the standalone repository when |
|-----------------------------|------------------------------------|
| You want five short rules and their guards inside the installed package, with no extra checkout | You want a broad skill set for Claude Code across the whole stack (28 skills per Chapter 188) |
| You need something that works offline and ships in the wheel | You want per-skill examples and an API-surface checker |

Pros: tiny, versioned with the library, loadable from Python. Cons: five skills cover five leakage and safety topics, so they are no tutorial on the library; the catalogue is a hard-coded tuple; nothing checks the skills against the library except your own script like the one above.

## Exercises

1. Run the resolver block on a skill you write. Break one name on purpose and confirm it is reported.
2. Add a skill to a scratch copy of the package and find every place you must edit before `list_items()` and `load_skill()` agree.
3. Read `story_safety` and write the three lines of Python that would trigger its `RuntimeError`.
