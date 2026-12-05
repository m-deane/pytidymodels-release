# Chapter 146: Stories, the dashboard, and the MCP tools

`ModelStory.analyze_importance(method="permutation")` calls `sensitivity(..., method="pfi", caveats=False)`. The numbers match a direct PFI on the same rows. `BlendedStack` and `SimpleEnsemble` have no `sensitivity` method. Score the members before you blend them (Chapter 141), or score the blend only if you have wrapped it in a fit that implements `predict`.

The React What-If route and the MCP server each expose a subset of the 11 methods. The lists below are read from those files, so a rename shows up the next time you run the cell.

## Learning Objectives

- Show that a story's permutation column equals `fit.sensitivity(..., method="pfi", caveats=False)`
- See that `BlendedStack` and `SimpleEnsemble` do not define `sensitivity`
- Read the method allowlist on `POST /api/whatif/sensitivity` and the five MCP tool names

## The story is a PFI call

Sixty months, the same generator as Chapter 144, fit on the first 40 and scored on the last 20. The story is built on those 20 rows. `caveats=False` is why Chapter 143's keys are absent on this path: the narrator has its own wording.

![WorkflowFit, then sensitivity with caveats off, then ModelStory method permutation. The story does not compute a second importance.](../images/ch116_story_calls_pfi.png)

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_stacks import BlendedStack, SimpleEnsemble
from py_story import ModelStory
from py_workflows import workflow

rng = np.random.default_rng(1)
n = 60
x1 = rng.normal(size=n) * 5 + 50
x2 = rng.normal(size=n) * 5 + 50
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x1": x1,
    "x2": x2,
    "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
})
train, test = base.iloc[:40], base.iloc[40:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
story = ModelStory(fit, test, "y")
table = story.analyze_importance(method="permutation")
direct = fit.sensitivity(test, method="pfi", caveats=False)
print(table[["feature", "permutation_importance", "permutation_std", "rank"]].round(4).to_string(index=False))
print("caveats" in direct.metadata)
left = table.sort_values("feature")["permutation_importance"].to_numpy()
right = direct.scores.sort_values("feature")["importance"].to_numpy()
print("same numbers", bool(np.allclose(left, right)))
print("stack has sensitivity", hasattr(BlendedStack, "sensitivity"), hasattr(SimpleEnsemble, "sensitivity"))
```

```text
feature  permutation_importance  permutation_std  rank
     x1                  2.0900           0.4101     1
     x2                  0.0077           0.0032     2
False
same numbers True
stack has sensitivity False False
```

`x1` is 2.09 in both tables. `permutation_std` is the PFI `importance_std` under another name (0.410 on `x1`). `analyze_relationships(method="pdp")`, `"ice"` and `"ale"` go through `sensitivity` the same way, again with `caveats=False`, and they centre the curves. Quote the caveat list from a direct `fit.sensitivity` call when the audience needs it. The stack classes do not grow a `sensitivity` method by being fit: there is no method on the class.

## What the dashboard will run

`POST /api/whatif/sensitivity` keeps a one-column `sweep` and forwards five library methods: `pfi`, `pdp`, `oat`, `tornado`, `elasticity`. `groups` is refused unless the method is `pfi`. ICE, ALE, Morris, the 2-D surfaces and `h_statistic` stay on the Python API. The cell reads the set out of the route so the chapter cannot drift from the file.

```python
import pathlib
import re

route = pathlib.Path("react-dashboard/backend/api/routes/whatif.py").read_text()
found = re.search(r"_LIBRARY_METHODS = (\{[^}]+\})", route)
print(found.group(1))
print("groups only for pfi", "groups is only supported when method is 'pfi'" in route)
```

```text
{"pfi", "pdp", "oat", "tornado", "elasticity"}
groups only for pfi True
```

A request with `method="morris"` gets a 400 from that route, with the five names plus `sweep` in the detail. Run Morris from `fit.sensitivity` (Chapter 138), which needs the `sensitivity` extra (SALib).

## What the MCP tools will run

```mermaid
flowchart LR
    A["sensitivity_run: any of the 11 methods"]
    B["sensitivity_importance: pfi, morris"]
    C["sensitivity_curves: pdp, ice, ale, oat"]
    D["sensitivity_scenario: oat, tornado, elasticity"]
    E["importance_stability: refits each split"]
    F["SUPPORTED_METHODS"] --> A
    F --> B
    F --> C
    F --> D
```

`py_mcp/tools/sensitivity.py` registers five tools: `sensitivity_run`, `sensitivity_importance`, `sensitivity_curves`, `sensitivity_scenario` and `importance_stability`. The importance tool accepts `pfi` and `morris`. The curve tool accepts `pdp`, `ice`, `ale` and `oat`. The scenario tool accepts `oat`, `tornado` and `elasticity`. `sensitivity_run` checks the name against `SUPPORTED_METHODS`, so `pdp_2d`, `ale_2d` and `h_statistic` pass that check. The error hint for an unknown name is built from the same `sorted(SUPPORTED_METHODS)`, so it names all 11 methods, including those three.

```python
import pathlib
import re

text = pathlib.Path("py_mcp/tools/sensitivity.py").read_text()
for name in ("_GLOBAL_IMPORTANCE_METHODS", "_CURVE_METHODS", "_SCENARIO_METHODS"):
    found = re.search(name + r" = (\{[^}]+\})", text)
    print(name, found.group(1))
tools = re.findall(
    r"^def (sensitivity_run|sensitivity_importance|sensitivity_curves|sensitivity_scenario|importance_stability)\(",
    text,
    re.M,
)
print(tools)
print("hint built from SUPPORTED_METHODS", '"Pick one of: " + ", ".join(sorted(SUPPORTED_METHODS))' in text)
```

```text
_GLOBAL_IMPORTANCE_METHODS {"pfi", "morris"}
_CURVE_METHODS {"pdp", "ice", "ale", "oat"}
_SCENARIO_METHODS {"oat", "tornado", "elasticity"}
['sensitivity_run', 'sensitivity_importance', 'sensitivity_curves', 'sensitivity_scenario', 'importance_stability']
hint built from SUPPORTED_METHODS True
```

`importance_stability` is the MCP name for `importance_over_resamples` (Chapter 140). It refits each split. It does not call `BacktestResults.sensitivity`.

## Summary

- On the last 20 months, story permutation importance and direct PFI both give `x1` 2.090 and `x2` 0.008. `caveats` is absent because the story passes `caveats=False`.
- `BlendedStack` and `SimpleEnsemble` have no `sensitivity` method.
- The What-If route allows `pfi`, `pdp`, `oat`, `tornado` and `elasticity`, plus its own `sweep`. The MCP server adds Morris, ICE and ALE through the other tools, and its unknown-method hint names every method in `SUPPORTED_METHODS`.

## Exercises

1. Call `story.analyze_relationships(features=["x1"], method="ale", return_df=True)` on the fit above. Which column holds the centred effect?
2. Add `method="ice"` to `_LIBRARY_METHODS` in your head only. What status code does the route return today for `method="ice"`?
3. `sensitivity_scenario` and `sensitivity_curves` both list `oat`. Which tool's docstring tells you to use it for a shock grid?
