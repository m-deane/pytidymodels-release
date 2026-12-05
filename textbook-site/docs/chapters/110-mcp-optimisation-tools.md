# Chapter 128: Optimisation tools on the MCP server

The MCP server exposes two optimisation tools: `optimize_inputs` and `list_optimize_engines`. Both live in `py_mcp/tools/optimize.py`. They call the library. They do not refit the stored model. `list_optimize_engines` only reads the registry. `optimize_inputs` searches a model id that `build_and_fit_workflow` already registered.

A JSON object is the whole interface. Callables are rejected. One baseline row stays on `optimize_inputs`. A `new_data` list, or `horizon` greater than 1, switches the call to `optimize_path`.

## Learning Objectives

- List the solver names the tool will accept, including which ones need the `[optimize]` extra
- Read the caps on `max_evals`, `n_starts` and `horizon`
- Write a decision-variable object the tool can parse

## The registry tool

```python
from py_mcp.tools.optimize import (
    list_optimize_engines, _METHODS, _OBJECTIVES, _MAX_EVALS, _MAX_STARTS, _MAX_HORIZON,
)

print("methods", _METHODS)
print("objectives", _OBJECTIVES)
print("caps", _MAX_EVALS, _MAX_STARTS, _MAX_HORIZON)
print(list_optimize_engines().split("```json")[0].rstrip())
```

```text
methods ('auto', 'differential_evolution', 'linprog', 'milp', 'slsqp', 'trust_constr', 'optuna', 'cma', 'tree_milp')
objectives ('maximize', 'minimize', 'target', 'quantile', 'cvar')
caps 400 32 10000
## Optimize engines

| engine | kind | applies_to | extra | available |
| --- | --- | --- | --- | --- |
| auto | dispatch | any |  | True |
| differential_evolution | search | any |  | True |
| linprog | exact | linear |  | True |
| milp | exact | linear_integer |  | True |
| slsqp | local | smooth |  | True |
| trust_constr | local | smooth |  | True |
| tree_milp | exact | piecewise_constant |  | True |
| optuna | search | any | optimize | True |
| cma | search | any | optimize | True |
```

`max_evals` has to sit between 1 and 400. `n_starts` sits between 1 and 32. `horizon` sits at or below 10,000. Those caps are tighter than the Python functions, which take any integer at least 1. The tool is the one a host will call with a model id, so the budget is bounded before a path of copies is built.

`objective` accepts `maximize`, `minimize`, `target`, `quantile` and `cvar`. The last two need a path (`new_data`, or `horizon` greater than 1). `scorer` is `predict` or `forecast`. `reduce` is `sum`, `mean` or `last`.

## What the JSON looks like

Continuous bounds are `{"low": 0, "high": 5}`. Integer bounds add `"type": "integer"`. Categorical levels are `{"type": "categorical", "levels": ["a", "b"]}`. A constraint is a list of `{"coef": {...}, "lb": ..., "ub": ...}` objects, or a ramp or cumulative object of the kind Chapter 112 and Chapter 121 use. A Python callable has no JSON form, so the tool rejects it.

`method` accepts the nine names in `_METHODS`. `optuna` and `cma` still need the extra installed in the server's environment. `slsqp`, `trust_constr`, `optuna`, `cma` and `tree_milp` stay scalar: a path request with one of those names fails the same way Chapter 115 showed for `slsqp`.

The dashboard's Optimise panel posts bounds to `POST /api/optimize`. That route is the same search with a different front door. The tool's `model_id` is whatever `build_and_fit_workflow` returned.

![Three steps: fit the workflow, keep the model id, then search. A horizon request on that last step calls optimize_path.](../images/ch110_mcp_tools.png)

Figure: the tool never fits. It searches the model id the host already registered.

## Summary

- `list_optimize_engines` prints the registry and does not search.
- `optimize_inputs` searches a registered fit. `horizon > 1` or a `new_data` list calls `optimize_path`.
- The tool caps evaluations at 400, starts at 32 and the horizon at 10,000.
- Constraints are JSON objects. A callable constraint is refused.

## Exercises

1. Call `list_optimize_engines()` and find the rows whose `extra` is `optimize`. Are they `available` in your process?
2. Which objective names require a path, and which `scorer` values does the tool forward?
3. Write the JSON for an integer lever `cargoes` from 2 to 8 and a categorical `unit_mode` of two levels. Which keys does each object need?
