# Iterative Workflow / Formula Search

`iterative_search` runs a WorkflowSet for several rounds. `IterationState` keeps the best formula, the shortlist, and the metric history, and the search stops when that metric stops moving.

## When to use

| Goal | Tool |
|------|------|
| Tune hyperparameters of one workflow | `tune_grid` / `tune_bayes` / racing |
| Compare many fixed workflows once | `WorkflowSet.fit_resamples` |
| Multi-round formula × model search with resume | **`iterative_search`** |

## Library API

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import iterative_search
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(2026)
train = pd.DataFrame({"x1": rng.normal(size=40), "x2": rng.normal(size=40)})
train["y"] = 1.5 * train["x1"] - 0.4 * train["x2"] + rng.normal(scale=0.2, size=40)
result = iterative_search(
    train,
    formulas=["y ~ x1", "y ~ x1 + x2"],
    models=[linear_reg().set_engine("sklearn").set_mode("regression")],
    resamples=vfold_cv(train, v=3),
    metrics=metric_set(rmse),
    primary_metric="rmse",
    minimize=True,
    max_rounds=1,
    top_n=5,
    candidate_policy="shortlist_expand",  # or "pool_only"
    max_new_formulas=8,
)

print(result.convergence_reason)
print(result.best_wflow_id, result.shortlist_ids)
print(result.state.best_metric_history)
```

### Candidate policies

- **`shortlist_expand` (default):** unused pool formulas plus one-term add/drop expansions from the best formula so far.
- **`pool_only`:** only formulas still unused from the explicit pool.
- **`candidate_fn(state, round) -> WorkflowSet | list | None`:** custom builder; return `None` to stop.

### Resume

Pass the same `state_path=` on the next call. Already-tried formulas are skipped via `IterationState.filter_new_formulas`.

### Empty-success

If every round fails or returns empty metrics, `iterative_search` raises `RuntimeError` (no silent empty success).

## Dashboard

There is no Formula search panel. `react-dashboard/backend` does not mount `/api/iteration` or `/api/formula-search`. Run `iterative_search` from Python, or `run_formula_search` from an MCP host. Pass `state_path=` when you want the next call to resume from the JSON file.

## See also

- Textbook [Chapter 22, Iterative Search](../chapters/14-iterative-search.md) (tuning methods and the formula search section)
- [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md)
- [COMPLETE_TUNING_REFERENCE.md](./COMPLETE_TUNING_REFERENCE.md)
