# Hierarchical Reconciliation

This guide covers hierarchical time series reconciliation with py-reconcile, which enforces coherent forecasts across aggregation levels.

The worked example of a grouped hierarchy is in [Hierarchical reconciliation](../../chapters/23-hierarchical-reconciliation.md). `HierarchySpec.from_groups(data, levels=[...])` takes `levels=`, a list of column names from the top of the tree down to the leaves.

## Overview

When forecasts are produced at several aggregation levels (total, region, store), the store forecasts may not add up to the region, and the regions may not add up to the total. Reconciliation adjusts the base forecasts so that children sum to parents.

Method names accepted by `reconcile`:

1. **`bottom_up`**: sum the bottom-level forecasts upward
2. **`top_down`**: distribute the top-level forecast using historical proportions
3. **`ols`** or **`min_trace`**: MinTrace with an identity error covariance (ordinary least squares)
4. **`wls`**: MinTrace with diagonal residual variances. Pass `residuals=`.
5. **`optimal_combination`**: the optimal-combination method object (`OptimalCombination`, an alias of MinTrace OLS)
6. **`mint_cov`** and **`mint_shrink`**: MinTrace variants that also need `residuals=`

`reconcile(base_forecasts, hierarchy, method, residuals=None)` takes the base-forecast frame as the first argument. The column names must be `hierarchy.names`.

## Quick Start

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame(
    {
        "region": ["East", "East", "West"] * 4,
        "store": ["S1", "S2", "S3"] * 4,
    }
)
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base_forecasts = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base_forecasts[name] = base_forecasts[name] + 0.4

reconciled = reconcile(base_forecasts, hierarchy, "ols")
print(hierarchy.names)
print(reconciled.coherence_check())
print(reconciled.method)
```

!!! note

    `ReconciliationResults.coherence_check()` is `True` when the reconciled columns satisfy the summing matrix. `collect_metrics(truth=...)` scores each series against a truth frame with the same columns. `truth` is required.

```python
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame(
    {
        "region": ["East", "East", "West"] * 4,
        "store": ["S1", "S2", "S3"] * 4,
    }
)
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.4
truth = pd.DataFrame({name: np.linspace(1.1, 1.9, 4) for name in hierarchy.names})
methods = ["bottom_up", "ols", "optimal_combination"]
rmse_vals = []
for method in methods:
    result = reconcile(base, hierarchy, method)
    metrics = result.collect_metrics(truth=truth)
    rmse_vals.append(float(metrics.loc[metrics["metric"] == "_rmse", "value"].mean()))
fig = go.Figure(go.Bar(x=methods, y=rmse_vals, name="RMSE by method"))
fig.update_layout(title="Reconciliation method comparison", yaxis_title="RMSE")
print(type(fig).__name__, [round(v, 4) for v in rmse_vals])
```

## Defining Hierarchies

### From Group Columns

`levels` lists the grouping columns from the highest level under the total down to the bottom series. The bottom series are named by joining the level values with `/`.

```python
import pandas as pd
from py_reconcile import HierarchySpec

panel = pd.DataFrame(
    {
        "country": ["US", "US", "US"],
        "region": ["East", "East", "West"],
        "store": ["S1", "S2", "S3"],
        "sales": [100, 200, 150],
    }
)
two_level = HierarchySpec.from_groups(panel, levels=["region", "store"])
three_level = HierarchySpec.from_groups(panel, levels=["country", "region", "store"])
print(two_level.names)
print(three_level.names)
```

### From a Summing Matrix

`HierarchySpec.from_matrix` builds a custom tree. The last `n_bottom` rows of `S` must be the identity: upper levels first, bottom series last. The constructor does not take `summing_matrix=`.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec

S = np.array(
    [
        [1, 1, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ],
    dtype=float,
)
hierarchy = HierarchySpec.from_matrix(
    S,
    names=["Total", "A", "B", "C"],
    bottom_names=["A", "B", "C"],
    levels=["total", "series"],
)
forecasts = pd.DataFrame({"Total": [6.0], "A": [1.0], "B": [2.0], "C": [3.0]})
print(hierarchy.n_total, hierarchy.n_bottom, hierarchy.coherence_check(forecasts))
```

## Reconciliation Methods

Each call below starts from the same incoherent base forecasts. `coherence_check()` reports whether the result adds up.

### Bottom-Up

Bottom-up keeps the leaf forecasts and rebuilds every aggregate as their sum.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.array([1.0, 1.2, 1.1, 1.4]) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.5
result = reconcile(base, hierarchy, "bottom_up")
print(result.coherence_check(), result.forecasts["Total"].tolist())
```

**Pros**: Simple, preserves the bottom-level numbers
**Cons**: Ignores forecasts that were made directly at the aggregate levels

### Top-Down

Top-down keeps the top forecast and splits it down the tree.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.array([4.0, 4.2, 4.1, 4.4]) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] * 0.2
result = reconcile(base, hierarchy, "top_down")
print(result.coherence_check(), float(result.forecasts["Total"].sum()))
```

**Pros**: Uses the aggregate forecast
**Cons**: Replaces the bottom-level forecasts

### MinTrace (OLS)

`method="ols"` (also `"min_trace"`) minimises the trace of the forecast-error covariance under an identity weight matrix. No residual frame is required.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.4
result = reconcile(base, hierarchy, "ols")
print(result.method, result.coherence_check())
```

**Pros**: Uses every level's forecast
**Cons**: Treats every series as having the same error variance

### MinTrace (WLS)

`method="wls"` scales by the residual variance of each series. `residuals` must contain every name in `hierarchy.names`.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.4
residuals = pd.DataFrame(
    {name: np.linspace(0.1, 0.4, 8) * (1 + i) for i, name in enumerate(hierarchy.names)}
)
result = reconcile(base, hierarchy, "wls", residuals=residuals)
print(result.coherence_check())
```

**Pros**: Down-weights noisier series
**Cons**: Needs a residual history aligned to every series in the tree

### Optimal Combination

`method="optimal_combination"` runs `OptimalCombination`, which is the OLS MinTrace combination under another name.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.4
result = reconcile(base, hierarchy, "optimal_combination")
print(result.method, result.coherence_check())
```

## Integration with Workflows

### NestedWorkflowFit

`NestedWorkflowFit.reconcile(hierarchy, method, new_data=None, residuals=None)` builds the base-forecast frame from per-group predictions. Bottom-level names from `from_groups` look like `East/S1`. The fit's `group_col` values must match either that full name or the last path segment (`S1`). Pass `new_data` so the reconciliation is out of sample. With `new_data=None` the method warns and uses in-sample predictions.

A linear specification is enough to show the call. Set `min_group_size` at or below the shortest series so a small panel is not skipped.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_reconcile import HierarchySpec
from py_workflows import workflow

rng = np.random.default_rng(0)
rows = []
for store, region, bias in (("S1", "East", 1.0), ("S2", "East", 1.4), ("S3", "West", 0.6)):
    x1 = rng.normal(size=12)
    y = bias + 0.7 * x1 + rng.normal(scale=0.15, size=12)
    for i in range(12):
        rows.append({"region": region, "store": store, "x1": float(x1[i]), "y": float(y[i])})
data = pd.DataFrame(rows)
wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
nested_fit = wf.fit_nested(data, group_col="store", min_group_size=8)
hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])
reconciled = nested_fit.reconcile(hierarchy=hierarchy, method="ols", new_data=data)
print(reconciled.coherence_check(), list(reconciled.forecasts.columns))
```

### Comparing Methods

`collect_metrics` returns one row per level, series, and metric. The default metric callables are named `_rmse` and `_mae`.

```python
import numpy as np
import pandas as pd
from py_reconcile import HierarchySpec, reconcile

panel = pd.DataFrame({"region": ["East", "East", "West"], "store": ["S1", "S2", "S3"]})
hierarchy = HierarchySpec.from_groups(panel, levels=["region", "store"])
base = pd.DataFrame({name: np.linspace(1.0, 2.0, 4) for name in hierarchy.names})
for name in hierarchy.bottom_names:
    base[name] = base[name] + 0.4
truth = pd.DataFrame({name: np.linspace(1.05, 1.9, 4) for name in hierarchy.names})
residuals = pd.DataFrame({name: np.linspace(-0.2, 0.2, 6) for name in hierarchy.names})
methods = ["bottom_up", "top_down", "ols", "wls", "optimal_combination"]
rows = []
for method in methods:
    kwargs = {"residuals": residuals} if method == "wls" else {}
    result = reconcile(base, hierarchy, method, **kwargs)
    metrics = result.collect_metrics(truth=truth)
    rows.append(
        {
            "method": method,
            "coherent": result.coherence_check(),
            "rmse": float(metrics.loc[metrics["metric"] == "_rmse", "value"].mean()),
        }
    )
comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
```

## When to Use

**Use reconciliation when:**

* Forecasts are needed at more than one aggregation level
* Those levels must add up (budgeting, reporting)
* Bottom-level data is noisy but the aggregate forecast is steadier
* A coherent set of numbers is a requirement, not a nice-to-have

**Method selection:**

* **bottom_up**: the leaf forecasts are the ones you trust
* **top_down**: the top forecast is the one you trust
* **ols** / **min_trace**: a general combination of every level
* **wls**: residual scale differs a lot across levels, and you have residuals
* **optimal_combination**: the same OLS combination through the optimal-combination alias
* **mint_cov** / **mint_shrink**: you have residuals and want a fuller covariance

## See Also

* [Hierarchical reconciliation](../../chapters/23-hierarchical-reconciliation.md) — grouped hierarchies and coherence
* [reconcile](../api/reconcile.md) - Complete API reference
* [workflows](workflows.md) - Workflow integration
* [time series](time_series.md) - Time series modeling guide
