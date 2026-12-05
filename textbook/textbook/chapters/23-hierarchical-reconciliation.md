# Chapter 45: Hierarchical Reconciliation

![Concept visual: a pyramid whose bottom blocks balance exactly into the levels above, illustrating forecast reconciliation.](../images/art/concept-ch23-hierarchy.jpg)

## Learning Objectives

- Understand hierarchical time series and the coherence constraint
- Define hierarchical structures with `HierarchySpec.from_groups()` and `HierarchySpec.from_matrix()`
- Apply 4 reconciliation methods: BottomUp, TopDown, MinTrace (OLS/WLS), and OptimalCombination
- Reconcile forecasts with the `reconcile()` function and via `NestedWorkflowFit.reconcile()`
- Verify forecast coherence with `coherence_check()`
- Compare reconciliation methods systematically

## The Hierarchical Forecasting Problem

Consider a company with sales data at three levels:

```
        Total
       /     \
   East       West
  / | \      / | \
NY  NJ CT   CA OR WA
```

You can forecast at each level independently: one model for total sales, one for East, one for West, and one for each state. But these forecasts will almost certainly be **incoherent** --- the state-level forecasts for East will not sum to the East regional forecast.

![Hierarchical Time Series Structure: A three-level tree showing Total (1000) at the top, splitting into Region A (600) and Region B (400), which further split into 6 stores at the bottom level. Green annotations show the coherence constraint: children must sum to their parent at every level.](../images/ch23_hierarchy.png)

Reconciliation adjusts all forecasts simultaneously so that they satisfy the aggregation constraints (children sum to parents) while staying as close as possible to the original forecasts.

## Defining the Hierarchy

### From Group Columns

The most common way to define a hierarchy is from group columns in your data:

```python
from py_reconcile.hierarchy import HierarchySpec

# Data has columns: region, store, date, sales
hierarchy = HierarchySpec.from_groups(
    data,
    levels=["region", "store"],
)
```

This automatically infers the hierarchy: stores nest within regions, regions aggregate to a total. The `HierarchySpec` object contains:

- `S`: The summing matrix that maps bottom-level series to all series
- `names`: All series names at every level
- `bottom_names`: Bottom-level (leaf) series names
- `levels`: Level names (e.g., `("total", "region", "store")`)
- `level_map`: Mapping from level name to its series names

### From an Explicit Matrix

For non-standard hierarchies, provide the summing matrix directly:

```python
import numpy as np

# 3 bottom-level series, 5 total series (total, 2 groups, 3 bottom)
S = np.array([
    [1, 1, 1],  # Total = sum of all bottom
    [1, 1, 0],  # Group A = bottom 1 + bottom 2
    [0, 0, 1],  # Group B = bottom 3
    [1, 0, 0],  # Bottom 1
    [0, 1, 0],  # Bottom 2
    [0, 0, 1],  # Bottom 3
])

hierarchy = HierarchySpec.from_matrix(
    S=S,
    names=["Total", "A", "B", "B1", "B2", "B3"],
    bottom_names=["B1", "B2", "B3"],
    levels=["total", "group", "bottom"],
)
```

`levels` names the rows of `S` from top to bottom (here: one "total" row, two "group" rows, three "bottom" rows) --- it is a required argument rather than optional metadata. There is no default because `from_matrix()` has no other way to know how many levels `S` encodes or what to call them.

> **Pitfall:** `HierarchySpec.from_matrix(S=S, names=..., bottom_names=...)` without `levels=` raises `TypeError: HierarchySpec.from_matrix() missing 1 required positional argument: 'levels'` --- confirmed by calling it directly:
> ```
> TypeError: HierarchySpec.from_matrix() missing 1 required positional argument: 'levels'
> ```
> `from_groups()` doesn't need this argument because it derives `levels` from the column names you pass to `levels=` there; `from_matrix()` has no columns to infer level names from, so you must supply them.

## Reconciliation Methods

py-tidymodels implements 4 reconciliation methods, each with different properties:

### Bottom-Up

The simplest method: keep bottom-level forecasts unchanged and aggregate upward:

```python
from py_reconcile.methods import BottomUp

method = BottomUp()
```

**Pros:** No information is lost at the bottom level. Simple and fast.
**Cons:** Ignores potentially useful information from higher-level forecasts.

### Top-Down

Distribute the top-level forecast to bottom levels using historical proportions:

```python
from py_reconcile.methods import TopDown

method = TopDown(method="average_proportions")
```

`TopDown.__init__` only accepts two values for `method`: `"average_proportions"` (each bottom series gets a fixed share of the total, averaged over history) and `"proportions_of_averages"` (the share is computed from average *levels* rather than average *proportions* --- more reliable when series have very different scales). Any other string, including the plausible-sounding `"average_historical_proportions"`, raises immediately:

```
ValueError: method must be one of ('average_proportions', 'proportions_of_averages'), got 'average_historical_proportions'
```

**Pros:** Preserves the total forecast.
**Cons:** Ignores bottom-level patterns; proportions may be unstable.

### MinTrace (Minimum Trace)

The gold standard. Finds reconciled forecasts that minimize the total forecast variance:

```python
from py_reconcile.methods import MinTrace

# OLS variant (no residual information needed)
method = MinTrace("ols")

# WLS variant (uses residual variances)
method = MinTrace("wls")
```

MinTrace requires the summing matrix and optionally residuals from the base forecasts. The `"ols"` variant assumes equal variance across all series. The `"wls"` variant weights by inverse residual variance, giving more weight to series that were forecast more accurately.

> **Pitfall:** `MinTrace.__init__` takes a single positional parameter named `variant`. It has no `method` parameter --- `MinTrace(method="ols")` raises `TypeError: MinTrace.__init__() got an unexpected keyword argument 'method'` (confirmed by direct execution). Every other reconciliation class in this chapter (`TopDown`, and the `reconcile()` function itself) *does* take a keyword called `method`, which is exactly what makes this one inconsistent-with-its-neighbors mistake so easy to make. Pass the variant name positionally --- `MinTrace("ols")` / `MinTrace("wls")` --- and you're safe either way.

### Optimal Combination

Similar to MinTrace but uses a different formulation of the variance-covariance matrix:

```python
from py_reconcile.methods import OptimalCombination

method = OptimalCombination()
```

```mermaid
graph TD
    subgraph "Bottom-Up"
        BU1[Keep bottom forecasts] --> BU2[Aggregate upward]
    end
    subgraph "Top-Down"
        TD1[Keep top forecast] --> TD2[Distribute downward<br/>by proportions]
    end
    subgraph "MinTrace"
        MT1[All level forecasts] --> MT2[Minimize trace of<br/>covariance matrix]
    end
    style BU1 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style TD1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style MT1 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
```

## Using the `reconcile()` Function

The `reconcile()` function applies one or more methods to base forecasts:

```python
from py_reconcile.reconciler import reconcile
from py_reconcile.methods import BottomUp, MinTrace

# Single method
result = reconcile(
    base_forecasts=forecasts_df,  # DataFrame with columns matching hierarchy.names
    hierarchy=hierarchy,
    method=BottomUp(),
)

# Compare multiple methods
results = reconcile(
    base_forecasts=forecasts_df,
    hierarchy=hierarchy,
    method=[BottomUp(), MinTrace("ols"), MinTrace("wls")],
    residuals=residuals_df,  # Required for WLS
)
```

The `base_forecasts` DataFrame must have one column per series in the hierarchy, with column names matching `hierarchy.names`. Each row is a time period.

### Reconciliation Results

```python
# Single method returns ReconciliationResults
print(result.forecasts)      # Reconciled forecasts DataFrame
print(result.method)         # Method used
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    Total  North  South  North/N1  North/N2  North/N3  South/S1  South/S2  South/S3
0  1063.1  525.2  537.8     138.5     170.5     216.3     138.8     177.9     221.2
1  1106.2  552.1  554.2     144.0     183.1     225.0     149.9     182.2     222.0
2  1131.6  566.9  564.7     151.6     188.9     226.4     148.1     187.8     228.8

bottom_up</div>

The output above is the first three months of the `BottomUp` result from the seeded worked example further down this chapter (2 regions, 3 stores each), so the column names are `North`, `South` and `North/N1`-style store paths.

> **Pitfall:** `ReconciliationResults` is a plain dataclass with fields `forecasts`, `method`, `hierarchy`, `base_forecasts` --- there is no `.reconciled` attribute. `result.reconciled` raises `AttributeError: 'ReconciliationResults' object has no attribute 'reconciled'` (confirmed by direct execution). The reconciled DataFrame is `result.forecasts`. Also note that `result.method` is the method's short-form registry *name* as a plain string (`"bottom_up"`, `"top_down"`, `"mint"`, `"optimal_combination"`) --- not the class name. For `MinTrace` it leaves out the variant too: `MinTrace("ols")` and `MinTrace("wls")` both print as `"mint"`. If you need to know which variant produced a result, keep a reference to the `MinTrace` object you passed in rather than reading it back off `result.method`.

## Reconciling via NestedWorkflowFit

The most convenient way to reconcile is directly on a `NestedWorkflowFit`. Its signature is `reconcile(hierarchy, method, new_data=None, residuals=None)` --- `hierarchy` is a required positional argument with no default, so it must always be passed (either positionally or as `hierarchy=`) alongside `method`:

```python
from py_workflows.workflow import workflow
from py_parsnip.models.arima_reg import arima_reg
from py_reconcile.hierarchy import HierarchySpec
from py_reconcile.methods import BottomUp

# Fit per-group models (one ARIMA per store)
wf = workflow().add_formula("sales ~ date").add_model(arima_reg())
nested_fit = wf.fit_nested(data, group_col="store")

# Reconcile -- hierarchy is required, not optional
hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])
new_data = data.groupby("store").tail(12).reset_index(drop=True)
reconciled = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp(), new_data=new_data)
```

> **Pitfall:** Omitting `hierarchy` --- `nested_fit.reconcile(method=BottomUp())` --- raises `TypeError: NestedWorkflowFit.reconcile() missing 1 required positional argument: 'hierarchy'` (confirmed by direct execution against a real fit_nested() result). This is easy to do by analogy with the standalone `reconcile()` function, whose `base_forecasts` positional argument often gets supplied first; `NestedWorkflowFit.reconcile()` has no `base_forecasts` parameter at all --- it builds base forecasts internally from the per-group fits, which is why `hierarchy` takes that first slot instead.

**`new_data=` matters, and its absence is not silent.** If you omit `new_data` (or pass `None`), `reconcile()` falls back to each group's own *training* predictions instead of forecasting on new data, and it tells you so:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    in_sample = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())
    print(caught[0].category.__name__, "-", caught[0].message)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning - reconcile(): new_data=None — reconciling on in-sample (training) predictions. Pass new_data= for out-of-sample reconciliation.</div>

> **Pitfall:** Every `.reconcile()` call that omits `new_data=` fires this `UserWarning` --- it is not a rare edge case, it is the default behavior of the default call. If no group has any training data stored at all (for example, a `NestedWorkflowFit` reloaded from disk without the original training frames), the fallback has nothing to predict from and raises instead of warning: `ValueError: reconcile(): new_data=None and no group training data is stored. Pass new_data= explicitly.` For live/production forecasting, always pass `new_data=` explicitly --- reconciling in-sample fitted values silently substitutes a different (and usually optimistic) set of numbers for what you actually wanted reconciled.

## Verifying Coherence

After reconciliation, verify that the coherence constraint holds:

```python
check = hierarchy.coherence_check(reconciled.forecasts)
print(check)
# True if all aggregation constraints are satisfied
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True</div>

The `coherence_check()` method verifies that `y_all = S @ y_bottom` for every time period. Small numerical errors (< 1e-10) are tolerated.

![Reconciliation Effect: Side-by-side comparison of incoherent (raw) and coherent (reconciled) forecasts. The raw forecasts do not sum correctly (620+410=1030, but Total=980). After MinTrace reconciliation, all levels sum coherently (605+395=1000). Reconciliation adjusts all forecasts simultaneously to satisfy the aggregation constraint.](../images/ch23_reconciliation_effect.png)

## Comparing Methods

A systematic comparison of reconciliation methods:

```python
from py_reconcile.reconciler import reconcile
from py_reconcile.methods import BottomUp, TopDown, MinTrace, OptimalCombination

hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])

methods = [
    BottomUp(),
    TopDown(),
    MinTrace("ols"),
    MinTrace("wls"),
    OptimalCombination(),
]

results = reconcile(
    base_forecasts=forecasts_df,
    hierarchy=hierarchy,
    method=methods,
    residuals=residuals_df,
)

# Compare
for result in results:
    is_coherent = hierarchy.coherence_check(result.forecasts)
    print(f"{result.method}: coherent={is_coherent}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">bottom_up: coherent=True
top_down: coherent=True
mint: coherent=True
mint: coherent=True
optimal_combination: coherent=True</div>

Note that both `MinTrace("ols")` and `MinTrace("wls")` print as `mint: coherent=True` --- as covered above, `result.method` reports the registry name, not the variant, so distinguishing the two rows in output like this requires zipping `results` back up with the `methods` list you built them from rather than reading the variant off `result.method`.

## A Complete Reconciliation Workflow

```python
import numpy as np
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.arima_reg import arima_reg
from py_reconcile.hierarchy import HierarchySpec
from py_reconcile.methods import BottomUp, MinTrace

# --- 1. Seeded data with a hierarchy: 2 regions x 3 stores, 60 months ---
rng = np.random.default_rng(42)
dates = pd.date_range("2018-01-01", periods=60, freq="MS")
stores = {"North": ["N1", "N2", "N3"], "South": ["S1", "S2", "S3"]}
rows = []
for region, names in stores.items():
    for k, store in enumerate(names):
        t = np.arange(60)
        y = 100 + 40 * k + 0.8 * t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 5, 60)
        rows.append(pd.DataFrame({"date": dates, "region": region, "store": store, "sales": y}))
data = pd.concat(rows, ignore_index=True)

# --- 2. Define hierarchy ---
hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])
print(f"Hierarchy: {hierarchy.levels}")
print(f"Total series: {hierarchy.n_total}")
print(f"Bottom series: {hierarchy.n_bottom}")
```

`n_total` and `n_bottom` are `@property`-decorated attributes on `HierarchySpec`, so there are no parentheses. Calling `hierarchy.n_total()` raises `TypeError: 'int' object is not callable`, since `hierarchy.n_total` is already the plain integer by the time you'd try to call it.

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Hierarchy: ('total', 'region', 'store')
Total series: 9
Bottom series: 6</div>

```python
# --- 3. Fit per-group models ---
wf = workflow().add_formula("sales ~ date").add_model(arima_reg())
nested_fit = wf.fit_nested(data, group_col="store")

# --- 4. Generate an out-of-sample slice to reconcile on ---
new_data = data.groupby("store").tail(12).reset_index(drop=True)

# --- 5. Reconcile directly through NestedWorkflowFit ---
# (NestedWorkflowFit.reconcile() builds its own base forecasts internally --
#  passing nested_fit.forecast()'s long-format output to the standalone
#  reconcile() function does NOT work: reconcile() needs one column per
#  hierarchy series, and forecast() returns long-format rows instead.)
result_bu = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp(), new_data=new_data)
result_mt = nested_fit.reconcile(hierarchy=hierarchy, method=MinTrace("ols"), new_data=new_data)

# --- 6. Verify coherence ---
print(f"Bottom-Up coherent: {hierarchy.coherence_check(result_bu.forecasts)}")
print(f"MinTrace coherent: {hierarchy.coherence_check(result_mt.forecasts)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Bottom-Up coherent: True
MinTrace coherent: True</div>

## Reconciling Independent Forecasts at Every Level

`NestedWorkflowFit.reconcile()` only fits the bottom series, so its base forecasts are already coherent and there is nothing to adjust. The case reconciliation exists for is a model fitted to every node of the tree, which produces forecasts whose levels disagree. The next block continues from the data above: it fits one seasonal exponential-smoothing model to each of the 9 series on the first 48 months, forecasts the last 12, reconciles with five methods through the standalone `reconcile()` function, and scores each level on the held-out year.

Two details matter for the inputs. `residuals=` feeds `MinTrace("wls")`, so pass in-sample residuals. `TopDown` reads its proportions from the same argument, but needs history (actuals), not residuals: given residuals it computes proportions around zero and the forecasts it returns are far off, so it gets its own call with the training series.

```python
from py_parsnip import exp_smoothing
from py_reconcile.reconciler import reconcile
from py_reconcile.methods import TopDown, OptimalCombination

# One column per series in the hierarchy: Total, each region, each store
wide = data.pivot(index="date", columns="store", values="sales")
series = pd.DataFrame({"Total": wide.sum(axis=1)})
for region, names in stores.items():
    series[region] = wide[names].sum(axis=1)
    for store in names:
        series[f"{region}/{store}"] = wide[store]
series = series[list(hierarchy.names)]
train, test = series.iloc[:48], series.iloc[48:].reset_index(drop=True)

# An independent seasonal exponential-smoothing model for every one of the 9 series
base, resid = {}, {}
for name in hierarchy.names:
    d = pd.DataFrame({"date": train.index, "y": train[name].values})
    spec = exp_smoothing(trend="additive", season="additive", seasonal_period=12)
    fit = workflow().add_formula("y ~ date").add_model(spec).fit(d)
    base[name] = fit.forecast(horizon=12)[".pred"].values
    out = fit.extract_outputs()[0]
    resid[name] = out.loc[out["split"] == "train", "residuals"].dropna().values[-48:]
base, resid = pd.DataFrame(base), pd.DataFrame(resid)
print("base forecasts coherent:", hierarchy.coherence_check(base))

methods = {"BottomUp": BottomUp(), "MinTrace ols": MinTrace("ols"),
           "MinTrace wls": MinTrace("wls"), "OptimalCombination": OptimalCombination()}
results = reconcile(base, hierarchy, list(methods.values()), residuals=resid)
# TopDown takes its proportions from history (actuals), not residuals
results.append(reconcile(base, hierarchy, TopDown(), residuals=train.reset_index(drop=True)))
names = list(methods) + ["TopDown"]

rows = {}
for name, res in zip(names, results):
    m = res.collect_metrics(truth=test)
    m = m[m["metric"] == "_rmse"]
    rows[name] = m.groupby("level")["value"].mean()
# unreconciled base forecasts, scored the same way
raw = {lvl: np.mean([np.sqrt(((base[s] - test[s]) ** 2).mean()) for s in members])
       for lvl, members in hierarchy.level_map}
rows["base (unreconciled)"] = pd.Series(raw)
table = pd.DataFrame(rows).T[["total", "region", "store"]]
print(table.round(1))
print({n: r.coherence_check() for n, r in zip(names, results)})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">base forecasts coherent: False
                     total  region  store
BottomUp              11.5    11.0    5.7
MinTrace ols          11.7    11.1    5.7
MinTrace wls          11.6    11.1    5.7
OptimalCombination    11.7    11.1    5.7
TopDown               11.7     9.0    6.2
base (unreconciled)   11.7    11.1    5.7
{'BottomUp': True, 'MinTrace ols': True, 'MinTrace wls': True, 'OptimalCombination': True, 'TopDown': True}</div>

The base forecasts are not coherent; every reconciled set is. Accuracy barely moves here: each of these synthetic series is well described by its own model, so adjusting them toward each other has little to fix, and `BottomUp` is no worse than the rest. Reconciliation earns accuracy when the base models disagree because some levels are noisy or badly specified. On data like this, coherence is the main thing you gain. `TopDown` is the one method that changes the picture, because it overrides every lower level with a share of the total.

![Held-out RMSE by hierarchy level for the unreconciled base forecasts and five reconciliation methods; bars within each level are almost the same height except TopDown at the region and store levels.](../images/ch23_reconciliation_rmse_by_level.png)

*Held-out RMSE (last 12 of 60 months) per level, synthetic 2-region by 3-store monthly sales, seed 42, one exponential-smoothing model per series.*

## When to Reconcile

Reconciliation is essential when:
- **Reports must be consistent**: Stakeholders at different levels see the same total
- **Decisions depend on aggregated forecasts**: Inventory allocation, budget planning
- **Bottom-level forecasts are noisy**: Reconciliation can improve accuracy by borrowing information from higher levels

Reconciliation adds little value when:
- You only forecast at one level
- Coherence is not a requirement
- Groups do not form a meaningful hierarchy

> **R Equivalent:** R's `hts` and `fable` packages provide hierarchical reconciliation with similar methods (BottomUp, TopDown, MinT, OptimalCombination). py-tidymodels uses the same mathematical framework but integrates reconciliation directly into the `NestedWorkflowFit.reconcile()` interface.

## Summary

Hierarchical reconciliation ensures forecast coherence across aggregation levels:

1. `HierarchySpec.from_groups()` defines the hierarchy from data columns
2. Five methods: `BottomUp`, `TopDown`, `MinTrace("ols")`, `MinTrace("wls")`, `OptimalCombination`
3. `reconcile()` applies one or more methods to base forecasts
4. `NestedWorkflowFit.reconcile()` provides direct integration with fitted models
5. `hierarchy.coherence_check()` verifies the aggregation constraint
6. MinTrace with WLS is generally the best method when residuals are available

## Exercises

1. **Hierarchy Construction**: Create a `HierarchySpec` from a dataset with columns `country`, `region`, and `city`. How many total series are in the hierarchy? How many bottom-level series?

2. **Method Comparison**: Reconcile the same base forecasts with all 5 methods. Compute RMSE at the bottom level and the total level for each. Which method gives the best accuracy at each level?

3. **Coherence Verification**: Generate unreconciled forecasts from independent per-group models. Verify they are not coherent using `coherence_check()`. Then reconcile and verify coherence is achieved.

4. **Bottom-Up vs. MinTrace**: On a hierarchy with noisy bottom-level series and accurate top-level forecasts, compare Bottom-Up and MinTrace("wls"). Which achieves lower total RMSE? Why might MinTrace be better here?

5. **Reconciliation and Intervals**: Generate conformal prediction intervals for each bottom-level series. Reconcile the point forecasts. Do the reconciled forecasts still fall within the original intervals? What does this imply about interval coherence?
