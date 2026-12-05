# Chapter 173: py_reconcile

## Learning Objectives

- Place `py_reconcile` in the stack and say what coherence means for a hierarchy
- Enumerate the public surface with `inspect`
- Build a `HierarchySpec` from group columns and read its summing matrix
- Reconcile base forecasts with `BottomUp`, `TopDown`, `MinTrace` (four variants) and `OptimalCombination`, and compare them with held-out accuracy by level
- Reconcile a `NestedWorkflowFit` and know what the base forecasts are in that path
- Recognise the validation errors and the in-sample warning

`py_reconcile` makes forecasts for a hierarchy add up. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_reconcile` is an advanced package above the workflow layers. If you forecast every series in a hierarchy independently (the total, each region, each store), the forecasts rarely agree: the stores will not sum to the region and the regions will not sum to the total. A forecast set is **coherent** when every parent equals the sum of its children. `py_reconcile` takes the independent "base" forecasts and adjusts them until they are coherent, with one of several methods. The method classes are small objects; `reconcile()` applies one or a list of them. The same step is exposed on `NestedWorkflowFit.reconcile()`.

The package is built on a summing matrix `S` (rows: every series, columns: bottom-level series). Coherent forecasts are `S` times a bottom-level vector.

## Public API tour

```python
import inspect, py_reconcile as r

print("names in __all__:", r.__all__)
for cls in (r.HierarchySpec, r.ReconciliationResults, r.BottomUp, r.TopDown, r.MinTrace, r.OptimalCombination):
    sig = inspect.signature(cls.__init__)
    public = [m for m in dir(cls) if not m.startswith("_")]
    print(f"\n{cls.__name__}{sig if cls.__init__ is not object.__init__ else '()'}"[:150])
    print("  public:", public)
print("\nreconcile signature:")
print(" ", inspect.signature(r.reconcile))
print("HierarchySpec.from_groups:", inspect.signature(r.HierarchySpec.from_groups))
print("MinTrace variants accepted:", end=" ")
for v in ("ols", "wls", "mint_cov", "mint_shrink", "wls_var"):
    try:
        r.MinTrace(v); print(v, end="  ")
    except ValueError as err:
        print(f"[{v} -> {str(err)[:55]}]", end="  ")
print()
```

```text
names in __all__: ['HierarchySpec', 'BottomUp', 'TopDown', 'MinTrace', 'OptimalCombination', 'reconcile', 'ReconciliationResults']

HierarchySpec(self, S: numpy.ndarray, names: Tuple[str, ...], bottom_names: Tuple[str, ...], levels: Tuple[str, ...], level_map: Tuple[Tuple[str, Tup
  public: ['coherence_check', 'from_groups', 'from_matrix', 'get_level_names', 'n_bottom', 'n_total']

ReconciliationResults(self, forecasts: pandas.core.frame.DataFrame, method: str, hierarchy: py_reconcile.hierarchy.HierarchySpec, base_forecasts: pan
  public: ['coherence_check', 'collect_metrics', 'level_summary']

BottomUp()
  public: ['name', 'reconcile']

TopDown(self, method: str = 'average_proportions', proportions: Optional[numpy.ndarray] = None)
  public: ['name', 'reconcile']

MinTrace(self, variant: str = 'ols')
  public: ['name', 'reconcile']

OptimalCombination(self)
  public: ['name', 'reconcile']

reconcile signature:
  (base_forecasts: pandas.core.frame.DataFrame, hierarchy: py_reconcile.hierarchy.HierarchySpec, method: Union[py_reconcile.methods.BottomUp, py_reconcile.methods.TopDown, py_reconcile.methods.MinTrace, py_reconcile.methods.OptimalCombination, List[Union[py_reconcile.methods.BottomUp, py_reconcile.methods.TopDown, py_reconcile.methods.MinTrace, py_reconcile.methods.OptimalCombination]]], residuals: Optional[pandas.core.frame.DataFrame] = None) -> Union[py_reconcile.results.ReconciliationResults, List[py_reconcile.results.ReconciliationResults]]
HierarchySpec.from_groups: (data: pandas.core.frame.DataFrame, levels: List[str], total_name: str = 'Total') -> 'HierarchySpec'
MinTrace variants accepted: ols  wls  mint_cov  mint_shrink  [wls_var -> variant must be one of ('ols', 'wls', 'mint_cov', 'mint]  
```

| Role | Names |
|---|---|
| Describe the hierarchy | `HierarchySpec` (`from_groups`, `from_matrix`, `coherence_check`, `get_level_names`, `n_bottom`, `n_total`) |
| Methods | `BottomUp`, `TopDown(method="average_proportions", proportions=None)`, `MinTrace(variant)` with `ols`, `wls`, `mint_cov`, `mint_shrink`, `OptimalCombination` (`MinTrace("ols")`) |
| Apply | `reconcile(base_forecasts, hierarchy, method, residuals=None)` |
| Read | `ReconciliationResults` (`forecasts`, `base_forecasts`, `method`, `coherence_check`, `collect_metrics(truth)`, `level_summary(truth)`) |

## Example 1: independent forecasts, then reconciled

The data are **synthetic** (seeded): 4 stores in 2 regions, 60 monthly training points and 6 held-out months, each store with its own trend and a yearly cycle. Every one of the 7 series (total, 2 regions, 4 stores) gets its own exponential-smoothing model, so the 7 base forecasts disagree. The block builds the hierarchy, forecasts, checks coherence, reconciles with six methods and scores every set by level on the held-out months.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import exp_smoothing
from py_workflows import workflow
from py_reconcile import HierarchySpec, BottomUp, TopDown, MinTrace, OptimalCombination, reconcile

rng = np.random.default_rng(185)
T, H = 60, 6
stores = {"E1": "East", "E2": "East", "W1": "West", "W2": "West"}
data = pd.DataFrame({"region": list(stores.values()), "store": list(stores), "sales": 1.0})
spec = HierarchySpec.from_groups(data, levels=["region", "store"])
print("series:", spec.names)
print("n_total:", spec.n_total, "| n_bottom:", spec.n_bottom, "| levels:", spec.levels)
print("summing matrix S (rows = series, columns = bottom series):")
print(pd.DataFrame(spec.S, index=spec.names, columns=spec.bottom_names).astype(int).to_string())

dates = pd.date_range("2018-01-01", periods=T + H, freq="MS")
t = np.arange(T + H)
bottom = pd.DataFrame({s: 100 + 20 * i + 0.5 * (i + 1) * t + 8 * np.sin(2 * np.pi * t / 12 + i) + rng.normal(0, 4, T + H)
                       for i, s in enumerate(spec.bottom_names)}, index=dates)
full = pd.DataFrame((spec.S @ bottom.values.T).T, columns=spec.names, index=dates)
train, test = full.iloc[:T], full.iloc[T:]

base, resid = {}, {}
for c in spec.names:
    d = pd.DataFrame({"date": train.index, "y": train[c].values})
    wf = workflow().add_formula("y ~ date").add_model(
        exp_smoothing(seasonal_period=12, trend="additive", season="additive").set_engine("statsmodels"))
    fit = wf.fit(d)
    base[c] = fit.predict(pd.DataFrame({"date": test.index, "y": test[c].values}))[".pred"].values
    out = fit.extract_outputs()[0]
    resid[c] = out.loc[out["split"] == "train", "residuals"].values
base, resid = pd.DataFrame(base, index=test.index), pd.DataFrame(resid)
print("\nbase forecasts coherent?", spec.coherence_check(base))
gap = (base["Total"] - base[list(spec.get_level_names("region"))].sum(axis=1)).abs().max()
print("largest |Total - (East + West)| in the base forecasts:", round(float(gap), 2))

# TopDown reads its "residuals" argument as HISTORY to compute proportions from (actuals work); the MinT and
# WLS variants read it as model residuals. Pass each the right thing.
plan = {"bottom_up": (BottomUp(), None),
        "top_down (base-forecast shares)": (TopDown(), None),
        "top_down (history = train actuals)": (TopDown(), train),
        "top_down (model residuals: misuse)": (TopDown(), resid),
        "mint ols": (MinTrace("ols"), None),
        "mint wls": (MinTrace("wls"), resid),
        "mint shrink": (MinTrace("mint_shrink"), resid),
        "optimal_combination": (OptimalCombination(), None)}
results = {name: reconcile(base, spec, m, residuals=res) for name, (m, res) in plan.items()}

def level_rmse(forecasts):
    out = {}
    for level in spec.levels:
        cols = list(spec.get_level_names(level))
        out[level] = float(np.sqrt(((forecasts[cols].values - test[cols].values) ** 2).mean()))
    return out

table = {"base (incoherent)": level_rmse(base)}
for name, res in results.items():
    assert res.coherence_check()
    table[name] = level_rmse(res.forecasts)
print("\nheld-out RMSE by level (6 months); every reconciled set passed coherence_check")
print(pd.DataFrame(table).T.round(2).to_string())
print("\nResult method names:", [res.method for res in results.values()])
```

```text
series: ('Total', 'East', 'West', 'East/E1', 'East/E2', 'West/W1', 'West/W2')
n_total: 7 | n_bottom: 4 | levels: ('total', 'region', 'store')
summing matrix S (rows = series, columns = bottom series):
         East/E1  East/E2  West/W1  West/W2
Total          1        1        1        1
East           1        1        0        0
West           0        0        1        1
East/E1        1        0        0        0
East/E2        0        1        0        0
West/W1        0        0        1        0
West/W2        0        0        0        1

base forecasts coherent? False
largest |Total - (East + West)| in the base forecasts: 1.24

held-out RMSE by level (6 months); every reconciled set passed coherence_check
                                    total   region   store
base (incoherent)                   11.39     8.65    5.62
bottom_up                           12.24     8.79    5.62
top_down (base-forecast shares)     11.39     7.14    4.99
top_down (history = train actuals)  11.39    12.96    7.93
top_down (model residuals: misuse)  11.39  1598.20  842.08
mint ols                            11.72     8.54    5.53
mint wls                            11.94     8.63    5.56
mint shrink                         12.05     8.72    5.59
optimal_combination                 11.72     8.54    5.53

Result method names: ['bottom_up', 'top_down', 'top_down', 'top_down', 'mint', 'mint', 'mint', 'optimal_combination']
```

The base forecasts fail the coherence check and the total differs from the sum of the regions by the amount printed. Every reconciled set passes it. What the table shows, on this one data set and 6 held-out months: reconciliation does not improve every level. `bottom_up` leaves the store level as it was and is worse at the total (12.24 against 11.39). The `top_down` set that takes its shares from the base forecasts has the lowest region and store errors (7.14 and 4.99) and keeps the base total (11.39, the best total). The MinTrace `ols` set, identical to `optimal_combination`, sits between (8.54 and 5.53 at region and store, 11.72 at the total), and the `wls` and `shrink` variants are slightly behind `ols`. `TopDown` with shares from the training history is worse (12.96 and 7.93): historical average shares do not follow stores that trend at different rates, which is my reading of the numbers, not something I tested. And passing model residuals to `TopDown`, the third `top_down` row, turns the proportions into ratios of signed errors, so the region and store RMSEs explode into the thousands. That row is a deliberate misuse, kept to show the failure. None of this ranks the methods in general; it is one simulation.

Note the last line: `MinTrace` results all report `method="mint"` whatever the variant, and `OptimalCombination` reports `optimal_combination`. If you compare variants, keep your own labels (a dict as above), because `result.method` will not tell them apart.

![Left: the gap between the Total forecast and the sum of the regional forecasts over six months. Right: held-out RMSE by hierarchy level for base, bottom-up, MinT wls and MinT shrink forecasts](../images/ch185_reconcile_gap_rmse.png)

*Data and models of Example 1 (synthetic four-store hierarchy, seed 185). The base forecasts are about 1 unit incoherent; reconciling makes them add up but does not by itself lower the error, and at the Total level bottom-up is worse than the base forecast here.*

## Example 2: reconcile a nested fit, and what its base forecasts are

`NestedWorkflowFit.reconcile(hierarchy, method, new_data=None, residuals=None)` builds the base forecasts itself from the per-group fits. The groups are the bottom series, so there are no independent forecasts for the aggregates, and the base forecasts it reports are already coherent.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import exp_smoothing
from py_workflows import workflow
from py_reconcile import HierarchySpec, BottomUp, MinTrace

rng = np.random.default_rng(185)
T, H = 60, 6
region = {"E1": "East", "E2": "East", "W1": "West", "W2": "West"}
dates = pd.date_range("2018-01-01", periods=T + H, freq="MS")
t = np.arange(T + H)
frames = [pd.DataFrame({"date": dates, "region": region[s], "store": s,
                        "sales": 100 + 20 * i + 0.5 * (i + 1) * t + 8 * np.sin(2 * np.pi * t / 12 + i) + rng.normal(0, 4, T + H)})
          for i, s in enumerate(region)]
data = pd.concat(frames, ignore_index=True)
train, test = data[data["date"] < dates[T]], data[data["date"] >= dates[T]]

spec = HierarchySpec.from_groups(data, levels=["region", "store"])
wf = workflow().add_formula("sales ~ date").add_model(
    exp_smoothing(seasonal_period=12, trend="additive", season="additive").set_engine("statsmodels"))
nested = wf.fit_nested(train, group_col="store")

res = nested.reconcile(hierarchy=spec, method=BottomUp(), new_data=test)
print("reconciled coherent:", res.coherence_check(), "| base coherent:", spec.coherence_check(res.base_forecasts))
mt = nested.reconcile(hierarchy=spec, method=MinTrace("ols"), new_data=test)
print("MinTrace(ols) leaves coherent base forecasts unchanged:",
      bool(np.allclose(mt.forecasts.values, mt.base_forecasts.values)))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    nested.reconcile(hierarchy=spec, method=BottomUp())
print("no new_data ->", [str(w.message)[:105] for w in caught if "new_data" in str(w.message)])
try:
    nested.reconcile(method=BottomUp())
except TypeError as err:
    print("no hierarchy ->", str(err)[:90])
```

```text
reconciled coherent: True | base coherent: True
MinTrace(ols) leaves coherent base forecasts unchanged: True
no new_data -> ['reconcile(): new_data=None — reconciling on in-sample (training) predictions. Pass new_data= for out-of-s']
no hierarchy -> NestedWorkflowFit.reconcile() missing 1 required positional argument: 'hierarchy'
```

So `NestedWorkflowFit.reconcile` is the convenient route to coherent forecasts (a bottom-up total, region and store set from per-store models), and the standalone `reconcile()` with independently fitted aggregate series, as in Example 1, is where the methods differ. Without `new_data=` the call reconciles the in-sample predictions and says so with a warning.

## Example 3: bad inputs

The checks are explicit. Column names must match the hierarchy, and the methods that need residuals ask for them.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_reconcile import HierarchySpec, BottomUp, MinTrace, reconcile

data = pd.DataFrame({"region": ["East", "East", "West", "West"], "store": ["E1", "E2", "W1", "W2"], "sales": 1.0})
spec = HierarchySpec.from_groups(data, levels=["region", "store"])
good = pd.DataFrame(np.ones((3, spec.n_total)), columns=spec.names)

cases = {
    "wrong column names": lambda: reconcile(good.rename(columns={"Total": "Grand"}), spec, BottomUp()),
    "missing level column": lambda: HierarchySpec.from_groups(data, levels=["region", "shop"]),
    "mint_shrink without residuals": lambda: reconcile(good, spec, MinTrace("mint_shrink")),
    "unknown variant": lambda: MinTrace("wls_var"),
}
for label, call in cases.items():
    try:
        call()
        print(f"{label:30} -> no error")
    except Exception as err:
        print(f"{label:30} -> {type(err).__name__}: {str(err)[:80]}")
print("ols without residuals ->", reconcile(good, spec, MinTrace("ols")).coherence_check())
```

```text
wrong column names             -> ValueError: base_forecasts is missing columns for series: ['Total']
missing level column           -> ValueError: Level column 'shop' not found in data
mint_shrink without residuals  -> ValueError: Residuals are required for variant='mint_shrink'
unknown variant                -> ValueError: variant must be one of ('ols', 'wls', 'mint_cov', 'mint_shrink'), got 'wls_var'
ols without residuals -> True
```

## Gotchas (verified here)

- **`result.method` hides the MinTrace variant.** All four variants report `"mint"` (Example 1). Label your own results.
- **Variant names are `ols`, `wls`, `mint_cov`, `mint_shrink`.** `wls_var` is rejected (API tour).
- **`TopDown` reads `residuals=` as history, not as model residuals.** Pass the actuals (or fix `proportions=`); model residuals give nonsense proportions (Example 1). `reconcile(..., residuals=)` hands the same frame to every method in a list, so call methods with different needs separately.
- **`from_groups(data, levels=[...])` takes `levels=`**, a list of column names from the top down; bottom series are named `parent/child` (`East/E1`). It is not `group_col=`.
- **Column names must equal `hierarchy.names`.** A mismatch raises `ValueError` (Example 3).
- **`NestedWorkflowFit.reconcile` needs `hierarchy` first** and warns when `new_data=None` (in-sample use). Its base forecasts come from the bottom-level fits, so they are already coherent (Example 2).
- **Reconciliation does not guarantee better accuracy at every level** (Example 1's table).
- **`collect_metrics` and `level_summary` need `truth`**; without it they raise `ValueError` (read in `py_reconcile/results.py`).

## Dashboard

Reconciliation is the **Reconcile** tab (`/dashboard/reconcile`, `features/reconcile/ReconcilePanel.tsx`). The backend routes in `api/routes/reconcile.py` are `GET /api/reconcile/methods`, `POST /api/reconcile/reconcile`, `POST /api/reconcile/compare` and `GET /api/reconcile/coherence/{workflow_id}`. The panel works on a nested (per-group) run; when every adjustment is zero it says there is nothing to reconcile and hides the method comparison, which is what Example 2 predicts for bottom-level base forecasts.

![The Reconcile tab after Reconcile with the bottom-up method on a nested run of Algeria and Denmark: the page notes that the total is the sum of the group forecasts, so there is nothing to reconcile, and the table shows zero adjustment](../images/dash/dash_reconcile_bottom_up.png)

The run is a nested `linear_reg`/`rand_forest` pair on Algeria and Denmark from the refinery file. Because the total is built as the sum of the two group forecasts, the page says there is nothing to reconcile: Total 649.929, Algeria 497.734 and Denmark 152.195 are unchanged and the total adjustment is 0.000. Reconciliation changes numbers only when you supply a separate forecast of the total or a middle level. An earlier attempt for this book reported no result for Check Coherence and Reconcile; a later run produced the result above, and I did not find out what differed.

## When to use it, pros and cons

Use it when forecasts at several levels must agree (planning, reporting, a regional and a national number from the same model family). If you only forecast the bottom level and sum, you are already doing bottom-up and need no reconciliation.

| Pros | Cons |
|---|---|
| Coherent forecasts across a hierarchy | Needs a hierarchy that is a true sum |
| Several methods behind one call, comparable on held-out data | Accuracy can get worse at some levels |
| Works with residual-based weights (`wls`, MinT) | MinT variants need in-sample residuals and enough history |
| Same call on a nested fit | Bottom-up base forecasts from a nested fit leave nothing to reconcile |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 45: Hierarchical reconciliation](23-hierarchical-reconciliation.md)
- [Chapter 39: Panel forecasting: nested and global](135-panel-forecasting-nested-global.md)
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), where `fit_nested` lives
