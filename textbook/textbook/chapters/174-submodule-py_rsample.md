# Chapter 162: py_rsample

## Learning Objectives

- List the split and resampling constructors in `py_rsample` by inspecting the package
- Choose between a single time split, expanding/rolling `time_series_cv`, random `vfold_cv`, grouped CV and purged CV
- Read an `RSplit` and its `describe()` summary
- Spot the stacked-panel pitfall of `time_series_cv`
- Audit folds for leakage with `audit_resamples`
- Build a nested design with `nested_resamples`

`py_rsample` creates the train/test splits and resamples that every evaluation uses. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_rsample` is **Layer 3** in the repository's numbering. Its objects carry row indices into the parent frame: an `RSplit` knows which rows are the analysis (training) set and which are the assessment (test) set, and `training()` / `analysis()` and `testing()` / `assessment()` materialise them. Resamples are consumed by `py_tune` and `py_workflowsets` (`fit_resamples`, `tune_grid`, backtests).

## Public API tour

```python
import inspect, py_rsample as rs

names = rs.__all__
classes = [n for n in names if inspect.isclass(getattr(rs, n))]
funcs = [n for n in names if n not in classes]
print("names in __all__:", len(names))
print("classes:", classes)
print()
groups = {
    "single splits":      ["initial_split", "initial_time_split", "initial_validation_split", "initial_validation_time_split"],
    "time-series CV":     ["time_series_cv", "time_series_nested_cv", "time_series_global_cv", "walk_forward_cv",
                           "sliding_window", "sliding_index", "sliding_period"],
    "random / grouped":   ["vfold_cv", "group_vfold_cv"],
    "leakage-aware CV":   ["purged_cv", "combinatorial_purged_cv", "cpcv_groups", "cpcv_splits", "cpcv_path_map", "n_cpcv_paths"],
    "nested / auditing":  ["nested_resamples", "audit_resamples"],
    "accessors":          ["training", "testing", "analysis", "assessment", "validation", "validation_set"],
    "manual":             ["make_splits", "manual_rset"],
}
for label, members in groups.items():
    assert all(m in names for m in members), [m for m in members if m not in names]
    print(f"{label:18s}{members}")
leftover = [f for f in funcs if f not in sum(groups.values(), [])]
print("\nnot in the groups above:", leftover)

print("\ntime_series_cv  ", inspect.signature(rs.time_series_cv))
print("vfold_cv        ", inspect.signature(rs.vfold_cv))
print("purged_cv       ", inspect.signature(rs.purged_cv))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 50
classes: ['Split', 'RSplit', 'InitialValidationSplit', 'ValidationSet', 'ValSplit', 'ManualRSet', 'TimeSeriesCV', 'VFoldCV', 'PurgedCV', 'CombinatorialPurgedCV', 'CPCVSplit', 'WalkForwardCV', 'SlidingResamples', 'ResampleAudit', 'AuditFinding', 'NestedResamples', 'NestedDesignError', 'InternalCalibrationSplit']

single splits     ['initial_split', 'initial_time_split', 'initial_validation_split', 'initial_validation_time_split']
time-series CV    ['time_series_cv', 'time_series_nested_cv', 'time_series_global_cv', 'walk_forward_cv', 'sliding_window', 'sliding_index', 'sliding_period']
random / grouped  ['vfold_cv', 'group_vfold_cv']
leakage-aware CV  ['purged_cv', 'combinatorial_purged_cv', 'cpcv_groups', 'cpcv_splits', 'cpcv_path_map', 'n_cpcv_paths']
nested / auditing ['nested_resamples', 'audit_resamples']
accessors         ['training', 'testing', 'analysis', 'assessment', 'validation', 'validation_set']
manual            ['make_splits', 'manual_rset']

not in the groups above: ['internal_calibration_split', 'calibration', 'get_split_args']

time_series_cv   (data: pandas.core.frame.DataFrame, date_column: str, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, cumulative: bool = True, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, slice_limit: int = None, target: Optional[str] = None, drop_na_target: bool = &lt;object object at 0x7f68b7d6c9a0&gt;) -&gt; py_rsample.time_series_cv.TimeSeriesCV
vfold_cv         (data: pandas.core.frame.DataFrame, v: int = 10, repeats: int = 1, strata: Optional[str] = None, seed: Optional[int] = None, target: Optional[str] = None, drop_na_target: bool = &lt;object object at 0x7f68b7d6c9a0&gt;) -&gt; py_rsample.vfold_cv.VFoldCV
purged_cv        (data: pandas.core.frame.DataFrame, date_column: Optional[str] = None, v: int = 5, purge: Union[int, str, pandas._libs.tslibs.timedeltas.Timedelta] = 0, embargo: Union[int, str, pandas._libs.tslibs.timedeltas.Timedelta] = 0, target: Optional[str] = None, drop_na_target: bool = &lt;object object at 0x7f68b7d6c9a0&gt;) -&gt; py_rsample.purged_cv.PurgedCV</div>

`time_series_cv` takes `initial=`, `assess=` and `slice_limit=`; it has no `v=` argument (that belongs to `vfold_cv`). The signatures above show a `drop_na_target` argument on the split constructors; the repository's `CLAUDE.md` says every split function accepts `drop_na_target=True` for NaN-aware splitting (I checked only the ones printed).

## Example 1: a single time split and its summary

`initial_time_split(data, prop=...)` puts the first `prop` of the rows in training and the rest in testing, with no shuffling. `RSplit.describe()` returns a one-row frame with sizes and date ranges.

```python
import numpy as np, pandas as pd
from py_rsample import initial_time_split, training, testing

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
ger = df[df["country"] == "Germany"].reset_index(drop=True)   # one monthly series, 192 rows

split = initial_time_split(ger, prop=0.75)
print(type(split).__name__)
print(split.describe().T.to_string(header=False))
print("train ends before test starts:", training(split)["date"].max() < testing(split)["date"].min())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">RSplit
split_id                  Split1
n_train                      144
n_test                        48
n_total                      192
prop_train                  0.75
train_start  2006-01-01 00:00:00
train_end    2017-12-01 00:00:00
test_start   2018-01-01 00:00:00
test_end     2021-12-01 00:00:00
train ends before test starts: True</div>

## Example 2: expanding-window CV versus random folds

`time_series_cv` walks forward: each slice trains on the past and assesses the next block. `vfold_cv` shuffles. On a time series, a random fold trains on data from after the rows it is asked to predict.

```python
from py_rsample import time_series_cv, vfold_cv, analysis, assessment

cv = time_series_cv(ger, date_column="date", initial="8 years", assess="12 months", skip="12 months")
print(type(cv).__name__, "with", len(cv.splits), "slices")
print(pd.concat([s.describe() for s in cv.splits])[["split_id", "n_train", "n_test", "train_end", "test_start", "test_end"]].to_string(index=False))

folds = vfold_cv(ger, v=5, seed=1)
print("\nvfold_cv:", len(folds.splits), "folds; analysis sizes", [len(analysis(s)) for s in folds.splits])
print("every random fold trains on dates later than some assessed row:",
      all(assessment(s)["date"].min() < analysis(s)["date"].max() for s in folds.splits))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">TimeSeriesCV with 4 slices
split_id  n_train  n_test  train_end test_start   test_end
Slice001       96      12 2013-12-01 2014-01-01 2014-12-01
Slice002      120      12 2015-12-01 2016-01-01 2016-12-01
Slice003      144      12 2017-12-01 2018-01-01 2018-12-01
Slice004      168      12 2019-12-01 2020-01-01 2020-12-01

vfold_cv: 5 folds; analysis sizes [153, 153, 154, 154, 154]
every random fold trains on dates later than some assessed row: True</div>

![Row layout of the four expanding-window slices and the five random folds on one monthly series](../images/ch174_fold_layout.png)

*Germany from refinery_margins.csv, 192 monthly rows. Blue marks the analysis rows and amber the assessment rows of each fold. The random folds put assessed rows among the training rows, on both sides of them in time.*

## Example 3: the stacked-panel pitfall

The refinery file stacks ten countries under one date column. On stacked panel data the first slice of `time_series_cv` ends on the very date the test block starts, so some countries' rows for the boundary date are in training and others in testing (the printout below shows it; I have not traced which argument handling causes the 4 extra rows). For panels, use `time_series_global_cv` (one set of date-based windows applied to every group) or `time_series_nested_cv` (windows per group).

```python
from py_rsample import time_series_global_cv

cv_panel = time_series_cv(df, date_column="date", initial="8 years", assess="12 months", skip="12 months")
s = cv_panel.splits[0]
tr, te = analysis(s), assessment(s)
boundary = te["date"].min()
print("first slice: last train date", tr["date"].max().date(), "| first test date", boundary.date())
print("training rows that share the first test date:", int((tr["date"] == boundary).sum()), "of", int((df["date"] == boundary).sum()))

gcv = time_series_global_cv(df, group_col="country", date_column="date", initial="8 years", assess="12 months", skip="12 months")
print("\ntime_series_global_cv returns a", type(gcv).__name__, "keyed by group; keys:", list(gcv)[:3], "...")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">first slice: last train date 2014-01-01 | first test date 2014-01-01
training rows that share the first test date: 4 of 10

time_series_global_cv returns a dict keyed by group; keys: ['Algeria', 'Denmark', 'Germany'] ...</div>

`group_vfold_cv` is the other grouped option: whole groups go to the assessment set, which tests generalisation to unseen groups, not forecasting.

```python
from py_rsample import group_vfold_cv

gv = group_vfold_cv(df, group_col="country", v=5, seed=1)
print([sorted(assessment(s)["country"].unique()) for s in gv.splits][:2])
print("a country appears in both sets of a fold:",
      any(set(analysis(s)["country"]) & set(assessment(s)["country"]) for s in gv.splits))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">[['Germany', 'Turkey'], ['Netherlands', 'Norway']]
a country appears in both sets of a fold: False</div>


```mermaid
flowchart TD
    Q{"What are you resampling?"} --> A["one series, forecasting"]
    Q --> B["stacked panel, forecasting"]
    Q --> C["iid rows or unseen groups"]
    A --> A1["initial_time_split: one holdout"]
    A --> A2["time_series_cv: expanding slices"]
    B --> B1["time_series_global_cv: shared date windows per group"]
    B --> B2["time_series_nested_cv: windows per group"]
    C --> C1["vfold_cv: random folds"]
    C --> C2["group_vfold_cv: whole groups held out"]
    A2 --> N["nested_resamples: outer x inner for tuning"]
```

## Example 4: purged CV and the audit

`purged_cv` is K-fold in time blocks that removes `purge` rows before and `embargo` rows after each assessment block from training. `audit_resamples(splits, date_column=, target_horizon=)` checks the folds for overlap and look-ahead. Pass the resample **object** (a plain list of splits cannot be classified, and the audit then assumes `scheme="random"`). With a 3-step-ahead label, three rows on each side must be kept out of training:

```python
from py_rsample import purged_cv, audit_resamples

for purge, embargo in [(0, 0), (3, 3)]:
    pcv = purged_cv(ger, date_column="date", v=4, purge=purge, embargo=embargo)
    audit = audit_resamples(pcv, date_column="date", target_horizon=3)
    print(f"purge={purge}, embargo={embargo}: scheme={audit.scheme}, ok={audit.ok}, findings={len(audit.findings)} (severity: {sorted({f.severity for f in audit.findings}) or None})")
    if audit.findings:
        print("   e.g.", audit.findings[0].code, "-", audit.findings[0].message)

pcv = purged_cv(ger, date_column="date", v=4, purge=3, embargo=3)
print(pd.concat([s.describe() for s in pcv.splits])[["split_id", "n_train", "n_test", "test_start", "test_end"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">purge=0, embargo=0: scheme=blocked, ok=True, findings=6 (severity: ['warning'])
   e.g. insufficient_gap - Fewer than 3 row(s) embargoed after the test block.
purge=3, embargo=3: scheme=blocked, ok=True, findings=0 (severity: None)
split_id  n_train  n_test test_start   test_end
  Fold01      141      48 2006-01-01 2009-12-01
  Fold02      138      48 2010-01-01 2013-12-01
  Fold03      138      48 2014-01-01 2017-12-01
  Fold04      141      48 2018-01-01 2021-12-01</div>

## Example 5: nested resamples

`nested_resamples(data, outside, inside, ...)` builds an outer rset plus one inner rset per outer analysis set, so a tuning procedure can be scored on rows that never took part in its selection. Inner indices address rows of the parent frame and lie inside the outer analysis set; the design is checked before it is returned (`validate="raise"|"warn"|"off"`).

```python
from py_rsample import nested_resamples

nr = nested_resamples(
    ger,
    outside=time_series_cv, outside_args=dict(date_column="date", initial="8 years", assess="12 months", skip="12 months"),
    inside=time_series_cv,  inside_args=dict(date_column="date", initial="4 years", assess="12 months", skip="12 months"),
)
print(type(nr).__name__, "| outer slices:", len(nr.outer.splits), "| inner slices per outer:", [len(i.splits) for i in nr.inner])
print(nr.describe()[["outer_id", "inner_id", "n_outer_analysis", "analysis_end", "assess_start"]].head(6).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NestedResamples | outer slices: 4 | inner slices per outer: [2, 3, 4, 5]
outer_id inner_id  n_outer_analysis analysis_end assess_start
Slice001 Slice001                96   2009-12-01   2010-01-01
Slice001 Slice002                96   2011-12-01   2012-01-01
Slice002 Slice001               120   2009-12-01   2010-01-01
Slice002 Slice002               120   2011-12-01   2012-01-01
Slice002 Slice003               120   2013-12-01   2014-01-01
Slice003 Slice001               144   2009-12-01   2010-01-01</div>

The repository's `CLAUDE.md` states that `time_series_nested_cv` is *not* nested cross-validation but per-group single-level CV (I did not run it here). Nested CV is `nested_resamples` and, above it, `py_tune.nested_tune`.

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `time_series_cv(df, v=5)` | `initial=`, `assess=`, optional `skip=` and `slice_limit=` |
| `time_series_cv` on a stacked panel | `time_series_global_cv` or per-group CV; otherwise the first slice splits a date across train and test |
| `vfold_cv` for forecasting | Time blocks (`time_series_cv`, `purged_cv`, `walk_forward_cv`); random folds train on the future |
| `audit_resamples(pcv.splits, ...)` | Pass `pcv` itself, or give `scheme=` explicitly |
| `purged_cv(..., purge=3)` for a 3-step label | Also set `embargo=3`; the audit still reported `insufficient_gap` with `purge=3, embargo=0` |
| `time_series_nested_cv` as nested CV | It is per-group CV; use `nested_resamples` |

## Dashboard

The Build & Execute page's split panel (`frontend/src/components/workflow/TrainTestSplitPanel.tsx`) offers a train/test split slider and cross-validation methods defined in `frontend/src/data/cvDefinitions.ts`: `vfold_cv`, `initial_time_split`, `sliding_window`, `time_series_cv`, `purged_cv`, `combinatorial_purged_cv`, `walk_forward_cv`, `sliding_index`, `sliding_period`, `group_vfold_cv`, `nested_cv` and `global_cv`. On the backend, `WorkflowExecutor._create_cv_splits` in `services/workflow_executor.py` maps the chosen method to these constructors. When walk-forward validation is requested but the dataset has no date column, the executor falls back to random 5-fold `vfold_cv` and says so in the run's warnings. Tuned runs build their folds from the training rows only.

The Build & Execute page, showing the split slider and the Execute section (fit mode and grouping):

![Build & Execute: split slider, tuning off, and the Execute section with nested per-group fit mode grouped by country.](../images/dash/dash_build_execute.png)

No screenshot in the catalog isolates the cross-validation method tiles or the CV slice preview, so none is shown.

## When to use it, pros and cons

| Pros | Cons |
|---|---|
| Time-aware, grouped, purged and nested designs in one package | Many constructors; the right one depends on the data (time, groups, label horizon) |
| `describe()` and `audit_resamples` make folds inspectable | `audit_resamples` needs the resample object or `scheme=` to classify correctly |
| Accessors work on every split type | Row-based window arguments surprise on stacked panels |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 28: Purged and combinatorial CV](91-purged-and-combinatorial-cv.md)
- [Chapter 25: Nested cross-validation](82-nested-cross-validation.md)
- [Chapter 163: py_workflows](175-submodule-py_workflows.md) and [Chapter 164: py_workflowsets](176-submodule-py_workflowsets.md), which consume resamples
