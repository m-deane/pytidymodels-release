# Chapter 76: Meta Selectors

Eight steps that combine, route or wrap other selectors: two-stage chaining, an aggregator over prepared steps, a named-method ensemble, screening then refining, model-type routing, grouped selection for panels, monotonic selection and regime-aware selection. The chapter closes with the final count.

## Learning Objectives

- Chain and combine selectors and read the vote counts
- Know that `step_select_aggregator` needs prepared steps with a selected-feature list
- Use `step_select_ensemble` for a one-step consensus
- Use `step_select_grouped` on a panel
- Reproduce the final count of 78

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Meta selectors** (8 steps). The page describes it as: "Combine or chain other selection methods." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: the 300-row frame from Chapter 71, a three-store panel for `step_select_grouped`, and the monthly frame for `step_select_regime_aware`.

## The 8 steps

### `step_select_two_stage`

Runs selector `first`, bakes its result, then runs selector `second` on what remains.

- **When to use:** A cheap filter followed by an expensive ranker.
- **Pros:** Names a common pattern.
- **Cons:** Order matters: the first stage decides which of a collinear pair survives.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

from py_recipes.steps.advanced_selection import StepVif
from py_recipes.steps.lasso_selection import StepSelectLasso

rec = recipe(df, "y ~ .").step_select_two_stage(StepVif(threshold=5.0), StepSelectLasso(outcome="y", top_n=2))
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x2', 'x3']
```

Both arguments are step objects, not strings. Stage one is `step_vif`, which does not read the outcome.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; marked `heavy`; no per-column score chart (kept and dropped lists only); `first` is a step object chosen from a list (step_zv, step_nzv, step_lincomb, step_filter_missing, step_vif, step_select_variance_threshold, step_select_stationary, step_select_seasonal...); `second` is a step object chosen from a list (step_zv, step_nzv, step_lincomb, step_filter_missing, step_vif, step_select_variance_threshold, step_select_stationary, step_select_seasonal...).

### `step_select_aggregator`

Combines the selections of steps you have already prepared, by voting, weighted voting or rank.

- **When to use:** You have run several selectors and want a consensus.
- **Pros:** Transparent vote counts.
- **Cons:** Steps must be prepared and expose a selected-feature list.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

from py_recipes.steps.lasso_selection import StepSelectLasso
from py_recipes.steps.filter_supervised import StepFilterRfImportance, StepFilterAnova

lasso = StepSelectLasso(outcome="y").prep(df)
rf = StepFilterRfImportance(outcome="y", top_n=3, random_state=0).prep(df)
anova = StepFilterAnova(outcome="y", top_n=3).prep(df)

rec = recipe(df, "y ~ .").step_select_aggregator(outcome="y", steps=[lasso, rf, anova], aggregation="voting", min_votes=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_vote_counts:", {k: round(float(v), 3) for k, v in step._vote_counts.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_vote_counts: {'x2': 3.0, 'x1': 3.0, 'x3': 2.0}
```

The aggregator reads a prepared step's selected-feature list. A prepared `StepSelectCorr` has none, so the aggregator skipped it with a warning when I tried it.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; marked `heavy`; score chart: votes (higher); `steps` is a steps object chosen from a list (step_vif, step_select_corr_cluster, step_filter_anova, step_filter_rf_importance, step_filter_mutual_info, step_pvalue, step_select_probe, step_select_lofo...).

### `step_select_ensemble`

Runs several named methods itself (`lasso`, `ridge`, `elastic_net`, `rf_importance`, `mutual_info`, `correlation`, `anova`, `variance`) and combines them.

- **When to use:** A one-step consensus without building each step.
- **Pros:** No need to prepare steps yourself.
- **Cons:** Fixed list of method names.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_ensemble(outcome="y", methods=["correlation", "lasso", "rf_importance"], aggregation="voting", min_votes=2, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_aggregated_scores:", {k: round(float(v), 3) for k, v in step._aggregated_scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_aggregated_scores: {'x1': 3.0, 'x2': 3.0, 'x3': 2.0, 'x4': 0.0, 'x5': 0.0, 'x6': 1.0}
```

Method names are strings from a fixed list; `"random_forest"` raised `ValueError` and listed the valid names.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; marked `heavy`; score chart: aggregated score (higher).

### `step_select_screening`

Two-stage selection: a fast screen keeps `screening_top_n` columns, then a refined method picks the final set.

- **When to use:** Thousands of candidate columns.
- **Pros:** Makes an expensive method affordable.
- **Cons:** A screen that misses a feature cannot be undone later.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_screening(outcome="y", screening_method="correlation", screening_top_n=4, refined_method="lasso", refined_top_n=2, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_refined_scores:", {k: round(float(v), 3) for k, v in step._refined_scores.items()})
```

```text
kept: ['x1', 'x2']
_refined_scores: {'x3': 0.0, 'x1': 1.926, 'x2': 1.377, 'x6': 0.314}
```

You must give `refined_top_n` or `refined_threshold`, else it raises `ValueError`.

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; score chart: refined score (higher).

### `step_select_for_model`

Routes to a selection strategy suited to the downstream model type (VIF and stationarity for linear models, importance for trees).

- **When to use:** You do not want to choose a method per model.
- **Pros:** Model-aware default.
- **Cons:** A fixed policy; the routing is not a substitute for checking the result.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_for_model(outcome="y", model_type="linear_reg", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_selection_info:", step._selection_info)
```

```text
kept: ['x2', 'x3', 'x4', 'x5', 'x6']
_selection_info: {'vif_removed': ['x1']}
```

For `linear_reg` the route removed `x1` by VIF, the true driver, and kept its copy `x3`: the usual pitfall of an outcome-blind VIF step. It kept five columns even with `top_n=3`; I did not check which model types apply `top_n`.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_grouped`

Two-phase selection for panel data: select globally across groups, then optionally prune per group.

- **When to use:** Panel data where stacking rows would let big groups dominate.
- **Pros:** Group-aware selection.
- **Cons:** Needs a group column; the per-group `local_step` path raised warnings in my test.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x3, x4 = rng.normal(size=(4, n))
df = pd.DataFrame({
    "store": np.repeat(["a", "b", "c"], n // 3),
    "x1": x1, "x2": x2, "x3": x3, "x4": x4,
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

from py_recipes.steps.feature_selection import StepSelectCorr

rec = recipe(df, "y ~ .").step_select_grouped(outcome="y", group_col="store", global_step=StepSelectCorr(outcome="y", method="outcome", threshold=0.3), min_global_features=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['store', 'x1', 'x2']
```

With `min_global_features` left at its default 3, the global step returned two features and the step fell back to all candidates (it warned). Setting it to 2 gave the result shown. I also tried `local_step=StepSelectLasso(...)`: each group's prep raised a `ValueError` ("truth value of a Series is ambiguous") that the step turned into a warning and kept the global set. I have not diagnosed that.

**Dashboard.** not runnable here (needs a group column: choose one under Column roles); 4 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only); `global_step` is a step object chosen from a list (step_select_corr, step_select_corr_cluster, step_select_fold_aware_importance).

### `step_select_monotonic`

Keeps features whose Spearman-type monotonic relation with the outcome exceeds `threshold`, optionally in a required direction.

- **When to use:** A model that should respect a monotone relationship.
- **Pros:** Rank-based, so robust to outliers and monotone nonlinearity.
- **Cons:** Blind to non-monotone effects.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4, "x5": x5, "x6": x6,
})
df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_monotonic(outcome="y", threshold=0.5)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_monotonicity_scores:", {k: round(float(v), 3) for k, v in step._monotonicity_scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_monotonicity_scores: {'x1': 0.776, 'x2': -0.525, 'x3': 0.783, 'x4': 0.023, 'x5': -0.058, 'x6': 0.19}
```

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; score chart: monotonicity score (magnitude).

### `step_select_regime_aware`

Detects regimes (by default from rolling volatility), selects features inside each regime, then aggregates.

- **When to use:** Relationships that differ between calm and turbulent periods.
- **Pros:** Selection that is aware of regime changes.
- **Cons:** Regime detection is itself a modelling choice.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_regime_aware(outcome="y", n_regimes=2, top_n_per_regime=2, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['driver', 'trend']
```

The data have no designed regime change, and the two detected regimes picked the same two columns (`trend`, `driver`). The per-regime scores are almost identical (`trend` 0.38 and 0.37).

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; this step publishes scores per regime, not one score per column.

## The classes behind `step_select_auto` and `step_predictor_retain`

Both methods build exported classes, `StepSelectAuto` and `StepPredictorRetain`. `step_select_auto` is the blended-score selector documented in the supervised-filters chapter; `step_predictor_retain` is the rule form of the same idea. As meta-selectors they sit between the single filters and the voting steps above: `StepSelectAuto` combines scores with desirability ramps, and `StepPredictorRetain` lets you write the combination yourself.

| Class | Key parameters (from `inspect.signature`) |
|---|---|
| `StepSelectAuto` | `scores`, `top_n`, `prop_terms` (used when `top_n` is unset), `desirability` (per-score `goal`/`low`/`high`/`target`/`exponent`/`weight`), `outcome` |
| `StepPredictorRetain` | `expression` (boolean over filter-score names), `score_options`, `outcome` |

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
d = pd.DataFrame({"x1": x1, "x2": x2, "x3": x1 + rng.normal(scale=0.05, size=n), "x4": x4})
d["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

auto = recipe(d, "y ~ .").step_select_auto(outcome="y", top_n=2)
rule = recipe(d, "y ~ .").step_predictor_retain(expression="cor_pearson > 0.3", outcome="y")
print(type(auto.steps[-1]).__name__, list(auto.prep(d).bake(d).columns))
print(type(rule.steps[-1]).__name__, list(rule.prep(d).bake(d).columns))
```

```text
StepSelectAuto ['x1', 'x3', 'y']
StepPredictorRetain ['x1', 'x2', 'x3', 'y']
```

`top_n=2` forced the blend to pick two columns and it chose the pair `x1`, `x3`, which are near-copies and drop `x2`; the rule form kept three because nothing in `cor_pearson > 0.3` penalises redundancy.

## Final count

| Family | Chapter | Steps | Ran to completion | Raised ImportError |
|---|---|---|---|---|
| Unsupervised filters | 151 | 10 | 9 | 1 |
| Supervised filters | 152 | 16 | 14 | 2 |
| Importance and wrappers | 153 | 17 | 13 | 4 |
| Embedded and search | 154 | 7 | 6 | 1 |
| Time series and causal | 155 | 14 | 14 | 0 |
| Extraction and interactions | 156 | 6 | 4 | 2 |
| Meta selectors | 157 | 8 | 8 | 0 |
| **Total** | | **78** | **68** | **10** |

How it was counted: `Recipe` methods starting `step_select_` or `step_filter_` (60), plus the 16 named selectors, plus the 2 R-name aliases, giving 78 (Chapter 69 shows the code). The dashboard catalogue parses the same list and returns 78 rows. The Python-side examples ran on one install; on an install with the optional packages, the 10 that raised `ImportError` here would run.

## Where the dashboard's consensus comes from

The page's consensus is not a method of its own. It counts, per column, how many of the methods you ran kept it (a method that kept everything as a fallback casts no vote), and Apply keeps the columns kept by at least a majority of voting methods by default. That is the same idea as `step_select_ensemble` and `step_select_aggregator` above, but computed by the service on whatever methods you ticked, including ones the Python meta-selectors cannot wrap.

## Votes in one picture

`step_select_aggregator` runs no selection of its own. The figure shows the three selectors from its example and the vote count each column ends with.

![Two stacked panels. Top: a grid of three voters (lasso, rf importance, anova) against x1 to x6. Lasso keeps x1 and x2; rf importance and anova keep x1, x2 and x3. Bottom: vote totals, 3 for x1, 3 for x2, 2 for x3 and 0 for the rest, with a dashed line at the min_votes threshold of 2.](../images/ch157_vote_matrix.png)

*Voters `StepSelectLasso`, `StepFilterRfImportance(top_n=3)` and `StepFilterAnova(top_n=3)` on the seeded 300-row frame (seed 0), combined with `aggregation="voting", min_votes=2`.*

`x3`, the near copy of `x1`, survives on two votes. Raising `min_votes` to 3 would drop it, at the cost of also dropping any column that a single voter happens to miss.

```mermaid
flowchart TD
    A{"Situation"} -->|"cheap filter then expensive ranker"| B["step_select_two_stage, step_select_screening"]
    A -->|"already ran several selectors"| C["step_select_aggregator"]
    A -->|"one-step consensus"| D["step_select_ensemble"]
    A -->|"one recipe for several model types"| E["step_select_for_model"]
    A -->|"panel data"| F["step_select_grouped"]
    A -->|"monotone relationship or regimes"| G["step_select_monotonic, step_select_regime_aware"]
```
