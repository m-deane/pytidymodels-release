# Chapter 75: Extraction and Interaction Steps

Six steps that build or detect derived features rather than only dropping columns: SAFE and SAFE v2 (surrogate-based change points), EIX (interactions read from boosted trees), splitwise (threshold encodings), sliced inverse regression, and Friedman's H-statistic.

## Learning Objectives

- Run EIX, splitwise, SIR and the H-statistic and read what they add
- Explain that these steps change the shape of the feature set
- Know the deprecation of `step_safe`
- Know that SAFE needs `ruptures` (and `kneed` for the old name)

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Extraction and interactions** (6 steps). The page describes it as: "Build or detect derived features and interactions." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: the 300-row frame from Chapter 71.

## The 6 steps

### `step_safe`

Deprecated wrapper: constructs `step_safe_v2`. Surrogate Assisted Feature Extraction turns a fitted surrogate's response curves into change-point dummies.

- **When to use:** Prefer `step_safe_v2`.
- **Pros:** Interpretable binned features.
- **Cons:** Deprecated; needs `ruptures` and `kneed`.
- **Supervised (needs the outcome):** yes. **Optional package:** `ruptures`, `kneed`.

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

from sklearn.ensemble import GradientBoostingRegressor

surrogate = GradientBoostingRegressor(random_state=0)

rec = recipe(df, "y ~ .").step_safe(surrogate_model=surrogate, outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: step_safe_v2 requires the 'ruptures' package. Install it with: pip install ruptures
```

Needs `ruptures` and `kneed`, which are not installed here. The run raised the error from `step_safe_v2`.

**Dashboard.** not runnable here (needs the optional packages 'ruptures' and 'kneed', which are not installed); 8 parameters in its Parameters disclosure; marked `heavy`; this step scores the features it derives, not the input columns; `surrogate_model` is a estimator object chosen from a list.

### `step_safe_v2`

Fits the (unfitted) surrogate in `prep()`, finds change points in each feature's partial response, and builds dummy or linear features from them.

- **When to use:** A transparent model that keeps a black box's nonlinearity.
- **Pros:** Selection and feature construction together.
- **Cons:** Needs `ruptures`; adds many columns.
- **Supervised (needs the outcome):** yes. **Optional package:** `ruptures`.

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

from sklearn.ensemble import GradientBoostingRegressor

surrogate = GradientBoostingRegressor(random_state=0)

rec = recipe(df, "y ~ .").step_safe_v2(surrogate_model=surrogate, outcome="y", top_n=4)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: step_safe_v2 requires the 'ruptures' package. Install it with: pip install ruptures
```

Needs `ruptures`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'ruptures', which is not installed); 9 parameters in its Parameters disclosure; marked `heavy`; this step scores the features it derives, not the input columns; `surrogate_model` is a estimator object chosen from a list.

### `step_eix`

EIX: reads an XGBoost or LightGBM model's tree structure to rank variables and detect interactions, and can add interaction columns.

- **When to use:** A boosted model is the end goal and you want its interactions.
- **Pros:** Uses the trees' own gain statistics.
- **Cons:** Needs a fitted boosted model; adds interaction columns.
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

from xgboost import XGBRegressor

tree = XGBRegressor(n_estimators=50, max_depth=3, random_state=0)
tree.fit(df.drop(columns="y"), df["y"])

rec = recipe(df, "y ~ .").step_eix(tree_model=tree, outcome="y", top_n=4)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
# no reader for @eix
```

```text
kept: ['x3', 'x2', 'x1', 'x6']
```

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; score chart: sum of gain (higher); `tree_model` is a estimator object chosen from a list.

### `step_splitwise`

Encodes each numeric predictor as linear, a single-split dummy, or a double-split dummy, chosen by a shallow tree and an information criterion.

- **When to use:** Linear models that should capture thresholds.
- **Pros:** Transparent encodings; decides per column.
- **Cons:** Replaces columns, so the feature set changes shape.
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

rec = recipe(df, "y ~ .").step_splitwise(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_decisions:", step._decisions)
```

```text
kept: ['x1', 'x2', 'x3', 'x6', 'x4_between_m0p3330_m0p0042', 'x5_ge_m1p0279']
_decisions: {'x1': 'linear', 'x2': 'linear', 'x3': 'linear', 'x4': 'double_split', 'x5': 'single_split', 'x6': 'linear'}
```

The `_decisions` output shows `x4` and `x5`, both pure noise, received split encodings (`x4_between_...`, `x5_ge_...`): the criterion accepted splits on noise, so those columns survive as dummies.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; this step records a split decision per column, not a score.

### `step_sir`

Sliced Inverse Regression: supervised dimension reduction into a few directions.

- **When to use:** Wide predictors with a low-dimensional signal.
- **Pros:** Supervised, unlike PCA.
- **Cons:** Outputs new axes (`SIR_1`, ...), not original columns.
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

rec = recipe(df, "y ~ .").step_sir(outcome="y", n_directions=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['SIR_1', 'SIR_2']
```

This step does not select columns. It replaces them with `SIR_1` and `SIR_2`. It is catalogued with selection because it is supervised and shrinks the feature set.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; this step replaces the inputs with projections; it scores no input column.

### `step_h_stat`

Estimates Friedman's H-statistic between predictor pairs and adds interaction columns for the strongest pairs.

- **When to use:** Looking for interactions to hand to a linear model.
- **Pros:** Measures interaction strength directly.
- **Cons:** Quadratic in the number of predictors; adds columns.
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

rec = recipe(df, "y ~ .").step_h_stat(outcome="y", top_n=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
top = sorted(step._h_statistics.items(), key=lambda kv: -kv[1])[:3]
print("strongest pairs:", [(p, round(float(v), 3)) for p, v in top])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x1_x_x3', 'x2_x_x3', 'x1_x_x2']
strongest pairs: [(('x1', 'x3'), 0.2), (('x2', 'x3'), 0.141), (('x1', 'x2'), 0.133)]
```

The step adds `x1_x_x3`, `x2_x_x3` and `x1_x_x2` while keeping the originals.

**Dashboard.** runnable on this install; 7 parameters in its Parameters disclosure; this step scores pairs of columns (interaction strength), not single columns.

## What SIR and the H statistic report

Two of the steps expose numbers worth reading. `step_sir` replaces the columns with two projection directions; the matrix of loadings says which columns each one uses. `step_h_stat` ranks column pairs by Friedman's H.

![Two panels on the shared six-column frame. Left: heatmap of step_sir loadings for x1 to x6 on SIR_1 and SIR_2; SIR_2 loads strongly and with opposite signs on x1 and x3 and weakly on the rest. Right: bars of the eight largest H statistics, led by x1 x x3 at about 0.20, then x2 x x3 and x1 x x2 at about 0.14 and 0.13.](../images/ch156_sir_hstat.png)

*`_projection_matrix` from `step_sir(outcome="y")` and `_h_statistics` from `step_h_stat(top_n=5)`, on the seeded 300-row frame (seed 0; `x3` is a near copy of `x1`).*

The large `x1` by `x3` interaction is not a real one: the data have none. It appears because the fitted model splits the credit between two near-identical columns, so the H statistic is high for that pair. Read H values after removing near-copies, or treat a pair of copies as a warning rather than a feature to add.

```mermaid
flowchart TD
    A{"Goal"} -->|"transparent model with the nonlinearity"| B["step_safe_v2"]
    A -->|"interactions from a boosted model"| C["step_eix"]
    A -->|"thresholds for a linear model"| D["step_splitwise"]
    A -->|"wide predictors, low-dimensional signal"| E["step_sir"]
    A -->|"interactions to hand to a linear model"| F["step_h_stat"]
```
