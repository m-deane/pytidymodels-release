# Chapter 70: Unsupervised Filters

Ten steps that drop columns using only the columns themselves: constants, near-constants, exact dependence, missingness, collinearity, drift, stationarity, seasonality and domain rules. None of them needs the outcome to choose columns (`step_vif` accepts an optional outcome argument).

## Learning Objectives

- Run each of the ten unsupervised steps and read what it dropped
- Explain why `step_zv` keeps a two-valued column that `step_nzv` removes
- Say why an outcome-blind step such as `step_vif` can drop the better of two collinear columns
- Use time-series filters (`step_select_stationary`, `step_select_seasonal`) and know their threshold scales
- Know that `step_select_psi` needs `feature_engine`

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Unsupervised filters** (10 steps). The page describes it as: "Drop columns on their own properties (no outcome needed): constant, collinear, mostly missing." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: a frame with a constant column, a near-constant one, an exact linear combination (`x2_twice = 2 * x2`), a near copy (`x3` of `x1`) and a 60% missing column. The time-series steps use a monthly frame with a lead column, a noise column, a random walk and a seasonal column.

## The 10 steps

### `step_zv`

Drops columns that hold a single value on the training rows.

- **When to use:** First step of any recipe.
- **Pros:** Free and deterministic.
- **Cons:** Misses near-constant columns.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_zv()
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'almost_const', 'x2_twice', 'sparse']
```

`const` is dropped. `almost_const` survives because it takes two values, which is why `step_nzv` exists.

**Dashboard.** runnable on this install; no editable parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_nzv`

Drops columns where one value dominates (`freq_cut`) and few distinct values exist (`unique_cut`).

- **When to use:** After `step_zv`, before any model.
- **Pros:** Cheap, catches rare-flag columns.
- **Cons:** Rule-of-thumb cut-offs; can drop a rare but real signal.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_nzv()
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'x2_twice', 'sparse']
```

Both `const` and `almost_const` go. The cut-offs (`freq_cut=19.0`, `unique_cut=10.0`) follow the R `recipes` defaults.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_lincomb`

Finds columns that are exact linear combinations of others and drops enough of them to restore full rank.

- **When to use:** Before OLS, GLM or anything that inverts X'X.
- **Pros:** Removes exact rank deficiency.
- **Cons:** Only exact (to `threshold`) dependence; says nothing about near-collinearity.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

df = df.drop(columns="sparse")
rec = recipe(df, "y ~ .").step_lincomb()
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'const', 'almost_const']
```

`x2_twice` is `2 * x2` exactly, and it is the one removed. The `sparse` column holds NaN, so the example drops it first. Left in, `sparse` makes the step drop the 191 rows with NaN before it analyses dependence (it warns), which is why the example removes it.

**Dashboard.** runnable on this install; 1 parameter in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_missing`

Drops columns whose share of missing values exceeds `threshold`.

- **When to use:** Before imputation, to avoid imputing a column that is mostly empty.
- **Pros:** Trivial to explain and audit.
- **Cons:** Does not ask whether missingness is informative.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_filter_missing(threshold=0.5)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'const', 'almost_const', 'x2_twice']
```

`sparse` has about 60% missing, above the 0.5 threshold, so it goes.

**Dashboard.** runnable on this install; 1 parameter in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_vif`

Drops predictors one at a time while any variance inflation factor exceeds `threshold`.

- **When to use:** Linear and GLM models where coefficients must be interpretable.
- **Pros:** Directly targets multicollinearity.
- **Cons:** Does not look at the outcome, so it can drop the better member of a pair.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

df = df.drop(columns=["const", "almost_const", "x2_twice", "sparse"])
rec = recipe(df, "y ~ .").step_vif(threshold=5.0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x4']
```

`x1` and `x3` are near copies and `x3` is the one that goes (the output lists `x1`, `x2`, `x4`). The step does not read `y`, so the survivor is not chosen for relevance. Chapter 68 discusses that pitfall.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_psi`

Drops features whose Population Stability Index between two halves of the data exceeds `threshold` (drift screen).

- **When to use:** Models that will be scored on data from a later period.
- **Pros:** Cheap drift screen.
- **Cons:** Needs `feature_engine`; compares halves, not a true train/serve split.
- **Supervised (needs the outcome):** no. **Optional package:** `feature_engine`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_psi(threshold=0.25)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ModuleNotFoundError: No module named 'feature_engine'
```

Needs `feature_engine`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'feature_engine', which is not installed); 3 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_variance_threshold`

Drops columns whose variance is at or below `threshold`.

- **When to use:** A scale-aware version of the near-zero-variance screen.
- **Pros:** One number to tune.
- **Cons:** Variance depends on units, so standardise or compare like with like.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({
    "x1": x1, "x2": x2,
    "x3": x1 + rng.normal(scale=0.1, size=n),  # near-copy of x1
    "x4": x4,
    "const": 1.0,                                # zero variance
    "almost_const": (rng.random(n) < 0.01) * 1.0,  # near-zero variance
    "x2_twice": 2 * x2,                          # exact linear combination
    "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),  # 60% missing
})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_select_variance_threshold(threshold=0.05)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'x2_twice', 'sparse']
```

At `threshold=0.05` the constant and near-constant columns go; columns of unit variance stay.

**Dashboard.** runnable on this install; 1 parameter in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_stationary`

Keeps series whose augmented Dickey-Fuller test rejects a unit root at `alpha`.

- **When to use:** Time-series features you will difference or model in levels.
- **Pros:** Removes random-walk regressors that create spurious fits.
- **Cons:** Unit-root tests have low power on short series; keeps what looks stationary, not what predicts.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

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

rec = recipe(df, "y ~ .").step_select_stationary()
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_pvalues:", {k: round(float(v), 3) for k, v in step._pvalues.items()})
```

```text
kept: ['driver', 'noise', 'season']
_pvalues: {'driver': 0.0, 'noise': 0.0, 'trend': 0.948, 'season': 0.025}
```

`trend` is a random walk and its ADF p-value is large, so it is dropped. The other columns reject a unit root.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; score chart: stationarity test p-value (lower).

### `step_select_seasonal`

Keeps features whose seasonal strength at `period` exceeds `threshold`.

- **When to use:** When you want only features carrying the calendar cycle.
- **Pros:** Quick seasonality screen.
- **Cons:** Keeps strong seasonality only; silent about trend or lead-lag.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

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

rec = recipe(df, "y ~ .").step_select_seasonal(period=12, threshold=5.0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_seasonal_strength:", {k: round(float(v), 3) for k, v in step._seasonal_strength.items()})
```

```text
kept: ['season']
_seasonal_strength: {'driver': 1.049, 'noise': 1.129, 'trend': 1.298, 'season': 23.585}
```

`season`, built from a 12-month sine, has a seasonal strength of about 24; the other columns sit near 1 to 1.3. With the default `threshold=0.1` every column passes (I ran that first), so the threshold has to be set for the scale of the score.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; score chart: seasonal strength.

### `step_select_domain_constraints`

Applies hard rules: keep named columns, remove forbidden ones, and (optionally) check monotonic signs.

- **When to use:** Last step, to enforce what the business insists on.
- **Pros:** Encodes domain knowledge explicitly.
- **Cons:** Overrides the statistics; a wrong rule is silently obeyed.
- **Supervised (needs the outcome):** no. **Optional package:** none beyond the base install.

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

rec = recipe(df, "y ~ .").step_select_domain_constraints(must_keep=["x4"], forbidden=["x5"])
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'x6']
```

`x4` is pure noise but is on `must_keep`, so the gate keeps it; `x5` is dropped because it is forbidden. This step has no outcome argument.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

## The filters side by side

Five of the steps above run on the same frame, so their keep decisions can be read as one grid. The frame is the one in the `step_zv` example. `step_vif` was run with `threshold=5.0` on a copy whose missing cells in `sparse` were filled with the column median, because a VIF needs complete data.

![Grid of five unsupervised filters against eight columns, with kept cells in teal and dropped cells in red. step_zv drops const; step_nzv drops const and almost_const; step_lincomb drops x2_twice; step_filter_missing drops sparse; step_vif drops x2 and x3.](../images/ch151_unsupervised_kept.png)

*Kept and dropped columns per filter, on the seeded 300-row frame from the `step_zv` example (seed 0).*

Each filter removes a different kind of defect, and none removes the others' targets. `step_vif` is the only one that touches the correlated trio, and it never sees `y`: it dropped `x2`, a true driver, and kept its exact copy `x2_twice`.

```mermaid
flowchart LR
    A["step_zv: one value"] --> B["step_nzv: near-constant"]
    B --> C["step_lincomb: exact combinations"]
    C --> D["step_filter_missing: mostly empty"]
    D --> E["impute what is left"]
    E --> F["step_vif: collinearity for linear models"]
```
