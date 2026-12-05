# Chapter 72: Importance and Wrappers

Seventeen steps that fit models and keep the columns the models rely on: SHAP, permutation, leave-one-out, Boruta, recursive elimination, knockoffs, stability selection and time-series-aware variants. They are slower than filters and honour the model's structure, including interactions.

## Learning Objectives

- Run model-based selectors and read their importances
- Explain why leave-one-feature-out and permutation importance mislead on correlated pairs
- Choose between plain, block, purged and fold-aware importance for time series
- Use stability selection and consensus Boruta to steady a noisy selector
- Know which steps need `shap`, `powershap`, `probatus`, `sage` or `knockpy`

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Importance and wrappers** (17 steps). The page describes it as: "Fit models and keep the columns they rely on. Slower; several are heavy." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Most examples use the same 300-row frame as Chapter 71. `step_select_ts_cv` uses the monthly frame from Chapter 70 and a `time_series_cv` object.

## The 17 steps

### `step_select_shap`

Fits `model` on time-ordered folds and keeps predictors by mean absolute SHAP value.

- **When to use:** Tree or linear models where attribution should match the fitted model.
- **Pros:** Model-specific, additive attributions.
- **Cons:** Needs `shap`; costs a model fit per fold; correlated columns share credit.
- **Supervised (needs the outcome):** yes. **Optional package:** `shap`.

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

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=50, random_state=0)

rec = recipe(df, "y ~ .").step_select_shap(outcome="y", model=model, top_n=3, cv_folds=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3']
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `The set_bad function will be deprecated in a future version. Use cmap.with_extremes(bad=...) or Colormap(bad=...) instead.`
- `The set_over function will be deprecated in a future version. Use cmap.with_extremes(over=...) or Colormap(over=...) instead.`
- `The set_under function will be deprecated in a future version. Use cmap.with_extremes(under=...) or Colormap(under=...) instead.`

Cross-validation here is the default `cv_type="timeseries"`, so the folds are ordered blocks of rows.

**Dashboard.** runnable on this install; 14 parameters in its Parameters disclosure; marked `heavy`; no per-column score chart (kept and dropped lists only); `model` is a estimator object chosen from a list.

### `step_select_permutation`

Scores each predictor by how much held-out error rises when it is shuffled, over time-ordered folds.

- **When to use:** Model-agnostic importance on held-out data.
- **Pros:** Works with any estimator; uses held-out rows.
- **Cons:** Shuffling a column breaks its link to correlated ones, which can mislead.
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

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=50, random_state=0)

rec = recipe(df, "y ~ .").step_select_permutation(outcome="y", model=model, top_n=3, n_repeats=5, cv_folds=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x3']
```

**Dashboard.** runnable on this install; 16 parameters in its Parameters disclosure; marked `heavy`; no per-column score chart (kept and dropped lists only); `model` is a estimator object chosen from a list.

### `step_select_lofo`

Leave-one-feature-out: refit without each feature and measure the change in held-out score.

- **When to use:** Small to medium feature sets where one fit per feature is affordable.
- **Pros:** Direct 'what do we lose without it' answer.
- **Cons:** One refit per feature per fold; a correlated pair each looks unimportant because the twin covers for it.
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

rec = recipe(df, "y ~ .").step_select_lofo(outcome="y", threshold=0.05, cv_folds=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_importances:", {k: round(float(v), 3) for k, v in step._importances.items()})
```

```text
kept: ['x2']
_importances: {'x1': -0.016, 'x2': 0.33, 'x3': -0.014, 'x4': -0.003, 'x5': -0.002, 'x6': -0.001}
```

`x1` and `x3` are near copies, so dropping either costs almost nothing and both score about zero (even slightly negative); only `x2` clears `threshold=0.05`. The true driver `x1` is lost, which is the standard weakness of leave-one-out importance with correlated columns. In earlier tries without `random_state` and with `top_n=3`, the ranking among the near-zero columns changed between runs, so use a threshold.

**Dashboard.** runnable on this install; 15 parameters in its Parameters disclosure; marked `heavy`; score chart: LOFO importance (higher).

### `step_boruta`

Boruta all-relevant selection: compares each feature's random-forest importance with shuffled shadow copies.

- **When to use:** You want every relevant feature, not a minimal set.
- **Pros:** Principled test against shadow features.
- **Cons:** Slow on wide data; all-relevant is a different goal from minimal.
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

rec = recipe(df, "y ~ .").step_boruta(outcome="y", max_iter=100, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("feature_ranks:", {k: round(float(v), 3) for k, v in step.feature_ranks.items()})
```

```text
kept: ['x2', 'x3']
feature_ranks: {'x1': 3.0, 'x2': 2.0, 'x3': 1.0, 'x4': 5.0, 'x5': 6.0, 'x6': 4.0}
```

Boruta confirmed `x2` and `x3` and not `x1` (ranks: `x3` 1, `x2` 2, `x1` 3). The near-duplicate pair competes for the same importance, so which of the two is confirmed is partly chance.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; marked `heavy`; score chart: Boruta rank (1 = confirmed) (lower).

### `step_rfe`

Recursive feature elimination: fit, drop the weakest, repeat until `n_features` remain.

- **When to use:** A fixed feature budget with a model that exposes coefficients or importances.
- **Pros:** Simple, well known.
- **Cons:** Needs the target count in advance; greedy.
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

rec = recipe(df, "y ~ .").step_rfe(outcome="y", n_features=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("feature_ranks:", {k: round(float(v), 3) for k, v in step.feature_ranks.items()})
```

```text
kept: ['x1', 'x2', 'x6']
feature_ranks: {'x1': 1.0, 'x2': 1.0, 'x3': 2.0, 'x4': 3.0, 'x5': 4.0, 'x6': 1.0}
```

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; marked `heavy`; score chart: RFE rank (1 = kept) (lower).

### `step_vip`

Variable Importance in Projection from a PLS model; keeps predictors whose VIP is at least `threshold`.

- **When to use:** Many correlated predictors where partial least squares is natural.
- **Pros:** Handles collinearity through latent components.
- **Cons:** Linear; the 1.0 threshold is a convention.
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

rec = recipe(df, "y ~ .").step_vip(outcome="y", threshold=1.0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("vip_scores:", {k: round(float(v), 3) for k, v in step.vip_scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
vip_scores: {'x1': 1.293, 'x2': 1.578, 'x3': 1.301, 'x4': 0.058, 'x5': 0.055, 'x6': 0.372}
```

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; score chart: VIP score (higher).

### `step_select_powershap`

PowerSHAP: repeated model fits, then a power-analysis hypothesis test on each feature's SHAP values versus a random feature.

- **When to use:** You want a statistical test around SHAP importance.
- **Pros:** Gives a significance decision, not just a rank.
- **Cons:** Optional dependency; many fits.
- **Supervised (needs the outcome):** yes. **Optional package:** `powershap`.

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

rec = recipe(df, "y ~ .").step_select_powershap(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: powershap not installed. Install with: pip install powershap
```

Needs `powershap`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'powershap', which is not installed); 3 parameters in its Parameters disclosure; marked `heavy`; no per-column score chart (kept and dropped lists only).

### `step_select_shaprfecv`

SHAP-based recursive elimination with cross-validation (probatus `ShapRFECV`).

- **When to use:** A model-aware elimination path with a CV-chosen size.
- **Pros:** Chooses the feature count by CV.
- **Cons:** Optional dependency; many fits.
- **Supervised (needs the outcome):** yes. **Optional package:** `probatus`.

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

rec = recipe(df, "y ~ .").step_select_shaprfecv(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: probatus not installed. Install with: pip install probatus
```

Needs `probatus`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'probatus', which is not installed); 11 parameters in its Parameters disclosure; marked `heavy`; no per-column score chart (kept and dropped lists only).

### `step_select_sage`

SAGE: Shapley additive global importance, attributing loss reduction across features, with an embargo option for time series.

- **When to use:** You want a global, loss-based Shapley importance.
- **Pros:** Accounts for feature interactions in the attribution.
- **Cons:** Optional dependency; needs an estimator.
- **Supervised (needs the outcome):** yes. **Optional package:** `sage`.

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

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=50, random_state=0)

rec = recipe(df, "y ~ .").step_select_sage(outcome="y", estimator=model)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_sage_values:", {k: round(float(v), 3) for k, v in step._sage_values.items()})
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: The 'sage-importance' library is required for StepSelectSAGE. Install with: pip install sage-importance
```

Needs `sage-importance`, which is not installed here. Without `estimator=` the step raises a ValueError naming it.

**Dashboard.** not runnable here (needs the optional package 'sage', which is not installed); 9 parameters in its Parameters disclosure; marked `heavy`; score chart: SAGE value (higher); `estimator` is a estimator object chosen from a list.

### `step_select_purged_background_shap`

SHAP importance where each fold's background data is purged of rows near the test block (time-series leakage guard).

- **When to use:** SHAP on autocorrelated data.
- **Pros:** Avoids background rows that leak the test period.
- **Cons:** Needs `shap`; slower than plain SHAP.
- **Supervised (needs the outcome):** yes. **Optional package:** `shap`.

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

rec = recipe(df, "y ~ .").step_select_purged_background_shap(outcome="y", n_features_to_select=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_importances:", {k: round(float(v), 3) for k, v in step._importances.items()})
```

```text
kept: ['x2', 'x3', 'x1']
_importances: {'x1': 0.66, 'x2': 1.122, 'x3': 0.996, 'x4': 0.071, 'x5': 0.084, 'x6': 0.313}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `The set_bad function will be deprecated in a future version. Use cmap.with_extremes(bad=...) or Colormap(bad=...) instead.`
- `The set_over function will be deprecated in a future version. Use cmap.with_extremes(over=...) or Colormap(over=...) instead.`
- `The set_under function will be deprecated in a future version. Use cmap.with_extremes(under=...) or Colormap(under=...) instead.`

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; marked `heavy`; score chart: mean |SHAP| (higher).

### `step_select_block_permutation`

Permutation importance that shuffles contiguous blocks, so autocorrelation is not destroyed.

- **When to use:** Time-series features where an i.i.d. shuffle would fool the test.
- **Pros:** Respects serial dependence; FDR-aware.
- **Cons:** Block size matters; more repeats cost time.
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

rec = recipe(df, "y ~ .").step_select_block_permutation(outcome="y", n_features_to_select=3, n_repeats=10, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_importances:", {k: round(float(v), 3) for k, v in step._importances.items()})
```

```text
kept: ['x3', 'x2', 'x1']
_importances: {'x1': 1.118, 'x2': 3.858, 'x3': 4.008, 'x4': 0.039, 'x5': 0.052, 'x6': 0.186}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `X has feature names, but RandomForestRegressor was fitted without feature names`

The importance values move by a few percent from run to run even with `random_state=0`, because the stationary-bootstrap block draw inside the step comes from `arch`, which does not take the step's seed. Reruns here gave `x3` between 4.0 and 4.3 and `x2` between 3.6 and 3.9. The kept set and the order of the three drivers did not change, so read the ranking, not the digits.

**Dashboard.** runnable on this install; 9 parameters in its Parameters disclosure; marked `heavy`; score chart: permutation importance (higher).

### `step_select_fold_aware_importance`

Computes importance with a leak guard: an inner CV or holdout so the importance never sees its own scoring rows.

- **When to use:** Selection that sits inside an outer resampling loop.
- **Pros:** Leakage-safe by construction.
- **Cons:** Costs an inner CV; method and guard are choices to make.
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

rec = recipe(df, "y ~ .").step_select_fold_aware_importance(outcome="y", n_features_to_select=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_importances:", {k: round(float(v), 3) for k, v in step._importances.items()})
```

```text
kept: ['x3', 'x2', 'x1']
_importances: {'x1': 0.18, 'x2': 0.468, 'x3': 0.531, 'x4': 0.002, 'x5': -0.002, 'x6': 0.013}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `X has feature names, but RandomForestRegressor was fitted without feature names`

**Dashboard.** runnable on this install; 12 parameters in its Parameters disclosure; marked `heavy`; score chart: importance (higher).

### `step_select_knockoff`

Model-X knockoff filter: builds synthetic knockoff features and selects with a controlled false discovery rate.

- **When to use:** You need an explicit FDR guarantee.
- **Pros:** Controls FDR rather than a score cut-off.
- **Cons:** Optional dependency; the guarantee rests on the knockoff assumptions.
- **Supervised (needs the outcome):** yes. **Optional package:** `knockpy`.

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

rec = recipe(df, "y ~ .").step_select_knockoff(outcome="y", fdr_level=0.1)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_knockoff_stats:", {k: round(float(v), 3) for k, v in step._knockoff_stats.items()})
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: knockpy is required for StepSelectKnockoff. Install with: pip install knockpy
```

Needs `knockpy`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'knockpy', which is not installed); 4 parameters in its Parameters disclosure; marked `heavy`; score chart: knockoff statistic (higher).

### `step_select_stability`

Stability selection: refit on many subsamples and keep features chosen in at least `threshold` of them.

- **When to use:** Noisy, high-variance selectors you want to steady.
- **Pros:** Selections that survive resampling.
- **Cons:** Many fits; frequency threshold is a tuning knob.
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

rec = recipe(df, "y ~ .").step_select_stability(outcome="y", threshold=0.8, n_bootstrap=30, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_selection_frequencies:", {k: round(float(v), 3) for k, v in step._selection_frequencies.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_selection_frequencies: {'x1': 1.0, 'x2': 1.0, 'x3': 1.0, 'x4': 0.0, 'x5': 0.0, 'x6': 0.0}
```

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; marked `heavy`; score chart: selection frequency (higher).

### `step_select_ts_stability`

Runs another selection step on rolling time-series folds and keeps features chosen in at least `frequency_threshold` of them.

- **When to use:** Wrap any selector to demand it holds up across time.
- **Pros:** Turns any selector into a stability test.
- **Cons:** `base_step` must be a step object, so the wrapped step's own cost multiplies by folds.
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

from py_recipes.steps.feature_selection import StepSelectCorr

rec = recipe(df, "y ~ .").step_select_ts_stability(outcome="y", base_step=StepSelectCorr(outcome="y", method="outcome", threshold=0.3), initial=100, assess=40, cv_folds=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("selection_frequencies:", {k: round(float(v), 3) for k, v in step.selection_frequencies.items()})
```

```text
kept: ['x1', 'x2', 'x3']
selection_frequencies: {'x1': 1.0, 'x2': 1.0, 'x3': 1.0, 'x4': 0.0, 'x5': 0.0, 'x6': 0.0}
```

`base_step` takes a step object (passing a dict raised `TypeError` when I tried it).

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; marked `heavy`; score chart: selection frequency (higher); `base_step` is a step object chosen from a list (step_vif, step_select_corr, step_select_corr_cluster, step_filter_anova, step_filter_rf_importance, step_filter_mutual_info, step_pvalue, step_select_probe...).

### `step_select_ts_cv`

Computes importance fold by fold on the exact time-series CV object you supply, then averages.

- **When to use:** Selection must line up with the outer CV's folds.
- **Pros:** Same folds as the model validation.
- **Cons:** You must build and pass a CV object.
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

from py_rsample import time_series_cv

cv = time_series_cv(df, date_column="date", initial=120, assess=30, skip=30)

rec = recipe(df, "y ~ .").step_select_ts_cv(outcome="y", cv=cv, importance_method="f_regression", n_features_to_select=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_mean_importances:", {k: round(float(v), 3) for k, v in step._mean_importances.items()})
```

```text
kept: ['season', 'driver']
_mean_importances: {'driver': 0.479, 'noise': 0.18, 'trend': 0.054, 'season': 2.971}
```

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; score chart: mean fold importance (higher); `cv` is a cv object chosen from a list.

### `step_select_consensus_boruta`

Runs Boruta several times on subsamples and keeps features confirmed in at least `consensus_threshold` of runs.

- **When to use:** A steadier all-relevant answer than one Boruta run.
- **Pros:** Reduces run-to-run variation.
- **Cons:** n_runs times the cost of Boruta.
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

rec = recipe(df, "y ~ .").step_select_consensus_boruta(outcome="y", n_runs=5, max_iter=50, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_selection_frequencies:", {k: round(float(v), 3) for k, v in step._selection_frequencies.items()})
```

```text
kept: ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
_selection_frequencies: {'x1': 1.0, 'x2': 1.0, 'x3': 1.0, 'x4': 1.0, 'x5': 1.0, 'x6': 1.0}
```

Every column has selection frequency 1.0, including the pure-noise `x4` and `x5`. I did not investigate why; with `max_iter=50` and `n_runs=5` this is what the step returned. Compare `step_boruta` above, which kept two columns.

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; marked `heavy`; score chart: selection frequency (higher).

## Importance steps side by side

Three of the steps above publish an `_importances` mapping on the same frame (`x3` is a near copy of `x1`; `x1`, `x2` and `x6` drive `y`), so they can be compared directly:

![Grouped bars of importance for x1 to x6 under leave-one-feature-out, block permutation and fold-aware importance, each scaled by its maximum. Leave-one-out gives x2 the top bar and slightly negative bars for x1 and x3. Block permutation and fold-aware give x3 the top bar, x2 close behind and x1 at about 0.3.](../images/ch153_importance_compare.png)

*`_importances` from `step_select_lofo`, `step_select_block_permutation` and `step_select_fold_aware_importance` on the seeded 300-row frame (seed 0), each scaled by its largest absolute value. The block-permutation values change a little from run to run.*

Leave-one-out gives the near-copies `x1` and `x3` no credit at all, because dropping one leaves the other. The two permutation-style steps spread the credit between them and rank `x3` ahead of `x1`. All three agree that `x4` and `x5` are noise and `x6` is small.

```mermaid
flowchart TD
    A{"What do you need?"} -->|"match a fitted model"| B["step_select_shap, step_select_permutation"]
    A -->|"every relevant column"| C["step_boruta, step_select_consensus_boruta"]
    A -->|"fixed budget"| D["step_rfe, step_vip"]
    A -->|"time series data"| E["step_select_block_permutation, step_select_purged_background_shap"]
    A -->|"inside an outer CV"| F["step_select_fold_aware_importance, step_select_ts_cv"]
    A -->|"FDR guarantee"| G["step_select_knockoff"]
    A -->|"steady a noisy selector"| H["step_select_stability, step_select_ts_stability"]
```
