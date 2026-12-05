# Chapter 73: Embedded and Search Selectors

Seven steps that select while fitting (Lasso, Ridge, Elastic Net, Sparse Group Lasso), by information criterion (stepwise), or by searching subsets (genetic algorithm and its reinforcement-learning variant). Chapter 78 is the full genetic algorithm treatment; this chapter gives each method one executed example.

## Learning Objectives

- Run the penalised-regression selectors and read their coefficients
- Explain why Lasso's default `threshold="mean"` can drop a weak real signal
- See stepwise AIC keep a noise column
- Call the genetic algorithm with a parsnip `ModelSpec`
- Know which of these need `asgl` or PyTorch

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Embedded and search** (7 steps). The page describes it as: "Penalised regressions and searches that select while fitting." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: the 300-row frame from Chapter 71.

## The 7 steps

### `step_select_lasso`

Fits a Lasso (L1) with cross-validated alpha and keeps predictors with a non-zero coefficient above `threshold`.

- **When to use:** Linear signal, many predictors, a need for a sparse model.
- **Pros:** Selection and fitting in one step; alpha chosen by CV.
- **Cons:** Linear; with a correlated pair it tends to keep one.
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

rec = recipe(df, "y ~ .").step_select_lasso(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
coefs = dict(zip(step._candidate_columns, step._fitted_model.coef_))
print("coefficients:", {k: round(float(v), 3) for k, v in coefs.items()})
```

```text
kept: ['x1', 'x2']
coefficients: {'x1': 1.996, 'x2': -1.46, 'x3': 0.0, 'x4': 0.028, 'x5': -0.0, 'x6': 0.381}
```

Lasso zeroes the copy `x3` exactly. The default `threshold="mean"` keeps only coefficients above the mean absolute coefficient, so the weak real signal `x6` (0.381) is also dropped. Pass a numeric `threshold` to keep it.

**Dashboard.** runnable on this install; 12 parameters in its Parameters disclosure; score chart: lasso coefficient (magnitude).

### `step_select_ridge`

Fits a Ridge (L2) regression and keeps the `top_n` largest absolute coefficients (or those above `threshold`).

- **When to use:** Correlated predictors where you only want a ranking.
- **Pros:** Stable with collinearity.
- **Cons:** Ridge never sets a coefficient to zero, so you must choose the cut.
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

rec = recipe(df, "y ~ .").step_select_ridge(outcome="y", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_coefficients:", {k: round(float(v), 3) for k, v in step._coefficients.items()})
```

```text
kept: ['x1', 'x2', 'x6']
_coefficients: {'x1': 1.72, 'x2': -1.478, 'x3': 0.296, 'x4': 0.06, 'x5': -0.021, 'x6': 0.403}
```

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: ridge coefficient (magnitude).

### `step_select_elastic_net`

Elastic Net (L1 plus L2): sparse like Lasso, but a correlated group can stay together.

- **When to use:** Correlated predictors where Lasso would arbitrarily keep one.
- **Pros:** Groups of correlated predictors survive together.
- **Cons:** Two penalties to set (`alpha`, `l1_ratio`).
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

rec = recipe(df, "y ~ .").step_select_elastic_net(outcome="y", alpha=0.1, threshold=0.1)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_coefficients:", {k: round(float(v), 3) for k, v in step._coefficients.items()})
```

```text
kept: ['x1', 'x2', 'x3', 'x6']
_coefficients: {'x1': 1.055, 'x2': -1.343, 'x3': 0.872, 'x4': 0.0, 'x5': -0.0, 'x6': 0.342}
```

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; score chart: elastic net coefficient (magnitude).

### `step_select_sgl`

Sparse Group Lasso: selects whole groups of columns (for example all lags of one variable) and sparse columns inside them.

- **When to use:** Lag families or grouped dummies you want kept or dropped together.
- **Pros:** Group-level selection.
- **Cons:** Optional dependency; you must define the groups.
- **Supervised (needs the outcome):** yes. **Optional package:** `asgl`.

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

rec = recipe(df, "y ~ .").step_select_sgl(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
# no reader for @sgl
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: asgl not installed. Install with: pip install asgl
```

Needs `asgl`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'asgl', which is not installed); 7 parameters in its Parameters disclosure; score chart: sparse group lasso coefficient (magnitude).

### `step_select_stepwise`

Forward, backward or both-direction selection by AIC or BIC.

- **When to use:** Small linear models where an information criterion is the goal.
- **Pros:** Classical and quick.
- **Cons:** Greedy; known to overfit and give optimistic p-values.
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

rec = recipe(df, "y ~ .").step_select_stepwise(outcome="y", criterion="aic")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x2', 'x6', 'x1', 'x4']
```

Stepwise by AIC kept `x4`, a pure-noise column. AIC's penalty is mild, so an extra useless term can pass; `criterion="bic"` penalises harder.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_genetic_algorithm`

Searches subsets of columns with a genetic algorithm, scoring each subset by cross-validated fit of a parsnip model.

- **When to use:** Subset interactions matter and a fit per candidate is affordable.
- **Pros:** Searches subsets, not single columns.
- **Cons:** Expensive; results depend on population, generations and seed.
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

from py_parsnip import linear_reg

rec = recipe(df, "y ~ .").step_select_genetic_algorithm(outcome="y", model=linear_reg(), population_size=20, generations=10, cv_folds=3, random_state=0, top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x6']
```

`model=` must be a parsnip `ModelSpec` (a bare scikit-learn estimator raised `TypeError`). Chapter 78 is the full treatment.

**Dashboard.** runnable on this install; 23 parameters in its Parameters disclosure; marked `heavy`; this step searches over subsets; it publishes the chosen subset, not a column score; `model` is a estimator object chosen from a list.

### `step_select_genetic_rl`

A genetic algorithm whose mutation operator is a learned reinforcement-learning policy.

- **When to use:** A GA that stalls on a wide table.
- **Pros:** Learned mutation can explore better than uniform bit flips.
- **Cons:** Needs PyTorch for its default settings; most complex method in the library.
- **Supervised (needs the outcome):** yes. **Optional package:** `torch`.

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

from py_parsnip import linear_reg

rec = recipe(df, "y ~ .").step_select_genetic_rl(ga_config=dict(outcome="y", model=linear_reg(), generations=5, population_size=10, random_state=0))
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x1', 'x2', 'x4', 'x6']
```

By default it needs PyTorch. `torch` was not installed when I started and appeared in the shared environment during the session; the first attempt raised `ImportError`, later ones ran. Before I passed `random_state=0` inside `ga_config`, two runs gave different subsets (`x1, x2, x6` and `x1, x2, x4, x6`). With the seed, two repeats returned the same subset, which includes the noise column `x4`.

**Dashboard.** runnable on this install; 16 parameters in its Parameters disclosure; marked `heavy`; this step searches over subsets; it publishes the chosen subset, not a column score; `ga_step` is a step object chosen from a list (step_select_genetic_algorithm).

## The lasso path

`step_select_lasso` picks its penalty by cross-validation unless you pass `alpha`. Refitting the step over a grid of `alpha` values on the shared frame shows what that choice does:

![Line chart of lasso coefficients for x1 to x6 against the penalty alpha on a log axis. x1 stays near 2 and x2 near minus 1.5 until alpha reaches about 0.1, x6 stays near 0.4, then all shrink to zero. x3 rises from zero to about 0.9 near alpha 1 as x1 shrinks. A dashed line marks the cross-validated alpha near 0.03.](../images/ch154_lasso_path.png)

*Coefficients of `step_select_lasso(alpha=...)` on the seeded 300-row frame (seed 0; `x3` is a near copy of `x1`). The dashed line is the alpha the step picks when none is given.*

At the cross-validated alpha the near copy `x3` and the noise columns `x4` and `x5` are at or near zero, while `x1`, `x2` and `x6` keep roughly their true coefficients. Past alpha 0.1 the lasso hands `x1`'s credit to `x3` before both vanish, which is why a lasso on a correlated pair can keep either one.

```mermaid
flowchart TD
    A{"Predictors"} -->|"mostly independent"| B["step_select_lasso"]
    A -->|"correlated"| C{"Want zeros?"}
    C -->|"no, a ranking"| D["step_select_ridge"]
    C -->|"yes, keep correlated groups"| E["step_select_elastic_net"]
    A -->|"grouped, such as lag families"| F["step_select_sgl"]
    A -->|"small model, AIC or BIC"| G["step_select_stepwise"]
    A -->|"subset interactions matter"| H["step_select_genetic_algorithm, step_select_genetic_rl"]
```
