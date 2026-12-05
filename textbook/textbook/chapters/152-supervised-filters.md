# Chapter 71: Supervised Filters

Sixteen steps that score each column against the outcome (or against each other, with the outcome breaking ties) and keep the best. They are the cheapest way to use the outcome, and they share one limit: most are univariate, so a near copy of a good column scores almost as well as the original.

## Learning Objectives

- Run every supervised filter and read its scores
- Choose between correlation, ANOVA, mutual information, random forest importance and p-value filters
- Explain the `x1`/`x3` pitfall and which steps avoid it
- Know the classification-only steps and the integer-outcome gotcha in `step_filter_roc_auc`
- Use `step_select_auto` and its two R-name aliases

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Supervised filters** (16 steps). The page describes it as: "Score each column against the outcome and keep the best. Fast." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: 300 rows, `x1`, `x2` and `x6` drive `y` (6 is weak), `x3` is a near copy of `x1`, `x4` and `x5` are noise. The classification steps use a four-column frame with a `yes`/`no` outcome.

## The 16 steps

### `step_select_corr`

With the default `method="multicollinearity"`, removes the weaker-correlated member of each predictor pair above `threshold`; with `method="outcome"` keeps predictors correlated with the outcome.

- **When to use:** A fast redundancy prune that does look at the outcome.
- **Pros:** Cheap; the outcome decides which copy survives.
- **Cons:** Pairwise and linear only; a chance difference in correlation picks the winner.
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

rec = recipe(df, "y ~ .").step_select_corr(outcome="y", threshold=0.9)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x2', 'x3', 'x4', 'x5', 'x6']
```

`x1` and `x3` correlate at 0.995. The step keeps the one with the higher absolute correlation to `y`. In this sample that is `x3` (0.792 against 0.786), the noisy copy, by chance. `drop_policy="higher_index"` would instead keep `x1`.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_corr_cluster`

Clusters predictors hierarchically on correlation and keeps one representative per cluster (default: the one most correlated with the outcome).

- **When to use:** Groups of mutually correlated predictors, not just pairs.
- **Pros:** Order independent; one representative per cluster.
- **Cons:** Cut height (`threshold`) needs thought; correlation is linear only.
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

rec = recipe(df, "y ~ .").step_select_corr_cluster(outcome="y", threshold=0.8)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['x2', 'x3', 'x4', 'x5', 'x6']
```

Same chance outcome as `step_select_corr` here: the representative of the `x1`/`x3` cluster is the member with the larger sample correlation to `y`.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; this step records each column's cluster, not a score.

### `step_select_smart_corr`

Wraps feature-engine's `SmartCorrelatedSelection`: from each correlated group keeps one feature by variance (or another criterion).

- **When to use:** When you already use feature-engine.
- **Pros:** Group-wise rather than pairwise.
- **Cons:** Optional dependency.
- **Supervised (needs the outcome):** yes. **Optional package:** `feature_engine`.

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

rec = recipe(df, "y ~ .").step_select_smart_corr(outcome="y", threshold=0.8)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

Not executed to completion. The call raised this error on this install:

```text
ModuleNotFoundError: No module named 'feature_engine'
```

Needs `feature_engine`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'feature_engine', which is not installed); 3 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_anova`

Scores each predictor with an ANOVA F-test against the outcome and keeps the top `top_n`, the top `top_p` share, or those past `threshold`.

- **When to use:** Quick first screen for a numeric outcome.
- **Pros:** Very fast; deterministic.
- **Cons:** Univariate and linear: blind to interactions and redundancy.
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

rec = recipe(df, "y ~ .").step_filter_anova(outcome="y", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_scores: {'x1': 63.475, 'x2': 22.343, 'x3': 65.002, 'x4': 0.127, 'x5': 0.207, 'x6': 3.636}
```

`x1`, `x2` and the copy `x3` rank highest. A univariate filter cannot tell that `x3` adds nothing once `x1` is in.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_rf_importance`

Fits a random forest and keeps predictors by impurity importance.

- **When to use:** Nonlinear signal, mixed scales, no parametric assumption.
- **Pros:** Catches nonlinearity and interactions.
- **Cons:** Impurity importance favours correlated and high-cardinality columns; random seed matters.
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

rec = recipe(df, "y ~ .").step_filter_rf_importance(outcome="y", top_n=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_scores: {'x1': 0.298, 'x2': 0.254, 'x3': 0.35, 'x4': 0.027, 'x5': 0.024, 'x6': 0.047}
```

With `random_state=0` the copy `x3` again ranks in the top three, since impurity importance splits credit between correlated columns.

**Dashboard.** runnable on this install; 9 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_mutual_info`

Scores each predictor with estimated mutual information with the outcome.

- **When to use:** Nonlinear monotone or non-monotone dependence.
- **Pros:** Not limited to linear relationships.
- **Cons:** Estimator is noisy on small samples; redundancy is ignored.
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

rec = recipe(df, "y ~ .").step_filter_mutual_info(outcome="y", top_n=3, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_scores: {'x1': 0.532, 'x2': 0.153, 'x3': 0.502, 'x4': 0.077, 'x5': 0.039, 'x6': 0.089}
```

Mutual information credits `x3` because it carries `x1`'s information.

**Dashboard.** runnable on this install; 7 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_roc_auc`

Scores each numeric predictor by its single-feature ROC AUC against a class outcome.

- **When to use:** Binary or multiclass classification screens.
- **Pros:** Threshold has a plain meaning (0.5 is chance).
- **Cons:** Univariate; classification only.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 400
x1, x2, x3, x4 = rng.normal(size=(4, n))
df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4})
score = 1.5 * x1 - 1.0 * x2 + rng.normal(scale=0.7, size=n)
df["y"] = np.where(score > 0, "yes", "no")

rec = recipe(df, "y ~ .").step_filter_roc_auc(outcome="y", threshold=0.6)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2']
_scores: {'x1': 0.862, 'x2': 0.723, 'x3': 0.524, 'x4': 0.501}
```

The outcome here is the strings `"yes"`/`"no"`. I also tried a 0/1 integer outcome: every column scored 0.5 and nothing cleared the threshold (the step treats a numeric outcome as a regression target). Use string or category labels.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_filter_chisq`

Scores predictors with a chi-squared (or Fisher exact) test against a class outcome.

- **When to use:** Categorical predictors and a class outcome.
- **Pros:** Classical test with a p-value.
- **Cons:** Built for categorical predictors; behaviour on continuous columns not checked here.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 400
x1, x2, x3, x4 = rng.normal(size=(4, n))
df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4})
score = 1.5 * x1 - 1.0 * x2 + rng.normal(scale=0.7, size=n)
df["y"] = np.where(score > 0, "yes", "no")

rec = recipe(df, "y ~ .").step_filter_chisq(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2']
_scores: {'x1': 0.0, 'x2': 0.0, 'x3': 0.0, 'x4': 0.0}
```

All four scores print as 0.0, so `top_n=2` returned the first two columns in order, not the best two. I did not diagnose why the scores are 0.0 on continuous predictors, and I would not use this step on them. Its documented scores are the chi-squared (or Fisher) statistic or `-log10(p)`; treat this run as a demonstration of the call only.

**Dashboard.** runnable on this install; 8 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_pvalue`

Fits a statistical model, adjusts the p-values for false discovery (`fdr_method="by"`), and keeps predictors below `threshold`.

- **When to use:** Inference-minded linear or GLM work.
- **Pros:** Multiplicity-adjusted, interpretable.
- **Cons:** Model-based: assumes the fitted model's form is right.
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

rec = recipe(df, "y ~ .").step_pvalue(outcome="y", threshold=0.05)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
pv = getattr(step, "_adjusted_pvalues", None) or step._pvalues
print("adjusted p-values:", {k: round(float(v), 4) for k, v in pv.items()})
```

```text
kept: ['x1', 'x2', 'x6']
adjusted p-values: {'x1': 0.0, 'x2': 0.0, 'x3': 1.0, 'x4': 0.2251, 'x5': 1.0, 'x6': 0.0}
```

`x6`, the weak real signal, is kept, and `x3` has an adjusted p-value of 1.0: once `x1` is in the model `x3` adds nothing, which a univariate filter cannot see.

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; score chart: p-value (lower).

### `step_select_univariate`

Wraps scikit-learn univariate scoring functions (`f_regression`, mutual information, and similar).

- **When to use:** When you want a named scikit-learn score.
- **Pros:** Familiar scores.
- **Cons:** Same blind spots as any univariate filter.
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

rec = recipe(df, "y ~ .").step_select_univariate(outcome="y", score_func="f_regression", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_scores:", {k: round(float(v), 3) for k, v in step._scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_scores: {'x1': 481.748, 'x2': 116.033, 'x3': 500.334, 'x4': 0.105, 'x5': 0.244, 'x6': 13.898}
```

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: univariate score (higher).

### `step_select_auto`

Blends training-only scores (correlation, variance, mutual information) through Derringer desirability ramps and keeps the best.

- **When to use:** A defensible default when you do not want to pick one score.
- **Pros:** Several scores in one step; `top_n` and `prop_terms` can be tuned.
- **Cons:** Scores are still univariate.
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

rec = recipe(df, "y ~ .").step_select_auto(outcome="y", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print(step.desirability_.round(3).to_string(index=False))
```

```text
kept: ['x1', 'x2', 'x3']
variable  corr  d_corr  desirability  selected
      x3 0.792   1.000         1.000      True
      x1 0.786   0.993         0.993      True
      x2 0.529   0.661         0.661      True
      x6 0.211   0.249         0.249     False
      x5 0.029   0.013         0.013     False
      x4 0.019   0.000         0.000     False
```

This is the engine behind the two R-style names below.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: desirability (higher).

### `step_predictors_best`

R-name alias: delegates to `step_select_auto` and keeps the same columns.

- **When to use:** If you know the R `recipes` / `colino` vocabulary.
- **Pros:** Same as `step_select_auto`.
- **Cons:** Same as `step_select_auto`.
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

rec = recipe(df, "y ~ .").step_predictors_best(outcome="y", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print(step.desirability_.round(3).to_string(index=False))
```

```text
kept: ['x1', 'x2', 'x3']
variable  corr  d_corr  desirability  selected
      x3 0.792   1.000         1.000      True
      x1 0.786   0.993         0.993      True
      x2 0.529   0.661         0.661      True
      x6 0.211   0.249         0.249     False
      x5 0.029   0.013         0.013     False
      x4 0.019   0.000         0.000     False
```

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; score chart: desirability (higher).

### `step_predictors_desirability`

R-name alias for `step_select_auto` with explicit desirability weighting.

- **When to use:** Same as `step_select_auto` when you want to supply your own desirability specification.
- **Pros:** Same as `step_select_auto`.
- **Cons:** Same as `step_select_auto`.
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

rec = recipe(df, "y ~ .").step_predictors_desirability(outcome="y", top_n=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print(step.desirability_.round(3).to_string(index=False))
```

```text
kept: ['x1', 'x2', 'x3']
variable  corr  variance  mutual_info  d_corr  d_variance  d_mutual_info  desirability  selected
      x1 0.786     1.036        0.532   0.993       0.874          1.000         0.954      True
      x3 0.792     1.030        0.502   1.000       0.846          0.939         0.926      True
      x2 0.529     0.951        0.153   0.661       0.456          0.231         0.411      True
      x6 0.211     1.062        0.089   0.249       1.000          0.100         0.292     False
      x4 0.019     0.858        0.077   0.000       0.000          0.077         0.000     False
      x5 0.029     0.978        0.039   0.013       0.591          0.000         0.000     False
```

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: desirability (higher).

### `step_select_probe`

Adds shuffled copies of the predictors (probes) and keeps only columns whose importance beats the probes.

- **When to use:** You want a data-driven noise floor instead of a hand-set threshold.
- **Pros:** Threshold comes from the data itself.
- **Cons:** Depends on the estimator and on probe count; seeded randomness.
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

rec = recipe(df, "y ~ .").step_select_probe(outcome="y", n_probes=10, random_state=0)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_importances:", {k: round(float(v), 3) for k, v in step._importances.items()})
```

```text
kept: ['x1', 'x2', 'x3', 'x6']
_importances: {'x1': 0.117, 'x2': 0.264, 'x3': 0.577, 'x4': 0.003, 'x5': 0.002, 'x6': 0.01}
```

Columns survive only if their importance beats the probes' (threshold at the 100th percentile of probe importance). `x6`, the weak real signal, passes here; I did not test how stable that is across seeds.

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; score chart: importance (higher).

### `step_mrmr`

Minimum redundancy, maximum relevance: greedily adds the feature with the best relevance minus redundancy to those already chosen.

- **When to use:** Many correlated candidates and a fixed budget of features.
- **Pros:** Explicitly penalises redundancy.
- **Cons:** Greedy; needs `n_features` up front.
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

rec = recipe(df, "y ~ .").step_mrmr(outcome="y", n_features=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_feature_scores:", {k: round(float(v), 3) for k, v in step._feature_scores.items()})
```

```text
kept: ['x1', 'x2', 'x3']
_feature_scores: {'x3': 1.0, 'x2': 0.207, 'x1': 0.444}
```

`n_features=3` forces three picks. The scores show `x3` chosen first (1.0), then `x1` (0.444), then `x2` (0.207): `x1` still comes before `x2` although it is the near-copy of the first pick, so with the default `scheme="MID"` redundancy did not stop the copy here.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; score chart: mRMR score (higher).

### `step_select_hsic_lasso`

HSIC Lasso: nonlinear relevance and redundancy through kernel dependence, solved as a Lasso.

- **When to use:** Nonlinear dependence with redundancy control.
- **Pros:** Handles nonlinearity and redundancy together.
- **Cons:** Optional dependency; kernel computation grows with rows.
- **Supervised (needs the outcome):** yes. **Optional package:** `pyHSICLasso`.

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

rec = recipe(df, "y ~ .").step_select_hsic_lasso(outcome="y", n_features=3)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_hsic_scores:", {k: round(float(v), 3) for k, v in step._hsic_scores.items()})
```

Not executed to completion. The call raised this error on this install:

```text
ImportError: pyHSICLasso is required for StepSelectHsicLasso. Install with: pip install pyHSICLasso
```

Needs `pyHSICLasso`, which is not installed here.

**Dashboard.** not runnable here (needs the optional package 'pyHSICLasso', which is not installed); 5 parameters in its Parameters disclosure; score chart: HSIC score (higher).

## The classes behind the method names

Every `step_*` method on a recipe builds a step class from `py_recipes`, and `prep()` turns it into a `Prepared...` object. Three of the supervised-filter steps are also exported by class name, which matters when you assemble steps by hand or read a stored recipe.

| Method | Class | Signature (from `inspect.signature`) |
|---|---|---|
| `step_corr` | `StepCorr` | `(columns=None, threshold=0.9, method='pearson', use='pairwise.complete.obs')` |
| `step_select_auto` | `StepSelectAuto` | `(scores=None, prop_terms=None, top_n=None, outcome=None, columns=None, skip=False, id=None, is_supervised=True, desirability=None)` |
| `step_predictor_retain` | `StepPredictorRetain` | `(expression='', outcome=None, columns=None, score_options=None, skip=False, id=None, is_supervised=True)` |

`StepCorr` is the unsupervised twin of `step_select_corr` and mirrors `recipes::step_corr`. It takes no outcome. When a pair of predictors exceeds `threshold`, it removes the one with the larger mean absolute correlation (the earlier column on a tie), and constant columns are left in place. Use it when you only want to remove redundant predictors; use `step_select_corr` when the outcome should decide which of a pair survives.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe, StepCorr

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x1 + rng.normal(scale=0.05, size=n), "x4": x4})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_corr(threshold=0.9)
prepped = rec.prep(df)
print(type(rec.steps[-1]).__name__, "->", type(prepped.prepared_steps[-1]).__name__)
print(list(prepped.bake(df).columns))
s = StepCorr(threshold=0.9)
print(s.threshold, s.method, s.use)
```

```text
StepCorr -> PreparedStepCorr
['x1', 'x2', 'x4', 'y']
0.9 pearson pairwise.complete.obs
```

`x3` is a near-copy of `x1`, and `x3` was removed.

`StepSelectAuto` and `StepPredictorRetain` are the classes behind `step_select_auto` (described above) and `step_predictor_retain`. The latter keeps predictors for which a boolean expression over filter-score registry names is true, for example `"cor_pearson > 0.3 | roc_auc > 0.6"`. `score_options` passes per-score options, and the outcome is never scored.

```python
rec = recipe(df, "y ~ .").step_predictor_retain(expression="cor_pearson > 0.3", outcome="y")
print(type(rec.steps[-1]).__name__)
print(list(rec.prep(df).bake(df).columns))
```

```text
StepPredictorRetain
['x1', 'x2', 'x3', 'y']
```

`x4` is pure noise and fails the cut; `x3` passes because it tracks `x1`. A score filter does not look at redundancy, so pair it with `step_corr` when copies matter.

## Four scores on one frame

The steps in this chapter differ in which score they rank by. On the shared six-column frame (`x3` is a copy of `x1`, `x1`, `x2` and `x6` drive `y`) the registry scores can be put side by side:

![Grouped bars of Pearson correlation, ANOVA F, mutual information and random forest importance for x1 to x6, each scaled by its column maximum. x1 and x3 are at or near 1 on all four scores, x2 is between 0.2 and 0.7, and x4, x5 and x6 are low.](../images/ch152_filter_scores.png)

*`compute_filter_scores` on the seeded frame (seed 0, 300 rows, 200 trees for the forest), each score divided by its largest absolute value.*

All four scores put `x1` and its copy `x3` first and cannot tell them apart. They disagree about `x2`: correlation and the forest rate it at about 0.7, while the F score and mutual information put it below 0.3. A column that ranks high on every score is a safer keep than one that tops a single score.

```mermaid
flowchart TD
    A{"Outcome type"} -->|numeric| B["step_filter_anova, step_filter_mutual_info"]
    A -->|class label| C["step_filter_roc_auc or step_filter_chisq"]
    B --> D{"Nonlinear signal?"}
    D -->|yes| E["step_filter_rf_importance or step_select_hsic_lasso"]
    D -->|no| F["step_select_corr or step_pvalue"]
    A -->|"no preference"| G["step_select_auto blends scores"]
```
