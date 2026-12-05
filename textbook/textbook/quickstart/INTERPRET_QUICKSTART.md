# Interpret a fitted model

`py_interpret` explains a fitted workflow. Chapter 58 is the SHAP tour. Chapter 62 is the partial-effect scale and the signed binary tree. This page is the shortest path to both.

Install the extra when you want SHAP: `pip install -e ".[interpret]"` (`shap>=0.49.1,<0.51`).

## Two partial-effect scales

`engine="native"` (the default) is the average prediction on a trimmed grid. `engine="sensitivity"` is the centred curve from `py_sensitivity`. On `y = 2*x1 - 0.5*x2` both slopes are 2. The native mean on this draw is 0.5386. The centred mean is 0.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_interpret import partial_effects

rng = np.random.default_rng(0)
x1 = rng.normal(size=80)
x2 = rng.normal(size=80)
df = pd.DataFrame({"y": 2.0 * x1 - 0.5 * x2, "x1": x1, "x2": x2})
fit = linear_reg().fit(df, "y ~ x1 + x2")
native = partial_effects(fit, feature="x1", grid_resolution=8)
sens = partial_effects(fit, feature="x1", grid_resolution=8, engine="sensitivity")
print(native["method"].iloc[0], round(float(native["y_effect"].mean()), 4))
print(sens["method"].iloc[0], round(float(sens["y_effect"].mean()), 4))
print(native.attrs["pdp_scale"], sens.attrs["pdp_scale"])
```

```text
pdp 0.5386
pdp_sensitivity -0.0
average_prediction centred
```

A raw-path fit (`naive_reg`, `arima_reg`, `prophet_reg`) raises `NotImplementedError` from `partial_effects(fit)`. The message names `engine='sensitivity'`.

## A binary tree keeps negative SHAP values

`ShapEngine.explain` is a static method. On a two-class tree, `prediction` is the class probability in `[0, 1]`, and the values add up to it. `logistic_reg` with one coefficient row explains log-odds instead.

```python
import numpy as np
import pandas as pd
from py_parsnip import decision_tree
from py_interpret.shap_engine import ShapEngine

rng = np.random.default_rng(1)
x1 = rng.normal(size=60)
x2 = rng.normal(size=60)
df = pd.DataFrame({"y": ((x1 + 0.2 * x2) > 0).astype(int), "x1": x1, "x2": x2})
fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, "y ~ x1 + x2")
sdf = ShapEngine.explain(fit, df)
print(len(sdf), int((sdf["shap_value"] < 0).sum()))
print(float(sdf["prediction"].min()), float(sdf["prediction"].max()))
```

```text
120 62
0.0 1.0
```

`fit.explain(df)` is the same computation on a `ModelFit`. Plots are `fit.explain_plot(...)`.

## Which inputs matter, and what shape

Permutation importance and effect curves come from `fit.sensitivity(...)` and need no extra install. Score on held-out rows and pass `target`. The curves frame is long: `feature`, `feature_value`, `effect`. Here `y = 2*x1 + x2**2`, so `x3` should score near zero and the `x2` curve should be a U.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(3)
n = 400
x1, x2, x3 = (rng.normal(size=n) for _ in range(3))
df = pd.DataFrame({"y": 2 * x1 + x2**2 + rng.normal(scale=0.3, size=n), "x1": x1, "x2": x2, "x3": x3})
train, test = df.iloc[:300], df.iloc[300:]
fit = rand_forest(trees=200, min_n=5).set_mode("regression").fit(train, "y ~ x1 + x2 + x3")

pfi = fit.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1)
print(pfi.scores[["feature", "importance", "rank"]].round(3).to_string(index=False))

pdp = fit.sensitivity(test, method="pdp", variables=["x2"], target="y").curves
print(pdp[["feature_value", "effect"]].iloc[::6].round(2).to_string(index=False))
```

```text
feature  importance  rank
     x1       0.957     1
     x2       0.459     2
     x3       0.012     3
 feature_value  effect
         -3.00    3.63
         -1.48    1.62
         -0.84   -0.23
         -0.43   -0.64
         -0.15   -0.85
          0.13   -0.80
          0.31   -0.76
          0.79   -0.49
          1.77    1.72
```

The `x2` effect falls to about -0.8 near zero and climbs on both sides: a bend that a straight-line slope would miss. [Chapter 59](../chapters/144-feature-importance-four-ways.md) compares importance methods, [Chapter 60](../chapters/145-reading-the-shape-of-a-relationship.md) reads shapes, [Chapter 61](../chapters/146-interactions-and-signs.md) covers interactions and signs, and [Chapter 65](../chapters/148-dashboard-explain-tab.md) shows where the dashboard's Explain page draws the same things.
