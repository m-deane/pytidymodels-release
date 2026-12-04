# Interpret a fitted model

`py_interpret` explains a fitted workflow. Chapter 18 is the SHAP tour. Chapter 130 is the partial-effect scale and the signed binary tree. This page is the shortest path to both.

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
