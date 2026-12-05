# Chapter 62: Two partial-effect curves and a signed SHAP value

Chapter 58 walks through `explain` and `explain_plot`. This page is the two results that page does not show: a partial-effect curve with a choice of scale, and a yes/no model whose SHAP values keep their sign.

## Learning objectives

- Call `partial_effects` with `engine="native"` and with `engine="sensitivity"`, and read which scale you are holding
- Read `prediction` on a binary tree as a class probability, and on `logistic_reg` as log-odds
- Expect `NotImplementedError` from `partial_effects()` on a raw-path fit, and see the pointer at `engine="sensitivity"`

## Two curves, one slope

`partial_effects(fit, feature=None, grid_resolution=50, *, engine="native")` is the previous call. A GAM still returns `method="gam_smooth"`. Everything else returns `method="pdp"`, the average prediction on a grid from the 5th percentile to the 95th. `engine="sensitivity"` calls `py_sensitivity` and returns `method="pdp_sensitivity"`. That curve is centred, so its mean is 0, and the grid runs from the minimum to the maximum.

On a straight line the slopes match. You can read either table once you know which scale you have.

Seed 0, no noise, `y = 2*x1 - 0.5*x2`, 80 rows, `grid_resolution=8`. Both slopes came out 2.0. The native mean was 0.5386. The sensitivity mean was 0. The native grid ran from -1.279 to 1.776. The sensitivity grid ran from -2.325 to 2.002. `attrs["pdp_scale"]` was `average_prediction` on the first frame and `centred` on the second. Eighty rows is under the 100-row note, so `attrs["caveats"]` carried `small_sample`.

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


def _slope(frame):
    return float(np.polyfit(frame["x_grid"].to_numpy(float), frame["y_effect"].to_numpy(float), 1)[0])


print(native["method"].iloc[0], round(float(native["y_effect"].mean()), 4), round(_slope(native), 4))
print(sens["method"].iloc[0], round(float(sens["y_effect"].mean()), 4), round(_slope(sens), 4))
print(native.attrs["pdp_scale"], sens.attrs["pdp_scale"])
print(native.attrs["caveats"][0]["code"])
```

```text
pdp 0.5386 2.0
pdp_sensitivity -0.0 2.0
average_prediction centred
small_sample
```

![Two lines of y effect against x1. The native average-prediction curve sits above zero on a short grid. The centred sensitivity curve crosses zero on a longer grid. Both slopes are 2.](../images/sw11_two_pdp_curves.png)

Figure: the two `x1` curves from the block above. Shift the centred curve up by 0.5386 and the lines sit on top of each other inside the shorter grid.

## A yes/no tree keeps the sign

Seed 1, 60 rows, `y = 1` when `x1 + 0.2*x2 > 0`, `decision_tree(tree_depth=3)` in classification mode. `ShapEngine.explain(fit, df)` returned 120 rows (60 observations, 2 features). 62 of the SHAP values were negative. `prediction` sat in `[0, 1]`. `shap_fact_sheet(sdf, top_n=2)` reported additivity `ok` with max error 0. `x1` had mean absolute SHAP 0.454 and share 0.847, direction `positive`. `x2` had 0.082 and share 0.153, also `positive`.

The same frame through `logistic_reg` had an additivity error of 1.8e-15. The smallest SHAP value was -8.475. On that fit `prediction` is `decision_function`, the log-odds, so it is not a probability. A tree with three or more classes is still mean absolute SHAP across classes.

```python
import numpy as np
import pandas as pd
from py_parsnip import decision_tree, logistic_reg
from py_interpret import shap_fact_sheet
from py_interpret.shap_engine import ShapEngine

rng = np.random.default_rng(1)
x1 = rng.normal(size=60)
x2 = rng.normal(size=60)
df = pd.DataFrame({"y": ((x1 + 0.2 * x2) > 0).astype(int), "x1": x1, "x2": x2})
fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, "y ~ x1 + x2")
sdf = ShapEngine.explain(fit, df)
sheet = shap_fact_sheet(sdf, top_n=2)
print(len(sdf), int((sdf["shap_value"] < 0).sum()))
print(round(float(sdf["prediction"].min()), 4), round(float(sdf["prediction"].max()), 4))
print(sheet["additivity"]["status"], sheet["additivity"]["max_abs_error"])
for row in sheet["features"]:
    print(row["feature"], round(row["mean_abs_shap"], 3), round(row["share_of_total"], 3), row["direction"])
log_fit = logistic_reg().fit(df, "y ~ x1 + x2")
log_sdf = ShapEngine.explain(log_fit, df)
log_sheet = shap_fact_sheet(log_sdf, top_n=1)
print(round(float(log_sdf["shap_value"].min()), 3), log_sheet["additivity"]["max_abs_error"])
```

```text
120 62
0.0 1.0
ok 0.0
x1 0.454 0.847 positive
x2 0.082 0.153 positive
-8.475 1.7763568394002505e-15
```

![Two scatter panels of SHAP value against feature value for the decision tree: x1 has negative SHAP at low values and positive SHAP at high values, while x2 stays within about 0.4 of zero.](../images/ch130_tree_signed_shap.png)

*Synthetic classification data, seed 1, 60 rows, `decision_tree(tree_depth=3)`. Each point is one row; the dashed line is zero.*

`ShapEngine.explain` is a static method. `fit.explain(df)` is the same call on a `ModelFit`.

## A raw-path fit refuses the native curve

`naive_reg` trains through `fit_raw`. `partial_effects(fit)` raises `NotImplementedError`, names `model_type='naive_reg'`, and tells you that `partial_effects(fit, engine='sensitivity')` delegates to the sensitivity PDP engine. The same refusal is what `explain` raises, without that extra sentence. Chapter 142 quotes the `explain` wording. This block is the `partial_effects` wording, cut to the first line.

```python
import pandas as pd
from py_parsnip import naive_reg
from py_interpret import partial_effects

df = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
    "y": range(24),
})
fit = naive_reg().fit(df, "y ~ date")
try:
    partial_effects(fit)
except NotImplementedError as err:
    print(str(err).split("\n", 1)[0])
```

```text
partial_effects() is not supported for raw-path time-series engines (model_type='naive_reg'). The forge() preprocessing contract required by SHAP does not apply to TS engines that use fit_raw / predict_raw internally.
```

A short guide with the same two calls is [Interpret a fitted model](../quickstart/INTERPRET_QUICKSTART.md). Sensitivity curves, which are the centred ones, are [Chapter 136](63-sensitivity-effect-curves.md).

For how to read the shape of a curve numerically, see [Chapter 60](145-reading-the-shape-of-a-relationship.md); for signs of effects and where each sign definition fails, see [Chapter 61](146-interactions-and-signs.md). The dashboard draws PDP, ICE and ALE curves in the Relationships view of its Explain page ([Chapter 65](148-dashboard-explain-tab.md)).
