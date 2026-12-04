# Quantile band versus split conformal

`boost_tree(quantiles=[0.1, 0.5, 0.9])` fits one booster per quantile. `predict` returns `.pred` (the median), `.pred_lower`, `.pred_upper`, and `.pred_q10`, `.pred_q50`, `.pred_q90`. That band is the model's quantile loss. It does not promise coverage.

`WorkflowFit.conformal_predict(new_data, alpha=0.2, method="split")` returns `.pred`, `.pred_lower`, `.pred_upper` and `.conf_method`. On this 60-row calibration the method column is `split`, and the library warns that a small calibration set makes a wide interval.

The two bands in the figure answer different questions. The quantile band is a fitted percentile of `y` given `x`. The conformal band is a residual interval around a linear fit, aimed at coverage `1 - alpha`.

Chapter 45 is the longer comparison. The conformal guide is [Conformal prediction](../user_guide/conformal.md).

![Test points with a boosting quantile band and a wider split-conformal band around a linear fit.](../../images/ex_ws7_quantile_vs_conformal.png)

The shaded quantile band tracks the points. The conformal band is wider and flatter, which is what a constant residual quantile looks like on a short calibration set.

```python
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "textbook/ddods_styling_guide")
from graphics.plot_theme import apply_plot_theme
from py_parsnip import boost_tree, linear_reg
from py_workflows import workflow

apply_plot_theme()
rng = np.random.default_rng(2026)
n = 80
x = np.linspace(-2, 2, n)
y = 1 + 0.8 * x + rng.normal(scale=0.35 + 0.15 * np.abs(x), size=n)
frame = pd.DataFrame({"x": x, "y": y})
train, test = frame.iloc[:60], frame.iloc[60:]
qfit = (
    workflow()
    .add_formula("y ~ x")
    .add_model(boost_tree(trees=40, tree_depth=3, learn_rate=0.1, quantiles=[0.1, 0.5, 0.9], engine="xgboost"))
    .fit(train)
)
qpred = qfit.predict(test)
assert {".pred", ".pred_lower", ".pred_upper", ".pred_q10", ".pred_q90"} <= set(qpred.columns)
lfit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
cpred = lfit.conformal_predict(test, alpha=0.2, method="split")
assert cpred[".conf_method"].iloc[0] == "split"
assert (cpred[".pred_lower"] <= cpred[".pred_upper"]).all()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(test["x"], test["y"], s=28, label="test y")
ax.plot(test["x"], qpred[".pred"], label="boost median")
ax.fill_between(test["x"], qpred[".pred_lower"], qpred[".pred_upper"], alpha=0.25, label="quantile 0.1 to 0.9")
ax.plot(test["x"], cpred[".pred"], label="linear point")
ax.fill_between(test["x"], cpred[".pred_lower"], cpred[".pred_upper"], alpha=0.2, label="split conformal")
ax.set_title("Quantile band and split conformal band")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ex_ws7_quantile_vs_conformal.png", dpi=120, bbox_inches="tight")
plt.close(fig)
```
