# Stacking with a residual interval

`stacks().blend_predictions(...)` then `predict(new_data, type="pred_int", alpha=0.1)` returns `.pred`, `.pred_lower` and `.pred_upper`. The half-width is a quantile of absolute residuals from `get_calibration_residuals()`.

This example builds the candidates from in-sample predictions. The stack warns that there is no `.fold` column, so the meta-learner can overfit. For a real blend, pass out-of-fold predictions from `fit_resamples`. The interval is still computed. On this 40-row draw the first two stack predictions are about 1.264 and 2.139, each with a band of roughly 0.43 on either side.

The stacks API page is [py-stacks](../api/stacks.md). Chapter 182 lists the member models.

![Stacked predictions ordered by x, with a constant-width residual band around the blend.](../../images/ex_ws7_stack_interval.png)

The band has one width for every row. That is the residual quantile, not a model of heteroscedasticity.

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
from py_parsnip import linear_reg, rand_forest
from py_stacks import stacks

apply_plot_theme()
rng = np.random.default_rng(2026)
n = 40
x = rng.normal(size=n)
train = pd.DataFrame({"x": x, "y": 2 + x + rng.normal(scale=0.3, size=n)})
f1 = linear_reg().fit(train, "y ~ x")
f2 = rand_forest(trees=30, min_n=5).fit(train, "y ~ x")

def candidate(fit):
    return pd.DataFrame({
        ".pred": fit.predict(train)[".pred"].to_numpy(),
        "actual": train["y"].to_numpy(),
    })

blended = (
    stacks()
    .add_candidates(candidate(f1), name="linear_reg", fitted_models={"linear_reg": f1})
    .add_candidates(candidate(f2), name="rand_forest", fitted_models={"rand_forest": f2})
    .blend_predictions(penalty=0.1, mixture=0.0, non_negative=True)
)
out = blended.predict(train, type="pred_int", alpha=0.1)
assert {".pred", ".pred_lower", ".pred_upper"} <= set(out.columns)
assert (out[".pred_lower"] <= out[".pred"]).all()
assert (out[".pred"] <= out[".pred_upper"]).all()
fig, ax = plt.subplots(figsize=(8, 4.5))
order = np.argsort(train["x"].to_numpy())
ax.scatter(train["x"], train["y"], s=28, label="y")
ax.plot(train["x"].to_numpy()[order], out[".pred"].to_numpy()[order], label="stack")
ax.fill_between(
    train["x"].to_numpy()[order],
    out[".pred_lower"].to_numpy()[order],
    out[".pred_upper"].to_numpy()[order],
    alpha=0.25,
    label="pred_int",
)
ax.set_title("Stacked prediction with a residual interval")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ex_ws7_stack_interval.png", dpi=120, bbox_inches="tight")
plt.close(fig)
```
