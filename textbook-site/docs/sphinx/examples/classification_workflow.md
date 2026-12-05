# Classification workflow

`logistic_reg` is classification-only. `type="prob"` returns one column per class.

This fit uses an 80-row draw, seed 2026, with log-odds `1.2 * x`. Training accuracy is 0.6875. `.pred_1` is 0.083 at `x = -2.5` and 0.962 at `x = 2.5`.

Chapter 182 has the wider catalog. The model page is [Classification and rule models](../models/classification_models.md). The parsnip API page is [py-parsnip](../api/parsnip.md).

![The logistic curve climbs from near 0 to near 1. Points are the observed class.](../../images/ex_ws7_logistic_probability.png)

Look at `.pred_1`. It follows the cloud of 1s on the right and the cloud of 0s on the left.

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
from py_parsnip import logistic_reg
from py_workflows import workflow

apply_plot_theme()
rng = np.random.default_rng(2026)
n = 80
x = rng.normal(size=n)
y = (rng.random(n) < 1 / (1 + np.exp(-1.2 * x))).astype(int)
frame = pd.DataFrame({"x": x, "y": y})
fit = workflow().add_formula("y ~ x").add_model(logistic_reg()).fit(frame)
grid = pd.DataFrame({"x": np.linspace(-2.5, 2.5, 80)})
prob = fit.predict(grid, type="prob")
assert 0.05 < float(prob[".pred_1"].iloc[0]) < 0.12
assert float(prob[".pred_1"].iloc[-1]) > 0.9
stats = fit.extract_outputs()[2]
accuracy = float(stats.loc[stats["metric"] == "accuracy", "value"].iloc[0])
assert 0.6 < accuracy < 0.8
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(frame["x"], frame["y"], s=28, alpha=0.75, label="observed class")
ax.plot(grid["x"], prob[".pred_1"], label=".pred_1")
ax.set_xlabel("x")
ax.set_ylabel("class or P(y=1)")
ax.set_title("logistic_reg probability")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ex_ws7_logistic_probability.png", dpi=120, bbox_inches="tight")
plt.close(fig)
```
