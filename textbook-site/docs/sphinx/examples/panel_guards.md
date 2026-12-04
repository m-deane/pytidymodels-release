# Panel guards

`Workflow.fit_nested` defaults to `per_group_prep=True`, `min_group_size=30` and `allow_pooled_fallback=False`.

The skip needs a recipe. A formula-only workflow warns that `per_group_prep=True` requires a recipe and then fits every group. With a recipe, a group shorter than `min_group_size` is skipped when some other group is long enough to prep on. The warning names the short group and says other groups' rows would have entered a pooled recipe.

Here `BIG` has 100 rows and `SMALL` has 12. After the fit, `group_fits` contains `BIG` only.

Chapter 39 is the longer treatment. The workflows guide is [Workflows](../user_guide/workflows.md).

![BIG (100 rows) is fitted. SMALL (12 rows) is skipped at min_group_size 30.](../../images/ex_ws7_panel_guards.png)

The bar that is drawn is the group that received a model. The empty bar is the group the guard skipped.

```python
import matplotlib
matplotlib.use("Agg")
import warnings
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "textbook/ddods_styling_guide")
from graphics.plot_theme import apply_plot_theme
from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import workflow

apply_plot_theme()

rng = np.random.default_rng(3)
frames = []
for group, n, loc in (("BIG", 100, 10.0), ("SMALL", 12, -4.0)):
    frames.append(pd.DataFrame({
        "group": group,
        "y": rng.normal(0, 1, n).cumsum(),
        "x1": rng.normal(loc, 1.0, n),
    }))
panel = pd.concat(frames, ignore_index=True)
wf = (
    workflow()
    .add_recipe(Recipe("y ~ x1").step_normalize(["x1"]))
    .add_model(linear_reg())
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fit = wf.fit_nested(panel, group_col="group", min_group_size=30, n_jobs=1)
assert list(fit.group_fits) == ["BIG"]
text = " ".join(str(item.message) for item in caught)
assert "SMALL" in text and "Skipping" in text
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["BIG", "SMALL"], [100, 12], color=["#4caf50", "#ef5350"])
ax.axhline(30, color="#7c4dff", linestyle="--", label="min_group_size")
ax.set_ylabel("rows")
ax.set_title("Nested fit keeps the long group")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ex_ws7_panel_guards.png", dpi=120, bbox_inches="tight")
plt.close(fig)
```
