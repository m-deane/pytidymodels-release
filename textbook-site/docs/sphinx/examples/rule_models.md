# Rule models

`C5_rules` builds a classification rule set. `rule_fit(engine="xrf")` builds regression rules from an XGBoost ensemble and a lasso.

On 80 rows (seed 2026) a threshold class `x1 + 0.5 * x2 > 0`, fit with `C5_rules(trees=3, min_n=4)`, had training accuracy 1.0 and 19 rules. A kinked regression of `x1`, fit with `rule_fit(trees=15, tree_depth=2, engine="xrf")` after `set_mode("regression")`, had training RMSE 0.186.

`cubist_rules` is the model-tree spec. Fitting it needs the `cubist` extra. The constructor is on the [classification and rule models](../models/classification_models.md) page. Chapter 63 is the longer rule-model chapter.

![The C5 fit kept 19 rules. Training accuracy on this threshold problem is 1.0.](../../images/ex_ws7_rule_models.png)

The bar is the rule count from `extract_outputs`. Accuracy on this separable problem is 1.0, so the interesting number is how many rules it took.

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
from py_parsnip import C5_rules, rule_fit
from py_workflows import workflow

apply_plot_theme()

rng = np.random.default_rng(2026)
n = 80
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
clf = pd.DataFrame({"x1": x1, "x2": x2, "y": ((x1 + 0.5 * x2) > 0).astype(int)})
cfit = workflow().add_formula("y ~ x1 + x2").add_model(C5_rules(trees=3, min_n=4)).fit(clf)
cstats = cfit.extract_outputs()[2].set_index("metric")["value"]
assert float(cstats["accuracy"]) == 1.0
assert int(cstats["n_rules"]) == 19
reg = pd.DataFrame({
    "x1": x1,
    "x2": x2,
    "y": 1 + np.where(x1 > 0, 2 * x1, 0.2 * x1) + 0.2 * rng.normal(size=n),
})
rfit = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(rule_fit(trees=15, tree_depth=2, engine="xrf").set_mode("regression"))
    .fit(reg)
)
rmse = float(rfit.extract_outputs()[2].query("metric == 'rmse'")["value"].iloc[0])
assert 0.1 < rmse < 0.3
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["C5 rules"], [int(cstats["n_rules"])], color="#4caf50")
ax.set_ylabel("rules")
ax.set_title("C5 training rule count")
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ex_ws7_rule_models.png", dpi=120, bbox_inches="tight")
plt.close(fig)
```
