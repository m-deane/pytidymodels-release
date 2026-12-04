# Classification and rule models

These specs are classification, or a rule model that can be either. `extract_outputs()` still returns `(outputs, coefficients, stats)`.

## logistic_reg()

Use it when the outcome is a class and you want a linear log-odds model.

`logistic_reg(penalty=None, mixture=None, engine="sklearn")`. Mode is `classification`. The only engine is `sklearn`.

`penalty` is the amount of regularization. `None` leaves sklearn's `C` at 1. `0` is unpenalized. A positive value maps to `C = 1 / penalty`. `mixture` is the L1 ratio in `[0, 1]`. `0` is L2. Anything above 0 selects the saga solver so L1 is legal.

`predict(type="class")` returns `.pred_class`. `type="prob"` returns `.pred_<class>`. On an 80-row one-predictor problem (seed 2026) the probability column `.pred_1` runs from 0.083 at `x = -2.5` to 0.962 at `x = 2.5`, and training accuracy is 0.6875. The coefficient table for this fit has `variable` and `coefficient`. The stats metrics are `model_type`, `model_class` and `accuracy`.

![Logistic probability rises from about 0.08 to about 0.96 as x goes from -2.5 to 2.5. The points are the observed 0/1 classes.](../../images/ex_ws7_logistic_probability.png)

The curve to look at is `.pred_1`. The dots are the observed class.

## discrim_linear() and discrim_quad()

Use LDA when classes can share one covariance. Use QDA when each class needs its own.

`discrim_linear(penalty=None, regularization_method=None, engine="sklearn")`. Mode `classification`. `penalty` in `[0, 1]` is covariance shrinkage and switches the solver to `lsqr` unless you set `solver` with `set_args`. `regularization_method="shrink_cov"` uses Ledoit-Wolf when `penalty` is omitted.

`discrim_quad(regularization=None, engine="sklearn")`. `regularization` maps to sklearn `reg_param`.

Both return `.pred_0` and `.pred_1` on a binary problem. Stats include `accuracy_train`, `precision_train`, `recall_train` and `f1_score_train`.

## C5_rules()

Use it when you want a boosted set of if-then rules for a class outcome, in pure Python.

`C5_rules(trees=1, min_n=2, engine="c5")`. Mode `classification`. `trees` is in `[1, 100]`. `min_n` is the minimum cases in a branch. The `c5` engine reimplements the C4.5/C5.0 rule-set idea. It is not the C5.0 binary, and it will not reproduce that binary's rules.

`type="prob"` returns one column per class. The coefficient table carries `rule`, `rule_id`, `tree`, `n`, `support` and `tree_weight`. On the same 80-row problem with `trees=3` and `min_n=4`, training accuracy was 1.0 and `n_rules` was 19. That perfect in-sample accuracy is the fit on the training rows, so treat it as a description of the rule set, then score a holdout before you trust it.

## cubist_rules()

Use it when you want a model tree: each rule has a linear model in the consequent.

`cubist_rules(committees=1, neighbors=0, max_rules=None, engine="cubist")`. Mode `regression`. `committees` is in `[1, 100]`. `neighbors` is in `[0, 9]`. Fitting needs `pip install -e ".[cubist]"`. Constructing the spec does not import `cubist`. With `neighbors > 0` the fit warns and sets `fit_data['in_sample_optimistic']`, because the in-sample values are optimistic.

## rule_fit()

Use it when you want a sparse model of tree rules plus the original linear terms.

`rule_fit(..., engine="imodels")` also accepts `engine="xrf"`. Mode starts as `unknown`. Call `set_mode("regression")` or `set_mode("classification")` before you fit.

`imodels` uses `max_rules`, `tree_depth` and `penalty`. `xrf` uses `trees`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size` and `mtry`, and it rejects `max_rules` and `tree_generator`. `rule_fit_penalty_path(fit)` and `rule_fit_multi_predict(fit, new_data, penalty=None)` read a fitted `xrf` model. On the kinked series below, `engine="xrf"` with `trees=15` and `tree_depth=2` had training RMSE 0.186.

Unset numeric knobs can be filled at fit time by `resolve_default_params` in `py_parsnip/utils/default_params.py`.

## Checked example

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

from py_parsnip import C5_rules, cubist_rules, discrim_linear, discrim_quad, logistic_reg, rule_fit
from py_workflows import workflow

apply_plot_theme()
rng = np.random.default_rng(2026)
n = 80
x = rng.normal(size=n)
y = (rng.random(n) < 1 / (1 + np.exp(-1.2 * x))).astype(int)
frame = pd.DataFrame({"x": x, "y": y})

for spec in (logistic_reg(), discrim_linear(), discrim_quad(), C5_rules(trees=3, min_n=4)):
    assert spec.mode == "classification"
    fit = workflow().add_formula("y ~ x").add_model(spec).fit(frame)
    prob = fit.predict(frame.head(2), type="prob")
    assert ".pred_0" in prob.columns and ".pred_1" in prob.columns

fit = workflow().add_formula("y ~ x").add_model(logistic_reg()).fit(frame)
grid = pd.DataFrame({"x": np.linspace(-2.5, 2.5, 80)})
prob = fit.predict(grid, type="prob")
assert 0.05 < float(prob[".pred_1"].iloc[0]) < 0.12
assert float(prob[".pred_1"].iloc[-1]) > 0.9
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(frame["x"], frame["y"], s=28, alpha=0.75, label="observed class")
ax.plot(grid["x"], prob[".pred_1"], label=".pred_1")
ax.set_xlabel("x")
ax.set_ylabel("class or P(y=1)")
ax.set_title("logistic_reg probability")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    fig.savefig(folder / "ex_ws7_logistic_probability.png", dpi=120, bbox_inches="tight")
plt.close(fig)

assert cubist_rules(committees=2, neighbors=0).engine == "cubist"
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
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
assert 0 < rmse < 0.5
```
