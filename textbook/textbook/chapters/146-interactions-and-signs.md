# Chapter 61: Interactions and signs

Two questions follow once you know a predictor matters and what shape it has. Does its effect depend on another predictor (an interaction)? And which way does it push (a sign)? This chapter answers both with several tools on the simulated data of chapters 59 and 60, then closes the loop by writing the relationship as a formula and checking it.

## Learning Objectives

- Score every pair of predictors with the H-statistic and read `interaction_variance` next to `h_squared`
- Use a known-empty noise column as a floor, and know when that floor is too low
- Read SHAP interaction values and a SHAP dependence plot
- Compare four sources of sign (coefficient, SHAP direction, PDP/ALE direction, a step share) and know where each misleads
- Declare expected signs with `add_expected_signs` and read the `sign_consistent` column
- Confirm an interaction by refitting a simple model with the term and comparing R²

## The data

As before: seed 7, 1,200 rows, 900 for training. The truth is `y = 2*x1 + 1.5*x2**2 + 1.0*x3 + 1.2*x3*x4 + noise`. The only interaction is `x3:x4`. Here the forest has a sixth column, `noise`, a standard-normal predictor with no effect, added so that we have a pair we know is empty.

## Friedman's H for every pair

`fit.sensitivity(data, method="h_statistic", target="y")` scores every pair. Chapter 139 derives H and shows why H alone can mislead. Read three columns: `h_squared` (share of the joint surface that the two single curves cannot explain), `interaction_variance` (the numerator, in squared units of `y`) and its square root, which is a size in units of `y`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
df["noise"] = rng.normal(size=n)  # a column we know is empty
train, test = df.iloc[:900], df.iloc[900:]
rf = rand_forest(trees=300, min_n=5, mtry=5).set_mode("regression").fit(
    train, "y ~ x1 + x2 + x3 + x4 + noise"
)

res = rf.sensitivity(test, method="h_statistic", target="y")
tbl = res.scores.set_index("feature")[["h_squared", "interaction_variance"]]
tbl["interaction_sd"] = np.sqrt(tbl["interaction_variance"])
print(tbl.sort_values("h_squared", ascending=False).round(3).to_string())

noise_floor = tbl.loc[[i for i in tbl.index if "noise" in i], "interaction_sd"].max()
real = tbl.loc["x3:x4", "interaction_sd"]
print("x3:x4 interaction sd / strongest noise pair =", round(float(real / noise_floor), 1))
```

```text
          h_squared  interaction_variance  interaction_sd
feature                                                  
x3:x4         0.367                 0.357           0.597
x4:noise      0.019                 0.000           0.010
x1:x2         0.011                 0.139           0.373
x2:x3         0.009                 0.076           0.275
x1:x3         0.007                 0.035           0.186
x1:x4         0.004                 0.019           0.139
x2:x4         0.001                 0.004           0.064
x1:noise      0.000                 0.002           0.044
x3:noise      0.000                 0.000           0.013
x2:noise      0.000                 0.001           0.028
x3:x4 interaction sd / strongest noise pair = 13.5
```

What the block shows:

1. By `h_squared`, `x3:x4` stands alone at 0.367; every other pair is at or below 0.019. That is the interaction we built.
2. The noise column makes a clean floor: its pairs have an interaction standard deviation of 0.044 or less, and `x3:x4` is 13.5 times the strongest of them.
3. The floor flatters us. `x1:x2` is additive by construction, yet its interaction standard deviation is 0.373, most likely because both columns have large main effects and the forest wobbles around them (chapter 139 makes the same point about H; I did not isolate the cause here). Against that pair the real interaction (0.597) is only 1.6 times higher. A noise column gives the lowest floor, and a pair of two strong additive predictors gives a more honest one. Use both, as chapter 139 argues.
4. Do not quote `importance_category`. In a run of this model without the noise column, the pair `x1:x2` with `h_squared` 0.011 was labelled `critical` and `x1:x3` at 0.007 was labelled `minor`. That column is `res.scores["importance_category"]`. The label is a rank rule (top 20% of ranked rows `critical`, next 30% `moderate`, per `py_sensitivity/result.py`), so with six pairs the second pair is `critical` whatever its score. Quote the numbers.

## A second opinion from SHAP interactions

For tree models, `fit.explain_interactions(data)` returns an array of shape (observations, features, features). The diagonal holds each feature's main effect and the off-diagonal cells hold pair interactions. Averaging the absolute values over rows gives a matrix you can read like a correlation table.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")

inter = rf.explain_interactions(test)
print(inter.shape)
feats = ["x1", "x2", "x3", "x4"]
print(pd.DataFrame(np.abs(inter).mean(axis=0), index=feats, columns=feats).round(3))
```

```text
(300, 4, 4)
       x1     x2     x3     x4
x1  1.619  0.093  0.077  0.056
x2  0.093  1.253  0.074  0.039
x3  0.077  0.074  0.621  0.187
x4  0.056  0.039  0.187  0.067
```

The off-diagonal cell for `x3` and `x4` (0.187) is the largest, about twice the next one (`x1`/`x2`, 0.093). The matrix is symmetric, so each pair appears twice. The diagonal reads as the main effects: 1.62 for `x1`, 1.25 for `x2`, 0.62 for `x3` and only 0.07 for `x4`, which agrees with `x4` having no effect of its own.

The method is only for tree models (the source says `rand_forest`, `decision_tree` and `boost_tree`). It is also the slowest tool here, so expect it to take longer than the H-statistic on a large frame.

A dependence plot shows the same thing for one pair. `dependence_plot(shap_df, feature="x3", interaction_feature="x4")` plots the SHAP value of `x3` against its own value and colours each point by `x4`. Without `interaction_feature`, the default is `"auto"`; I ran it for `x3` and the colour bar was labelled `x4`, so the automatic pick found the right partner.

![A scatter plot of the SHAP value of x3 against the value of x3. Points rise from lower left to upper right. Points with high x4 are pink and sit above the line on the right and below on the left; points with low x4 are blue and sit on the opposite sides.](../images/ch146_shap_dependence_x3.png)

Figure: SHAP dependence of `x3`, coloured by `x4`. The pink points (high `x4`) climb steeply; the blue points (low `x4`) climb more slowly or fall away at large `x3`. One slope per colour: that is an interaction.

## Confirm the interaction in a model you can write down

Detectors suggest, and a refit decides. Add the term to a linear model and see whether held-out R² moves. Fit all four candidates on the training rows, score on the test rows.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]

forms = {
    "line only": "y ~ x1 + x2 + x3 + x4",
    "+ x2 squared": "y ~ x1 + I(x2**2) + x3 + x4",
    "+ x2 squared + x3:x4": "y ~ x1 + I(x2**2) + x3 + x4 + x3:x4",
    "+ x2 squared + x1:x2": "y ~ x1 + I(x2**2) + x3 + x4 + x1:x2",
}
for name, f in forms.items():
    fit = linear_reg().fit(train, f).evaluate(test)
    stats = fit.extract_outputs()[2]
    r2 = float(stats[(stats["metric"] == "r_squared") & (stats["split"] == "test")]["value"].iloc[0])
    print(f"{name:24s} test R2 = {r2:.3f}")
fit = linear_reg().fit(train, forms["+ x2 squared + x3:x4"])
print(fit.extract_outputs()[1][["variable", "coefficient", "p_value"]].round(3).to_string(index=False))
```

```text
line only                test R2 = 0.377
+ x2 squared             test R2 = 0.853
+ x2 squared + x3:x4     test R2 = 0.979
+ x2 squared + x1:x2     test R2 = 0.852
  variable  coefficient  p_value
 Intercept        0.010    0.634
        x1        1.999    0.000
I(x2 ** 2)        1.491    0.000
        x3        0.994    0.000
        x4        0.004    0.797
     x3:x4        1.201    0.000
```

This is the loop worth teaching to stakeholders:

- Squaring `x2` lifts test R² from 0.377 to 0.853: the shape found in chapter 60.
- Adding `x3:x4` lifts it to 0.979: the interaction found here. Adding `x1:x2` instead gives 0.852, no gain, so that pair, which the H-statistic ranked second, was noise.
- The coefficients are the generating numbers to two decimals: 1.999 (truth 2), 1.491 (1.5), 0.994 (1.0), 1.201 (1.2), and `x4` alone at 0.004, p = 0.797. The simple model explains the data better than the forest did (0.845 test R² in chapter 59) because we told it the form.

Use the black-box tools to find the form and the simple model to state it. A formula with a named interaction is easier to defend to a stakeholder than a surface.

## Signs: four sources, and where each fails

The sign of an effect has several definitions. Here are four on the same data: the sign of the linear coefficient, the `direction` that `shap_fact_sheet` reports, the `direction` that PDP and ALE report in `.scores`, and my own step share (the fraction of grid steps in the PDP that go up).

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_interpret import shap_fact_sheet

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
f = "y ~ x1 + x2 + x3 + x4"
lin = linear_reg().fit(train, f)
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, f)

coef_sign = np.sign(lin.extract_outputs()[1].set_index("variable")["coefficient"].drop("Intercept"))
shap_dir = {r["feature"]: r["direction"] for r in shap_fact_sheet(rf.explain(test), top_n=4)["features"]}
pdp = rf.sensitivity(test, method="pdp", target="y")
ale = rf.sensitivity(test, method="ale", target="y")
pdp_dir = pdp.scores.set_index("feature")["direction"]
ale_dir = ale.scores.set_index("feature")["direction"]


def share_up(curves, feat):
    g = curves[curves["feature"] == feat].sort_values("feature_value")
    d = np.diff(g["effect"].to_numpy(float))
    return float((d > 0).mean())


out = pd.DataFrame(
    {
        "linear_coef_sign": coef_sign.map({1.0: "+", -1.0: "-"}),
        "shap_direction": pd.Series(shap_dir),
        "pdp_direction": pdp_dir,
        "ale_direction": ale_dir,
        "pdp_share_steps_up": {f: round(share_up(pdp.curves, f), 2) for f in ["x1", "x2", "x3", "x4"]},
    }
)
print(out.to_string())
```

```text
   linear_coef_sign shap_direction pdp_direction ale_direction  pdp_share_steps_up
x1                +       positive         mixed             +                0.98
x2                +          mixed         mixed         mixed                0.45
x3                +       positive             +             +                1.00
x4                +          mixed         mixed         mixed                0.55
```

Rules in the source (read from `py_interpret/fact_sheet.py` and `py_sensitivity/engines/pdp.py`):

- SHAP `direction` is the Spearman correlation of feature value and SHAP value, called `positive` at 0.3 or above, `negative` at -0.3 or below, and `mixed` in between.
- PDP and ALE call a curve `+` only if every step is upward (a tolerance of 1e-12), `-` only if every step is downward, and `mixed` otherwise.

Where each misleads:

| Source | Failure shown above |
|---|---|
| Linear coefficient sign | `x2` is `+` and `x4` is `+`. The true `x2` effect is a U (no sign), and `x4` has a coefficient of 0.036 with p = 0.668. A sign is only meaningful with a straight-line shape and a small p-value. |
| SHAP direction | Correct on `x1` and `x3`, and `mixed` on the U-shaped `x2`. It also says `mixed` for `x4`, whose effect is an interaction that changes sign by row. |
| PDP direction | Too strict. `x1` is labelled `mixed` because one step of the forest's PDP goes down (a step share of 0.98, one step in 50). One wiggle flips the label. |
| ALE direction | Same rule, but the ALE curve of `x1` was monotone here, so it says `+`. |
| Step share | A number to read instead of a label: 0.98 and 1.00 mean "up", 0.45 means "no net direction", and the label of the U-shaped `x2` does not hide that. |

For the two flat or mixed cases, "no sign" is the right statement and not a gap in the analysis. "No consistent sign" for `x2` and `x4` is the finding.

## Declaring the signs you expect

A workflow can carry domain knowledge about signs: `workflow().add_expected_signs({"x1": 1, ...})` takes `-1`, `0` or `1` per variable (the docstring in `py_workflows/workflow_spec.py`). For boosting engines the map becomes `monotone_constraints`. For linear coefficients it is a check and not a constraint, and `extract_outputs()` adds `expected_sign` and `sign_consistent` columns to the coefficient table.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train = df.iloc[:900]

wf = (
    workflow()
    .add_formula("y ~ x1 + x2 + x3 + x4")
    .add_model(linear_reg())
    .add_expected_signs({"x1": 1, "x2": 1, "x3": 1, "x4": -1})
)
fit = wf.fit(train)
print(fit.extract_outputs()[1][["variable", "coefficient", "expected_sign", "sign_consistent"]].round(3).to_string(index=False))
```

```text
 variable  coefficient expected_sign sign_consistent
Intercept        1.650          <NA>            <NA>
       x1        1.963             1            True
       x2        0.211             1            True
       x3        0.973             1            True
       x4        0.036            -1           False
```

Two lessons. `x4` is flagged `False` (expected negative, estimate +0.036), yet its p-value is 0.668, so the flag fires on noise. Read `p_value` before raising an alarm. And `x2` is `True`: the sign check passes a column whose real effect is a U. A sign check tests a coefficient and not a story. It cannot detect a wrong shape.

## Choosing

| Question | Tool | Read | Trap |
|---|---|---|---|
| Is there any interaction? | `method="h_statistic"` | `h_squared` and `interaction_variance` | label `importance_category`; no floor |
| Which pair? | SHAP interaction matrix | largest off-diagonal | tree models only, slow |
| Which way does it bend? | dependence plot | colour split | needs `shap` and `matplotlib` |
| Is it real? | refit with `x3:x4` | held-out R² gain | the term must be nameable |
| Which way does it push? | step share, SHAP direction | share near 0 or 1 | linear sign on a bent effect |
| Does the model obey domain signs? | `add_expected_signs` | `sign_consistent` and `p_value` | passes a wrong shape |

Pros: these methods need no new data and each one answers one question. Cons: none proves cause. Correlated inputs inflate or hide interactions (chapter 139 on 2-D ALE; chapter 143 on caveats), and every number here describes a model fitted on 900 rows.

## Dashboard

The SHAP view of the Explain tab has three sub-tabs: Summary, Temporal and Interactions. Summary holds a "Feature for Dependence Plot" select that draws a dependence plot like the figure above. Interactions draws the SHAP interaction matrix as a heatmap titled "SHAP Feature Interactions" (the heatmap code is in `features/explain/ShapView.tsx`).

No screenshot of the Interactions sub-tab or the dependence plot is in the capture catalog, so none is shown. The catalog has the Summary and Temporal views, shown in chapter 65. Model Story generation could not be captured legibly either, so chapter 64 and 65 describe the Story panel in words only.

## Summary

- Rank pairs by `h_squared`, read `interaction_variance` beside it, and measure the floor with a noise column and with an additive pair of strong predictors.
- SHAP interaction values, a dependence plot and ICE spread (chapter 60) point at the same pair from three directions.
- Confirm with a refit: the interaction term must lift held-out R².
- A sign is only a claim when the shape is a line. Prefer a step share to a strict label.
- A sign check passes a wrong shape.

## Exercises

1. Change the interaction to `0.3 * x3 * x4` and rerun the H-statistic block. At what coefficient does `x3:x4` stop standing clear of `x1:x2`?
2. Add `df["x5"] = x3 + rng.normal(scale=0.2, size=n)` and refit the forest. What happens to the interaction ranking when `x5` carries part of `x3`?
3. Fit `boost_tree` with `add_expected_signs({"x1": 1})` and check that the PDP of `x1` has a step share of exactly 1.0 (monotone constraints guarantee it). I have not run this.
4. In the confirmation block, replace `x3:x4` with `x3:x2`. Does held-out R² move?
