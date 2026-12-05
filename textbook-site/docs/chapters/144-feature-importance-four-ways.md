# Chapter 59: Feature importance four ways

This chapter puts four importance scores side by side on one dataset where the true answer is known: the model's own coefficients or importances, permutation importance (PFI), mean absolute SHAP, and what each one does when two predictors carry the same signal.

## Learning Objectives

- Read a linear coefficient table and a tree model's native importances from `extract_outputs()`, and say what each one measures
- Compute permutation importance with `fit.sensitivity(method="pfi")` and mean absolute SHAP with `fit.explain()`
- Explain why the scores agree on rank and disagree on size
- Spot the correlated-predictor failure and use `groups=` to repair PFI
- Choose a method for a stakeholder question

## The dataset with a known answer

Every block in this chapter uses the same simulated data (seed 7, 1,200 rows, the first 900 for training and the last 300 for testing). Four standard-normal predictors, and a target built from them:

`y = 2*x1 + 1.5*x2**2 + 1.0*x3 + 1.2*x3*x4 + noise`

So `x1` acts as a straight line, `x2` acts only through its square (a straight line through `x2` would find nothing), `x3` has a line of its own plus an interaction, and `x4` matters only through that interaction. The next two chapters use the same data to look at the shape of each relationship. Here we only ask which predictors matter.

The simulated target means this page never claims what a real business driver does. It tests the tools against a truth we wrote ourselves.

## Method 1: what the model reports about itself

`extract_outputs()` returns three frames: `outputs`, `coefficients`, `stats`. The `coefficients` frame means different things per model family.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
formula = "y ~ x1 + x2 + x3 + x4"

lin = linear_reg().fit(train, formula).evaluate(test)
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, formula).evaluate(test)

for name, fit in [("linear_reg", lin), ("rand_forest", rf)]:
    stats = fit.extract_outputs()[2]
    row = stats[(stats["metric"] == "r_squared") & (stats["split"] == "test")]
    print(name, "test R2 =", round(float(row["value"].iloc[0]), 3))

_, coefs_lin, _ = lin.extract_outputs()
print(coefs_lin[["variable", "coefficient", "p_value"]].round(3).to_string(index=False))
_, coefs_rf, _ = rf.extract_outputs()
print(coefs_rf[["variable", "coefficient"]].round(3).to_string(index=False))
```

```text
linear_reg test R2 = 0.377
rand_forest test R2 = 0.845
 variable  coefficient  p_value
Intercept        1.650    0.000
       x1        1.963    0.000
       x2        0.211    0.009
       x3        0.973    0.000
       x4        0.036    0.668
variable  coefficient
      x1        0.390
      x2        0.405
      x3        0.127
      x4        0.078
```

Read the two tables for what they are.

- The linear table is a slope per unit of each predictor. `x1` is about 1.96 (truth: 2) and `x3` about 0.97 (truth: 1). `x4` is near zero with p = 0.668, which says "no straight-line effect", not "no effect". `x2` gets a small slope (0.211, p = 0.009). Because `x2` is symmetric around zero, a squared effect leaves almost no straight-line trend, so this slope is small next to the real size of the `x2` effect; I do not read more into it than that. The linear model's test R² of 0.377 is the warning that the table is incomplete.
- The forest's `coefficient` column holds impurity-based importances. I checked the source (`py_parsnip/engines/sklearn_rand_forest.py`, which assigns `model.feature_importances_` to the `coefficient` column). They are non-negative, have no sign, and are computed from the training rows. Treat them as a quick first look.

Pros: free, instant, no extra call. Cons: the linear slopes depend on units, the forest numbers have no direction and are known to favour predictors with many distinct values (a general property of impurity importance; this page does not test it).

## Method 2: permutation importance

Shuffle one predictor in the held-out rows, re-score the model, and record how much the score falls. A predictor the model relies on costs a lot when shuffled; an ignored one costs nothing. `fit.sensitivity(data, method="pfi", target=...)` runs it. The default score is R² (the source docstring in `py_sensitivity/engines/pfi.py` says `None` scores R²), so the importance reads as "drop in test R²".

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

native = rf.extract_outputs()[1].set_index("variable")["coefficient"]
pfi = rf.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1)
pfi_tbl = pfi.scores.set_index("feature")
shap = rf.explain(test)
mean_abs = shap.groupby("variable")["abs_shap"].mean()

out = pd.DataFrame(
    {
        "native_impurity": native,
        "pfi_drop_in_r2": pfi_tbl["importance"],
        "pfi_std": pfi_tbl["importance_std"],
        "mean_abs_shap": mean_abs,
    }
).round(3)
out["rank_native"] = out["native_impurity"].rank(ascending=False).astype(int)
out["rank_pfi"] = out["pfi_drop_in_r2"].rank(ascending=False).astype(int)
out["rank_shap"] = out["mean_abs_shap"].rank(ascending=False).astype(int)
print(out.to_string())
print("PFI metric:", pfi.metadata["metric"], "| rows scored:", pfi.metadata["n_observations"])
```

```text
    native_impurity  pfi_drop_in_r2  pfi_std  mean_abs_shap  rank_native  rank_pfi  rank_shap
x1            0.390           0.602    0.018          1.581            2         2          1
x2            0.405           0.662    0.041          1.257            1         1          2
x3            0.127           0.214    0.016          0.599            3         3          3
x4            0.078           0.120    0.016          0.215            4         4          4
PFI metric: None | rows scored: 300
```

![Grouped bars of four importance scores for x1 to x4: the linear model's standardised slope, and the forest's native importance, permutation importance and mean absolute SHAP, each scaled to sum to 1.](../images/ch144_importance_four_ways.png)

*Synthetic data, seed 7, 900 training and 300 test rows. Each score is scaled to sum to 1 so the shapes can be compared; the linear model puts almost no weight on `x2`, which the forest scores highly.*

This one table shows all four methods' answers (the linear coefficients above are the first).

- The three scores for the forest agree that `x3` is third and `x4` last. The forest finds `x4`, which the linear model did not, because it can use the interaction.
- `x1` and `x2` swap places between methods. Native and PFI put `x2` first; mean |SHAP| puts `x1` first. The gap between them is small relative to the PFI spread (`pfi_std` 0.041 on `x2`), so treat them as tied.
- The units differ. PFI is a drop in R² on the test rows, so 0.602 means "shuffling `x1` takes about 0.60 of R² away". Mean |SHAP| is in the units of `y`, so 1.581 means "on average `x1` moves a prediction by 1.58". Native importances sum to 1 by construction.
- PFI reports a spread across the 10 shuffles (`importance_std`, from `n_repeats=10`). Mean |SHAP| has no spread by itself.

`pfi.scores` also carries `rank`, `importance_category` (`critical` for the top 20% of ranked variables, `moderate` for the next 30%, `minor` for the rest, per the docstring in `py_sensitivity/result.py`; the label depends on rank alone, except that a score of zero or below is always `minor`, so quote the number and not the label) and `n_samples_used`.

### What PFI says about a model that cannot use a predictor

Run PFI on the linear model, and compare it with the standardised coefficient (slope times the predictor's standard deviation).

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
lin = linear_reg().fit(train, "y ~ x1 + x2 + x3 + x4")
pfi = lin.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1)
print(pfi.scores[["feature", "importance", "importance_category"]].round(3).to_string(index=False))
sd = train[["x1", "x2", "x3", "x4"]].std()
coefs = lin.extract_outputs()[1].set_index("variable")["coefficient"].drop("Intercept")
print((coefs * sd).abs().round(3).to_string())
```

```text
feature  importance importance_category
     x1       0.626            critical
     x3       0.124            moderate
     x4       0.002               minor
     x2      -0.006               minor
variable
x1    1.847
x2    0.217
x3    0.973
x4    0.035
```

PFI measures the importance to this model, not to the world. `x2` drives a large part of `y`, yet the linear model cannot use it, so shuffling `x2` costs nothing (importance -0.006, a negative number that is noise around zero). A low PFI means "this model does not lean on it", and you cannot read it as "the variable is irrelevant". Compare `x2` in the forest (0.662) and the line (-0.006) to see the difference a model choice makes.

## Method 3: SHAP

`fit.explain(data)` returns a long frame with one row per observation and feature: `observation_id`, `variable`, `shap_value`, `abs_shap`, `feature_value`, `base_value`, `prediction`, `model`, `model_group_name`. Averaging `abs_shap` per variable gives the global ranking in the table above. Chapter 58 covers the explainers, plots and background data; chapter 62 covers the sign of a SHAP value. `shap_fact_sheet(shap, top_n=...)` from `py_interpret` condenses the same frame into rank, `mean_abs_shap`, `share_of_total`, `direction` and an additivity check.

SHAP has one property the others lack: the per-row values add up to the prediction (minus the base value). That makes it the right tool for "why did this forecast come out at 7.2?" and for local questions. It is slower than the other methods and its numbers describe the model's behaviour on the rows you hand it.

## The failure that all three share: correlated predictors

Add a near-copy of `x1` and refit. If two columns carry the same signal, the model spreads its reliance across them, and each column looks half as important as the signal really is.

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
df["x1_copy"] = df["x1"] + rng.normal(scale=0.1, size=n)  # a near duplicate of x1
train, test = df.iloc[:900], df.iloc[900:]
print("corr(x1, x1_copy) =", round(float(train["x1"].corr(train["x1_copy"])), 3))

rf = rand_forest(trees=300, min_n=5, mtry=5).set_mode("regression").fit(
    train, "y ~ x1 + x1_copy + x2 + x3 + x4"
)
alone = rf.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1)
print(alone.scores[["feature", "importance"]].round(3).to_string(index=False))

grouped = rf.sensitivity(
    test, method="pfi", target="y", n_repeats=10, random_state=1,
    groups={"x1_family": ["x1", "x1_copy"]},
)
print(grouped.scores[["feature", "importance"]].round(3).to_string(index=False))
print([c["code"] for c in alone.metadata["caveats"]])

shap = rf.explain(test)
print(shap.groupby("variable")["abs_shap"].mean().sort_values(ascending=False).round(3).to_string())
```

```text
corr(x1, x1_copy) = 0.995
feature  importance
     x2       0.657
     x1       0.246
     x3       0.211
     x4       0.119
x1_copy       0.081
  feature  importance
       x2       0.657
x1_family       0.592
       x3       0.211
       x4       0.119
['correlated_features']
variable
x2         1.251
x1         1.100
x3         0.589
x1_copy    0.536
x4         0.211
```

What happened:

- Before the copy, `x1` had PFI 0.602. Now `x1` shows 0.246 and `x1_copy` 0.081. When one column is shuffled, the model still reads the other, so neither shows the full cost. Neither number is wrong for its question; the question "how much does this one column matter, given the other is present" is just not the one a stakeholder asks.
- `groups={"x1_family": ["x1", "x1_copy"]}` shuffles both together and reports one row: 0.592, close to the original 0.602.
- Mean |SHAP| splits the same way (`x1` 1.100, `x1_copy` 0.536). The library has no grouped-SHAP option that I verified, so sum the `abs_shap`-per-row values of the family yourself, and do it per row (add `shap_value` over the family, then take the absolute value), not the sum of means.
- The library saw this coming: `metadata["caveats"]` carries the code `correlated_features`. Read it. Chapter 143 covers the caveats.

## Choosing a method

| Question | Use | Why |
|---|---|---|
| What does this linear model say, per unit? | coefficients with `p_value` | Direction and size, in units |
| First look at a tree ensemble | native importance | Free; unsigned; training rows |
| Which predictors does the model lean on for new data? | PFI on held-out rows | Scores a prediction metric; spread from repeats |
| Why did this one row come out as it did? | SHAP | Additive per row |
| Two predictors carry one signal | PFI with `groups=` | One row for the family |

Pros and cons in one view:

| Method | Signed | Held-out | Per-row | Cost |
|---|---|---|---|---|
| Linear coefficient | yes | no (fit-time) | no | none |
| Native importance | no | no | no | none |
| PFI | no | yes | no | refits nothing; scores `n_repeats` times per feature |
| Mean abs SHAP | no (use the signed values for direction) | on rows you pass | yes | highest |

None of these four says "this variable causes the outcome". The following chapters look at shape, interaction and sign, and chapter 64 shows the wording to use.

## Dashboard

The Explain page (`/dashboard/explain`) holds the SHAP, Relationships and Story views for one fitted model, chosen in a "Selected Model" select at the top. Its SHAP Summary view draws mean absolute SHAP as a bar chart, one bar per feature.

![The dashboard Explain page, SHAP Summary view: a horizontal bar chart of mean absolute SHAP per feature for a random forest on the refinery margins data. Country dummy columns appear as separate bars.](../images/dash/dash_explain_shap_summary.png)

Figure: SHAP Summary from the refinery-margins run (a random forest, global fit across 10 countries). Each country is its own bar because the model sees country as dummy columns. Chapter 65 walks the whole tab.

PFI lives elsewhere in the dashboard. The What-If page contains a Sensitivity panel (`components/dashboard/whatif/SensitivityPanel.tsx`) whose Method select offers "PFI (permutation importance)" alongside PDP, OAT, tornado, elasticity and a one-feature sweep, and it accepts importance groups for PFI. No screenshot of that panel is in the catalog, so none is shown here; chapter 146 describes the dashboard sensitivity surfaces. Model Details has a Coefficients view; I have not verified whether a tree model's importances fill it, so I make no claim about that.

## Summary

- Four scores, three units: slope per unit, drop in R², and prediction units. Compare ranks, not raw numbers.
- A score is a statement about the model. A predictor the model cannot use scores zero whatever its real effect.
- Correlated predictors split their score, in both PFI and SHAP. Use `groups=` for PFI.
- Report PFI on held-out rows, with its spread.

## Exercises

1. Change `rand_forest` to `mtry=1` in the first block and rerun the importance table. Which rank changes, and why would a forest that never sees all four predictors per split favour the interaction less?
2. Raise `n_repeats` to 50 and report whether the `x1`/`x2` order under PFI becomes stable.
3. In the correlated-copy block, set the noise on `x1_copy` to 1.0 instead of 0.1. Does the family still look like one signal, and does the split between `x1` and `x1_copy` move?
4. Compute the per-row family SHAP (add `shap_value` for `x1` and `x1_copy` within each `observation_id`, then take the absolute value and average). Compare it with the sum of the two means.
