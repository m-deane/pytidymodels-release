# Chapter 130: Exploring the surface before you optimise

An optimiser follows the fitted model wherever it points, so look at where the model is steep, where the data are thin and which inputs move together before you let it search. This chapter does that exploration on the `refinery_margins` model from Chapter 129, using plain pandas plus `fit.sensitivity(...)`. The checks take a minute and explain the corner solution that Chapter 129 ended on.

## Learning Objectives

- Compare the bounds you would hand the optimiser with the data's joint support, not just each column's range
- Find collinear inputs with a correlation table and variance inflation factors, and show how they flip coefficient signs
- Run `fit.sensitivity` with `oat`, `tornado` and `ale`, and read the `caveats` it attaches
- Test whether a search corner is a combination the data have ever visited
- Decide, from these checks, which inputs are safe to put in `decision_vars`

## Setup

This is the same split and model as Chapter 129 (first 153 months for training, five predictors, `linear_reg`). As there, I have not verified whether the example file holds recorded or generated prices, so every number describes the file.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]].reset_index(drop=True)
OUT = "brent_cracking_nw_europe"
PRED = ["brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
formula = OUT + " ~ " + " + ".join(PRED)
fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
baseline = train[PRED].median().to_dict()
print(train[PRED + [OUT]].describe().loc[["min", "50%", "max"]].round(2).to_string())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      brent   dubai     wti  es_sider_cracking_med  urals_cracking_nw_europe  brent_cracking_nw_europe
min   30.80   27.00   30.39                   1.97                      1.08                      0.21
50%   74.67   73.22   74.14                   6.19                      5.69                      4.59
max  133.87  131.22  133.93                  13.64                     12.80                     12.31</div>

## Step 1: ranges are not support

The table above gives each column's minimum and maximum. Those are the bounds the dashboard prefills. A box built from five separate ranges contains many corners the data never visited. The cheapest check is to count training rows inside the region the optimiser might pick.

```python
print("rows with Brent below 40 and Dubai above 120:",
      int(((train["brent"] < 40) & (train["dubai"] > 120)).sum()))
print("rows with Brent below 60 and Dubai above 100:",
      int(((train["brent"] < 60) & (train["dubai"] > 100)).sum()))
gap = train["dubai"] - train["brent"]
print("Dubai minus Brent, $/bbl:")
print(gap.describe().round(2).to_string())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">rows with Brent below 40 and Dubai above 120: 0
rows with Brent below 60 and Dubai above 100: 0
Dubai minus Brent, $/bbl:
count    1530.00
mean       -2.71
std         1.85
min        -7.74
25%        -3.86
50%        -2.63
75%        -1.32
max         0.82</div>

Dubai and Brent never differ by more than a few dollars in this file. A search that moves one to its floor and the other to its ceiling asks for a spread of about 100 dollars, which the data never show.

## Step 2: correlation and variance inflation

```python
print(train[PRED].corr().round(2).to_string())

from statsmodels.stats.outliers_influence import variance_inflation_factor
X = train[PRED].assign(const=1.0)
vifs = {c: round(float(variance_inflation_factor(X.values, i)), 1)
        for i, c in enumerate(X.columns) if c != "const"}
print(vifs)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                          brent  dubai   wti  es_sider_cracking_med  urals_cracking_nw_europe
brent                      1.00   1.00  0.97                  -0.10                     -0.23
dubai                      1.00   1.00  0.97                  -0.11                     -0.24
wti                        0.97   0.97  1.00                  -0.09                     -0.17
es_sider_cracking_med     -0.10  -0.11 -0.09                   1.00                      0.88
urals_cracking_nw_europe  -0.23  -0.24 -0.17                   0.88                      1.00
{'brent': 247.9, 'dubai': 251.0, 'wti': 19.6, 'es_sider_cracking_med': 5.6, 'urals_cracking_nw_europe': 6.3}</div>

A variance inflation factor above about 10 is the usual flag for a column that other columns almost reproduce. Brent and Dubai are far past it. Here is what that does to the coefficients.

```python
def coefs(f):
    m = workflow().add_formula(f).add_model(linear_reg()).fit(train)
    return m.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_dict()

print("all five:     ", coefs(formula))
tail = " + es_sider_cracking_med + urals_cracking_nw_europe"
print("Brent only:   ", coefs(OUT + " ~ brent" + tail))
print("Dubai only:   ", coefs(OUT + " ~ dubai" + tail))
print("WTI only:     ", coefs(OUT + " ~ wti" + tail))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">all five:      {'Intercept': -0.7688, 'brent': -0.0862, 'dubai': 0.103, 'wti': -0.015, 'es_sider_cracking_med': 0.4921, 'urals_cracking_nw_europe': 0.4638}
Brent only:    {'Intercept': -0.7921, 'brent': -0.0001, 'es_sider_cracking_med': 0.5542, 'urals_cracking_nw_europe': 0.3905}
Dubai only:    {'Intercept': -0.8289, 'dubai': 0.0003, 'es_sider_cracking_med': 0.5522, 'urals_cracking_nw_europe': 0.3932}
WTI only:      {'Intercept': -0.7466, 'wti': -0.0007, 'es_sider_cracking_med': 0.5553, 'urals_cracking_nw_europe': 0.3888}</div>

With all three crude prices in, Brent takes a negative coefficient, Dubai a positive one and WTI a small negative one. With any one of them alone, its coefficient is close to zero. The opposing signs are an artefact of fitting near-duplicate columns, and the optimiser reads them as an instruction: sell Brent short and buy Dubai.

![Effect on the margin of a one-standard-deviation rise in each crude price, fitted together and one at a time](../images/ch200_collinear_coefficients.png)

*Fitted coefficient times the price's standard deviation, for the four fits above (`refinery_margins`, first 153 months). Fitted alone, each price has almost no effect.*

You can see that the net effect of moving all three together is almost nothing. Raise each by 10%:

```python
b = pd.DataFrame([baseline])
p0 = float(fit.predict(b)[".pred"].iloc[0])
for c in ["brent", "dubai", "wti"]:
    u = b.copy(); u[c] = u[c] * 1.10
    print(c, "+10% alone:", round(float(fit.predict(u)[".pred"].iloc[0]) - p0, 3))
u = b.copy(); u[["brent", "dubai", "wti"]] = u[["brent", "dubai", "wti"]] * 1.10
print("all three +10% together:", round(float(fit.predict(u)[".pred"].iloc[0]) - p0, 4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">brent +10% alone: -0.644
dubai +10% alone: 0.754
wti +10% alone: -0.111
all three +10% together: -0.0007</div>

Each price moved alone swings the prediction by 0.1 to 0.8; moved together, as they do in the data, the swings cancel to almost zero. Isolated moves are the ones the data cannot confirm.

## Step 3: how far is a candidate from the data

A distance gives one number for "how unusual is this combination". Plain standardised distance ignores correlation, so use the Mahalanobis distance, which measures distance in units of the data's own covariance. The corner Chapter 129 returned is `brent=30.8, dubai=131.22, wti=30.39`.

```python
cols = ["brent", "dubai", "wti"]
Z = train[cols].to_numpy()
mu = Z.mean(axis=0)
inv_cov = np.linalg.inv(np.cov(Z, rowvar=False))

def mahalanobis(points):
    diff = np.atleast_2d(points) - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))

d_train = mahalanobis(Z)
d_corner = float(mahalanobis(np.array([30.8, 131.22, 30.39]))[0])
print("training rows: median", round(float(np.median(d_train)), 2),
      "| 99th percentile", round(float(np.quantile(d_train, 0.99)), 2),
      "| max", round(float(d_train.max()), 2))
print("search corner:", round(d_corner, 2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">training rows: median 1.5 | 99th percentile 3.29 | max 3.33
search corner: 61.08</div>

Compare the corner with the maximum over the training rows. The corner's distance is about 18 times the largest distance of any training row. A candidate that far out lies outside the cloud of data in the sense that matters, however it looks on a column-by-column range check.

![Brent against Dubai for the training rows, and the Mahalanobis distance of the search corner compared with the training rows](../images/ch200_support_check.png)

*Left: training rows of `refinery_margins` (first 153 months) plotted as Brent against Dubai, with the corner from Chapter 129. Right: Mahalanobis distance over brent, dubai and wti for the training rows and for the corner, on a symmetric log axis.*

## Step 4: sensitivity, and what its caveats say

`fit.sensitivity(data, method=...)` runs one of the sensitivity engines from `py_sensitivity` against the fitted workflow. `oat` and `tornado` shock one input at a time; `ale` accumulates local effects and is the method meant for correlated inputs.

```python
oat = fit.sensitivity(train, method="oat", variables=PRED)
print(oat.scores[["feature", "importance", "rank", "direction", "sign_elasticity"]]
      .round(3).to_string(index=False))
for c in oat.metadata["caveats"]:
    print(c["code"], "-", c["message"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 feature  importance  rank direction  sign_elasticity
                   dubai       1.581     1         +            7.903
                   brent       1.370     2         -           -6.851
   es_sider_cracking_med       0.631     3         +            3.154
urals_cracking_nw_europe       0.543     4         +            2.715
                     wti       0.224     5         -           -1.118
correlated_features - Highly correlated features: brent~dubai (1.00), brent~wti (0.97), dubai~wti (0.97), es_sider_cracking_med~urals_cracking_nw_europe (0.88). OAT moves one feature with the others held fixed, so it scores combinations of these features that never occur in the data.</div>

The `caveats` list names the problem this chapter found by hand: one-at-a-time moves score combinations that never occur. `direction` reads `-` for Brent and `+` for Dubai, the same opposing signs as the coefficients.

```python
ale = fit.sensitivity(train, method="ale", variables=["brent", "dubai"])
print(ale.scores[["feature", "importance", "rank", "direction"]].round(3).to_string(index=False))
curve = ale.curves[ale.curves["feature"] == "brent"][["feature_value", "effect"]]
print(curve.iloc[[0, len(curve) // 2, -1]].round(3).to_string(index=False))
print("ale caveats:", ale.metadata["caveats"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">feature  importance  rank direction
  dubai       2.252     1         +
  brent       1.940     2         -
 feature_value  effect
        37.610   3.640
        75.855   0.343
       125.195  -3.912
ale caveats: []</div>

Two honest limits. First, ALE still reports Brent as a falling effect and Dubai as a rising one, because the fitted model says so; a method that respects the data's joint distribution cannot undo a coefficient the model learned. Second, for a linear model these methods all reproduce the signs of the coefficients, so none of them can tell you a coefficient is an artefact. The correlation table and the support check did that.

## What to do with this before optimising

| Finding | Action |
|---|---|
| Two inputs with correlation above about 0.95 | keep one in the model, or optimise a combination (their average, their spread) rather than each separately |
| A bound box whose corners hold no training rows | shrink the bounds to ranges the lever can really reach, or add a constraint that ties the correlated columns together |
| A predictor nobody controls | leave it out of `decision_vars`; pass it as part of `baseline` or in `fixed` |
| Opposing signs on near-duplicate columns | refit without the duplicates and compare the objective |

Chapter 131 applies the same checks after a search, to the returned answer.

## Dashboard

The Data Exploration page draws the same correlation heatmap (Chapter 132 links the capture), and the Explain tab's Relationships view draws partial-dependence curves with a rug of observed values and these caveat notes. The Optimise tab does not show the correlation table itself, so do this exploration first.

![Correlation matrix in the Data Exploration page](../images/dash/dash_explore_correlation.png)

*The Data Exploration page's Pearson correlation heatmap for one country (Algeria) of `refinery_margins`, the same file used here.*

![Partial dependence for brent in the Explain tab](../images/dash/dash_explain_pdp_brent.png)

*A partial-dependence curve for `brent` from the global run, with a rug of observed values and two caveat notes (38 rows; correlation with dubai and wti).*

## Summary

- Per-column ranges are not support: count training rows near a candidate.
- Correlation and variance inflation factors show which inputs the model cannot tell apart.
- `fit.sensitivity(..., method="oat" | "tornado" | "ale")` returns scores, curves and a `caveats` list; read the caveats.
- Collinear inputs yield opposing coefficient signs, which an optimiser turns into extreme recommendations.

## Exercises

1. Refit with only `dubai` among the three crude prices and optimise `es_sider_cracking_med` and `urals_cracking_nw_europe`. Does the optimum land inside the observed outcome range?
2. Compute the standardised distance of the baseline row itself from the nearest training row. What does a value of zero or near zero mean here?
3. Run `fit.sensitivity(train, method="tornado", variables=PRED)` and compare its ranking with `oat`.
