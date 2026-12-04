# Chapter 85: Diagnostic plots and residual tests

A fitted line can look fine and still mislead you. Two models can share a slope and an R-squared in the same neighbourhood while one of them makes errors nearly three times larger (noise standard deviation 5 against 1.8) at one end of the range. A single error number can't tell you that; a plot of the residuals, and a test that asks the same question, can.

If you act on the result, here's the short version. Four plots in `py_visualize` show the residuals directly: predicted against observed, each residual against the one before, absolute residuals by model, and residual densities by model. Three tests in `py_parsnip` ask whether the error spread is constant: Breusch-Pagan, White and Goldfeld-Quandt. The linear regression engines report them for you in the `stats` frame. When the tests and the plots both say the spread grows with the predictor, the model's prediction intervals and p-values are too narrow where the data are noisiest.

If you build the models, the rest of the chapter fits one well-behaved and one badly-behaved model on seeded data, draws all four plots, runs the tests by hand, shows where the two engines report them, and ends with the GLM influence columns. It sits next to [Chapter 79, "Curves for judging a regression"](79-curves-for-judging-a-regression.md), which covers REC, RROC, gain and lift curves and `plot_influence()`. Read that chapter for ranking and cumulative-error views; read this one for the shape of the residuals.

## Learning Objectives

- Draw `plot_prediction`, `plot_residual_lag1`, `plot_residual_boxplot` and `plot_residual_density` and say what each one rules in or out
- Run `heteroscedasticity_tests()` and read its three rows
- Find the Breusch-Pagan, White and Goldfeld-Quandt results in `extract_outputs()` for the sklearn and statsmodels `linear_reg` engines
- Explain why Goldfeld-Quandt depends on row order, and what `white_max_cells` does
- Read `leverage`, `cooks_d` and `student_resid` for a `glm()` fit, and flag rows with `influence_outliers()`

## The scenario

The data are **synthetic**, from a seeded generator, so every number can be rerun. 160 rows, one predictor `x` drawn uniformly from 1 to 10 and sorted, and the same true line `y = 3 + 2x` in both data sets. They differ only in the noise. In the first, the noise standard deviation is a constant 1.8. In the second it is `0.5 * x`, so it is 0.5 at the left end and 5 at the right end. Both are fitted with `linear_reg()` on the statsmodels engine, and every plot below uses the training rows.

```python
import numpy as np, pandas as pd, warnings
from py_parsnip import glm, linear_reg
from py_visualize.parity_plots import (plot_prediction, plot_residual_boxplot,
                                       plot_residual_density, plot_residual_lag1)
from py_parsnip.utils.heteroscedasticity import heteroscedasticity_tests, WHITE_MAX_CELLS
from py_parsnip.utils.influence import influence_outliers
rng = np.random.default_rng(85); n = 160
x = np.sort(rng.uniform(1, 10, n))
e = rng.normal(size=n)
homo = pd.DataFrame({"x": x, "y": 3 + 2*x + 1.8*e})
hetero = pd.DataFrame({"x": x, "y": 3 + 2*x + 0.5*x*e})
fits = {"homoscedastic": linear_reg().set_engine("statsmodels").fit(homo, "y ~ x"),
        "heteroscedastic": linear_reg().set_engine("statsmodels").fit(hetero, "y ~ x")}
for name, f in fits.items():
    outputs, coefs, stats = f.extract_outputs()
    m = stats.set_index("metric")["value"]
    print(f"{name:16s} rmse={m['rmse']:.3f}  r_squared={m['r_squared']:.3f}  "
          f"slope={coefs.set_index('variable').loc['x', 'coefficient']:.3f}")
```

```text
homoscedastic    rmse=1.832  r_squared=0.891  slope=2.042
heteroscedastic  rmse=3.194  r_squared=0.739  slope=2.096
```

Both fits recover the slope of 2 well. The summary numbers say "the second model is noisier" and nothing more. The plots and tests below say where and how.

## Predicted against observed, and the lag-1 plot

`plot_prediction(fit, split="train")` draws predicted against observed values with a dashed `y = x` line. `plot_residual_lag1(fit, split="train")` plots each residual against the one before it, in row order, with a least-squares line and the lag-1 correlation in the title. Both return plotly figures, with the scatter as trace 0 and the reference line as trace 1.

```python
for name, f in fits.items():
    pred = plot_prediction(f)
    lag1 = plot_residual_lag1(f)
    print(name, "|", pred.layout.title.text, "|", lag1.layout.title.text)
```

```text
homoscedastic | Predicted vs observed (train) | Residual lag-1 scatter (r = -0.002)
heteroscedastic | Predicted vs observed (train) | Residual lag-1 scatter (r = -0.089)
```

The figure below redraws all four from each figure's own trace data (`fig.data[i].x` and `.y`), because kaleido isn't installed here to export the plotly originals.

![Predicted against observed and residual lag-1 scatter for the homoscedastic and heteroscedastic fits, redrawn in matplotlib from the py_visualize trace data](../images/ch85_parity_and_lag1.png)

Read the top row first. In the homoscedastic fit the points hug the dashed line evenly from end to end. In the heteroscedastic fit they fan out: tight at low values, loose above 20. That funnel is the signature you're looking for.

The bottom row is a different question. The lag-1 plot checks for serial correlation, where one residual predicts the next. Both clouds are centred and the correlations (-0.002 and -0.089) are small, so there's no serial pattern here. The heteroscedastic cloud is wider but not tilted. That's the point: unequal variance and autocorrelation are separate problems, and this plot only sees the second. Because these rows are ordered by `x` and not by time, the lag-1 plot is only meaningful for data whose row order is time order.

## Boxplot and density, one curve per model

`plot_residual_boxplot(models)` draws a box of absolute residuals per model, and `plot_residual_density(models)` overlays a Gaussian-kernel density of the signed residuals. Both take a dict of `{name: fit}`, a list of fits, a single fit, or a `WorkflowSetResults`. They are the plots to reach for when you compare several models at once.

```python
box = plot_residual_boxplot(fits)
dens = plot_residual_density(fits)
for t in box.data:
    print(f"{t.name:16s} n={len(t.y)}  mean |e|={np.mean(t.y):.3f}  median |e|={np.median(t.y):.3f}  max |e|={np.max(t.y):.3f}")
print(box.layout.title.text, "|", dens.layout.title.text)
```

```text
homoscedastic    n=160  mean |e|=1.464  median |e|=1.249  max |e|=5.301
heteroscedastic  n=160  mean |e|=2.337  median |e|=1.575  max |e|=10.401
Absolute residuals by model | Residual density by model
```

![Boxplot of absolute residuals and overlaid residual densities for the two fits, redrawn in matplotlib from the py_visualize trace data](../images/ch85_residual_box_density.png)

The heteroscedastic box is taller and its upper whisker and outliers run to about 10, against about 5. The mean sits well above the median (2.34 against 1.58), which says a minority of large residuals drives the average. The density plot shows the same thing as fat tails: the heteroscedastic curve is lower in the middle and heavier on both sides. Notice what these two plots can't show. They pool every row, so they can say the errors are spread wider overall, but not that the spread grows with `x`. The prediction scatter above and the tests below see that.

## Where the tests surface in `extract_outputs()`

Both `linear_reg()` engines that report standard diagnostics put the three tests in the `stats` frame, as `breusch_pagan_stat` / `_p`, `white_stat` / `_p` and `goldfeld_quandt_stat` / `_p`. The null hypothesis of each is constant error variance, so a small p-value is evidence against it.

```python
cols = ["breusch_pagan_p", "white_p", "goldfeld_quandt_p"]
for engine in ["sklearn", "statsmodels"]:
    for name, d in [("homoscedastic", homo), ("heteroscedastic", hetero)]:
        s = linear_reg().set_engine(engine).fit(d, "y ~ x").extract_outputs()[2]
        p = s.set_index("metric")["value"].reindex(cols)
        print(f"{engine:11s} {name:16s}", "  ".join(f"{c}={v:.3g}" for c, v in p.items()))
```

```text
sklearn     homoscedastic    breusch_pagan_p=0.608  white_p=0.866  goldfeld_quandt_p=0.618
sklearn     heteroscedastic  breusch_pagan_p=1.67e-06  white_p=8.26e-06  goldfeld_quandt_p=3.18e-09
statsmodels homoscedastic    breusch_pagan_p=0.608  white_p=0.866  goldfeld_quandt_p=0.618
statsmodels heteroscedastic  breusch_pagan_p=1.67e-06  white_p=8.26e-06  goldfeld_quandt_p=3.18e-09
```

The two engines agree to the digits printed, and all three tests agree with the plots: nothing on the well-behaved data, strong evidence on the other. Breusch-Pagan and White regress the squared residuals on the design, with White adding squares and cross-products so it catches more shapes of heteroscedasticity. Goldfeld-Quandt refits the line on the first and last parts of the sample and compares their residual variances with an F test. Other model types do not report them: a `glm()` fit's `stats` frame has no `*_p` test columns, so use the function below with its residuals.

## Running the battery by hand

`heteroscedasticity_tests(residuals, exog, endog=None, tests=None, alternative="increasing", drop=None, white_max_cells=WHITE_MAX_CELLS)` returns one row per test with `statistic` and `p_value`. Pass the design exactly as fitted. A constant column is added for Breusch-Pagan and White when you left one out, but Goldfeld-Quandt refits the regression on `exog` unchanged and needs `endog`.

```python
for name, d in [("homoscedastic", homo), ("heteroscedastic", hetero)]:
    resid = fits[name].extract_outputs()[0]["residuals"].to_numpy()
    X = np.column_stack([np.ones(n), d["x"]])
    print(name)
    print(heteroscedasticity_tests(resid, X, endog=d["y"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
```

```text
homoscedastic
           test  statistic  p_value
  breusch_pagan     0.2636   0.6077
          white     0.2888   0.8655
goldfeld_quandt     0.9342   0.6177
heteroscedastic
           test  statistic   p_value
  breusch_pagan      22.94 1.669e-06
          white      23.41 8.255e-06
goldfeld_quandt      3.925 3.179e-09
```

These are the same numbers the engines reported, so the stats frame and the function are one computation.

### Goldfeld-Quandt reads the rows in the order you give it

The test compares the head of the sample with the tail, so it only means something when the rows are sorted by the variable you suspect. Here the data were sorted by `x`, and the test found the growth. Shuffle the same rows and refit, and the head and tail are two random halves with the same variance:

```python
perm = np.random.default_rng(1).permutation(n)
shuf = hetero.iloc[perm].reset_index(drop=True)
r_shuf = linear_reg().set_engine("statsmodels").fit(shuf, "y ~ x").extract_outputs()[0]["residuals"]
X_shuf = np.column_stack([np.ones(n), shuf["x"]])
gq = heteroscedasticity_tests(r_shuf, X_shuf, endog=shuf["y"], tests=["goldfeld_quandt"])
print(gq.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
```

```text
           test  statistic  p_value
goldfeld_quandt      1.249    0.164
```

The p-value moves from 3e-09 to 0.164 on the identical data. A shuffled file will make this test say "fine" about a model that isn't. Breusch-Pagan and White don't have this weakness, since they use the whole design rather than the row order.

![Absolute residuals against x for both fits, p-values of the three tests on a log scale, and Goldfeld-Quandt with rows sorted against shuffled](../images/ch85_heteroscedasticity_tests.png)

The left panel shows what all three tests look for: a trend line of absolute residual against `x`, flat for the homoscedastic fit and climbing for the other. The middle panel plots `-log10(p)`, so a taller bar is stronger evidence, with the dashed line at p = 0.05. The right panel is the ordering trap.

### The White budget

White's auxiliary design has k(k+1)/2 columns for k design columns, so it grows with the square of the predictor count. Above `white_max_cells` cells (rows times auxiliary columns, default `WHITE_MAX_CELLS`) the function returns NaN for White and raises a `UserWarning`; `extract_outputs()` skips it silently, since it runs the tests on every call. Pass `white_max_cells=None` to remove the budget.

```python
print(WHITE_MAX_CELLS)
resid = fits["heteroscedastic"].extract_outputs()[0]["residuals"].to_numpy()
X = np.column_stack([np.ones(n), hetero["x"]])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    small = heteroscedasticity_tests(resid, X, endog=hetero["y"], white_max_cells=100)
print(small.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(caught[0].category.__name__, "-", caught[0].message)
```

```text
20000000
           test  statistic   p_value
  breusch_pagan      22.94 1.669e-06
          white        NaN       NaN
goldfeld_quandt      3.925 3.179e-09
UserWarning - White test skipped: its auxiliary design would hold 480 cells (budget 100). Pass white_max_cells=None to run it.
```

The budget of 100 is artificially small so the skip fires on 160 rows; the real default is 20 million cells. The other two tests are unaffected.

## GLM influence diagnostics

Chapter 79 draws influence for `linear_reg()`. The `glm()` statsmodels engine, and `poisson_reg()`, add the same three columns to `outputs` for training rows: `leverage`, `cooks_d` and `student_resid`. They come from statsmodels' `get_influence()`. Hat values (the `leverage` column) and Cook's distance are statsmodels' GLM values. The studentized residual follows R's `rstudent.glm`, so for a gaussian GLM it equals the OLS externally studentized residual. Check that on the heteroscedastic data, then flag rows with `influence_outliers()`, whose defaults are Cook's distance above `4/n` and `|student_resid|` above 3.

```python
g = glm(family="gaussian").set_engine("statsmodels").fit(hetero, "y ~ x")
og, _, sg = g.extract_outputs()
ol = fits["heteroscedastic"].extract_outputs()[0]
for c in ["leverage", "cooks_d", "student_resid"]:
    print(f"{c:14s} max |glm - linear_reg| = {np.max(np.abs(og[c] - ol[c])):.1e}")
print([m for m in sg["metric"] if m.endswith(("_p", "_stat"))])
flag = influence_outliers(g)
print(len(flag), "of", n, "rows flagged; threshold 4/n =", 4 / n)
print(flag[["leverage", "cooks_d", "student_resid", "flag_cooks", "flag_resid"]].head(5).round(3).to_string())
print("x of flagged rows, min:", round(float(hetero.loc[flag.index, "x"].min()), 2))
```

```text
leverage       max |glm - linear_reg| = 1.7e-16
cooks_d        max |glm - linear_reg| = 7.6e-17
student_resid  max |glm - linear_reg| = 8.9e-16
[]
11 of 160 rows flagged; threshold 4/n = 0.025
     leverage  cooks_d  student_resid  flag_cooks  flag_resid
150     0.018    0.095         -3.370        True        True
155     0.021    0.072         -2.655        True       False
149     0.017    0.063         -2.708        True       False
151     0.018    0.052          2.429        True       False
113     0.011    0.041         -2.807        True       False
x of flagged rows, min: 6.9
```

The GLM and OLS columns match to rounding error. The empty list is the GLM `stats` frame having no test columns, as noted above. Eleven rows are flagged, and every one has `x` of at least 6.9. That is the heteroscedasticity again, seen row by row: with the variance growing in `x`, the points with the biggest errors are the ones that pull the fit.

![Studentized residual against x with flagged rows enlarged by Cook's distance, and Cook's distance by training row against the 4/n line, for the gaussian GLM](../images/ch85_glm_influence.png)

The `student_resid` panel shows how the errors open up to the right, and the Cook's panel shows the flagged rows clustered at the high end of the sorted index. Only one row crosses the studentized threshold of 3. The other ten are flagged by Cook's distance alone, a reminder that the two rules catch different things.

For a non-gaussian family the same columns apply. A Poisson count model on 150 seeded rows gives a hat-matrix trace of 2.0 (two estimated coefficients):

```python
rng2 = np.random.default_rng(850)
xc = rng2.uniform(0, 3, 150)
counts = pd.DataFrame({"x": xc, "y": rng2.poisson(np.exp(0.3 + 0.6 * xc))})
gp = glm(family="poisson").set_engine("statsmodels").fit(counts, "y ~ x")
op = gp.extract_outputs()[0]
print("trace of hat matrix:", round(float(op["leverage"].sum()), 3))
print(op[["leverage", "cooks_d", "student_resid"]].agg(["mean", "min", "max"]).round(3).to_string())
print(len(influence_outliers(gp)), "rows flagged")
```

```text
trace of hat matrix: 2.0
      leverage  cooks_d  student_resid
mean     0.013    0.007         -0.115
min      0.007    0.000         -2.588
max      0.036    0.087          2.594
11 rows flagged
```

## Influence diagnostics for a linear fit

The GLM columns above come from statsmodels. `py_yardstick.influence_diagnostics()` does the same job for ordinary least squares and returns one row per observation. It reads a `ModelFit` or `WorkflowFit` directly, or takes a raw design matrix and `y`. It computes the hat values (`leverage`), internal and external studentized residuals, Cook's distance and DFFITS, plus boolean flags.

```python
from py_yardstick import influence_diagnostics
d = influence_diagnostics(fits["heteroscedastic"])
print(d.shape, "n =", d.attrs["n"], "p =", d.attrs["p"])
print({k: round(float(v), 4) for k, v in d.attrs["thresholds"].items()})
print(d.sort_values("cooks_d", ascending=False).head(4).round(3).to_string())
print(d[["high_leverage", "outlier", "influential", "high_dffits", "flagged"]].sum().to_string())
print("sum of leverage:", round(float(d["leverage"].sum()), 3))
```

```text
(160, 10) n = 160 p = 2
{'leverage': 0.025, 'cooks_d': 0.025, 'outlier': 2.0, 'dffits': 0.2236}
     leverage  student_resid_internal  student_resid_external  cooks_d  dffits  high_leverage  outlier  influential  high_dffits  flagged
150     0.018                  -3.265                  -3.370    0.095  -0.450          False     True         True         True     True
155     0.021                  -2.605                  -2.655    0.072  -0.387          False     True         True         True     True
149     0.017                  -2.655                  -2.708    0.063  -0.361          False     True         True         True     True
151     0.018                   2.392                   2.429    0.052   0.326          False     True         True         True     True
high_leverage     5
outlier          10
influential      11
high_dffits      11
flagged          19
sum of leverage: 2.0
```

The hat values sum to 2.0, the number of estimated coefficients, which is a handy sanity check. The top four rows match the GLM table earlier: rows 150, 155, 149 and 151, with the same Cook's distances. The `student_resid_external` column here is the same quantity as the GLM `student_resid`.

### Thresholds

The function documents its default cut-offs, and they are in `d.attrs["thresholds"]`:

| Column | Flag when | Default | Source named in the docstring |
|---|---|---|---|
| `leverage` | above `2p/n` | 0.025 | Hoaglin and Welsch 1978 |
| `cooks_d` | above `4/n` | 0.025 | Bollen and Jackman 1985 (1.0 is the stricter textbook cut) |
| `student_resid_external` | absolute value above 2 | 2.0 | `outlier_threshold`; use 3 for a stricter rule |
| `dffits` | absolute value above `2*sqrt(p/n)` | 0.2236 | Belsley, Kuh and Welsch 1980 |

Here p is the number of design columns, intercept included. `flagged` is true when any of `high_leverage`, `outlier` or `influential` is true. `high_dffits` is reported but does not feed `flagged`. Each cut-off can be overridden with `leverage_threshold=`, `cooks_threshold=`, `outlier_threshold=` and `dffits_threshold=`.

The default here is looser than the chapter's `influence_outliers()` call, which flags `|student_resid|` above 3. That is why 10 rows are `outlier` here and only one crossed 3 before.

### How to read it

The hat value says how far a row's `x` sits from the centre of the design. It doesn't depend on `y`. The studentized residual says how far `y` sits from the line, in standard-error units. Cook's distance combines the two: a row moves the fit when it is far out in `x`, far off the line, or both.

![Hat value against externally studentized residual with marker area scaled by Cook's distance, and a bar chart of the eight largest Cook's distances, for the heteroscedastic linear_reg fit](../images/ch85_influence_leverage.png)

The five rows with a hat value above 0.025 are the five smallest `x` values (1.03 to 1.43). Their residuals are near zero and their Cook's distances are at most 0.002, so they are flagged but barely move the line. The rows with big Cook's distance have ordinary hat values and large residuals, and they are almost all at high `x`, where the noise is largest. The two axes are separate, and the plot keeps them apart.

### What dropping the flagged rows does

The function reports influence. It doesn't refit. To see the effect, drop rows and refit yourself:

```python
def slope(df):
    c = linear_reg().set_engine("statsmodels").fit(df, "y ~ x").extract_outputs()[1].set_index("variable")
    return c.loc["x", "coefficient"], c.loc["x", "std_error"]
for label, drop in [("all 160 rows", []), ("drop top Cook's row", [d["cooks_d"].idxmax()]),
                    ("drop influential rows", list(d.index[d["influential"]]))]:
    b, se = slope(hetero.drop(drop))
    print(f"{label:22s} n={n - len(drop)}  slope={b:.3f}  se={se:.3f}")
```

```text
all 160 rows           n=160  slope=2.096  se=0.099
drop top Cook's row    n=159  slope=2.131  se=0.097
drop influential rows  n=149  slope=2.113  se=0.085
```

![Scatter of the heteroscedastic data with the 11 influential rows in red and three fitted lines, using all rows, without the top Cook's row and without all 11 influential rows](../images/ch85_influence_refit.png)

The slope moves from 2.096 to 2.131 when one row goes, and to 2.113 when eleven go. The true slope is 2. The standard error falls from 0.099 to 0.085 with the eleven gone, so the fit looks tighter, and some of that is the removal of the rows that reveal the noisy right-hand end. Dropping them would make the model look better than the data support.

### Which models it supports

It supports `linear_reg()` on the statsmodels engine and on the sklearn engine when unpenalised. Both give the same numbers, and so does a raw design matrix:

```python
sk = linear_reg().set_engine("sklearn").fit(hetero, "y ~ x")
print("sklearn vs statsmodels, max |cooks_d diff|:", np.max(np.abs(influence_diagnostics(sk)["cooks_d"] - d["cooks_d"])))
X = np.column_stack([np.ones(n), hetero["x"]])
raw = influence_diagnostics(X, hetero["y"])
print("raw arrays, max |cooks_d diff|:", np.max(np.abs(raw["cooks_d"].to_numpy() - d["cooks_d"].to_numpy())))
```

```text
sklearn vs statsmodels, max |cooks_d diff|: 0.0
raw arrays, max |cooks_d diff|: 0.0
```

For raw arrays, include the constant column yourself or pass `add_intercept=True`. Case weights are not supported. For a `WorkflowFit` the design is the recipe-processed matrix the model trained on.

It refuses anything else, with the reason in the message. Bad inputs raise `ValueError`:

```python
cases = {
    "penalised": lambda: influence_diagnostics(linear_reg(penalty=0.1, mixture=0).set_engine("sklearn").fit(hetero, "y ~ x")),
    "glm": lambda: influence_diagnostics(glm(family="gaussian").set_engine("statsmodels").fit(hetero, "y ~ x")),
    "no y": lambda: influence_diagnostics(X),
    "collinear": lambda: influence_diagnostics(np.column_stack([np.arange(10.), 2 * np.arange(10.)]), np.arange(10.)),
    "too few rows": lambda: influence_diagnostics(np.arange(6.).reshape(3, 2), np.arange(3.)),
}
for name, call in cases.items():
    try:
        call()
    except Exception as ex:
        print(f"{name}: {type(ex).__name__}: {ex}")
```

```text
penalised: NotImplementedError: Influence diagnostics need a linear least-squares fit; got model_type='linear_reg', engine='sklearn'. Supported: statsmodels linear_reg (OLS) and unpenalised sklearn linear_reg (LinearRegression). Penalised (Ridge/Lasso/ElasticNet), GLM, tree, time-series and Bayesian engines are not supported because their hat matrix is not X(X'X)^-1 X'.
glm: NotImplementedError: Influence diagnostics need a linear least-squares fit; got model_type='glm', engine='statsmodels'. Supported: statsmodels linear_reg (OLS) and unpenalised sklearn linear_reg (LinearRegression). Penalised (Ridge/Lasso/ElasticNet), GLM, tree, time-series and Bayesian engines are not supported because their hat matrix is not X(X'X)^-1 X'.
no y: ValueError: y is required when x is a raw design matrix.
collinear: ValueError: Design matrix is rank deficient (rank 1 < 2 columns): the hat matrix is not defined for collinear columns. Drop the redundant column(s).
too few rows: ValueError: Need more observations than parameters + 1 (n=3, p=2); the externally studentized residual needs n - p - 1 > 0 residual degrees of freedom.
```

A row with a hat value of 1 has a zero residual, so its studentized residuals and Cook's distance come back as NaN. It is still flagged `high_leverage`. For a `glm()` fit, use the GLM columns from the previous section instead.

## Limits and what to do next

- These are 160 rows of one predictor. Tests on small samples have little power, and on large samples they flag trivial heteroscedasticity, so read the plot and the p-value together.
- A small p-value says the variance isn't constant and stays silent on why. A log transform of `y`, weighted least squares or robust standard errors are the usual responses; none is applied in this chapter.
- Cook's distance flags (here 11 of 160) are rows to look at, and deleting any of them needs its own justification.
- The tests apply to the residuals of the fit you hand them. For a model with no `extract_outputs()` residuals, compute residuals yourself and pass them to `heteroscedasticity_tests()`.
- `plot_residual_lag1` assumes row order is time order.

## What to carry away

- Fit quality numbers don't show where a model is wrong; the four residual plots do.
- Breusch-Pagan, White and Goldfeld-Quandt agree here, and the linear engines report all three in `stats`.
- Goldfeld-Quandt needs rows sorted by the suspect variable.
- `glm()` and `poisson_reg()` give `leverage`, `cooks_d` and `student_resid`, and `influence_outliers()` flags rows.
- `py_yardstick.influence_diagnostics()` gives hat values, studentized residuals, Cook's distance and DFFITS for OLS `linear_reg()` fits, and refuses penalised and GLM fits.
