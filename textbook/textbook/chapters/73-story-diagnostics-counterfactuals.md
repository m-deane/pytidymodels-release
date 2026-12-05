# Chapter 154: Diagnostics, counterfactuals and time-varying stories

Chapter 153 told the desk head which inputs move the boosted model's pump price and which way they push. Before anyone acts on that, ask 3 more questions.

Are the model's errors well behaved, or is there a pattern it missed? What would it take to change this week's prediction? And has the model leaned on the same inputs all year, or does the ranking drift?

If you have to act on the result, here's the short version. Run the residual tests on one split at a time, and when they fail, plot residuals against each input before you take the library's advice. On this data every failure traces back to one bend the linear model can't follow.

For "what would it take", check that the prediction column of `generate_counterfactuals()` reached your target before you quote a row. The search follows the model's slope, so it stalls on a tree model, and its `changes` column now says "Target not reached" when that happens. A short grid over `predict()` answers the same question and you can read every row. For importance through time, the shuffle is seeded and repeatable, but each window still rests on one shuffle per input, so treat a change smaller than the spread across seeds as noise.

If you build the model, the rest of the chapter reads the test statistics behind `DiagnosticAnalyzer`, works through the counterfactual update rule and where it still fails, and takes `analyze_time_varying_importance()` apart window by window.

## Learning Objectives

- Run `DiagnosticAnalyzer` and `run_quick_diagnostics` and read their summary, detail table and recommendations
- Filter `extract_outputs()` to the split you mean before testing residuals, and say what the pooled default tests
- Trace a failed test back to a missing shape with residuals binned by an input and with `py_story.visualizations` plots
- Use `generate_counterfactuals()`, check whether the result reached the target, and explain why the search can move away from it
- Build a counterfactual grid by hand with `predict()` and compare it with the generator
- Run `analyze_time_varying_importance()`, control its randomness, and say what it can and can't show

## The scenario

The data are **synthetic**: every column comes from a seeded random number generator, so each number in this chapter reruns exactly. Nothing here is a real pump price.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent, the RBOB crack, US gasoline stocks, refinery utilisation and demand. Below 222 million bbl of stocks a convex tight-stock premium kicks in, which the linear model can't bend to; demand has no effect in the generator. The first 208 weeks are `train` and the last 52 are `test`.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1307)
n = 260                                                              # 5 years of weekly data
week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)              # peaks in the driving season
brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)   # Brent, $/bbl
crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)                  # RBOB crack, $/bbl
stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)               # US gasoline stocks, million bbl
util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)  # refinery utilisation, %
demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)                 # gasoline demand, million b/d
retail = (95.0 + 2.38 * brent + 1.9 * crack - 0.35 * (stocks - 232.0)
          + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5               # tight-stock premium
          - 1.2 * (util - 90.0) + rng.normal(0, 4.0, n))                # retail gasoline, cents/gal
gasoline = pd.DataFrame({"week": week, "retail": retail, "brent": brent, "crack": crack,
                         "stocks": stocks, "util": util, "demand": demand})
units = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%",
         "demand": "million b/d", "retail": "cents/gal"}

train, test = gasoline.iloc[:208].copy(), gasoline.iloc[208:].copy()  # last 52 weeks held out
formula = "retail ~ brent + crack + stocks + util + demand"
specs = {"linear": linear_reg(),
         "forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
         "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression")}
fits = {name: workflow().add_formula(formula).add_model(spec).fit(train) for name, spec in specs.items()}
folds = vfold_cv(train, v=5, seed=1307)
wf_set = WorkflowSet.from_cross(formulas=[formula], models=specs)
print(gasoline.shape, len(train), len(test), len(folds))
print(gasoline[["retail", "brent", "stocks"]].describe().round(1).loc[["mean", "min", "max"]])
```

```text
(260, 7) 208 52 5
      retail  brent  stocks
mean   311.9   72.4   232.3
min    248.0   60.2   206.9
max    414.0   85.4   255.7
```

None of the functions in this chapter call `py_sensitivity`. Worked example 7 records the warnings it expects; the other blocks run without any.

## Are the errors well behaved

For the person signing off: a residual is what the model got wrong in one week. If the misses look like random noise, the model has caught the pattern in the data. If they line up with something (high prices, low stocks, last month), there's a pattern the model missed, and the story built on it is missing a piece.

`DiagnosticAnalyzer` takes the first 2 frames from `extract_outputs()` and runs 6 groups of tests. Start with the linear model, evaluated once on the held-out year.

```python
from py_story.analysis import DiagnosticAnalyzer, run_quick_diagnostics

pd.set_option("display.width", 130)
lin = fits["linear"].evaluate(test, inplace=False)   # an evaluated copy; fits["linear"] is left alone
print(lin is fits["linear"])
outputs, coefficients, stats = lin.extract_outputs()
print(outputs["split"].value_counts().to_dict())

pooled = DiagnosticAnalyzer(outputs, coefficients, train)
pooled.run_all_tests()
print(pooled.summary)
print(pooled.get_recommendations())
```

```text
False
{'train': 208, 'test': 52}
                           Test  ...                                    Interpretation
0               Normality Tests  ...
1        Homoscedasticity Tests  ...
2         Autocorrelation Tests  ...
3  Multicollinearity Test (VIF)  ...                  No significant multicollinearity
4             Outlier Detection  ...                      Moderate outlier rate (3.5%)
5            Influential Points  ...  Few large standardized residuals (9 beyond 2 SD)

[6 rows x 3 columns]
['Non-normal residuals: Consider Box-Cox transformation or robust regression', 'Heteroscedasticity detected: Use weighted least squares or robust standard errors']
```

2 fails, 4 passes, and 2 recommendations: transform the outcome or reweight the rows. Hold off on both.

Look at the counts first. The outputs frame has 208 training rows and 52 test rows, and `DiagnosticAnalyzer.__init__` reads `outputs_df['residuals']` with no split filter (diagnostics.py). So the table above tests 260 residuals: in-sample misses and held-out misses mixed into one sample, as if they came from the same process. The constructor notices and raises a `UserWarning` that names the splits it found, which is the one on stderr for that call.

The third argument, `train`, does nothing. The constructor stores it as `self.data` and no test reads it; the docstring now says so.

## Pick the split first

### Worked example 1: train and test residuals, tested apart

Decide which question you're asking. Training residuals ask "did the model fit the pattern it was shown?". Test residuals ask "does that hold on weeks it never saw?". `to_dataframe()` gives the statistic behind each verdict.

```python
pd.set_option("display.width", 120)
for split in ["train", "test"]:
    d = DiagnosticAnalyzer(outputs[outputs["split"] == split], coefficients)
    d.run_all_tests()
    detail = d.to_dataframe()
    print(split, "rows:", len(d.residuals))
    print(detail.loc[detail["statistic"].notna(), ["test", "statistic", "p_value", "passed"]]
          .round(4).to_string(index=False))
    z = (d.residuals - d.residuals.mean()) / d.residuals.std()
    print("influential:", d.results["influential"]["tests"]["cooks_distance"]["n_influential"],
          "| rows with |z| > 2:", int((z.abs() > 2).sum()))
```

```text
train rows: 208
             test  statistic  p_value passed
     shapiro_wilk     0.8679   0.0000  False
dagostino_pearson   106.2485   0.0000  False
      jarque_bera   590.4836   0.0000  False
         skewness     1.9565      NaN  False
         kurtosis     7.4905      NaN  False
    breusch_pagan     7.2617   0.0070  False
   variance_ratio     3.4846      NaN  False
  goldfeld_quandt     3.2723   0.0000  False
    durbin_watson     1.9652      NaN   True
        ljung_box     9.3655   0.4978   True
influential: 8 | rows with |z| > 2: 8
test rows: 52
             test  statistic  p_value passed
     shapiro_wilk     0.7063   0.0000  False
dagostino_pearson    58.0349   0.0000  False
      jarque_bera   357.0399   0.0000  False
         skewness     3.0527      NaN  False
         kurtosis    12.6870      NaN  False
    breusch_pagan    10.3617   0.0013  False
   variance_ratio     8.6824      NaN  False
  goldfeld_quandt    10.4462   0.0000  False
    durbin_watson     1.9177      NaN   True
        ljung_box    12.3889   0.2599   True
influential: 2 | rows with |z| > 2: 2
```

Both splits fail every normality and variance test and pass both autocorrelation tests. On the held-out year the evidence is stronger: skewness 3.05 against 1.96, a variance ratio of 8.68 against 3.48.

Here's what each line computes, from the source (Chapter 29 covers the wider question of when to trust a prediction):

- **Normality.** Shapiro-Wilk, D'Agostino-Pearson and Jarque-Bera at `alpha=0.05`, plus 2 rules of thumb: the group fails if \(|\text{skew}| \ge 1\) or \(|\text{excess kurtosis}| \ge 3\). Skew and kurtosis are the pandas (bias-corrected) versions.
- **Homoscedasticity.** Breusch-Pagan regresses squared residuals on a constant and the fitted value. The variance ratio splits rows at the median fitted value and divides the upper half's variance by the lower half's, failing outside (0.5, 2.0). Goldfeld-Quandt compares the top third and bottom third by fitted value with an F test.
- **Autocorrelation.** Durbin-Watson,

\[
DW = \frac{\sum_{t=2}^{n}(e_t - e_{t-1})^2}{\sum_{t=1}^{n} e_t^2},
\]

passes between 1.5 and 2.5, and Ljung-Box tests the first \(\min(10, \lfloor n/5\rfloor)\) lags. Both read the residuals in row order, so they only mean something when the rows are in time order (Chapter 35). They are here.

**Influential points** flags standardised residuals beyond 2 SD, a stand-in for Cook's distance. The code computes \(D_i = z_i^2 / n\) and flags \(D_i > 4/n\), which is the same as \(|z_i| > 2\). The hat matrix never enters, so a week with an extreme input and a small residual is never flagged. The interpretation reads "large standardized residuals" for that reason, and the result key stays `cooks_distance` for compatibility. On the training split it flags the 8 rows with \(|z| > 2\), nothing more.

**Multicollinearity** reads the `vif` column that `extract_outputs()` already put in the coefficient table (the largest VIF here is crack's 3.59). **Outliers** take the larger of the \(|z| > 3\) count and the 1.5 IQR count, and only fail above 5%.

So what bends the residuals? Bin the training residuals by stocks:

```python
train_out = outputs[outputs["split"] == "train"].reset_index(drop=True)
print((train_out["date"].values == train["week"].values).all())   # same rows, same order
bins = pd.cut(train["stocks"].values, [200, 215, 222, 230, 240, 260])
print(train_out.groupby(bins, observed=True)["residuals"].agg(["count", "mean"]).round(2))
```

```text
True
            count   mean
(200, 215]     10  26.09
(215, 222]     30  -1.89
(222, 230]     43  -5.82
(230, 240]     64  -2.48
(240, 260]     61   3.36
```

There it is. In the 10 weeks with stocks below 215 million bbl the linear model underpredicts by 26 cents/gal on average. Everywhere else the mean miss sits within 6 cents of zero.

That's the tight-stock premium, and it explains every failed test. A few large positive misses at low stocks give the right skew and the heavy tails. Low stocks come with high prices, so the large misses sit at high fitted values, and the variance ratio and Breusch-Pagan fail too.

![Left, the linear model's training residuals against US gasoline stocks, with the mean residual in each stock bin: about +26 cents/gal below 215 million bbl and within 6 cents of zero elsewhere. Right, histograms of the linear model's training and test residuals, both with a long right tail (skew 1.96 and 3.05).](../images/ch73_linear_residuals_by_stocks.png)

Neither recommendation fixes that. Box-Cox would squash the outcome and weighted least squares would down-weight the expensive weeks, and the model would still draw a straight line through a curve. The fix is a term that can bend, which is what the boosted model brings.

### Worked example 2: the boosted model, both splits

`run_quick_diagnostics()` is the 2-line version: it builds the analyser without `data`, runs every test and returns `(summary, recommendations)`.

```python
boost = fits["boost"].evaluate(test, inplace=False)
b_out, b_coef, _ = boost.extract_outputs()
print("every vif is NaN:", b_coef["vif"].isna().all())
for split in ["train", "test"]:
    rows = b_out[b_out["split"] == split]
    summary, recs = run_quick_diagnostics(rows, b_coef)
    print(split, "residual sd", round(rows["residuals"].std(), 2))
    print("   ", dict(zip(summary["Test"].str.split().str[0], summary["Status"])))
    print("   ", summary["Interpretation"].iloc[3], "|", summary["Interpretation"].iloc[5])
    print("   ", recs)
```

```text
every vif is NaN: True
train residual sd 1.8
    {'Normality': 'Fail', 'Homoscedasticity': 'Pass', 'Autocorrelation': 'Pass', 'Multicollinearity': 'N/A', 'Outlier': 'Pass', 'Influential': 'Fail'}
    VIF was not computed for this model (all values are NaN) | Many large standardized residuals (13 beyond 2 SD)
    ['Non-normal residuals: Consider Box-Cox transformation or robust regression', 'Influential points (many standardized residuals beyond 2 SD): inspect those rows for data errors or regime changes before trusting the fit']
test residual sd 8.23
    {'Normality': 'Fail', 'Homoscedasticity': 'Fail', 'Autocorrelation': 'Pass', 'Multicollinearity': 'N/A', 'Outlier': 'Pass', 'Influential': 'Pass'}
    VIF was not computed for this model (all values are NaN) | Few large standardized residuals (2 beyond 2 SD)
    ['Non-normal residuals: Consider Box-Cox transformation or robust regression', 'Heteroscedasticity detected: Use weighted least squares or robust standard errors']
```

The training residuals have a standard deviation of 1.8 cents. On the held-out year it's 8.23. In-sample diagnostics on a boosted model mostly describe how well 300 trees can memorise 208 weeks.

3 lines in those tables are worth a second look:

- The multicollinearity row says "N/A, VIF was not computed for this model". A tree model's coefficient table has a `vif` column full of NaN, and the test now reports that it never ran instead of passing on `max()` of NaN.
- On the training split, the influential-points screen fails with 13 rows, and the recommendations now say so alongside the normality line.
- The test split still fails normality and variance. The boosted model has the right shape but still misses the squeeze weeks, as the grid in worked example 5 shows.

## Residual plots for the appendix

### Worked example 3: the diagnostics panel

A desk head won't read a Breusch-Pagan statistic. They will look at a scatter of misses against stocks. `py_story.visualizations` builds those as plotly figures; each takes the outputs frame, so filter it first here too.

```python
from py_story.visualizations import (plot_residual_diagnostics_panel,
                                     plot_residuals_vs_predictor, plot_residuals_vs_fitted)

panel = plot_residual_diagnostics_panel(train_out, title="Linear model, training weeks")
print(type(panel).__name__, [t.type for t in panel.data])
table = [t for t in panel.data if t.type == "table"][0]
for row in zip(*table.cells.values):
    print(row)

by_stocks = plot_residuals_vs_predictor(train_out, train, "stocks")
by_fitted = plot_residuals_vs_fitted(train_out)
print(by_stocks.layout.title.text, "|", [t.name for t in by_fitted.data])
try:
    plot_residuals_vs_predictor(outputs, train, "stocks")
except ValueError as e:
    print("ValueError:", e)
```

```text
Figure ['scatter', 'scatter', 'histogram', 'scatter', 'table']
('Shapiro-Wilk (Normality)', 'p = 0.0000', 'FAIL')
('Durbin-Watson (Autocorr)', 'DW = 1.965', 'OK')
('Skewness', '1.942', 'CHECK')
('Excess Kurtosis', '7.283', 'CHECK')
('Mean Residual', '-0.0000', 'OK')
Residuals vs stocks | ['Residuals', 'Outliers (|z| > 2.0)', 'Smoother']
ValueError: outputs_df and data must have same length
```

The panel is a 2 by 2 grid: residuals against fitted values, a Q-Q plot, a histogram with a normal curve and a small table of tests. Its skewness (1.942) and kurtosis (7.283) differ a little from the analyser's 1.9565 and 7.4905, because the panel uses scipy's biased estimators and the analyser uses pandas'. Same residuals, 2 formulas.

`plot_residuals_vs_predictor()` pairs rows by position and refuses frames of different lengths. That guard catches the pooled 260 rows against 208 training rows. It won't catch 2 frames of the same length in different orders, so check the dates match first, as worked example 1 did.

`plot_residuals_vs_fitted()` adds a smoother and marks rows with \(|z| > 2\). On `by_stocks`, the cluster of large positive misses below 215 million bbl is the chart to put in the appendix.

## What would change this week's price

On 11 March 2024 stocks stood at 234.3 million bbl and retail came in at 288.9 cents/gal, and the boosted model said 289.8. Someone on the desk asks what stocks or utilisation would have to be for the model to say 300. That's a counterfactual question, and `generate_counterfactuals()` is built for it.

### Worked example 4: the library's search

```python
from py_story.analysis import generate_counterfactuals

week_row = test.iloc[[10]]
obs = test.iloc[10].drop(labels=["retail", "week"])
start = float(fits["boost"].predict(week_row)[".pred"].iloc[0])
print(week_row["week"].iloc[0].date(), round(week_row["retail"].iloc[0], 2), round(start, 2))

cf = generate_counterfactuals(fits["boost"], observation=obs, desired_outcome=300.0,
                              features_to_vary=["stocks", "util"],
                              n_counterfactuals=2, max_iterations=30)
cf["prediction"] = cf["prediction"].astype(float)
print(cf[["stocks", "util", "prediction", "distance", "feasibility", "changes"]].round(2).to_string())
```

```text
2024-03-11 288.93 289.78
   stocks   util  prediction  distance  feasibility                                                                           changes
0  234.05  87.62      290.62      1.18         0.99  Target not reached (prediction 290.62 vs desired 300.00); util: decrease by 1.3%
1  234.05  87.62      290.62      1.18         0.99  Target not reached (prediction 290.62 vs desired 300.00); util: decrease by 1.3%
```

Read the `prediction` column before anything else: the search started at 289.78 and finished at 290.62, still 9.4 cents short of 300. The `changes` column says so: "Target not reached (prediction 290.62 vs desired 300.00); util: decrease by 1.3%". Only utilisation moved. At this week a 1% nudge in stocks crosses no split of the boosted model, so its slope is 0 and the search leaves it where it is.

The 2 rows are identical too, though the source comment says "Random perturbation as starting point": every run starts from the same copy of the observation and nothing random happens after that, so `n_counterfactuals` gives you n copies.

> **Warning:** Check every counterfactual with one line before you quote it: `abs(cf["prediction"] - target)`. The `changes` text now flags a miss of more than 1% of the target, but `feasibility` still rewards a search that barely moved, so it says nothing about whether the search got there.

## Where the search still fails

The update is a finite-difference step (counterfactuals.py). At the current point, for input \(x_j\) and prediction \(\hat y\):

\[
g_j = \frac{\hat y(x_j + \delta_j) - \hat y(x_j)}{\delta_j}, \qquad \delta_j = 0.01\,x_j,
\]

and once every \(g_j\) has been measured at that same point, each input moves by

\[
x_j \leftarrow x_j + 0.1 \cdot \operatorname{sign}(y^* - \hat y)\cdot g_j.
\]

The sign of \(g_j\) matters. An input that lowers the price has to go down when you want the price up, and the step does that because it keeps \(g_j\)'s sign. Measuring every slope before moving anything also keeps one input's step out of the next input's slope.

What the step can't do is see a flat slope. The next block runs three searches toward 300 from the same week:

```python
cols = ["brent", "stocks", "util", "prediction", "distance", "changes"]
for name, vary in [("linear", ["stocks", "util"]), ("linear", ["brent"]), ("boost", ["brent"])]:
    res = generate_counterfactuals(fits[name], observation=obs, desired_outcome=300.0,
                                   features_to_vary=vary, n_counterfactuals=1, max_iterations=30)
    res["prediction"] = res["prediction"].astype(float)
    print(name, vary, "start", round(float(fits[name].predict(week_row)[".pred"].iloc[0]), 2))
    print(res[cols].round(2).to_string(index=False))
```

```text
linear ['stocks', 'util'] start 295.82
 brent  stocks  util  prediction  distance                                                                                                 changes
 69.38  231.91 86.41      300.14      3.35 Overshot target (prediction 300.14 vs desired 300.00); stocks: decrease by 1.0%; util: decrease by 2.7%
linear ['brent'] start 295.82
 brent  stocks  util  prediction  distance                                                                        changes
 71.29  234.28 88.77      300.36      1.91 Overshot target (prediction 300.36 vs desired 300.00); brent: increase by 2.7%
boost ['brent'] start 289.78
 brent  stocks  util  prediction  distance                                                                                           changes
 69.38  234.28 88.77      289.78       0.0 Target not reached (prediction 289.78 vs desired 300.00); No change from the original observation
```

3 runs, 2 successes and a stall:

- **Linear, stocks and util.** Both slopes are negative (-0.91 each, from the coefficient table), so each of the 30 iterations lowers both by about \(0.1 \times 0.91 = 0.09\). Stocks fall 1.0% and util 2.7%, and the prediction climbs from 295.82 to 300.14.
- **Linear, Brent.** The slope is +2.38. Brent rises 1.91 $/bbl (2.7%) and the prediction reaches 300.36. The `changes` column lists the move; it used to hide anything under 5%.
- **Boost, Brent.** Nothing moves. A tree model is a step function: a 1% nudge (0.69 $/bbl) didn't cross a split, so \(g_j = 0\) and the step is 0 on every iteration. The text says "Target not reached" and "No change from the original observation".

The step is a fixed 0.1 times the raw slope, so it overshoots a nearby target (300.14 and 300.36 above 300) and the loop's 0.01 stopping tolerance is rarely met in 30 iterations. The `changes` column says which way it missed: "Overshot target" when the prediction went past 300, "Target not reached" when it stopped short. Both use the same 0.01 tolerance as the stopping rule.

The `feasibility` score, \(1/(1 + \bar r + 0.1\,k)\) with \(\bar r\) the mean relative change and \(k\) the number of inputs changed by more than 10%, rewards small moves. A search that barely moves scores close to 1 whether or not it got anywhere.

## A grid you can trust

### Worked example 5: a predict() grid over stocks

You don't need a search for 1 input. Put the week on a grid of stock levels, predict every row and read off where the price crosses 300. Every number in the table comes straight from `predict()`.

```python
grid = week_row.drop(columns="stocks").merge(
    pd.DataFrame({"stocks": np.arange(205.0, 251.0, 5.0)}), how="cross")
grid["boost"] = fits["boost"].predict(grid)[".pred"].astype(float).values
grid["linear"] = fits["linear"].predict(grid)[".pred"].values
w = week_row.iloc[0]
grid["generator"] = (95.0 + 2.38 * w["brent"] + 1.9 * w["crack"] - 0.35 * (grid["stocks"] - 232.0)
                     + 1.4 * np.clip(222.0 - grid["stocks"], 0, None) ** 1.5
                     - 1.2 * (w["util"] - 90.0))                       # noise-free truth
print(grid[["stocks", "boost", "linear", "generator"]].round(2).to_string(index=False))

fine = week_row.drop(columns="stocks").merge(
    pd.DataFrame({"stocks": np.arange(205.0, 235.01, 0.5)}), how="cross")
fine["boost"] = fits["boost"].predict(fine)[".pred"].astype(float).values
crossing = fine.loc[fine["boost"] >= 300.0, "stocks"].max()
print("boost reaches 300 at stocks <=", crossing,
      "| training weeks below that:", int((train["stocks"] < crossing).sum()),
      "| training min:", round(train["stocks"].min(), 1))
```

```text
 stocks  boost  linear  generator
  205.0 317.98  322.57     403.03
  210.0 317.98  318.01     361.35
  215.0 303.72  313.44     327.33
  220.0 298.14  308.87     303.61
  225.0 292.92  304.30     297.90
  230.0 290.60  299.74     296.15
  235.0 289.78  295.17     294.40
  240.0 287.17  290.60     292.65
  245.0 286.78  286.03     290.90
  250.0 287.33  281.47     289.15
boost reaches 300 at stocks <= 218.0 | training weeks below that: 20 | training min: 209.3
```

The boosted model needs stocks at 218 million bbl or lower before it says 300 for this week: a 16 million bbl draw. 20 of the 208 training weeks sat below that level, so the answer comes from data the model has seen; the linear model needs stocks near 230 (299.74 at 230, 304.30 at 225). Being a straight line, it asks for a much smaller draw.

The generator column is the check you only get with synthetic data. The noise-free truth crosses 300 between 225 and 220, closer to the boost answer, and below that the premium takes off: 361 cents at 210, 403 at 205.

Neither model follows it there. The linear model keeps its straight line, and the boosted model returns 317.98 at both 210 and 205 because there's no training week below 209.3 million bbl to split on, so trees hold the last leaf. Any answer below the training minimum is the model guessing.

![Predicted retail for the 2024-03-11 week as stocks are set from 205 to 250 million bbl, for the linear model, the boosted model and the noise-free generator. The boosted model crosses the target of 300 at 218 million bbl; below the training minimum of 209.3 the boosted curve is flat at 318 while the generator climbs past 400.](../images/ch73_counterfactual_grid.png)

Chapter 119 (Refusals, extrapolation and what an optimum means) covers how `py_optimize` refuses bounds that run past the data, and Chapter 110 (Choosing inputs for a fitted model) runs proper searches over 2 or more inputs with constraints. Chapter 137 asks the forward question: what a given shock does to the prediction.

> **Tip:** For 2 inputs, a cross join of 2 grids (say 10 stock levels by 10 utilisation levels) is 100 rows and one `predict()` call. That covers most "what would it take" questions a desk asks, and the table is the audit trail.

## Importance through time

Plain version first: the importance table in Chapter 153 is one number per input for the whole history. A desk head might ask whether crack mattered more last summer than this winter. `analyze_time_varying_importance()` cuts the data into overlapping date windows and scores each input in each window.

It scores one fitted model on each slice of data. Nothing is refit per window, so it can show where the model's reliance on an input shows up in the errors. It can't show that the model would have learned different weights from that year's data.

Windows first. The string is parsed by matching the word "month", "year", "week" or "day" and the leading integer (time_varying.py). Any other unit raises a `ValueError` that lists these four. The step is half the window (50% overlap), and windows with fewer than 30 rows are skipped. Windows are anchored on the final date and stepped backwards, so the newest weeks are always inside the last window.

```python
from py_story.analysis import analyze_time_varying_importance
from py_story.analysis.time_varying import _create_rolling_windows   # private helper, read for teaching

windows = _create_rolling_windows(gasoline, "week", "12 months")
print(len(windows), [(str(end.date()), len(rows)) for end, rows in windows])
print("last week in data:", gasoline["week"].max().date(), "| first test week:", test["week"].min().date())
print("weeks after the last window:", int((gasoline["week"] > windows[-1][0]).sum()))
```

```text
8 [('2021-06-23', 52), ('2021-12-23', 52), ('2022-06-23', 52), ('2022-12-23', 52), ('2023-06-23', 52), ('2023-12-23', 52), ('2024-06-23', 52), ('2024-12-23', 53)]
last week in data: 2024-12-23 | first test week: 2024-01-01
weeks after the last window: 0
```

8 windows of 52 or 53 weeks, ending on the 23rd of June and December. 2 things to know before reading results:

- The last window ends on the last date in the data, 2024-12-23, so no week is left out. Earlier versions stepped forward from the first date and stopped at 2024-07-06, which hid the newest 25 weeks.
- The model was fit on weeks up to 2023-12-25. The window ending 2023-12-23 is all training data; the one ending 2024-06-23 is half training, half held out; the one ending 2024-12-23 is almost entirely held out. Training windows describe fit and test windows describe generalisation, and the table mixes them.

### Worked example 6: permutation importance per window

With `method="permutation"`, each window's score for input \(j\) is

\[
I_j = \max\Big(0,\; \tfrac{1}{m}\sum_i \big(y_i - \hat y_i^{(\pi_j)}\big)^2 - \tfrac{1}{m}\sum_i \big(y_i - \hat y_i\big)^2\Big),
\]

the rise in mean squared error, in (cents/gal)², when column \(j\) is shuffled once within the window (time_varying.py). The shuffle uses its own generator, seeded with 42 by default, and skips the date column, so repeated calls agree and the date never appears as a feature.

```python
tv = analyze_time_varying_importance(fits["linear"], gasoline, date_col="week",
                                     target_col="retail", window_size="12 months",
                                     method="permutation")
print(tv.shape)
print(tv.head(6).round({"importance": 3}).to_string(index=False))
print(tv.pivot(index="date", columns="feature", values="importance").round(1))
```

```text
(40, 4)
      date feature  importance  importance_rank
2021-06-23   brent     228.098              2.0
2021-06-23   crack     340.196              1.0
2021-06-23  stocks     200.754              3.0
2021-06-23    util      14.499              4.0
2021-06-23  demand       2.326              5.0
2021-12-23   brent     368.643              1.0
feature     brent  crack  demand  stocks  util
date
2021-06-23  228.1  340.2     2.3   200.8  14.5
2021-12-23  368.6  327.3     5.6   147.1  19.2
2022-06-23  103.2  372.3     5.1   224.1  18.0
2022-12-23  172.1  328.5     1.6   208.2  13.6
2023-06-23  338.0  235.8     4.5   195.9  23.7
2023-12-23   81.9  251.8     2.3   154.8  21.5
2024-06-23  274.6  371.8     3.1   282.1  18.3
2024-12-23  229.8  384.6     0.0   222.1   5.3
```

The table has 5 inputs and no `week`: the function leaves the date column out of the shuffle and out of the scores. The linear model never reads `week` anyway, so shuffling it would have changed nothing.

Demand drops to exactly 0.0 in the window ending 2024-12-23, with util at 5.3 beside it. That's the `max(0, ...)` clip: when one shuffle happens to lower the error, the score is floored at 0 rather than reported as noise.

Crack leads in 6 of the 8 windows; Brent leads in the windows ending 2021-12-23 and 2023-06-23. Does stocks really nearly double, from 147.1 in the window ending 2021-12-23 to 282.1 in the one ending 2024-06-23? The shuffle is seeded, so rerunning the call returns this exact table. What matters is how far another seed would move it.

```python
from py_story.analysis.time_varying import _compute_permutation_importance   # private, to vary the seed

np.random.seed(1)
again = analyze_time_varying_importance(fits["linear"], gasoline, "week", "retail",
                                        window_size="12 months", method="permutation")
print("same table whatever np.random.seed says:", tv.equals(again))

runs = []
for seed in range(5):
    for end, rows in windows:
        scores = _compute_permutation_importance(fits["linear"], rows, "retail",
                                                 exclude=["week"], random_state=seed)
        runs.extend({"date": end, "feature": f, "importance": v} for f, v in scores.items())
spread = (pd.DataFrame(runs).query("feature in ['crack', 'stocks']")
          .groupby(["date", "feature"])["importance"].agg(["mean", "std"]).unstack().round(1))
print(spread)

beta = lin.extract_outputs()[1].set_index("variable")["coefficient"]
resid = gasoline["retail"] - fits["linear"].predict(gasoline)[".pred"].values
expected = {}
for end, rows in windows:
    e = resid.loc[rows.index]
    expected[end] = {f: 2 * beta[f] ** 2 * rows[f].var(ddof=0)
                        + 2 * beta[f] * np.cov(e, rows[f], ddof=0)[0, 1] for f in ["crack", "stocks"]}
print(pd.DataFrame(expected).T.round(1))
```

```text
same table whatever np.random.seed says: True
             mean          std
feature     crack stocks crack stocks
date
2021-06-23  431.1  192.8  55.0   27.5
2021-12-23  397.5  145.1  45.1   16.8
2022-06-23  440.7  196.5  90.4   47.3
2022-12-23  310.8  249.0  68.7   22.2
2023-06-23  272.5  173.8  44.6   21.1
2023-12-23  265.7  166.6  52.7   31.2
2024-06-23  411.4  289.4  83.2   62.3
2024-12-23  459.8  195.2  73.2   47.9
            crack  stocks
2021-06-23  402.0   172.5
2021-12-23  379.9   146.0
2022-06-23  396.9   204.9
2022-12-23  347.2   227.3
2023-06-23  281.1   164.1
2023-12-23  267.2   153.5
2024-06-23  378.6   245.6
2024-12-23  396.7   203.9
```

Across 5 seeds, the standard deviation of a single window's score runs from 45 to 90 for crack and from 17 to 62 for stocks. One permutation per input per window is a noisy measurement, and the fixed seed hides that by returning the same draw every time. Stocks' mean still moves from about 145 to about 290 across windows, more than most windows' seed spread.

The model never changed, so where does the movement come from? For a linear model you can work out what the shuffle costs on average. Write the window's residuals as \(e_i\) and the coefficient as \(\beta_j\); shuffling \(x_j\) changes each prediction by \(\beta_j(x_{\pi(i)j} - x_{ij})\), and averaging over all shuffles gives

\[
\mathbb{E}_\pi[I_j] \approx 2\beta_j^2\,\operatorname{Var}(x_j) + 2\beta_j\,\operatorname{Cov}(e, x_j)
\]

(before the clip at 0). The last table computes that per window, with no shuffling and no seed.

Both inputs' 5-seed means land within 64 of the formula in every window (at most 0.9 seed standard deviations), and they rise and fall with it. For crack the first term does most of the work. For stocks the variance term barely moves (153 to 200 across windows) and the covariance term swings the total, from -24 to 68, with its peak in the window ending 2024-06-23, which straddles the held-out year and its squeeze weeks.

So a change in this score comes from each window's data: how far the input moved that year and whether the model's misses lined up with it. A desk head reading "stocks mattered more in mid 2024" should hear "the model's misses tracked stocks more that year", which is a different sentence from "the market reacted more to stocks". Chapter 142 makes the same point for every sensitivity result: it describes the model.

![Two panels, crack and stocks, showing the permutation importance of the linear model in 8 rolling 12-month windows: the mean and one standard deviation over 5 seeds, the library's seed-42 value and the closed-form expectation. The seed spread is as large as many of the movements between windows.](../images/ch73_time_varying_seed_spread.png)

> **Note:** `py_sensitivity`'s PFI (Chapters 134 and 136) repeats each shuffle `n_repeats` times with a `random_state`. If you need a time-varying view you'd defend, run it on each window's rows yourself and keep the seed.

### Worked example 7: the other 2 methods

The default is `method="shap"`, and `method="coefficients"` is listed in the docstring. Here the first gives you nothing and the second gives you a table that doesn't change.

```python
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    shap_tv = analyze_time_varying_importance(fits["linear"], gasoline, "week", "retail",
                                              window_size="12 months")
print(shap_tv.shape, len(caught))
print(str(caught[0].message)[:68])
coef_tv = analyze_time_varying_importance(fits["linear"], gasoline, "week", "retail",
                                          window_size="12 months", method="coefficients")
print(coef_tv.shape, coef_tv.groupby("feature")["importance"].nunique().to_dict())
try:
    analyze_time_varying_importance(fits["linear"], gasoline, "week", "retail",
                                    window_size="26 fortnights", method="permutation")
except ValueError as e:
    print("ValueError:", e)
```

```text
(0, 4) 9
SHAP computation failed: SHAP package not installed. Install with: p
(40, 4) {'brent': 1, 'crack': 1, 'demand': 1, 'stocks': 1, 'util': 1}
ValueError: Cannot parse window size: '26 fortnights'. Use a positive integer followed by 'month(s)', 'year(s)', 'week(s)' or 'day(s)', e.g. '3 months'.
```

Without the `shap` package installed, each of the 8 windows warns and returns nothing, and a ninth warning reports the empty result: you get a `(0, 4)` frame. With `shap` installed it would call `fit.explain(window_rows)` and average the absolute SHAP values per feature; this chapter can't run that path, so it is untested here.

`method="coefficients"` reads the coefficient table, whose name column is `variable`, and returns 5 inputs for each of the 8 windows. The `nunique` dictionary shows why that table can't answer the question of the section: every input has exactly 1 distinct value, because the model isn't refit per window and its coefficients don't change. Use `"permutation"` for a view that moves with the data.

"26 weeks" parses now, so a half-year window can be written in the data's own unit. An unknown unit such as "26 fortnights" fails with an error that lists the accepted units.

## Where to go next

For how to check generated story sentences against known truth, see [Chapter 64](147-story-relationships-in-plain-language.md); for sentence templates, caveats and a pre-send checklist, see [Chapter 66](149-explaining-models-to-stakeholders.md).

## Exercises

1. Run `DiagnosticAnalyzer` on the forest's test residuals. Which groups fail, and does binning by stocks tell the same story as for the linear model?
2. Add a column `premium = np.clip(222 - stocks, 0, None) ** 1.5` to `train` and `test`, put it in the linear formula and refit. Rerun worked example 1 on the new fit's training split. Which tests now pass?
3. Write the update rule, `x_j += 0.1 * direction * g_j`, as your own loop around `fits["linear"].predict()`, and vary stocks alone. How many iterations does it take to get within 0.5 of 300, and what stock level does it land on? Compare with the grid and with `generate_counterfactuals()`.
4. Extend the grid to 2 inputs (stocks 210 to 235 by 2.5, util 85 to 95 by 1). List every combination where the boosted model predicts at least 300, and the one that needs the smallest stock draw.
5. Rerun worked example 6 on `fits["boost"]` with `window_size="1 year"` and 5 values of `random_state`. Does stocks' importance rise in the windows with the most weeks below 222 million bbl? Count those weeks per window to check.
6. Build a seeded time-varying table yourself: loop over the windows from `_create_rolling_windows`, call `py_sensitivity` PFI with `n_repeats=10, random_state=42` on each window's rows, and compare its spread with the single-shuffle version.
