# Chapter 134: Sensitivity analysis: how a fitted model responds to its inputs

![Part XII opener: a mixing desk of sliders sending ripples through a model cube to an output gauge, with a night owl touching a slider.](../images/art/art-part12-sensitivity-analysis.jpg)

A trader has a model of the gasoil crack spread. It forecasts well on weeks it never saw. Before anyone acts on it, the trader wants to know 2 things: which inputs move the number, and by how much.

Sensitivity analysis answers that question about the model. It perturbs the inputs of a fitted model and watches the predictions. It says nothing directly about the market; a model can lean on a column for reasons the market wouldn't recognise, and Chapter 142 argues that point in full.

This chapter opens Part XII. It builds the scenario every later chapter uses, runs permutation importance on held-out weeks and reads the result object field by field.

## Learning Objectives

- Say which question each family of methods answers: global importance, effect shape, deliberate shocks, screening and pairs
- Run `fit.sensitivity(test, method="pfi")` and the free function `sensitivity()` and show they return the same scores
- Read every column of `scores` and every key of `metadata` on a `SensitivityResult`, and use `top_n`, `filter_variables`, `to_frames` and `plot`
- Explain why permutation importance is read on held-out rows, and turn a drop in R squared into $/bbl
- Know the 11 `SUPPORTED_METHODS`, the default `perturb` for each and when raw runs as baked
- Run `sensitivity_caveats` before trusting a ranking

## Part XII at a glance

Part XII takes one fitted model and asks how it responds to its inputs, from 8 angles. Every chapter uses the same gasoil scenario, built by the same code block, so you can run any chapter on its own.

- **Chapter 134** (this one) sets up the scenario, runs permutation importance and explains the result object.
- **Chapter 136** (Effect curves: partial dependence, ICE and ALE) shows how the crack moves as one input sweeps its range.
- **Chapter 137** (Shocks, tornadoes and elasticities) answers "what does a 10% stock draw do?"
- **Chapter 138** (Screening every input with Morris elementary effects) is a cheap first pass over many inputs.
- **Chapter 139** (Finding interactions: 2-D PDP, 2-D ALE and the H-statistic) tests whether cold weather hurts more when stocks are tight.
- **Chapter 140** (How much to trust an importance ranking) puts intervals on the scores and checks them across time windows.
- **Chapter 141** (Comparing sensitivity across models, workflow sets and groups) lines up 2 models, 2 formulas and 3 hubs.
- **Chapter 142** (Recipes, time series and the limits of sensitivity) handles lag recipes and ARIMA, and says what a sensitivity result can't tell you.
- **Chapter 135** matches a question to a method, and prints the keyword check and the `n_jobs` warning.
- **Chapter 143** reads the caveat dicts stored on `metadata['caveats']`.
- **Chapter 144** scores the fits a backtest kept, with `keep_fits=True`.
- **Chapter 145** runs permutation importance on a survival fit and shows which calls the raw path accepts.
- **Chapter 146** follows the same PFI numbers into `ModelStory`, and names the dashboard and MCP method lists.
- **Chapter 147** works one winter stock draw on the boosted gasoil fit.

## The gasoil crack scenario

The gasoil crack is the price of diesel minus the price of crude, in $/bbl. It's modelled weekly at 3 trading hubs (nwe, med, usgc) over 120 weeks.

The data are **synthetic**. They come from a seeded random number generator so every number in this Part can be reproduced. They aren't market prices, and nothing here is a finding about a real hub.

| Column | Meaning | Unit |
|---|---|---|
| `crack` | gasoil crack spread (outcome) | $/bbl |
| `temp` | air temperature | deg C |
| `demand` | gasoil demand | kb/d |
| `stocks` | distillate stocks | days of cover |
| `freight` | tanker freight | $/t |
| `brent` | Brent crude, one path shared by the hubs | $/bbl |

The generator has 4 features built in on purpose, and later chapters lean on each one:

- temp and demand move together almost perfectly (cold weeks bring high demand).
- tight stocks and cold weather together add an extra premium, an interaction a linear model can't see.
- temp has no direct effect on the crack. It acts only through that interaction, and through demand in the data.
- freight and brent are independent of everything else and have small effects.

The last 36 weeks of every hub (108 rows) are held out as `test`. Sensitivity is read on `test`, never on the training rows.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, boost_tree
from py_workflows import workflow

rng = np.random.default_rng(3412)
n_weeks = 120
hub = np.repeat(["nwe", "med", "usgc"], n_weeks)
week = np.tile(pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON"), 3)
season = np.tile(np.cos(2 * np.pi * np.arange(n_weeks) / 52.0), 3)   # 1 in early January
temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, 3 * n_weeks)          # air temperature, deg C
demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, 3 * n_weeks)       # gasoil demand, kb/d
stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, 3 * n_weeks)  # days of cover
freight = rng.uniform(18.0, 42.0, 3 * n_weeks)                        # tanker freight, $/t
brent = np.tile(82.0 + 8.0 * np.sin(np.arange(n_weeks) / 9.0) + rng.normal(0, 2.0, n_weeks), 3)  # Brent, $/bbl
hub_gap = pd.Series(hub).map({"nwe": 0.0, "med": -1.5, "usgc": 1.0}).to_numpy()
crack = (4.0 + 0.025 * demand - 0.20 * (stocks - 34.0) + 0.06 * freight + 0.08 * brent
         + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
         + hub_gap + rng.normal(0, 1.0, 3 * n_weeks))                   # gasoil crack, $/bbl
gasoil = pd.DataFrame({"hub": hub, "week": week, "crack": crack, "temp": temp,
                       "demand": demand, "stocks": stocks, "freight": freight, "brent": brent})

cutoff = pd.Timestamp("2024-08-12")                  # last 36 weeks of each hub held out
train, test = gasoil[gasoil["week"] < cutoff], gasoil[gasoil["week"] >= cutoff]
formula = "crack ~ temp + demand + stocks + freight + brent"
lin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
gbm_fit = (workflow().add_formula(formula)
           .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1)
                      .set_mode("regression")).fit(train))
print(gasoil.shape, len(train), len(test))
print(round(gasoil["temp"].corr(gasoil["demand"]), 3))
```

```text
(360, 8) 252 108
-0.974
```

360 rows, 252 for training and 108 held out. The correlation of -0.974 between temperature and demand is the first thing to remember. It will bend every ranking in this chapter.

![Scatter of gasoil demand in kb/d against air temperature in deg C for all 360 weekly rows, with a fitted line falling from left to right; the points hug the line, and the correlation is -0.974.](../images/ch34_temp_demand_collinear.png)

2 fits come out of the block: `lin_fit`, a linear regression, and `gbm_fit`, a boosted tree model with 300 shallow trees. The boosted model can pick up the cold-and-tight interaction. The linear one can't.

### Worked example 1: how good are the 2 fits?

Sensitivity describes a model. If the model is poor, a careful description of it is still a description of a poor model. So check the test fit first.

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

from py_yardstick.metrics import r_squared, rmse

for name, f in [("linear", lin_fit), ("boosted", gbm_fit)]:
    pred = f.predict(test)[".pred"].reset_index(drop=True)
    truth = test["crack"].reset_index(drop=True)
    r2 = r_squared(truth, pred)["value"].iloc[0]
    err = rmse(truth, pred)["value"].iloc[0]
    print(f"{name:8s} r_squared {r2:.3f}  rmse {err:.3f}")
_, coefs, _ = lin_fit.extract_outputs()
print(coefs[["variable", "coefficient", "std_error"]].round(4).to_string(index=False))
```

```text
linear   r_squared 0.792  rmse 2.003
boosted  r_squared 0.833  rmse 1.797
 variable  coefficient  std_error
Intercept      23.8810     3.7001
     temp      -0.1588     0.0902
   demand       0.0200     0.0049
   stocks      -0.3966     0.0321
  freight       0.0607     0.0178
    brent       0.0572     0.0222
```

The left panel draws each linear coefficient with a 95% band; the right panel sets the 2 test errors side by side. Only temp's band crosses zero.

![Left: linear-fit coefficients for demand, stocks, temp, freight and brent with 95% bands; temp is -0.16 and its band crosses zero. Right: test RMSE of the linear fit (2.00, R squared 0.792) and the boosted fit (1.80, R squared 0.833) in $/bbl.](../images/ch34_fit_quality_coefficients.png)

Both fits explain about 80% of the variance on the 108 held-out weeks. The boosted fit is a little sharper, with a typical miss of 1.8 $/bbl against 2.0.

Look at the temp row of the linear fit. The generator gives temperature no direct effect, yet the fit puts -0.16 $/bbl per deg C on it, with a standard error of 0.09. That's the collinearity with demand at work: 2 columns that carry the same information share the credit in a way the data barely pin down.

## What sensitivity answers

Earlier chapters gave you 2 other ways to interrogate a model. Each answers a different question, and it pays to keep them apart.

| Tool | Question it answers | Unit of answer | Where |
|---|---|---|---|
| SHAP (`explain()`) | Which features drove this one prediction? | $/bbl per row | Chapter 58 |
| Conformal intervals | How wide should the band around a prediction be? | $/bbl interval | Chapter 29 |
| Sensitivity | How does the model's output respond when I move an input? | depends on method | this Part |

Inside sensitivity there are 5 families. Each gets its own chapter:

| Family | Methods | Question | Chapter |
|---|---|---|---|
| Global importance | `pfi` | How much worse does the model get without this input? | 34, 67 |
| Effect shape | `pdp`, `ice`, `ale` | How does the prediction move across the input's range? | 63 |
| Deliberate shocks | `oat`, `tornado`, `elasticity` | What does a 10% move do? | 64 |
| Screening | `morris` | Which of many inputs are worth a closer look? | 65 |
| Pairs | `pdp_2d`, `ale_2d` | Do 2 inputs act together? | 66 |

## Permutation importance on held-out weeks

In plain terms: take one column of the test data, shuffle it so it no longer lines up with the rest of the row, and score the model again. If the score collapses, the model was relying on that column. If nothing changes, the column could be deleted and the model wouldn't notice.

That's permutation feature importance, `method="pfi"`.

Here's the precise version. Let \(R^2_0\) be the model's R squared on the test rows, and \(R^2_{j,k}\) its R squared after shuffling column \(j\) on repeat \(k\). With \(K\) repeats,

\[
\text{importance}_j = \frac{1}{K}\sum_{k=1}^{K}\left(R^2_0 - R^2_{j,k}\right).
\]

The default is \(K = 10\) repeats with `random_state=42`, and the default score is R squared. `importance_std` is the spread of the 10 drops.

Why held-out rows? Because importance on the training rows measures what the model memorised.

A boosted model can lean hard on a noise column in training and get nothing from it on new weeks. On `test`, a column only scores if leaning on it helps forecasts the model didn't fit.

### Worked example 2: linear against boosted

The cells from here on reload the scenario first, so one cell runs without the generator above it.

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

lin_pfi = lin_fit.sensitivity(test, method="pfi")
gbm_pfi = gbm_fit.sensitivity(test, method="pfi")
cols = ["feature", "importance", "importance_std", "rank", "importance_category"]
print(lin_pfi.scores[cols].round(3).to_string(index=False))
print(gbm_pfi.scores[cols].round(3).to_string(index=False))
```

```text
feature  importance  importance_std  rank importance_category
 demand       0.432           0.032     1            critical
 stocks       0.389           0.067     2            moderate
   temp       0.091           0.014     3            moderate
freight       0.010           0.008     4               minor
  brent       0.006           0.005     5               minor
feature  importance  importance_std  rank importance_category
 stocks       0.494           0.116     1            critical
 demand       0.422           0.048     2            moderate
   temp       0.140           0.021     3            moderate
freight       0.021           0.012     4               minor
  brent       0.015           0.010     5               minor
```

For an analyst: both models say demand and stocks carry the forecast, and freight and brent barely register. Shuffling demand costs the linear model 0.42 of its R squared, a little over half of the 0.792 it had.

The 2 models disagree on the order at the top. The linear fit puts demand first; the boosted fit puts stocks first. That fits the generator: stocks enter the crack twice, once directly and once through the cold-weather interaction, and only the boosted model can use the second route.

![Grouped bars of permutation importance for demand, stocks, temp, freight and brent on the 108 test weeks, linear fit in blue and boosted fit in orange with error bars for the spread over 10 shuffles; demand leads on the linear fit and stocks on the boosted fit.](../images/ch34_pfi_linear_vs_boosted.png)

Is a gap of 0.07 between stocks and demand a real difference? The `importance_std` values (0.116 and 0.048) say the 10 shuffles disagree by about that much. Chapter 140 puts intervals on these numbers and shows the boosted stocks score moving from 0.431 to 0.518 when you change the seed.

Temperature is a trickier case.

Its score of 0.091 on the linear fit is real in the sense that the model uses the column. But the generator gives temp no direct effect, and shuffling one of a near-collinear pair breaks rows into combinations that never occur. Permutation importance on correlated inputs is split between them in ways that are hard to read.

> **Note:** `importance_category` is assigned by rank: the top 20% of features are `critical`, the next 30% `moderate` and the rest `minor` (`py_sensitivity/result.py`). With 5 features that's 1, 2 and 2. Temperature is `moderate` because it ranks third, whatever its score. Two cases are taken out of the rank bands. An importance of zero or less is `minor` whatever its rank, and an importance that could not be computed (NaN) is `undefined` with rank `<NA>`.

### Worked example 3: a drop in R squared, in $/bbl

A trader doesn't think in R squared. Turn the score into dollars.

One shuffle of demand is enough to see the mechanism. The left panel is the linear fit on the test weeks as they are; the right panel scores the same weeks after demand has been shuffled, so each week carries another week's demand:

![Two scatter plots of linear-fit prediction against actual crack on the 108 test weeks. Left, as observed: points hug the diagonal, R squared 0.792. Right, with demand shuffled: the points scatter widely around the diagonal, R squared 0.435.](../images/ch34_pfi_shuffle_demand.png)

*Synthetic gasoil scenario (seed 3412), linear fit, 108 test weeks. One shuffle drops R squared by 0.358; the library averages 10 shuffles and reports 0.432.*

R squared is \(1 - \text{MSE}/\text{Var}(y)\), so a drop of \(\Delta\) in R squared is a rise of \(\Delta \cdot \text{Var}(y)\) in mean squared error. The block below checks that by hand: it shuffles demand 10 times itself, then converts the library's score into a test RMSE.

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

truth = test["crack"].to_numpy()
base_pred = lin_fit.predict(test)[".pred"].to_numpy()
var_y = truth.var()

def r2(pred):
    return 1 - ((truth - pred) ** 2).mean() / var_y

shuffle_rng = np.random.default_rng(0)
drops = []
for _ in range(10):
    shuffled = test.copy()
    shuffled["demand"] = shuffle_rng.permutation(shuffled["demand"].to_numpy())
    drops.append(r2(base_pred) - r2(lin_fit.predict(shuffled)[".pred"].to_numpy()))
print(round(np.mean(drops), 3), round(np.std(drops), 3))
print(round(var_y, 3))
rmse0 = np.sqrt(((truth - base_pred) ** 2).mean())
rmse_shuffled = np.sqrt(rmse0 ** 2 + lin_pfi.scores.loc[0, "importance"] * var_y)
print(round(rmse0, 3), round(rmse_shuffled, 3))
```

```text
0.431 0.048
19.295
2.003 3.513
```

The 10 hand-made shuffles give 0.431, close to the library's 0.432. The small gap is a different random seed, and it's well inside one `importance_std`.

The test crack has a variance of 19.3 ($/bbl) squared. Feeding the linear model a demand column that has nothing to do with the week pushes its typical error from 2.0 to 3.5 $/bbl. That's the sentence to put in front of a desk.

![Bar chart of the linear fit's test RMSE in $/bbl after shuffling each column in turn, against a dashed line at the unshuffled 2.00; shuffling demand raises it to 3.51 and stocks to 3.39, while freight and brent barely move it.](../images/ch34_pfi_in_dollars.png)

You can ask the library for that scale directly. The `metric` keyword takes a scikit-learn scorer name when `perturb` is `"baked"`, and higher-is-better scorers keep the "drop" reading:

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

mse_pfi = lin_fit.sensitivity(test, method="pfi", metric="neg_mean_squared_error")
print(mse_pfi.metadata["metric"])
print(mse_pfi.scores[["feature", "importance", "rank"]].round(3).to_string(index=False))
```

```text
neg_mean_squared_error
feature  importance  rank
 demand       8.334     1
 stocks       7.503     2
   temp       1.755     3
freight       0.196     4
  brent       0.119     5
```

Each importance is now the rise in mean squared error, in ($/bbl) squared. Demand's 8.334 is 0.432 times 19.295, up to rounding, as the formula says. Same ranks, a unit a trader can square-root.

> **Note:** Both `perturb` paths take the same short `metric` names (`py_sensitivity/engines/pfi.py`). `"r_squared"`, `"mse"`, `"neg_mse"` and `"rmse"` map onto scikit-learn's scorer names, so `"neg_mse"` and `"neg_mean_squared_error"` give the same scores. A baked run also accepts any other `get_scorer` name; a raw run supports R squared, MSE and RMSE.

## Reading a SensitivityResult

Every method in the Part returns the same object, a `SensitivityResult`. It has 5 fields: `method`, `perturb`, `scores`, `curves` and `metadata`. Learn it once here and the later chapters only add rows to it.

```mermaid
flowchart LR
    A["WorkflowFit + test rows"] --> B["fit.sensitivity(test, method=...)"]
    B --> C["SensitivityResult"]
    C --> D["scores: one row per feature"]
    C --> E["curves: PDP, ICE, ALE, OAT rows"]
    C --> F["metadata: perturb, caveats, n_samples_used"]
```

### Worked example 4: every column and key

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

print(repr(gbm_pfi))
print(list(gbm_pfi.scores.columns))
meta = {k: v for k, v in gbm_pfi.metadata.items() if k not in ("duration_ms", "caveats", "caveats_scanned")}
print(meta)
print(gbm_pfi.scores[["feature", "baked_feature", "method", "model", "direction",
                      "sign_elasticity", "n_samples_used"]].to_string(index=False))
```

```text
SensitivityResult(method='pfi', perturb='baked', features=5, curve_rows=0)
['feature', 'baked_feature', 'method', 'importance', 'importance_std', 'rank', 'importance_category', 'model', 'model_id', 'group', 'direction', 'sign_elasticity', 'n_samples_used']
{'n_repeats': 10, 'random_state': 42, 'sample_size': None, 'n_observations': 108, 'n_jobs': 1, 'metric': None, 'feature_level': 'original', 'excluded_features': [], 'exclude_deterministic': True, 'target': 'crack'}
feature baked_feature method              model direction  sign_elasticity  n_samples_used
 stocks        stocks    pfi boost_tree_xgboost      <NA>              NaN             108
 demand        demand    pfi boost_tree_xgboost      <NA>              NaN             108
   temp          temp    pfi boost_tree_xgboost      <NA>              NaN             108
freight       freight    pfi boost_tree_xgboost      <NA>              NaN             108
  brent         brent    pfi boost_tree_xgboost      <NA>              NaN             108
```

The 13 score columns, in order:

| Column | Meaning here |
|---|---|
| `feature` | the name you'd use in a formula |
| `baked_feature` | the model column(s) behind it; differs once a recipe creates lags (Chapter 142) |
| `method` | `pfi` |
| `importance` | mean drop in the score |
| `importance_std` | spread of the drops across repeats |
| `rank` | 1 is the most important |
| `importance_category` | critical, moderate or minor, by rank; minor when the importance is zero or less; undefined when it is NaN |
| `model` | model type and engine, `boost_tree_xgboost` |
| `model_id`, `group` | filled when comparing fits or hubs (Chapter 141) |
| `direction`, `sign_elasticity` | filled by curve and shock methods (Chapters 136 and 137); empty for PFI |
| `n_samples_used` | rows scored: all 108 |

The `metadata` dict records how the run was made. `metric: None` means the default R squared. `target` was read off the formula, so you didn't have to pass it. There's also a `duration_ms` key with the run time in milliseconds; it changes on every run, which is why it's left out of the print. The `caveats` and `caveats_scanned` keys are left out too; the caveats section below reads them.

`curves` is `None` for PFI because a permutation score has no shape. The curve methods in Chapter 136 fill it.

### Worked example 5: the helper methods

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

print(gbm_pfi.top_n(2)[["feature", "importance", "rank"]].round(3).to_string(index=False))
stocks_only = gbm_pfi.filter_variables(["stocks"])
print(repr(stocks_only))
scores, curves = gbm_pfi.to_frames()
print(type(scores).__name__, curves)
fig = gbm_pfi.plot()
print(type(fig).__name__, fig.layout.title.text, len(fig.data))

from py_sensitivity import importance_bar
fig2 = importance_bar(gbm_pfi, top_n=3, title="Boosted PFI, top 3")
print(fig2.layout.title.text, len(fig2.data[0].y))
```

```text
feature  importance  rank
 stocks       0.494     1
 demand       0.422     2
SensitivityResult(method='pfi', perturb='baked', features=1, curve_rows=0)
DataFrame None
Figure Feature importance (pfi) 1
Boosted PFI, top 3 3
```

- `top_n(2)` keeps the 2 best ranks. When `model_id` or `group` is filled it takes the top 2 within each one.
- `filter_variables(["stocks"])` returns a new `SensitivityResult` holding only the stocks row (and its curve rows, if any). The original is untouched.
- `to_frames()` hands back `(scores, curves)` as plain objects, which is handy for writing to a file or a dashboard.
- `plot()` returns a plotly `Figure` and picks the chart from the method: an importance bar for PFI. `importance_bar` is the same chart with the knobs exposed. Neither shows the figure; call `.show()` yourself in a notebook.

## One dispatcher, 11 methods

`fit.sensitivity(...)` is a thin wrapper that hands everything to the free function `sensitivity(fit, data, method=...)` in `py_sensitivity`. That free function also takes the same arguments for a bare `ModelFit`, and it's where the keyword arguments live, among them `n_repeats`, `sample_size`, `random_state`, `exclude_features` and `n_jobs`. A keyword the method does not take raises `SensitivityError` and lists the names it accepts. Pass that keyword as `None` when one caller sends a shared bag of options and this method should skip the option. PFI accepts `n_jobs` and then ignores every value other than 1 or `None`: it warns, and `metadata['n_jobs']` stays 1, because the shuffles run in one process. Chapter 135 prints both cases.

### Worked example 6: the free function and the method list

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

from py_sensitivity import sensitivity, SUPPORTED_METHODS, SensitivityError

free = sensitivity(gbm_fit, test, method="pfi")
print(free.scores[["feature", "importance"]].equals(gbm_pfi.scores[["feature", "importance"]]))
print(sorted(SUPPORTED_METHODS))
try:
    gbm_fit.sensitivity(test, method="shap")
except SensitivityError as exc:
    print(type(exc).__name__, str(exc)[:60])
```

```text
True
['ale', 'ale_2d', 'elasticity', 'h_statistic', 'ice', 'morris', 'oat', 'pdp', 'pdp_2d', 'pfi', 'tornado']
SensitivityError Method 'shap' is not supported in this phase. Supported meth
```

Same seed, same scores, and 11 methods in the list.

The list includes `h_statistic`, Friedman's interaction measure, which Chapter 139 covers. Any name outside the list raises `SensitivityError` before anything runs.

### The perturb setting and its fallback warning

Every method perturbs the data at one of 2 points, chosen by `perturb`:

- `"baked"` perturbs the columns the model actually sees, after the formula or recipe has run.
- `"raw"` perturbs the columns you passed in, then reruns the preprocessing. That matters when a recipe builds lags from a column: a shock to raw stocks then flows into `stocks_lag_1` too.

Each method has its own default (`py_sensitivity/core.py`):

| Default `"baked"` | Default `"raw"` |
|---|---|
| `pfi`, `pdp_2d`, `ale`, `ale_2d`, `h_statistic` | `pdp`, `ice`, `oat`, `tornado`, `elasticity`, `morris` |

On a plain formula workflow like `gbm_fit`, raw and baked give the same answer, because nothing in the preprocessing looks back in time. So the dispatcher runs a raw method as baked on such a fit. It does that without a word when raw was only the default, and warns when you asked for raw yourself:

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    tor = gbm_fit.sensitivity(test, method="tornado")
print(tor.perturb, sum("perturb=" in str(w.message) for w in caught))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    tor_r = gbm_fit.sensitivity(test, method="tornado", perturb="raw")
print(tor_r.perturb, len(caught))
print(str(caught[0].message))
print(tor_r.scores[["feature", "importance"]].round(3).to_string(index=False))
try:
    gbm_fit.sensitivity(test, method="pfi", perturb="shuffled")
except SensitivityError as exc:
    print(exc)
```

```text
baked 0
baked 1
perturb='raw' requested on a non-time-series workflow with no history-dependent recipe steps; falling back to perturb='baked' (functionally identical, but cheaper).
feature  importance
 stocks       2.566
 demand       1.774
freight       0.584
  brent       0.506
   temp       0.247
Invalid perturb='shuffled'. Use 'baked' or 'raw'.
```

Both results say what actually ran: `perturb` reads `'baked'`. The warning only appears on the explicit request, so the default calls in the later chapters run silently. Only `"baked"` and `"raw"` are accepted.

The tornado scores preview Chapter 137. A plus or minus 10% shock to stocks moves the boosted fit's average prediction across a range of 2.6 $/bbl, and temp comes last, because 10% of a temperature in deg C is less than 1 degree.

## Caveats you should run every time

`sensitivity()` runs `sensitivity_caveats` for you and stores what it finds in `result.metadata['caveats']`, so read that list before you quote a ranking. Pass `caveats=False` to skip the scan. The function is also public, so you can call it yourself on any method and data pair.

### Worked example 7: the correlated pair

```python
import sys
sys.path.insert(0, "textbook/scripts")
from generate_part12_sens_figures import chapter_34_state
globals().update(chapter_34_state())  # scenario, both fits, both PFI results

from py_sensitivity import sensitivity_caveats

for c in sensitivity_caveats("pfi", test, target="crack"):
    print(c["code"])
    print(c["pairs"])
    print(c["message"])
print(sensitivity_caveats("ale", test, target="crack"))
nwe_test = test[test["hub"] == "nwe"]
print(sensitivity_caveats("pfi", nwe_test, target="crack", features=["stocks", "freight"]))
```

```text
correlated_features
[['temp', 'demand', 0.9652269132657405]]
Highly correlated features: temp~demand (0.97). permutation importance is split or understated across correlated features, so individual ranks are unreliable.
[]
[{'code': 'small_sample', 'message': 'Only 36 rows; rankings and curves can change with a different sample.'}]
```

Each caveat is a dict with a `code` and a `message`, plus details such as `pairs`. 3 things come out of this block:

- For PFI on the full test window, temperature and demand correlate at 0.97, so their individual ranks are unreliable. That's the warning the temp row needed in worked example 2.
- ALE doesn't trigger the correlation check. It's built to stay on the data when inputs move together, and Chapter 136 shows why. Pass `n_bins` and the same function checks whether ALE bins are too thin.
- On one hub's 36 test weeks, the `small_sample` code fires below the default of 100 rows.

The correlation check runs for `pfi`, `pdp`, `ice`, `morris`, `oat`, `tornado` and `elasticity`. The threshold is `corr_threshold=0.8` and the row floor is `min_rows=100`; both are keyword arguments.

> **Tip:** When 2 inputs carry the same information, score them as one. Chapter 140 shows `groups={"weather": ["temp", "demand"]}`, which shuffles the pair together and gives a single, stable score.

> **Coming from R?** The closest R tools are `vip::vi_permute()` for permutation importance and the `DALEX` family (`model_parts()`, `model_profile()`) for importance and profiles. py-tidymodels puts every method behind one call, `fit.sensitivity(data, method=...)`, and returns one tidy object for all of them.

## Permutation importance on a survival model

PFI also runs on `survival_reg()`. It can't score by R squared there, so it uses Harrell's concordance index (C-index): the share of comparable pairs of subjects whose predicted survival times come out in the right order. Importance is the baseline C-index minus the C-index after shuffling one predictor, so a bigger number means the model leans on that column more.

The data are the Rossi recidivism study that ships with `lifelines` (432 released prisoners, followed for up to 52 weeks), plus one column of random noise added to show what an unrelated input scores. `lifelines` is an optional extra.

```python
import numpy as np
from lifelines.datasets import load_rossi
from py_parsnip import survival_reg

rossi = load_rossi()
rossi["noise"] = np.random.default_rng(0).normal(size=len(rossi))
fit = survival_reg().fit(rossi, "Surv(week, arrest) ~ fin + age + prio + noise")
res = fit.sensitivity(method="pfi", data=rossi, target="week",
                      n_repeats=10, random_state=1)
print(res.scores[["feature", "importance", "importance_std", "rank"]].round(4))
```

```text
  feature  importance  importance_std  rank
0     age      0.0660          0.0109     1
1    prio      0.0466          0.0093     2
2   noise      0.0141          0.0070     3
3     fin      0.0089          0.0101     4
```

The chart below draws the same scores with the spread over the 10 shuffles as error bars.

![Horizontal bars of permutation importance by concordance index on the Rossi model: age 0.066 and prio 0.047 are clear of their error bars, the noise column is 0.014, and fin is 0.009 with an error bar reaching back to zero.](../images/ch34_survival_pfi_cindex.png)

Age and prior convictions (`prio`) carry the model. Financial aid (`fin`) scores 0.0089 with a spread of 0.0101, which is within noise of zero, and the pure-noise column scores a little higher than it. Noise isn't exactly zero because the fitted model has a coefficient on it, so shuffling it does move the predictions. The useful reading is the order of magnitude: two inputs clearly matter and the other two don't stand out.

Pass `target=` the time column. The only metric on this path is the concordance index; `metric="r2"` raises a `SensitivityError` that names it. `n_jobs` is ignored here, and rows with a missing time, event or predictor are dropped before scoring. Only PFI has been run on survival fits; the other methods are untested there.

## Where the Part goes

Permutation importance tells you which inputs matter. It doesn't tell you which way they push, whether the push is straight or bent, or whether it depends on another input. That's the job of the next 5 chapters.

Chapter 136 draws the curves and Chapter 137 applies the shocks a desk asks for. Chapter 138 screens all inputs at once.

Chapter 139 tests the cold-and-tight interaction directly. Chapter 140 asks how much of each ranking is noise.

Chapter 141 then compares models and hubs, and Chapter 142 takes the methods into lag recipes and ARIMA. Chapters 135, 143, 144, 145, 146 and 147 pick a method, read the caveat list, score stored backtest fits, run the survival path, and follow one winter shock. The internals of variable resolution (how `stocks` maps to `stocks_lag_1`) are covered in the `py_sensitivity` section of Chapter 157 and aren't repeated here.

> **py-tidymodels Extra:** If you plan to search a model's inputs with `optimize_inputs` (Chapter 110, Choosing inputs for a fitted model), run sensitivity first. An input with near-zero importance won't pay as a lever, and Chapter 119 (Refusals, extrapolation and what an optimum means) explains why a high importance still isn't permission to act on it.

## Summary

- Sensitivity analysis perturbs a fitted model's inputs and reads the change in its predictions. It describes the model, and Chapter 142 covers what that leaves out.
- Permutation importance (`method="pfi"`) is the mean drop in R squared on held-out rows when one column is shuffled, over 10 repeats by default. On the gasoil test weeks the linear fit ranks demand first (0.432) and the boosted fit ranks stocks first (0.494).
- On a `survival_reg()` fit, PFI scores by concordance index instead. On Rossi with a noise column, `age` (0.066) and `prio` (0.047) led, `fin` (0.009) was within noise of zero, and only `metric=None` or `"concordance"` is accepted.
- A drop of \(\Delta\) in R squared is a rise of \(\Delta \cdot \text{Var}(y)\) in MSE. Shuffling demand takes the linear model's test RMSE from 2.0 to 3.5 $/bbl; `metric="neg_mean_squared_error"` reports the rise directly.
- `SensitivityResult` holds `method`, `perturb`, `scores`, `curves` and `metadata`, with 13 standard score columns and helpers `top_n`, `filter_variables`, `to_frames` and `plot`.
- `fit.sensitivity()` and `sensitivity(fit, ...)` give identical results. `SUPPORTED_METHODS` has 11 entries; anything else raises `SensitivityError`.
- 6 methods default to `perturb="raw"`. On a formula workflow with no history-dependent steps they fall back to baked. The fallback warns only when you passed `perturb="raw"` yourself.
- `sensitivity_caveats` flags the temp~demand correlation of 0.97 for PFI and small samples below 100 rows. Run it before quoting a rank.

## Exercises

1. Rerun permutation importance on the boosted fit with `n_repeats=30`. How far does each score move, and does the stocks/demand order hold? Compare your answer with Chapter 140.
2. Score the linear fit on the training rows instead of `test`. Which features gain importance, and why is that number the wrong one to report?
3. Use `metric="neg_mean_squared_error"` on the boosted fit and convert the stocks score into a test RMSE, as in worked example 3. How much worse does a typical forecast get?
4. Refit both models with `crack ~ demand + stocks + freight + brent` (no temp). What happens to demand's importance? Use the caveat from worked example 7 to explain it.
5. Run `sensitivity_caveats("ale", test, target="crack", n_bins=20)` and read the message. What `n_bins` would clear it on 108 rows?
6. Build `winter = test[test["temp"] < 4]` and run PFI on it with both fits. Does stocks gain ground on the boosted fit in cold weeks? Check the row count with `sensitivity_caveats` before you answer.
