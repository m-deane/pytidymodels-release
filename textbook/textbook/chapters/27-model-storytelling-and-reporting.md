# Chapter 152: Model storytelling and reporting

The head of the fuels desk doesn't want a coefficient table. She wants 3 sentences: what moves the pump price, how far off the model usually runs, and whether she can lean on it next quarter.

`ModelStory` writes a first draft of those sentences from a fitted model. It's a good draft, wrong in places, and some of its numbers depend on which split you ask for.

Your job in this chapter is to read the draft line by line and check every claim before it reaches her.

This chapter opens the second half of Part XIII, the storytelling half. Chapters 149, 150 and 151 asked whether to combine the 3 gasoline models. From here on the question is what you can say about the boosted model, and what you mustn't.

If you only act on the result, here's the short version. On the 52 held-out weeks the boosted model explains 90% of the variance in retail gasoline and misses by 8.21 cents a gallon (rmse), with crack and Brent carrying most of the forecast.

The generated summary gets those right. The section "Where the draft is still wrong" lists the 2 slips that remain after the library fixes the section covers.

## Learning Objectives

- Build a `ModelStory` from a fitted model, training data, `target_col` and `feature_units`
- Evaluate on the held-out year first, and explain why `generate_executive_summary()` defaults to `split="test"`
- Contrast the train and test headlines, and read the fallback warning when a fit has no test split
- Read each section of the generated summary and check its claims against the data
- Check what the summary still gets wrong: directions for a feature with no effect, and a percentage of the wrong mean
- Say what changes when you pass a `ModelFit` instead of a `WorkflowFit`, and which sections follow `split=` and `max_features`
- Find your way around the rest of the story half

## The scenario

The data are **synthetic**. They come from a seeded random number generator, so every number in this chapter can be rerun. They aren't market prices, and nothing here is a finding about a real market.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent crude ($/bbl), the RBOB crack ($/bbl), US gasoline stocks (million bbl), refinery utilisation (%) and gasoline demand (million b/d). The generator has 3 features built in on purpose, and this chapter checks the story against each one:

- **A tight-stock premium.** Below 222 million bbl, retail gains `1.4 * (222 - stocks) ** 1.5` cents.
- **Demand does nothing.** It moves with the season, and the generator gives it no effect on price.
- **Brent's slope is 2.38** cents/gal per $/bbl.

The first 208 weeks are `train` and the last 52 are `test`. The block is the same in every chapter of Part XIII; `folds` and `wf_set` aren't used here.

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

## What a stakeholder needs

A desk head reads a model summary for 3 things. How good is it on weeks it hasn't seen? What drives it, which way, and where does it break?

Each of those has a trap. Fit quality is easy to quote from the training rows, where a boosted model looks close to perfect.

Drivers are easy to read as causes. And "where it breaks" depends on which residuals you look at.

`ModelStory` takes 3 required arguments and 3 optional ones:

| Argument | What it is | What it changes |
|---|---|---|
| `fit` | a fitted `WorkflowFit` or `ModelFit` | the model being described |
| `data` | a data frame with the target column | the rows importance and effect curves are computed on, and the "trained on N observations" count |
| `target_col` | the outcome's name | every sentence that names the target |
| `causal_graph` | an optional graph frame | nothing yet: the story stores it and no method reads it |
| `domain_knowledge` | an optional `{feature: description}` dict | which features get a causal label, from your own text (Chapter 156) |
| `feature_units` | an optional `{feature: unit}` dict | the unit phrasing in feature stories (Chapter 153) |

Pass `train` as `data` here. The summary's scope sentence and its target statistics come from it, and importance is computed on it (Chapter 153 repeats the importance on `test`).

The fit itself carries the metrics. That's why the first step comes before `ModelStory` is built.

## A first story

Evaluate on the held-out year first. `evaluate(test)` scores the fit on the 52 weeks and adds `test` rows to its outputs and stats, so the story has a held-out number to lead with.

One choice to make before you run it. `WorkflowFit.evaluate()` takes `inplace`. With `inplace=True` it changes the fit and returns the same object, so `fits["boost"]` carries the test split for every later reader in your session. With `inplace=False` it returns an evaluated copy and leaves `fits["boost"]` alone. Today the default is `True`, and leaving `inplace` out raises a `FutureWarning` because the default will flip to `False`. This chapter passes `inplace=False` and keeps the result under its own name.

`py_story` also prints notices on stderr as it works. With shap not installed, importance falls back from SHAP to permutation, and the effect curves fall back from `perturb='raw'` to `perturb='baked'`. Both are expected here, so the block switches them off; the next sections switch warnings back on where they matter.

### Worked example 1: the full summary

```python
import warnings
from py_story import ModelStory

warnings.filterwarnings("ignore", category=UserWarning)   # SHAP and perturb fallback notices
boost = fits["boost"].evaluate(test, inplace=False)
print(boost is fits["boost"], sorted(set(fits["boost"].extract_outputs()[0]["split"])))
story = ModelStory(boost, train, "retail", feature_units=units)
summary = story.generate_executive_summary()
print(summary)
```

```text
False ['train']
EXECUTIVE SUMMARY

The model was trained on 208 observations with 5 predictor variables. The target variable retail has mean 314.01, standard deviation 26.00, range [247.98, 393.50] in the training set.

HOW THE MODEL WORKS:
This gradient boosting model builds decision trees sequentially, where each new tree focuses on correcting the errors of the previous ones. Starting from a simple baseline prediction, it iteratively adds trees that target the observations where prior predictions were least accurate. The learning rate of 0.05 controls how much each tree contributes — lower rates require more trees but generally produce more robust models. This iterative error-correction approach is particularly effective at capturing complex nonlinear relationships and feature interactions. This model type is well-suited to the data: 2 of 5 analyzed features show nonlinear or threshold relationships that tree-based models handle naturally.

The model achieves excellent (R² = 0.90) predictive fit for retail, explaining 90% of the total variance. The root mean squared error (RMSE) is 8.21, representing a typical prediction error of approximately 2.6% of the average retail. The mean absolute error (MAE) of 5.44 reflects the mean absolute deviation between predictions and actual retail values. On average, predictions deviate from actuals by 1.7% (mean absolute percentage error).

RESIDUAL PATTERNS:
Residual analysis suggests the model tends to underpredict retail on average (mean residual: 1.01). The residual distribution is skewed to the right (skewness: 2.09), suggesting the model struggles more with high retail values.

KEY DRIVERS:
[PREDICTIVE] crack: crack is a critical feature and ranks as the 1st most important predictor, accounting for 40% of model influence — 1.0x more influential than the next feature (brent at 38%). Higher crack is associated with higher retail, by about 45.36 over its effect curve. Causality not established — treat as a predictive indicator only.
[PREDICTIVE] brent: brent is a critical feature and ranks as the 2nd most important predictor, accounting for 38% of model influence — 1.9x more influential than the median feature. Higher brent is associated with higher retail, by about 50.24 over its effect curve. Causality not established — treat as a predictive indicator only.
[PREDICTIVE] stocks: stocks is a moderately important feature and ranks as the 3rd most important predictor, accounting for 20% of model influence — ranks near the median importance level, well below the dominant feature. Higher stocks is associated with lower retail, by about 42.46 over its effect curve. Causality not established — treat as a predictive indicator only.
[PREDICTIVE] util: util is a feature and ranks as the 4th most important predictor, accounting for 1% of model influence — 20.9x less influential than the median feature. Higher util is associated with lower retail, by about 8.42 over its effect curve. Causality not established — treat as a predictive indicator only.
[PREDICTIVE] demand: demand is a feature and ranks as the 5th most important predictor, accounting for 0% of model influence — 74.4x less influential than the median feature. Higher demand tends to be associated with lower retail, by about 3.42 over its effect curve. Causality not established — treat as a predictive indicator only.

The model uses 5 features in total. The top 5 features (crack, brent, stocks, util, and demand) account for 100% of total model influence. Importance is relatively balanced across the top features, with no single variable dominating predictions. 3 features contribute more than 5% of total importance; the remaining 2 have minor individual impact.

MODEL STRENGTHS & LIMITATIONS:
Key strengths of this model include: strong overall predictive accuracy (R² = 0.90); captures nonlinear and threshold effects (2 features); diverse feature set reduces dependence on any single variable.
```

`True` on the first line is the in-place update. Then come the sections, and the headline says excellent, R² 0.90, rmse 8.21. Those are held-out numbers.

Crack and Brent lead the drivers, stocks follows, and util and demand trail far behind.

Two parts of the page follow the split you asked for. The performance paragraph quotes the test rows, and so does the residual paragraph (mean 1.01, skewness 2.09). The "HOW THE MODEL WORKS:" paragraph comes from the model spec, read through the `WorkflowFit` to the fit inside it.

That's a fair first page. Most of the run time goes on the effect curves for each driver, so expect a wait of seconds to minutes depending on the machine.

The em dashes and the bracketed labels in that text are the library's. Quote generated text exactly as it comes out, then write your own sentences around it.

## Train or test: which numbers lead

A boosted model with 300 trees fits its training rows very closely. Ask the story for the training split and watch the headline change.

### Worked example 2: the same model, 2 headlines

```python
def perf(text):
    return next(p for p in text.split("\n\n") if p.startswith("The model achieves"))

print("train:", perf(story.generate_executive_summary(split="train")))
print("all:  ", perf(story.generate_executive_summary(split="all")).split(". ")[0])
_, _, stats = boost.extract_outputs()
print(stats[stats["metric"].isin(["r_squared", "rmse", "mae", "mape"])]
      .pivot(index="metric", columns="split", values="value").round(3))
```

```text
train: The model achieves excellent (R² = 1.00) predictive fit for retail, explaining 100% of the total variance. The root mean squared error (RMSE) is 1.79, representing a typical prediction error of approximately 0.6% of the average retail. The mean absolute error (MAE) of 1.35 reflects the mean absolute deviation between predictions and actual retail values. On average, predictions deviate from actuals by 0.4% (mean absolute percentage error).
all:   The model achieves excellent (R² = 1.00) predictive fit for retail, explaining 100% of the total variance
split          test     train
metric
mae        5.441177  1.348126
mape        1.71263  0.433099
r_squared  0.904717  0.995213
rmse       8.214132   1.79434
```

On the training weeks the same model "explains 100% of the total variance" with an rmse of 1.79. On the held-out weeks it's 0.90 and 8.21. The gap between 1.79 and 8.21 is the overfit a stakeholder never sees if you headline the wrong row.

![Left, grouped bars of RMSE and MAE for the boosted model on the training and test weeks: RMSE 1.79 and 8.21, MAE 1.35 and 5.44. Right, R-squared of 0.995 on training and 0.905 on test.](../images/ch27_train_vs_test_fit.png)

*The stats table above as bars. The summary quotes one of these two splits in its headline, which is why split="test" is the default.*

That's why `split="test"` is the default. The source says so in the docstring: the default "prevents the summary from reporting in-sample R²≈1 as the headline figure for models that have been evaluated on a held-out set".

`split="all"` doesn't average anything. It passes every stats row to the narrator, which takes the first match for each metric (`_stat` in `py_story/narrative/model_narrator.py`), and the train rows come first. So "all" headlines the training numbers too.

Look at the MAPE line in the training paragraph: 0.4%. The stats table says 0.433, and MAPE there is already a percentage, \(100 \times\) the mean of \(|y_i - \hat y_i| / |y_i|\). On the test rows it's 1.713, which prints as 1.7%.

The narrator treats the `metric`/`value` stats that `extract_outputs()` returns as percentages and quotes them as they are. Only a wide-format frame (one column per metric) gets the "is this a fraction?" check, which rescales a MAPE at or below 1.

In maths, the 3 headline numbers are

\[
R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}, \qquad
\text{rmse} = \sqrt{\tfrac{1}{n}\textstyle\sum_i (y_i - \hat y_i)^2}, \qquad
\text{mape} = \tfrac{100}{n}\textstyle\sum_i \left|\tfrac{y_i - \hat y_i}{y_i}\right|,
\]

each computed over the rows of one split.

### Worked example 3: no test split, and the fallback

What if the fit was never evaluated? Fit a fresh linear workflow and ask for the default summary with warnings recorded.

```python
fresh = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fresh_text = ModelStory(fresh, train, "retail", feature_units=units).generate_executive_summary()
for w in caught:
    if "split=" in str(w.message):
        print(w.category.__name__ + ":", w.message)
print(perf(fresh_text))
```

```text
UserWarning: generate_executive_summary: split='test' not found in stats; falling back to 'train'.
The model achieves good (R² = 0.89) predictive fit for retail, explaining 89% of the total variance. The root mean squared error (RMSE) is 8.65, representing a typical prediction error of approximately 2.8% of the average retail. The mean absolute error (MAE) of 6.04 reflects the mean absolute deviation between predictions and actual retail values. On average, predictions deviate from actuals by 1.9% (mean absolute percentage error).
```

The story still renders, and nothing in its text says the 0.89 is in-sample. The only signal is a `UserWarning` on stderr, which a notebook may show and a scheduled report job will probably swallow.

So treat the warning as an error in anything automated. `warnings.simplefilter("error", UserWarning)` around the call turns it into an exception; or check that `"test"` is in `stats["split"]` before you build the story.

> **Warning:** The fallback is to `"train"`, the in-sample number. A fresh linear fit's training R² of 0.89 sits well above its held-out 0.77 (Chapter 155 builds that comparison for all 3 models). Evaluate first.

## Reading the summary line by line

Go back to the test summary from worked example 1 and check each section against something you can compute.

| Section | What it claims | Where the number comes from |
|---|---|---|
| Scope | 208 observations, 5 predictors, target mean 314.01 | `len(data)`, the full importance table's length, `data[target_col]` |
| Performance | R² 0.90, rmse 8.21 (2.6% of the average), mae 5.44, MAPE 1.7% | the fit's stats for the chosen split; the 2.6% divides by the **training** mean |
| RESIDUAL PATTERNS | mean 1.01, skewness 2.09 | the rows of `extract_outputs()` for the chosen split |
| KEY DRIVERS | rank, share of influence, direction | importance on `data`, effect-curve slopes |
| Coverage | "uses 5 features", "top 5 account for 100%" | the importance table again |
| STRENGTHS & LIMITATIONS | "captures nonlinear and threshold effects (2 features)" | effect-curve shapes |

The share of influence for feature \(j\) is its importance over the sum of the table's importances,

\[
\text{share}_j = \frac{I_j}{\sum_{k \in \text{table}} I_k},
\]

where \(I_j\) is the permutation importance on `data` (`feature_narrator.py:278`). The sum runs over the rows in the table, which matters in a moment.

### Worked example 4: checking residuals and directions

```python
from scipy.stats import skew

outputs, _, _ = boost.extract_outputs()
print(outputs["split"].value_counts().to_dict())
for name, rows in [("pooled", outputs), ("train", outputs[outputs["split"] == "train"]),
                   ("test", outputs[outputs["split"] == "test"])]:
    r = rows["residuals"]
    print(f"{name:6s} n={len(r):3d}  mean {r.mean():5.2f}  skew {skew(r):5.2f}")

test_rmse = stats.query("metric == 'rmse' and split == 'test'")["value"].iloc[0]
print(round(100 * test_rmse / train["retail"].mean(), 1), round(100 * test_rmse / test["retail"].mean(), 1))

for col, true_slope in [("brent", 2.38), ("demand", 0.0)]:
    lo, hi = train[col].quantile([0.05, 0.95])
    move = (boost.predict(test.assign(**{col: hi}))[".pred"]
            - boost.predict(test.assign(**{col: lo}))[".pred"]).mean()
    print(f"{col:6s} {lo:6.2f} -> {hi:6.2f}: model {move:6.2f} cents, generator {true_slope * (hi - lo):6.2f}")
```

```text
{'train': 208, 'test': 52}
pooled n=260  mean  0.20  skew  3.99
train  n=208  mean -0.00  skew -0.29
test   n= 52  mean  1.01  skew  2.09
2.6 2.7
brent   63.12 ->  82.15: model  41.22 cents, generator  45.30
demand   8.32 ->   9.53: model  -1.00 cents, generator   0.00
```

3 checks, 3 results.

The residual paragraph follows `split=`. With the default it describes the 52 held-out residuals: mean 1.01, so the model runs low, and skewness 2.09. The pooled numbers in the first line of the output (mean 0.20, skew 3.99) are what the paragraph would say if it read all 260 rows, and they're larger than either split's skew because a tight cluster of training residuals sits next to a handful of large test misses.

Ask for `split="train"` and the paragraph describes the training residuals instead (mean about 0, skew -0.29). Chapter 149 traced the test misses to tight-stock weeks. The sentence a desk head needs ("the model runs low when stocks get tight") isn't in the summary.

The 2.6% divides the test rmse by the training mean. Against the test year's own mean it's 2.7%. Small here, but on a trending series the 2 means can drift far apart.

And the directions. Moving Brent from its 5th to its 95th training percentile moves the boosted model's prediction by 41.22 cents, 91% of the generator's 45.30; trees flatten a little at the ends of their range.

Moving demand from its 5th to its 95th percentile moves the prediction by about 1 cent, in a generator where demand has no effect at all. The summary still gives demand a direction: "Higher demand tends to be associated with lower retail, by about 3.42 over its effect curve."

That sentence comes from the sign of a near-flat effect curve, and the narrator prints the direction whatever the curve's size. What it adds now is the size, the spread of the effect curve over its grid: 3.42 cents for demand, against 50.24 for Brent and 42.46 for stocks. The clause doesn't hide a flat line, but a reader can see that one is small.

> **Tip:** Delete direction sentences for any feature below about 5% of influence before the summary leaves your hands. The size in the clause shows a flat line is flat; the direction on it is still noise.

## Where the draft is still wrong

The summary counts features and picks its residual rows from the full model, whatever `max_features` you ask for. This section checks that, then lists what's left.

### Worked example 5: the feature count under `max_features`

`max_features` sets how many drivers the summary names. The scope sentence and the coverage paragraph still count from the whole importance table, and the story keeps that table, so a second call can ask for more drivers.

```python
story3 = ModelStory(boost, train, "retail", feature_units=units)
short = story3.generate_executive_summary(max_features=3)
longer = story3.generate_executive_summary(max_features=5)
n_drivers = lambda text: sum(line.startswith("[PREDICTIVE]") for line in text.splitlines())
print(n_drivers(short), n_drivers(longer))
paragraphs = short.split("\n\n")
print(paragraphs[1])
print(next(p for p in paragraphs if p.startswith("The model uses")))
print(next(line for line in short.splitlines() if line.startswith("[PREDICTIVE] brent")))
```

```text
3 5
The model was trained on 208 observations with 5 predictor variables. The target variable retail has mean 314.01, standard deviation 26.00, range [247.98, 393.50] in the training set.
The model uses 5 features in total. The top 3 features (crack, brent, and stocks) account for 99% of total model influence. Importance is relatively balanced across the top features, with no single variable dominating predictions. 3 features contribute more than 5% of total importance; the remaining 2 have minor individual impact.
[PREDICTIVE] brent: brent is a critical feature and ranks as the 2nd most important predictor, accounting for 38% of model influence — 1.9x more influential than the median feature. Higher brent is associated with higher retail, by about 50.24 over its effect curve. Causality not established — treat as a predictive indicator only.
```

The model has 5 predictors, and the summary says so with `max_features=3`. It names 3 drivers, then 5 on the next call. The "top 3 features account for X%" sentence is a share of the whole table, and Brent keeps its 38% whatever you ask for, because the denominator still includes util and demand.

Two slips remain in the draft, and no library setting fixes either:

| Slip | What the text says | What's true | Fix in your copy |
|---|---|---|---|
| Null directions | "Higher demand ... lower retail" | no effect | drop directions below 5% influence |
| rmse percentage | 2.6% of the average | test rmse over the training mean | say which mean |

None of these makes the summary useless. Each makes it a draft.

## ModelFit or WorkflowFit

`ModelStory` accepts both kinds of fit, and its docstring example uses a `ModelFit` (`spec.fit(data, formula)`). They give the same mechanism paragraph and different importance and direction sentences.

The story finds the model spec on `fit.spec` for a `ModelFit`, and on `fit.fit.spec` for a `WorkflowFit`, so both get the "HOW THE MODEL WORKS:" section and the model-type sentence in the strengths paragraph.

### Worked example 6: the same model as a ModelFit

```python
boost_mf = specs["boost"].fit(train, formula).evaluate(test)
print(type(boost).__name__, "vs", type(boost_mf).__name__)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mf_text = ModelStory(boost_mf, train, "retail", feature_units=units).generate_executive_summary()
print([line for line in summary.splitlines() if line.endswith(":")])
print([line for line in mf_text.splitlines() if line.endswith(":")])
print(mf_text.split("HOW THE MODEL WORKS:\n")[1].split("\n\n")[0])
print(next(line for line in mf_text.splitlines() if line.startswith("[PREDICTIVE] crack")))
for msg in sorted({str(w.message).split(". Falling")[0] for w in caught if "failed" in str(w.message)}):
    print(msg)
```

```text
WorkflowFit vs ModelFit
['HOW THE MODEL WORKS:', 'RESIDUAL PATTERNS:', 'KEY DRIVERS:', 'MODEL STRENGTHS & LIMITATIONS:']
['HOW THE MODEL WORKS:', 'RESIDUAL PATTERNS:', 'KEY DRIVERS:', 'MODEL STRENGTHS & LIMITATIONS:']
This gradient boosting model builds decision trees sequentially, where each new tree focuses on correcting the errors of the previous ones. Starting from a simple baseline prediction, it iteratively adds trees that target the observations where prior predictions were least accurate. The learning rate of 0.05 controls how much each tree contributes — lower rates require more trees but generally produce more robust models. This iterative error-correction approach is particularly effective at capturing complex nonlinear relationships and feature interactions.
[PREDICTIVE] crack: crack is a critical feature and ranks as the 1st most important predictor, accounting for 47% of model influence (measured by coefficients) — 1.6x more influential than the next feature (brent at 29%). Causality not established — treat as a predictive indicator only.
Permutation analysis failed: Baked evaluation data is missing columns the estimator was fit on: ['Intercept']
SHAP analysis failed: SHAP package not installed. Install with: pip install shap>=0.43.0
py_sensitivity PDP failed: Baked evaluation data is missing columns the estimator was fit on: ['Intercept']. Returning empty result.
```

The 2 stories share the mechanism paragraph, with the learning rate of 0.05 read from the spec. The `ModelFit` story loses 2 other things:

- Permutation importance fails, because the baked evaluation data has no `Intercept` column and the fitted estimator expects one (the failure comes from `py_sensitivity`). Importance falls back to xgboost's own feature importances (`method="coefficients"`), which still put crack first and Brent second. The shares print as percentages, but they are split-gain shares and the sentence says "measured by coefficients".
- The direction sentences and the "captures nonlinear and threshold effects" strength are gone. The partial dependence step fails on the same missing `Intercept`, so the effect-curve summary comes back empty.

It's also much faster, since no effect curves get computed.

So pick by what you need. For drivers with directions from permutation importance, pass the `WorkflowFit`; the `ModelFit` story is the quick one when you only need the mechanism paragraph and a ranking.

Chapter 153 reads the coefficient table as importance for the linear model, and writes the per-feature stories the executive summary leaves out.

> **Coming from R?** There's no direct tidymodels counterpart to `ModelStory`. The nearest R tools are `DALEX::explain()` with `model_parts()` and `model_profile()`, which compute the same importance and effect curves, and `modelStudio`, which renders them. None of them writes prose, so none of them can write a wrong sentence for you; `ModelStory` can.

## Where the story half goes

The story half takes the boosted model and answers one question per chapter. Every chapter rebuilds the scenario with the same first block.

| Chapter | Title | Question it answers |
|---|---|---|
| 27 | Model storytelling and reporting (this one) | What does the summary say, and which of its numbers are in-sample? |
| 72 | Importance and relationships for stakeholders | Which inputs matter, which way they push, and does the story find the tight-stock premium? |
| 73 | Diagnostics, counterfactuals and time-varying stories | Are the errors well behaved, what would change this week's price, and has the model leaned on the same inputs all along? |
| 74 | Comparing models with StorySet and variable reports | Do 3 models agree on the drivers, on held-out data or only in-sample? |
| 75 | Reports and narrative safety | What goes into the HTML, PDF and PPTX reports, and how does a correlation get relabelled as a lever? |

`py_story` calls `py_sensitivity` underneath for importance and effect curves. Chapter 58 introduced SHAP and partial dependence; Chapter 134 and Chapter 136 explain the permutation importance and effect curves the story quotes.

## Summary

- Build the story as `ModelStory(fit, train, "retail", feature_units=units)` after `fit.evaluate(test, inplace=False)`. That returns an evaluated copy; `inplace=True` (today's default, with a `FutureWarning` when you leave it out) updates the fit in place and returns it.
- The default `split="test"` headlines the held-out year: R² 0.90, rmse 8.21. `split="train"` and `split="all"` headline R² 1.00 and rmse 1.79, because `"all"` quotes the first matching row, which is the train row.
- An unevaluated fit falls back to the training split with only a `UserWarning`; make that warning an error in automated reports.
- The residual paragraph follows `split=`: on the default it covers the 52 held-out weeks, which run 1.01 cents low on average with skew 2.09. Pooled, the same residuals would read mean 0.20 and skew 3.99.
- `max_features` changes the number of drivers and nothing else; the summary still counts 5 predictors. The train MAPE prints as 0.4%. Demand still gets a direction it doesn't have, and the 2.6% still divides by the training mean.
- A `ModelFit` story and a `WorkflowFit` story both carry "HOW THE MODEL WORKS:". The `ModelFit` one loses permutation importance and the direction sentences, because `py_sensitivity` can't bake its evaluation data.

## Exercises

1. Build the story on `fits["linear"].evaluate(test, inplace=False)` and print the default summary. Which sections change compared with the boosted story, and does the residual paragraph give the same verdict on the test split alone?
2. Pass `test` instead of `train` as `data` to a new boosted story. Which numbers in the summary change, and which stay the same? Explain each from the table in "Reading the summary line by line".
3. Write a function `check_summary(fit, text)` that returns a list of problems: a feature count that differs from the formula, a MAPE that doesn't match the stats table, and a direction sentence for any feature under 5% of influence. Run it on `summary` and `short`.
4. Call `story3.analyze_importance(top_n=3)` and then `story3.generate_executive_summary(max_features=5)`. Does the scope sentence still say 5 predictors, and why?
5. Wrap `generate_executive_summary()` on `fresh` in `warnings.simplefilter("error", UserWarning)` and catch the exception. Then evaluate a new linear fit on `test` and run it again.
6. Using worked example 4, compute the model's 5th-to-95th percentile move for stocks and compare it with the generator's premium. Does a single direction word describe this effect?
