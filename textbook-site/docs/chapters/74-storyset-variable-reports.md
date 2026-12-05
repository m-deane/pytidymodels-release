# Chapter 155: Comparing models with StorySet and variable reports

Chapters 152, 153 and 154 told the story of one model. The desk head's next question is the obvious one: would a different model have told the same story?

If 3 models built in different ways all say crack and Brent move the pump price, you can say it with more confidence than any one of them gives you. If they only agree on the weeks they were trained on, you can't say much at all.

If you have to act on the result, here's the short version. On this data the linear model, the forest and the boosted model all put Brent and crack at the top. Stocks comes third in all 3, but it only clears the library's "stable" bar if you lower it.

The consensus story's performance table needs one check before it goes anywhere. Build the set from resamples and it headlines training R² (0.995 for the boosted model), with a line under the heading that says the numbers are in-sample.

Build it from evaluated stories and the same table shows the held-out year (0.905). Only the second belongs in a deck.

If you build the model, the rest of the chapter goes through `StorySet` method by method: how `compare_importance()` normalises, what `identify_stable_features()` counts, where the consensus text gets each number, and what `compare_relationships()` overlays. Then it turns to `variable_report()`, a one-page data report that fits no model at all.

## Learning Objectives

- Build a `StorySet` from `WorkflowSet` resample results with `generate_all_stories()`, and from evaluated stories with `StorySet.from_stories()`
- Read `compare_importance()` and `identify_stable_features()`, including the normalisation and both thresholds
- Read `generate_consensus_story()` and say which split each of its numbers comes from
- Overlay one input's effect curve across models with `compare_relationships()` and read the slopes against the generator
- Produce one-page data reports with `variable_report()` and `variable_reports()`, and know what the PDF path needs

## The scenario

The data are **synthetic**: every column comes from a seeded random number generator, so each number in this chapter reruns exactly. Nothing here is a real pump price or a finding about a real market.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent, the RBOB crack, US gasoline stocks, refinery utilisation and demand.

Brent's true slope is 2.38 cents/gal per $/bbl. Below 222 million bbl of stocks a convex tight-stock premium kicks in. Demand has no effect in the generator.

The first 208 weeks are `train`, the last 52 are `test`, and `wf_set` crosses one formula with 3 model specs.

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

## Three stories at once

A `StorySet` holds one `ModelStory` per model and asks the same questions of each. The usual way in is a `WorkflowSet` you've already resampled: the set ranks the workflows, picks the top few and writes a story for each. Chapter 19 covers comparing models with resampling and Chapter 24 screening many of them; this chapter starts where those end.

### Worked example 1: from resample results to stories

`StorySet(workflow_set_results, data, target_col)` takes the result of `fit_resamples()`, a data frame and the outcome name. `generate_all_stories(top_n=3)` ranks by `metric="rmse"` and builds a story for each of the top 3. The direction comes from `rank_results()`, which knows rmse is lower-is-better. The method also takes `maximize=`, but it never passes it on, so setting it changes nothing; the docstring now says it's ignored.

py_story calls py_sensitivity underneath and prints fallback warnings to stderr (Chapter 152 explains them), so this block silences `UserWarning` for the rest of the chapter. The resampling step is the slow part, about 45 seconds here.

```python
import warnings
warnings.filterwarnings("ignore", category=UserWarning)   # py_sensitivity fallbacks, see Chapter 152
from py_story import StorySet, ModelStory

ws_results = wf_set.fit_resamples(folds)
ranked = ws_results.rank_results(metric="rmse", n=3)
print(ranked[["rank", "wflow_id", "rmse_mean", "r_squared_mean"]].round(3).to_string(index=False))

story_set = StorySet(ws_results, train, target_col="retail")
stories = story_set.generate_all_stories(top_n=3)
for wid, s in stories.items():
    stats = s.fit.extract_outputs()[2]
    splits = stats.loc[stats["metric"] == "r_squared", "split"].tolist()
    print(wid, type(s.fit).__name__, "r_squared splits:", splits, "units:", s.feature_units)
```

```text
 rank         wflow_id  rmse_mean  r_squared_mean
    1  formula_1_boost      7.143           0.924
    2 formula_1_forest      8.659           0.886
    3 formula_1_linear      8.662           0.885
formula_1_boost WorkflowFit r_squared splits: ['train'] units: {}
formula_1_forest WorkflowFit r_squared splits: ['train'] units: {}
formula_1_linear WorkflowFit r_squared splits: ['train'] units: {}
```

The ranking is honest. Those rmse means are out-of-fold: each fold's model scored rows it never trained on. The boosted model wins by about 1.5 cents/gal, and the forest and the linear model are all but tied (8.659 against 8.662).

The stories are a different matter. `generate_all_stories()` takes each workflow from the set and calls `workflow.fit(self.data)` on all 208 training weeks. Called as above, it doesn't evaluate: every story's stats table holds a `train` split and nothing else, and none of them carries your `feature_units`. The method takes `test_data=` and `feature_units=` for both, and the in-sample or held-out section below uses them.

Keep that in mind. It decides what the consensus story's performance table can show.

## Which features every model agrees on

The plain question is "do the models lean on the same inputs?". Raw importance scores can't answer it directly, because a forest and a linear model spread their importance differently. So `compare_importance()` rescales each model's scores so that its own top feature is 1.

### Worked example 2: the importance grid

```python
pd.set_option("display.width", 120)
grid = story_set.compare_importance()
print(grid.round(3).to_string())
print(story_set.stories["formula_1_boost"].analyze_importance()
      [["feature", "permutation_importance", "importance"]].round(3).to_string(index=False))
```

```text
         formula_1_boost  formula_1_forest  formula_1_linear   mean    std  rank
feature
brent              0.953             1.000             1.000  0.984  0.027   1.0
crack              1.000             0.796             0.869  0.889  0.103   2.0
stocks             0.495             0.621             0.462  0.526  0.084   3.0
demand             0.007             0.149             0.006  0.054  0.083   4.0
util               0.024             0.033             0.035  0.031  0.006   5.0
feature  permutation_importance  importance
  crack                   0.629       0.629
  brent                   0.600       0.600
 stocks                   0.312       0.312
   util                   0.015       0.015
 demand                   0.004       0.004
```

All 3 stories ran permutation importance on `train`, the `data` you passed: SHAP isn't installed, so `method="auto"` fell back (Chapter 153). The score is the drop in R² when one column is shuffled, averaged over 10 seeded shuffles.

For model \(m\) and feature \(j\), with raw importance \(I_{m,j}\), the grid holds

\[
\tilde I_{m,j} = \frac{I_{m,j}}{\max_k I_{m,k}}
\]

So the boosted model's crack (raw 0.629) becomes 1.000 and its Brent (raw 0.600) becomes 0.953. The `mean` column averages \(\tilde I_{m,j}\) over the models, and `rank` ranks those means.

Brent and crack lead in every model. Stocks sits third everywhere, between 0.462 and 0.621. Demand, the input with no effect in the generator, is near zero for the linear and boosted models; the forest gives it 0.149, which is the forest spreading credit onto a seasonal column that moves with crack and stocks.

![Grouped bars of normalised importance for brent, crack, stocks, demand and util in the boosted, forest and linear models, with horizontal lines at the default stability threshold of 0.5 and at 0.4. Brent and crack are above 0.79 everywhere; stocks is 0.50, 0.62 and 0.46, so only the forest clears 0.5; demand and util are near zero except the forest's 0.15 for demand.](../images/ch74_importance_agreement.png)

The `std` column is the sample standard deviation across the model columns only, and the `mean` and `rank` columns are added after it. Check Brent by hand:

```python
v = grid.loc["brent", ["formula_1_boost", "formula_1_forest", "formula_1_linear"]].to_numpy()
print(round(np.std(v, ddof=1), 4), round(grid.loc["brent", "std"], 4))
```

```text
0.0271 0.0271
```

The 2 numbers agree. The `std` is the spread across the 3 models, so a quoted "std: 2.7% across models" for Brent means what it says. The `mean` column isn't counted as a fourth model.

### Worked example 3: what counts as stable

`identify_stable_features(importance_threshold=0.5, min_models=None)` counts, for each feature, the models where \(\tilde I_{m,j} \ge\) the threshold. A feature is stable when that count reaches `min_models`, which defaults to half the models rounded up: \(\lceil 3/2 \rceil = 2\) here. `stability_score` is the count over the number of models.

```python
cols = ["feature", "n_models_important", "avg_importance", "stability_score"]
print(story_set.identify_stable_features()[cols].round(3).to_string(index=False))
print(story_set.identify_stable_features(importance_threshold=0.4)[cols].round(3).to_string(index=False))
print(story_set.identify_stable_features(min_models=1)[cols].round(3).to_string(index=False))
```

```text
feature  n_models_important  avg_importance  stability_score
  brent                   3           0.984              1.0
  crack                   3           0.889              1.0
feature  n_models_important  avg_importance  stability_score
  brent                   3           0.984              1.0
  crack                   3           0.889              1.0
 stocks                   3           0.526              1.0
feature  n_models_important  avg_importance  stability_score
  brent                   3           0.984            1.000
  crack                   3           0.889            1.000
 stocks                   1           0.526            0.333
```

At the default 0.5, stocks misses by a whisker. The forest scores it 0.621, but the linear model (0.462) and the boosted model (0.495) fall just short, so the count is 1 of 3.

Drop the threshold to 0.4 and stocks is stable in all 3. Keep 0.5 and ask for `min_models=1` and it's back with a score of 0.333. Neither change is wrong.

The point is that "stable" is 2 knobs you set, and the consensus story below only talks about the features that pass.

> **Warning:** A stable feature is one every model leans on. That says the inputs carry predictive signal across model families. It says nothing about cause: Brent, crack and stocks would all score high even if a fourth, unmeasured driver moved all of them.

## The consensus story

`generate_consensus_story(max_features=5)` turns the grid into text. It has 5 parts: one block per stable feature, a performance table, an agreement check, unique insights and a fixed interpretation paragraph.

### Worked example 4: reading the consensus line by line

The text below is library output, pasted as printed.

```python
consensus = story_set.generate_consensus_story()
print(consensus)
```

```text
## Model Consensus Analysis

Across 3 different modeling approaches, the following features emerged as consistently important:


### 1. brent
**Stability:** highly stable (3/3 models)
**Average Importance:** 98.4% (std: 2.7% across models)
**Per-model importances:** formula_1_boost: 95.3%, formula_1_forest: 100.0%, formula_1_linear: 100.0%


### 2. crack
**Stability:** highly stable (3/3 models)
**Average Importance:** 88.9% (std: 10.3% across models)
**Per-model importances:** formula_1_boost: 100.0%, formula_1_forest: 79.6%, formula_1_linear: 86.9%


## Performance Comparison

**Best performing model:** formula_1_boost (R² = 0.995)

**Weakest model:** formula_1_linear (R² = 0.889)


The formula_1_boost model explains 10.6 percentage points more variance than formula_1_linear.
 This suggests the underlying relationships contain significant nonlinearity or feature interactions that the linear model cannot capture.


R² and RMSE below come from the training split (in-sample): none of these models was evaluated on held-out data, so they flatter the fit.

| Model | R² | RMSE |
|-------|-----|------|
| formula_1_boost | 0.995 | 1.79 |
| formula_1_forest | 0.976 | 3.98 |
| formula_1_linear | 0.889 | 8.65 |


## Feature Effect Agreement

Percentages are each model's importance scaled so its top feature is 100%, the same scale as the feature sections above.

**brent:** All models agree on the relative importance
  (formula_1_boost: 95.3%, formula_1_forest: 100.0%, formula_1_linear: 100.0%)

**crack:** All models agree on the relative importance
  (formula_1_boost: 100.0%, formula_1_forest: 79.6%, formula_1_linear: 86.9%)


## Unique Model Insights


## Interpretation

Features that are important across multiple modeling approaches are predictive signals that do not depend on any single model specification. Importance alone does not show causation. These features are good candidates for:

- Further investigation and validation
- Operational deployment and monitoring
- Experiments, where an intervention is plausible, to test whether they cause the outcome
```

Go through it one part at a time.

The **feature blocks** cover Brent and crack only, because stocks isn't stable at the default threshold. The "Average Importance" and "Per-model importances" figures are the normalised grid times 100. The "std: 2.7%" is the `std` from worked example 2: the spread of Brent's normalised importance across the 3 models.

The **Performance Comparison** reads each story's `extract_outputs()` stats through a helper that prefers a `test` split and falls back to `train` when there isn't one (`_read_stat` in `py_story/story.py`). These stories have no test split, so every number in that table is training fit, and the line above the table says so: "R² and RMSE below come from the training split (in-sample)".

An R² of 0.995 and an RMSE of 1.79 cents/gal describe how well the boosted trees memorised 208 weeks. The out-of-fold rmse from worked example 1 was 7.14.

The **suitability sentence** under the R² gap now prints: "This suggests the underlying relationships contain significant nonlinearity or feature interactions that the linear model cannot capture." It reads each model's type from the fit's spec, which a `WorkflowFit` carries one level down (`fit.fit.spec`). It is a statement about the 2 models' R² gap on training rows, so on this training-only set it rests on in-sample fit.

The **Feature Effect Agreement** block now prints the same normalised percentages as the feature blocks (boost Brent is 95.3% in both places) and says so under its heading. "All models agree on the relative importance" means the largest normalised score is less than twice the smallest.

**Unique Model Insights** is empty. With 5 features, every feature sits in every model's top 10, so nothing is unique to one model.

The **Interpretation** paragraph is fixed text. It says stable features are "predictive signals that do not depend on any single model specification", that "importance alone does not show causation", and that they are candidates for validation, monitoring and, where an intervention is plausible, an experiment. That is as far as this set's evidence goes: no story had causal recipe steps or `domain_knowledge`.

Agreement across 3 models fitted to the same 208 weeks shows the signal is in the data, and that's all it shows.

## In-sample or held-out

Here's the decision for anyone sending this table on.

A training R² of 0.995 tells the desk head the boosted model fits the past almost perfectly. That's true and useless. What they need is how far off it ran on weeks it never saw.

There are 2 ways to get there. Ask `generate_all_stories()` to evaluate each refit workflow, or build the set yourself from stories you've already evaluated.

### Worked example 5: held-out numbers, two ways

`generate_all_stories(top_n=, feature_units=, test_data=)` passes your units to every story and calls `evaluate(test_data)` on each refit workflow. The result is a story set whose fits carry a `test` split:

```python
auto_set = StorySet(ws_results, train, target_col="retail")
held = auto_set.generate_all_stories(top_n=3, feature_units=units, test_data=test)
for wid, s in held.items():
    stats = s.fit.extract_outputs()[2]
    print(wid, "splits:", sorted(x for x in stats["split"].unique() if x), "| units kept:", s.feature_units == units)
```

```text
formula_1_boost splits: ['test', 'train'] | units kept: True
formula_1_forest splits: ['test', 'train'] | units kept: True
formula_1_linear splits: ['test', 'train'] | units kept: True
```

The other way is `StorySet.from_stories(stories, target_col)`, which takes a dict of ready-made `ModelStory` objects. The docstring asks you to call `analyze_importance()` on each first. The set borrows the first story's `data` and has no resample results behind it, so `generate_all_stories()` isn't available on it.

`evaluate(test, inplace=False)` returns an evaluated copy, so `fits` keeps its train-only state:

```python
held_stories = {}
for name, f in fits.items():
    s = ModelStory(f.evaluate(test, inplace=False), train, "retail", feature_units=units)
    s.analyze_importance()
    held_stories[name] = s
held_set = StorySet.from_stories(held_stories, target_col="retail")
print(held_set.data is train, held_set.results)
```

```text
True None
```

Either route gives the same consensus performance table. The model labels are the workflow ids on the first route and your dict keys on the second, so compare the numbers:

```python
held_text = held_set.generate_consensus_story()
auto_text = auto_set.generate_consensus_story()

def perf_rows(text):
    block = text[text.index("## Performance Comparison"):text.index("## Feature Effect Agreement")]
    return sorted(ln.split("|")[2:4] for ln in block.splitlines()
                  if ln.startswith("| ") and "R²" not in ln)

print("same R² and RMSE on both routes:", perf_rows(held_text) == perf_rows(auto_text))
start = held_text.index("## Performance Comparison")
print(held_text[start:held_text.index("## Feature Effect Agreement")].strip())
```

```text
same R² and RMSE on both routes: True
## Performance Comparison

**Best performing model:** boost (R² = 0.905)

**Weakest model:** linear (R² = 0.775)


The boost model explains 13.0 percentage points more variance than linear.
 This suggests the underlying relationships contain significant nonlinearity or feature interactions that the linear model cannot capture.


R² and RMSE below are from the test split.

| Model | R² | RMSE |
|-------|-----|------|
| linear | 0.775 | 12.63 |
| forest | 0.810 | 11.58 |
| boost | 0.905 | 8.21 |
```

Same 3 models, same `train` for the importance, and a very different table. The boosted model's R² drops from 0.995 to 0.905 and its RMSE rises from 1.79 to 8.21 cents/gal. The linear model goes from 0.889 to 0.775.

The ranking holds. The boosted model is still best by a clear margin, and that agrees with the out-of-fold rmse in worked example 1, which is a good sign the held-out year isn't a fluke.

![Grouped bars of R-squared for the boosted, forest and linear models on the train split and the test split: 0.995 and 0.905, 0.976 and 0.810, 0.889 and 0.775. Every model loses fit on the held-out year, and the forest loses the most (0.17).](../images/ch74_r2_train_vs_test.png)

Notice what didn't change: importance. These stories still compute permutation importance on `train`, so the importance grid is identical to worked example 2. If you want held-out importance as well, pass `test` as the story's `data`; Chapter 153 shows the difference for the boosted model.

> **Tip:** The consensus text now names the split under its heading, but name it in your slide's caption too. "R² on the 52 held-out weeks" costs 7 words and stops the 0.995 from coming back.

## Overlaid effect curves

Importance says how much each model leans on an input. It doesn't say which way it pushes or whether the push bends. For that, `compare_relationships()` draws each model's partial-dependence curve for one input on the same axes.

### Worked example 6: Brent and stocks across 3 models

`compare_relationships(features=None, max_features=3, theme="emerald_dark")` returns a plotly figure with one panel per feature and one trace per model. With `features=None` it plots the stable features. Here we ask for Brent and stocks by name: Brent has a known slope, and stocks has the premium.

Each trace comes from the story's `analyze_relationships(features=[feat])` at its default 50-point grid, computed on the story's `data` (`train`). The block reads the slopes straight off the traces.

```python
fig = held_set.compare_relationships(features=["brent", "stocks"])
print(type(fig).__name__, len(fig.data), [a.text for a in fig.layout.annotations])
for tr in fig.data:
    x, y = np.asarray(tr.x), np.asarray(tr.y)
    feat = "brent" if x.max() < 100 else "stocks"
    if feat == "brent":
        print(f"{feat:6s} {tr.name:6s} grid {x.min():.1f}-{x.max():.1f}  slope {(y[-1] - y[0]) / (x[-1] - x[0]):.2f}")
    else:
        low, mid = y[0], y[np.argmin(np.abs(x - 232))]
        print(f"{feat:6s} {tr.name:6s} grid {x.min():.1f}-{x.max():.1f}  effect at {x[0]:.1f} minus at 232: {low - mid:.1f}")

def generator_stocks(s):                     # the stocks part of the generator, cents/gal
    return -0.35 * (s - 232.0) + 1.4 * np.clip(222.0 - s, 0, None) ** 1.5
x = np.asarray(fig.data[3].x)
x_mid = x[np.argmin(np.abs(x - 232))]
print(f"generator {generator_stocks(x[0]) - generator_stocks(x_mid):.1f}; training weeks below {x[0]:.1f}: {(train['stocks'] < x[0]).sum()}")
```

```text
Figure 6 ['brent', 'stocks']
brent  linear grid 61.0-85.4  slope 2.38
brent  forest grid 61.0-85.4  slope 1.41
brent  boost  grid 61.0-85.4  slope 2.06
stocks linear grid 209.3-255.7  effect at 209.3 minus at 232: 20.5
stocks forest grid 209.3-255.7  effect at 209.3 minus at 232: 30.5
stocks boost  grid 209.3-255.7  effect at 209.3 minus at 232: 38.6
generator 71.5; training weeks below 209.3: 0
```

On Brent the linear model's curve is a line with slope 2.38, which matches the generator to 2 decimals. The boosted model gets 2.06 end to end, and the forest flattens it to 1.41: averaging leaves in a forest pulls the curve's ends towards the middle.

On stocks the models disagree, and here the disagreement is the finding. Going from 232 down to 209.3 million bbl, the lowest training week, the generator adds 71.5 cents/gal.

The forest finds 30.5 and the boosted model 38.6, a bit under half and a bit over half of it. The linear model can only draw a straight line, so its 20.5 is the slope times the distance, and it gets under a third of the move.

All 3 curves run from the lowest to the highest training week, so the steepest part of the premium is on the chart, but it rests on the handful of weeks the trees saw there (10 training weeks sit below 215).

A desk reading this panel should take away 2 things. Every model agrees Brent pushes the price up at roughly 2 cents/gal per dollar. And whether tight stocks add a premium depends on the model you ask, which is exactly what you'd want to know before trusting the linear model in a tight-stock week.

![Left, the partial-dependence curves of the linear, forest and boosted models for Brent against the generator's slope of 2.38, redrawn in matplotlib from the compare_relationships figure's trace data. Right, the same three models for stocks against the generator's centred curve: the linear model is a straight line, the two tree models bend upward below about 220 million bbl but stay well under the generator at the lowest stocks.](../images/ch74_compare_relationships.png)

Chapter 141 asks the same cross-model question with py_sensitivity directly, across single fits, workflow sets and per-hub groups.

> **Note:** `compare_relationships()` sets `width=1400` and a height of 400 pixels per row of panels, then applies the theme. Don't call `.show()` in a script; write it with `fig.write_html()` when you want a file.

## One page per variable

Sometimes the question comes before any model: what does this series look like, is it stationary, and does it move with the target at all? `variable_report()` answers that on one HTML page.

It's a data report. The module docstring says so: "It does not fit a model". That makes it a good appendix page for a feature the consensus story calls stable, and a bad substitute for the story itself.

### Worked example 7: a report for stocks

`variable_report(data, var, target=None, date_col=None, group_col=None, selection_results=None, output="html")` returns an HTML string with 5 sections. Passing `date_col` sorts the rows by date first, which the stationarity test and the autocorrelation need. The block strips the tags to read the text.

```python
import re, html as html_lib
from py_story import variable_report, variable_reports

def page_text(doc):
    doc = re.sub(r"<(style|svg)\b.*?</\1>", "", doc, flags=re.S)
    lines = (s.strip() for s in html_lib.unescape(re.sub(r"<[^>]+>", "\n", doc)).splitlines())
    return [s for s in lines if s]

rep = variable_report(gasoline, "stocks", target="retail", date_col="week")
print(type(rep).__name__, len(rep), re.findall(r"<h2[^>]*>(.*?)</h2>", rep))
print("\n".join(page_text(rep)[2:]))
```

```text
str 3999 ['Distribution', 'Stationarity', 'Autocorrelation', 'Relationship to target', 'Selection votes']
ordered by week
Distribution
260 non-missing values.
mean 232.3
sd 10.36
min 206.9
max 255.7
Stationarity
ADF statistic -6.190, p-value 0.0000, 243 observations
Autocorrelation
Lags 1–16.
Relationship to target
Pearson correlation -0.6869 on 260 paired rows. Bars are the mean target in equal-count bins of this variable, not a fitted partial-dependence curve.
Selection votes
No selection results were supplied.
```

The stationarity line comes from statsmodels `adfuller` and the autocorrelation panel from `acf`, both imported at the top of variable_report.py.

The ADF test rejects a unit root with a statistic of -6.19: stocks swing with the season but don't wander. It used 243 of the 260 weeks because it spends the first few on lagged differences. The relationship section is a Pearson correlation of -0.687 and a bar chart of the mean target in equal-count bins, and the page says in so many words that the bars aren't a partial-dependence curve.

That correlation pools all 260 weeks, because we passed `gasoline`. It's a description of the data, so there's no held-out year to protect. But if the page sits next to a model's story, pass `train` so both describe the same weeks: on `train` the correlation is -0.705 on 208 rows.

### Worked example 8: several pages, selection votes and the PDF path

`variable_reports()` takes a list of names and returns a dict keyed by name, one HTML string each. `selection_results=` accepts a data frame (or a list of dicts) from a feature-selection run; the report matches rows on the first column it finds among `variable`, `feature`, `term` and `column` (variable_report.py:287). The selection frame below is typed in by hand to show the format.

```python
pages = variable_reports(gasoline, ["stocks", "brent", "demand"], target="retail", date_col="week")
print({name: len(doc) for name, doc in pages.items()})

votes = pd.DataFrame({"variable": ["stocks", "stocks", "demand"],
                      "method": ["step_vif", "step_pvalue", "step_pvalue"],
                      "kept": [True, True, False]})
with_votes = variable_report(gasoline, "stocks", target="retail", date_col="week",
                             selection_results=votes)
lines = page_text(with_votes)
print(lines[lines.index("Selection votes"):])

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pdf_or_html = variable_report(gasoline, "stocks", target="retail", output="pdf")
print(type(pdf_or_html).__name__, "|", [str(w.message)[:60] for w in caught if "WeasyPrint" in str(w.message)])
```

```text
{'stocks': 3999, 'brent': 4003, 'demand': 4001}
['Selection votes', '2 selection row(s) name this variable.', 'variable', 'method', 'kept', 'stocks', 'step_vif', 'True', 'stocks', 'step_pvalue', 'True']
str | ['PDF variable reports need WeasyPrint and its Pango libraries']
```

The PDF path needs WeasyPrint, the same dependency as `generate_pdf_report()`. It isn't installed here, so `output="pdf"` warns and returns the HTML document as a `str`, the same policy as `generate_pdf_report()`, which warns and writes HTML instead (Chapter 156). The return type tells you which format arrived.

With WeasyPrint installed, `output="pdf"` returns the PDF as `bytes`; you write them to a file yourself. If WeasyPrint imports but writing the PDF raises `OSError` (the usual sign of missing Pango libraries), the same warning and HTML fallback apply.

> **Coming from R?** There's no single tidymodels function for this page. You'd usually build it by hand from a summary table, `tseries::adf.test()` and `acf()`. `variable_report()` writes it in one call, and `group_col=` handles panel data.

## Summary

- `StorySet(results, data, target_col).generate_all_stories(top_n)` ranks by out-of-fold rmse, then refits each workflow on `data`, never evaluates it, and sets no `feature_units`.
- `compare_importance()` divides each model's scores by its own maximum. Brent and crack lead in all 3 models; stocks is third everywhere. The `std` column is the sample standard deviation across the models.
- `identify_stable_features()` has 2 knobs, `importance_threshold` (0.5) and `min_models` (half, rounded up). Stocks misses at 0.5 and passes at 0.4.
- `generate_consensus_story()` prefers a test split and falls back to train, and says which split it used. From resamples it headlines training R² 0.995 and labels it in-sample; from evaluated stories via `from_stories()` it shows the held-out 0.905 and RMSE 8.21 and labels them test.
- Its agreement block prints the same normalised percentages as the feature blocks, and its interpretation paragraph says importance alone does not show causation.
- `compare_relationships()` overlays partial-dependence curves: on Brent the linear model recovers the generator's 2.38, and on stocks only the trees show the low-stock premium.
- `variable_report()` and `variable_reports()` describe the data, fit no model, and need WeasyPrint for `output="pdf"` (without it they return HTML and warn).

## Exercises

1. Rebuild worked example 5 with `test` as each story's `data`. Does stocks become stable at the default threshold on held-out importance?
2. Compute the correct across-model standard deviation for every feature in the grid from worked example 2. Which feature's spread grows the most in absolute terms?
3. Add a fourth spec, `rand_forest(trees=300, min_n=20)`, to `wf_set`, rerun worked examples 1 and 3, and report how the default `min_models` changes with 4 models.
4. Write a function that takes a `StorySet` and returns a performance table with an explicit `split` column for each model, reading `extract_outputs()` yourself. Run it on both sets from this chapter.
5. Use `compare_relationships(features=["demand"])` on the held-out set. Do the 3 curves agree that demand has no effect, and how large is the forest's swing compared with the boosted model's?
6. Call `variable_report()` on `train` for `demand` and compare its correlation with the target against the generator, where demand has no effect. What drives the correlation you see?
