# Chapter 153: Importance and relationships for stakeholders

Every desk head asks for the same chart sooner or later: which inputs move the pump price, and which way do they push it?

It's the easiest chart in the book to get wrong. The bar lengths depend on which method ran, on which weeks you scored and, for a linear model, on the units you happened to store each column in. The arrows depend on a curve that a feature story then squeezes into one slope.

This chapter takes the boosted gasoline model from Chapter 152 and builds both halves of that chart with `ModelStory`. Then it checks every bar and every arrow against the generator that made the data.

If you only act on the result, here's the short version. On the training weeks the boosted model leans on crack, Brent and stocks, in that order, and barely touches utilisation and demand. It finds the tight-stock premium below about 222 million bbl and recovers Brent's slope to within 5%.

One thing in the generated text needs fixing before it goes on a slide: the single slope it quotes for stocks. And the label "critical" now means a share of the total importance, with the old rank band kept in its own column.

## Learning Objectives

- Run `analyze_importance()` with each method and say which one ran, including the SHAP-to-permutation fallback
- Read both category columns: the rank band `importance_category`, which always splits 5 features 1, 2 and 2, and the share-based `importance_category_share` the narratives use
- Explain why raw coefficients depend on units, and read the standardised coefficient `method="coefficients"` ranks by
- Run `analyze_relationships()` with `pdp`, `ice` and `ale`, and tidy it with `return_df=True` or `relationships_to_dataframe()`
- Write feature stories with `generate_feature_stories()` and `feature_units`, and check their slopes against the generator
- Build `plot_importance()` and `plot_relationships()` figures for a deck, and know which cached result each one reads

## The scenario

The data are **synthetic**. They come from a seeded random number generator, so every number in this chapter can be rerun. They aren't market prices, and nothing here is a finding about a real market.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent crude ($/bbl), the RBOB crack ($/bbl), US gasoline stocks (million bbl), refinery utilisation (%) and gasoline demand (million b/d). 3 features of the generator matter in this chapter:

- **A tight-stock premium.** Below 222 million bbl, retail gains `1.4 * (222 - stocks) ** 1.5` cents, on top of a gentle slope of -0.35 cents per million bbl.
- **Brent's slope is 2.38** cents/gal per $/bbl, and crack's is 1.9.
- **Demand does nothing.** It moves with the season, and the generator gives it no effect on price.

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

## Which inputs matter

A stakeholder reads an importance chart as "how much does the price depend on this input". What the chart really shows is how much the *model's accuracy* depends on it, on the rows you scored. Those can differ, and the gap is where most bad slides come from.

`ModelStory` computes importance on the `data` you hand it, whatever splits the fit carries. Pass `train` and you get in-sample importance; pass `test` and you get held-out importance. Nothing here needs `evaluate()`, so the fits stay as the scenario left them.

The fallback order for `method="auto"`:

```mermaid
flowchart LR
    A["analyze_importance(auto)"] --> B{"shap installed and works?"}
    B -- "yes" --> S["shap_importance"]
    B -- "no, warn" --> C{"Permutation works?"}
    C -- "yes" --> P["permutation_importance"]
    C -- "no" --> K["coefficient table"]
```

### Worked example 1: what ran, and on which weeks

`analyze_importance()` defaults to `method="auto"`. Record the warnings once to see what "auto" did:

```python
import warnings
from py_story import ModelStory

pd.set_option("display.width", 120)
story = ModelStory(fits["boost"], train, "retail", feature_units=units)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    imp_train = story.analyze_importance()
for w in caught:
    print(str(w.message))
print(imp_train[["feature", "permutation_importance", "importance", "rank", "importance_category",
                 "importance_share", "importance_category_share"]].round(3).to_string())
```

```text
SHAP analysis failed: SHAP package not installed. Install with: pip install shap>=0.43.0. Falling back to permutation.
  feature  permutation_importance  importance  rank importance_category  importance_share importance_category_share
0   crack                   0.629       0.629     1            critical             0.403                  critical
1   brent                   0.600       0.600     2            moderate             0.385                  critical
2  stocks                   0.312       0.312     3            moderate             0.200                  moderate
3    util                   0.015       0.015     4               minor             0.010                     minor
4  demand                   0.004       0.004     5               minor             0.003                     minor
```

shap isn't installed here, so "auto" warned and ran permutation importance instead. The table says so too: there's a `permutation_importance` column and no `shap_importance` column. Check which column exists before you write "SHAP" on a slide.

> **Note:** The output above comes from an environment without the `shap` package. With `shap` installed, `"auto"` runs SHAP instead: no warning is printed, the table has a `shap_importance` column in place of `permutation_importance`, and the importance values and shares differ from the ones shown here. Every later table in this chapter that shows `permutation_importance` assumes the permutation path, so call `analyze_importance(method="permutation")` explicitly if you want to reproduce them with `shap` present.

The source falls back once more if permutation fails, to the coefficient table, which is the chain the docstring of `ImportanceAnalyzer.analyze` lists: SHAP, then permutation, then coefficients. The columns of the result are still the record to trust.

Now the same model scored on the 52 held-out weeks:

```python
warnings.filterwarnings("ignore", category=UserWarning)   # the SHAP fallback, seen once above
story_test = ModelStory(fits["boost"], test, "retail", feature_units=units)
imp_test = story_test.analyze_importance()
both = imp_train[["feature", "importance", "rank"]].merge(
    imp_test[["feature", "importance", "rank"]], on="feature", suffixes=("_train", "_test"))
print(both.round(3).to_string(index=False))
print("sd train", train[["brent", "stocks"]].std().round(2).tolist(),
      "sd test", test[["brent", "stocks"]].std().round(2).tolist())
```

```text
feature  importance_train  rank_train  importance_test  rank_test
  crack             0.629           1            0.706          1
  brent             0.600           2            0.237          3
 stocks             0.312           3            0.503          2
   util             0.015           4            0.005          4
 demand             0.004           5            0.000          5
sd train [6.06, 10.56] sd test [3.86, 9.45]
```

Brent drops from 2nd to 3rd and stocks climbs to 2nd. Both columns score the same fitted model, on different weeks.

Permutation importance measures how much R² falls when a column is shuffled, and shuffling a column that barely moves can't do much damage. Brent's standard deviation falls from 6.06 $/bbl in training to 3.86 in the held-out year, so shuffling it costs less there. Stocks in the test year dips into the tight range: 9 of the 52 weeks sit below 222 million bbl, one as low as 206.85, where the premium makes a shuffled value expensive.

So which table goes on the slide? For "what does the model rely on", use the held-out one, and say which weeks it covers. The training table is fine for a modeller's appendix.

![Grouped bars of permutation importance for crack, Brent, stocks, utilisation and demand, scored on the 208 training weeks and on the 52 held-out weeks. Crack leads both; Brent falls from 0.60 to 0.24 and stocks rises from 0.31 to 0.50.](../images/ch72_importance_train_vs_test.png)

## Three ways to score importance

`method=` takes 4 values. Here's what each one computes in the current source:

| `method` | Computes | Needs |
|---|---|---|
| `"auto"` | SHAP, else permutation, else the coefficient table | nothing extra |
| `"shap"` | mean absolute SHAP value per feature, through `fit.explain()` | the shap package |
| `"permutation"` | drop in R² when a column is shuffled, 10 repeats, `random_state=42` | nothing extra |
| `"coefficients"` | the engine's coefficient table, absolute values | a coefficient table |

With shap missing, `method="shap"` raises an `ImportError` asking you to install it. It's described here and not run; Chapter 58 covers SHAP values themselves.

Permutation importance for feature $j$ is

$$
I_j = R^2(\hat y, y) - \frac{1}{10}\sum_{r=1}^{10} R^2\big(\hat y^{(j,r)}, y\big),
$$

where $\hat y^{(j,r)}$ predicts with column $j$ shuffled in repeat $r$. `ModelStory` hands this to `py_sensitivity` with `method="pfi"`, so you can reproduce it there:

```python
from py_sensitivity import sensitivity

pfi = sensitivity(fit=fits["boost"], data=train, method="pfi", target="retail",
                  n_repeats=10, random_state=42, exclude_features=["retail"])
print(pfi.scores[["feature", "importance", "importance_std"]].round(3).to_string(index=False))
```

```text
feature  importance  importance_std
  crack       0.629           0.050
  brent       0.600           0.036
 stocks       0.312           0.027
   util       0.015           0.001
 demand       0.004           0.000
```

Same numbers, same order. `permutation_std` in the story table is `importance_std` here. Chapter 134 reads the full `SensitivityResult` field by field.

### Worked example 2: the coefficient table of a tree model

A boosted model has no coefficients. Ask for them anyway:

```python
native = story.analyze_importance(method="coefficients")
print(native[["feature", "coefficient", "importance", "method", "rank",
              "importance_category"]].round(3).to_string(index=False))
print(round(native["importance"].sum(), 3))
```

```text
feature  coefficient  importance       method  rank importance_category
  crack        0.474       0.474 coefficients     1            critical
  brent        0.294       0.294 coefficients     2            moderate
 stocks        0.217       0.217 coefficients     3            moderate
   util        0.010       0.010 coefficients     4               minor
 demand        0.006       0.006 coefficients     5               minor
1.0
```

For xgboost the `coefficient` column holds the engine's own feature importances, which sum to 1. The source checks whether `std_error` and `p_value` are all missing, which is how a tree's importances look, but never uses that check: the result is still labelled `method="coefficients"`. It's a split-gain share inside the trees, a different quantity from a drop in R², and it puts far more distance between crack (0.474) and Brent (0.294) than permutation does (0.629 and 0.600).

One more thing that call did. Every `analyze_importance()` call replaces the table the story caches, and the feature stories and charts later in this chapter read that cache. Put the permutation table back before moving on:

```python
imp_train = story.analyze_importance()
print(imp_train["feature"].tolist(), "permutation_importance" in imp_train.columns)
```

```text
['crack', 'brent', 'stocks', 'util', 'demand'] True
```

## Categories: ranks and shares

The narratives turn a category into words: "a critical feature", "a moderately important feature". Readers hear a judgement about size. The table holds 2 category columns, and only one of them is about size.

`importance_category` is a rank band. `_rank_and_categorize` sorts by importance and labels the top `ceil(0.2 n)` features critical, the rest of the top `ceil(0.5 n)` moderate, and everything else minor. The scores never enter the rule.

`importance_category_share` is built from `importance_share`, each feature's share of the summed importance: critical at 30% and up, moderate at 10% and up, minor below that. The feature narratives read this column, so "a critical feature" means a feature that holds at least 30% of the total.

### Worked example 3: the same labels whatever the scores, and the share column

```python
import math

for n_feat in (3, 5, 8, 10, 20):
    crit, mod = math.ceil(n_feat * 0.2), math.ceil(n_feat * 0.5)
    print(n_feat, "features: critical", crit, "moderate", mod - crit, "minor", n_feat - mod)
top2 = story.analyze_importance(top_n=2)
print(top2[["feature", "importance", "rank", "importance_category", "importance_share"]].round(3).to_string(index=False))
imp_train = story.analyze_importance()                   # restore the full table
print(imp_train["importance_category"].tolist())
print(imp_train["importance_category_share"].tolist())
```

```text
3 features: critical 1 moderate 1 minor 1
5 features: critical 1 moderate 2 minor 2
8 features: critical 2 moderate 2 minor 4
10 features: critical 2 moderate 3 minor 5
20 features: critical 4 moderate 6 minor 10
feature  importance  rank importance_category  importance_share
  crack       0.629     1            critical             0.403
  brent       0.600     2            moderate             0.385
['critical', 'moderate', 'moderate', 'minor', 'minor']
['critical', 'critical', 'moderate', 'minor', 'minor']
```

With 5 features the rank band always gives 1 critical, 2 moderate and 2 minor. Crack at 0.629 and Brent at 0.600 are almost tied, yet one is "critical" and the other "moderate" in that column. The share column puts both above 30% and calls both critical, which is what the scores say. On the test table, Brent at 0.237 is "moderate" on the rank band too, while it's less than half of stocks.

`top_n` cuts the table after the labels and shares are set, so the top 2 keep the labels and shares they earned among 5.

> **Tip:** On a slide, replace the category word with the number. "Shuffling crack or Brent costs the model about 0.6 of R² on the training weeks; shuffling utilisation or demand costs under 0.02" says what "critical" and "minor" can't.

## Units and coefficients

For a linear model the coefficient table looks like the most natural importance measure. A raw coefficient changes when someone stores a column in different units, so `method="coefficients"` on a linear model ranks by the standardised coefficient instead,

$$
I_j = |\beta_j|\, s_j,
$$

where \(s_j\) is the standard deviation of input \(j\) as the model saw it. That's cents of retail per one standard deviation of the input. The raw `coefficient` and `coefficient_abs` columns are still in the table, next to `coefficient_standardized` and `importance_basis`.

### Worked example 4: demand, a big raw coefficient that does nothing

```python
lin_story = ModelStory(fits["linear"], train, "retail", feature_units=units)
coef_imp = lin_story.analyze_importance(method="coefficients")
print(coef_imp[["feature", "coefficient_abs", "coefficient_std_error", "importance", "rank",
                "importance_category_share"]].round(3).to_string(index=False))
print(coef_imp["importance_basis"].unique().tolist())
```

```text
feature  coefficient_abs  coefficient_std_error  importance  rank importance_category_share
  brent            2.382                  0.102      14.422     1                  critical
  crack            1.899                  0.164      13.426     2                  critical
 stocks            0.914                  0.095       9.650     3                  moderate
   util            0.910                  0.293       2.590     4                     minor
 demand            2.746                  2.874       1.053     5                     minor
['standardized_coefficient']
```

Sort by the raw `coefficient_abs` and demand would come first: its coefficient, -2.746 cents per million b/d, is the biggest number in the table only because a million b/d is a huge step for this column. Its training standard deviation is under 0.4. The standard error, 2.874, is larger than the coefficient itself. In the generator demand has no effect at all. The standardised `importance` puts demand last.

Store demand in kb/d instead and refit:

```python
train_kbd = train.assign(demand=train["demand"] * 1000)          # same numbers, demand in kb/d
lin_kbd = workflow().add_formula(formula).add_model(linear_reg()).fit(train_kbd)
kbd_story = ModelStory(lin_kbd, train_kbd, "retail", feature_units={**units, "demand": "kb/d"})
kbd_imp = kbd_story.analyze_importance(method="coefficients")
print(kbd_imp[["feature", "coefficient_abs", "importance", "rank"]].round(4).to_string(index=False))
for name, s in (("million b/d", lin_story), ("kb/d", kbd_story)):
    p = s.analyze_importance(method="permutation")
    print(name, p[["feature", "importance"]].round(3).values.tolist())
same = np.allclose(coef_imp.set_index("feature")["importance"],
                   kbd_imp.set_index("feature")["importance"].reindex(coef_imp["feature"]))
print("standardised importance unchanged by the rescale:", same)
```

```text
feature  coefficient_abs  importance  rank
  brent           2.3817     14.4219     1
  crack           1.8986     13.4265     2
 stocks           0.9135      9.6503     3
   util           0.9098      2.5900     4
 demand           0.0027      1.0532     5
million b/d [['brent', 0.616], ['crack', 0.536], ['stocks', 0.284], ['util', 0.022], ['demand', 0.004]]
kb/d [['brent', 0.616], ['crack', 0.536], ['stocks', 0.284], ['util', 0.022], ['demand', 0.004]]
standardised importance unchanged by the rescale: True
```

The raw coefficient of demand falls by a factor of 1000, and nothing else about the model changed. The standardised importance and the rank don't move, because the standard deviation grows by the same factor the coefficient shrinks. Permutation importance gives identical numbers in both units too, because shuffling a column doesn't care what it's measured in. `feature_units` changes the words in the stories and leaves the scores alone.

The standardised coefficient ranks Brent and crack first and puts demand last at about 1 cent per standard deviation, the same order as permutation. Where a column's spread can't be found (a name that isn't a numeric column of the data), the table keeps the raw coefficients for every feature, warns, and sets `importance_basis` to `raw_coefficient`; don't rank by that column.

![Two bar charts for the linear model. Left, raw absolute coefficients, where demand at 2.75 is the second largest. Right, standardised importance in cents per standard deviation, where demand is last at 1.05.](../images/ch72_raw_vs_standardised_coefficients.png)

## Which way each input pushes

Importance says how much. The other half of the chart says which way and what shape, and that comes from effect curves.

`analyze_relationships()` sweeps one input across a grid, holds every other input at its observed values, and averages the predictions at each grid point. That's a partial dependence curve:

$$
\mathrm{PD}_j(x) = \frac{1}{n}\sum_{i=1}^{n} \hat f\big(x, \mathbf{x}_{i,-j}\big), \qquad \text{effect}(x) = \mathrm{PD}_j(x) - \overline{\mathrm{PD}_j}.
$$

The `effect` column is centred on its own mean, so read it as "cents above or below the average prediction across the grid". Chapter 136 covers PDP, ICE and ALE in full; here they feed the stories.

A curve shows how the model's prediction moves when one input is swept. It doesn't show what the pump price would do if stocks were pushed lower. Here the generator lets us check the curve; with market data nothing does, so a slide should say "the model predicts", never "stocks drive".

### Worked example 5: curves for stocks and Brent

The tidy view needs a curve to exist first:

```python
try:
    story.relationships_to_dataframe()
except RuntimeError as e:
    print("RuntimeError:", e)
rels = story.analyze_relationships(features=["stocks", "brent"], grid_resolution=8)
print(type(rels).__name__, list(rels))
print(rels["stocks"].round(2).to_string())
```

```text
RuntimeError: Call analyze_relationships() before relationships_to_dataframe().
dict ['stocks', 'brent']
   feature_value  effect relationship_type  linear_r_squared  slope  threshold_value
0         209.26   33.20         nonlinear              0.65  -0.65              NaN
1         219.77    2.32         nonlinear              0.65  -0.65              NaN
2         225.99   -2.31         nonlinear              0.65  -0.65              NaN
3         230.85   -3.74         nonlinear              0.65  -0.65              NaN
4         234.99   -5.66         nonlinear              0.65  -0.65              NaN
5         240.24   -7.05         nonlinear              0.65  -0.65              NaN
6         244.59   -7.59         nonlinear              0.65  -0.65              NaN
7         255.67   -9.18         nonlinear              0.65  -0.65              NaN
```

The result is a dict of frames, one per feature. Each frame repeats its classification on every row: `relationship_type`, the R² of a straight line through the curve, that line's slope, and a threshold value when the curve looks like a step.

The classification rule is short. R² above 0.95 is "linear", above 0.7 "approximately_linear", and below that the curve is "threshold" if its gradients vary wildly, "nonlinear" otherwise. The label is computed on a fixed 50-point curve, whatever `grid_resolution` you pass. Stocks lands at 0.65, nonlinear.

`relationships_to_dataframe()` stacks the cached dict into one long table, and `return_df=True` returns the same table straight from the call:

```python
tidy = story.relationships_to_dataframe()
print(tidy.shape, list(tidy.columns))
print(tidy.groupby("feature")[["relationship_type", "linear_r_squared", "slope"]].first().round(2))
print("stocks percentiles 0/5/95/100:", np.percentile(train["stocks"], [0, 5, 95, 100]).round(2))
```

```text
(16, 7) ['feature', 'feature_value', 'effect', 'relationship_type', 'linear_r_squared', 'slope', 'threshold_value']
        relationship_type  linear_r_squared  slope
feature
brent              linear              0.99   2.26
stocks          nonlinear              0.65  -0.65
stocks percentiles 0/5/95/100: [209.26 215.53 248.91 255.67]
```

Brent is linear with a slope of 2.26 cents per $/bbl. The slope comes from the fixed 50-point curve, so it is the same on this coarse 8-point grid as in the story. The generator says 2.38, so the boosted model gets to about 5% below it without being told the shape.

The grid for stocks runs from 209.26 to 255.67, the lowest and highest training week: `py_sensitivity` lays its grid on quantiles of the column from the minimum to the maximum, so the tight weeks the premium acts on are on the curve. That also puts the thinnest part of the data, the 10 weeks below 215, at the left edge, where the average is least trustworthy.

## The tight-stock premium

The generator adds a premium that grows fast below 222 million bbl. Does the model's curve find it?

### Worked example 6: the curve against the generator

Put the generator's stock effect on the same grid and centre it the same way:

```python
grid = rels["stocks"]["feature_value"].to_numpy()
gen = -0.35 * (grid - 232.0) + 1.4 * np.clip(222.0 - grid, 0, None) ** 1.5   # generator's stock effect
check = pd.DataFrame({"stocks": grid, "model_pdp": rels["stocks"]["effect"].to_numpy(),
                      "generator": gen - gen.mean()})
print(check.round(2).to_string(index=False))
```

```text
stocks  model_pdp  generator
 209.26      33.20      63.29
 219.77       2.32       0.63
 225.99      -2.31      -6.20
 230.85      -3.74      -7.90
 234.99      -5.66      -9.35
 240.24      -7.05     -11.18
 244.59      -7.59     -12.71
 255.67      -9.18     -16.59
```

The model finds the premium, but only about half of it. Its curve rises by about 31 cents between 220 and 209 million bbl, against about 63 in the generator. Between 226 and 240 it falls about 0.33 cents per million bbl, close to the generator's 0.35.

Above 240 the model's curve flattens, to about 0.14 cents per million bbl, while the generator keeps falling at 0.35. By 255.67 the 2 centred curves are 7 cents apart. The left edge matters more: the trees have seen only a handful of weeks below 215 and can't draw a steeper rise than those weeks give them.

So the shape on a slide would be right: steep below about 222, little effect above. The single number a story puts on it is another matter, as the next section shows.

PDP holds the other inputs where each week had them. Stocks moves with the season, and so do crack and utilisation, so a PDP point at 215 million bbl pairs low stocks with every week's crack, including weeks where crack never sat beside stocks that low. ICE and ALE give 2 more views.

```python
ice = story.analyze_relationships(features=["stocks"], method="ice", grid_resolution=8)["stocks"]
obs = ice.filter(like="obs_")
print(ice.shape, "curves:", obs.shape[1])
print(pd.DataFrame({"stocks": ice["feature_value"], "average": ice["average"],
                    "lowest": obs.min(axis=1), "highest": obs.max(axis=1)}).round(2).to_string(index=False))
print(story.relationships_to_dataframe().shape)
```

```text
(8, 52) curves: 50
 stocks  average  lowest  highest
 209.26    34.06   20.29    60.26
 219.77     2.04   -2.69     6.54
 225.99    -2.49   -7.80     0.80
 230.85    -3.80   -8.25    -0.78
 234.99    -5.70   -9.40    -2.95
 240.24    -7.15   -9.98    -4.28
 244.59    -7.70  -10.57    -4.96
 255.67    -9.27  -12.45    -6.69
(16, 7)
```

ICE draws one curve per week. `py_sensitivity` traces 50 weeks, sampled with a fixed seed, on the same quantile grid as the PDP. At the tight end the highest and lowest curves are 40 cents apart; elsewhere they sit about 5.6 to 9.2 cents apart. The premium is stronger for some weeks than others, which a single average hides.

ICE comes back in a different shape: a wide frame, one `obs_` column per traced week plus `average`, and no `effect` or `relationship_type` columns. The ICE call leaves the cached PDP curves alone, so `relationships_to_dataframe()` still returns the long table of the last PDP, as the last line of the block shows. The charts section checks `plot_relationships()` the same way.

ALE works on local differences inside bins, so it only compares weeks with each other where they actually sat:

```python
ale = story.analyze_relationships(features=["stocks"], method="ale", grid_resolution=8)["stocks"]
print(ale.round(2).to_string(index=False))
```

```text
feature_value  effect  n_samples relationship_type  linear_r_squared  slope  threshold_value
        213.98   26.60         26         nonlinear              0.61  -0.91              NaN
        221.81    2.91         26         nonlinear              0.61  -0.91              NaN
        227.34   -1.90         26         nonlinear              0.61  -0.91              NaN
        231.46   -3.48         26         nonlinear              0.61  -0.91              NaN
        234.77   -4.58         26         nonlinear              0.61  -0.91              NaN
        238.79   -5.56         26         nonlinear              0.61  -0.91              NaN
        243.20   -6.61         26         nonlinear              0.61  -0.91              NaN
        250.44   -7.39         26         nonlinear              0.61  -0.91              NaN
```

With `method="ale"`, `grid_resolution` becomes the number of bins, each holding 26 of the 208 weeks, and `feature_value` is the bin centre. The first bin is centred at 213.98 and sits 26.6 cents above the mean; the PDP's first point, at the lowest week, is 33.2. The bottom bin spans 209 to about 219 and averages the steep part with the flatter part, so the ALE number is the gentler one. Its label comes from a 50-bin ALE curve, like the other labels, and reads "nonlinear" with an R² of 0.61: it doesn't pretend the curve is a line.

Same model, 3 curves and one label, "nonlinear", with a straight-line R² of 0.65 on the PDP and 0.61 on the ALE. Before you write a shape word on a slide, look at the curve.

![Left, the boosted model's partial dependence on Brent against the generator's slope of 2.38, redrawn in matplotlib from the trace data of the plot_relationships figure. Right, the PDP, ALE and ICE curves for stocks against the generator's centred stock effect, with 50 faint ICE curves; all three bend upward below 222 million bbl and stay below the generator at the tight end.](../images/ch72_effect_curves_vs_generator.png)

## Feature stories, checked

`generate_feature_stories()` turns importance, the curve and the causal classification into a paragraph per feature, using `feature_units` for the per-unit sentence.

### Worked example 7: stocks and Brent, against the generator

```python
stories = story.generate_feature_stories(features=["stocks", "brent"])
for name, text in stories.items():
    print(f"{name}:\n{text}\n")
```

```text
stocks:
stocks is a moderately important feature and ranks as the 3rd most important predictor, accounting for 20% of model influence — ranks near the median importance level, well below the dominant feature. As stocks increases, retail tends to decrease. For every 1-million bbl increase in stocks, retail decreases by approximately 0.65, representing approximately 0.2% of the average retail. Across the 209.26 to 255.67 span covered by its effect curve, stocks shifts retail predictions by 42.46 (13.5% of the average retail). The effect of stocks on retail is complex and nonlinear — the marginal impact varies substantially across the feature's range. That can come from interactions, noise, or the stepwise fit of a tree model. In the training data, stocks ranges from 209.26 to 255.67, with a mean of 232.72, and standard deviation of 10.56. No formal causal analysis has been applied to stocks; the observed association may reflect correlation rather than causation. stocks shows predictive value but requires further investigation (e.g., randomized experiment or causal analysis) to confirm interventional impact on retail.

brent:
brent is a critical feature and ranks as the 2nd most important predictor, accounting for 38% of model influence — 1.9x more influential than the median feature. As brent increases, retail tends to increase. For every 1-$/bbl increase in brent, retail increases by approximately 2.26, representing approximately 0.7% of the average retail. Across the 61.02 to 85.36 span covered by its effect curve, brent shifts retail predictions by 50.24 (16.0% of the average retail). The relationship between brent and retail is approximately linear (R² = 0.99), making predictions straightforward to interpret across the full range. In the training data, brent ranges from 61.02 to 85.36, with a mean of 73.58, and standard deviation of 6.06. No formal causal analysis has been applied to brent; the observed association may reflect correlation rather than causation. brent shows predictive value but requires further investigation (e.g., randomized experiment or causal analysis) to confirm interventional impact on retail.
```

The paragraphs are library output, quoted as they came. Check each claim against the generator:

| Claim in the story | Generator | Verdict |
|---|---|---|
| Brent: +2.26 per 1-$/bbl, approximately linear (R² = 0.99) | +2.38 cents/gal per $/bbl, linear | right, about 5% low |
| stocks: -0.65 per 1-million bbl | -0.35 above 222; far steeper below | one slope for a bent curve |
| stocks: "across the 209.26 to 255.67 span covered by its effect curve ... shifts retail predictions by 42.46" | the curve spans the whole training range | right: the span and the 42.46 both belong to the curve, which now runs from the lowest to the highest training week |
| stocks: "complex and nonlinear ... can come from interactions, noise, or the stepwise fit of a tree model" | 1 convex premium, no interaction | hedged now, but still not the shape: say "convex premium below 222" |
| per-unit change "by approximately 0.65" | cents/gal | the target's unit is never printed |

The story builds its own curve with a fresh analyzer at the default grid of 50, whatever grid you used above. The label no longer depends on the grid you ask for: `relationship_type`, `linear_r_squared`, `slope` and `threshold_value` are computed on a fixed 50-point curve (`CLASSIFICATION_GRID`) whatever `grid_resolution` is. Check it across 5 grids:

```python
for g in (8, 12, 20, 30, 50):
    d = story.analyze_relationships(features=["stocks"], grid_resolution=g, return_df=True)
    print(g, d["relationship_type"].iloc[0], round(d["linear_r_squared"].iloc[0], 3),
          round(d["slope"].iloc[0], 3))
```

```text
8 nonlinear 0.653 -0.646
12 nonlinear 0.653 -0.646
20 nonlinear 0.653 -0.646
30 nonlinear 0.653 -0.646
50 nonlinear 0.653 -0.646
```

Every grid gives the same label, R² and slope. The R² of a straight line through the stocks curve sits at 0.65, under the 0.7 line between "nonlinear" and "approximately_linear". Before the fixed grid the label flipped between those two as `grid_resolution` changed, and the slope moved between -0.55 and -0.63 (the figures before the PDP grid was widened to the full range). A stable label is still not a good one: neither the label nor the slope describes the premium. Write the shape yourself: "about 0.35 cents per million bbl above 222; below that, the model's predicted price climbs steeply, around 31 cents between 220 and 209".

`feature_units` only feeds that per-unit sentence. Without it the sentence falls back to a generic unit:

```python
plain = ModelStory(fits["boost"], train, "retail")
plain.analyze_importance()
text = plain.generate_feature_stories(features=["brent"])["brent"]
print([s for s in text.split(". ") if s.startswith("For every")])
```

```text
['For every 1-unit increase in brent, retail increases by approximately 2.26, representing approximately 0.7% of the average retail']
```

"1-unit" means nothing to a desk head. Pass `feature_units` every time, and add the target's unit in your own sentence, since the stories never print it.

> **Coming from R?** `DALEX::model_parts()` gives permutation importance with a loss function you choose, and `model_profile(type = "partial")` or `type = "accumulated"` give PDP and ALE curves. `iml::FeatureImp` and `iml::FeatureEffect` do the same. None of them labels a feature "critical" or writes a per-unit sentence, which is the part of `ModelStory` this chapter spent most of its time checking.

## Charts for the deck

`plot_importance()` draws the cached importance table as a bar chart, and `plot_relationships()` draws the cached curves as a grid of small panels. Both return plotly figures.

### Worked example 8: two figures, and the cache they read

```python
story.analyze_relationships(features=["stocks", "brent"])     # back to PDP, default grid of 50
fig_imp = story.plot_importance()
fig_rel = story.plot_relationships(features=["stocks", "brent"])
print(type(fig_imp).__name__, len(fig_imp.data), fig_imp.layout.title.text)
print(type(fig_rel).__name__, len(fig_rel.data), fig_rel.layout.title.text)
```

```text
Figure 1 Feature Importance
Figure 2 Feature-Target Relationships
```

One bar trace, and one line per feature. Call `fig_imp.show()` in a notebook, or `fig_imp.write_html(...)` to hand the chart on. The importance chart shows whatever `analyze_importance()` ran last, so run the method you mean, on the weeks you mean, right before you plot.

The relationship chart reads the cached PDP curves. An ICE call in between doesn't disturb it:

```python
from py_story.visualizations import plot_ice

story.analyze_relationships(features=["stocks"], method="ice", grid_resolution=8)
fig_rel_after_ice = story.plot_relationships(features=["stocks"])
print(len(fig_rel_after_ice.data), fig_rel_after_ice.layout.title.text)
fig_ice = plot_ice(ice, "stocks")
print(len(fig_ice.data))
```

```text
1 Feature-Target Relationships
51
```

`plot_relationships()` still finds its `effect` column. The wide ICE frame never reaches it. To draw the ICE curves, pass the frame to `plot_ice` from `py_story.visualizations`: it draws one line per traced week plus the average.

> **Warning:** The story keeps one cached importance table and one cached set of PDP or ALE curves. Every `analyze_importance()` call and every `analyze_relationships()` call except `method="ice"` overwrites them, and the feature stories and both charts read whatever is there. The executive summary keeps its own full copy of the importance table. In a long notebook, rerun the exact call you want just before you export.

## Dashboard

The Story view of the Explain page (`/dashboard/explain`) builds this kind of story for one model and group, with an Audience select (Executive, Analyst, Technical), SHAP and PDP switches, a Units box and Export to HTML, PDF or PPTX. Its Relationships view draws the PDP, ICE and ALE curves used above. No capture of the generated Story text is available (it rendered too faded to read), so none is shown; [chapter 65](148-dashboard-explain-tab.md) describes the tab and [chapter 64](147-story-relationships-in-plain-language.md) audits generated story text against a dataset with a known answer.

## Summary

- `analyze_importance()` scores the `data` you pass; on this model crack, Brent and stocks lead on `train`, and stocks moves to 2nd on `test` because Brent varies less there.
- With shap missing, `method="auto"` falls back to permutation importance through `py_sensitivity` (`n_repeats=10`, `random_state=42`). A `permutation_importance` column tells you which one ran.
- `method="coefficients"` on xgboost returns the engine's split-gain shares, which sum to 1.
- `importance_category` is a rank band (top `ceil(0.2 n)` critical, up to `ceil(0.5 n)` moderate), so 5 features always split 1, 2 and 2. `importance_category_share` uses each feature's share of the total (critical at 30%, moderate at 10%), and the narratives read it.
- `method="coefficients"` on a linear model ranks by the standardised coefficient `|coefficient| * std(feature)`. Demand's raw coefficient is the largest in million b/d and smaller than its standard error; its standardised importance is last in both units, like permutation importance.
- `analyze_relationships()` returns a dict of centred curves; `relationships_to_dataframe()` raises `RuntimeError` before the first call, and `return_df=True` gives the long table directly.
- The PDP finds the tight-stock premium, about half its size (31 cents between 220 and 209 million bbl against 63 in the generator), and Brent's slope (2.26 in the PDP and in the story, 2.38 in the generator).
- The stocks label comes from a fixed 50-point curve, so it no longer flips with `grid_resolution`, and the story still quotes one slope for a bent curve. ICE returns a wide frame and leaves the cached PDP curves alone, so `plot_relationships()` and `relationships_to_dataframe()` keep working after it.

## Exercises

1. Run `story_test.analyze_relationships(features=["stocks"], grid_resolution=8)` on the held-out weeks. Where does the grid start and end, and does the premium still show with only 9 tight weeks in the data?
2. Rescale stocks to thousand bbl, refit the linear workflow, and repeat Worked example 4. Do the raw `coefficient_abs` values and the standardised `importance` values change?
3. Fit `rand_forest` from `specs` into a `ModelStory` on `train` and compare its permutation importance with the boosted model's. Do the category labels change, and do the scores? Chapter 141 shows the same comparison through `py_sensitivity`.
4. Build a stocks curve on a 50-point grid and find the stocks value where the slope between neighbouring points first drops below -1 cent per million bbl. How close is it to the generator's 222?
5. Rewrite the stocks feature story by hand in 3 sentences, using only numbers you computed in this chapter, with units for both the input and the price.
6. `py_story/analysis/importance.py` sets the share thresholds in `SHARE_CRITICAL` (0.30) and `SHARE_MODERATE` (0.10). Apply 0.40 and 0.15 to `imp_train["importance_share"]` with `share_category`-style logic of your own. Which labels change on the training table?
