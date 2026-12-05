# Chapter 149: Ensembles of models

![Part XIII opener: different instruments combining into one chord of light that opens into a storybook of charts, with a night owl reading.](../images/art/art-part13-ensembles-storytelling.jpg)

A fuels desk has 3 models of the retail gasoline price. A linear regression, a random forest and a boosted tree model all read the same 5 inputs, and they don't agree about next year's pump price. Which one do you send to the pricing team?

You don't have to pick. You can average them.

An average is the cheapest hedge in modelling: it costs 1 line of code, it needs no extra data, and it never lands outside the range of its members. Sometimes it's also the best model you have.

This chapter opens Part XIII. It builds the scenario every chapter in the Part uses, scores the 3 models on a held-out year, and combines them with `SimpleEnsemble`: an equal-weight mean, a median and a weighted mean. It ends with a map of the Part.

If you act on the result, here's the short version. On this data the equal-weight average lands between its members and loses to the boosted model on rmse, 10.17 cents a gallon against 8.21. It does a little better on mae, the typical miss.

Averaging pays when the models make different mistakes, and these 3 mostly make the same one.

## Learning Objectives

- Explain why combining models helps only when their errors differ, using residual correlation on the scenario
- Build `SimpleEnsemble` mean, median and weighted ensembles and read `get_model_weights()`
- Say what `scale_loadings` does and when raw weights blow up a prediction
- Score every member and every ensemble on the 52 held-out weeks with rmse and mae
- Say when an equal-weight average is the right baseline to beat
- Find your way around Part XIII

## The scenario

The data are **synthetic**. They come from a seeded random number generator, so every number in this Part can be rerun. They aren't market prices, and nothing here is a finding about a real market.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from 5 inputs: Brent crude ($/bbl), the RBOB crack ($/bbl), US gasoline stocks (million bbl), refinery utilisation (%) and gasoline demand (million b/d). The generator has 3 features built in on purpose:

- **A tight-stock premium.** Below 222 million bbl, retail gains `1.4 * (222 - stocks) ** 1.5` cents. A straight line can't bend to follow it; trees can.
- **Demand does nothing.** It moves with the season, and the generator gives it no effect on price.
- **Brent's slope is 2.38** cents/gal per $/bbl, so any model's Brent effect can be checked against the truth.

The first 208 weeks are `train` and the last 52 weeks are `test`. Brent in the test year runs from 60.2 to 76.0 $/bbl against 61.0 to 85.4 in training, so only 1 week dips just below the range the trees learned. `folds` and `wf_set` aren't used in this chapter; Chapter 150 needs them, and the block is the same in every chapter of the Part.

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

260 weeks, 208 to train on and 52 held out. The pump price averages 312 cents and runs from 248 to 414. Stocks dip as low as 207 million bbl, which is deep in premium territory.

`fits` holds 3 fitted workflows. `boost_tree` runs on xgboost; the other 2 run on scikit-learn. Every score in this chapter comes from `test`, the 52 weeks none of them saw.

## Three models, three kinds of mistake

Start with each model on its own. If one of them is clearly worse at everything, it has nothing to add to an average.

### Worked example 1: the members on the held-out year

```python
from py_yardstick.metrics import rmse, mae

truth = test["retail"].to_numpy()
preds = pd.DataFrame({name: f.predict(test)[".pred"].to_numpy() for name, f in fits.items()})

def score(pred):
    """rmse and mae of one prediction vector on the 52 held-out weeks."""
    return rmse(truth, pred)["value"].iloc[0], mae(truth, pred)["value"].iloc[0]

for name in preds:
    r, a = score(preds[name])
    print(f"{name:8s} rmse {r:7.3f}  mae {a:6.3f}")
```

```text
linear   rmse  12.625  mae  7.315
forest   rmse  11.585  mae  6.499
boost    rmse   8.214  mae  5.441
```

The boosted model misses by 8.2 cents on the rmse scale. The forest and the linear model miss by 11.6 and 12.6. That's a wide spread for 3 models fed the same columns.

The gap between rmse and mae says something too. Rmse squares each miss before averaging, so a few large misses push it up much more than they push up mae.

The linear model's rmse is 1.7 times its mae. Somewhere in the test year it makes a handful of big mistakes.

### Worked example 2: do they miss on the same weeks?

An average cancels errors only when one model is too high on the weeks another is too low. The quick check is the correlation of their residuals on the held-out year.

```python
resid = preds.rsub(truth, axis=0)                        # actual minus predicted, per model
print("held-out residual correlation")
print(resid.corr().round(3))
print("mean residual:", resid.mean().round(2).to_dict())

train_preds = pd.DataFrame({name: f.predict(train)[".pred"].to_numpy() for name, f in fits.items()})
print("training residual correlation")
print(train_preds.rsub(train["retail"].to_numpy(), axis=0).corr().round(3))
```

```text
held-out residual correlation
        linear  forest  boost
linear   1.000   0.886  0.764
forest   0.886   1.000  0.833
boost    0.764   0.833  1.000
mean residual: {'linear': 0.19, 'forest': -1.1, 'boost': 1.01}
training residual correlation
        linear  forest  boost
linear   1.000   0.533  0.341
forest   0.533   1.000  0.513
boost    0.341   0.513  1.000
```

On the held-out year the residuals correlate between 0.76 and 0.89. The 3 models are wrong on the same weeks, and wrong in the same direction. Averaging can't cancel much of that.

The training residuals tell a different story: correlations of 0.34 to 0.53, which look like a diverse set of models. They aren't.

A forest and a boosted model fit their own training rows closely, so their in-sample residuals are small and mostly noise, and noise doesn't correlate. Check diversity on rows the models never saw. The same trap comes back in Chapter 150, where the stack learns its weights from out-of-fold predictions for this reason.

### Worked example 3: where they all go wrong

The generator says where to look.

Below 222 million bbl of stocks, the price carries a convex premium that a straight line can't follow. The trees saw 40 tight weeks in training, but only 10 below 215, where the premium is steepest. One test week sits below the lowest stocks level in training.

```python
tight = test["stocks"].to_numpy() < 222.0
print(f"{tight.sum()} tight-stock weeks out of {len(test)}")
for name in preds:
    e = resid[name].to_numpy()
    print(f"{name:8s} rmse tight {np.sqrt(np.mean(e[tight] ** 2)):6.2f}  "
          f"rest {np.sqrt(np.mean(e[~tight] ** 2)):5.2f}  mean miss tight {e[tight].mean():6.2f}")
```

```text
9 tight-stock weeks out of 52
linear   rmse tight  26.75  rest  6.56  mean miss tight  12.76
forest   rmse tight  24.41  rest  6.13  mean miss tight   5.49
boost    rmse tight  16.61  rest  4.89  mean miss tight   4.00
```

Here are the 3 sets of residuals across the test year, with the 9 tight weeks shaded.

![Weekly residuals of the linear, forest and boost models over the 52 test weeks, with the tight-stock weeks shaded and the largest spikes inside the shading](../images/ch20_tight_week_residuals.png)

9 weeks carry most of the error. On the other 43 weeks their rmse runs from 4.9 to 6.6 cents. On the tight weeks every model misses, and every one misses low: the mean miss is positive for all 3, so the pump price came in above each forecast.

That's the shape of a problem averaging can't fix. Mixing 3 forecasts that are all too low gives a forecast that is still too low. The boosted model bends furthest toward the premium, so anything that dilutes it with the other 2 gives some of that back.

> **Note:** You rarely know the generator. In real work you'd find the tight weeks the way the next chapters do: sort the residuals, plot them against each input, and ask which region the large misses share. Chapter 153 draws the premium as an effect curve, and Chapter 154 tests the residuals formally.

## Averaging with SimpleEnsemble

`SimpleEnsemble` takes a dict of fitted models and combines their predictions row by row. It fits nothing itself. Each member's own `predict()` does the work, and the ensemble applies a combination rule to the results.

### Worked example 4: the equal-weight mean

```python
from py_stacks import SimpleEnsemble

mean_ens = SimpleEnsemble(models=fits)
print(mean_ens.get_model_weights())
mean_pred = mean_ens.predict(test)[".pred"].to_numpy()
print("matches the hand average:", np.allclose(mean_pred, preds.mean(axis=1)))
print("rmse %.3f  mae %.3f" % score(mean_pred))
```

```text
    model    weight
0  linear  0.333333
1  forest  0.333333
2   boost  0.333333
matches the hand average: True
rmse 10.170  mae 5.413
```

With no `weights` the ensemble gives each of the 3 members 1/3. `get_model_weights()` returns that as a 2-column frame, `model` and `weight`. The predictions are the plain row-wise mean of the 3 members, as the `np.allclose` check shows.

The equal-weight average scores 10.17. That's better than the linear model (12.63) and the forest (11.59), and worse than the boosted model (8.21). It's where you'd expect an average of 3 strongly correlated forecasts to land.

The mae says something else: 5.41 for the average against 5.44 for boost. On ordinary weeks the average is as good as the best member, and the 9 tight weeks are where it loses. Rmse squares those large misses, while mae counts them at face value.

### Why the average can't beat its members by much here

There's an exact identity behind that result. Write the ensemble as a weighted mean of $K$ member predictions, $\bar f = \sum_k w_k f_k$ with $w_k \ge 0$ and $\sum_k w_k = 1$. For every row,

$$
(\bar f - y)^2 = \sum_k w_k (f_k - y)^2 - \sum_k w_k (f_k - \bar f)^2 .
$$

The first term is the members' weighted average squared error. The second is the **ambiguity**: how far the members spread around their own average.

Averaged over rows, the ensemble's mean squared error is the members' average error minus their average spread (Krogh and Vedelsby, 1995). The spread is never negative, so an average is never worse than the average member. It beats the best member only when the spread is larger than the gap between the best member and the average member.

```python
member_mse = (resid ** 2).mean()                          # per-member mean squared error
avg_member = member_mse.mean()                            # equal weights
ambiguity = (preds.sub(mean_pred, axis=0) ** 2).mean(axis=1).mean()
print(f"average member mse {avg_member:.3f}")
print(f"ambiguity          {ambiguity:.3f}")
print(f"difference         {avg_member - ambiguity:.3f}")
print(f"ensemble mse       {np.mean((mean_pred - truth) ** 2):.3f}")
print(f"best member mse    {member_mse.min():.3f} ({member_mse.idxmin()})")
```

```text
average member mse 120.357
ambiguity          16.925
difference         103.431
ensemble mse       103.431
best member mse    67.472 (boost)
```

The identity holds to 3 decimals: 120.357 minus 16.925 is 103.431, the ensemble's mean squared error. The ambiguity is 16.9, but the boosted model sits 52.9 below the average member. The spread would have to be 3 times larger for the average to catch it.

That's the plain version of "combining helps only when errors differ". High residual correlation and small ambiguity are the same fact seen 2 ways.

## Median and weighted ensembles

`type="median"` swaps the weighted mean for the row-wise median of the members. With 3 members it's the middle forecast each week, so one model that goes badly wrong on a week can't drag the result with it.

### Worked example 5: the median, and the weights it refuses

```python
median_ens = SimpleEnsemble(models=fits, type="median")
median_pred = median_ens.predict(test)[".pred"].to_numpy()
print("matches the hand median:", np.allclose(median_pred, preds.median(axis=1)))
print("rmse %.3f  mae %.3f" % score(median_pred))
print(median_ens.get_model_weights())
try:
    SimpleEnsemble(models=fits, type="median", weights={"linear": 1, "forest": 1, "boost": 2})
except ValueError as err:
    print("ValueError:", err)
```

```text
matches the hand median: True
rmse 11.050  mae 6.007
    model    weight
0  linear  0.333333
1  forest  0.333333
2   boost  0.333333
ValueError: type='median' is an unweighted combination; weights must be None. Use type='mean' for a weighted ensemble.
```

The median scores 11.05, worse than the mean. That follows from worked example 3.

On the tight weeks the boosted model is the closest to the truth on average, and it's the highest of the 3 forecasts in 5 of those 9 weeks.

In each of those 5 the median throws it away, in exactly the weeks that matter most. A median protects you from one model that's wildly off. Here the outlier is the best model.

Passing `weights` with `type="median"` raises the `ValueError` above. The median is unweighted by definition.

> **Warning:** `get_model_weights()` on a median ensemble still reports 1/3 for each member. For a median ensemble the constructor fills `weights` with 1/n per member (stacks.py:1144), and the median rule never reads them. Don't paste that table into a report as if the members were averaged. The method's docstring now says the median weights are placeholders.

### Worked example 6: a weighted mean

If you have a reason to trust one model more, give it more weight. The weights are relative: `{"linear": 1, "forest": 1, "boost": 2}` means boost counts twice.

```python
weighted_ens = SimpleEnsemble(models=fits, weights={"linear": 1, "forest": 1, "boost": 2})
print(weighted_ens.get_model_weights())
weighted_pred = weighted_ens.predict(test)[".pred"].to_numpy()
hand = 0.25 * preds["linear"] + 0.25 * preds["forest"] + 0.50 * preds["boost"]
print("matches the hand blend:", np.allclose(weighted_pred, hand))
print("rmse %.3f  mae %.3f" % score(weighted_pred))
```

```text
    model  weight
0  linear    0.25
1  forest    0.25
2   boost    0.50
matches the hand blend: True
rmse 9.505  mae 5.242
```

The constructor divides each weight by their sum (4), giving 0.25, 0.25 and 0.50. Giving boost twice the weight of each other member cuts rmse from 10.17 to 9.51. It still trails boost alone.

Every weight must be finite, every member needs one, and a weight for a model that isn't in `models` raises a `ValueError` (stacks.py:1146-1154). The weights can't sum to 0 or less when they're being normalised.

## What scale_loadings changes

The normalisation in the last example is controlled by `scale_loadings`, which is `True` by default. Set it to `False` and the weights go in exactly as given: the ensemble is $\sum_k w_k f_k$ with no division by $\sum_k w_k$.

The name and the 2 behaviours come from R's `modeltime.ensemble::ensemble_weighted(loadings, scale_loadings)`.

### Worked example 7: raw weights

```python
raw_ens = SimpleEnsemble(models=fits, weights={"linear": 1, "forest": 1, "boost": 2},
                         scale_loadings=False)
print(raw_ens.get_model_weights())
print(raw_ens.predict(test.head(3)).round(1))
print("rmse %.1f" % score(raw_ens.predict(test)[".pred"].to_numpy())[0])

unit_ens = SimpleEnsemble(models=fits, weights={"linear": 0.25, "forest": 0.25, "boost": 0.5},
                          scale_loadings=False)
print("sums to 1, same as scaled:",
      np.allclose(unit_ens.predict(test)[".pred"], weighted_ens.predict(test)[".pred"]))
```

```text
    model  weight
0  linear     1.0
1  forest     1.0
2   boost     2.0
    .pred
0  1145.0
1  1222.1
2  1217.6
rmse 911.4
sums to 1, same as scaled: True
```

With raw weights of 1, 1 and 2, each prediction is 4 times a sensible blend: 1,145 cents a gallon for a week the members put near 286. The rmse is 911. Nothing warns you.

The library treats raw weights as a deliberate choice.

When the raw weights already sum to 1, `scale_loadings=False` gives the same predictions as the default. So the switch matters only when the weights don't sum to 1, and then you're asking for a forecast that is scaled up or down as a whole. That's rarely what a pricing desk wants.

Keep the default unless you have a reason you can write down.

> **Coming from R?** `SimpleEnsemble` follows `modeltime.ensemble`: `type="mean"` and `type="median"` match `ensemble_average(type = )`, and `weights` with `scale_loadings` match `ensemble_weighted(loadings, scale_loadings)`. The learned-weight stack in Chapter 150 follows the `stacks` package: `stacks()`, `add_candidates()` and `blend_predictions()` keep their R names.

## Scoring on the held-out year

Put every member and every ensemble side by side, on the same 52 weeks.

### Worked example 8: the scorecard

```python
scorecard = pd.DataFrame(
    [(name, *score(preds[name])) for name in preds]
    + [("mean (1/3 each)", *score(mean_pred)),
       ("median", *score(median_pred)),
       ("weighted 1/1/2", *score(weighted_pred))],
    columns=["model", "rmse", "mae"]).sort_values("rmse").round(3)
print(scorecard.to_string(index=False))
```

```text
          model   rmse   mae
          boost  8.214 5.441
 weighted 1/1/2  9.505 5.242
mean (1/3 each) 10.170 5.413
         median 11.050 6.007
         forest 11.585 6.499
         linear 12.625 7.315
```

The same scorecard as bars. Rmse is the upper bar in each pair and mae the lower one.

![Horizontal bars of rmse and mae for the 3 members and 3 ensembles on the 52 held-out weeks, with boost lowest on rmse and the weighted mean lowest on mae](../images/ch20_scorecard.png)

On rmse the boosted model wins, every ensemble sits between it and the weaker 2, and the more weight an ensemble gives to boost, the closer it gets.

On mae the order changes at the top. The weighted mean (5.242) and the plain mean (5.413) both beat boost (5.441). So which model is best depends on the loss you care about.

If a 25-cent miss in a tight week costs the desk far more than 5 small misses, rmse is the right scorecard and boost alone wins. If every cent of miss costs the same, the weighted mean is slightly ahead.

This is a real result, and it's common. When one model captures structure the others miss, averaging it with them dilutes that structure in the weeks where the structure shows. The members here differ in skill much more than they differ in their mistakes.

### Worked example 9: the weight you mustn't pick from the test year

It's tempting to sweep boost's share and keep the best. Here's what that sweep looks like on the test year.

```python
for w_boost in [0.0, 0.25, 0.5, 0.75, 1.0]:
    w_rest = (1 - w_boost) / 2
    blend = w_rest * preds["linear"] + w_rest * preds["forest"] + w_boost * preds["boost"]
    print(f"boost weight {w_boost:4.2f}  rmse {score(blend.to_numpy())[0]:6.3f}")
```

```text
boost weight 0.00  rmse 11.739
boost weight 0.25  rmse 10.536
boost weight 0.50  rmse  9.505
boost weight 0.75  rmse  8.708
boost weight 1.00  rmse  8.214
```

The curve falls all the way to boost alone. On this year, the best weighted average is no average at all.

But a weight picked by looking at the test year has used the test year, and its 8.21 is no longer a fair estimate of next year's error. Weights have to be learned from data the members didn't train on and that you won't score on. Out-of-fold predictions are the standard source, and Chapter 150 builds a stack from them.

> **Tip:** Choosing members by their test score has the same problem. If you drop the linear model because it scored worst here, you've tuned the ensemble on the test year. Decide membership with resampling (Chapter 19 compares models that way) and keep the test year for the final check.

## When an equal-weight average is the baseline to beat

None of this makes averaging a bad idea. The equal-weight mean is the right starting point in 3 situations, and each is common on a commodity desk:

| Situation | Why the mean is hard to beat |
|---|---|
| Members score about the same on resamples | The ambiguity term is then all gain, and learned weights mostly fit noise |
| Little data to learn weights from | 52 weekly rows can't pin down 3 weights and an intercept with much confidence |
| The regime may change | Weights learned on one regime carry its ranking into the next; equal weights assume nothing |

Forecasting research has found the same thing many times: a plain average of forecasts often beats weights estimated from a short history. Stock and Watson (2004) named this the forecast combination puzzle, and Smith and Wallis (2009) traced it to the estimation error in the weights, which can cost more than the weights gain.

So report the equal-weight mean alongside any cleverer scheme. If a learned stack can't beat it on held-out data, ship the mean or the best single model. On this scenario the best single model wins on rmse, and Chapter 151 shows the learned stack doesn't change that, though the stack edges ahead on mae.

> **py-tidymodels Extra:** `SimpleEnsemble` also forecasts, draws intervals and refits. `predict(new_data, type="pred_int", alpha=0.1)` adds `.pred_lower` and `.pred_upper` from a split-conformal quantile of residuals, `calibrate(data)` returns a new ensemble with held-out residuals stored for that quantile (without it the band uses in-sample training residuals, and `predict()` warns that it under-covers), `forecast(h=, new_data=)` combines each member's `forecast()`, and `refit(data)` refits every member and returns a new ensemble (`refit(data, recalibrate=holdout)` calibrates the refit members too). A `BlendedStack` has `predict(new_data, type="pred_int")` as well. Chapter 151 runs all of these on this scenario and measures interval coverage.

Averaging is one way to combine models. Residual boosting is another: Chapters 33 and 32 fit a second model to the first model's errors, so the members work in sequence rather than side by side.

## Where this Part goes

Part XIII has 2 halves. The first asks whether to combine the 3 models and how. The second asks what you can tell a desk head about the boosted model, and what you must not say.

Every chapter rebuilds the same scenario with the same first block, so any of them runs on its own.

| Chapter | Title | Question it answers |
|---|---|---|
| 20 | Ensembles of models (this one) | Does averaging the 3 models help, and when should it? |
| 70 | Stacking with out-of-fold predictions | How do you let the data pick the weights without leaking the truth? |
| 71 | Blending, uncertainty and when a stack loses | The stack's own score says it wins; the held-out year disagrees. Which do you ship, and how wide is the band? |
| 27 | Model storytelling and reporting | What does `ModelStory` write about the boosted model, and which of its numbers are in-sample? |
| 72 | Importance and relationships for stakeholders | Which inputs matter, which way they push, and does the story find the tight-stock premium? |
| 73 | Diagnostics, counterfactuals and time-varying stories | Are the errors well behaved, what would change this week's price, and has the model leaned on the same inputs all along? |
| 74 | Comparing models with StorySet and variable reports | Do 3 models agree on the drivers, on held-out data or only in-sample? |
| 75 | Reports and narrative safety | What goes into the HTML, PDF and PPTX reports, and how does a correlation get relabelled as a lever? |

The chapters cross-link to Part XII where `py_story` calls `py_sensitivity` underneath (Chapters 134 and 136), and to Chapter 30 for intervals.

## Refit the members that survived

`blend_predictions` learns a stacking coefficient for each candidate. `fit_members` refits only the candidates whose coefficient is not exactly 0, on the training frame stored by `add_candidates(train=)` (or on `data=`). Call it after `blend_predictions`. `predict` raises until that refit when the candidates were registered as `model_defs`. `Stacks.fit_members` delegates to `BlendedStack.fit_members`. See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import linear_reg
from py_stacks import stacks
from py_workflows import workflow

train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "y": [1.0, 3.0, 5.0, 7.0, 9.0]})
hold = pd.DataFrame({".pred": train["y"], "actual": train["y"]})
member = workflow().add_formula("y ~ x").add_model(linear_reg())
ready = (
    stacks()
    .add_candidates(hold, name="line", model_defs={"line": member}, train=train)
    .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
    .fit_members()
)
print(ready.predict(train.iloc[:2])[".pred"].round(4).tolist())
```

The first two predictions are `[1.005, 3.0025]`. `add_candidates` warns when the prediction frame has no `.fold` or `.config` column, because those rows may not be out-of-fold. The resampled path earlier in this chapter is the one to use for a real stack. This call only shows `fit_members`.

## Summary

- On the 52 held-out weeks the members score rmse 12.625 (linear), 11.585 (forest) and 8.214 (boost).
- Their held-out residuals correlate between 0.76 and 0.89, against 0.34 to 0.53 on the training rows. Judge diversity on rows the models never saw.
- 9 tight-stock weeks carry most of the error, and every model misses low on them, so averaging can't cancel it.
- `SimpleEnsemble(models=fits)` gives each member 1/3 and scores 10.170; `type="median"` scores 11.050 and refuses `weights`, but `get_model_weights()` still reports 1/3 each.
- `weights={"linear": 1, "forest": 1, "boost": 2}` normalises to 0.25/0.25/0.50 and scores 9.505. On mae it beats boost (5.242 against 5.441), so the winner depends on the metric. With `scale_loadings=False` the same weights multiply the forecast by 4.
- The ensemble's mean squared error is the average member's minus the ambiguity: 120.357 minus 16.925 is 103.431. It beats the best member only when that spread is wide.
- Weights and members picked from the test year spend the test year. Learn them from out-of-fold predictions (Chapter 150).

## Ensemble cookbook

Compare candidates with a `WorkflowSet` and resampling ([Chapter 19](11-comparing-models-with-resampling.md)), then stack the out-of-fold predictions with `BlendedStack` ([Chapter 150](70-stacking-out-of-fold.md)) or average them with `SimpleEnsemble`.

## Exercises

1. Build a 2-member mean of linear and boost, whose held-out residuals correlate least (0.764). Does it beat the 3-member mean? Compute its ambiguity and explain the result with the identity.
2. Repeat worked example 2 with the residual correlation computed on the 43 weeks with stocks at or above 222 million bbl. Are the models more diverse away from the premium?
3. Add a fourth member, `boost_tree(trees=300, tree_depth=6, learn_rate=0.05)`, to `fits` and rebuild the mean. Does a second boosted model help the average, and what does its residual correlation with the first one tell you?
4. Read `_combine` in `py_stacks/stacks.py`. What happens to a median ensemble with 2 members? Check your answer with `SimpleEnsemble(models={"linear": fits["linear"], "boost": fits["boost"]}, type="median")`.
5. Pass weights of `{"linear": 0.3, "forest": 0.3, "boost": 0.3}` with `scale_loadings=False`. Predict on `test` and explain the rmse. When could weights that sum to less than 1 make sense?
6. Rebuild the members on `train.iloc[:156]`, pick boost's weight by the sweep in worked example 9 scored on `train.iloc[156:]`, and score that weight on `test`. How far is the chosen weight from 1, and how much worse is its test rmse than the boost-only 8.214?
