# Chapter 80: Filter scores, retained predictors and supervised-step safety

> **See also:** [Chapter 71](152-supervised-filters.md) runs all sixteen supervised filters on one dataset.

You have thirty candidate predictors and need to know which ones to keep. If you act on the answer, the short version is this: score every predictor several ways, bind the scores into one table, and read the table instead of any single column. A correlation or an impurity importance will credit a predictor that only proxies a real driver. A conditional permutation importance will not. This chapter shows the table, the three safety rules that keep supervised selection honest (a seeded exact test, an expression-based retain step, a typed error for a missing outcome), and the figures that make the differences visible.

If you build the pipelines, the chapter covers the `py_recipes.filter_scores` helpers `bind_scores`, `fill_safe_values`, `rank_best_score` and `score_imp_rf_conditional`, the r x c Fisher test inside `step_filter_chisq`, `step_predictor_retain`, and `MissingOutcomeError` with the `needs_outcome_for_prep()` hook. It follows Chapters 77, 181 and 68 on feature selection and assumes you have used a `step_filter_*` step before.

## Learning Objectives

- Compute several filter scores on one frame and bind them into a predictor x score table with `bind_scores`
- Make missing and infinite scores safe with `fill_safe_values`, and rank predictors with `rank_best_score`
- Explain why marginal permutation importance over-credits correlated predictors, and read `score_imp_rf_conditional`
- Run the r x c Fisher exact test in `step_filter_chisq` and explain its seed and its p-value floor
- Keep predictors by a boolean expression over filter scores with `step_predictor_retain`
- Say when `Recipe.prep` raises `MissingOutcomeError`, when it does not, and which steps can prep without the outcome

## The scenario

The data are **synthetic**, from a seeded generator, so every number below can be rerun. 400 rows and six numeric predictors. `y = 3*x1 + 1.5*x3 + 0.5*x6 + noise`, with noise standard deviation 1. The predictor `x2` has no effect on `y` at all: it is a copy of `x1` with its own noise added, correlated 0.92 with `x1`. `x4` and `x5` are pure noise.

```python
import numpy as np, pandas as pd

rng = np.random.default_rng(86); n = 400
x1 = rng.normal(size=n)
x2 = 0.92 * x1 + np.sqrt(1 - 0.92**2) * rng.normal(size=n)
x3, x4, x5, x6 = rng.normal(size=(4, n))
y = 3 * x1 + 1.5 * x3 + 0.5 * x6 + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, x1=x1, x2=x2, x3=x3, x4=x4, x5=x5, x6=x6))
print(df.drop(columns="y").corr().round(2).loc[["x1", "x2"]])
```

```text
      x1    x2    x3    x4    x5    x6
x1  1.00  0.92 -0.10  0.02  0.03  0.01
x2  0.92  1.00 -0.09  0.02  0.02 -0.00
```

The right answer is known: keep `x1`, `x3` and `x6`, drop `x2`, `x4` and `x5`. Any selection method that disagrees is telling you something about the method.

## Binding scores into one table

Every score in the `py_recipes.filter_scores` registry takes the same arguments and returns a tidy frame of `variable`, `score` and `direction`. `bind_scores` puts several of them side by side. The direction of each score (is bigger better or smaller better) travels with the table in `attrs`.

```python
from py_recipes.filter_scores import (
    bind_scores, fill_safe_values, rank_best_score, score_filter,
)

names = ["cor_pearson", "aov_pval", "mutual_info", "imp_rf",
         "imp_rf_permutation", "imp_rf_conditional"]
W = bind_scores({k: score_filter(k, df, "y") for k in names})
print(W.round(4).to_string())
print(W.attrs["directions"])
```

```text
          cor_pearson  aov_pval  mutual_info  imp_rf  imp_rf_permutation  imp_rf_conditional
variable                                                                                    
x1             0.8368    0.0000       0.6448  0.3900              0.9926              0.4121
x2             0.7800    0.0000       0.4142  0.3560              0.0364              0.0091
x3             0.3437    0.0000       0.0705  0.1452              0.2327              0.2547
x4             0.0133    0.7913       0.0000  0.0295             -0.0007             -0.0019
x5             0.0017    0.9728       0.0000  0.0308             -0.0032             -0.0022
x6             0.1622    0.0011       0.0370  0.0485              0.0169              0.0203
{'cor_pearson': 'maximize', 'aov_pval': 'minimize', 'mutual_info': 'maximize', 'imp_rf': 'maximize', 'imp_rf_permutation': 'maximize', 'imp_rf_conditional': 'maximize'}
```

Read down the first four columns. Each one ranks `x2` second, ahead of `x3`, the true driver. Only the last two columns, the permutation importances, put `x2` near zero. The picture below shades each column by how good the value is within that score, so a minimised p-value and a maximised correlation read the same way.

![Heatmap of six filter scores for predictors x1 to x6, with a bar chart of each predictor's mean rank across the scores. x2 is shaded dark in the correlation, ANOVA, mutual information and impurity columns and pale in both permutation columns.](../images/ch86_score_heatmap.png)

The bar chart on the right is `rank_best_score`, covered below. The p-value column prints as 0.0000 in the table because `x1` has p of about 3.5e-106 and `x2` about 4.8e-83. The heatmap prints them in scientific notation.

### Missing and infinite scores

A score can fail on a column: a correlation of a constant, an ANOVA with p exactly 0 turned into `-log10 p = inf`. `fill_safe_values` replaces a missing score with the worst finite value in that column, and an infinity on the best side with the best finite value, so a failure can never look good and a perfect score cannot break a rank. Here three cells are damaged on purpose:

```python
bad = W[["cor_pearson", "aov_pval", "mutual_info"]].copy()
bad.loc["x4", "cor_pearson"] = np.nan
bad.loc["x5", "aov_pval"] = np.inf       # worst side for a p-value
bad.loc["x2", "mutual_info"] = np.inf    # best side for mutual information
bad.attrs = dict(W.attrs)
print(bad.round(4).to_string())
print(fill_safe_values(bad).round(4).to_string())
```

```text
          cor_pearson  aov_pval  mutual_info
variable                                    
x1             0.8368    0.0000       0.6448
x2             0.7800    0.0000          inf
x3             0.3437    0.0000       0.0705
x4                NaN    0.7913       0.0000
x5             0.0017       inf       0.0000
x6             0.1622    0.0011       0.0370
          cor_pearson  aov_pval  mutual_info
variable                                    
x1             0.8368    0.0000       0.6448
x2             0.7800    0.0000       0.6448
x3             0.3437    0.0000       0.0705
x4             0.0017    0.7913       0.0000
x5             0.0017    0.7913       0.0000
x6             0.1622    0.0011       0.0370
```

The `NaN` for `x4` became 0.0017, the smallest finite correlation. The infinite p-value for `x5` became 0.7913, the largest finite one. The infinite mutual information for `x2` became 0.6448, the best finite value. The direction of each score decides which end is "worst", which is why `bind_scores` keeps it in `attrs`. If you build the table by hand, pass `directions={"cor_pearson": "maximize", ...}`.

### Ranking without a desirability function

`rank_best_score` ranks every predictor within each score, in that score's own direction (rank 1 is best), averages the ranks, and sorts. It calls `fill_safe_values` first, so a missing score ranks last.

```python
print(rank_best_score(W).round(2).to_string())
```

```text
  variable  rank_cor_pearson  rank_aov_pval  rank_mutual_info  rank_imp_rf  rank_imp_rf_permutation  rank_imp_rf_conditional  mean_rank  rank
0       x1                 1              1                 1            1                        1                        1       1.00     1
1       x2                 2              2                 2            2                        3                        4       2.50     2
2       x3                 3              3                 3            3                        2                        2       2.67     3
3       x6                 4              4                 4            4                        4                        3       3.83     4
4       x4                 5              5                 5            6                        5                        5       5.17     5
5       x5                 6              6                 5            5                        6                        6       5.67     6
```

A mean rank summarises the scores and decides nothing. Here it puts the proxy `x2` second, ahead of the true driver `x3`, because four of the six scores are fooled by the correlation. When most of your scores share a blind spot, their average inherits it. The next section is about the score that does not.

## Marginal and conditional permutation importance

Permutation importance shuffles one predictor and measures how much a fitted forest's hold-out score drops. With correlated predictors the marginal version has a known flaw: shuffling `x1` alone makes rows where `x1` and `x2` disagree, a combination the forest never saw in training, and its predictions go badly wrong. That is why `x1` scores 0.99 in the marginal column. The proxy `x2` gets only 0.036 here because this forest leans mostly on `x1`, so the credit is unevenly split between two predictors that carry one signal. The impurity importance has no hold-out check at all and gives `x2` 0.356.

Conditional permutation importance (Strobl et al. 2008, the idea behind `party::varimp(conditional = TRUE)`) shuffles a predictor only among rows that have similar values of the predictors correlated with it. `score_imp_rf_conditional` takes the covariates from the hold-out rows: the other numeric predictors whose absolute correlation with the predictor is at least `threshold` (default 0.2), at most `max_covariates` of them (default 3). It cuts each into `n_bins` equal-frequency bins (default 3), and permutes within each cell of the bin cross. A predictor with no correlated covariate is permuted marginally, so it scores like `imp_rf_permutation`.

```python
cond = score_filter("imp_rf_conditional", df, "y",
                    threshold=0.2, n_bins=3, max_covariates=3, random_state=0)
print(cond.round(4).to_string())
again = score_filter("imp_rf_conditional", df, "y", random_state=0)
print("same seed, same scores:", cond.equals(again))
```

```text
  variable   score direction
0       x1  0.4121  maximize
1       x2  0.0091  maximize
2       x3  0.2547  maximize
3       x4 -0.0019  maximize
4       x5 -0.0022  maximize
5       x6  0.0203  maximize
same seed, same scores: True
```

The forest is fit on the first 75 percent of rows and scored on the last 25 percent (`holdout=0.25`), so row order is respected and no later row trains the forest. `random_state` makes the result repeatable. Three bars per predictor tell the story:

![Grouped bar chart of importance for predictors x1 to x6 under impurity importance, marginal permutation importance and conditional permutation importance. Impurity gives x2 almost as much as x1. Marginal permutation gives x1 about 0.99 and x2 about 0.04. Conditional permutation gives x1 about 0.41, x2 about 0.01 and x3 about 0.25.](../images/ch86_marginal_vs_conditional.png)

Two things to read from it, and one to not over-read.

- The grey impurity bars give the proxy `x2` (0.356) almost the importance of the driver `x1` (0.390). A filter that keeps everything above 0.3 keeps both.
- The conditional bars give `x2` 0.009. Once `x1`'s neighbourhood is held fixed, `x2` adds nothing, which is the truth of how the data were made.
- Do not compare bar heights across the two permutation methods as if they were on one scale. `x1` falls from 0.99 to 0.41 because shuffling it inside `x2`'s bins leaves most of its information in place. The conditional score asks "what does `x1` add beyond its correlated neighbours", a smaller question than the marginal one.

This is one dataset and one forest seed. The strata are quantile bins, not partykit's tree-derived grid, so the score approximates the R function and will not match it digit for digit. With 100 hold-out rows the small values (`x6` at 0.020) are noisy; the large gap between `x2` and the real drivers is not.

## The r x c Fisher exact test

For categorical predictors against a categorical outcome, `step_filter_chisq` offers `method="chisq"` or `method="fisher"`. A 2 x 2 table uses scipy's exact Fisher test. A larger r x c table has no exact enumeration in scipy, so the step evaluates the Fisher-Freeman-Halton test as a Monte-Carlo permutation p-value with 9999 resamples, seeded by `random_state` (default 0). Two consequences follow, and the figure shows both.

The scenario: 240 rows, a three-class outcome `seg`, and three categorical predictors. `region` follows the outcome about half the time, while `tier` and `chan` are random.

```python
cat_rng = np.random.default_rng(86); m = 240
seg = cat_rng.choice(["low", "mid", "high"], size=m, p=[0.4, 0.35, 0.25])
follow = pd.Series(seg).map({"low": "north", "mid": "south", "high": "east"}).to_numpy()
region = np.where(cat_rng.random(m) < 0.55, follow,
                  cat_rng.choice(["north", "south", "east", "west"], size=m))
cat = pd.DataFrame(dict(seg=seg, region=region,
                        tier=cat_rng.choice(["a", "b", "c", "d"], size=m),
                        chan=cat_rng.choice(["web", "store", "phone"], size=m)))
print(pd.crosstab(cat.region, cat.seg))
for s in (0, 1, 7):
    r = score_filter("fisher_pval", cat, "seg", random_state=s)
    print(s, dict(zip(r.variable, r.score.round(4))))
print(score_filter("chisq_pval", cat, "seg").round(4).to_string())
```

```text
seg     high  low  mid
region                
east      47   10   10
north      6   60   13
south      5   13   47
west       7   12   10
0 {'region': 0.0001, 'tier': 0.1023, 'chan': 0.6177}
1 {'region': 0.0001, 'tier': 0.1086, 'chan': 0.6137}
7 {'region': 0.0001, 'tier': 0.1052, 'chan': 0.6083}
  variable   score direction
0   region  0.0000  minimize
1     tier  0.1143  minimize
2     chan  0.6135  minimize
```

First, the seed changes the p-value of a weak predictor: `tier` moves between 0.1023, 0.1086 and 0.1052 across seeds 0, 1 and 7. Rerunning with the same seed gives the same number, which is what makes a selection reproducible. Second, a strong predictor cannot score below 1/10000. With 9999 resamples the smallest attainable p-value is 0.0001, so `region` is stuck there for every seed, while the chi-squared p-value for the same table prints as 0.0000. Both facts are visible below.

![Bar chart of minus log10 p-value for the categorical predictors region, tier and chan. The chi-squared bar for region is far above the dashed line at 4, which marks the p-value floor of a 9999-resample test. The Fisher bar for region sits on the line, and the dots for seeds 0, 1 and 7 coincide there. The tier and chan bars are near 1 and 0.2.](../images/ch86_fisher_rxc.png)

The practical rule: use the Fisher score to rank and threshold, and do not read a tiny Fisher p-value as a measured magnitude. The step's score is `-log10 p`, so a threshold of 1.3 keeps `p < 0.05`:

```python
from py_recipes import recipe

rec = recipe(cat, "seg ~ .").step_filter_chisq(
    outcome="seg", method="fisher", threshold=1.3, random_state=0)
prepped = rec.prep(cat)
print(list(prepped.bake(cat).columns))
```

```text
['seg', 'region']
```

## Keeping predictors by expression

`step_predictor_retain` turns the score table into a decision. You write a boolean expression over registry score names; the step scores every candidate on the rows passed to `prep`, evaluates the expression, and keeps the predictors for which it is true. R-style `|`, `&` and `!` work, and a comparison against a missing score is false. Because the scores are recomputed at every `prep`, each resampling fold scores its own analysis rows.

```python
rec = recipe(df, "y ~ .").step_predictor_retain(
    "cor_pearson > 0.1 & imp_rf_conditional > 0.01")
step = rec.prep(df).steps[0]
print(step.selected_features_)
print(step.scores_.round(3).to_string())
```

```text
['x1', 'x3', 'x6']
  variable  cor_pearson  imp_rf_conditional  retained
0       x1        0.837               0.412      True
1       x2        0.780               0.009     False
2       x3        0.344               0.255      True
3       x4        0.013              -0.002     False
4       x5        0.002              -0.002     False
5       x6        0.162               0.020      True
```

The expression requires both a visible association and a positive unique contribution, and it recovers exactly the three real drivers. The figure puts the two scores on the axes and the thresholds as dashed lines. A predictor must sit in the upper-right quadrant to survive.

![Scatter plot of cor_pearson on the x axis against imp_rf_conditional on the y axis for x1 to x6, with dashed threshold lines at 0.1 and 0.01. x1, x3 and x6 are green circles in the upper-right region and are retained. x2 is an orange cross at correlation 0.78 but just below the conditional threshold. x4 and x5 are orange crosses near the origin.](../images/ch86_retain_thresholds.png)

`x2` is the instructive point. It passes any correlation test with room to spare (0.78), and it fails only on the conditional axis. The choice of expression decides the outcome, and it is cheap to see how:

```python
for ex in ["cor_pearson > 0.3", "aov_pval < 0.05",
           "cor_pearson > 0.3 & imp_rf_conditional > 0.05"]:
    kept = recipe(df, "y ~ .").step_predictor_retain(ex).prep(df).steps[0].selected_features_
    print(f"{ex:50s} -> {kept}")
```

```text
cor_pearson > 0.3                                  -> ['x1', 'x2', 'x3']
aov_pval < 0.05                                    -> ['x1', 'x2', 'x3', 'x6']
cor_pearson > 0.3 & imp_rf_conditional > 0.05      -> ['x1', 'x3']
```

The thresholds are yours to choose and none of them is validated by this one dataset. The last expression, for example, drops the weak but real driver `x6`, because 0.020 is below 0.05. If you tune thresholds, tune them inside resampling (Chapter 25) and not on the frame you will report.

One caution from the step's own docstring: the set of kept predictors can change from fold to fold. A workflow whose formula names its predictors (`y ~ x1 + x2 + x3`) will fail or warn in a fold that drops one of them. Pair this step with `y ~ .` or a recipe formula, as above.

## MissingOutcomeError: supervised steps need the outcome

A supervised step fits against the outcome. Prepping one on predictors alone used to be a silent no-op or a late, unrelated failure. `Recipe.prep` now checks first and raises `MissingOutcomeError`, a subclass of `ValueError`, so existing `except ValueError` handlers still work.

```python
from py_recipes import MissingOutcomeError

X = df.drop(columns="y")
rec = recipe(df, "y ~ .").step_filter_anova(outcome="y", threshold=0.5)
try:
    rec.prep(X)
except MissingOutcomeError as e:
    print(type(e).__name__, "-", e)
print(issubclass(MissingOutcomeError, ValueError))
```

```text
MissingOutcomeError - StepFilterAnova is a supervised step and needs the outcome column when it is prepped (outcome 'y' is not a column of the data). Prep on a frame that includes the outcome; supervised steps cannot be fitted on predictors alone.
True
```

The message names the step and the missing column. The usual cause is prepping on a frame that went through `drop(columns=outcome)`, or on the test split of a hold-out. Fit on training rows that include the outcome, and bake the new data afterwards.

The guard runs only when `training=True`, which is the default. With `training=False` the recipe is not asked to fit anything, so the guard stays out of the way:

```python
try:
    rec.prep(X, training=False)
except Exception as e:
    print(type(e).__name__, "-", e)
```

```text
ValueError - Step must be prepped before baking
```

The guard did not fire, but a supervised filter that was never fitted cannot bake, and the step says so. The `training=False` path matters for steps that have nothing to fit at all.

The check `Recipe.prep` makes for each step, in order:

```mermaid
flowchart TD
    A["rec.prep(data)"] --> B{"training=True?"}
    B -->|no| C["guard skipped, nothing fitted"]
    B -->|yes| D{"supervised step?"}
    D -->|no| G["fit the step"]
    D -->|yes| E{"needs_outcome_for_prep() true?"}
    E -->|no| G
    E -->|yes| F{"outcome column in data?"}
    F -->|yes| G
    F -->|no| H["raise MissingOutcomeError"]
```

### Steps that do not need the outcome in a given configuration

Some supervised steps read the outcome only in some configurations. Such a step defines `needs_outcome_for_prep()`, and `Recipe.prep` calls it before raising. Two real cases:

- `StepSelectCorr(method="multicollinearity")` removes one of each highly correlated predictor pair, and does not use the outcome. `method="outcome"` does.
- `StepDegreeDays(base=15.5)` has a fixed base temperature. Without `base` it searches for the base using the outcome.

```python
print(list(recipe(df, "y ~ .").step_select_corr(
    outcome="y", threshold=0.8, method="multicollinearity",
    drop_policy="higher_index").prep(X).bake(X).columns))

t = pd.DataFrame({"temperature": np.linspace(-5, 25, n), "x1": x1})
print(list(recipe(df, "y ~ .").step_degree_days(
    temperature_column="temperature", kind="hdd", base=15.5).prep(t).bake(t).columns))
try:
    recipe(df, "y ~ .").step_degree_days(
        temperature_column="temperature", kind="hdd").prep(t)
except MissingOutcomeError as e:
    print(type(e).__name__, "-", str(e)[:70])
```

```text
['x1', 'x3', 'x4', 'x5', 'x6']
['temperature', 'x1', 'temperature_hdd']
MissingOutcomeError - StepDegreeDays is a supervised step and needs the outcome column when
```

The first call dropped `x2`, using the `higher_index` rule (of two correlated predictors, drop the later column), and never saw `y`. That rule is mechanical, and in this dataset it happens to drop the proxy. It would have dropped the true driver if the columns had been in the other order, so use `drop_policy="lower_corr"` when the outcome is available. The second call added the `temperature_hdd` feature with the fixed base. The third asked the step to search for a base, which needs the outcome, and was refused.

## Summary

| Need | Use | Watch for |
|---|---|---|
| Compare scores for many predictors | `bind_scores`, then read the whole table | A shared blind spot: four of six scores credit the proxy `x2` |
| Failed or infinite scores | `fill_safe_values` | Pass `directions=` when you built the table by hand |
| One ranking | `rank_best_score` | A mean rank inherits whatever most scores get wrong |
| Credit only a predictor's own signal | `imp_rf_conditional` | Quantile strata in place of partykit's grid; compare scores within a method, not across |
| Categorical association | `step_filter_chisq(method="fisher")` | Seeded; p cannot go below 1/10000 on r x c tables |
| Decide who stays | `step_predictor_retain("...")` | Thresholds are yours; use `y ~ .`, since kept columns vary by fold |
| Prep without the outcome | nothing, except steps whose `needs_outcome_for_prep()` is false | `MissingOutcomeError`, only when `training=True` |

## Exercises

1. Change the correlation between `x1` and `x2` from 0.92 to 0.5 and rerun the table. Which scores stop crediting `x2`, and at what correlation does `imp_rf_conditional` start to treat the pair as independent?
2. Rerun `step_predictor_retain` with `score_options={"imp_rf_conditional": {"n_bins": 5}}`. Does the kept set change? Why might finer strata matter with only 100 hold-out rows?
3. Add a fourth category to `seg` and rerun the Fisher scores with three seeds. Does the p-value floor move?
4. Call `StepSelectCorr(outcome="y", method="outcome").needs_outcome_for_prep()` and the same with `method="multicollinearity"`. Predict the answers first.
