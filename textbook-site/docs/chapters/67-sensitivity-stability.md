# Chapter 140: How much to trust an importance ranking

Chapter 134 (Sensitivity analysis: how a fitted model responds to its inputs) left a puzzle on the table. On the same 108 held-out weeks, the boosted fit ranks distillate stocks first and the linear fit ranks gasoil demand first.

Is that a real difference between the models, or would the order flip if you ran it again? This chapter is about that question.

If you act on the ranking, here's the short version. A permutation importance wobbles for 3 reasons: the random shuffles, the particular weeks you scored it on, and the particular weeks the model was fitted on. The interval that `py_sensitivity` prints covers the first one only.

So treat the printed interval as a floor on the uncertainty. Before you tell anyone that stocks matter more than demand, check that the order holds across time windows, and score temperature and demand together, because the data can't tell them apart.

If you build the model, the rest of the chapter derives the interval, shows how `n_repeats` and `random_state` move it, scores correlated inputs as one unit with `groups=`, and refits the workflow on rolling windows with `importance_over_resamples` using 3 scores: `pfi`, `lofo` and a linear-only `shap`.

## Learning Objectives

- Compute `confidence_intervals(alpha=...)` on a PFI result and rebuild the bounds by hand from `importance_std` and `n_repeats`
- Change `n_repeats` and `random_state` and judge whether an interval covers the noise it claims to
- Name the 2 sources of variation the interval leaves out: the evaluation rows and the refit
- Score correlated inputs as one unit with `groups=`, and explain why the joint score beats the sum of the parts
- Run `importance_over_resamples` with `method="pfi"`, `"lofo"` and `"shap"`, and read the `detail` and `summary` frames
- Read `cv` and `rank_sd`, build splits with `build_importance_resamples`, and draw them with `plot_importance_stability`

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl). Temp and demand move almost in lockstep (r = -0.974), and the generator adds a premium when stocks are tight and the weather is cold at the same time.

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

Temp has no term of its own in the generator. It reaches the crack only through the cold-and-tight premium, and in the data it rides along with demand.

## Intervals from repeated shuffles

Permutation importance shuffles one column, scores the model again and records how far R squared falls. One shuffle is one random draw, so PFI does it `n_repeats` times (10 by default) and reports the mean as `importance` and the spread as `importance_std`. `confidence_intervals()` turns those 2 numbers into bounds:

```python
pd.set_option("display.width", 120)
cols = ["feature", "importance", "importance_std", "ci_lower", "ci_upper", "rank"]
pfi_lin = lin_fit.sensitivity(test, method="pfi")
pfi_gbm = gbm_fit.sensitivity(test, method="pfi")
print({k: pfi_gbm.metadata[k] for k in ("n_repeats", "random_state", "n_observations")})
print(pfi_lin.confidence_intervals()[cols].round(3).to_string(index=False))
print(pfi_gbm.confidence_intervals()[cols].round(3).to_string(index=False))
```

```text
{'n_repeats': 10, 'random_state': 42, 'n_observations': 108}
feature  importance  importance_std  ci_lower  ci_upper  rank
 demand       0.432           0.032     0.408     0.456     1
 stocks       0.389           0.067     0.339     0.439     2
   temp       0.091           0.014     0.080     0.102     3
freight       0.010           0.008     0.004     0.017     4
  brent       0.006           0.005     0.003     0.010     5
feature  importance  importance_std  ci_lower  ci_upper  rank
 stocks       0.494           0.116     0.407     0.582     1
 demand       0.422           0.048     0.386     0.458     2
   temp       0.140           0.021     0.125     0.156     3
freight       0.021           0.012     0.012     0.030     4
  brent       0.015           0.010     0.008     0.022     5
```

Read the boosted table first. Stocks sits at 0.494 with bounds 0.407 to 0.582; demand at 0.422 with 0.386 to 0.458. The intervals overlap, so on this evidence alone the boosted fit doesn't clearly prefer stocks over demand.

The linear table is tidier. Demand's lower bound (0.408) is under stocks' upper bound (0.439), so those 2 overlap too. Temp, freight and brent sit well apart from the top pair in both fits.

The interval is a t-interval over the repeats. `importance_std` is the spread `s` with divisor `n` (`np.std`, the scikit-learn convention), so the sample standard deviation is `s` times the square root of `n / (n - 1)`. With `n` repeats and mean importance `I`, that gives:

$$
I \pm t_{1-\alpha/2,\; n-1} \cdot \frac{s}{\sqrt{n-1}}
$$

Rebuild the boosted stocks row by hand, then ask for an 80% interval with `alpha=0.2`:

```python
from scipy import stats

row = pfi_gbm.scores.set_index("feature").loc["stocks"]
n = pfi_gbm.metadata["n_repeats"]
t_crit = stats.t.ppf(0.975, n - 1)
half = t_crit * row["importance_std"] / np.sqrt(n - 1)
print(round(t_crit, 3), round(row["importance"] - half, 3), round(row["importance"] + half, 3))
print(pfi_gbm.confidence_intervals(alpha=0.2)[cols].head(2).round(3).to_string(index=False))
```

```text
2.262 0.407 0.582
feature  importance  importance_std  ci_lower  ci_upper  rank
 stocks       0.494           0.116     0.441     0.548     1
 demand       0.422           0.048     0.400     0.444     2
```

The hand calculation matches. `confidence_intervals()` reads `n_repeats` from `metadata`, so the bounds follow whatever you passed to the PFI call. At 80% the stocks and demand intervals still overlap (0.441 against 0.444).

![PFI importance (drop in R squared) with 95% intervals from 10 shuffles, linear fit left and boosted fit right. Stocks and demand are close enough that the ranking of the top two depends on which fit you ask.](../images/ch67_pfi_intervals.png)

## Seeds and repeats

If the interval covers the shuffle noise, a different seed should land inside it most of the time. Rerun the boosted PFI with 6 other seeds:

```python
rows = []
for seed in range(1, 7):
    ci = gbm_fit.sensitivity(test, method="pfi", random_state=seed).confidence_intervals()
    ci = ci.set_index("feature")
    rows.append({"seed": seed, "stocks": ci.loc["stocks", "importance"],
                 "lower": ci.loc["stocks", "ci_lower"], "upper": ci.loc["stocks", "ci_upper"],
                 "demand": ci.loc["demand", "importance"], "first": ci["rank"].idxmin()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
 seed  stocks  lower  upper  demand  first
    1   0.518  0.481  0.554   0.410 stocks
    2   0.512  0.469  0.556   0.392 stocks
    3   0.510  0.462  0.557   0.388 stocks
    4   0.431  0.365  0.498   0.374 stocks
    5   0.455  0.419  0.492   0.392 stocks
    6   0.501  0.446  0.555   0.413 stocks
```

Stocks leads in all 7 runs (these 6 plus seed 42). That's a better answer to the analyst's question than any one interval.

But look at the stocks estimates. They run from 0.431 (seed 4) to 0.518 (seed 1). Every one sits inside the seed-42 interval of 0.407 to 0.582, which is wide for that reason, yet seed 4's own interval (0.365 to 0.498) misses seed 1's estimate, and seed 1's (0.481 to 0.554) misses seed 4's.

Now run 30 repeats with seed 1:

```python
pfi_30 = gbm_fit.sensitivity(test, method="pfi", n_repeats=30, random_state=1)
print(pfi_30.confidence_intervals()[cols].round(3).to_string(index=False))
```

```text
feature  importance  importance_std  ci_lower  ci_upper  rank
 stocks       0.508           0.054     0.488     0.528     1
 demand       0.396           0.061     0.372     0.419     2
   temp       0.154           0.023     0.145     0.163     3
freight       0.017           0.010     0.013     0.021     4
  brent       0.011           0.007     0.008     0.013     5
```

With 30 repeats the stocks and demand intervals separate (0.488 to 0.528 against 0.372 to 0.419). The 30-repeat mean for stocks, 0.508, sits inside the wide 10-repeat interval from seed 42.

Ten shuffles give a rough estimate of the spread, and seeds 1 and 4 show how far a single 10-repeat run can move. Thirty repeats cut the half-width from about 0.09 to about 0.02.

![Boosted-fit stocks importance with 95% intervals for seed 42, seeds 1 to 6 and a 30-repeat run, with the demand estimate beside each. Stocks sits above demand in every run, and the 30-repeat interval is the narrowest.](../images/ch67_seed_repeat_spread.png)

Look at how far the point estimates move from seed to seed, and compare that with the width of the 30-repeat interval.

> **Tip:** Pick `n_repeats` for the decision, then check the order with 3 or 4 seeds. If the top 2 swap between seeds, report them as tied. If they never swap, the interval width matters less than the fact that the order held.

## What the interval leaves out

The repeats reshuffle the same 108 rows through the same fitted model. Nothing in them asks what happens with different weeks, or with a model fitted on different weeks.

Score the boosted fit on each hub's 36 test weeks separately:

```python
for h in ["nwe", "med", "usgc"]:
    s = gbm_fit.sensitivity(test[test["hub"] == h], method="pfi").scores
    print(h, len(test[test["hub"] == h]), dict(zip(s["feature"], s["importance"].round(3))))
```

```text
nwe 36 {'stocks': 0.556, 'demand': 0.45, 'temp': 0.173, 'freight': 0.024, 'brent': 0.011}
med 36 {'demand': 0.519, 'stocks': 0.42, 'temp': 0.173, 'brent': 0.025, 'freight': 0.013}
usgc 36 {'stocks': 0.501, 'demand': 0.49, 'temp': 0.181, 'freight': 0.018, 'brent': 0.013}
```

Same model, same seed. At med, demand comes first. Stocks ranges from 0.420 to 0.556 across hubs, a spread wider than any of the shuffle intervals above.

That's the row-sampling part.

![Grouped bars of boosted-fit PFI importance for each input at nwe, med and usgc, scored on 36 test weeks each. Stocks leads at nwe and usgc; demand leads at med.](../images/ch67_pfi_by_hub.png)

The stocks bars move more across hubs than the shuffle intervals above.

The refit part is the bigger one: `gbm_fit` saw one particular 84 weeks per hub. A model trained on a different stretch of history could split credit between stocks and demand differently. The sections on time windows below refit the workflow to measure that.

## Scoring correlated inputs together

Temp and demand are correlated at -0.97 in `test`. `sensitivity_caveats` says what that does to PFI, and `groups=` is the fix it points at:

```python
from py_sensitivity import sensitivity_caveats

print(sensitivity_caveats("pfi", test, target="crack")[0]["message"])
weather = {"weather": ["temp", "demand"]}
grp_lin = lin_fit.sensitivity(test, method="pfi", groups=weather)
grp_gbm = gbm_fit.sensitivity(test, method="pfi", groups=weather)
gcols = ["feature", "baked_feature", "importance", "ci_lower", "ci_upper", "rank"]
print(grp_lin.confidence_intervals()[gcols].round(3).to_string(index=False))
print(grp_gbm.confidence_intervals()[gcols].round(3).to_string(index=False))
```

```text
Highly correlated features: temp~demand (0.97). permutation importance is split or understated across correlated features, so individual ranks are unreliable.
feature baked_feature  importance  ci_lower  ci_upper  rank
weather   temp,demand       0.777     0.722     0.832     1
 stocks        stocks       0.389     0.339     0.439     2
freight       freight       0.010     0.004     0.017     3
  brent         brent       0.006     0.003     0.010     4
feature baked_feature  importance  ci_lower  ci_upper  rank
weather   temp,demand       0.856     0.782     0.929     1
 stocks        stocks       0.494     0.407     0.582     2
freight       freight       0.021     0.012     0.030     3
  brent         brent       0.015     0.008     0.022     4
```

The group's members are shuffled with the same row order, so each week keeps its own pair of temp and demand values, and the pair is reported as one row. `baked_feature` lists the columns that moved together.

Now the stocks question has a clean answer on both fits: weather comes first by a wide margin. The ungrouped ranking was asking the model to split credit between 2 columns that carry the same information.

The weather score is bigger than the sum of its parts. On the linear fit, demand plus temp gave 0.432 + 0.091 = 0.523; together they give 0.777. The coefficients show why:

```python
coef = lin_fit.extract_outputs()[1].set_index("variable")["coefficient"]
part_demand = coef["demand"] * test["demand"]
part_temp = coef["temp"] * test["temp"]
print(round(part_demand.var(), 3), round(part_temp.var(), 3),
      round((part_demand + part_temp).var(), 3), round(2 * part_demand.cov(part_temp), 3))
```

```text
3.319 0.605 6.66 2.736
```

Demand's slope is positive and temp's is negative, and the 2 columns are negatively correlated. So their contributions to the prediction rise and fall together. The variance of the sum (6.66) is the 2 variances (3.319 and 0.605) plus a covariance term of 2.736.

Shuffle one column alone and the other still carries most of the shared signal. Shuffle both and the whole 6.66 goes. For a linear fit the R squared drop from shuffling a contribution `c` is roughly `2 Var(c) / Var(y)`, plus a term for how `c` lines up with the test residuals; the covariance lives inside `Var(c)` once you group.

![Linear-fit PFI importance: a stacked bar for demand alone plus temp alone (0.523) next to the weather group score (0.777) with its 95% interval.](../images/ch67_weather_group.png)

The group bar is taller than the stack because the two contributions move together.

> **Note:** Grouping leaves the stocks row alone: 0.389 on the linear fit with and without the group, at the same `random_state=42`. Each reported row draws its shuffles from its own random stream, keyed by the row's name, so adding, removing or grouping other rows doesn't change it. Compare grouped and ungrouped runs by their intervals all the same; a different `random_state` still moves the second decimal.

## Importance across time windows

To capture refit variation, fit the workflow on one stretch of history, score importance on the weeks right after it, then move forward and repeat. `importance_over_resamples` does exactly that. It needs a workflow and a set of splits.

`time_series_cv` on the pooled panel refuses: the rows run hub by hub, so `week` isn't in ascending order.

Sorting wouldn't help either, since every date would then hold 3 hubs' rows. Use one hub. The nwe series has 120 weeks:

```python
from py_rsample import time_series_cv
from py_sensitivity import importance_over_resamples

nwe = gasoil[gasoil["hub"] == "nwe"].drop(columns="hub").reset_index(drop=True)
folds = time_series_cv(nwe, date_column="week", initial=60, assess=12, slice_limit=5)
for split in folds:
    fit_rows, held = split.analysis(), split.assessment()
    print(len(fit_rows), len(held), held["week"].min().date(), held["week"].max().date())
lin_wf = workflow().add_formula(formula).add_model(linear_reg())
stab_lin = importance_over_resamples(lin_wf, folds, method="pfi")
print(stab_lin)
print(stab_lin.detail.head(5).round(3).to_string(index=False))
```

```text
60 12 2024-02-26 2024-05-13
72 12 2024-05-20 2024-08-05
84 12 2024-08-12 2024-10-28
96 12 2024-11-04 2025-01-20
108 12 2025-01-27 2025-04-14
ImportanceStability(method='pfi', splits=5, variables=5)
split_id window_start window_end variable  importance  rank
Slice001   2024-02-26 2024-05-13   demand       1.159     1
Slice001   2024-02-26 2024-05-13   stocks       0.685     2
Slice001   2024-02-26 2024-05-13     temp       0.104     3
Slice001   2024-02-26 2024-05-13    brent       0.076     4
Slice001   2024-02-26 2024-05-13  freight       0.056     5
```

The fitting window grows by 12 weeks each time (60 up to 108), and each assessment window is the 12 weeks after it. For every split the workflow is fitted on the analysis rows only and PFI is scored on the assessment rows, with `n_repeats=5` by default.

The result is an `ImportanceStability` with 2 frames. `detail` has one row per split and variable: `split_id`, `window_start`, `window_end`, `variable`, `importance` and the within-split `rank`. `summary` rolls that up:

```python
print(stab_lin.summary.round(3).to_string(index=False))
print(stab_lin.detail.pivot(index="split_id", columns="variable", values="rank").to_string())
```

```text
variable  mean    sd    cv  mean_rank  rank_sd
  stocks 0.597 0.239 0.400        1.4    0.548
  demand 0.607 0.350 0.576        2.0    0.707
 freight 0.126 0.196 1.561        3.6    1.673
    temp 0.016 0.092 5.866        3.8    1.095
   brent 0.017 0.045 2.579        4.2    0.447
variable  brent  demand  freight  stocks  temp
split_id
Slice001      4       1        5       2     3
Slice002      4       3        1       2     5
Slice003      4       2        3       1     5
Slice004      4       2        5       1     3
Slice005      5       2        4       1     3
```

The summary is sorted by `mean_rank`, so stocks is listed first even though demand has the slightly higher mean (0.607 against 0.597). The 2 columns answer different questions. Stocks wins 3 of 5 windows and is never worse than second; demand wins one window and drops to third in another.

`sd` and `rank_sd` use the sample standard deviation across splits. `cv` is the spread relative to the size:

$$
\text{cv} = \frac{\text{sd}}{|\text{mean}|}
$$

A cv near 0.4 (stocks) means the importance is about the same in every window. A cv of 5.9 (temp) means its mean of 0.016 is noise around zero.

Freight's `rank_sd` of 1.673 comes from Slice002, where it ranks first, against fifth in two other windows.

That window runs May to August 2024. It's warm, the cold-and-tight premium is off, and stocks barely move: their standard deviation in those 12 weeks is 2.7 days, against 4.5 to 5.3 in the other 4 windows. With little spread to shuffle, shuffling does little, and the minor inputs reach the top of the ranking.

The boosted workflow, refitted on each window:

```python
gbm_wf = (workflow().add_formula(formula)
          .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1)
                     .set_mode("regression")))
stab_gbm = importance_over_resamples(gbm_wf, folds, method="pfi")
print(stab_gbm.summary.round(3).to_string(index=False))
print(stab_gbm.detail.pivot(index="split_id", columns="variable", values="importance")
      .round(3).to_string())
```

```text
variable   mean    sd    cv  mean_rank  rank_sd
  demand  0.456 0.332 0.728        1.6    0.894
  stocks  0.564 0.437 0.774        1.8    0.447
    temp  0.062 0.172 2.777        3.4    0.894
 freight  0.039 0.085 2.151        3.6    1.517
   brent -0.035 0.059 1.709        4.6    0.548
variable  brent  demand  freight  stocks   temp
split_id
Slice001 -0.043   0.620   -0.025   0.400  0.289
Slice002 -0.118  -0.015    0.188   0.186 -0.191
Slice003 -0.050   0.294    0.017   0.291  0.056
Slice004  0.041   0.525   -0.002   1.277  0.045
Slice005 -0.003   0.855    0.019   0.667  0.111
```

The windows tell a sharper story than any single interval. In the winter window (Slice004, November to January) stocks scores 1.277, because the boosted model has learned the cold-and-tight premium. In the summer window (Slice002) demand, brent and temp fall to about zero or below, and stocks drops to 0.186.

Negative importances mean the model scored better with the column shuffled. Brent is negative in 4 of 5 windows: on 12 weeks the boosted fit's use of Brent is fitting noise. Its `cv` (1.709) is computed on the absolute mean, so read it together with the sign of `mean`.

The across-window `sd` of stocks (0.437) is about 4 times the shuffle `importance_std` from the single-fit run (0.116). That ratio is the main lesson of this chapter.

> **Warning:** A `WorkflowFit` is accepted, but only to reach its workflow. `importance_over_resamples` always refits on each analysis window and never scores the stored fit, which saw rows that may sit in an assessment window. Pass a fit with no splits and it refuses.

```python
try:
    importance_over_resamples(lin_fit)
except ValueError as exc:
    print(exc)
same = importance_over_resamples(lin_fit, folds)
print(same.summary["mean"].round(3).tolist() == stab_lin.summary["mean"].round(3).tolist())
```

```text
resamples is required when passing a WorkflowFit; the stored fit is not reused on assessment rows
True
```

![PFI importance over 5 rolling assessment windows, refitting the workflow in each one, linear left and boosted right. The stocks and demand lines cross and re-cross; temp, freight and Brent stay near zero.](../images/ch67_importance_over_windows.png)

![On the boosted fit, shuffle noise within one fit (grey, importance_std) against the standard deviation across the 5 refitted windows (blue). The printed interval captures the grey bar only, so the window spread is several times larger.](../images/ch67_noise_vs_window_spread.png)

## Groups across windows

`groups=` works here too, with the same dict:

```python
stab_grp = importance_over_resamples(lin_wf, folds, method="pfi", groups=weather)
print(stab_grp.summary.round(3).to_string(index=False))
```

```text
variable  mean    sd    cv  mean_rank  rank_sd
 weather 0.867 0.735 0.848        1.6    0.548
  stocks 0.597 0.239 0.400        1.8    0.837
 freight 0.126 0.196 1.561        3.0    1.225
   brent 0.017 0.045 2.579        3.6    0.548
```

Weather has the highest mean and the best mean rank (1.6), first in 2 of 5 windows and second in the other 3. On the linear model, the defensible ranking is weather, then stocks, then 2 small inputs.

## Leave one feature out

PFI keeps the model fixed and breaks one column. LOFO (leave one feature out) refits the workflow without the column and scores the refitted model on the same assessment rows. The importance is the R squared lost by dropping it:

```python
stab_lofo = importance_over_resamples(lin_wf, folds, method="lofo")
print(stab_lofo.summary.round(3).to_string(index=False))
print(stab_lofo.detail.pivot(index="split_id", columns="variable", values="importance")
      .round(3).to_string())
```

```text
variable   mean    sd    cv  mean_rank  rank_sd
  stocks  0.331 0.364 1.098        1.8    1.789
  demand  0.100 0.194 1.935        2.6    1.517
 freight  0.103 0.177 1.726        3.0    1.225
   brent  0.029 0.086 2.931        3.6    1.342
    temp -0.014 0.028 2.031        4.0    0.000
variable  brent  demand  freight  stocks   temp
split_id                                       
Slice001 -0.099   0.136    0.099   0.543 -0.021
Slice002  0.123   0.418    0.383  -0.225 -0.060
Slice003  0.073  -0.082    0.116   0.284  0.002
Slice004  0.062   0.024   -0.089   0.747  0.007
Slice005 -0.011   0.005    0.004   0.309  0.003
```

Temp scores about zero in every window, with a `rank_sd` of 0. Drop it and the refitted model gets the same information from demand, so nothing is lost. LOFO answers "could I do without this column?", and with a near-copy in the formula the answer is yes.

Demand falls a long way too (0.100, against 0.607 for PFI). Most of its signal also comes back through temp when demand is dropped. Score the pair with LOFO and the picture flips:

```python
stab_lofo_grp = importance_over_resamples(lin_wf, folds, method="lofo", groups=weather)
print(stab_lofo_grp.summary.round(3).to_string(index=False))
```

```text
variable  mean    sd    cv  mean_rank  rank_sd
 weather 1.344 0.851 0.633        1.0    0.000
  stocks 0.331 0.364 1.098        2.4    0.894
 freight 0.103 0.177 1.726        3.0    0.707
   brent 0.029 0.086 2.931        3.6    0.548
```

Weather ranks first in every window. A drop of 1.344 in R squared is more than 1 because R squared on 12 assessment weeks can go well below 0 once the model has nothing to explain the season with.

LOFO and PFI disagree on purpose. PFI asks how much the fitted model leans on a column; LOFO asks how much the column adds that the others can't replace. With correlated inputs you want both, or one of them with groups.

Negative LOFO values (stocks in Slice002, -0.225) mean the refit without the column did better on those 12 weeks. With 60 to 108 fitting rows and 12 scoring rows, a refit can win or lose by luck.

![Two heatmaps of linear-fit importance by window and input on the nwe hub. PFI on the left gives demand and stocks high scores in most windows; LOFO on the right gives stocks the only steady high scores, with temp and demand near zero in most windows.](../images/ch67_pfi_vs_lofo_windows.png)

Compare the demand and temp columns across the two panels.

> **Note:** LOFO refits the workflow once per variable (or group) per split, on a formula with that term removed. It removes the term from a formula written as `y ~ a + b + c` and drops the column from the analysis rows before the refit. Budget for k + 2 fits per split on k variables.

## A linear contribution score

`method="shap"` is the cheapest of the 3. It reads the fitted slopes and scores each variable as the mean absolute contribution on the assessment rows, measured from the analysis-window mean:

$$
\text{score}_j = \frac{1}{m} \sum_{i=1}^{m} \left| b_j \left(x_{ij} - \bar{x}_j\right) \right|
$$

For a linear model with no interactions this is the SHAP value of each column, so the name fits. The units are $/bbl of predicted crack, not R squared, so the numbers don't compare with the PFI tables:

```python
stab_shap = importance_over_resamples(lin_wf, folds, method="shap")
print(stab_shap.summary.round(3).to_string(index=False))
```

```text
variable  mean    sd    cv  mean_rank  rank_sd
  demand 2.526 1.109 0.439        1.4    0.548
  stocks 1.646 0.222 0.135        1.6    0.548
   brent 0.595 0.168 0.283        3.8    0.837
 freight 0.576 0.084 0.145        3.8    0.837
    temp 0.444 0.264 0.595        4.4    0.894
```

Stocks has the lowest `cv` here (0.135): its contribution in $/bbl is steady from window to window. Its PFI swings because R squared divides by the crack's variance in each window, which runs from 2.5 in summer to 21.3 in the last window.

Temp gets 0.444 $/bbl on this score even though PFI and LOFO put it near zero. The slope on temp is small but not zero, and temp moves a lot, so its contribution is real inside the fitted equation. It just isn't needed once demand is there.

![Horizontal bars of the mean absolute linear contribution in $/bbl for each input across 5 windows, with one standard deviation as whiskers. Demand is 2.53 and stocks 1.65; temp is 0.44.](../images/ch67_shap_contributions.png)

Demand has the widest whisker, and stocks has the narrowest of the top two.

> **Note:** `method="shap"` works on linear workflows only. On a `boost_tree` workflow it raises `SensitivityError`, because the coefficient table from `extract_outputs()` holds gain importances there, and a gain is no slope. For trees, use `pfi` or `lofo`.

## Choosing the metric

`metric=None` scores R squared. With `method="pfi"` the name can be any sklearn scorer name, such as `"neg_root_mean_squared_error"`, or one of the short names `"r_squared"`, `"mse"` and `"rmse"`, which map onto them. Those scores are all higher-is-better, and the importance is the drop in the score:

```python
stab_rmse = importance_over_resamples(lin_wf, folds, method="pfi",
                                      metric="neg_root_mean_squared_error")
print(stab_rmse.summary[["variable", "mean", "mean_rank"]].round(3).to_string(index=False))
stab_short = importance_over_resamples(lin_wf, folds, method="pfi", metric="rmse")
print(stab_short.summary["mean"].equals(stab_rmse.summary["mean"]))
```

```text
variable  mean  mean_rank
  stocks 1.126        1.6
  demand 1.101        1.8
 freight 0.116        3.6
    temp 0.105        3.8
   brent 0.021        4.2
True
```

On the RMSE scale the numbers read in $/bbl: shuffling stocks adds 1.13 $/bbl to the error on average. The order matches the R squared run. Both scores fall as the squared error rises, and with the same `random_state` each window gets the same shuffles, so within a window the ranks can't differ.

The short name `"rmse"` gives the same table, and it works for `lofo` too, so either spelling is safe on both methods.

## Splits built for you and the plot

`build_importance_resamples(data, max_splits=5)` picks the splits for you. With a datetime column it builds `time_series_cv` windows; without one it falls back to v-fold:

```python
from py_sensitivity import build_importance_resamples, plot_importance_stability

auto = build_importance_resamples(nwe, max_splits=4)
print(type(auto).__name__, len(auto))
for split in auto:
    held = split.assessment()
    print(len(split.analysis()), len(held), held["week"].min().date(), held["week"].max().date())
stab_auto = importance_over_resamples(gbm_wf, auto)
print(stab_auto.summary.round(3).to_string(index=False))
print(stab_auto.detail.pivot(index="split_id", columns="variable", values="rank").to_string())
fig = plot_importance_stability(stab_auto)
print(type(fig).__name__, len(fig.data), fig.layout.title.text)
```

```text
TimeSeriesCV 4
40 20 2023-10-09 2024-02-19
60 20 2024-02-26 2024-07-08
80 20 2024-07-15 2024-11-25
100 20 2024-12-02 2025-04-14
variable   mean    sd    cv  mean_rank  rank_sd
  stocks  0.619 0.363 0.586       1.50    0.577
  demand  0.548 0.382 0.697       2.00    1.414
    temp  0.233 0.184 0.790       2.75    0.500
 freight  0.023 0.035 1.531       4.00    0.816
   brent -0.021 0.035 1.715       4.75    0.500
variable  brent  demand  freight  stocks  temp
split_id
Slice001      5       4        3       1     2
Slice002      5       1        4       2     3
Slice003      5       1        4       2     3
Slice004      4       2        5       1     3
Figure 5 Importance stability across resamples
```

For 120 rows and 4 splits it chose 20-week assessment windows after a 40-week start. Longer windows give each importance more rows to score on.

Against the 12-week run, the `cv` for stocks drops from 0.774 to 0.586, for temp from 2.777 to 0.790 and for demand from 0.728 to 0.697. The windows and the fitting lengths both changed, so this is a different experiment, and one bad window can outweigh the extra rows.

Stocks still leads on mean rank. Demand's `rank_sd` of 1.414 comes from the first window (October 2023 to February 2024), where it ranks fourth.

That model had only 40 weeks to learn from, so one window can push down an input that matters everywhere else.

The figure is a plotly box plot with one box per variable and every split drawn as a point (5 traces here). Build it, then call `fig.show()` in a notebook.

> **Coming from R?** The `vip` package's `vi_permute()` repeats the shuffle with `nsim`, which matches `n_repeats` here. Refitting across rsample splits and summarising the spread is something you'd write by hand in R; `importance_over_resamples` is that loop.

## One random stream per target

The seed experiments above change `random_state`. A different worry is changing the list of variables. If PFI drew every shuffle from one random stream, adding a variable, dropping one or reordering the list would change which permutations the others got, and their importances would move for no reason.

PFI avoids that. Internally `_TargetRngs(random_state).for_target(name)` builds a separate NumPy generator for each reported target, from a `SeedSequence` child keyed by a hash of the target's name. A target's shuffles depend only on `random_state` and its own name. That holds when you add, remove or reorder `variables=`, or regroup with `groups=`.

Check it on real data: the monthly NW Europe Brent cracking margin from `_md/__data/refinery_margins.csv`, a boosted fit on 2006-2018 and PFI on the 36 held-out months of 2019-2021.

```python
import warnings
import pandas as pd
from py_parsnip import boost_tree
from py_workflows import workflow
warnings.filterwarnings("ignore", category=UserWarning)

margins = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
nwe = margins[margins["country"] == "Germany"].sort_values("date").reset_index(drop=True)
train, test = nwe[nwe["date"] < "2019-01-01"], nwe[nwe["date"] >= "2019-01-01"]
formula = ("brent_cracking_nw_europe ~ brent + dubai + wti + dubai_cracking_singapore"
           " + x50_50_hls_lls_cracking_usgc")
gbm = (workflow().add_formula(formula)
       .add_model(boost_tree(trees=200, tree_depth=3, learn_rate=0.05, seed=1).set_mode("regression"))
       .fit(train))

def imp(**kw):
    r = gbm.sensitivity(test, method="pfi", random_state=7, **kw)
    return r.scores.set_index("feature")["importance"]

tab = pd.DataFrame({
    "all five": imp(),
    "two": imp(variables=["wti", "dubai_cracking_singapore"]),
    "reordered": imp(variables=["dubai_cracking_singapore", "wti", "brent"]),
    "grouped": imp(groups={"crudes": ["brent", "dubai"], "wti": ["wti"],
                           "dubai_cracking_singapore": ["dubai_cracking_singapore"]}),
})
print(tab.round(4).to_string())
```

```text
                              all five     two  reordered  grouped
feature                                                           
brent                           0.1348     NaN     0.1348      NaN
crudes                             NaN     NaN        NaN   0.4149
dubai                           0.1257     NaN        NaN      NaN
dubai_cracking_singapore        0.2033  0.2033     0.2033   0.2033
wti                            -0.1057 -0.1057    -0.1057  -0.1057
x50_50_hls_lls_cracking_usgc   -0.0373     NaN        NaN  -0.0373
```

Each feature keeps its value in every column where it appears: `wti` is -0.1057 and the Singapore margin 0.2033 whether five, two or three variables were asked for, in any order, and with or without a group. The `crudes` group is a new target with its own stream. Shuffling Brent and Dubai together costs 0.4149, more than their separate scores added up (0.2605), because the model can no longer lean on one when the other is broken.

A negative importance means that shuffling the column made the fit slightly *better* on 2019-2021. Out of sample, WTI and the USGC margin were not helping this model. Use the interval from `confidence_intervals()` before reading more into it.

The keying itself can be seen on the helper. It is private (`py_sensitivity.engines.pfi._TargetRngs`), so don't build on it; this only shows the property:

```python
from py_sensitivity.engines.pfi import _TargetRngs

a, b = _TargetRngs(7), _TargetRngs(7)
first = a.for_target("wti").permutation(6)
b.for_target("brent").permutation(6)      # another target drawn first
print(first, b.for_target("wti").permutation(6), _TargetRngs(8).for_target("wti").permutation(6))
```

```text
[1 4 3 5 0 2] [1 4 3 5 0 2] [1 5 2 3 4 0]
```

The `wti` permutation is the same after another target was drawn first, and changes only when `random_state` does.

## Summary

- `confidence_intervals()` is a t-interval over the shuffle repeats: importance plus or minus t times `importance_std / sqrt(n_repeats - 1)`, because `importance_std` divides by `n`. It covers shuffle noise on the rows you passed, nothing else.
- At 10 repeats the boosted stocks interval (0.407 to 0.582) is wide, and 6 other seeds put stocks anywhere from 0.431 to 0.518; the 30-repeat mean (0.508) sits inside it. Use more repeats and check the order with several seeds.
- Scoring the same model on each hub's 36 weeks moves stocks from 0.420 to 0.556 and flips the top 2 at med. That row-to-row spread is bigger than any shuffle interval.
- `groups={"weather": ["temp", "demand"]}` shuffles correlated columns together. Weather scores 0.777 on the linear fit, more than its parts (0.523), because the 2 contributions move together.
- `importance_over_resamples` refits on each analysis window and scores the next window. On nwe the boosted stocks importance ranges from 0.186 in summer to 1.277 in winter; the across-window sd (0.437) is about 4 times the shuffle sd.
- `pfi` asks how much the fitted model leans on a column, `lofo` asks what the column adds that the rest can't, and `shap` reports the linear contribution in $/bbl (linear workflows only).
- Read `mean_rank` and `rank_sd` for the order, `cv` for steadiness, and the sign of `mean` before trusting a `cv`.

Chapter 141 (Comparing sensitivity across models, workflow sets and groups) takes the 2 fits, 2 formulas and 3 hubs and compares them side by side. Chapter 18 (Resampling for Evaluating Performance) and Chapter 19 (Comparing Models with Resampling) cover the splits used here. Chapter 136 (Effect curves: partial dependence, ICE and ALE) shows what the temp and demand correlation does to effect curves.

## Exercises

1. Run the boosted PFI with `n_repeats` of 10, 30 and 100 and seeds 1 to 5. At what repeat count do the stocks and demand intervals stop overlapping in every seed?
2. Rebuild the stocks interval from block 2 using a standard deviation with `n - 1` in the denominator. How much wider is it?
3. Score `lin_fit` on each hub's test rows with `groups=weather`. Does weather rank first at every hub?
4. Run `importance_over_resamples` on the med hub with the same `time_series_cv` settings. Is the winter spike in stocks importance there too?
5. Run `method="lofo"` on the boosted workflow with and without `groups=weather`. Compare its temp row with the linear LOFO result and explain any difference.
6. Change `assess` to 24 and `slice_limit` to 3. How do `cv` and `rank_sd` change for the top 3 inputs, and what did you give up to get there?
