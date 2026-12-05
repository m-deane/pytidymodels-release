# Chapter 138: Screening every input with Morris elementary effects

Chapter 137 (Shocks, tornadoes and elasticities) moved one input at a time, a little way, from where the data already sat. That's a good answer to "what does a 10% stock draw do?". It's a weak answer to "which of my inputs matter at all, anywhere in their range?".

The Morris method answers the second question cheaply. It walks each input across its whole range in big steps, a handful of times, from random starting points, and records how far the prediction jumps on each step.

If you act on the result, read it as a sorting tool. Inputs with a big average jump earn a closer look with the curves of Chapter 136 (Effect curves: partial dependence, ICE and ALE).

Inputs with a tiny one can usually be parked. Inputs whose jumps vary a lot from step to step are bent, or tangled up with another input.

If you build the model, the chapter runs `method="morris"` on a linear and a boosted fit, derives what `mu_star` means in $/bbl, shows how `n_trajectories`, `morris_levels` and `random_state` change the ranking, and maps the corners of the input box that Morris scores even though no week in the data ever looked like them.

## Learning Objectives

- Run `method="morris"` and read the `mu`, `mu_star` and `sigma` columns of `scores`
- Explain trajectories, levels and the r(k + 1) evaluation count, and read `n_samples_evaluated` in `metadata`
- Show that `mu_star` on a linear fit equals the absolute slope times the input's range, and that `sigma` is exactly 0 there
- Read `sigma` on a boosted fit as a sign of curvature or interaction, and draw the screen with `morris_ee_scatter`
- Change `n_trajectories`, `morris_levels` and `random_state` and judge when a ranking has settled
- Say where the bounds come from (the min and max of `data`) and count the empty corners Morris scores anyway

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl). Temp and demand move almost in lockstep (r = -0.974).

The generator adds a premium when stocks are tight and the weather is cold at the same time. Temp has no term of its own; it reaches the crack only through that premium.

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

Every Morris run below is read on the 108 held-out rows in `test` and passes `perturb="baked"`. Morris defaults to `"raw"`, and on a plain formula workflow the library runs that as `"baked"`; Chapter 134 (Sensitivity analysis: how a fitted model responds to its inputs) explains the switch.

## Elementary effects in plain terms

Picture a box. Each side is one input, stretched from the smallest to the largest value in `data`. With 5 inputs it's a 5-dimensional box, and every point inside it is one possible week.

Morris lays a coarse grid over the box. With `morris_levels=4`, each input can only sit at 4 places: its minimum, a third of the way up, two thirds of the way up, and its maximum.

A **trajectory** starts at a random grid point and then moves one input at a time, each by the same big jump, until every input has moved once. With k inputs that's k + 1 points and k jumps. The prediction change on each jump, divided by the jump size, is one **elementary effect** for the input that moved.

Repeat that for r trajectories and every input collects r elementary effects. The model is called r(k + 1) times. With the defaults, 10 trajectories and 5 inputs, that's 60 predictions.

The maths, on the unit box where each input runs from 0 to 1 and the grid has p levels:

$$
EE_i(x) = \frac{f(x + \Delta e_i) - f(x)}{\Delta}, \qquad \Delta = \frac{p}{2(p - 1)}
$$

With p = 4, the jump is 2/3 of the range. The 3 summaries (Morris 1991; Campolongo, Cariboni and Saltelli 2007) are:

$$
\mu_i = \frac{1}{r}\sum_{t=1}^{r} EE_i^{(t)}, \qquad
\mu_i^* = \frac{1}{r}\sum_{t=1}^{r} \left|EE_i^{(t)}\right|, \qquad
\sigma_i = \operatorname{sd}\left(EE_i^{(1)}, \dots, EE_i^{(r)}\right)
$$

`mu` keeps the sign, so an input that pushes up in some places and down in others can average out near zero. `mu_star` takes absolute values first, so that can't happen; it's the importance score. `sigma` measures how much the effects disagree with each other.

> **Note:** In `py_sensitivity` each grid point sets the chosen inputs to one value on every row of `data`, and the score for that point is the mean prediction over those rows. The rows supply the bounds and the values of any input you didn't ask Morris to move. The engine wraps SALib's Morris sampler and analyser, so SALib must be installed (the `[sensitivity]` extra); without it the call raises `SensitivityError`.

## Running Morris on the linear fit

Start with the model whose answer you can predict by hand:

```python
pd.set_option("display.width", 120)
cols = ["feature", "mu", "mu_star", "sigma", "importance", "importance_std", "rank"]
m_lin = lin_fit.sensitivity(test, method="morris", perturb="baked")
print(m_lin)
print(m_lin.scores[cols].round(3).to_string(index=False))
print({k: v for k, v in m_lin.metadata.items() if k != "duration_ms"})
```

```text
SensitivityResult(method='morris', perturb='baked', features=5, curve_rows=0)
feature     mu  mu_star  sigma  importance  importance_std  rank
 stocks -8.597    8.597    0.0       8.597             0.0     1
 demand  8.011    8.011    0.0       8.011             0.0     2
   temp -2.964    2.964    0.0       2.964             0.0     3
freight  1.444    1.444    0.0       1.444             0.0     4
  brent  0.850    0.850    0.0       0.850             0.0     5
{'n_trajectories': 10, 'morris_levels': 4, 'n_samples_evaluated': 60, 'sample_size': None, 'bounds': {'temp': (-0.7531828240154406, 17.91031113033348), 'demand': (276.3939743308031, 677.8320936390315), 'stocks': (23.187251916476143, 44.860728409604164), 'freight': (18.02738741349117, 41.80687211041937), 'brent': (72.37705659647654, 87.23457893834906)}, 'unsupported_share': 0.7666666666666667, 'caveats': [{'code': 'morris_off_support', 'share': 0.7666666666666667, 'message': '77% of the 60 design points have no observed row nearby: Morris samples each input over its range independently, so it scores input combinations that never occur in the data. Pass bounds= with inner quantiles to stay closer to the data.'}], 'excluded_features': [], 'exclude_deterministic': True, 'target': 'crack'}
```

`importance` is a copy of `mu_star`, and `importance_std` is a copy of `sigma`. `rank` and `importance_category` follow from `importance` as they do for every method. There are no `curves`; Morris gives one row per input and nothing else.

Stocks ranks first, ahead of demand. That's the reverse of the permutation ranking in Chapter 134, where demand came first on the linear fit. The 2 methods ask different questions, and the next block shows exactly what Morris asked.

Every `sigma` is 0. A straight line has the same slope everywhere, so every jump of the same size gives the same elementary effect, whatever the other inputs are doing.

And `mu` equals `mu_star` up to sign for the same reason: every effect for an input has the same sign.

## What mu star measures in $/bbl

On a linear fit the effect of a jump is the slope times the jump in raw units. Divide by the jump on the unit scale and the jump size cancels. What's left is the slope times the whole range of the input:

$$
EE_i = \frac{b_i \cdot \Delta \cdot (\max_i - \min_i)}{\Delta} = b_i (\max_i - \min_i)
$$

Check it against the fitted coefficients and the ranges in `test`:

```python
coefs = lin_fit.extract_outputs()[1].set_index("variable")["coefficient"]
box = test[["temp", "demand", "stocks", "freight", "brent"]].agg(["min", "max"]).T
box["range"] = box["max"] - box["min"]
box["slope"] = coefs.reindex(box.index)
box["slope_x_range"] = box["slope"] * box["range"]
box["mu"] = m_lin.scores.set_index("feature")["mu"].reindex(box.index)
print(box.round(3))
```

```text
             min      max    range  slope  slope_x_range     mu
temp      -0.753   17.910   18.663 -0.159         -2.964 -2.964
demand   276.394  677.832  401.438  0.020          8.011  8.011
stocks    23.187   44.861   21.673 -0.397         -8.597 -8.597
freight   18.027   41.807   23.779  0.061          1.444  1.444
brent     72.377   87.235   14.858  0.057          0.850  0.850
```

The last 2 columns match. So `mu_star` reads as "how far the crack moves, in $/bbl, if this input travels from the lowest to the highest value in the data with everything else held still".

That explains the ranking. Stocks wins because its slope times its range is the bigger number.

0.397 $/bbl per day of cover, over 21.7 days, is 8.6 $/bbl. Demand's 0.020 per kb/d over 401 kb/d is 8.0.

It also explains a trap. `mu_star` depends on the range in `data`. Widen the test window to include a record stock build and the same model scores stocks higher. Read the number with the box beside it.

## mu, mu star and sigma on the boosted fit

Now the model that has learned the cold-and-tight premium:

```python
m_gbm = gbm_fit.sensitivity(test, method="morris", perturb="baked")
print(m_gbm.scores[cols].round(3).to_string(index=False))
```

```text
feature     mu  mu_star  sigma  importance  importance_std  rank
 demand  7.485    7.485  3.284       7.485           3.284     1
 stocks -4.838    4.838  2.831       4.838           2.831     2
   temp -4.377    4.377  1.681       4.377           1.681     3
freight  2.098    2.098  1.009       2.098           1.009     4
  brent  0.714    0.717  0.859       0.717           0.859     5
```

Three things changed.

First, every `sigma` is positive. The boosted fit is a sum of trees, so the jump in the crack depends on where the jump starts. Demand's effects average 7.5 $/bbl with a spread of 3.3.

Second, demand now leads stocks. Hold that thought for the section on trajectories; this ranking turns out to be fragile.

Third, look at brent: `mu` 0.714 against `mu_star` 0.717. At least one of its 10 effects had the opposite sign to the rest.

The boosted fit learned a slightly wiggly Brent response from 252 training rows. With `mu_star` under 1 $/bbl across the whole Brent range, it's noise worth knowing about and not worth chasing.

Sigma can't tell you *why* the effects disagree. A curved response (the stocks effect is bigger at the tight end) and an interaction (the stocks effect is bigger in cold weeks) both raise it. On this data both are present: the generator's premium is curved in stocks and only switches on below 12 deg C.

That's why `sigma` is a pointer. The 2-D tools in Chapter 139 (Finding interactions: 2-D PDP, 2-D ALE and the H-statistic) and the ICE curves in Chapter 136 tell the 2 causes apart.

## Drawing the screen

The standard Morris picture puts `mu_star` on the x-axis and `sigma` on the y-axis. `morris_ee_scatter` draws it, and `result.plot()` picks it for a Morris result:

```python
from py_sensitivity import morris_ee_scatter

fig = morris_ee_scatter(m_gbm)
print(type(fig).__name__, len(fig.data), fig.layout.title.text)
print(fig.layout.xaxis.title.text, "|", fig.layout.yaxis.title.text)
print(fig.data[1].name, len(m_gbm.plot().data))
```

```text
Figure 2 Morris elementary effects
mu* (importance) | sigma (nonlinearity / interaction)
sigma = mu* 2
```

2 traces: the 5 labelled points, and a dashed reference line where `sigma` equals `mu_star`. The function takes `title=` and `height=` (default 500) and nothing else.

Read the picture by region:

| Where the point sits | What it says | What to do next |
|---|---|---|
| Near the origin | Small effect everywhere | Park it |
| Far right, near the x-axis | Big, steady effect | A slope or a shock (Chapter 137) is enough |
| Far right and high | Big effect that changes with position | Draw ICE or ALE curves (Chapter 136) |
| Above the dashed line | Effects disagree more than they average | Check for interactions (Chapter 139) |

On the boosted fit demand, stocks and temp sit far right and well off the axis; freight sits low; brent sits near the origin, just above the line. Brent is above the line only because its `mu_star` is so small; a spread of 0.86 $/bbl on a 0.72 mean is noise around zero.

> **Tip:** On the linear fit every point sits on the x-axis, because every `sigma` is 0. If a fit you believe is linear shows points off the axis, something in the workflow (a spline, a tree, a recipe step) is bending it.

![Morris mu* (mean absolute elementary effect) against sigma (spread of effects) for each input, linear fit left and boosted fit right, with the sigma = mu* line dashed. On the linear fit every sigma is zero; on the boosted fit stocks and demand sit well off the axis, which signals nonlinearity or interaction.](../images/ch65_morris_scatter.png)

## Trajectories, levels and the evaluation count

10 trajectories is the library's default (`n_trajectories=10`; SALib itself has no default for it), and it's small. The ranking of the top 2 on the boosted fit moves with the seed. Run 5 seeds at 10 trajectories and again at 40:

```python
for n_traj in [10, 40]:
    runs = {}
    for seed in [1, 2, 3, 4, 5]:
        res = gbm_fit.sensitivity(test, method="morris", perturb="baked",
                                  n_trajectories=n_traj, random_state=seed)
        runs[seed] = res.scores.set_index("feature")["mu_star"]
    table = pd.DataFrame(runs).round(2)
    print(n_traj, "trajectories,", res.metadata["n_samples_evaluated"], "evaluations")
    print(table.to_string())
    print("leader:", table.idxmax().tolist())
```

```text
10 trajectories, 60 evaluations
            1     2     3     4     5
feature                              
brent    1.21  0.80  0.33  0.75  0.71
demand   6.59  6.81  7.70  7.42  7.91
freight  2.08  2.60  3.04  2.69  2.17
stocks   7.51  6.96  8.18  6.84  7.01
temp     4.06  3.54  3.52  5.43  4.21
leader: ['stocks', 'stocks', 'stocks', 'demand', 'demand']
40 trajectories, 240 evaluations
            1     2     3     4     5
feature                              
brent    0.83  0.86  0.67  0.81  0.87
demand   7.82  8.36  8.37  7.23  7.41
freight  2.56  2.65  2.78  2.72  2.36
stocks   7.82  6.65  6.85  6.86  6.98
temp     3.93  4.04  4.29  4.62  4.48
leader: ['demand', 'demand', 'demand', 'demand', 'demand']
```

The table rows come out in alphabetical order; read across a row to see one input's 5 seeds.

At 10 trajectories stocks leads in 3 seeds and demand in 2. The default seed (`random_state=42`) gave stocks only 4.84, below every one of these 5 runs; it was a low draw, and it's the run that put demand first in the previous section.

At 40 trajectories demand leads in all 5 seeds, though seed 1 is a tie at 7.82. Stocks settles between 6.65 and 7.82 instead of 6.84 to 8.18. Temp, freight and brent hold 3rd, 4th and 5th in all 10 runs.

So 60 evaluations were enough to sort the inputs into 3 groups (stocks and demand, then temp, then freight and brent) and too few to order the top pair. Trust the gaps between groups first. Order inside a group only after the seeds agree.

`morris_levels` changes the grid, and the evaluation count stays r(k + 1):

```python
for levels in [2, 4, 6, 8]:
    res = gbm_fit.sensitivity(test, method="morris", perturb="baked",
                              morris_levels=levels)
    s = res.scores.set_index("feature")
    print(levels, res.metadata["n_samples_evaluated"],
          s["mu_star"].round(2).to_dict())
```

```text
2 60 {'demand': 7.92, 'stocks': 6.79, 'temp': 3.97, 'freight': 2.71, 'brent': 1.29}
4 60 {'demand': 7.49, 'stocks': 4.84, 'temp': 4.38, 'freight': 2.1, 'brent': 0.72}
6 60 {'demand': 6.68, 'stocks': 6.12, 'temp': 4.18, 'freight': 1.94, 'brent': 0.61}
8 60 {'demand': 7.84, 'stocks': 5.01, 'temp': 4.45, 'freight': 1.29, 'brent': 0.73}
```

Each line is one input. Stocks and demand move most as the grid changes.

![Line chart of Morris mu star in $/bbl against morris_levels of 2, 4, 6 and 8 on the boosted fit: demand runs 6.7 to 7.9, stocks 4.8 to 6.8, temp about 4 to 4.5, freight falls from 2.7 to 1.3 and brent stays near 1.](../images/ch65_morris_levels.png)

More levels put starting points closer together and let jumps begin nearer the middle of the range, which matters when the response bends. Fewer levels push every point to the edges of the box. Keep `morris_levels` even.

An odd value runs, but SALib prints `UserWarning: num_levels should be an even number, sample may be biased` to stderr. The library passes the value through without its own check.

Morris can also screen a subset. Name the inputs in `variables` and only those move; the others keep their observed values row by row, so the row mix starts to matter:

```python
pair = gbm_fit.sensitivity(test, method="morris", perturb="baked",
                           variables=["stocks", "temp"])
print(pair.scores[["feature", "mu", "mu_star", "sigma", "n_samples_used"]].round(3)
      .to_string(index=False))
print(pair.metadata["n_samples_evaluated"])
```

```text
feature     mu  mu_star  sigma  n_samples_used
 stocks -6.924    6.924  2.624              30
   temp -3.526    3.526  1.464              30
30
```

2 inputs, 10 trajectories: 10 times 3 is 30 evaluations.

Stocks scores 6.92 here against 4.84 in the 5-input run. Part of that gap is a different sample, since a 2-input design draws its own points. The rest is that demand now keeps its real values in every row instead of being set to one grid level, so each stocks jump is averaged over the observed mix of demand.

> **Note:** `confidence_intervals()` returns empty bounds (`NaN`) on a Morris result. `sigma` is the spread of the elementary effects, not the noise of a repeated draw, so there's no t-interval to build from it. For an uncertainty band on a Morris ranking, rerun with several seeds, as above: the 5 seeds put boosted stocks between 6.84 and 8.18.

![mu* for each input over 5 random seeds (dots) and their mean (bar), at 10 trajectories (left) and 40 trajectories (right) on the boosted fit. The scatter of the top two inputs narrows at 40 trajectories, and the order of the bottom three never changes.](../images/ch65_morris_seed_stability.png)

## What the hypercube includes

Morris bounds every input by the min and max of the column in `data`, each on its own. Every grid point inside that box is fair game, including combinations that never occurred together.

On this data that matters, because temp and demand move as a pair. A week can be hot or busy, rarely both. Rebuild the exact sample the default run used (same problem, same seed) and count how many of its 60 points have any training week nearby:

```python
from SALib.sample import morris as morris_sample

names = ["temp", "demand", "stocks", "freight", "brent"]
problem = {"num_vars": 5, "names": names,
           "bounds": [[float(test[c].min()), float(test[c].max())] for c in names]}
pts = pd.DataFrame(morris_sample.sample(problem, N=10, num_levels=4, seed=42),
                   columns=names)
pts["near"] = [int((((train["temp"] - p.temp).abs() <= 3)
                    & ((train["demand"] - p.demand).abs() <= 50)).sum())
               for p in pts.itertuples()]
print(len(pts), int((pts["near"] == 0).sum()))
cells = (pts.assign(temp=pts["temp"].round(1), demand=pts["demand"].round(1))
         .groupby(["temp", "demand"])
         .agg(points=("near", "size"), train_weeks_nearby=("near", "first"))
         .reset_index())
print(cells.to_string(index=False))
```

```text
60 28
 temp  demand  points  train_weeks_nearby
 -0.8   276.4       8                   0
 -0.8   410.2       2                   0
 -0.8   544.0       3                   4
 -0.8   677.8       4                   1
  5.5   276.4       2                   0
  5.5   410.2       3                   0
  5.5   544.0       3                  57
  5.5   677.8       2                   2
 11.7   276.4       4                   0
 11.7   410.2       6                  40
 11.7   544.0       3                   5
 11.7   677.8       6                   0
 17.9   276.4       5                  47
 17.9   410.2       6                  14
 17.9   544.0       2                   0
 17.9   677.8       1                   0
```

Orange rings are design cells with no training week nearby, and bigger rings hold more of the 60 points. The training weeks (grey) follow the diagonal and the orange rings sit off it.

![Scatter of training weeks as grey dots on demand in kb/d against air temperature in deg C, falling from top left to bottom right, with the 16 Morris design cells drawn as rings: blue where training weeks are nearby and orange where none are. The orange cells fill the corners; 28 of the 60 points have none nearby.](../images/ch65_morris_design_coverage.png)

"Nearby" here means a training week within 3 deg C and 50 kb/d. 28 of the 60 points the model was scored on have none. The empty cells are the corners: freezing weeks with low demand (8 points at -0.8 deg C and 276 kb/d alone) and hot weeks with peak demand.

The training data agree. Count the hot, busy weeks directly:

```python
hot_busy = (train["demand"] > 590) & (train["temp"] > 12)
print(int((train["demand"] > 590).sum()), int((train["temp"] > 12).sum()),
      int(hot_busy.sum()))
```

```text
25 120 0
```

25 training weeks had demand above 590 kb/d, 120 were warmer than 12 deg C, and 0 were both. A tree model asked about such a week returns whatever its last split on each side says, and that number goes straight into an elementary effect.

So part of the boosted fit's `mu_star` for demand and temp is measured in places the model never saw. `sensitivity_caveats` knows Morris belongs to the correlation-sensitive group:

```python
from py_sensitivity import sensitivity_caveats

for c in sensitivity_caveats("morris", test, target="crack"):
    print(c["code"], c["pairs"][0][:2], round(c["pairs"][0][2], 3))
    print(c["message"])
```

```text
correlated_features ['temp', 'demand'] 0.965
Highly correlated features: temp~demand (0.97). Morris moves each input over its own min to max range independently, so it scores combinations of these inputs that never occur in the data.
```

The flag is right, and you should run it before trusting any Morris table. It names the pair and says what goes wrong for Morris: the box includes combinations that never occur.

The Morris result carries its own count of those corners. `metadata["unsupported_share"]` is the share of design points with no observed row nearby (nearest-row distance in standard deviations, judged against how far apart the observed rows themselves are), and `metadata["caveats"]` states it. `bounds=` replaces the min and max for the inputs you name, so you can pull the box in to inner quantiles:

```python
print(round(m_gbm.metadata["unsupported_share"], 3))
print(m_gbm.metadata["caveats"][0]["message"])
inner = {c: (float(test[c].quantile(0.2)), float(test[c].quantile(0.8)))
         for c in ["temp", "demand", "stocks", "freight", "brent"]}
m_in = gbm_fit.sensitivity(test, method="morris", perturb="baked", bounds=inner)
print(round(m_in.metadata["unsupported_share"], 3))
print(m_in.scores[["feature", "mu_star"]].round(3).to_string(index=False))
```

```text
0.767
77% of the 60 design points have no observed row nearby: Morris samples each input over its range independently, so it scores input combinations that never occur in the data. Pass bounds= with inner quantiles to stay closer to the data.
0.117
feature  mu_star
 demand    3.318
   temp    2.332
 stocks    2.018
freight    1.106
  brent    0.501
```

Both boxes are shown for each input. Every score falls with the narrower box.

![Horizontal bars of boosted-fit Morris mu star in $/bbl for each input over the full min-to-max box (blue, 77% unsupported points) and the 20th-80th percentile box (orange, 12% unsupported): demand falls from 7.49 to 3.32, stocks from 4.84 to 2.02 and temp from 4.38 to 2.33.](../images/ch65_morris_inner_bounds.png)

The 77% is stricter than the hand count above (28 of 60 points with no training week within 3 deg C and 50 kb/d), because it judges nearness in all 5 inputs at once. Whichever rule you use, a large share of the default box is empty. Pulling every input to its 20th to 80th percentile leaves 12% of the points without a neighbour, and `mu_star` shrinks because each input now moves over a shorter range: read it as the effect over the typical range.

One more consequence of setting every input on every row: with all 5 inputs moving, every row of `data` gets the same prediction at each grid point, so the row count stops mattering. `sample_size=1` keeps one row and gives the same scores:

```python
one_row = gbm_fit.sensitivity(test, method="morris", perturb="baked", sample_size=1)
same = np.allclose(one_row.scores["mu_star"], m_gbm.scores["mu_star"])
print(same, one_row.metadata["sample_size"])
```

```text
True 1
```

That's a sign of what the default run measures: points in a box, with `data` only supplying the edges. To keep the screen on realistic weeks, shrink the box by passing the rows you care about.

## Narrowing the box to winter

The winter weeks in `test` (colder than 4 deg C) span a much smaller box. Pass them as `data` and the bounds follow:

```python
winter = test[test["temp"] < 4]
print(len(winter))
print(winter[["temp", "demand", "stocks"]].agg(["min", "max"]).round(1))
w_gbm = gbm_fit.sensitivity(winter, method="morris", perturb="baked")
w_lin = lin_fit.sensitivity(winter, method="morris", perturb="baked")
print(w_gbm.scores[["feature", "mu", "mu_star", "sigma"]].round(3).to_string(index=False))
print(w_lin.scores[["feature", "mu_star", "sigma"]].round(3).to_string(index=False))
```

```text
28
     temp  demand  stocks
min  -0.8   532.8    23.2
max   3.7   677.8    40.4
feature      mu  mu_star  sigma
 stocks -10.421   10.421  3.401
freight   1.931    1.931  1.135
 demand   1.323    1.336  1.051
  brent   1.089    1.089  0.891
   temp   0.028    0.143  0.208
feature  mu_star  sigma
 stocks    6.815    0.0
 demand    2.895    0.0
freight    1.436    0.0
   temp    0.706    0.0
  brent    0.551    0.0
```

In winter the boosted fit is a one-input model. Stocks moves the crack by 10.4 $/bbl across its winter range, more than double its full-window score, because every winter jump in stocks lands inside the cold-and-tight premium.

Temp falls to 0.14. Over -0.8 to 3.7 deg C the premium's temperature term barely changes, and the model learned that. Demand drops to 1.3 because its winter range starts at 533 kb/d instead of 276.

The linear fit shrinks too, but only because the ranges shrank; its slopes are the same in July and January. Stocks' 6.8 is 0.397 times the 17.2-day winter range. It has no way to show that tight stocks hurt more in the cold.

![Morris mu star in $/bbl for each input, full 108-week test window in blue against the 28 winter weeks in orange, on the boosted fit (left) and the linear fit (right); on the boosted fit stocks jumps to 10.4 in winter while temp and demand collapse, and the linear fit only shrinks with the ranges.](../images/ch65_morris_winter_box.png)

> **py-tidymodels Extra:** Passing a subset as `data` is the cheapest way to point a Morris screen at a regime you care about. The bounds, the rows and therefore the answer all follow the subset. Chapter 137 used the same trick for elasticities.

## Summary

- Morris walks each input across its full range in r trajectories of big jumps and scores the jumps. The model is called r(k + 1) times: 60 for 5 inputs at the default 10 trajectories, reported as `n_samples_evaluated`.
- `mu_star` (the `importance` column) is the mean absolute elementary effect. On a linear fit it equals the absolute slope times the range in `data`: stocks 0.397 x 21.7 = 8.6 $/bbl.
- `sigma` (the `importance_std` column) is 0 on a linear fit and positive when the effect depends on where the jump starts. It flags curvature and interaction together; it can't tell them apart.
- `mu` well below `mu_star` means effects of both signs. Brent on the boosted fit shows a small case of it.
- At 10 trajectories the stocks and demand order flips with the seed; temp, freight and brent stay put. Read groups and rerun with several seeds; `confidence_intervals()` leaves Morris bounds empty.
- The box is each column's min and max in `data`, taken separately. On this data 28 of the 60 default points have no training week nearby. Narrow the box by passing the rows you care about, as the winter run does, or with `bounds=`. `metadata["unsupported_share"]` counts the empty corners for you.

Chapter 139 (Finding interactions: 2-D PDP, 2-D ALE and the H-statistic) takes the stocks and temp pair that `sigma` pointed at and puts it on one surface. Chapter 140 (How much to trust an importance ranking) gives the permutation ranking the same seed-to-seed treatment this chapter gave Morris. Chapter 142 (Recipes, time series and the limits of sensitivity) runs Morris on an ARIMA fit, and Chapter 119 (Refusals, extrapolation and what an optimum means) covers the same out-of-range trap from the optimisation side.

## Exercises

1. Using the coefficients and the box from the linear section, predict `mu_star` for each input on `lin_fit` when `data` is the nwe hub's test rows only. Run Morris and check your predictions.
2. Run Morris on `gbm_fit` with `n_trajectories` of 10, 20, 40 and 80, 5 seeds each. At what count does stocks lead demand in every seed, if any? How long does each run take?
3. Rerun the seed table with `morris_levels=8`. Does the spread across seeds shrink, grow or stay the same?
4. Rebuild the sample for `n_trajectories=40, random_state=7` with SALib and count the points that have no training week within 3 deg C and 50 kb/d. Is the share of empty points smaller with more trajectories? Why or why not?
5. Pass only the test rows with demand below 590 kb/d as `data`. How do the `mu_star` values for temp and demand change, and is the new box free of empty corners?
6. Draw `morris_ee_scatter` for the winter run. Which inputs sit above the dashed line, and which tool from Chapter 136 or Chapter 139 would you reach for next?
