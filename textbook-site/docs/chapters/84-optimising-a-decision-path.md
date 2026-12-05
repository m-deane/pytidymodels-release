# Chapter 121: Planning a decision path over a horizon and sharing a budget

You run a refinery and you need a plan for the next 8 weeks rather than a single best month. Throughput this week changes what you can do next week, the crack spread is forecast to move, and the 3 refineries in your company draw on one crude budget. `optimize_path()` searches a whole horizon of decisions at once, and `optimize_shared()` splits one budget across refineries. Neither refits the model.

If you act on the result, here's the short version. Pick what the plan is scored on (`reduce="sum"`, `"mean"` or `"last"`), pick how the model is called (`predict()`, `forecast()` or a roll forward of outcome lags), and say how much downside you want to protect (`objective="quantile"`). Then compare the chosen path with your baseline path before you act. Two of those options only do what they say under conditions that are easy to miss, and this chapter shows both. A shared budget goes to `optimize_shared()`. It gives you the split, and it says nothing about fairness.

If you build the models, the rest of the chapter runs each option on seeded data, prints the numbers, and plots them. Chapter 110 introduced these calls in a few paragraphs, and Chapter 119 used `scorer="forecast"` once. Here they get their own chapter.

## Learning Objectives

- Search a lever path across an 8-week horizon with `optimize_path()` and read `best_path`
- Say what `reduce="sum"`, `"mean"` and `"last"` score, and why `"last"` leaves earlier weeks unpinned
- Choose between `scorer="predict"` and `scorer="forecast"`, and say which fits each one refuses
- Use `roll_forward=True` on a fit with an outcome lag, whether the lag is a formula column or a `step_lag` recipe step, and say when it needs `history=`
- Protect the downside with `objective="quantile"`, and say what `conf_level=` and `alpha=` read from the prediction
- Share one budget across refineries with `optimize_shared()` and read its `by_group` table and `converged` flag

## The scenario

The data are **synthetic**, from a seeded generator, so every number can be rerun. They continue the refinery scenario of Chapters 111, 112, 113, 116, 117, 118 and 119, but weekly. 104 weeks for each of 3 refineries. The levers are crude throughput (kb/d) and the heavy-crude share of intake. The crack spread is context: you don't choose it, you forecast it. Margin is in $/bbl.

The fit is one linear model per refinery, with a squared throughput term (diminishing returns), a crack-by-throughput interaction (run harder when the spread is wide), and the same for heavy share. The `I(crack*throughput)` term matters later. It is why the best throughput changes from week to week.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_path, optimize_shared

warnings.simplefilter("ignore")
rng = np.random.default_rng(84)
weeks = 104
gains = {"north": 5.0, "coast": 7.0, "inland": 2.5}      # heavy-crude payoff by site
frames = []
for site, gain in gains.items():
    t = np.arange(weeks)
    crack = 18.0 + 3.0 * np.sin(2 * np.pi * t / 26) + rng.normal(0, 1.0, weeks)
    thr = rng.uniform(170.0, 240.0, weeks)               # kb/d through the crude unit
    heavy = rng.uniform(0.05, 0.50, weeks)               # heavy share of intake
    margin = (4.0 + 0.40 * crack + 0.05 * (thr - 200.0) - 0.0012 * (thr - 200.0) ** 2
              + 0.004 * (crack - 18.0) * (thr - 200.0)
              + gain * heavy - 6.0 * heavy ** 2 - 0.35 * (crack - 18.0) * heavy
              + rng.normal(0, 0.4, weeks))               # $/bbl
    frames.append(pd.DataFrame({"site": site, "margin": margin, "crack": crack,
                                "throughput": thr, "heavy_share": heavy}))
plan_data = pd.concat(frames, ignore_index=True)

formula = ("margin ~ crack + throughput + I(throughput**2) + I(crack*throughput)"
           " + heavy_share + I(heavy_share**2) + I(crack*heavy_share)")
nested = (workflow().add_formula(formula).add_model(linear_reg())
          .fit_nested(plan_data, group_col="site", per_group_prep=False))

H = 8
crack_fc = 18.0 + 3.0 * np.sin(2 * np.pi * (weeks + np.arange(H)) / 26)
horizon = pd.DataFrame({"crack": crack_fc, "throughput": 200.0, "heavy_share": 0.30})
print(plan_data.shape, nested.group_names)
print(horizon.round(2).T.to_string())
```

```text
(312, 5) ['north', 'coast', 'inland']
                 0       1       2       3       4       5       6       7
crack         18.0   18.72   19.39   19.99   20.47   20.81   20.98   20.98
throughput   200.0  200.00  200.00  200.00  200.00  200.00  200.00  200.00
heavy_share    0.3    0.30    0.30    0.30    0.30    0.30    0.30    0.30
```

`horizon` is `new_data` for the search: one row per future week, holding every column the fit needs. It is also the baseline path. Throughput is a flat 200 kb/d, heavy share is 0.30, and the crack spread climbs from 18.0 to 20.98 $/bbl over the 8 weeks. The decision columns in this frame are starting values, and the search overwrites them.

## One lever, a whole horizon

`optimize_inputs()` scores one row. `optimize_path()` scores the 8 rows together and picks 8 values for each lever. On a nested fit it needs `group=`, because it does not stack groups. Leave it out and the call says so:

```python
try:
    optimize_path(nested, horizon, {"throughput": (170.0, 240.0)})
except ValueError as exc:
    print(exc)
```

```text
optimize_path does not stack nested groups. Pass group= to select one fitted group. Shared budgets are not part of optimize_path.
```

The message also points at the next section's topic: a budget shared across groups is `optimize_shared()`'s job. For one group, name it:

```python
dv = {"throughput": (170.0, 240.0)}
plan = optimize_path(nested, horizon, dv, group="north", seed=1)
print(plan.method, plan.converged, plan.n_evals)
print(round(plan.predicted, 3), round(plan.baseline_predicted, 3), round(plan.improvement, 3))
print(plan.best_path["throughput"].round(1).tolist())
print(plan.best_path.columns.tolist())
print(list(plan.best_inputs)[:3])
```

```text
differential_evolution+polish False 395
107.693 102.832 4.861
[219.8, 220.7, 221.6, 222.4, 223.1, 223.5, 223.8, 223.8]
['crack', 'throughput', 'heavy_share']
['throughput[t=0]', 'throughput[t=1]', 'throughput[t=2]']
```

`best_path` is the horizon frame with the decision column replaced by the answer, one row per week. `best_inputs` holds the same numbers under labels such as `throughput[t=0]`, with the step in brackets. `predicted` is the whole path reduced to one number, here the sum of 8 weekly margins: 107.693, against 102.832 for the flat baseline path. The gain is 4.861 $/bbl summed over the 8 weeks.

The squared throughput term puts the fit outside the exact solver, so the search is differential evolution with a local polish, as in Chapter 113. `converged` is `False` for a search, as it was there. Read the result, don't wait for the flag.

![Left: chosen throughput path for the north refinery against the flat 200 kb/d baseline, with the crack spread forecast on a second axis. Right: the same search under reduce sum, mean and last. Drawn from optimize_path results.](../images/ch84_lever_path_vs_baseline.png)

The left panel is the plan. Throughput starts at 219.8 and rises to 223.8 as the crack spread widens, then flattens when the spread does (weeks 7 and 8 have the same spread). The path follows the spread because of the `I(crack*throughput)` term. Without an interaction like that, every week would get the same answer and a path search would add nothing over `optimize_inputs()`.

```mermaid
flowchart LR
    A["Horizon rows and levers"] --> B["Scorer"]
    B -->|"predict"| C["Per-step .pred"]
    B -->|"forecast"| C
    B -->|"roll_forward=True"| C
    C --> D["reduce: sum, mean or last"]
    D --> E["Objective: maximize, minimize, quantile or cvar"]
    E --> F["best_path, one row per step"]
```

*One path search: score every step, reduce the steps to one number, then optimise that number.*

## What the path is scored on

`reduce` turns the 8 predictions into the one number the search maximises. The default, `"sum"`, adds them. `"mean"` averages them. `"last"` takes only the final week.

```python
for red in ("mean", "last"):
    r = optimize_path(nested, horizon, dv, group="north", reduce=red, seed=1)
    print(red, round(r.predicted, 3), round(r.baseline_predicted, 3))
    print(" ", r.best_path["throughput"].round(1).tolist())
```

```text
mean 13.462 12.854
  [219.8, 220.7, 221.6, 222.4, 223.1, 223.5, 223.8, 223.8]
last 13.858 13.174
  [178.5, 240.0, 182.0, 224.8, 240.0, 217.3, 201.8, 223.8]
```

`"mean"` is `"sum"` divided by 8, so it picks the same path, as the right panel shows: the two lines sit on top of each other. Use whichever reads better in your report ($/bbl per week, or a total).

`"last"` is different. Only week 8 counts toward the score, and this model has no memory: week 8's margin depends on week 8's levers and nothing else. So weeks 1 to 7 can be anything, and the search returns whatever it happened to land on. Week 8 is 223.8, the same as the `"sum"` plan. The earlier weeks jump between 178.5 and 240.0.

That jagged line is not a plan. `reduce="last"` is meant for models that carry state between weeks, where an early decision reaches the last week through a lag. Even then, add a constraint that ties the weeks together. `optimize_path()` accepts `{"type": "ramp", "column": ..., "max_delta": ...}` to limit week-to-week change and `{"type": "cumulative", "column": ..., "ub": ...}` to cap the total over the horizon. The cumulative form is used below.

## Scoring with forecast()

`scorer="predict"`, the default, calls the fit's `predict()` on the whole horizon frame. A forecasting model such as ARIMA can't be scored that way: its prediction for one week depends on every week before it. Fit an `arima_reg` on the north refinery, with throughput and crack as regressors, and the default scorer refuses it:

```python
from py_parsnip import arima_reg

north = plan_data[plan_data["site"] == "north"].reset_index(drop=True).copy()
north["date"] = pd.date_range("2024-01-07", periods=len(north), freq="W")
ts_fit = (workflow().add_formula("margin ~ throughput + crack + date")
          .add_model(arima_reg(non_seasonal_ar=1))
          .fit(north[["date", "margin", "throughput", "crack"]]))
future = horizon.copy()
future["date"] = pd.date_range(north["date"].iloc[-1] + pd.Timedelta(weeks=1), periods=H, freq="W")
future = future[["date", "crack", "throughput"]]
try:
    optimize_path(ts_fit, future, dv)
except ValueError as exc:
    print(exc)
fc = optimize_path(ts_fit, future, dv, scorer="forecast", seed=1)
print(fc.method, fc.converged, round(fc.predicted, 3), round(fc.baseline_predicted, 3))
print(fc.best_path["throughput"].round(1).tolist())
```

```text
optimize_inputs does not support raw-path time-series model 'arima_reg'. Those fits forecast a horizon from history; they do not score an isolated feature row. Use a regression workflow, or forecast() for the horizon.
differential_evolution+polish False 108.415 97.458
[240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0]
```

The refusal text says `optimize_inputs` even though you called `optimize_path`. It's the shared check, and `scorer="forecast"` is the way round it. With that scorer each candidate path goes through one `forecast()` call on the whole future frame, so the ARIMA fit is allowed. It does not call `fit`, `refit` or `update`.

The ARIMA model is straight-line in throughput, so the plan is the top of the range every week, 240.0, and the sum is 108.415 against 97.458 for the baseline. As in Chapter 119, a lever with a linear effect always lands on a bound. Check the path against your baseline before you believe it, and check it against the model's training range too. Throughput never exceeded 240 in the data.

### conf_level

`conf_level=` is forwarded to the engine's `forecast()`. It matters for how the path is scored, so it is worth reading what comes back. On a `WorkflowFit`, `forecast()` builds its interval by conformal prediction, which needs the optional `mapie` package. Without it, the search stops with the "predict() failed on the baseline path" error. The ARIMA engine has its own interval, and `conf_method="conformal_default"` asks `forecast()` for it. `optimize_path` can't pass `conf_method`, so a small wrapper does:

```python
from py_optimize.forecast_score import make_forecast_score_fn


class NativeInterval:
    """Route conf_level to the engine's own interval, not conformal prediction."""

    def __init__(self, fit):
        self.fit = fit
        self.formula = fit.formula

    def forecast(self, horizon=None, new_data=None, conf_level=None):
        return self.fit.forecast(horizon=horizon, new_data=new_data, conf_level=conf_level,
                                 conf_method="conformal_default")


with_interval = NativeInterval(ts_fit)
score = make_forecast_score_fn(with_interval, future, reduce="mean", conf_level=0.8)
scored = score(future[["throughput"]].assign(throughput=215.0))
print(round(scored[0], 3), scored.frame.columns.tolist())
print(scored.frame.round(2).head(3).to_string())
try:
    optimize_path(with_interval, future, dv, scorer="forecast", conf_level=0.8,
                  objective="quantile", quantile=0.1, reduce="mean", seed=1)
except ValueError as exc:
    print(str(exc).split("ValueError: ")[-1])
lower = optimize_path(with_interval, future, dv, scorer="forecast", conf_level=0.8,
                      objective="cvar", alpha=0.2, reduce="mean", seed=1)
print(lower.method, round(lower.predicted, 3), lower.best_path["throughput"].round(1).tolist())
```

```text
12.696 ['.pred', '.pred_lower', '.pred_upper']
            .pred  .pred_lower  .pred_upper
date                                       
2026-01-04  12.09        10.68        13.50
2026-01-11  12.32        10.91        13.73
2026-01-18  12.53        11.12        13.94
objective='quantile' requires a column for quantile=0.1. Supply quantile predictions (for example '.pred_quantile_0.1'); py_optimize does not invent them.
differential_evolution+polish 9.745 [170.0, 170.0, 170.0, 170.0, 170.0, 170.0, 170.0, 170.0]
```

![Predicted weekly margin with an 80 percent interval for three flat throughput levels, with the mean of each lower bound in the legend. Drawn from the forecast scorer on the ARIMA fit.](../images/ch84_forecast_interval.png)

Each band is the `.pred_lower` and `.pred_upper` pair for one flat throughput. The mean of the lower bound is what `objective="cvar"` scores, and it is lowest at 170 kb/d (9.745), which is the path the search returned.

What `conf_level` adds to the path is `.pred_lower` and `.pred_upper`. It adds no quantile columns, so `objective="quantile"` is refused with a message that says the library will not invent them. The lower bound feeds only `objective="cvar"`, and the next two sections show what that does. Two more facts: with `conf_level=None` a point-only engine is scored on its point path, and with `conf_level` set on an engine that returns no interval the search raises instead of scoring the point path.

## Rolling outcome lags forward

Many weekly models use last week's margin as a predictor. Then the response to a lever has a tail: more throughput this week raises this week's margin, which raises next week's lagged margin, which raises next week's prediction. A one-row `predict()` can't see that, and `roll_forward=True` is built to. At each step it sets lag 1 to the previous prediction (and shifts longer lags), then calls the stored `predict()` once for that week.

Build a fit with a lagged margin. This is a different seeded series: an AR(1) margin with the same levers, as a formula fit on a `margin_lag_1` column.

```python
rng = np.random.default_rng(7)
n = 104
t = np.arange(n)
crack = 18 + 3 * np.sin(2 * np.pi * t / 26) + rng.normal(0, 1, n)
thr = rng.uniform(170, 240, n)
m = np.zeros(n)
m[0] = 20.0
for i in range(1, n):
    m[i] = (3.5 + 0.55 * m[i - 1] + 0.18 * crack[i] + 0.045 * (thr[i] - 200)
            - 0.0010 * (thr[i] - 200) ** 2 + rng.normal(0, 0.4))
ar = pd.DataFrame({"margin": m, "crack": crack, "throughput": thr})
ar["margin_lag_1"] = ar["margin"].shift(1)
ar = ar.dropna().reset_index(drop=True)
lag_fit = (workflow()
           .add_formula("margin ~ crack + throughput + I(throughput**2) + margin_lag_1")
           .add_model(linear_reg()).fit(ar))
print(lag_fit.extract_outputs()[1][["variable", "coefficient"]].round(3).to_string())

cr = 18 + 3 * np.sin(2 * np.pi * (n + np.arange(H)) / 26)
template = pd.DataFrame({"crack": cr, "throughput": 200.0, "margin": np.nan,
                         "margin_lag_1": m[-1]})
print(round(m[-1], 3))
```

```text
             variable  coefficient
0           Intercept      -40.558
1               crack        0.205
2          throughput        0.394
3  I(throughput ** 2)       -0.001
4        margin_lag_1        0.534
15.195
```

A unit of last week's margin is worth 0.534 of this week's. `template` carries the last observed margin, 15.195, in `margin_lag_1` for every week. Only week 1's value is used, so the later weeks could hold anything. Ask for `roll_forward=True` on this fit and compare:

```python
plain = optimize_path(lag_fit, template, dv, seed=1)
plain_roll = optimize_path(lag_fit, template, dv, seed=1, roll_forward=True)
print(round(plain.predicted, 3), round(plain_roll.predicted, 3))
print(plain_roll.best_path["throughput"].round(1).tolist())
```

```text
127.3 131.68
[224.7, 224.7, 224.7, 224.7, 224.7, 224.7, 224.7, 224.7]
```

The rolled path scores 131.68 against 127.3 with the lag held. A plain formula fit declares no lag step, so the helper finds the lag by name: a `new_data` column called `<outcome>_lag_<n>` is taken to be a lag of the outcome, and it is rolled from its week-1 value. That is a guess, so the call raises one `UserWarning` per scorer, naming the columns it rolled (`['margin_lag_1']` here). A column that only looks like a lag, with some other meaning, would be rolled wrongly. Rename it to avoid the match. Earlier versions did nothing on this fit and said nothing: both numbers came out 127.3.

A recipe with `step_lag()` builds the lag itself, from the `margin` column of whatever frame it is baked on, and one row cannot produce a lag. So the scorer needs the weeks before the horizon: pass `history=`, the trailing raw rows with the outcome included. At each week it scores `history` plus the horizon so far, with the earlier predictions written into `margin`, and keeps the last prediction. Here is the north series fitted with a real `step_lag(["margin"], lags=[1])`:

```python
from py_recipes import recipe

cols = ["date", "margin", "throughput", "crack"]
rec = (recipe(north[cols], "margin ~ throughput + crack")
       .step_lag(["margin"], lags=[1]).step_naomit())
rec_fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(north[cols])
rec_template = future.assign(margin=north["margin"].iloc[-1])
hist = north[cols].tail(4)
for label, kw in (("predict", {}), ("roll_forward", dict(roll_forward=True, history=hist))):
    r = optimize_path(rec_fit, rec_template, dv, seed=1, **kw)
    print(label, round(r.predicted, 3), round(r.baseline_predicted, 3),
          r.best_path["throughput"].round(1).tolist())
try:
    optimize_path(rec_fit, rec_template, dv, seed=1, roll_forward=True)
except ValueError as exc:
    print("no history:", str(exc)[:68])
```

```text
predict 108.51 97.355 [240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0]
roll_forward 108.607 97.42 [240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0, 240.0]
no history: This fit's recipe builds 'margin' lags with step_lag (largest lag 1)
```

The rolled total is 108.607 and the held one 108.51. I checked the rolled figure against a formula fit on explicit lag columns with the lag chained by hand, which also gives 108.607. Without `history=` the call raises a `ValueError` that names `history=` and the number of rows the lag steps need. It also raises when `history` lacks the outcome or a raw predictor the recipe reads, or has fewer rows than the largest lag. A `margin_lag_1` column in `new_data` is ignored for a recipe fit, because the recipe builds its own. `history` must end the week before week 1.

A formula fit can also declare its lag. A fit whose `pre` carries a lag step on the outcome but which reads the lag as a plain column is rolled the same way, without the warning. The wrapper below builds a real `PreparedStepLag` for the `pre` attribute and hands every `predict()` to the real fit:

```python
from py_recipes.steps.timeseries import PreparedStepLag


class LagAware:
    """Declare margin_lag_1 as a lag of the outcome. Prediction is the real fit's."""

    def __init__(self, fit, outcome="margin"):
        self.fit = fit
        self.formula = f"{outcome} ~ ."
        self.pre = type("Pre", (), {"prepared_steps": [PreparedStepLag(columns=[outcome], lags=[1])]})()

    def predict(self, frame):
        return self.fit.predict(frame)


aware = LagAware(lag_fit)
held = optimize_path(aware, template, dv, seed=1)
rolled = optimize_path(aware, template, dv, seed=1, roll_forward=True)
print(round(held.predicted, 3), round(held.baseline_predicted, 3))
print(round(rolled.predicted, 3), round(rolled.baseline_predicted, 3))
try:
    optimize_path(aware, template, {"margin_lag_1": (10.0, 25.0)}, roll_forward=True)
except ValueError as exc:
    print(exc)
```

```text
127.3 123.033
131.68 123.825
'margin_lag_1' is derived from the outcome and cannot be a decision variable
```

The wrapper changes nothing about the arithmetic, so the two scorers disagree as they did above. With the lag held at the last observed margin the best path scores 127.3 against a baseline of 123.033. With the lag rolled forward it scores 131.68 against 123.825. The roll forward is higher because each week's lag comes from the previous week's prediction, and the path raises those predictions. A declared lag also gives the outcome-lag guard: `margin_lag_1` as a lever is refused, because it is the outcome's own history and not something you choose. The plain formula fit refuses it too, with the same reason, once `roll_forward=True` has recognised the column.

The plans are the same flat 224.7 here. This model has no crack-by-throughput term, so its best throughput is the same in every week, and with nothing limiting the total each week simply takes it. The scoring changes the totals and not the plan. To see the plan change, make the weeks compete for a limited resource. Cap total throughput over the horizon at 1,500 kb/d, an average of 187.5 against the 200 baseline:

```python
cap = [{"type": "cumulative", "column": "throughput", "ub": 1500.0}]
no_roll = optimize_path(aware, template, dv, seed=1, constraints=cap, max_evals=300)
with_roll = optimize_path(aware, template, dv, seed=1, constraints=cap, max_evals=300,
                          roll_forward=True)
for name, r in (("no roll", no_roll), ("roll", with_roll)):
    print(name, round(r.predicted, 3), r.n_evals, r.best_path["throughput"].round(1).tolist())
print(with_roll.warnings[0][:70])
```

```text
no roll 117.603 783 [187.1, 189.0, 187.5, 187.6, 186.6, 185.3, 188.5, 188.3]
roll 114.701 783 [196.6, 192.2, 191.7, 193.3, 191.1, 189.1, 175.9, 170.0]
The baseline path violates the constraints (total violation 100), so i
```

Without the roll forward the plan is flat near 187.5, each week treated the same. With it the plan front-loads: 196.6 in week 1, falling to 170.0 in week 8. A kb/d spent early echoes through the lag into every later week. A kb/d spent in week 8 echoes into nothing. The cap makes the weeks compete, and the rolled scorer sees that the early ones are worth more.

Note the warning. The baseline path, 200 kb/d for 8 weeks, totals 1,600 and breaks the 1,500 cap, so `improvement` is measured from an infeasible baseline. Compare the two plans' `predicted` with each other and leave the baseline out of it.

Which plan is better depends on which scorer you believe. Score each plan both ways:

```python
from py_optimize.roll_forward import make_roll_forward_score_fn

score_roll = make_roll_forward_score_fn(aware, template, reduce="sum")
for name, r in (("no-roll plan", no_roll), ("roll plan", with_roll)):
    plan_frame = r.best_path[["throughput"]]
    rolled_total = score_roll(plan_frame)[0]
    held_frame = template.assign(throughput=plan_frame["throughput"].to_numpy())
    held_total = aware.predict(held_frame)[".pred"].sum()
    print(name, round(rolled_total, 3), round(held_total, 3))
```

```text
no-roll plan 113.785 117.603
roll plan 114.701 117.07
```

Under the rolled scorer the roll plan wins, 114.701 against 113.785. Under the held-lag scorer the no-roll plan wins, 117.603 against 117.07, which is by construction, because that scorer found it. The held-lag numbers are also the more optimistic ones for both plans, since they assume last week's margin stays at 15.195 whatever you do this week. If the model has an outcome lag and you trust it, the rolled scorer is the one that matches how the model would run.

![Left: weekly throughput plan found with and without roll_forward under a 1,500 kb/d cap. Right: the predicted weekly margin of the roll-forward plan, scored with the lag fed forward and with the lag held at the last observed margin.](../images/ch84_roll_forward_response.png)

The right panel is the same plan scored two ways. The red dashed line holds the lag at 15.195 and the green line feeds it forward. They agree in week 1, because both start from the same lag, and then separate. The green line is lower from week 2 because its lag is now the model's own earlier prediction, which sits below the last observed margin of 15.195 that the red line keeps using. Both lines drop in weeks 7 and 8, where the plan cuts throughput.

Roll forward costs more. It calls the stored `predict()` once per week for every candidate path, so each search above makes 783 candidates times 8 weeks of calls. In the runs for this chapter it was several times slower than the held scorer.

## Protecting the downside

A path that maximises the expected margin can still be a bad bet. Suppose the spread of the margin grows faster than its centre as throughput rises. The plan that is best at the median is then poor at the 10th percentile. `objective="quantile"` with `quantile=` scores each candidate on a quantile of the margin. `objective="cvar"` with `alpha=` scores an average over the lower tail.

These objectives need a prediction frame with a distribution in it, and `optimize_path()` does not invent one. The quantile objective reads a column named `.pred_q<NN>` or `.pred_quantile_<level>`. Which engines give you those? A boosted tree fitted with `quantiles=[...]` does (xgboost and lightgbm return the columns), and so does a stack of per-level `quantile_reg()` fits. The data below are a second seeded set where the margin's spread grows with throughput, so the lower quantiles peak at a lower throughput than the median does. Four linear quantile fits, one per level, are put behind one `predict()`:

```python
from py_parsnip import quantile_reg

rng = np.random.default_rng(84)
n = 1500
crack = rng.normal(18, 3, n)
thr = rng.uniform(170, 240, n)
sd = 0.25 + 0.035 * (thr - 170)             # the spread of margin grows with throughput
margin = (4 + 0.40 * crack + 0.05 * (thr - 200) - 0.0012 * (thr - 200) ** 2
          + rng.normal(0, 1, n) * sd)
risk = pd.DataFrame({"margin": margin, "crack": crack, "throughput": thr})
qformula = "margin ~ crack + throughput + I((throughput - 200)**2 / 100)"
qfits = {q: workflow().add_formula(qformula)
         .add_model(quantile_reg(quantile=q, penalty=0.0)).fit(risk)
         for q in (0.05, 0.10, 0.25, 0.50)}


class QuantileBundle:
    """One predict() with .pred (the median) and a .pred_q<NN> column per fitted level."""

    formula = qformula

    def predict(self, frame):
        out = pd.DataFrame({".pred": qfits[0.50].predict(frame)[".pred"].to_numpy()})
        for q, f in qfits.items():
            out[f".pred_q{int(round(q * 100)):02d}"] = f.predict(frame)[".pred"].to_numpy()
        return out


bundle = QuantileBundle()
probe = pd.DataFrame({"crack": 18.0, "throughput": np.linspace(170, 240, 8)})
print(pd.concat([probe[["throughput"]].round(0), bundle.predict(probe).round(2)], axis=1).to_string())
```

```text
   throughput  .pred  .pred_q05  .pred_q10  .pred_q25  .pred_q50
0       170.0   8.64       8.31       8.34       8.43       8.64
1       180.0   9.78       8.83       9.02       9.35       9.78
2       190.0  10.66       9.09       9.44      10.01      10.66
3       200.0  11.27       9.09       9.60      10.41      11.27
4       210.0  11.62       8.83       9.49      10.56      11.62
5       220.0  11.70       8.32       9.12      10.46      11.70
6       230.0  11.53       7.54       8.49      10.10      11.53
7       240.0  11.09       6.52       7.59       9.49      11.09
```

`.pred` is the median here, so the default objective maximises the median. The median peaks near 220 kb/d, the 10th percentile near 200, and the 5th near 190 to 200. Now ask `optimize_path()` for each setting on a 4-week horizon at a crack spread of 18:

```python
four_weeks = pd.DataFrame({"crack": [18.0] * 4, "throughput": 200.0})
settings = {
    "median (default)": {},
    "quantile 0.25": dict(objective="quantile", quantile=0.25),
    "quantile 0.10": dict(objective="quantile", quantile=0.10),
    "quantile 0.05": dict(objective="quantile", quantile=0.05),
    "cvar alpha 0.10": dict(objective="cvar", alpha=0.10),
}
for name, kw in settings.items():
    r = optimize_path(bundle, four_weeks, dv, seed=1, reduce="mean", **kw)
    print(f"{name:17s} {r.best_path['throughput'].iloc[0]:6.1f}  score {r.predicted:7.3f}"
          f"  baseline {r.baseline_predicted:7.3f}  improvement {r.improvement:6.3f}")
```

```text
median (default)   218.3  score  11.708  baseline  11.268  improvement  0.440
quantile 0.25      210.9  score  10.561  baseline  10.410  improvement  0.151
quantile 0.10      201.0  score   9.599  baseline   9.598  improvement  0.001
quantile 0.05      195.0  score   9.118  baseline   9.086  improvement  0.032
cvar alpha 0.10    240.0  score   7.055  baseline   9.342  improvement  2.287
```

The throughput falls as the quantile gets deeper: 218.3, 210.9, 201.0 and 195.0 kb/d. That's the trade-off in one column. Each step down gives up some of the median margin to lift the bad-case margin. The `quantile=` value has to match a column. Ask for `quantile=0.4` and the call raises, because there is no `.pred_q40` to read.

![Left: predicted margin against throughput for the 5th, 10th, 25th and 50th percentile, with a star where optimize_path lands for each setting. Right: the recommended throughput for the median and for quantile 0.25, 0.10 and 0.05, plus the cvar result at alpha 0.10.](../images/ch84_risk_quantile_plan.png)

On the left, every star sits on the peak of its own curve. On the right, the green line is the table above. The red cross is the `cvar` row, and it doesn't belong on that line.

> **Warning:** `objective="cvar"` picked 240 kb/d, the worst throughput for the bad case. The reason is in what it does. With quantile columns present, CVaR is the average of the columns at or below `alpha` (here `.pred_q05` and `.pred_q10`), taken over the path. At 240 kb/d those two columns are 6.52 and 7.59, and their mean is 7.055, the score printed above. The search then **minimises** that number, which is what the library's own test calls "the mean of the lower interval, then minimized". For an outcome where lower is better, that is a sensible reading. For a margin it chases the worst lower tail, and the same happened on the forecast path above (`conf_level=0.8` gave 170.0, where the lower bound is lowest). I'd read that as a choice made for loss-like outcomes, but I haven't checked the design intent beyond the test. Whatever the intent, use `objective="quantile"` to protect a margin, and check the direction of any `cvar` result against the plan you'd expect.

What `cvar` averages depends on what the prediction frame holds. Quantile columns at or below `alpha` come first. Without them it uses the mean of `.pred_lower` (or `.conf_lo`). With neither, it averages the lowest `ceil(alpha * H)` weekly point predictions. `alpha` must be in `(0, 1]`, and leaving it out raises.

A boosted tree fitted with `quantiles=[...]` returns the same kind of columns from one fit:

```python
from py_parsnip import boost_tree

xgb_spec = (boost_tree(trees=80, tree_depth=3, quantiles=[0.1, 0.5, 0.9])
            .set_engine("xgboost").set_mode("regression"))
xgb_fit = workflow().add_formula("margin ~ crack + throughput").add_model(xgb_spec).fit(risk)
print(xgb_fit.predict(probe.head(2)).columns.tolist())
```

```text
['.pred', '.pred_lower', '.pred_upper', '.pred_q10', '.pred_q50', '.pred_q90']
```

Quantile fits from trees give a rougher search than the linear stack above. In tests with xgboost quantile fits, the score was flat across wide stretches of throughput, and several searches returned the baseline with an improvement of 0.0. The score surface of a tree is a staircase, so many plans tie. If you want a plan you can read, use a smooth model for the risk run, or treat a tie as a tie.

## Sharing a budget across refineries

Back to the 3 refineries. Suppose they share one pool of heavy crude, so the heavy shares can sum to no more than a fixed total. [Chapter 117](60-optimisation-nested-groups.md) enforced a cap like that by hand, with a grid over the 3 sites. `optimize_shared()` builds the cap into one joint search. Set the baseline at 215 kb/d and a heavy share of 0.30, and first see what each site would do on its own:

```python
base = {"crack": 18.0, "throughput": 215.0, "heavy_share": 0.30}
heavy = {"heavy_share": (0.05, 0.50)}
alone = optimize_inputs(nested, base, heavy, seed=1)
print(alone.by_group[["group", "value", "predicted"]].round(3).to_string(index=False))
print(alone.predicted)
```

```text
 group  value  predicted
 north  0.389     12.804
 coast  0.441     13.586
inland  0.170     12.027
nan
```

These are the three independent optima: 0.389, 0.441 and 0.170, which sum to 1.0. The top-line `predicted` is `nan`, because a stacked nested result doesn't average outcomes. Cap the sum at 0.9:

```python
cap09 = [{"coef": {"heavy_share": 1.0}, "ub": 0.9}]
shared = optimize_shared(nested, base, heavy, shared_constraints=cap09, seed=1)
print(shared.method, shared.converged, shared.n_evals)
print(shared.predicted, shared.baseline_predicted, shared.improvement)
print(round(shared.history.loc[shared.history["feasible"], "predicted"].max(), 3))
print(shared.by_group.round(3).to_string(index=False))
print(round(sum(v["heavy_share"] for v in shared.best_inputs.values()), 3))
tight = optimize_shared(nested, base, heavy, seed=1,
                        shared_constraints=[{"coef": {"heavy_share": 1.0}, "ub": 0.6}])
print({g: round(v["heavy_share"], 3) for g, v in tight.best_inputs.items()},
      round(tight.by_group["improvement"].mean(), 3))
print([w[:80] for w in tight.warnings])
```

```text
differential_evolution+polish False 341
nan nan nan
12.796
 group    variable  value  predicted  baseline_predicted  improvement
 north heavy_share  0.359     12.795              12.724        0.071
 coast heavy_share  0.416     13.579              13.360        0.219
inland heavy_share  0.125     12.015              11.924        0.091
0.9
{'north': 0.24, 'coast': 0.307, 'inland': 0.053} -0.033
['No expected signs were provided; optimisation used bounds and constraints only.', "The fitted prediction is not affine in the decision variables, so method='auto' ", 'predicted, baseline_predicted and improvement are NaN on a shared-budget result,']
```

The joint problem has one lever per site, and the shared constraint sums them. The solver is the search method and not `linprog`, because the squared heavy-share term makes each fit curved. That is also the second warning. The top-line `predicted`, `baseline_predicted` and `improvement` are NaN, as on any stacked result, and the third warning says so. The 12.796 printed under them is the best feasible `predicted` in `history`: the unweighted mean of the 3 site values in `by_group`, which is the number the search maximised. It is a mean of $/bbl across sites, so build a volume-weighted figure from `by_group` if that is what you report.

The split is 0.359, 0.416 and 0.125, and it sums to 0.9. At the 0.6 cap it is 0.24, 0.307 and 0.053, which sums to 0.6. The mean `improvement` in `by_group` for that run is negative, -0.033, because the baseline row has a total of 0.9 and 0.6 is a tighter cap than the baseline meets. None of the 3 warnings says the baseline breaks the cap, so read the sign of `improvement` with the cap in mind.

![Grouped bars of the heavy-crude share for north, coast and inland: each site on its own, under a shared cap of 0.9, and under a shared cap of 0.6.](../images/ch84_shared_budget_split.png)

Who gives way? Moving from the independent optima (sum 1.0) to a cap of 0.6 takes 0.149 from north, 0.134 from coast and 0.117 from inland. The cuts are close to equal, and inland, with the flattest payoff, ends nearest its floor of 0.05. This isn't the "steepest site takes everything" outcome from Chapter 117. That outcome needs straight-line fits. These curves bend, so every site has a point past which more heavy crude stops paying, and the search equalises the marginal gain across sites. There is still no fairness term: nothing guarantees any site a minimum, and if inland can't run at 0.053, say so with a higher lower bound in `decision_vars`.

### Hitting a target

`objective="target"` aims for a number instead of the maximum. Under a shared budget it asks for the mean prediction across sites to equal `target`. `converged` has a clear meaning here: it is `True` when the mean prediction lands within a relative tolerance of 1e-6 of the target, and `False` when it doesn't.

```python
for tgt in (12.5, 12.7, 12.9):
    t = optimize_shared(nested, base, heavy, shared_constraints=cap09,
                        objective="target", target=tgt, seed=1)
    print(tgt, t.converged, round(t.by_group["predicted"].mean(), 6),
          {g: round(v["heavy_share"], 3) for g, v in t.best_inputs.items()})
```

```text
12.5 True 12.5 {'north': 0.41, 'coast': 0.167, 'inland': 0.268}
12.7 True 12.7 {'north': 0.222, 'coast': 0.389, 'inland': 0.199}
12.9 False 12.796071 {'north': 0.359, 'coast': 0.416, 'inland': 0.125}
```

![Grouped bars of the heavy-crude share for north, coast and inland at targets 12.5, 12.7 and 12.9 under the 0.9 cap.](../images/ch84_target_splits.png)

Look at north across the first two groups: 0.41, then 0.22, for targets that both converged. The third group is the maximise split, because 12.9 is out of reach.

Targets of 12.5 and 12.7 are hit exactly and `converged` is `True`. The target 12.9 is above the best the cap allows, 12.796, so the search returns that best point and `converged` is `False`. The earlier `maximize` run also printed `False`, because for the other objectives `converged` repeats the solver's own success flag, and a search doesn't set it.

The first two rows show that a target doesn't fix the split. Both hit their targets, and north's share is 0.410 in one and 0.222 in the other. Many allocations give the same mean. If the split matters to you, add a lower bound or use `maximize`.

## Where it refuses

| Case | Result |
| --- | --- |
| Nested fit, no `group=` | `ValueError`: `optimize_path` doesn't stack groups |
| `group=` on a fit with no per-group models | `ValueError` |
| `scorer="predict"` on `arima_reg` and other raw-path engines | `ValueError`; use `scorer="forecast"` or `roll_forward=True` |
| An outcome lag such as `margin_lag_1` as a lever | `ValueError`, when the fit declares a lag step on the outcome |
| `objective="quantile"` with no matching `.pred_q` column | `ValueError`; the library does not invent quantiles |
| `objective="cvar"` with no `alpha` | `ValueError`; it is not treated as `maximize` |
| `conf_level` set and the engine returns no interval | `ValueError`; the point path is not scored instead |
| A horizon with 0 rows | `ValueError` |
| `optimize_shared` on a pooled (non-nested) fit | `ValueError` |
| A callable in `shared_constraints` | `ValueError`; the cap must be a linear dict that can be summed |

Those refusals are the visible ones. The quiet ones are `roll_forward=True` on a fit with no lag of the outcome at all, which changes nothing, and `objective="cvar"` on a higher-is-better outcome, which minimises the lower tail. Neither raises.

## Summary

- `optimize_path(fit, new_data, decision_vars, ...)` searches one value per lever per week. `new_data` has one row per step and is also the baseline path. A nested fit needs `group=`.
- `reduce="sum"` and `"mean"` pick the same path (north: 219.8 rising to 223.8 kb/d, 107.693 against 102.832 for the flat baseline). `"last"` scores only the final week, so the earlier weeks of its path were arbitrary.
- `scorer="forecast"` scores the path with one `forecast()` call and allows raw-path engines such as ARIMA. `conf_level` adds `.pred_lower` and `.pred_upper`; it never adds quantile columns.
- `roll_forward=True` rolls a `<outcome>_lag_<n>` column in `new_data`. On a plain formula fit it finds the column by name and warns once; it scored 131.68 against 127.3 with the lag held. A `step_lag()` recipe builds its own lag, so it needs `history=` (trailing raw rows with the outcome) and raises a `ValueError` without it. With the lag rolled, the plan front-loaded under a 1,500 kb/d cap (196.6 down to 170.0).
- `objective="quantile"` moved the plan from 218.3 to 195.0 kb/d as `quantile=` went from the median to 0.05. `objective="cvar"` minimises its tail average, so for a margin it chose 240 kb/d, the worst throughput for the bad case.
- `optimize_shared()` splits one budget across the sites of a nested fit: 0.359, 0.416 and 0.125 under a cap of 0.9. Its top line is NaN, the unweighted mean of the sites it maximised is in `history`, and `converged` is `True` only when a `target` is hit within tolerance.

## Exercises

1. Run `optimize_path()` with `reduce="last"` on the lag-aware fit with `roll_forward=True`, with and without the 1,500 kb/d cap. Is the path still jagged, and which weeks does the cap pin?
2. Add `{"type": "ramp", "column": "throughput", "max_delta": 5.0}` to the capped, rolled run. Does the front-loaded plan survive, and what does the `n_evals` do? (Hint: ramp penalties make the search harder.)
3. Rerun the risk table with `reduce="sum"` instead of `"mean"`. Which numbers change, and which don't?
4. Fit `boost_tree(quantiles=[0.05, 0.1, 0.25, 0.5])` with xgboost on the `risk` data and rerun the quantile settings. How many of them return the baseline?
5. Set the shared cap to 1.2 and then 1.5. At what cap does the shared split equal the independent one, and why?
6. Run `optimize_shared()` with `objective="target"`, `target=12.7`, for several seeds. How much does north's share move between seeds?
