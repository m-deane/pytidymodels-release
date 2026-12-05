# Chapter 122: Planning a refinery over a horizon

You plan the crude slate and the crude-unit rate for the next twelve months, and next month's decision depends on this month's. The unit cannot jump between 130 and 240 kb/d overnight, a turnaround is already booked, and the crack spread you earn from is seasonal. A flat plan ignores all of that. This chapter runs `optimize_path` against a fitted margin model and shows what the planner gets back: a month-by-month plan, what it is worth against the flat plan, and which limit is paying for the difference.

If you build the model, the chapter doubles as a worked tour of the path constraints. It uses a ramp limit, a total-volume budget, per-month ceilings and floors carried as plain columns, and two ways of scoring a horizon. It also records three places where the library stops, with the real output of each. Chapter 121 is the API reference for `optimize_path` and `optimize_shared`; this chapter is a case study and does not repeat it.

## Learning Objectives

- Fit a margin model on monthly history and plan throughput and heavy-crude share across a 12-month horizon
- Write a ramp limit on throughput, and read which months it binds
- Carry the slate limit from Chapter 112 across every month of the path
- Express a planned turnaround with per-month floor and ceiling columns, and price it
- Explain what `reduce="sum"`, `"mean"` and `"last"` do to the plan and to the reported numbers
- Read a cumulative constraint correctly: it bounds the total, not a running sum
- Score a model that uses its own lags with `scorer="forecast"`, and recognise where `roll_forward=True` fails on a real fit

## The scenario

Everything here is **synthetic**. The history comes from a seeded generator, so every number can be rerun, and none of it describes a real refinery or market. The refinery is one crude unit with a monthly margin model in $M. The generator has seasonal crack spreads and light-heavy differentials, throughput between 130 and 240 kb/d, and heavy and light crude as shares of intake. Seventy-two months of history train the model.

The margin the model has to learn is `0.03 * throughput * (-13.5 + 0.95 * crack) + 6 * heavy * (3 * diff - 0.9 * crack) + 4 * light + noise`. A barrel only pays when the crack covers the variable cost, so running hard in a weak-crack month loses money. Heavy crude pays when the differential is wide and the crack is low. That is why the best plan is not the same every month.

The formula includes `throughput:crack`, `heavy_share:crack` and `heavy_share:diff`. Each is a product of one lever and one market input, so the prediction stays a straight line in the levers. Chapter 113 explains why that matters: a prediction that is affine in the levers is solved exactly by `linprog`, with no search. The first block fits the model, checks it on the last 12 months held out, then refits on all 72.

```python
import warnings
import numpy as np
import pandas as pd
from py_optimize import optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

warnings.filterwarnings("ignore")

rng = np.random.default_rng(87)
n = 72                                              # six years of monthly history
dates = pd.date_range("2020-01-01", periods=n, freq="MS")
month = dates.month.to_numpy()
s1, c1 = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
crack = 17 + 4 * np.sin(2 * np.pi * (month - 3) / 12) + rng.normal(0, 1.2, n)   # $/bbl
diff = 6 + 1.5 * np.sin(2 * np.pi * (month + 1) / 12) + rng.normal(0, 0.8, n)   # $/bbl
throughput = rng.uniform(130, 240, n)               # kb/d
light = rng.uniform(0.20, 0.40, n)                  # share of intake
heavy = rng.uniform(0.10, 0.55, n)                  # share of intake
margin = (0.03 * throughput * (-13.5 + 0.95 * crack)      # $M per month
          + 6.0 * heavy * (3.0 * diff - 0.9 * crack)
          + 4.0 * light + rng.normal(0, 1.5, n))
history = pd.DataFrame({"date": dates, "margin": margin, "crack": crack, "diff": diff,
                        "s1": s1, "c1": c1, "throughput": throughput,
                        "heavy_share": heavy, "light_share": light})

formula = ("margin ~ light_share + throughput + heavy_share + crack + diff + s1 + c1"
           " + throughput:crack + heavy_share:crack + heavy_share:diff")
hold = workflow().add_formula(formula).add_model(linear_reg()).fit(history.iloc[:60])
err = history.iloc[60:]["margin"].to_numpy() - hold.predict(history.iloc[60:])[".pred"].to_numpy()
print("holdout RMSE, last 12 months ($M):", round(float(np.sqrt(np.mean(err ** 2))), 2))

wf = workflow().add_formula(formula).add_model(linear_reg()).fit(history)
coefs = wf.extract_outputs()[1].set_index("variable")["coefficient"]
print(coefs.round(4).to_string())
```

```text
holdout RMSE, last 12 months ($M): 1.79
variable
Intercept             6.9199
light_share           6.7540
throughput           -0.4634
heavy_share           8.2186
crack                -0.3815
diff                  0.2984
s1                   -0.3564
c1                    0.2560
throughput:crack      0.0311
heavy_share:crack    -5.6521
heavy_share:diff     17.1941
```

The hold-out RMSE of 1.79 $M sits just above the generator's own noise of 1.5, so the fit is not hiding a large miss. The three interaction coefficients that drive the plan land near the generating values: `throughput:crack` is 0.0311 against 0.0285, `heavy_share:diff` is 17.19 against 18, and `heavy_share:crack` is -5.65 against -5.4. The `light_share` coefficient is the loosest, 6.75 against 4. It does not matter here because light crude is a contract input and stays at 25%.

Read the throughput slope off the table. A kb/d of throughput is worth `-0.4634 + 0.0311 * crack` $M a month, which is zero at a crack of about 14.9 $/bbl. Below that, running harder loses money. The slope on heavy share is `8.2186 - 5.6521 * crack + 17.1941 * diff`. It flips sign when the crack is high and the differential is narrow, which is the summer.

## The horizon and the flat plan

The 2026 frame has one row per month. The market columns (`crack`, `diff` and the two seasonal terms) are the forward view, here the seasonal average with no noise. The levers, `throughput` and `heavy_share`, hold the flat plan: 200 kb/d and 30% heavy every month, with the turnaround month at its reduced rate.

Two columns do the work of the plant limits. `rate_cap` and `rate_floor` give each month its own ceiling and floor on throughput. The April turnaround runs one crude train at 140 kb/d, so April has floor and ceiling both at 140. Chapter 112 bounded every month the same way. A bound given in `decision_vars` applies to all steps of a column, and `fixed=` is one scalar for every row, so a single pinned month has to be carried as data and checked by a linear constraint.

Last month ran at 200 kb/d. The ramp constraint compares consecutive rows only and has no row before January, so the opening rate is encoded the same way: January's floor is `200 - ramp`.

```python
H = 12
fdates = pd.date_range("2026-01-01", periods=H, freq="MS")
fm = fdates.month.to_numpy()
future = pd.DataFrame({
    "date": fdates,
    "crack": 17 + 4 * np.sin(2 * np.pi * (fm - 3) / 12),
    "diff": 6 + 1.5 * np.sin(2 * np.pi * (fm + 1) / 12),
    "s1": np.sin(2 * np.pi * fm / 12), "c1": np.cos(2 * np.pi * fm / 12),
    "light_share": 0.25,
})


def horizon_frame(ramp=60.0, turnaround=3, start=200.0, cap=140.0):
    """Flat 200 kb/d baseline plan plus the per-month limits the constraints read."""
    f = future.copy()
    f["rate_cap"], f["rate_floor"] = 240.0, 130.0
    if turnaround is not None:
        f.loc[turnaround, ["rate_cap", "rate_floor"]] = cap     # unit pinned at the cap
    f.loc[0, "rate_floor"] = max(f.loc[0, "rate_floor"], start - ramp)   # last month ran at 200
    f["throughput"] = np.clip(start, f["rate_floor"], f["rate_cap"])
    f["heavy_share"] = 0.30
    return f


frame = horizon_frame()
print(frame[["date", "crack", "diff", "rate_floor", "rate_cap", "throughput"]]
      .assign(date=frame["date"].dt.strftime("%b")).round(2).to_string(index=False))
base = wf.predict(frame)[".pred"]
print("flat plan, total margin ($M):", round(float(base.sum()), 2))
```

```text
date  crack  diff  rate_floor  rate_cap  throughput
 Jan  13.54  7.30       140.0     240.0       200.0
 Feb  15.00  7.50       130.0     240.0       200.0
 Mar  17.00  7.30       130.0     240.0       200.0
 Apr  19.00  6.75       140.0     140.0       140.0
 May  20.46  6.00       130.0     240.0       200.0
 Jun  21.00  5.25       130.0     240.0       200.0
 Jul  20.46  4.70       130.0     240.0       200.0
 Aug  19.00  4.50       130.0     240.0       200.0
 Sep  17.00  4.70       130.0     240.0       200.0
 Oct  15.00  5.25       130.0     240.0       200.0
 Nov  13.54  6.00       130.0     240.0       200.0
 Dec  13.00  6.75       130.0     240.0       200.0
flat plan, total margin ($M): 250.25
```

The flat plan is worth 250.25 $M across the year, with April already cut to the turnaround rate.

## The first plan

Three constraints and the ramp go in one list. The slate limit is the one from Chapter 112: heavy plus light cannot exceed 70% of intake, because medium sour is bought on a term contract for at least 30%. Light is a column of the frame at 25%, so the constraint reads 25% off each row and heavy can reach 45%. The two linear constraints read the per-month floor and ceiling from the frame. The ramp is the new kind: `{"type": "ramp", "column": "throughput", "max_delta": 60.0}` means throughput may not move by more than 60 kb/d between one month and the next.

```python
dv = {"throughput": (130.0, 240.0), "heavy_share": (0.10, 0.55)}
slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}      # medium sour >= 30%
cap = {"coef": {"throughput": 1.0, "rate_cap": -1.0}, "ub": 0.0}            # throughput <= cap_t
floor = {"coef": {"throughput": 1.0, "rate_floor": -1.0}, "lb": 0.0}        # throughput >= floor_t
ramp = {"type": "ramp", "column": "throughput", "max_delta": 60.0}          # kb/d per month

res = optimize_path(wf, frame, dv, constraints=[slate, cap, floor, ramp], seed=1)
print(res.method, "| converged", res.converged, "| n_evals", res.n_evals)
print("flat plan   :", round(res.baseline_predicted, 2), "$M")
print("optimised   :", round(res.predicted, 2), "$M")
print("uplift      :", round(res.improvement, 2), "$M")
```

```text
linprog | converged True | n_evals 2
flat plan   : 250.25 $M
optimised   : 337.6 $M
uplift      : 87.35 $M
```

The solver is `linprog`: the model is affine in the levers, the ramp becomes inequalities between neighbouring months, and the answer is exact in two evaluations (the baseline and the solution). The solver's plan is worth 337.60 $M against 250.25 $M for the flat plan, an uplift of 87.35 $M.

Here is the plan, month by month, with the predicted margin of both plans:

```python
best = res.best_path
plan = pd.DataFrame({
    "month": best["date"].dt.strftime("%b"),
    "flat_kbd": frame["throughput"], "plan_kbd": best["throughput"],
    "plan_heavy": best["heavy_share"],
    "flat_margin": base.to_numpy(),
    "plan_margin": wf.predict(best)[".pred"].to_numpy(),
}).round(2)
print(plan.to_string(index=False))
print("step sizes, kb/d:", np.diff(best["throughput"].to_numpy()).astype(int).tolist())
```

```text
month  flat_kbd  plan_kbd  plan_heavy  flat_margin  plan_margin
  Jan     200.0     140.0        0.45        14.29        25.43
  Feb     200.0     200.0        0.45        21.22        29.08
  Mar     200.0     200.0        0.45        28.22        33.87
  Apr     140.0     140.0        0.45        25.80        28.33
  May     200.0     200.0        0.10        35.43        36.28
  Jun     200.0     240.0        0.10        33.70        45.31
  Jul     200.0     240.0        0.10        28.69        40.92
  Aug     200.0     240.0        0.10        21.76        31.21
  Sep     200.0     240.0        0.10        14.76        18.76
  Oct     200.0     190.0        0.45         9.56        11.58
  Nov     200.0     130.0        0.45         7.55        15.78
  Dec     200.0     130.0        0.45         9.28        21.06
step sizes, kb/d: [60, 0, -60, 60, 40, 0, 0, 0, -50, -60, 0]
```

The plan follows the crack. Throughput goes to 240 kb/d from June to September, when the crack is 17 $/bbl or more, and falls to the 130 kb/d floor in November and December, when the crack is 13.5 and 13.0 and each barrel loses money. January is 140 only because that is as far as 60 kb/d a month can take the unit from last month's 200.

The ramp limit shows in the step sizes. Four of the eleven moves are exactly 60 kb/d, and they bunch around the turnaround. April is pinned at 140, so the plan has to be at 200 in March and again in May: from 240 it could not get down in time, and from 140 it cannot get back up faster than 60 a month. March sits at 200 for that reason. February sits at 200 because that is as far as 60 kb/d can climb from January's 140, and February's slope is just positive (a crack of 15.0 puts it at 0.003 $M per kb/d). The month before the November floor is 190, not 200, for the mirror-image reason: a drop of 60 to 130 needs a start of 190 or less.

![Solver throughput path against the flat plan, with the turnaround ceiling, the minimum rate and the months where the month-to-month change equals the ramp limit](../images/ch87_throughput_path.png)

The shaded segments are the months where the ramp is the binding constraint. Everywhere the plan runs along the ceiling or the floor, the ramp is slack.

The heavy share is simpler and more extreme. With a straight-line model there is no interior optimum, so each month is either at the slate limit (45%) or at the lower bound (10%):

![Heavy-crude share by month, with the slate limit and lower bound above and the fitted marginal value of heavy share below](../images/ch87_heavy_share_path.png)

The bars underneath are the model's marginal value of a full unit of heavy share in each month, from the coefficients printed earlier. Heavy crude pays from October to April and loses from May to September, and the plan switches exactly where the bar changes sign. In the paying months the slate limit is what stops the plan going higher, which is why the plan sits on the dashed line. The ramp does not touch the heavy share.

![Predicted monthly margin for the flat plan and the solver's plan, with the April turnaround marked](../images/ch87_monthly_margin.png)

The gain is not spread evenly. June to August add 33.3 $M, from the higher rate and from dropping heavy crude to 10%. November to January add 31.2 $M, from cutting the rate to the floor and moving heavy crude to 45%. May gains only 0.85 $M: the ramp out of the turnaround holds it to the flat plan's 200 kb/d, and the only change is the heavy share.

## Sum, mean and last

`reduce` says how the monthly predictions become one number. `"sum"` is the annual margin in $M, `"mean"` the average month, and `"last"` only the final month.

```python
res_mean = optimize_path(wf, frame, dv, reduce="mean", seed=1,
                         constraints=[slate, cap, floor, ramp])
print("sum :", round(res.predicted, 2), "vs", round(res.baseline_predicted, 2),
      "| uplift", round(res.improvement, 2))
print("mean:", round(res_mean.predicted, 2), "vs", round(res_mean.baseline_predicted, 2),
      "| uplift", round(res_mean.improvement, 2))
print("same throughput path:", bool((res_mean.best_path["throughput"] == res.best_path["throughput"]).all()))
res_last = optimize_path(wf, frame, dv, reduce="last", seed=1,
                         constraints=[slate, cap, floor, ramp])
print("last:", round(res_last.predicted, 2), "vs", round(res_last.baseline_predicted, 2))
print(res_last.best_path["throughput"].astype(int).tolist())
print(res_last.best_path["heavy_share"].round(2).tolist())
```

```text
sum : 337.6 vs 250.25 | uplift 87.35
mean: 28.13 vs 20.85 | uplift 7.28
same throughput path: True
last: 21.06 vs 9.28
[140, 130, 130, 140, 130, 130, 130, 130, 130, 130, 130, 130]
[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.45]
```

![Left: throughput by month under reduce sum and reduce last. Right: heavy-crude share by month under the same two settings. Drawn from optimize_path results.](../images/ch87_sum_vs_last.png)

Compare the dashed line with the solid one. The `"last"` path sits on the floor in every month except December, where heavy share jumps to 0.45.

`"sum"` and `"mean"` give the same plan. The mean is the sum divided by 12, so the same path is best, and the uplift of 7.28 $M is 87.35 divided by 12. The choice changes the scale of what you report and nothing else. Pick `"sum"` for an annual figure and `"mean"` when you compare horizons of different length.

`"last"` is a different question. It scores December and nothing else, so every earlier month is free to do whatever the constraints allow, and the solver parks them at the floor. Use it only when the end state is the objective, such as an exit rate. For a margin plan it is a mistake that reads as a result.

## A volume budget with `cumulative`

A crude supply contract or a throughput allowance is a limit on the year's total. The `cumulative` constraint puts a floor or ceiling on the column's total over the horizon:

```python
budget = {"type": "cumulative", "column": "throughput", "ub": 2100.0}
res_b = optimize_path(wf, frame, dv, seed=1, constraints=[slate, cap, floor, ramp, budget])
print(res_b.method, "| sum of monthly rates:", res_b.best_path["throughput"].sum(),
      "| average:", round(res_b.best_path["throughput"].mean(), 1), "kb/d")
print("optimised:", round(res_b.predicted, 2), "$M | cost of the budget:",
      round(res.predicted - res_b.predicted, 2), "$M")
print(res_b.best_path["throughput"].astype(int).tolist())
```

```text
linprog | sum of monthly rates: 2100.0 | average: 175.0 kb/d
optimised: 333.34 $M | cost of the budget: 4.26 $M
[140, 130, 190, 140, 200, 240, 240, 240, 190, 130, 130, 130]
```

![Monthly throughput with no budget and with a 2,100 total budget. The budget cuts February, March, September and October and leaves June to August at 240.](../images/ch87_volume_budget.png)

The budget takes its 190 kb/d out of the months where a barrel earns least. June to August are untouched.

Read the unit carefully. The constraint bounds the plain sum of the 12 monthly values, here 2,100 in kb/d summed across months, an average of 175 kb/d. It is not a running sum, and the unit is not barrels. There is no way to say "no more than X by the end of June", which is what a storage balance needs. The budget costs 4.26 $M. It takes 190 kb/d out of the plan in February, March, September and October, the months where the crack is 15 to 17 $/bbl and an extra barrel earns least, and it keeps the summer run at the ceiling.

## The turnaround

A turnaround is the hardest limit to write with the tools in `optimize_path`, so here is what works and what does not. `fixed=` cannot pin one month, because it takes one value for the whole path, and a column cannot be both a decision variable and fixed:

```python
try:
    optimize_path(wf, frame, dv, fixed={"throughput": 140.0},
                  constraints=[slate, cap, floor, ramp], seed=1)
except ValueError as exc:
    print(exc)

none = horizon_frame(turnaround=None)
res_none = optimize_path(wf, none, dv, seed=1, constraints=[slate, cap, floor, ramp])
print("no outage :", round(res_none.predicted, 2), "$M")
print("April out :", round(res.predicted, 2), "$M | cost of the outage:",
      round(res_none.predicted - res.predicted, 2), "$M")
print(res_none.best_path["throughput"].astype(int).tolist())
print(res.best_path["throughput"].astype(int).tolist())
```

```text
columns ['throughput'] are in both decision_vars and fixed; a column cannot be searched and held constant
no outage : 359.81 $M
April out : 337.6 $M | cost of the outage: 22.21 $M
[140, 200, 240, 240, 240, 240, 240, 240, 240, 190, 130, 130]
[140, 200, 200, 140, 200, 240, 240, 240, 240, 190, 130, 130]
```

![Monthly throughput for the year with no outage and with the April turnaround. The two paths differ only from March to May.](../images/ch87_outage_vs_none.png)

The two lines meet again in June. What the outage costs is the 240 kb/d the plan loses in March, April and May.

What works is the per-month floor and ceiling used above. With floor and ceiling both at 140 in April, the lever has no freedom in that month, and the linear constraints are exact, so the solver stays on `linprog`. Compare that with a year that has no outage: the plan stays at 240 kb/d from March through September and the unit gives up 22.21 $M in total. The loss is lost margin only. The model has no maintenance spend and no restart cost, so it understates what an outage costs.

The cost depends on the month. Re-solving with the outage in each month in turn:

```python
by_month = {}
for k in range(H):
    r_k = optimize_path(wf, horizon_frame(turnaround=k), dv, seed=1,
                        constraints=[slate, cap, floor, ramp])
    by_month[fdates[k].strftime("%b")] = round(res_none.predicted - r_k.predicted, 2)
print(pd.Series(by_month, name="outage cost, $M").to_string())
```

```text
Jan     0.00
Feb     2.76
Mar    11.58
Apr    22.21
May    29.91
Jun    32.73
Jul    29.91
Aug    22.21
Sep    11.58
Oct     2.74
Nov     0.40
Dec     0.59
```

![Margin lost to a 140 kb/d turnaround by month, from the same optimisation re-run with the outage in each month](../images/ch87_outage_cost_by_month.png)

An outage in June costs 32.73 $M, an outage in November costs 0.40 $M, and January is free because the plan would be at 140 anyway. The curve is the crack seasonality read back as a scheduling answer: the plan already wants low rates in winter, so a planned outage there removes little. Two caveats. The outage here is partial, one train at 140 kb/d. A full shutdown at zero is far outside the 130 to 240 kb/d the model saw in training, and the model cannot price it. The sweep also moves only the outage. Crews, permits and the safety calendar set the real window.

## Tightening the ramp

The ramp limit is an engineering number that planners argue about, so the useful output is its price. The block solves the same problem with the limit at 20, 30, 40, 60, 80 and 100 kb/d, and once with a limit too large to bind (300 stands for no limit):

```python
sweep = {}
for lim in [20, 30, 40, 60, 80, 100, 300]:
    r_l = optimize_path(wf, horizon_frame(ramp=lim), dv, seed=1, constraints=[
        slate, cap, floor, {"type": "ramp", "column": "throughput", "max_delta": float(lim)}])
    sweep[lim] = (round(r_l.predicted, 2), round(r_l.improvement, 2), r_l.converged)
print(pd.DataFrame(sweep, index=["total_$M", "uplift_$M", "converged"]).T.to_string())
r20 = optimize_path(wf, horizon_frame(ramp=20), dv, seed=1, constraints=[
    slate, cap, floor, {"type": "ramp", "column": "throughput", "max_delta": 20.0}])
print(r20.warnings[0])
```

```text
    total_$M uplift_$M converged
20    301.04     50.79      True
30    317.32     67.07      True
40    326.96     76.71      True
60     337.6     87.35      True
80    342.86     92.61      True
100   347.73     97.48      True
300   347.78     97.53      True
The baseline path violates the constraints (total violation 80), so improvement is measured from an infeasible baseline.
```

![Annual uplift over the flat plan as the ramp limit is tightened from no limit to 20 kb/d per month](../images/ch87_ramp_uplift.png)

Against the 97.53 $M available with no limit, a limit of 100 costs 0.05 $M, 80 costs 4.92 $M, 60 costs 10.18 $M, 40 costs 20.82 $M, 30 costs 30.46 $M and 20 costs 46.74 $M. The cost is small while the limit is loose and grows quickly once it passes the 60 kb/d that the turnaround and the winter cut need.

The shaded region needs a warning. The flat plan has a 60 kb/d drop into April and a 60 kb/d rise out of it, so below a limit of 60 the flat plan itself breaks the constraint. The library solves and reports as normal, with a note in `warnings`, and the "uplift" is measured against a plan the plant could not have run. In that region read the total margin column and ignore the uplift.

## A model with memory

Everything so far used a model with no lags. A margin that carries over from month to month is common, and the right way to score a path then is to forecast the whole horizon instead of predicting each month alone. The `scorer="forecast"` argument sends each candidate path through the fit's `forecast` method once. The example is `arima_reg` with an AR(1) error (fitted coefficient 0.216) and the same regressors as before, which the raw-path engine takes without interactions, so the model is additive in the levers. The scope is also narrower. Six months (January to June, with the April turnaround) and one lever, throughput.

```python
from py_parsnip import arima_reg

ts_formula = "margin ~ throughput + heavy_share + light_share + crack + diff + s1 + c1"
ts_fit = workflow().add_formula(ts_formula).add_model(
    arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)).fit(history)
ar = ts_fit.extract_outputs()[1].set_index("variable")["coefficient"]
print("AR(1) coefficient:", round(float(ar["ar.L1"]), 3),
      "| throughput coefficient:", round(float(ar["throughput"]), 4))

six = horizon_frame().iloc[:6].reset_index(drop=True)          # Jan-Jun, outage in April
six_dv = {"throughput": (130.0, 240.0)}
six_cons = [cap, floor, ramp]
res_ts = optimize_path(ts_fit, six, six_dv, constraints=six_cons, scorer="forecast",
                       n_starts=12, max_evals=3000, seed=3)
print(res_ts.method, "| converged", res_ts.converged, "| n_evals", res_ts.n_evals)
print("flat plan:", round(res_ts.baseline_predicted, 2), "$M | optimised:", round(res_ts.predicted, 2), "$M")
print(res_ts.best_path["throughput"].round(1).tolist())
by_hand = six.assign(throughput=[240.0, 240.0, 200.0, 140.0, 200.0, 240.0])
print("by hand  :", round(float(ts_fit.forecast(horizon=6, new_data=by_hand)[".pred"].sum()), 2), "$M")
```

```text
AR(1) coefficient: 0.216 | throughput coefficient: 0.0524
differential_evolution+polish | converged False | n_evals 3212
flat plan: 169.09 $M | optimised: 175.11 $M
[240.0, 240.0, 197.8, 140.0, 197.2, 240.0]
by hand  : 175.37 $M
```

This is the search path, not `linprog`. An external scorer skips the exact solver, so the run is differential evolution plus a polish, 3,212 evaluations, and `converged` is False. Treat the answer as an approximation and check it. The by-hand plan that you would write from the constraints (240, 240, 200, 140, 200, 240) scores 175.37 $M, and the search found 175.11 $M with 197.8 and 197.2 where the hand plan has 200. The gap is 0.26 $M. The throughput coefficient here is a constant +0.0524 $M per kb/d, so the best plan is the ceiling in every month, held back only by the ramp and the turnaround, and the search found that shape.

Do not skip the check. The same model over all twelve months with both levers does worse:

```python
res_full = optimize_path(ts_fit, horizon_frame(), dv, constraints=[slate, cap, floor, ramp],
                         scorer="forecast", n_starts=6, max_evals=2500, seed=1)
print(res_full.method, "| converged", res_full.converged, "| n_evals", res_full.n_evals)
print("predicted:", round(res_full.predicted, 2), "| baseline:", round(res_full.baseline_predicted, 2))
print(res_full.best_path["throughput"].round(1).tolist())
by_hand_full = horizon_frame().assign(throughput=[240.0, 240.0, 200.0, 140.0, 200.0] + [240.0] * 7,
                                      heavy_share=0.45)
print("by hand  :", round(float(ts_fit.forecast(horizon=12, new_data=by_hand_full)[".pred"].sum()), 2), "$M")
```

```text
differential_evolution+polish | converged False | n_evals 3610
predicted: 266.29 | baseline: 265.64
[240.0, 240.0, 199.4, 140.0, 192.9, 192.5, 229.8, 236.4, 209.2, 171.7, 198.5, 199.6]
by hand  : 304.81 $M
```

![Monthly throughput from the search on the ARIMA scorer and from the ceiling plan written by hand, with the total margin of each in the legend.](../images/ch87_search_vs_hand.png)

The two paths agree through the turnaround. After May the search drifts between 170 and 237 kb/d where the hand plan holds 240.

The search spent 3,610 evaluations and improved on the flat plan by 0.65 $M (266.29 against 265.64). The ceiling plan written by hand, 240 kb/d wherever the ramp and the turnaround allow and 45% heavy crude throughout, scores 304.81 $M. The search left 38.5 $M on the table and still reported a plan. I did not isolate the cause. The likely one is that random candidate paths break the ramp constraint, so the penalty gives the search little direction until it is near a feasible plan. Keep search-based horizons short, with few levers, and compare the result with a plan you can reason about.

`roll_forward=True` is the other way to score a model that uses its own outcome lags. It predicts each month and writes the prediction into the next month's lag, so the path is scored consistently. A recipe with `step_lag` builds the lag itself, and one row cannot produce a lag, so the call needs `history=`: the trailing raw rows, margin included, from before the horizon. Without it the call refuses:

```python
from py_recipes import recipe

rec = recipe(history, "margin ~ .").step_lag(["margin"], lags=[1])
lag_fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(history)
lag_frame = six.assign(margin=np.nan)
try:
    optimize_path(lag_fit, lag_frame, six_dv, roll_forward=True, seed=1, max_evals=300)
except ValueError as exc:
    print(str(exc))
rolled = optimize_path(lag_fit, lag_frame, six_dv, roll_forward=True, history=history.tail(3),
                       seed=1, max_evals=300)
print(round(rolled.predicted, 2), round(rolled.baseline_predicted, 2))
print(rolled.best_path["throughput"].round(1).tolist())
```

```text
This fit's recipe builds 'margin' lags with step_lag (largest lag 1), and one row cannot produce a lag. Pass history= with at least 1 trailing raw row(s) (outcome included) from before the horizon.
179.31 159.92
[240.0, 240.0, 240.0, 240.0, 240.0, 240.0]
```

At each month the scorer predicts the last row of `history` plus the months so far, with the earlier predictions in `margin`. It never refits `lag_fit`. The total, 179.31 $M, matches a formula fit on an explicit `margin_lag_1` column with the lag chained by hand, which also gives 179.31. The path runs at the 240 kb/d bound in every month, because `six_dv` sets bounds and no constraints, so the outage month and the ramp limit play no part in this run.

## What this chapter did not do

- The plan is bang-bang, at a bound or at a ramp edge, because the model is a straight line in the levers. A real unit has diminishing returns on heavy crude and a coker limit. A squared term moves the problem off `linprog` and onto the search, which Chapter 113 covers, and the long-horizon search problem above applies.
- The forward market inputs are a seasonal average. A plan built on a forward curve with its own uncertainty needs the `quantile` or `cvar` objectives of `optimize_path`, described in Chapter 121.
- A plan from the solver is only as good as the margin model, and a bang-bang plan magnifies a wrong slope. Check the signs of `throughput:crack` and `heavy_share:diff` against engineering before you take a plan to a meeting.

## Summary

- `optimize_path` searches every month of a horizon at once. Here it used two levers over 12 months and a fitted `linear_reg` margin model, and solved exactly with `linprog`.
- The solver's plan earned 337.60 $M against 250.25 $M for the flat plan, an uplift of 87.35 $M.
- A ramp constraint compares consecutive months only. The opening rate has to be encoded with a floor in month 0, and the ramp binds in the months around the turnaround and before the winter cut.
- `fixed=` cannot pin one month. Per-month floor and ceiling columns with linear constraints can, and they keep the exact solver.
- `reduce="sum"` and `"mean"` give the same plan on different scales; `"last"` plans for the final month only.
- `cumulative` bounds the total of the column and says nothing about a running sum.
- A 140 kb/d April turnaround costs 22.21 $M, from 0.0 in January to 32.73 $M in June. Tightening the ramp from no limit to 60 kb/d gives up 10.2 $M, and to 20 kb/d gives up 46.7 $M.
- `scorer="forecast"` scores a time-series margin model but falls back to search (`converged` False), and `roll_forward=True` fails on a real recipe-lag fit.

## Exercises

1. Move the turnaround to January and re-run the base case. Is the plan different from the no-outage plan, and why is the cost 0.00?
2. Set the opening rate to 130 kb/d (`start=130.0`). Which months change, and what happens to the uplift against the flat plan?
3. Raise light crude to 35% with `light_share` in the frame. Which constraint now stops heavy at 35%, and what is the new uplift?
4. Put a cumulative ceiling of 2,300 on throughput and explain why the plan does not change. What is the plan's sum without it?
5. Run the `scorer="forecast"` problem with `n_starts=20, max_evals=6000`. Does `converged` change, and does the result get closer to 175.37?
6. Add `heavy_share` as a second lever in the six-month forecast problem. How many evaluations does the search need before it stops returning the flat plan?
