# Chapter 123: Gas pipeline location spreads

A shipper holds firm transport capacity from a supply hub to two market hubs. Every gas day the shipper picks how much to nominate on each route, and earns the difference between the market price and the supply price, minus the tariff. The catch is that the difference shrinks as more gas arrives. This chapter shows how to turn that into a seven-day nomination plan: what the plan is, why flowing every pipe full is the wrong target, how a ramp limit and a shared receipt point change the plan, and how far the optimiser can be trusted when the problem is nonlinear.

If you build the models, the later sections show the whole pipeline: a spread model per route, a capture model that is concave in flow, `optimize_path` over 14 levers, and an independent check of the result. Several of the library's limits show up on the way, and each one is named where it bites. Chapter 121 covers the `optimize_path` and `optimize_shared` API in full, and this chapter stays with one worked case.

## Learning Objectives

- Fit a location-spread model, read the sign of flow on the spread, and see why that sign alone says "do not flow"
- Fit a capture model that is concave in flow and find the flow where more gas stops paying
- Plan seven days of nominations on two routes with `optimize_path`, under firm-capacity bounds and a shared receipt-point cap
- Add a ramp limit and measure what it costs, with an independent solver as the yardstick
- Say what `objective="quantile"` and `objective="cvar"` do on this problem, and build a risk-aware plan from a quantile model
- Split one day's receipt-point capacity across routes with `optimize_shared`

## The scenario

The data are **synthetic**. They come from a seeded random number generator so every number below can be rerun, and no figure describes a real pipeline, hub or market.

There is one supply hub, S, and two market hubs, A and B. The shipper has 130 kMMBtu/d of firm capacity on route S to A and 100 kMMBtu/d on route S to B. Both routes load at one receipt point on S that passes 170 kMMBtu/d in total, so the two firm capacities add to 230 but the gas that can leave S is 170. The tariff plus fuel is 0.12 $/MMBtu on A and 0.10 on B.

The spread, market price minus supply price, rises on cold days (heating degree days, HDD) and falls as the shipper sends more gas. The generator uses -0.0040 $/MMBtu per kMMBtu/d on A and -0.0055 on B, plus noise. Daily capture is flow times net spread, and kMMBtu times $/MMBtu is $k.

```python
import numpy as np, pandas as pd
from scipy.optimize import minimize
from py_parsnip import linear_reg, quantile_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_path, optimize_shared

rng = np.random.default_rng(88)
n = 600
dates = pd.date_range("2025-01-01", periods=n, freq="D")
season = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 15) / 365.25)
hdd_a = np.clip(14 + 12 * season + rng.normal(0, 3, n), 0, None)   # market A heating degree days
hdd_b = np.clip(12 + 11 * season + rng.normal(0, 3, n), 0, None)   # market B heating degree days
flow_a = rng.uniform(10, 130, n)                                    # kMMBtu/d nominated on route A
flow_b = rng.uniform(10, 100, n)                                    # kMMBtu/d nominated on route B
NOISE = 0.12                                                        # $/MMBtu, day-to-day spread noise
spread_a = 0.55 + 0.030 * hdd_a - 0.0040 * flow_a + rng.normal(0, NOISE, n)   # $/MMBtu, market A minus supply hub
spread_b = 0.42 + 0.035 * hdd_b - 0.0055 * flow_b + rng.normal(0, NOISE, n)
TARIFF_A, TARIFF_B = 0.12, 0.10                                     # $/MMBtu usage charge plus fuel
hist = pd.DataFrame({"date": dates, "hdd_a": hdd_a, "hdd_b": hdd_b, "flow_a": flow_a,
                     "flow_b": flow_b, "spread_a": spread_a, "spread_b": spread_b})
hist["capture"] = flow_a * (spread_a - TARIFF_A) + flow_b * (spread_b - TARIFF_B)   # $k/d

print(hist.shape)
print(hist[["hdd_a", "hdd_b", "flow_a", "flow_b", "spread_a", "spread_b", "capture"]]
      .describe().loc[["min", "mean", "max"]].round(2))
```

```text
(600, 8)
      hdd_a  hdd_b  flow_a  flow_b  spread_a  spread_b  capture
min    0.00   0.00   10.22   10.21     -0.10     -0.38   -31.73
mean  13.57  11.77   69.18   55.12      0.68      0.53    53.63
max   34.31  31.13  129.95   99.93      1.55      1.50   192.32
```

Spreads go negative on some days, as they do in practice when a market is oversupplied. The history has 600 daily rows with flows drawn across each route's full range, which matters: a model can only describe the curve in a region the data visited.

## What the spread model says

Fit one spread model per route. The question for the planner is the sign of flow.

```python
spread_a_fit = workflow().add_formula("spread_a ~ flow_a + hdd_a").add_model(linear_reg()).fit(hist)
spread_b_fit = workflow().add_formula("spread_b ~ flow_b + hdd_b").add_model(linear_reg()).fit(hist)
for name, sfit in [("A", spread_a_fit), ("B", spread_b_fit)]:
    coefs = sfit.extract_outputs()[1].set_index("variable")
    print(name, coefs.loc[:, ["coefficient", "std_error", "p_value"]].round(4).to_string())

widest = optimize_inputs(spread_a_fit, {"flow_a": 65.0, "hdd_a": 21.0}, {"flow_a": (10, 130)},
                         expected_signs={"flow_a": -1})
print(widest.method, widest.best_inputs, round(widest.predicted, 3), round(widest.baseline_predicted, 3))
print(widest.sign_check.round(2).to_string())
```

```text
A            coefficient  std_error  p_value
variable                                  
Intercept       0.5369     0.0130      0.0
flow_a         -0.0040     0.0001      0.0
hdd_a           0.0307     0.0005      0.0
B            coefficient  std_error  p_value
variable                                  
Intercept       0.4350     0.0137      0.0
flow_b         -0.0058     0.0002      0.0
hdd_b           0.0353     0.0006      0.0
monotone_bound {'flow_a': 10.0} 1.141 0.921
  variable  baseline  recommended  expected_sign  direction  contradicts
0   flow_a      65.0         10.0             -1         -1        False
```

Both flow coefficients are negative and tightly estimated (0.0040 on A against a standard error of 0.0001), close to the generator's values (-0.0040 and -0.0055). That is the sign [Chapter 116](59-optimisation-expected-signs.md) asks you to declare before you trust a fit: more gas, narrower spread, expected sign -1.

The last lines show what happens if you hand that sign to the optimiser with the spread as the outcome. It takes the one-lever `monotone_bound` shortcut and recommends the lowest flow, 10, because the spread is widest when almost nothing flows. The shipper does not earn the spread, though. The shipper earns the spread times the volume, and the sign on the spread says nothing about where that product peaks.

Figure 1 shows the spread forecast for the seven days ahead at three nomination levels. The horizon has a cold snap in the middle, which lifts the spread on both routes. Sending more gas pulls every line down toward the tariff.

![Predicted spread per route over the seven-day horizon at three nomination levels, with the tariff drawn as a dashed line](../images/ch88_spread_forecast.png)

*Figure 1. Predicted spread for each route at three flows. The gap between the lines and the tariff is the net margin per MMBtu, and it shrinks as flow grows.*

## Capture is concave in flow

To maximise volume times spread, model the product directly. `capture` is the day's net value from both routes, and the formula gives each route a flow term, a squared flow term and a flow-by-HDD term. The squared term is what lets the model bend.

```python
formula = ("capture ~ flow_a + I(flow_a**2) + flow_b + I(flow_b**2)"
           " + I(flow_a*hdd_a) + I(flow_b*hdd_b)")
capture_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(hist)
print(capture_fit.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_string())

H = 7
t = np.arange(H)
cold_snap = 8 + 16 * np.exp(-0.5 * ((t - 3) / 1.6) ** 2)
template = pd.DataFrame({
    "date": pd.date_range("2026-09-01", periods=H),
    "hdd_a": cold_snap + rng.normal(0, 0.8, H),          # weather forecast, market A
    "hdd_b": 0.9 * cold_snap + rng.normal(0, 0.8, H),    # weather forecast, market B
    "flow_a": 65.0, "flow_b": 50.0})                     # the flat nominations we start from
print(template.round(1).to_string(index=False))

def weekly_value(fa, fb, model=None):
    """Predicted value of a plan: the model's .pred summed over the horizon."""
    plan = template.assign(flow_a=np.asarray(fa, float), flow_b=np.asarray(fb, float))
    return float((model or capture_fit).predict(plan)[".pred"].sum())

FIRM_A, FIRM_B, RECEIPT = 130.0, 100.0, 170.0     # kMMBtu/d: firm capacity per route, shared receipt point

def curve(route, hdd, grid):
    """Predicted daily capture as one route's flow moves along `grid`, the other route held."""
    if route == "A":
        day = pd.DataFrame({"flow_a": grid, "flow_b": 50.0, "hdd_a": hdd, "hdd_b": 15.0})
    else:
        day = pd.DataFrame({"flow_a": 65.0, "flow_b": grid, "hdd_a": 15.0, "hdd_b": hdd})
    return capture_fit.predict(day)[".pred"].to_numpy()

rows = []
for route, firm in (("A", FIRM_A), ("B", FIRM_B)):
    grid = np.arange(10.0, firm + 0.5, 1.0)
    for hdd in (10.0, 16.0, 22.0):
        value = curve(route, hdd, grid)
        k = int(np.argmax(value))
        rows.append({"route": route, "hdd": hdd, "peak_flow": grid[k],
                     "gain_over_10": value[k] - value[0], "loss_at_firm": value[k] - value[-1]})
print(pd.DataFrame(rows).round(1).to_string(index=False))
```

```text
variable
Intercept            2.9407
flow_a               0.3959
I(flow_a ** 2)      -0.0037
flow_b               0.2525
I(flow_b ** 2)      -0.0056
I(flow_a * hdd_a)    0.0295
I(flow_b * hdd_b)    0.0378
      date  hdd_a  hdd_b  flow_a  flow_b
2026-09-01   10.5   10.4    65.0    50.0
2026-09-02   15.0   11.5    65.0    50.0
2026-09-03   21.2   19.6    65.0    50.0
2026-09-04   22.4   21.0    65.0    50.0
2026-09-05   20.6   19.4    65.0    50.0
2026-09-06   14.2   13.3    65.0    50.0
2026-09-07   10.2    9.3    65.0    50.0
route  hdd  peak_flow  gain_over_10  loss_at_firm
    A 10.0       94.0          26.0           4.7
    A 16.0      118.0          43.0           0.5
    A 22.0      130.0          63.7           0.0
    B 10.0       56.0          11.9          11.0
    B 16.0       76.0          24.5           3.3
    B 22.0       96.0          41.8           0.1
```

The squared coefficients are negative on both routes (-0.0037 and -0.0056), so the fitted capture curve rises, peaks and falls. The last table finds each peak on a grid. On a mild day, 10 HDD, route A peaks at 94 kMMBtu/d and route B at 56. Running A at its firm 130 on such a day gives up 4.7 $k/d compared with the peak, and running B at its firm 100 gives up 11.0. On a 22 HDD day route A peaks at its firm 130 and route B at 96, four under its firm 100, so the loss from flowing full is 0.0 and 0.1. Firm capacity is a ceiling, and on mild days the best flow sits well under it.

![Predicted daily capture against nominated flow for each route at three weather levels, with firm capacity as a dashed line and the peak marked](../images/ch88_capture_curve.png)

*Figure 2. Predicted daily capture against flow. Each curve peaks, and the peak moves right as the day gets colder. On a mild day the firm limit sits past the peak.*

This model is not linear in the levers, and that decides how `optimize_path` solves it. The exact linear-programming route only applies to a `linear_reg` whose prediction is affine in the levers. A squared term breaks that, so the search below is differential evolution with a local polish. Differential evolution is a heuristic, and the rest of the chapter measures how far to trust it.

## A seven-day plan under capacity

The levers are `flow_a` and `flow_b` on each of the seven days, 14 in all. Each lever is bounded by its route's firm capacity, with a floor of 10 kMMBtu/d, the smallest nomination the pipeline schedules in this scenario. A linear constraint on the sum of the two flows caps the receipt point, and it applies to every day, so seven separate limits.

The baseline is the flat 65 and 50 already sitting in the `template` frame. Two other plans give the comparison: the same flat nominations, and "full capacity", which fills both routes to their firm limits and scales them down pro rata to fit the receipt point.

```python
levers = {"flow_a": (10, FIRM_A), "flow_b": (10, FIRM_B)}
shared_cap = [{"coef": {"flow_a": 1.0, "flow_b": 1.0}, "ub": RECEIPT}]
BUDGET = dict(seed=1, n_starts=15, max_evals=14 * 15 * 57)

pro_rata = (FIRM_A * RECEIPT / (FIRM_A + FIRM_B), FIRM_B * RECEIPT / (FIRM_A + FIRM_B))
print("flat 65/50      ", round(weekly_value(65.0, 50.0), 1))
print("full capacity   ", [round(v, 1) for v in pro_rata], round(weekly_value(pro_rata[0], pro_rata[1]), 1))

point = optimize_path(capture_fit, template, levers, constraints=shared_cap,
                      expected_signs={"flow_a": 1, "flow_b": 1}, **BUDGET)
plan = point.best_path[["date", "hdd_a", "hdd_b", "flow_a", "flow_b"]].copy()
plan["total"] = plan["flow_a"] + plan["flow_b"]
print(plan.round(1).to_string(index=False))
print(point.method, "converged:", point.converged, "evals:", point.n_evals)
print("predicted", round(point.predicted, 1), "baseline", round(point.baseline_predicted, 1),
      "improvement", round(point.improvement, 1))
print(point.sign_check.round(1).to_string(index=False))
```

```text
flat 65/50       497.8
full capacity    [96.1, 73.9] 579.5
      date  hdd_a  hdd_b  flow_a  flow_b  total
2026-09-01   10.5   10.4   100.1    59.8  160.0
2026-09-02   15.0   11.5   105.1    62.4  167.5
2026-09-03   21.2   19.6   113.2    56.8  170.0
2026-09-04   22.4   21.0    96.5    73.4  169.9
2026-09-05   20.6   19.4    97.0    72.6  169.6
2026-09-06   14.2   13.3   104.2    65.1  169.4
2026-09-07   10.2    9.3    94.2    51.8  146.0
differential_evolution+polish converged: False evals: 12692
predicted 586.2 baseline 497.8 improvement 88.4
variable  baseline  recommended  expected_sign  direction  contradicts
  flow_a      65.0        100.1              1          1        False
  flow_b      50.0         59.8              1          1        False
```

The flat plan is worth 497.8 $k for the week. Filling both pipes pro rata is worth 579.5. The solver's plan is worth 586.2, which is 88.4 above the flat plan and 6.7 above full capacity. The sign check passes: the plan moves both flows up from the baseline, which is the direction declared. Treat that declaration with care here. The sign check compares only the first day's levers with their baseline, and a `+1` on capture holds only below the peak. The fitted curve turns over above the peak, so on a mild day the right move can be to cut flow, and the declared sign would then flag a correct plan.

The totals show where the constraints bind. On the four coldest days the total sits within 0.6 of the 170 receipt limit, and on the mild days 1 and 7 it stays at 160 and 146, below the limit, because the best flow there is below the cap. That is the concave curve at work. Full capacity ignores it.

`converged` is `False`, and the reason is specific. Differential evolution stopped on its generation limit instead of meeting its tolerance, so the solver did not report success. The plan itself is feasible, as the totals show. The next block checks how good it is.

![Stacked bars of the solver's nominations on routes A and B for each day, with the shared receipt-point limit and the sum of firm capacities as horizontal lines](../images/ch88_flow_path.png)

*Figure 3. Nominations from the solver. The bars reach the 170 receipt-point line on the cold days and fall short of it on the mild days. The sum of the firm capacities is far above both.*

## Checking the search against an independent solver

A heuristic search should be checked, and here a check is cheap. SLSQP is a gradient method that handles a smooth concave problem with linear constraints well. It runs on the same fitted model through `predict`, so it is a second opinion on the same objective and uses the same model.

```python
def reference_plan(model, ramp_a=None, ramp_b=None):
    """SLSQP on the same fitted model, as an independent check on the heuristic search."""
    def frame(x):
        return template.assign(flow_a=x[:H], flow_b=x[H:])
    cons = [{"type": "ineq", "fun": lambda x: RECEIPT - x[:H] - x[H:]}]
    for limit, lo in ((ramp_a, 0), (ramp_b, H)):
        if limit is not None:
            for i in range(1, H):
                cons.append({"type": "ineq", "fun": lambda x, i=i, lo=lo: limit - (x[lo + i] - x[lo + i - 1])})
                cons.append({"type": "ineq", "fun": lambda x, i=i, lo=lo: limit + (x[lo + i] - x[lo + i - 1])})
    out = minimize(lambda x: -model.predict(frame(x))[".pred"].sum(), np.r_[np.full(H, 65.0), np.full(H, 50.0)],
                   method="SLSQP", bounds=[(10, FIRM_A)] * H + [(10, FIRM_B)] * H, constraints=cons)
    return out.x[:H], out.x[H:], -out.fun

ref_a, ref_b, ref_value = reference_plan(capture_fit)
print("SLSQP reference   ", round(ref_value, 1))
print("optimize_path     ", round(point.predicted, 1), f"({100 * point.predicted / ref_value:.2f}% of reference)")
print("reference flow_a  ", ref_a.round(1))
print("path flow_a       ", point.best_path["flow_a"].to_numpy().round(1))
print("reference flow_b  ", ref_b.round(1))
print("path flow_b       ", point.best_path["flow_b"].to_numpy().round(1))
```

```text
SLSQP reference    588.3
optimize_path      586.2 (99.64% of reference)
reference flow_a   [ 96.  111.2 104.5 103.7 104.  106.3  94.9]
path flow_a        [100.1 105.1 113.2  96.5  97.  104.2  94.2]
reference flow_b   [57.3 58.8 65.5 66.3 66.  63.7 53.3]
path flow_b        [59.8 62.4 56.8 73.4 72.6 65.1 51.8]
```

![Nominations on route A, route B and their total for each day, from optimize_path and from the SLSQP reference solve.](../images/ch88_search_vs_slsqp.png)

*Figure 3a. The search against the SLSQP reference. The totals follow the receipt-point limit closely. The split between the routes is where the two disagree.*

`optimize_path` reaches 99.64% of the reference value. The week's total is right, and the split is rougher. On day 3 the search puts 113.2 on A and 56.8 on B, where the reference has 104.5 and 65.5. The receipt point pins the total, and the value is nearly flat along the line that splits it between the routes (the whole gap to the reference is 2.1 $k), so the search wanders along it. Read the daily split of a heuristic plan as approximate, and read the totals and the weekly value as the result.

## A ramp limit on nominations

Pipelines limit how fast a nomination can change from one gas day to the next. A ramp constraint says `|x[t] - x[t-1]| <= max_delta` on one column. Here A may move by 8 kMMBtu/d per day and B by 5.

```python
RAMP_A, RAMP_B = 8.0, 5.0       # kMMBtu/d the nomination may change between consecutive gas days
ramp_rules = [{"type": "ramp", "column": "flow_a", "max_delta": RAMP_A},
              {"type": "ramp", "column": "flow_b", "max_delta": RAMP_B}]
ramped = optimize_path(capture_fit, template, levers, constraints=shared_cap + ramp_rules, **BUDGET)
print(ramped.best_path[["date", "flow_a", "flow_b"]].round(1).to_string(index=False))
print("largest day-to-day change:", ramped.best_path[["flow_a", "flow_b"]].diff().abs().max().round(2).to_dict())
print("unramped plan, largest change:", point.best_path[["flow_a", "flow_b"]].diff().abs().max().round(2).to_dict())
print("predicted", round(ramped.predicted, 1), "unramped", round(point.predicted, 1))
ref_ra, ref_rb, ref_rvalue = reference_plan(capture_fit, RAMP_A, RAMP_B)
print("SLSQP reference, no ramp", round(ref_value, 1), "with ramp", round(ref_rvalue, 1))
```

```text
      date  flow_a  flow_b
2026-09-01    92.2    55.5
2026-09-02    95.0    60.4
2026-09-03   102.8    63.1
2026-09-04   108.7    61.2
2026-09-05   104.0    65.8
2026-09-06   100.5    61.4
2026-09-07    94.2    58.1
largest day-to-day change: {'flow_a': 7.81, 'flow_b': 4.93}
unramped plan, largest change: {'flow_a': 16.69, 'flow_b': 16.65}
predicted 585.0 unramped 586.2
SLSQP reference, no ramp 588.3 with ramp 587.7
```

The unramped plan swings by up to 16.7 kMMBtu/d between days, partly real response to the cold snap and partly search noise. The ramped plan stays inside 8 and 5, and builds toward the peak on day 4 instead of jumping. Its value is 585.0 against 586.2.

Do not read that 1.2 as the price of the ramp limit. The reference solver gives 588.3 without the ramp and 587.7 with it, so the ramp costs 0.6 $k over the week, because the weather builds slowly enough for a ramping plan to keep up. The 1.2 difference between the two heuristic runs is search noise of the same size as the effect. When the effect you want is smaller than the search error, take it from a method that is exact on the problem.

![Nominations on each route with and without a ramp limit, against the flat nomination](../images/ch88_ramp_limit.png)

*Figure 4. Nominations with and without the ramp limit. The ramped path is smoother and tracks the cold snap with a lag.*

The population size matters more than it looks. Same problem, same ramp, but a smaller population with a comparable evaluation budget:

```python
small = optimize_path(capture_fit, template, levers, constraints=shared_cap + ramp_rules,
                      seed=1, n_starts=8, max_evals=14 * 8 * 100)
print("n_starts=8 :", round(small.predicted, 1))
print("n_starts=15:", round(ramped.predicted, 1))
print("SLSQP      :", round(ref_rvalue, 1))
```

```text
n_starts=8 : 535.6
n_starts=15: 585.0
SLSQP      : 587.7
```

With `n_starts=8` the search stopped at 535.6, 9% under the reference, with no warning beyond `converged=False`. Ramp constraints cut the feasible region into a thin tube around the diagonal, and a small population does not find its way along it. Compare any path result against an independent solve before you act on it, and raise `n_starts` first when the two disagree.

The `cumulative` constraint is the other path rule. It bounds the sum of one column over the whole horizon and ignores any running total. A take-or-pay commitment on route B reads `{"type": "cumulative", "column": "flow_b", "lb": ...}`. Both path rules act on a lever column, so they act on total flow only when total flow is a lever. This chapter does not run a cumulative constraint.

## Risk-aware plans

The point plan treats the capture model's mean as the outcome. A shipper who worries about a bad week wants something that guards the downside. `optimize_path` has two objectives for that, and neither does the job here.

```python
try:
    optimize_path(capture_fit, template, levers, objective="quantile", quantile=0.1,
                  constraints=shared_cap, max_evals=200)
except ValueError as err:
    print(str(err).split("ValueError: ")[-1])

tail = optimize_path(capture_fit, template, levers, objective="cvar", alpha=0.3,
                     constraints=shared_cap, seed=1, n_starts=4, max_evals=14 * 4 * 10)
print(tail.best_path[["flow_a", "flow_b"]].agg(["min", "max"]).round(1).to_string())
print("cvar predicted", round(tail.predicted, 1), "baseline", round(tail.baseline_predicted, 1),
      "improvement", round(tail.improvement, 1))
print("mean-model value of that plan", round(weekly_value(tail.best_path["flow_a"], tail.best_path["flow_b"]), 1))
```

```text
objective='quantile' requires a column for quantile=0.1. Supply quantile predictions (for example '.pred_quantile_0.1'); py_optimize does not invent them.
     flow_a  flow_b
min    10.0    10.0
max    10.0    10.0
cvar predicted 15.9 baseline 54.1 improvement 38.1
mean-model value of that plan 132.6
```

`objective="quantile"` needs a prediction column named like `.pred_quantile_0.1`, and a `predict` call on this workflow only returns `.pred`. The library refuses and says it does not invent the column.

`objective="cvar"` runs, but the result is the opposite of what a shipper wants. The design note (`docs/design/optimisation.md`) scores CVaR as `objective_score(cvar, "minimize")`, so the search minimises the average of the lowest `ceil(alpha * 7)` = 3 daily predictions. On a value-valued outcome that drives every flow to the 10 kMMBtu/d floor. The library reports an improvement of 38.1, because lowering the tail counts as a gain under minimise, while the weekly value of that plan is 132.6 against 586.2 for the point plan. The interval route, `scorer="forecast"` with `conf_level`, needs interval columns from `fit.forecast`. For a regression workflow those come from a conformal backend (the `mapie` package), which was not installed when this chapter was built, so that route is not shown here.

What does work is a quantile model. Fit `quantile_reg(quantile=0.1)` with the same formula, so its prediction is the 10th percentile of daily capture, and maximise its `.pred`. This plan is a risk-aware plan. To judge it, replay the synthetic process: because the data are synthetic, the true spread coefficients are known, so the realised weekly capture of any plan can be simulated with 20,000 draws of spread noise.

```python
q10_fit = (workflow().add_formula(formula).add_model(quantile_reg(quantile=0.1)).fit(hist))
cautious = optimize_path(q10_fit, template, levers, constraints=shared_cap, **BUDGET)

def replay(fa, fb, draws=20000, seed=5):
    """Replay the synthetic process: realised weekly capture for a plan, with spread noise."""
    gen = np.random.default_rng(seed)
    fa, fb = np.asarray(fa, float), np.asarray(fb, float)
    mean = (fa * (0.55 + 0.030 * template.hdd_a - 0.0040 * fa - TARIFF_A)
            + fb * (0.42 + 0.035 * template.hdd_b - 0.0055 * fb - TARIFF_B)).sum()
    noise = (gen.normal(0, NOISE, (draws, H)) * fa).sum(1) + (gen.normal(0, NOISE, (draws, H)) * fb).sum(1)
    return mean + noise

rows = []
for label, res in [("point plan", point), ("risk-aware plan", cautious)]:
    fa, fb = res.best_path["flow_a"], res.best_path["flow_b"]
    sim = replay(fa, fb)
    rows.append({"plan": label, "flow_a_total": fa.sum(), "flow_b_total": fb.sum(),
                 "mean_model": weekly_value(fa, fb), "q10_model": weekly_value(fa, fb, q10_fit),
                 "replay_mean": sim.mean(), "replay_p10": np.percentile(sim, 10)})
print(pd.DataFrame(rows).set_index("plan").round(1).T.to_string())
```

```text
plan          point plan  risk-aware plan
flow_a_total       710.4            643.7
flow_b_total       442.1            425.4
mean_model         586.2            581.5
q10_model          464.2            467.9
replay_mean        587.2            582.8
replay_p10         538.3            537.4
```

The risk-aware plan sends 9% less gas on A (643.7 against 710.4). It gives up 4.7 of model mean value (581.5 against 586.2) and 4.4 of replayed mean (582.8 against 587.2). On the quantile model's own scale it wins by 3.7 (467.9 against 464.2), and in the replay its 10th percentile is 537.4 against 538.3 for the point plan. It does not protect the week.

The cause is the tail it chose. A daily 10th percentile prices every day as a bad day. In the replay the daily shocks are independent, so seven days add up to a weekly tail much narrower than seven bad days, and the per-day haircut over-trims. A model of the weekly total would give a different answer, and `optimize_path` has no objective that scores a simulated distribution of weeks. A risk-aware plan needs a replay like this one to prove it helps. Without the replay it is a guess.

![Left: nominations from the point plan and the risk-aware plan on each route. Right: histograms of replayed weekly capture for the two plans with the 10th percentile marked](../images/ch88_point_vs_risk.png)

*Figure 5. Point plan against risk-aware plan. The risk-aware plan flows less on route A, and the replayed weekly distributions and their 10th percentiles almost coincide.*

## Sharing the receipt point across routes

So far one model carried both routes, and the shared limit was a linear constraint on two lever columns. When each route has its own fitted model, a nested fit, `optimize_shared` splits a shared budget across the groups.

```python
long = pd.concat([
    pd.DataFrame({"date": hist.date, "route": "A", "flow": hist.flow_a, "hdd": hist.hdd_a,
                  "capture": hist.flow_a * (hist.spread_a - TARIFF_A)}),
    pd.DataFrame({"date": hist.date, "route": "B", "flow": hist.flow_b, "hdd": hist.hdd_b,
                  "capture": hist.flow_b * (hist.spread_b - TARIFF_B)})], ignore_index=True)
route_fit = (workflow().add_formula("capture ~ flow + I(flow**2) + I(flow*hdd)")
             .add_model(linear_reg()).fit_nested(long, group_col="route"))
print(sorted(route_fit.group_fits))

cold_day = {"flow": 65.0, "hdd": 21.0}      # one baseline row: both routes see this weather
split = optimize_shared(route_fit, cold_day, {"flow": (10, 130)},
                        shared_constraints=[{"coef": {"flow": 1.0}, "ub": RECEIPT}], seed=1)
print(split.by_group[["group", "variable", "value", "predicted", "baseline_predicted"]].round(1).to_string(index=False))
print(split.method, "converged:", split.converged, "sum of flows:", round(split.by_group["value"].sum(), 1))
```

```text
['A', 'B']
group variable  value  predicted  baseline_predicted
    A     flow  101.9       66.8                51.6
    B     flow   68.1       46.9                46.0
differential_evolution+polish converged: False sum of flows: 170.0
```

![Predicted daily capture against flow for route A and route B on a 21 HDD day, with the optimiser's share of the 170 kMMBtu/d receipt cap marked on each curve.](../images/ch88_shared_split.png)

*Figure 5a. The shared split on a cold day. Route A takes the larger share because its curve is still rising where route B's is flattening.*

The long frame has one group per route and the formula uses one `flow` and one `hdd`. `optimize_shared` searches one day, so the call takes a single baseline row, a cold day at 21 HDD, and a shared constraint that sums `flow` across groups to at most 170. It returns A at 101.9 and B at 68.1, summing to 170.0, which sits within 3 of the reference solver's split on the cold days of the path plan (104.5 and 65.5 on day 3). The search is more precise here because it has two levers instead of fourteen. Three limits of the function show up in this call. It handles one day, with no path across time. The bounds, `fixed` values and the baseline row are shared by all groups, so both routes carry the bound `(10, 130)` and one HDD value, and B's firm capacity of 100 is not enforced by the call. Here B's answer stays under 100. And `optimize_shared` maximises the unweighted mean of the group predictions, so a steeper route can take the whole budget.

## What to take away

For the planner:

- Do not nominate to firm capacity. On a mild day the peak of capture sits well under the limit, and a shared receipt point means the pipes cannot all run full anyway.
- A sign on the spread (narrows as flow rises) and a sign on the capture (rises, then falls) say different things. Declare the one that matches the outcome you maximise.
- Treat a risk-aware plan as unproven until a replay of the weekly outcome says it helps.

For the modeller:

- A concave response with a ramp or receipt limit leaves `optimize_path` on differential evolution. The result was 99.64% of an independent solver without a ramp, 99.5% with `n_starts=15`, and 91% with `n_starts=8`. Check against SLSQP on the same fit.
- `objective="quantile"` needs quantile columns that `predict` does not return, and `objective="cvar"` minimises the lower-tail mean, which is the wrong direction for a value outcome. Use a quantile model as the outcome, and judge the plan by replay.
- `optimize_shared` is for one day with shared bounds and one baseline row. Per-route bounds and per-route context are not expressible in the call.

Sibling chapters: Chapter 121 for the path API, [Chapter 112](57-optimisation-constraints.md) for constraints, [Chapter 116](59-optimisation-expected-signs.md) for sign checks, [Chapter 117](60-optimisation-nested-groups.md) for nested groups, and [Chapter 96](53-commodity-signals-refinery-and-gas.md) for how a fair-value gap on gas shows up as a signal.
