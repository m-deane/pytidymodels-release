# Chapter 124: Gas storage injection and withdrawal

You run a gas storage field and you decide, month by month, whether to inject or withdraw. Gas is cheap in summer and dear in winter, so the plan is to buy in summer, hold it, and sell in winter. The spread between the two seasons is the value on the table. This chapter prices a 12-month plan against a forward curve and compares it with the rule of thumb most desks start from, which is to inject April to October and withdraw November to March. It also shows which of your physical limits the library can hold exactly, and which one it cannot.

If you build the model, the chapter is a worked test of the path constraints on a problem where the answer is easy to check. Storage is a running balance, and `py_optimize` has no running-balance constraint. The chapter shows what the `cumulative` constraint really bounds, why that is not enough, and a change of variable that gets every month's inventory inside its limits exactly. It records the cost of that change. Chapter 121 is the API reference for `optimize_path`; this chapter is a case study and does not repeat it.

## Learning Objectives

- Fit a price model and a margin model on monthly history, and plan a 12-month storage plan against the forward curve
- Explain why the objective is a fitted margin model, and why that choice makes the problem exactly solvable
- State what `{"type": "cumulative"}` bounds: the total of the column, not the running sum
- Hold inventory inside its minimum and maximum in every month by making the stock level the lever
- Set an end-of-horizon inventory target, and read what it costs
- Use a ramp constraint on month-to-month rate changes, and know which formulation it fits
- Compare a solver plan with a naive seasonal plan, and read how margin moves with working-gas capacity

## The scenario

Everything here is **synthetic**. The price history comes from a seeded generator, so every number can be rerun, and none of it describes a real field or market. Prices are in $/MMBtu. Volumes are in TBtu (one TBtu is a trillion Btu, about a million MMBtu). So one TBtu bought at $3 and sold at $5 earns $2M.

The field is small. It holds 25 TBtu at the start of January and must hold 25 TBtu again at the end of December, so the plan cannot just sell the opening stock. Working gas tops out at 55 TBtu, and the stock may not fall below 10 TBtu, the cushion gas that holds the reservoir pressure. The field can inject or withdraw at most 15 TBtu in a month.

The first block builds ten years of monthly prices and fits a price model, with the price as the outcome. The model has two seasonal harmonics and a trend. Its forecast for 2026 is the forward curve that every plan below is scored on.

```python
import warnings
import numpy as np
import pandas as pd
from py_optimize import optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

warnings.filterwarnings("ignore")

rng = np.random.default_rng(89)
n = 120                                              # ten years of monthly history
dates = pd.date_range("2016-01-01", periods=n, freq="MS")
month = dates.month.to_numpy()
t = np.arange(n)
seasonal = 3.3 + 0.95 * np.cos(2 * np.pi * (month - 1) / 12) + 0.25 * np.cos(4 * np.pi * (month - 1) / 12)
price = seasonal + 0.004 * t + rng.normal(0, 0.22, n)          # $/MMBtu: dear in winter, cheap in summer


def calendar(d, t0):
    m = d.month.to_numpy()
    return pd.DataFrame({"date": d, "s1": np.sin(2 * np.pi * m / 12), "c1": np.cos(2 * np.pi * m / 12),
                         "s2": np.sin(4 * np.pi * m / 12), "c2": np.cos(4 * np.pi * m / 12),
                         "t": np.arange(t0, t0 + len(d))})


hist = calendar(dates, 0).assign(price=price)
price_fit = workflow().add_formula("price ~ s1 + c1 + s2 + c2 + t").add_model(linear_reg()).fit(hist)

H = 12
fdates = pd.date_range("2026-01-01", periods=H, freq="MS")
fut = calendar(fdates, n)
fut["price"] = price_fit.predict(fut)[".pred"].to_numpy()          # the forward curve the plan is scored on
print("price model in-sample RMSE ($/MMBtu):",
      round(float(np.sqrt(np.mean((hist["price"] - price_fit.predict(hist)[".pred"]) ** 2))), 3))
print(fut.assign(month=fut["date"].dt.strftime("%b"))[["month", "price"]].round(2).T.to_string(header=False))
print("summer low (Jun-Aug mean):", round(float(fut["price"].iloc[5:8].mean()), 2),
      "| winter high (Dec-Feb mean):", round(float(fut["price"].iloc[[11, 0, 1]].mean()), 2))
```

```text
price model in-sample RMSE ($/MMBtu): 0.199
month   Jan   Feb   Mar   Apr  May   Jun   Jul   Aug   Sep   Oct   Nov   Dec
price  5.08  4.84  4.22  3.58  3.2  3.11  3.14  3.17  3.28  3.62  4.22  4.84
summer low (Jun-Aug mean): 3.14 | winter high (Dec-Feb mean): 4.92
```


The curve falls from 5.08 in January to 3.11 in June and climbs back to 4.84 in December. The summer low averages 3.14 and the winter high 4.92, a seasonal spread of 1.78 $/MMBtu. The in-sample RMSE of 0.199 sits just under the generator's own noise of 0.22, so the fit is not hiding a large miss.

![Synthetic gas prices by delivery month: ten grey historical years and the fitted 2026 forward curve, low in summer and high in winter](../images/ch89_forward_curve.png)

Treat this curve as the forward curve, taken as given: the plan is worth what the market will pay for gas at those prices. A real desk would use the traded curve here, and the model supplies only a seasonal shape and offers no market view. This chapter values the plan at those prices only. It does not value the option to re-plan when prices move, which is the extrinsic value of storage, and it is outside what one `optimize_path` call can see.

## Choosing the objective

`optimize_path` scores each candidate path by the predictions of a fitted model. Its objectives are `maximize`, `minimize`, `target`, `quantile` and `cvar`, and `reduce` turns the monthly predictions into one number. There is no argument that takes your own objective function. The margin you care about is `sum(-injection * price)`, so you need a fitted model whose prediction is that margin.

Here the model is fitted on the operator's own history. Each past month has the price, the net injection the operator chose, and the cash margin that followed. The interaction `injection:price` carries the physics: each TBtu injected costs the price, and each TBtu withdrawn earns it. The model has to learn that, and it is checked on a held-out year before it is refitted on all ten.

```python
inj_hist = rng.uniform(-18, 14, n)                    # what the operator actually injected, TBtu
margin = -inj_hist * price + rng.normal(0, 1.0, n)    # realised cash margin, $M
flow = hist.assign(injection=inj_hist, margin=margin)
flow_formula = "margin ~ injection + price + injection:price"
chk = workflow().add_formula(flow_formula).add_model(linear_reg()).fit(flow.iloc[:108])
err = flow.iloc[108:]["margin"].to_numpy() - chk.predict(flow.iloc[108:])[".pred"].to_numpy()
print("holdout RMSE, last 12 months ($M):", round(float(np.sqrt(np.mean(err ** 2))), 2))
flow_fit = workflow().add_formula(flow_formula).add_model(linear_reg()).fit(flow)
print(flow_fit.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_string())
```

```text
holdout RMSE, last 12 months ($M): 1.05
variable
Intercept          0.3707
injection         -0.0033
price             -0.0707
injection:price   -0.9974
```


The hold-out RMSE of 1.05 $M is close to the generator's noise of 1.0. The `injection:price` coefficient is -0.9974, against -1 in the generator, and the other two terms are small. The prediction is a straight line in `injection`, with a slope of about minus the price. A prediction that is affine in the lever is solved exactly by `linprog` and needs no search, which Chapter 113 explains. The whole chapter relies on that. A callable objective, or a margin with a fee on `|injection|`, would break it.

## The first plan: net injection as the lever

Take net injection as the lever: positive for injection and negative for withdrawal. The rate limits are its bounds, `(-15, 15)`. The end-of-horizon target, 25 TBtu in and 25 TBtu out, means the 12 injections must add up to zero, which is a `cumulative` constraint with `lb` and `ub` both 0. The month-to-month change in rate is limited by a `ramp`: the injection may not move by more than 10 TBtu between consecutive months, because switching a field from full withdrawal to full injection overnight is not something the compressors do.

```python
S, CAP, MINI, RATE = 25.0, 55.0, 10.0, 15.0           # TBtu start/end stock, working-gas top, cushion, rate
plan_a = fut.assign(injection=0.0)                    # do-nothing baseline for the flow lever
dv_a = {"injection": (-RATE, RATE)}                   # withdraw up to 15, inject up to 15 TBtu a month
ramp_a = {"type": "ramp", "column": "injection", "max_delta": 10.0}
end_a = {"type": "cumulative", "column": "injection", "lb": 0.0, "ub": 0.0}    # end stock = start stock
res_a = optimize_path(flow_fit, plan_a, dv_a, constraints=[ramp_a, end_a], seed=1)
x_a = res_a.best_path["injection"].to_numpy()
inv_a = S + np.cumsum(x_a)
print(res_a.method, "| converged", res_a.converged, "| cash margin vs holding ($M):", round(res_a.improvement, 2))
print("injection:", x_a.round(1).tolist())
print("inventory:", inv_a.round(1).tolist())
print(f"peak {inv_a.max():.1f} against capacity {CAP}; low {inv_a.min():.1f} against minimum {MINI}")
```

```text
linprog | converged True | cash margin vs holding ($M): 100.11
injection: [-15.0, -15.0, -5.0, 5.0, 15.0, 15.0, 15.0, 15.0, 5.0, -5.0, -15.0, -15.0]
inventory: [10.0, -5.0, -10.0, -5.0, 10.0, 25.0, 40.0, 55.0, 60.0, 55.0, 40.0, 25.0]
peak 60.0 against capacity 55.0; low -10.0 against minimum 10.0
```


The solver is `linprog`, converged, and the plan is worth 100.11 $M against doing nothing. It does what the forward curve says. It withdraws in January and February at the full 15 TBtu, injects 15 TBtu a month from May to August, and withdraws again in November and December. Every step between months is at most 10 TBtu, so the ramp limit holds.

The plan is not feasible. The stock goes to -10 TBtu in March, which means selling gas that is not in the ground, and it peaks at 60 TBtu in September against a capacity of 55. The 100.11 $M is the value of a plan no field can run. The library did not fail. Nothing in the call told it about inventory.

## What `cumulative` bounds

The `cumulative` constraint looks like the missing tool, and the name suggests a running balance. Read `_cumulative_violation` in `py_optimize/constraints.py`: it sums the column once, over the whole path, and compares that one number with `lb` and `ub`. It does not look at the sum up to month 3, or month 4. It bounds the total.

The next block proves it with two plans that have very different inventories and the same total of zero.

```python
from py_optimize.constraints import parse_path_constraints, path_violation

frame = plan_a.assign(injection=[5.0] * 6 + [-5.0] * 6)      # +30 early, -30 late: total 0
bad = plan_a.assign(injection=[-9.0] * 6 + [9.0] * 6)        # draws 54 TBtu out first: total 0
end = parse_path_constraints([end_a])
print("violation, inject-then-withdraw:", path_violation(frame, [], [], end))
print("violation, withdraw-then-inject:", path_violation(bad, [], [], end))
print("inventory of the second plan:", (S + np.cumsum(bad["injection"])).round(0).tolist())
cap_try = {"type": "cumulative", "column": "injection", "ub": CAP - S}      # a tempting, wrong cap
res_try = optimize_path(flow_fit, plan_a, dv_a, constraints=[ramp_a, end_a, cap_try], seed=1)
print("same plan as before:", bool(np.allclose(res_try.best_path["injection"], x_a)))
```

```text
violation, inject-then-withdraw: 0.0
violation, withdraw-then-inject: 0.0
inventory of the second plan: [16.0, 7.0, -2.0, -11.0, -20.0, -29.0, -20.0, -11.0, -2.0, 7.0, 16.0, 25.0]
same plan as before: True
```

![Month-end inventory for two plans whose injections both sum to zero, one inject-then-withdraw and one withdraw-then-inject, with the 10 and 55 TBtu bounds shaded.](../images/ch89_same_total_two_inventories.png)

Both lines end at 25 TBtu, so the `cumulative` total is zero for each. Only the green one stays inside the bounds.


Both plans have zero violation. The second one withdraws 54 TBtu in the first six months from a field that holds 25, and takes the stock to -29 TBtu. The constraint does not see it. The tempting cap of `ub = CAP - S` (30 TBtu) limits the total, which is the end stock, so it leaves the optimiser's plan unchanged. The peak in September is not an end-of-horizon quantity.

Two other tools do not help either. A linear or callable constraint is checked one row at a time, and a row of `new_data` holds one month: it cannot see the other months' injections, so it cannot form the running balance. The remaining constraint, `ramp`, compares only a column with its own previous row. So with net injection as the lever, `py_optimize` cannot keep inventory inside its limits at every month. That is a limit of the library, and the chapter does not fake it.

## The second plan: inventory as the lever

The honest way round is a change of variable. Make the lever the **stock**, the month-end inventory, and let the injection be its difference. Then the inventory bounds are plain decision-variable bounds, which are exact in every month. The end target is a pinned last month, and a rate limit is a `ramp` on the stock, since `|stock[t] - stock[t-1]|` is the injection.

The cash margin has to be written in terms of the stock. With `I` the month-end stock, `I[0]` the opening stock, `p` the price and `T` the last month, summation by parts gives

`margin = p[1] * I[0] + sum for t = 1..T-1 of I[t] * (p[t+1] - p[t]) - p[T] * I[T]`

so each month's stock is multiplied by the **calendar spread** to the next month. The last month carries `-p[T]`, which is the cash paid for the stock left in store. That is an exact rewrite of `-sum(p * injection)`, and the opening stock's `p[1] * I[0]` is a constant that does not depend on the plan. So the model for this lever predicts the value of carrying stock for a month. It is fitted on history: the stock the operator held, the realised price change to the next month, and the value of holding. Again the interaction `inventory:spread` is the term that matters.

```python
mean_price = fut["price"].to_numpy()
carry_hist = np.r_[price[1:], price[-1]] - price                    # realised next-month price change
inv_hist = rng.uniform(10, 55, n)                                   # month-end stock the operator held
carry = inv_hist * carry_hist + rng.normal(0, 0.5, n)               # value of holding that stock a month
carry_df = pd.DataFrame({"carry": carry, "inventory": inv_hist, "spread": carry_hist})
carry_fit = workflow().add_formula("carry ~ inventory + spread + inventory:spread").add_model(
    linear_reg()).fit(carry_df)
print(carry_fit.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_string())

```

```text
variable
Intercept          -0.0561
inventory           0.0025
spread             -0.2413
inventory:spread    1.0101
```


The `inventory:spread` coefficient is 1.0101: a TBtu held across a month earns the price change. The next block builds the frame the optimiser sees. Each month has its spread and two per-month columns, `inv_lo` and `inv_hi`, that carry the stock limits. January's limits are narrowed to what the rate allows from the opening 25 TBtu, because the ramp has no row before January, and December's are both pinned to the end target. This is the technique from Chapter 122's turnaround, and it is needed here because a bound in `decision_vars` applies to every month alike.

```python
def stock_frame(cap=CAP, floor=MINI, start=S, end=S, rate=RATE):
    """One row per month. spread_t = p[t+1]-p[t]; the last row is -p[T], the cash paid for end stock."""
    f = fut[["date"]].copy()
    f["spread"] = np.r_[mean_price[1:] - mean_price[:-1], -mean_price[-1]]
    f["inv_lo"], f["inv_hi"] = floor, cap
    f.loc[0, "inv_lo"], f.loc[0, "inv_hi"] = max(floor, start - rate), min(cap, start + rate)
    f.loc[H - 1, ["inv_lo", "inv_hi"]] = end                        # end-of-horizon target
    f["inventory"] = np.clip(start, f["inv_lo"], f["inv_hi"])      # hold-flat baseline
    return f


dv_b = {"inventory": (MINI, CAP)}
above = {"coef": {"inventory": 1.0, "inv_hi": -1.0}, "ub": 0.0}     # inventory <= inv_hi[t]
below = {"coef": {"inventory": 1.0, "inv_lo": -1.0}, "lb": 0.0}     # inventory >= inv_lo[t]
rate_b = {"type": "ramp", "column": "inventory", "max_delta": RATE}   # |injection| <= 15 either way
res_b = optimize_path(carry_fit, stock_frame(), dv_b, constraints=[above, below, rate_b], seed=1)
inv_b = res_b.best_path["inventory"].to_numpy()
x_b = np.diff(np.r_[S, inv_b])
print(res_b.method, "| converged", res_b.converged, "| cash margin vs holding ($M):", round(res_b.improvement, 2))
print("inventory:", inv_b.round(1).tolist())
print("injection:", x_b.round(1).tolist())
print("check -sum(price * injection):", round(float(-(mean_price * x_b).sum()), 2))
print(f"min {inv_b.min():.1f}, max {inv_b.max():.1f}; ends at {inv_b[-1]:.1f}")
```

```text
linprog | converged True | cash margin vs holding ($M): 71.65
inventory: [10.0, 10.0, 10.0, 10.0, 10.0, 25.0, 40.0, 55.0, 55.0, 55.0, 40.0, 25.0]
injection: [-15.0, 0.0, 0.0, 0.0, 0.0, 15.0, 15.0, 15.0, 0.0, 0.0, -15.0, -15.0]
check -sum(price * injection): 70.82
min 10.0, max 55.0; ends at 25.0
```


The plan is worth 71.65 $M on the carry model, and the stock stays between 10 and 55 TBtu in every month. It is on the floor from January to May and on the ceiling from August to October. The shape is what the curve asks for. It sells the 15 TBtu above the cushion in January, at 5.08, the dearest price of the year. It then waits through the cheap months and fills the field in the three cheapest, June, July and August, at 3.11 to 3.17. It cannot fill faster than the 15 TBtu rate, and 10 to 55 takes exactly three months. It holds the full field through October and sells 15 TBtu a month in November and December to land on the 25 TBtu target. The closed-form check `-sum(price * injection)` gives 70.82, which is within 1.2 percent of the model's 71.65.

## Two levers, one plan

The two formulations should agree wherever the inventory bounds are out of reach, and that is a check on the change of variable. Here the stock lever has bounds of plus and minus 500 TBtu, and the flow lever has no ramp, so both are limited only by the 15 TBtu rate and the end target.

```python
wide = stock_frame(cap=500.0, floor=-500.0)
res_wide = optimize_path(carry_fit, wide, {"inventory": (-500.0, 500.0)},
                         constraints=[above, below, rate_b], seed=1)
x_wide = np.diff(np.r_[S, res_wide.best_path["inventory"].to_numpy()])
res_flow = optimize_path(flow_fit, plan_a, dv_a, constraints=[end_a], seed=1)
print("stock lever, bounds out of reach :", round(res_wide.improvement, 2), "$M")
print("flow lever, no ramp, same rates  :", round(res_flow.improvement, 2), "$M")
print("max |injection| difference:", round(float(np.abs(x_wide - res_flow.best_path["injection"].to_numpy()).max()), 3))
```

```text
stock lever, bounds out of reach : 111.33 $M
flow lever, no ramp, same rates  : 109.93 $M
max |injection| difference: 0.0
```


They pick the same plan, to three decimals of injection. The two margins differ by 1.40 $M, about 1.3 percent, because they come from two separately fitted models and each carries its own coefficient error (-0.9974 against 1.0101). The change of variable is exact. The gap is model error.

## Against the naive plan

The naive plan injects 3 TBtu a month from April to October and withdraws 4.2 TBtu a month in the other five months. It is a sensible rule of thumb: it never breaks a bound, and it lands on the 25 TBtu target. The table scores all three plans with the same margin model, the flow model of the second block, so the margins are comparable. The inventory columns are computed from the injections, and they are not constraints the optimiser knew about.

```python
naive_x = np.where(fut["date"].dt.month.between(4, 10), 3.0, -4.2)     # +21 in, -21 out
inv_n = S + np.cumsum(naive_x)
zero = flow_fit.predict(plan_a)[".pred"].sum()


def margin_of(x):
    return float(flow_fit.predict(plan_a.assign(injection=x))[".pred"].sum() - zero)


rows = {"naive (Apr-Oct in, Nov-Mar out)": (naive_x, margin_of(naive_x)),
        "stock lever (exact bounds)": (x_b, margin_of(x_b)),
        "flow lever (ramp, bounds missed)": (x_a, margin_of(x_a))}
table = pd.DataFrame({
    "margin_$M": [round(v[1], 2) for v in rows.values()],
    "peak_stock": [round(float((S + np.cumsum(v[0])).max()), 1) for v in rows.values()],
    "low_stock": [round(float((S + np.cumsum(v[0])).min()), 1) for v in rows.values()],
    "end_stock": [round(float((S + np.cumsum(v[0]))[-1]), 1) for v in rows.values()],
    "max_rate_change": [round(float(np.abs(np.diff(v[0])).max()), 1) for v in rows.values()],
}, index=list(rows))
print(table.to_string())

print("naive share of the stock-lever margin:", round(rows["naive (Apr-Oct in, Nov-Mar out)"][1] / rows["stock lever (exact bounds)"][1], 3))
```

```text
                                  margin_$M  peak_stock  low_stock  end_stock  max_rate_change
naive (Apr-Oct in, Nov-Mar out)       28.08        33.4       12.4       25.0              7.2
stock lever (exact bounds)            70.63        55.0       10.0       25.0             15.0
flow lever (ramp, bounds missed)     100.11        60.0      -10.0       25.0             10.0
naive share of the stock-lever margin: 0.398
```


The stock-lever plan earns 70.63 $M against 28.08 $M for the naive plan, which captures 39.8% of what the forward curve offers. The naive plan holds 33.4 TBtu at its peak in a field that takes 55, so it leaves most of the capacity idle, and it never uses the full rate.

The flow-lever plan reads as the best of the three at 100.11 $M. It is not a better plan. It peaks at 60 TBtu, above capacity, and it falls to -10 TBtu. Its extra 29.48 $M over the stock-lever plan is margin from gas the field cannot store or does not have.

The ramp limit is on that plan and not on the other. The flow lever with no ramp earned 109.93 $M in the previous block, so the 10 TBtu ramp costs 9.82 $M on that formulation. The stock-lever plan has changes of 15 TBtu between months and no ramp on them, since the stock-lever formulation has no way to limit how fast the injection rate itself changes.

![Net injection by month for the naive plan and the two solver plans, with the 15 TBtu rate limits](../images/ch89_injection_path.png)

The injection chart shows the two solver plans agree on the summer: the same 15 TBtu a month in June, July and August. They differ in the shoulder months. The flow lever withdraws through January, February and March in ramp-sized steps, and injects in April and May to climb back out of negative stock.

![Month-end inventory for the naive plan, the stock lever and the flow lever, with the 10 and 55 TBtu bounds shaded as no-go zones](../images/ch89_inventory_bounds.png)

The stock lever rides the floor from January to May and the ceiling from August to October. Those are the months where the bounds bind. The flow lever crosses both. The naive plan stays in the middle, because it has stock to spare and does not use it.

## Capacity

The value of a bigger field is a question about the capacity bound, and the stock lever answers it exactly because the capacity is a bound in the model. The block re-solves with working-gas capacity from 30 to 130 TBtu and scores each plan with the flow model.

```python
def solve_stock(frame, cap, rate):
    """Stock-lever plan for one set of limits; returns (injection path, inventory path)."""
    ramp = {"type": "ramp", "column": "inventory", "max_delta": float(rate)}
    r = optimize_path(carry_fit, frame, {"inventory": (MINI, float(cap))},
                      constraints=[above, below, ramp], seed=1)
    inv = r.best_path["inventory"].to_numpy()
    return np.diff(np.r_[S, inv]), inv


out = {}
for cap in [30, 40, 55, 70, 85, 100, 130]:
    x, inv = solve_stock(stock_frame(cap=cap), cap, RATE)
    out[cap] = (round(margin_of(x), 2), round(float(inv.max()), 1))
cap_table = pd.DataFrame(out, index=["margin_$M", "peak_stock"]).T
cap_table["gain_per_TBtu"] = (cap_table["margin_$M"].diff() / cap_table.index.to_series().diff()).round(2)
print(cap_table.to_string())
```

```text
     margin_$M  peak_stock  gain_per_TBtu
30       37.96        30.0            NaN
40       54.96        40.0           1.70
55       70.63        55.0           1.04
70       76.97        70.0           0.42
85       76.97        70.0           0.00
100      76.97        70.0           0.00
130      76.97        70.0           0.00
```


![Cash margin against working-gas capacity, flattening at 70 TBtu, with the peak stock of each plan labelled](../images/ch89_capacity_margin.png)

An extra TBtu of capacity is worth 1.70 $M a TBtu from 30 to 40, 1.04 from 40 to 55, and 0.42 from 55 to 70. Beyond 70 it is worth nothing: the margin stays at 76.97 $M and the peak stock stays at 70 TBtu, however large the field. The plan stops at 70 because of the rate and the target together. It must be back at 25 TBtu in December and can withdraw only 15 TBtu a month in October, November and December, so it cannot be above 70 in September. Past that point the binding constraints are the rate limit and the end target; capacity is slack. Buying more space would not pay without a faster field or a different horizon.

## End target and rate limit

Two other limits are worth pricing in the same way. The end target sets what you leave in the tank, and the rate limit sets how fast you can move gas.

```python
out = {}
for end in [10, 25, 40]:
    x, inv = solve_stock(stock_frame(end=float(end)), CAP, RATE)
    out[end] = (round(margin_of(x), 2), round(float(inv[-1]), 1))
print(pd.DataFrame(out, index=["margin_$M", "end_stock"]).T.to_string())
out = {}
for rate in [5, 10, 15, 20, 30]:
    x, inv = solve_stock(stock_frame(rate=float(rate)), CAP, rate)
    out[rate] = (round(margin_of(x), 2), round(float(inv.max()), 1))
print(pd.DataFrame(out, index=["margin_$M", "peak_stock"]).T.to_string())
```

```text
    margin_$M  end_stock
10     124.87       10.0
25      70.63       25.0
40       7.42       40.0
    margin_$M  peak_stock
5       36.64        40.0
10      59.09        55.0
15      70.63        55.0
20      74.25        55.0
30      80.97        55.0
```

![Left: cash margin for an end-of-December stock of 10, 25 and 40 TBtu. Right: cash margin for monthly rate limits of 5, 10, 15, 20 and 30 TBtu.](../images/ch89_end_target_rate_limit.png)

The left panel falls steeply as the end target rises. The right panel flattens as the rate limit loosens.


The margin here is cash margin, so ending lower than you started sells the opening stock and ending higher spends cash on gas you keep. A target of 10 TBtu earns 124.87 $M, 25 TBtu earns 70.63 $M and 40 TBtu earns 7.42 $M. Each TBtu left in store at the end of December costs between 3.62 and 4.21 $M. The end target is not a detail: a field that is allowed to end empty is selling its opening stock as profit, and the plan has no reason not to. State the target, and value the end stock if you want a free choice.

The rate table has a similar reading. At 5 TBtu a month the plan cannot reach 55: its peak is 40 and the margin is 36.64 $M. At 10 TBtu it reaches 55 and earns 59.09 $M, and each further step adds less. Going from 5 to 10 adds 22.45 $M, 10 to 15 adds 11.54 $M, and 15 to 20 adds 3.62 $M. The 10 TBtu step from 20 to 30 adds 6.72 $M, or 3.36 $M per 5 TBtu.

## What this chapter could not express

Three limits came up, and each was stated where it appeared. They are gathered here because a reader who builds will meet them again.

- **Inventory bounds and a rate-of-change limit together.** `cumulative` bounds only the total, so inventory bounds need the stock lever. A `ramp` on the stock limits the injection itself and leaves the change in injection free. So the ramp that limits month-to-month rate changes is available with net injection as the lever, and the inventory bounds are exact with the stock as the lever, and no single call gives both.
- **Asymmetric rates.** A field usually withdraws faster than it injects. On the flow lever that is the pair `(-22, 15)`. On the stock lever `ramp` is symmetric, and you must use the smaller limit for both.
- **Fees and ratchets.** An injection or withdrawal fee is a cost on `|injection|`, and a ratchet cuts the withdrawal rate as the field empties. A fee makes the margin non-linear in the lever, so `linprog` no longer applies and the call falls back to the differential-evolution search, which has no optimality guarantee. A ratchet needs the previous month's stock, which a row-wise constraint cannot read.

Two modelling limits go with them. The model values the plan against one curve, so it has no extrinsic value. The last row of the stock frame carries `-p[T]`, about -4.8, outside the range of spreads in training (roughly plus and minus 1.1), so the carry model is used past its data there. Its slope of 1.0101 is close to the generating value, so the error is small, and the cross-check above bounds it at about one percent. A model with less structure would not be safe to extrapolate this way.

## Summary

- Net injection as the lever gives the rate limits as bounds and the end target as a `cumulative` constraint, and `linprog` solves it exactly. It cannot hold inventory, and the plan went to -10 and 60 TBtu.
- `cumulative` bounds the total of the column, never a running sum. Two plans with stock of -29 TBtu and 55 TBtu both passed a total of zero.
- Making the stock the lever, and writing the margin as stock times calendar spread, gives exact inventory bounds in every month. It reproduces the flow-lever plan when the bounds are slack.
- The naive seasonal plan captured about 40% of the margin available inside the limits.
- Capacity is worth 1.70, then 1.04, then 0.42 $M per TBtu, and nothing past 70 TBtu, where the rate limit and the end target bind.
- Rate limits are symmetric and rate changes are unavailable on the stock lever. Record that as the cost of the change of variable.
