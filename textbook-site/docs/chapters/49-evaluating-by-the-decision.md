# Chapter 34: Evaluating a Forecast by the Decision It Drives

RMSE answers "how far off was I on average, with over and under counted the same?" A gas shipper nominating tomorrow's volume does not live in that world. Nominate too little and you buy the shortfall at a penalty price; nominate too much and you pay for capacity you do not burn, at a lower price. This chapter scores forecasts by what that decision costs, on real data, and shows that the model with the lowest RMSE is not automatically the cheapest to run.

It builds on the intervals of Chapter 29 and the quantile-versus-conformal choice of Chapter 30, and on the interval metrics of Chapter 31. It ends the uncertainty Part by connecting those tools to money. The Germany daily gas panel is the one used since Chapter 4.

## Learning Objectives

- Write down a decision cost (4 per unit short, 1 per unit long) and score forecasts with `newsvendor_cost`
- Fit a quantile model aimed at the cost-optimal quantile with `quantile_reg`
- Compare forecasts with `dm_test`, using squared error and using the decision cost itself
- Read `bias` and `tracking_signal` as a monitoring pair, and check tail misses with `interval_coverage`, `winkler_score` and `crps_from_quantiles`
- See how the best model changes when the cost ratio changes

## The decision

A shipper nominates next-day volume. If actual demand exceeds the nomination, each unit short costs `cu = 4`. If demand falls below it, each unit long costs `co = 1`. The best single nomination under that cost is not the mean: it is the quantile of the demand distribution at `cu / (cu + co)`, here the 0.8 quantile. A mean forecast aims at the 0.5 point of a symmetric loss; it is the right answer to a different question.

## Choosing the data and the test period

Germany's demand drifts upward across the sample. The annual means below climb from about 34,700 in 2018 to about 39,200 in 2023, and I see no demand-destruction year in the daily series, so I do not stage a shock-year test. I use the last full calendar year, 2023, as the test period, trained on everything through 2022. That is the realistic setting: a model fitted on the past, scored on a year it has not seen, in a market whose level has moved since the training data. The single row for 2024-01-01 (one day, an extreme value) is left out so the test year is complete.

Features available when you nominate: temperature and wind (from a weather forecast), day of week, and demand on the same weekday last week.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg, quantile_reg
from py_yardstick import rmse, mae, dm_test, newsvendor_cost, crps_from_quantiles, bias, tracking_signal
from py_yardstick.metrics import pinball_loss, interval_coverage, winkler_score

d = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
g = d[(d.country == "Germany") & (d.date < "2024-01-01")].sort_values("date").reset_index(drop=True)
g["lag7"] = g.gas_demand.shift(7)            # same weekday last week: known at nomination time
g["dow"] = g.date.dt.dayofweek.astype(str)
g["t2"] = g.temperature ** 2
g = g.dropna().reset_index(drop=True)
train = g[g.date < "2023-01-01"]
test = g[g.date >= "2023-01-01"].reset_index(drop=True)
print("train", len(train), "test", len(test))
print(g.groupby(g.date.dt.year).gas_demand.agg(["mean", "min"]).round(0).loc[2018:].T.to_string())
```

```text
train 3645 test 365
date     2018     2019     2020     2021     2022     2023
mean  34699.0  36564.0  36989.0  37698.0  38785.0  39182.0
min    6261.0   9840.0   5349.0  11085.0  10023.0   9857.0
```

## Four candidate forecasts

Two mean models, one quantile model aimed at the 0.8 quantile, and a seasonal-naive benchmark that repeats last week's value.

```python
f = "gas_demand ~ temperature + t2 + wind_speed + dow + lag7"
m_simple = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed")
m_full = linear_reg().fit(train, f)
m_q80 = quantile_reg(quantile=0.8).fit(train, f)
y = test.gas_demand.values
preds = pd.DataFrame({
    "simple_mean": m_simple.predict(test).iloc[:, 0].values,
    "full_mean": m_full.predict(test).iloc[:, 0].values,
    "quantile_0.8": m_q80.predict(test).iloc[:, 0].values,
    "seasonal_naive": test.lag7.values,
})
print(preds.describe().loc[["mean", "min", "max"]].round(0))
```

```text
      simple_mean  full_mean  quantile_0.8  seasonal_naive
mean      34262.0    37094.0       44519.0         39302.0
min       11446.0    13960.0       16497.0          9857.0
max       53144.0    74591.0       90037.0         92828.0
```

The quantile model's average forecast sits well above the others, as it should: it is asked for the point demand exceeds only one day in five.

## Scoring: RMSE versus cost

`newsvendor_cost` takes the realised demand and one column of nominations per candidate. It returns the average cost per day and the service level, the share of days the nomination covered demand.

```python
cu, co = 4.0, 1.0       # 4 per unit short, 1 per unit long
cost = newsvendor_cost(y, preds, cu=cu, co=co)
table = pd.DataFrame({
    "rmse": [rmse(y, preds[c])["value"].iloc[0] for c in preds],
    "mae": [mae(y, preds[c])["value"].iloc[0] for c in preds],
}, index=preds.columns)
nv = cost[cost.metric == "newsvendor_cost"].set_index("forecast")["value"]
sl = cost[cost.metric == "service_level"].set_index("forecast")["value"]
table["cost_per_day"] = nv
table["service_level"] = sl
print(cost.head(3))
print(table.round({"rmse": 0, "mae": 0, "cost_per_day": 0, "service_level": 2}).to_string())
```

```text
      forecast           metric         value
0  simple_mean  newsvendor_cost  35749.113382
1  simple_mean    service_level      0.416438
2    full_mean  newsvendor_cost  22052.183893
                   rmse      mae  cost_per_day  service_level
simple_mean     14094.0  11348.0       35749.0           0.42
full_mean        9986.0   7568.0       22052.0           0.45
quantile_0.8    11265.0   8872.0       14175.0           0.72
seasonal_naive  11447.0   8615.0       21359.0           0.50
```

Read the two metric columns against the cost column. `full_mean` has the lowest RMSE and the lowest MAE of the four, yet the 0.8-quantile model is cheaper per day than every other candidate. The quantile model gives up about 1,300 RMSE units and still costs less than `full_mean`, because most of what it does is buy insurance on the expensive side: it covers demand on 72 percent of days while the mean models cover 42 to 45 percent. The ranking by RMSE and the ranking by cost disagree about who is best.

## Is the difference real? The Diebold-Mariano test

`dm_test(e1, e2, h, loss)` takes forecast errors (actual minus forecast), a horizon, and a loss, and tests whether two forecasts are equally accurate. A negative statistic means the first model is better. With `hln=True` (the default) it applies the Harvey-Leybourne-Newbold small-sample correction. For day-ahead nominations `h=1`. The `loss` argument also accepts a function, which is how you test the decision cost directly.

```python
def asym(e, cu=cu, co=co):
    """Cost of an error e = actual - forecast: cu per unit short, co per unit long."""
    return cu * np.maximum(e, 0) + co * np.maximum(-e, 0)

err = {c: y - preds[c].values for c in preds}
by_rmse = dm_test(err["full_mean"], err["seasonal_naive"], h=1, loss="squared")
by_cost = dm_test(err["quantile_0.8"], err["full_mean"], h=1, loss=asym)
print("full_mean vs seasonal_naive, squared error")
print(by_rmse.set_index("metric")["value"].map("{:.4f}".format).to_string())
print("quantile_0.8 vs full_mean, decision cost")
print(by_cost.set_index("metric")["value"].map("{:.4f}".format).to_string())
```

```text
full_mean vs seasonal_naive, squared error
metric
dm_statistic             -3.7419
p_value                   0.0002
n                       365.0000
h                         1.0000
mean_loss_diff    -31311106.4614
quantile_0.8 vs full_mean, decision cost
metric
dm_statistic         -8.4768
p_value               0.0000
n                   365.0000
h                     1.0000
mean_loss_diff    -7877.1974
```

On squared error the full mean model beats the seasonal-naive benchmark with a p-value near 0.0002. On the decision cost the quantile model beats the full mean model with a statistic of about -8.5 and a p-value below 0.0001. Both are real, but they answer different questions. Do not quote one when you mean the other: pick the loss that matches the decision before you run the test.

> **Beyond the library.** The only thing written by hand in this chapter is the one-line cost function `asym` passed to `dm_test`. Everything else, the test with its correction, the newsvendor cost, the quantile scores and the monitoring metrics, comes from `py_yardstick`.

## Bias and tracking signal

`bias` is the mean of forecast minus truth: positive means over-forecasting. `tracking_signal` is the cumulative error divided by the mean absolute deviation, and a sustained magnitude beyond about 4 flags a biased forecast.

```python
rows = []
for c in preds:
    e = err[c]
    rows.append({
        "forecast": c,
        "bias": bias(y, preds[c])["value"].iloc[0],
        "tracking_signal": tracking_signal(y, preds[c])["value"].iloc[0],
        "share_short": float(np.mean(e > 0)),
    })
print(pd.DataFrame(rows).set_index("forecast").round(2))
```

```text
                   bias  tracking_signal  share_short
forecast                                             
simple_mean    -4920.01          -158.25         0.58
full_mean      -2088.10          -100.71         0.55
quantile_0.8    5337.02           219.56         0.28
seasonal_naive   119.38             5.06         0.50
```

The mean models are persistently below actual demand in a market that has climbed (negative bias, tracking signal far outside +/-4), because the training data sit at lower levels. The quantile model is biased high on purpose: its job is to over-nominate. For the quantile model a large positive tracking signal is not a defect, it is the design. A tracking signal only means "broken" when the forecast was meant to be unbiased.

## The lower-tail miss

Over-nominating protects you against shortfalls, but the other tail still costs. The risk of a quantile model is the lower tail: days when demand collapses and you are left long. I fit the 0.1, 0.5 and 0.9 quantiles and check how often actual demand lands outside the band.

```python
qs = {a: quantile_reg(quantile=a).fit(train, f).predict(test).iloc[:, 0].values for a in (0.1, 0.5, 0.9)}
grid = pd.DataFrame({".pred_q10": qs[0.1], ".pred_q50": qs[0.5], ".pred_q90": qs[0.9]})
print("lower-tail miss (nominal 0.10):", round(float(np.mean(y < qs[0.1])), 3))
print("upper-tail miss (nominal 0.10):", round(float(np.mean(y > qs[0.9])), 3))
print(interval_coverage(y, grid[".pred_q10"], grid[".pred_q90"]).round(3))
print(winkler_score(y, grid[".pred_q10"], grid[".pred_q90"], alpha=0.2).round(0))
print(crps_from_quantiles(y, grid, alphas=[0.1, 0.5, 0.9]).round(0))
worst = test.assign(q10=qs[0.1], gap=qs[0.1] - y).nlargest(3, "gap")[["date", "gas_demand", "q10", "gap"]]
print(worst.round(0))
```

```text
lower-tail miss (nominal 0.10): 0.074
upper-tail miss (nominal 0.10): 0.132
              metric  value
0  interval_coverage  0.795
          metric    value
0  winkler_score  33104.0
  metric   value
0   crps  4748.0
          date  gas_demand      q10      gap
29  2023-01-30     39158.0  49753.0  10595.0
50  2023-02-20     26106.0  36502.0  10397.0
317 2023-11-14     18845.0  28236.0   9391.0
```

On the 2023 test year the 0.1 quantile is breached on about 7.4 percent of days, close to its nominal 10 percent, while the 0.9 quantile is breached on about 13.2 percent, so the upper edge is too low: the trend pushed demand past the band. The 10-90 interval covers 79.5 percent against a nominal 80. The three worst lower-tail days in the table are days where demand sat roughly 9,000 to 10,600 below the 0.1 forecast, which is where the "long" cost comes from.

`crps_from_quantiles` rolls the three quantile forecasts into one number that rewards the whole predictive distribution. It is the right score when you are choosing between distribution models; `newsvendor_cost` is the right one when you are choosing the nomination.

## Change the cost ratio, change the winner

The cost-optimal quantile is `cu / (cu + co)`. Keep `co = 1` and vary `cu`: for each ratio I refit `quantile_reg` at the matching quantile and score it against the mean model and the seasonal-naive benchmark.

```python
best = {}
rows = []
for cu_ in (1, 2, 4, 9):
    tau = cu_ / (cu_ + 1.0)
    qpred = quantile_reg(quantile=tau).fit(train, f).predict(test).iloc[:, 0].values
    cands = pd.DataFrame({"full_mean": preds.full_mean, "quantile_tau": qpred, "seasonal_naive": preds.seasonal_naive})
    cs = newsvendor_cost(y, cands, cu=cu_, co=1.0)
    cst = cs[cs.metric == "newsvendor_cost"].set_index("forecast")["value"]
    rows.append({"cu/co": cu_, "tau": round(tau, 2), **cst.round(0).to_dict(), "cheapest": cst.idxmin()})
print(pd.DataFrame(rows).set_index("cu/co"))
```

```text
        tau  full_mean  quantile_tau  seasonal_naive      cheapest
cu/co                                                             
1      0.50     7568.0        7624.0          8615.0     full_mean
2      0.67    12396.0       10802.0         12863.0  quantile_tau
4      0.80    22052.0       14175.0         21359.0  quantile_tau
9      0.90    46192.0       17787.0         42598.0  quantile_tau
```

At a ratio of 1 the loss is symmetric, the target quantile is 0.5, and the mean model is at least as good as the quantile model. As `cu` grows the quantile model pulls ahead, and by `cu = 9` the mean model costs about two and a half times as much. If your costs are symmetric, minimise RMSE. If they are not, the target changes and so does the best model.

![Left: grouped bars of RMSE and newsvendor cost per day for the four forecasts on the 2023 test year. full_mean has the lowest RMSE at 9,986 and quantile_0.8 the lowest cost at 14,175. Right: cost per day against the cost ratio cu/co for full_mean, quantile_tau and seasonal_naive. The three lines start together at a ratio of 1 and the quantile line stays far below the other two at 4 and 9.](../images/ch49_rmse_vs_decision_cost.png)

Figure: the scoring table and the ratio sweep from this chapter. The forecast with the lowest RMSE is the cheapest only at a ratio of 1, and the quantile model's lead grows with the ratio.

## Exercises

1. Change `cu, co` in the scoring block to `(1, 4)`, where being long is the expensive side. Which candidate is cheapest now? Predict the answer before you run it: which quantile should you aim for?
2. Fit `quantile_reg(quantile=0.2)` and add it to `preds`. Score it at `cu=1, co=4`. How close is it to the best candidate, and what is its service level?
3. Rerun the DM test with `loss="absolute"` instead of squared error for `full_mean` versus `seasonal_naive`. Does the conclusion change? What does that say about how sensitive the verdict is to the loss?
4. Move the test period to 2022 (train through 2021). Does the 0.1 quantile still miss about 10 percent of the time on the low side? Which tail moves?
5. In the ratio sweep, find the smallest `cu` in a finer grid (1.0, 1.25, 1.5, 2.0) at which the quantile model first beats the mean model. Why is there a crossover rather than a single winner?
6. Compute `bias` and `tracking_signal` for the quantile model on the first 60 test days only. Is it already outside +/-4? What would you do operationally if this were a mean forecast?

## Summary

A score should match the decision it supports. With costs of 4 short and 1 long, the lowest-RMSE model is not the cheapest; the model aimed at the 0.8 quantile is, and the Diebold-Mariano test on the cost itself says so with a p-value below 0.0001. `bias` and `tracking_signal` tell you whether a forecast is drifting, but only for forecasts meant to be unbiased. The lower tail, where demand falls and you are left long, needs its own check, and the best model changes when the cost ratio does.

Scoring a forecast by cost is this chapter. Searching the decision columns of a fitted model is Chapter 110.
