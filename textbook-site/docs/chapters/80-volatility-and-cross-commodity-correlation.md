# Chapter 80: Volatility and cross-commodity correlation

Chapter 31 modelled one crude oil series and asked how big tomorrow's move could be. A trading desk or a hedging programme rarely cares about one series. It cares about 2 at once: how much Brent will move, how much WTI will move, and how tightly the 2 move together. That last number sets the hedge ratio, and it isn't constant.

This chapter builds that up in 4 steps. `garch_reg` forecasts the volatility of one return series. `garch_multivariate_reg` adds the correlation between 2 series and lets it move. `stoch_vol_reg` gives volatility its own random shock instead of tying it to yesterday's return. `arfima_reg` handles a different problem: a series whose shocks fade so slowly that an ordinary ARMA model gets the long-range pattern wrong.

If you act on the forecasts, here's the short version. Volatility is forecastable and clusters, but the forecast reverts to a long-run level, so it is most useful over days and weeks. Correlation between 2 related benchmarks drifts, and a model that holds it constant under-hedges when a regime moves. On the data below, a time-varying correlation model improves the fit by about 106 AIC points over a constant one, and it forecasts a Brent/WTI correlation of 0.85 against 0.91 realised over the next 60 days. The constant model says 0.68.

If you build the models, the later sections show the equations behind each engine, the arguments that change them, what each `predict()` type returns, and where each model fails.

## Learning Objectives

- Fit a GARCH(1,1) with `garch_reg(engine="arch")`, read its persistence and half-life, and forecast the conditional variance with `.pred_variance`
- Compare normal, Student-t, GJR and EGARCH variance models by AIC and see why a better fit may not improve a forecast
- Add a moving-average mean with `garch_reg(ma_order=1)`, read its two-step output and say why its AIC is not comparable with a constant-mean fit
- Fit a CCC and a DCC model with `garch_multivariate_reg` and read the `numeric`, `conf_int`, `correlation` and `covariance` predictions
- Turn a covariance forecast into a minimum-variance hedge ratio
- Say what `stoch_vol_reg` and the `pymc` engine of `garch_reg` add, and what they need installed
- Estimate long memory with `arfima_reg` and compare its implied autocorrelations with an ARMA model's
- Name the limits of each model: variance forecasts that revert to a long-run level, correlation forecasts that do the same, and ARFIMA's small point forecast gain

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real market.

Two daily return series stand in for Brent and WTI, 1,250 business days from 2020-01-06. Each has its own GARCH(1,1) variance. The shocks are correlated, and the correlation is 0.55 for the first 700 days, then climbs to 0.90 (a 60-day smoothing makes the move gradual). That's the case a constant-correlation model gets wrong. The first 1,000 days are training data and the last 250 are held out.

```python
import importlib.util
import numpy as np, pandas as pd

rng = np.random.default_rng(80)
n = 1250
day = pd.bdate_range("2020-01-06", periods=n)
omega, alpha, beta = np.array([0.04, 0.06]), np.array([0.07, 0.09]), np.array([0.91, 0.89])
rho = np.where(np.arange(n) < 700, 0.55, 0.90)                      # correlation regime shift
rho = pd.Series(rho).rolling(60, min_periods=1, center=True).mean().to_numpy()
e1, e2 = rng.standard_normal(n), rng.standard_normal(n)
var_t = omega / (1 - alpha - beta)                                  # start at the long-run variance
ret = np.zeros((n, 2))
for t in range(n):
    z = np.array([e1[t], rho[t] * e1[t] + np.sqrt(1 - rho[t] ** 2) * e2[t]])
    ret[t] = np.sqrt(var_t) * z
    var_t = omega + alpha * ret[t] ** 2 + beta * var_t              # GARCH(1,1) update
rets = pd.DataFrame({"date": day, "brent": ret[:, 0], "wti": ret[:, 1]})
train, test = rets.iloc[:1000].copy(), rets.iloc[1000:].copy()
print(rets.shape, len(train), len(test))
print(train[["brent", "wti"]].std().round(3).to_dict(), test[["brent", "wti"]].std().round(3).to_dict())
print(round(train["brent"].corr(train["wti"]), 3), round(test["brent"].corr(test["wti"]), 3))
```

```text
(1250, 3) 1000 250
{'brent': 1.589, 'wti': 1.613} {'brent': 1.496, 'wti': 1.634}
0.7 0.896
```

The returns are in percent per day. The training correlation is 0.70, an average of the calm 0.55 stretch and the tight 0.90 stretch. The held-out correlation is 0.90. Keep both numbers in mind: a model that only knows the training average will be wrong about the test period by 0.2.

## Volatility of one series: `garch_reg`

A GARCH model splits each return into a mean and a shock, and lets the variance of the shock depend on the past:

```
r_t = mu + e_t,     e_t = sqrt(h_t) * z_t
h_t = omega + alpha * e_{t-1}^2 + beta * h_{t-1}
```

A large move yesterday (`alpha`) and a high variance yesterday (`beta`) both raise today's variance. That's volatility clustering, the pattern Chapter 31 showed on real crude prices.

```python
from py_parsnip import garch_reg

garch = garch_reg(p=1, q=1).fit(train, "brent ~ date")
_, coefs, stats = garch.extract_outputs()
print(coefs[["variable", "coefficient", "std_error"]].round(4).to_string(index=False))
s = stats.set_index("metric")["value"]
persistence = float(s["persistence"])
omega_hat = float(coefs.set_index("variable").loc["omega", "coefficient"])
print("persistence", round(persistence, 4), "half-life", round(np.log(0.5) / np.log(persistence), 1), "days")
print("long-run daily vol", round(float(np.sqrt(omega_hat / (1 - persistence))), 3))
```

```text
variable  coefficient  std_error
      mu       0.0300     0.0442
   omega       0.0710     0.0285
alpha[1]       0.0748     0.0169
 beta[1]       0.8958     0.0234
persistence 0.9705 half-life 23.2 days
long-run daily vol 1.552
```

The true values were `alpha = 0.07` and `beta = 0.91` for Brent. The fit gives 0.075 and 0.896, close enough given their standard errors. Their sum is the **persistence**, 0.9705 (the true value was 0.98). A shock to the variance loses half its effect after `log(0.5) / log(0.9705)`, about 23 days. The long-run daily volatility, `sqrt(omega / (1 - persistence))`, is 1.55% a day. The generator's own long-run value is 1.41, and the training sample's standard deviation is 1.59: the true long-run level is hard to pin down when persistence is this high.

Persistence close to 1 is why volatility regimes last for weeks. It also tells you how fast the forecast forgets the present.

### Forecasting the variance

`predict()` on a GARCH fit returns the mean in `.pred`, the h-step conditional variance in `.pred_variance` and its square root in `.pred_volatility`. The forecast dates go in `new_data`.

```python
horizon = pd.DataFrame({"date": pd.bdate_range(train["date"].iloc[-1] + pd.offsets.BDay(1), periods=250)})
fc = garch.predict(horizon, type="numeric")
print(fc.iloc[[0, 1, 4, 19, 59, 249]].round(4).to_string())
print("last 5 returns", train["brent"].tail(5).round(2).tolist())
```

```text
            .pred  .pred_variance  .pred_volatility
date                                               
2023-11-06   0.03          1.6818            1.2968
2023-11-07   0.03          1.7032            1.3051
2023-11-10   0.03          1.7638            1.3281
2023-12-01   0.03          1.9972            1.4132
2024-01-26   0.03          2.2849            1.5116
2024-10-18   0.03          2.4093            1.5522
last 5 returns [0.4, 0.45, 1.79, 0.64, -1.46]
```

The day-1 volatility forecast of 1.30 sits below the long-run 1.55, so the model sees the series as calmer than average at the end of training (the last 5 returns ran from -1.46 to 1.79). From there the forecast climbs back toward 1.55: 1.41 at day 20, 1.51 at day 60, 1.55 at day 250. Every GARCH variance forecast does this. It starts from today's state and decays toward the long-run level at a rate set by persistence.

For the analyst, that means the model is informative for the next few weeks and says almost nothing beyond a few half-lives. A 12-month volatility forecast from this model is the long-run average with a small tilt.

![Brent volatility: the 250-day GARCH forecast rising from 1.30 to the long-run 1.55, against the one-day-ahead volatility that keeps moving between 1.1 and 2.1](../images/ch80_variance_forecast.png)

*The green forecast is the `.pred_volatility` column above. The grey line is the one-day-ahead volatility the next section scores, which uses each new return as it arrives.*

### Intervals

`type="conf_int"` builds intervals from the forecast mean and variance under the chosen error distribution. `alpha` is the two-sided tail probability: the default 0.05 gives a 95% interval, and the block below asks for a 90% one.

```python
ci = garch.predict(horizon.iloc[:3], type="conf_int", alpha=0.10)
print(ci.round(3).to_string())
```

```text
            .pred  .pred_lower  .pred_upper  .pred_variance  .pred_volatility
date                                                                         
2023-11-06   0.03       -2.103        2.163           1.682             1.297
2023-11-07   0.03       -2.117        2.177           1.703             1.305
2023-11-08   0.03       -2.130        2.190           1.724             1.313
```

The 90% interval for day 1 runs from -2.10 to 2.16 percentage points, about plus or minus 1.645 times the 1.30 volatility. With the default `alpha=0.05` the multiplier is 1.96. The interval widens each day as the variance forecast rises.

### Choosing a variance model

`vol=` swaps the variance equation and `distribution=` swaps the error law. `"gjr"` adds a term that lets negative returns raise volatility more than positive ones (an asymmetry common in equities that may or may not appear in crude). `"egarch"` models the log of the variance, and `"t"` lets the shocks have fatter tails.

```python
rows = []
for name, kw in [("garch", {}), ("student-t", dict(distribution="t")),
                 ("gjr", dict(vol="gjr")), ("egarch", dict(vol="egarch"))]:
    st = garch_reg(**kw).fit(train, "brent ~ date").extract_outputs()[2].set_index("metric")["value"]
    rows.append((name, float(st["aic"]), float(st["bic"]), float(st["persistence"])))
print(pd.DataFrame(rows, columns=["spec", "aic", "bic", "persistence"]).round(2).to_string(index=False))
```

```text
     spec     aic     bic  persistence
    garch 3646.72 3666.35         0.97
student-t 3644.41 3668.95         0.97
      gjr 3647.31 3671.85         0.97
   egarch 3650.76 3670.39         0.97
```

The 4 AICs are within 7 points of each other, and plain GARCH has the best BIC. The generator had normal errors and no asymmetry, so nothing richer should win, and nothing does by a clear margin. On real data the same table is worth running before you commit to a variance model, because the extra terms cost parameters that a short sample can't pay for.

![Grouped bars of AIC and BIC for garch, student-t, gjr and egarch, each measured from the best value of that criterion. Student-t has the lowest AIC and plain garch the lowest BIC; the largest gap is 6.3 points.](../images/ch80_variance_model_choice.png)

*The table above as bars, measured from each criterion's best value. No spec wins on both criteria.*

### Does the variance forecast beat a constant?

Chapter 31 scored variance forecasts with QLIKE: the mean of `log(h) + e^2 / h`, where `h` is the variance forecast and `e` the day's surprise. Lower is better. Start with the forecast above, a single fit scored over all 250 held-out days.

```python
def qlike(h, e2):
    return float(np.mean(np.log(h) + e2 / h))

mu_hat = float(coefs.set_index("variable").loc["mu", "coefficient"])
e2 = (test["brent"].to_numpy() - mu_hat) ** 2
print("garch, 250-day forecast", round(qlike(fc[".pred_variance"].to_numpy(), e2), 3))
print("constant variance      ", round(qlike(np.full(250, float(train["brent"].var())), e2), 3))
```

```text
garch, 250-day forecast 1.848
constant variance       1.814
```

The 250-day GARCH forecast scores 1.848 and the constant scores 1.814, so the constant wins. That isn't a bug. The forecast has reverted to the long-run variance by day 60, so what GARCH adds, a short-horizon tilt, carries little weight in a year-long score.

The fair test is one day ahead. Freeze the fitted parameters, let the variance recursion see each new return (the same approach as Chapter 31), and compare with the constant variance and a 20-day rolling variance.

```python
from arch import arch_model

all_ret = rets["brent"].to_numpy()
frozen = arch_model(all_ret, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
frozen = frozen.fix(garch.fit_data["result"].params.values)
h_garch = (np.asarray(frozen.conditional_volatility) ** 2)[1000:]    # variance for day t, from data to t-1
h_const = np.full(250, float(train["brent"].var()))
h_roll = pd.Series(all_ret).rolling(20).var().shift(1).to_numpy()[1000:]   # only data up to t-1
for name, h in [("garch", h_garch), ("constant", h_const), ("20-day rolling", h_roll)]:
    print(f"{name:15s}", round(qlike(h, e2), 3))
```

```text
garch           1.785
constant        1.814
20-day rolling  1.815
```

One day ahead, GARCH scores 1.785 against 1.814 for the constant and 1.815 for the rolling variance. The model earns its keep at short horizons and loses it at long ones.

### A moving-average mean: two-step ARMA-GARCH

Everything so far gave the return a constant mean. Returns in a thinly traded or smoothed series can instead carry a short-lived autocorrelation, which an MA term describes. `garch_reg(ma_order=q)` adds one. The `arch` library has no MA mean, so the engine fits it in two steps: a `statsmodels` ARIMA(0, 0, q) for the mean (or ARIMA(`ar_lags`, 0, q) with `mean="ar"`), then a zero-mean GARCH on that model's residuals. That isn't a joint maximum likelihood. The ARMA standard errors ignore the changing variance, and the GARCH standard errors treat the residuals as observed data. The estimates are consistent when the specification is right.

The next block simulates 1,500 daily returns with an MA(1) coefficient of 0.5 and GARCH(1,1) shocks (`omega = 0.05`, `alpha = 0.08`, `beta = 0.90`, persistence 0.98), trains on the first 1,200 days, and fits `ma_order=0` and `ma_order=1`.

```python
rng = np.random.default_rng(82)
n, theta, omega, alpha, beta = 1500, 0.5, 0.05, 0.08, 0.90
h = omega / (1 - alpha - beta)
e = np.zeros(n)
for t in range(n):
    e[t] = np.sqrt(h) * rng.standard_normal()
    h = omega + alpha * e[t] ** 2 + beta * h
ma_ret = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n),
                       "ret": 0.05 + e + theta * np.r_[0, e[:-1]]})   # MA(1) mean, GARCH(1,1) shocks
ma_train = ma_ret.iloc[:1200]

for ma in (0, 1):
    f = garch_reg(ma_order=ma).fit(ma_train, "ret ~ date")
    _, c, s = f.extract_outputs()
    print(f"ma_order={ma}")
    print(c[["variable", "coefficient", "std_error"]].round(4).to_string(index=False))
    st = s.set_index("metric")["value"]
    print({k: (v if k == "estimation" else round(float(v), 3))
           for k, v in st.items() if k in ("persistence", "garch_stage_aic", "aic", "mean_stage_aic", "estimation")})
```

```text
ma_order=0
variable  coefficient  std_error
      mu       0.0822     0.0418
   omega       0.1241     0.0725
alpha[1]       0.1616     0.0456
 beta[1]       0.7951     0.0677
{'aic': 4437.44, 'persistence': 0.957}
ma_order=1
variable  coefficient  std_error
   Const       0.1225     0.0659
   ma[1]       0.4443     0.0184
   omega       0.0326     0.0157
alpha[1]       0.0812     0.0144
 beta[1]       0.9049     0.0173
{'garch_stage_aic': 4234.617, 'mean_stage_aic': 4485.297, 'estimation': 'two_step', 'persistence': 0.986}
```

The constant-mean fit has no place to put the autocorrelation, so the GARCH terms absorb it: `alpha` is 0.162 against a true 0.08, and persistence is 0.957 against 0.98. The two-step fit finds `ma[1]` = 0.444 (true 0.5) and recovers `alpha` = 0.081, `beta` = 0.905 and persistence 0.986. A wrong mean model distorts the volatility parameters, and the half-life of a variance shock moves with them.

The coefficient table lists the ARMA rows first (`Const`, `ma[1]`), then the variance rows. A two-step fit reports its criteria under their own names: `garch_stage_aic` for the second stage, `mean_stage_aic` for the first, and `estimation` is `"two_step"`. Don't compare `garch_stage_aic` (4234.6) with the constant-mean `aic` (4437.4). They score different series: one is the raw returns, the other is the ARMA residuals. To choose between the two mean models, look at the residuals.

![Left: autocorrelation of the mean residuals at lags 1 to 12 for ma_order 0 and 1, with a 95 percent band; right: the fitted conditional volatility of the last 250 training days for each](../images/ch80_arma_garch.png)

*Left: with a constant mean the lag-1 residual autocorrelation is 0.385, far outside the band; with `ma_order=1` it is 0.010. Right: the constant-mean fit overreacts to each shock, so its volatility path is more jagged.*

The forecast uses the MA term only for one step:

```python
f1 = garch_reg(ma_order=1).fit(ma_train, "ret ~ date")
nxt = pd.DataFrame({"date": pd.bdate_range(ma_train["date"].iloc[-1] + pd.offsets.BDay(1), periods=3)})
print(f1.predict(nxt, type="numeric").round(4).to_string())
```

```text
             .pred  .pred_variance  .pred_volatility
date                                                
2023-08-08 -0.2266          3.2885            1.8134
2023-08-09  0.1225          3.9247            1.9811
2023-08-10  0.1225          3.9095            1.9772
```

Day 1 is `Const + ma[1] * (last residual)`, which is -0.227 here. From day 2 the MA(1) has no memory left and the mean is the constant, 0.1225. The variance jumps on day 2 because day 1's unknown shock now enters through the MA term: the forecast-error variance is the day-2 GARCH variance plus `ma[1]^2` times the day-1 one, 3.276 + 0.444² × 3.289 = 3.925. In general the engine adds up the GARCH variance path weighted by the squared MA-infinity weights of the ARMA mean. After day 2 it reverts slowly, as before.

Two limits. `ma_order > 0` together with exogenous regressors raises `NotImplementedError` ("does not support exogenous mean regressors ['x']. Drop the regressors, or use ma_order=0 with mean='ar' (ARX-GARCH) instead"), and the `pymc` engine doesn't take it either.

## Two series at once: `garch_multivariate_reg`

`garch_multivariate_reg` fits one GARCH model per series, then models the correlation between their standardised shocks. It's a 2-stage estimate, as in R's `rmgarch`.

- `type="ccc"` (Bollerslev) holds the correlation constant at the sample correlation of the standardised residuals.
- `type="dcc"` (Engle) lets it move: `Q_t = (1 - a - b) * Qbar + a * z_{t-1} z_{t-1}' + b * Q_{t-1}`, then `R_t` rescales `Q_t` to unit diagonal. The `a` term reacts to the latest pair of shocks and the `b` term carries the old correlation forward.

The formula has several outcomes and a date: `"brent + wti ~ date"`. There are no exogenous regressors.

```python
from py_parsnip import garch_multivariate_reg

dcc = garch_multivariate_reg(type="dcc").fit(train, "brent + wti ~ date")
ccc = garch_multivariate_reg(type="ccc").fit(train, "brent + wti ~ date")
_, dcc_coefs, dcc_stats = dcc.extract_outputs()
print(dcc_coefs[["variable", "coefficient"]].round(4).to_string(index=False))
fit_table = {}
for name, fit in [("dcc", dcc), ("ccc", ccc)]:
    st = fit.extract_outputs()[2].set_index("metric")["value"]
    fit_table[name] = {k: float(st[k]) for k in ["log_likelihood", "aic", "bic", "n_params"]}
print(pd.DataFrame(fit_table).T.round(1).to_string())
```

```text
       variable  coefficient
       brent_mu       0.0300
    brent_omega       0.0710
 brent_alpha[1]       0.0748
  brent_beta[1]       0.8958
         wti_mu       0.0892
      wti_omega       0.0664
   wti_alpha[1]       0.0796
    wti_beta[1]       0.8903
       dcc_a[1]       0.0282
       dcc_b[1]       0.9692
rbar[brent,wti]       0.6832
     log_likelihood     aic     bic  n_params
dcc         -3246.4  6514.7  6568.7      11.0
ccc         -3301.6  6621.2  6665.4       9.0
```

The univariate rows reproduce a single-series fit: Brent's `alpha` and `beta` match the `garch_reg` fit above to the 4th decimal, because stage 1 is the same `arch` fit. The DCC rows are new. `dcc_a` is 0.028 and `dcc_b` is 0.969, so their sum is 0.997: the correlation is very persistent and moves slowly. `rbar` is the long-run correlation, 0.683.

DCC has 2 extra parameters and a log-likelihood 55 points higher than CCC (-3246.4 against -3301.6). AIC falls from 6621.2 to 6514.7, a gain of 106.5, and BIC from 6665.4 to 6568.7. Both criteria prefer the time-varying model, which matches how the data was built.

### What the model thinks the correlation was

`fit_data["cond_corr"]` holds the fitted correlation matrix for each training day. Averaging its off-diagonal over the calm and tight stretches shows whether the model followed the regime.

```python
cond_corr = dcc.fit_data["cond_corr"][:, 0, 1]
true_rho = pd.Series(rho[:1000])
for label, sl in [("days 1-500", slice(0, 500)), ("days 801-1000", slice(800, 1000))]:
    print(label, "true", round(float(true_rho.iloc[sl].mean()), 3), "dcc", round(float(cond_corr[sl].mean()), 3),
          "ccc", round(float(ccc.fit_data["cond_corr"][:, 0, 1][sl].mean()), 3))
```

```text
days 1-500 true 0.55 dcc 0.604 ccc 0.683
days 801-1000 true 0.9 dcc 0.883 ccc 0.683
```

The DCC path averages 0.60 in the calm stretch and 0.88 in the tight one, against true values of 0.55 and 0.90. The CCC path is 0.683 in both. The constant model is right on average and wrong in each regime.

### The four prediction types

`predict()` takes the dates to forecast and a `type`. All 4 return one row per forecast step.

```python
ahead = test[["date"]].iloc[:60]
num = dcc.predict(ahead.iloc[:3], type="numeric")
print(num.round(3).T.to_string())
```

```text
                        2023-11-06  2023-11-07  2023-11-08
.pred_brent                  0.030       0.030       0.030
.pred_brent_variance         1.682       1.703       1.724
.pred_brent_volatility       1.297       1.305       1.313
.pred_wti                    0.089       0.089       0.089
.pred_wti_variance           1.315       1.342       1.368
.pred_wti_volatility         1.147       1.158       1.169
```

`"numeric"` gives, for each series, `.pred_<series>` (the mean), `.pred_<series>_variance` and `.pred_<series>_volatility`. The Brent column matches the single-series forecast above, 1.682 for the first day. WTI's day-1 volatility is lower, 1.15.

```python
ci2 = dcc.predict(ahead.iloc[:3], type="conf_int")
print(ci2[[c for c in ci2.columns if c.endswith(("lower", "upper"))]].round(3).to_string())
```

```text
            .pred_brent_lower  .pred_brent_upper  .pred_wti_lower  .pred_wti_upper
2023-11-06             -2.512              2.572           -2.158            2.337
2023-11-07             -2.528              2.588           -2.181            2.359
2023-11-08             -2.543              2.603           -2.203            2.381
```

`"conf_int"` adds `_lower` and `_upper` columns for each series, using the marginal error quantiles. The `alpha` argument sets the tail probability. These are marginal intervals for each series. They say nothing about the 2 series moving together.

```python
cor = dcc.predict(ahead, type="correlation")
print(cor.iloc[[0, 9, 29, 59]].round({".pred_correlation": 3}).to_string(index=False))
print("ccc forecast", round(float(ccc.predict(ahead, type="correlation")[".pred_correlation"].iloc[0]), 3),
      "realised, first 60 test days", round(float(test["brent"].iloc[:60].corr(test["wti"].iloc[:60])), 3))
```

```text
 .step series_1 series_2       date  .pred_correlation
     1    brent      wti 2023-11-06              0.848
    10    brent      wti 2023-11-17              0.844
    30    brent      wti 2023-12-15              0.836
    60    brent      wti 2024-01-26              0.825
ccc forecast 0.683 realised, first 60 test days 0.91
```

`"correlation"` is a long table with one row per step and series pair. DCC starts at 0.848 and drifts down to 0.825 by day 60, pulled toward `rbar` by the Engle and Sheppard mean-reversion approximation. The realised correlation over those 60 days was 0.91, and CCC says 0.683. DCC is off by 0.06 and CCC by 0.23.

```python
cov = dcc.predict(ahead, type="covariance")
print(cov.head(3).round({".pred_covariance": 3}).to_string(index=False))
```

```text
 .step series_1 series_2       date  .pred_covariance
     1    brent    brent 2023-11-06             1.682
     1    brent      wti 2023-11-06             1.261
     1      wti      wti 2023-11-06             1.315
```

`"covariance"` has a row for each pair at each step, including the diagonal, so `brent`/`brent` is the Brent variance. The off-diagonal row is the covariance that feeds a hedge.

### From covariance to a hedge ratio

The minimum-variance hedge of a Brent exposure with WTI futures uses `h = Cov(Brent, WTI) / Var(WTI)`. The covariance forecast gives it for every step ahead.

```python
def hedge_ratio(cov_table):
    wide = cov_table.pivot(index=".step", columns=["series_1", "series_2"], values=".pred_covariance")
    return wide[("brent", "wti")] / wide[("wti", "wti")]

first60 = test.iloc[:60]
realised = np.cov(first60["brent"], first60["wti"])[0, 1] / first60["wti"].var()
h_dcc = hedge_ratio(cov)
h_ccc = hedge_ratio(ccc.predict(ahead, type="covariance"))
print(pd.DataFrame({"dcc": h_dcc, "ccc": h_ccc}).loc[[1, 30, 60]].round(3).to_string())
print("realised beta over the 60 days", round(float(realised), 3))
```

```text
         dcc    ccc
.step              
1      0.959  0.773
30     0.895  0.731
60     0.869  0.720
realised beta over the 60 days 1.025
```

The DCC ratio starts at 0.96 and falls to 0.87. The CCC ratio sits at 0.77 to 0.72. The realised ratio over those 60 days was 1.02. Both under-hedge, and CCC under-hedges by more. On day 1, a hedge sized from CCC leaves about a quarter of the Brent exposure open against the realised 1.02, and one sized from DCC leaves about 6%.

![Three panels: the fitted DCC and CCC correlation paths against the true correlation, the 60-day correlation forecasts against the realised 0.91, and the DCC and CCC hedge ratios against the realised beta of 1.02](../images/ch80_dcc_correlation.png)

*Left: the DCC path follows the regime shift, a few months late; the CCC line is the 0.68 average. Middle and right: both forecasts sit under the realised values, CCC by much more.*

## Volatility with its own shock: `stoch_vol_reg`

In a GARCH model the variance is a function of past returns, so given the data it has no randomness of its own. A **stochastic volatility** (SV) model gives the log-variance its own noise term:

```
r_t = mu + exp(h_t / 2) * z_t
h_t = mu_h + phi * (h_{t-1} - mu_h) + sigma_h * eta_t
```

`phi` plays the role of persistence and `sigma_h` is the volatility of volatility. The latent path `h` can't be computed from the returns, so the engine samples it with NUTS. `stoch_vol_reg` is a Bayesian model, and its only engine is `pymc`, which comes with the `bayes` extra (`pip install -e ".[bayes]"`).

PyMC isn't installed where this chapter was run, so the next block builds and inspects the specification and doesn't fit it.

```python
from py_parsnip import stoch_vol_reg

sv = stoch_vol_reg(distribution="t").set_engine("pymc", draws=500, tune=500, chains=2, random_seed=80)
print(sv.model_type, sv.engine)
print(sv.args)
print("pymc installed:", importlib.util.find_spec("pymc") is not None)
```

```text
stoch_vol_reg pymc
{'mean': 'constant', 'distribution': 't', 'return_type': 'none', 'draws': 500, 'tune': 500, 'chains': 2, 'random_seed': 80}
pymc installed: False
```

The engine arguments (`draws`, `tune`, `chains`, `random_seed`) ride on the spec next to the model arguments. With the extra installed, the fit and forecast calls are the same as for the other raw-path models:

```py
sv_fit = sv.fit(train, "brent ~ date")
_, sv_coefs, sv_stats = sv_fit.extract_outputs()          # mu, mu_h, phi, sigma_h (and nu for "t")
sv_fc = sv_fit.predict(horizon.iloc[:20], type="conf_int")  # .pred, .pred_lower, .pred_upper,
                                                            # .pred_variance, .pred_volatility
```

Sampling takes longer than the `arch` fits (it wasn't timed here, since PyMC isn't installed). Check `rhat` and divergences before you read the posterior, the same way you would for any NUTS fit.

The `pymc` engine is also available for `garch_reg`. `garch_reg(distribution="t").set_engine("pymc", draws=500, tune=500, chains=2)` gives a Bayesian GARCH(1,1) with posterior draws for `omega`, `alpha`, `beta` and `nu`. It supports `p = q = 1`, `vol="garch"` and normal or Student-t errors, and raises `NotImplementedError` for anything else, pointing you back to the `arch` engine. Use it when you want parameter uncertainty on the persistence, which the `arch` fit reports only as a standard error.

## Long memory: `arfima_reg`

GARCH and SV models describe how big the shocks are. ARFIMA describes how long a shock lasts in the level or the spread. An ARMA model's autocorrelations decay exponentially: after a few dozen lags they are gone. Some commodity series, such as a benchmark spread or realised volatility, can keep a small but measurable autocorrelation out to lag 100 or more. That's long memory, and ARFIMA captures it with a fractional differencing parameter `d` between 0 and 0.5.

The next block simulates a Brent/WTI spread in $/bbl with `d = 0.35`, fits `arfima_reg`, and fits an ARMA(1,1) with `arima_reg` for comparison.

```python
import warnings
from py_parsnip import arfima_reg, arima_reg
from scipy.special import gammaln

rng = np.random.default_rng(81)
m, d_true = 1000, 0.35
k = np.arange(1, 3 * m)
psi = np.concatenate([[1.0], np.cumprod((k - 1 + d_true) / k)])      # MA(infinity) weights of (1 - L)^-d
eps = rng.standard_normal(len(psi) + m)
x = np.convolve(eps, psi, mode="full")[len(psi): len(psi) + m]
spread = pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=m), "spread": 2.0 + 0.8 * x})
sp_train, sp_test = spread.iloc[:800], spread.iloc[800:]

af = arfima_reg().fit(sp_train, "spread ~ date")
_, af_coefs, _ = af.extract_outputs()
print(af_coefs[["variable", "coefficient", "std_error"]].round(3).to_string(index=False))
print("d", round(af.fit_data["d"], 3), "se", round(af.fit_data["se_d"], 3), "true", d_true)
```

```text
 variable  coefficient  std_error
        d        0.415       0.03
intercept        2.040        NaN
   sigma2        0.633        NaN
d 0.415 se 0.03 true 0.35
```

`d` is estimated jointly with the ARMA terms, constrained to (-0.5, 0.5), by a Whittle likelihood (`method="whittle"`, the default; `method="css"` minimises the conditional sum of squares instead). The engine name is `mle`, the default for `arfima_reg`. The estimate is 0.415 against a true 0.35, with a standard error of 0.030, so it overshoots by about 2 standard errors. Estimating `d` from 800 points is hard, and the estimate is better read as "clearly positive, somewhere between 0.3 and 0.45" than as a precise number.

### What the memory looks like

The implied autocorrelation of a fractionally differenced process, `rho(k) = Gamma(k + d) Gamma(1 - d) / (Gamma(k - d + 1) Gamma(d))`, decays like `k^(2d - 1)`: slowly. An ARMA(1,1) decays like `phi^k`.

```python
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    arma = arima_reg(non_seasonal_ar=1, non_seasonal_ma=1).fit(sp_train, "spread ~ date")
arma_c = arma.extract_outputs()[1].set_index("variable")["coefficient"]
phi, theta = float(arma_c["ar.L1"]), float(arma_c["ma.L1"])
d_hat = float(af.fit_data["d"])
lags = np.array([1, 5, 10, 20, 40, 100])

def acf_arfima(k, d):
    return np.exp(gammaln(k + d) + gammaln(1 - d) - gammaln(k - d + 1) - gammaln(d))

def acf_arma11(k, phi, theta):
    rho1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta ** 2)
    return rho1 * phi ** (k - 1)

print(pd.DataFrame({"lag": lags, "arfima": acf_arfima(lags, d_hat), "arma(1,1)": acf_arma11(lags, phi, theta),
                    "true d=0.35": acf_arfima(lags, d_true)}).round(3).to_string(index=False))
```

```text
 lag  arfima  arma(1,1)  true d=0.35
   1   0.710      0.550        0.538
   5   0.543      0.226        0.335
  10   0.483      0.075        0.273
  20   0.430      0.008        0.221
  40   0.382      0.000        0.180
 100   0.327      0.000        0.137
```

At lag 100 the ARMA(1,1) has decayed to zero, while the fitted ARFIMA still implies an autocorrelation of 0.33 and the true process has 0.14. The ARFIMA tail is too fat because `d` came out too high, which shows how sensitive the long-lag numbers are to that one parameter. Still, the shape is right: slow decay that an ARMA model can't produce. For a spread you hold for months, that changes how long you expect a dislocation to last.

![Autocorrelation against lag for the spread: the ARFIMA-implied curve, the ARMA(1,1)-implied curve, the true d=0.35 curve and the sample ACF of the 800 training days](../images/ch80_arfima_acf.png)

*The ARFIMA curve sits above the truth because `d` was overestimated. The sample ACF of 800 points lies between the two models: sample autocorrelations at long lags are biased towards zero, so the plot supports "ARMA decays too fast", not a value of `d`.*

### Does it forecast better?

```python
y_test = sp_test["spread"].to_numpy()
future = sp_test[["date"]]
pa = af.predict(future, type="numeric")[".pred"].to_numpy()
pm = arma.predict(future, type="numeric")[".pred"].to_numpy()
def rmse(p, a, b):
    return round(float(np.sqrt(np.mean((y_test[a:b] - p[a:b]) ** 2))), 3)
windows = [(0, 20), (20, 100), (100, 200)]
print(pd.DataFrame({"arfima": [rmse(pa, *w) for w in windows], "arma(1,1)": [rmse(pm, *w) for w in windows],
                    "train mean": [round(float(np.sqrt(np.mean((y_test[a:b] - sp_train["spread"].mean()) ** 2))), 3)
                                   for a, b in windows]},
                   index=["days 1-20", "days 21-100", "days 101-200"]).to_string())
```

```text
              arfima  arma(1,1)  train mean
days 1-20      0.681      0.659       0.759
days 21-100    0.905      0.889       0.885
days 101-200   0.858      0.857       0.857
```

ARFIMA doesn't win. Its RMSE is slightly above the ARMA model's in the first 2 windows and level in the third. Both beat the training mean in days 1 to 20 (0.68 and 0.66 against 0.76) and neither does in days 21 to 100 (0.91 and 0.89 against 0.89). A 200-day point forecast of a mean-reverting spread is mostly its mean either way. Reach for ARFIMA when you need the right persistence, for example to size a holding period. Don't expect a lower RMSE from it.

## Plotting the fitted paths

The conditional volatility and correlation are the products you'd put in front of a risk committee. Save them to a file with the Agg backend.

```python
import tempfile, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(train["date"], np.sqrt(dcc.fit_data["cond_var"][:, 0]), label="Brent")
axes[0].plot(train["date"], np.sqrt(dcc.fit_data["cond_var"][:, 1]), label="WTI")
axes[0].set_ylabel("daily volatility, %"); axes[0].legend()
axes[1].plot(train["date"], dcc.fit_data["cond_corr"][:, 0, 1], label="dcc")
axes[1].axhline(float(ccc.fit_data["cond_corr"][0, 0, 1]), color="grey", linestyle="--", label="ccc")
axes[1].set_ylabel("Brent/WTI correlation"); axes[1].legend()
out_png = os.path.join(tempfile.mkdtemp(), "vol_corr.png")
fig.savefig(out_png, dpi=80); plt.close(fig)
print(os.path.getsize(out_png) > 0)
```

```text
True
```

## When these models mislead

| Model | What it gets right | Where it misleads |
|---|---|---|
| `garch_reg` | Short-horizon volatility, clustering, half-life of a shock | Forecasts revert to the long-run level, so a single 250-day forecast scored worse than a constant here |
| `garch_multivariate_reg` (DCC) | Correlation that drifts, covariance for hedging | Forecast correlation reverts to `rbar`, which averages the whole sample, so it lags a regime change. The correlation stage always uses a Gaussian quasi-likelihood |
| `garch_multivariate_reg` (CCC) | A baseline to test DCC against | Right on average, wrong in every regime |
| `stoch_vol_reg` | Volatility of volatility, full posterior | Needs the `bayes` extra, sampling time, and convergence checks |
| `arfima_reg` | The shape of slow autocorrelation decay | `d` is imprecise on a few hundred points, the long-lag tail is sensitive to it, and the point forecast gain was nil here |

3 more cautions apply to all of them. The models describe returns, so check that you're passing returns and not prices. `garch_reg` and `stoch_vol_reg` accept `return_type="log_return"` to do the conversion, and `"diff"` for a series that can go negative, such as WTI on 2020-04-20. A short window leaves little to estimate persistence from, so test the estimates on a shorter sample (Exercise 1). And a correlation forecast is a central estimate. When 2 benchmarks decouple, as in a pipeline outage or a sanctions shock, the correlation can fall faster than the model allows.

## Summary

- `garch_reg(engine="arch")` (install with `pip install -e ".[garch]"`) returns a conditional variance forecast in `.pred_variance`. The forecast starts from today's variance and reverts to the long-run level at a speed set by persistence, 23 days to half here.
- `vol=` and `distribution=` swap the variance equation and the error law. Compare AIC and BIC, then compare forecasts out of sample.
- `garch_reg(ma_order=q)` fits a two-step ARMA-GARCH (ARIMA mean, then zero-mean GARCH on its residuals). On MA(1) data it found `ma[1]` = 0.444 and persistence 0.986 where the constant-mean fit gave 0.957; criteria are reported as `garch_stage_*` and are not joint.
- `garch_multivariate_reg` fits per-series GARCH models and a CCC or DCC correlation. Its 4 prediction types are `numeric`, `conf_int`, `correlation` and `covariance`, and the covariance forecast gives a hedge ratio directly.
- On data with a correlation regime shift, DCC improved AIC by 106 points over CCC and forecast a correlation of 0.85 against 0.91 realised, where CCC forecast 0.68.
- `stoch_vol_reg` and the `pymc` engine of `garch_reg` need the `bayes` extra. They add parameter uncertainty and a separate shock to the variance.
- `arfima_reg(engine="mle")` estimates the fractional differencing parameter `d`. It reproduces the slow decay of the autocorrelation, but its tail is sensitive to `d`, and it didn't improve the point forecast on this spread.

## Exercises

1. Refit `garch_reg` on the first 500 training days and compare persistence with the 1,000-day fit. How much does the half-life move?
2. Change `rho` in the data block so the correlation steps from 0.55 to 0.90 at day 700 with no smoothing. Does DCC still beat CCC by AIC, and how does the forecast at day 1 change?
3. Fit `garch_multivariate_reg(distribution="t")` and compare `dcc_b` and the AIC with the normal fit.
4. Set `arfima_reg(fractional_d=0.2)` to hold `d` fixed and compare its AIC with the free-`d` fit.
5. With PyMC installed, fit `stoch_vol_reg` on `brent ~ date` and compare its volatility path with the GARCH one.

## Related chapters

- [Chapter 21: Time series forecasting](21-time-series-forecasting.md) covers the mean models (`arima_reg` and relatives) that ARFIMA extends.
- [Chapter 31: Financial time series analysis](31-financial-time-series-analysis.md) applies `garch_reg` to real WTI and Brent prices, scores variance forecasts with QLIKE and backtests Value-at-Risk.
