# Chapter 46: Financial Time Series Analysis

## Learning Objectives

- Explain why prices are modelled through returns, and show it with an ADF test on levels versus log returns
- Detect volatility clustering with an ARCH-LM test and model it with `garch_reg` (GARCH(1,1), Student-t errors)
- Score variance forecasts out of sample with QLIKE against a constant and a 20-day rolling variance
- Handle the negative WTI print of 2020-04-20, which breaks log returns
- Build trailing and forward 5-day targets, and report an out-of-sample R-squared you can defend
- Backtest a 1% Value-at-Risk (VaR) forecast and compare the breach rate with the nominal rate

## Introduction

Financial series differ from the demand and sales series in earlier chapters in three ways that decide how you model them. Prices are close to a random walk, so the level carries almost no forecastable information about the next change. The size of the changes is not constant: calm weeks are followed by calm weeks and violent weeks by violent ones (volatility clustering). And the data has accidents, such as a price that goes negative.

This chapter works on one real series throughout: the front-month crude oil futures rows (`Crude Oil`, ticker `CL=F`, WTI) of `_md/__data/all_commodities_futures_collection.csv`, with `Brent Crude Oil` (`BZ=F`) as a second series. Every number printed below came from running the code in the order shown. The file is in the repository, so nothing here needs a download.

![Style A: series → regime detection (calm / turbulent) → volatility features. Volatility clustering is the regime that GARCH models.](../images/style-a/sa_ch31_regime.png)

> **py-tidymodels Extra:** `garch_reg` (engine `arch`, install with `pip install -e ".[garch]"`) is a parsnip model whose object of interest is the *variance*. `predict` returns the mean in `.pred` and the h-step conditional variance in `.pred_variance`, and `extract_outputs()` returns the usual three data frames.

## 31.1 The data, and the print that breaks logs

```python
import numpy as np, pandas as pd
from pathlib import Path

raw = pd.read_csv("_md/__data/all_commodities_futures_collection.csv", parse_dates=["date"])
wti = raw[raw.commodity == "Crude Oil"].sort_values("date").set_index("date")["close"]
brent = raw[raw.commodity == "Brent Crude Oil"].sort_values("date").set_index("date")["close"]

print("WTI   rows:", len(wti), "| first", wti.index.min().date(), "| last", wti.index.max().date())
print("Brent rows:", len(brent), "| first", brent.index.min().date(), "| last", brent.index.max().date())
print("WTI minimum close: %.2f on %s" % (wti.min(), wti.idxmin().date()))
print(wti["2020-04-16":"2020-04-23"].round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">WTI   rows: 5984 | first 2000-08-23 | last 2024-06-24
Brent rows: 4196 | first 2007-07-30 | last 2024-06-24
WTI minimum close: -37.63 on 2020-04-20
date
2020-04-16    19.87
2020-04-17    18.27
2020-04-20   -37.63
2020-04-21    10.01
2020-04-22    13.78
2020-04-23    16.50
Name: close, dtype: float64</div>


WTI closed at -37.63 on 2020-04-20, when the May contract expired with no buyers. A log of that number does not exist, and the return into and out of that day does not either.

```python
from py_parsnip import garch_reg

with np.errstate(all="ignore"):
    naive = np.log(wti).diff()
print("NaN log prices:", int(np.isnan(np.log(wti)).sum()),
      "| NaN log returns (the print and the day after):", int(naive.iloc[1:].isna().sum()))

wti_df = wti.reset_index().rename(columns={"close": "price"})
try:
    garch_reg(return_type="log_return").fit(wti_df, "price ~ date")
except ValueError as e:
    print("ValueError:", e)

# The fix: stop the sample before the print (or use price differences)
pre = wti[wti.index < "2020-04-01"]
ret = 100 * np.log(pre).diff().dropna()          # percent log returns
print("clean sample:", ret.index.min().date(), "to", ret.index.max().date(), "n =", len(ret))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NaN log prices: 1 | NaN log returns (the print and the day after): 2
ValueError: garch_reg(return_type='log_return') needs strictly positive prices, but 1 value(s) are <= 0 (min=-37.63). Use return_type='diff' (price differences) or truncate the sample before the first non-positive price.
clean sample: 2000-08-24 to 2020-03-31 n = 4918</div>


Two fixes work. Stop the sample before the print (what we do here), or model price differences instead of log returns: `garch_reg(return_type="diff")` accepts non-positive prices. Do not clip the price to a small positive number; that invents a return of several thousand percent. The library refuses, with a message that names both fixes, rather than silently dropping the row.

## 31.2 Levels versus returns: ADF

```python
from statsmodels.tsa.stattools import adfuller

ret = ret[ret.index >= "2010-01-01"]
lvl = pre[pre.index >= "2010-01-01"]
for name, s in [("log price level", np.log(lvl)), ("percent log return", ret)]:
    stat, p, *_ = adfuller(s, autolag="AIC")
    print(f"ADF {name:20s} stat = {stat:7.2f}   p = {p:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ADF log price level      stat =   -0.31   p = 0.9236
ADF percent log return   stat =  -12.44   p = 0.0000</div>


The log price level cannot reject a unit root (p = 0.92), so a regression on levels has no stable mean to learn. Percent log returns reject it decisively. Model returns, or changes, and leave prices alone.

## 31.3 Volatility clustering: ARCH-LM

Returns are close to unpredictable in their mean, but their size is not.

```python
from statsmodels.stats.diagnostic import het_arch

resid = ret - ret.mean()
lm, lm_p, f, f_p = het_arch(resid, nlags=10)
print(f"ARCH-LM (10 lags) on returns:         LM = {lm:7.1f}  p = {lm_p:.3g}")
lm2, lm2_p, *_ = het_arch(np.random.default_rng(0).standard_normal(len(ret)), nlags=10)
print(f"ARCH-LM (10 lags) on iid noise, same n: LM = {lm2:7.1f}  p = {lm2_p:.3f}")
print("lag-1 autocorr of returns: %.3f | of squared returns: %.3f" % (
    ret.autocorr(1), (resid**2).autocorr(1)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ARCH-LM (10 lags) on returns:         LM =   769.2  p = 8.74e-159
ARCH-LM (10 lags) on iid noise, same n: LM =     9.4  p = 0.491
lag-1 autocorr of returns: -0.093 | of squared returns: 0.381</div>


Squared returns are strongly autocorrelated (0.38) while the returns themselves hardly are (-0.09), and the ARCH-LM test rejects "no ARCH effects" with p of about 1e-159. The control row shows the test stays quiet on pure noise of the same length (p = 0.49), so the rejection is not an artefact of sample size.

## 31.4 GARCH(1,1) with Student-t errors: `garch_reg`

GARCH(1,1) says today's variance is a constant plus a share of yesterday's squared surprise (`alpha`) plus a share of yesterday's variance (`beta`). Student-t errors let the tails be heavier than normal, with `nu` the degrees of freedom. We hold out the last 250 trading days before April 2020 and fit on the rest.

```python
HOLD = 250
data = ret.reset_index(); data.columns = ["date", "r"]
train, test = data.iloc[:-HOLD], data.iloc[-HOLD:]
fit = garch_reg(distribution="t").fit(train, "r ~ date")   # series already is a return
outputs, coefs, stats = fit.extract_outputs()
print(coefs[["variable", "coefficient", "std_error", "p_value"]].round(4).to_string(index=False))
print(stats[stats.metric.isin(["persistence", "log_likelihood", "aic", "qlike"])][["metric", "value", "split"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">variable  coefficient  std_error  p_value
      mu       0.0350     0.0332   0.2917
   omega       0.0337     0.0152   0.0264
alpha[1]       0.0640     0.0131   0.0000
 beta[1]       0.9290     0.0145   0.0000
      nu       7.5803     1.1887   0.0000
        metric        value split
log_likelihood -4676.552899 train
           aic  9363.105799 train
   persistence     0.993027 train
         qlike     2.226567 train</div>


`alpha + beta` is 0.993: a volatility shock fades slowly, over weeks. `nu` is about 7.6, so tails are clearly heavier than normal. The mean `mu` is not significantly different from zero, as expected.

`garch_reg` wraps the `arch` package, so a direct `arch` fit on the same data is the obvious cross-check.

```python
from arch import arch_model

direct = arch_model(train["r"].to_numpy(), mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
cmp = pd.DataFrame({"garch_reg": coefs.set_index("variable")["coefficient"],
                    "arch direct": direct.params.rename({"Const": "mu"})})
print(cmp.round(4))
print("max abs difference:", float((cmp["garch_reg"] - cmp["arch direct"]).abs().max()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          garch_reg  arch direct
mu           0.0350       0.0350
omega        0.0337       0.0337
alpha[1]     0.0640       0.0640
beta[1]      0.9290       0.9290
nu           7.5803       7.5803
max abs difference: 0.0</div>


The two agree to the printed precision, which confirms the wrapper estimates what `arch` estimates. (`garch_reg` also handles `arch`'s internal rescaling for you and reports `omega` back in original units.)

Multi-step forecasts come from `predict`. Variance reverts toward its long-run level, here about 2.2% daily volatility, so over five days it creeps up from 1.49%:

```python
future = pd.DataFrame({"date": pd.bdate_range(train["date"].iloc[-1] + pd.Timedelta(days=1), periods=5)})
p5 = fit.predict(future, type="conf_int", alpha=0.10)   # 90% interval; the default alpha=0.05 gives 95%
print(p5[[c for c in p5.columns if c.startswith(".pred")]].round(3).to_string(index=False))
params = fit.fit_data["result"].params
print("long-run daily vol implied by the fit: %.3f%%" % np.sqrt(params["omega"] / (1 - params["alpha[1]"] - params["beta[1]"])))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;"> .pred  .pred_lower  .pred_upper  .pred_variance  .pred_volatility
 0.035       -2.355        2.425           2.213             1.488
 0.035       -2.365        2.435           2.231             1.494
 0.035       -2.375        2.445           2.249             1.500
 0.035       -2.385        2.455           2.267             1.506
 0.035       -2.394        2.464           2.285             1.512
long-run daily vol implied by the fit: 2.200%</div>


## 31.5 Scoring variance forecasts out of sample

There is no observed "true variance", so we score each forecast against the squared surprise of the day, using QLIKE: the average of `log(h) + e^2 / h`, where `h` is the variance forecast and `e` the return minus its mean. QLIKE is lower for a better variance forecast and, unlike squared error on variances, is not dominated by the few huge days.

We compare three one-day-ahead forecasts over the 250 held-out days. The GARCH parameters are frozen at their training values, but its variance recursion sees each new return. The rolling forecast uses only the 20 returns before the day (`shift(1)`).

```python
rt = data["r"].to_numpy()
k = len(train)
params = fit.fit_data["result"].params
frozen = arch_model(rt, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(params.values)
h_garch = (np.asarray(frozen.conditional_volatility) ** 2)[k:]       # variance for day t, from data to t-1
mu = params["mu"]
e2 = (rt[k:] - mu) ** 2                                              # squared surprise (variance proxy)

h_const = np.full(HOLD, np.var(rt[:k]))
roll20 = pd.Series(rt).rolling(20).var().shift(1).to_numpy()[k:]     # only data up to t-1

def qlike(h, e2):
    return float(np.mean(np.log(h) + e2 / h))

for name, h in [("GARCH(1,1)-t", h_garch), ("constant variance", h_const), ("20-day rolling variance", roll20)]:
    print(f"QLIKE {name:24s} {qlike(h, e2):6.3f}")
print("lower is better; the test window is the last", HOLD, "trading days before April 2020")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">QLIKE GARCH(1,1)-t              3.196
QLIKE constant variance         5.130
QLIKE 20-day rolling variance   3.410
lower is better; the test window is the last 250 trading days before April 2020</div>


GARCH-t beats the constant variance clearly (3.20 against 5.13) and the 20-day rolling variance by a smaller margin (3.41). The rolling variance is a hard benchmark to beat, since it adapts to the regime, which is the reason to test against it and not only against a constant.

### A second series: Brent

```python
b_ret = 100 * np.log(brent[(brent.index >= "2010-01-01") & (brent.index < "2020-04-01")]).diff().dropna()
bd = b_ret.reset_index(); bd.columns = ["date", "r"]
bt, bh = bd.iloc[:-HOLD], bd.iloc[-HOLD:]
bfit = garch_reg(distribution="t").fit(bt, "r ~ date")
bp = bfit.fit_data["result"].params
print("Brent ADF on returns p = %.4f | ARCH-LM p = %.3g" % (adfuller(b_ret)[1], het_arch(b_ret - b_ret.mean(), nlags=10)[1]))
print(bfit.extract_outputs()[1][["variable", "coefficient"]].round(4).to_string(index=False))
bk = len(bt); brt = bd["r"].to_numpy()
bfrozen = arch_model(brt, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(bp.values)
bh_g = (np.asarray(bfrozen.conditional_volatility) ** 2)[bk:]
be2 = (brt[bk:] - bp["mu"]) ** 2
bh_c = np.full(HOLD, np.var(brt[:bk])); bh_r = pd.Series(brt).rolling(20).var().shift(1).to_numpy()[bk:]
print("Brent QLIKE  GARCH %.3f | constant %.3f | rolling-20 %.3f" % (qlike(bh_g, be2), qlike(bh_c, be2), qlike(bh_r, be2)))
from scipy import stats as sps
bz = sps.t.ppf(0.01, bp["nu"]) * np.sqrt((bp["nu"] - 2) / bp["nu"])
bb = int((brt[bk:] < bp["mu"] + bz * np.sqrt(bh_g)).sum())
print("Brent 1%% VaR breaches: %d of %d = %.1f%%" % (bb, HOLD, 100 * bb / HOLD))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Brent ADF on returns p = 0.0000 | ARCH-LM p = 4.23e-67
variable  coefficient
      mu       0.0277
   omega       0.0239
alpha[1]       0.0609
 beta[1]       0.9357
      nu       5.0613
Brent QLIKE  GARCH 3.080 | constant 4.303 | rolling-20 3.329
Brent 1% VaR breaches: 7 of 250 = 2.8%</div>


The pattern repeats: ARCH effects are overwhelming, persistence is again near 0.997 (alpha + beta = 0.0609 + 0.9357), and GARCH-t beats both benchmarks on QLIKE (3.08 against 4.30 and 3.33).

![Top: GARCH, 20-day rolling and constant volatility forecasts over the 250 test days. Bottom: daily returns with the GARCH and historical-simulation 1% VaR lines and the eight GARCH breaches marked.](../images/ch31_garch_var_backtest.png)

*WTI daily returns, 250 trading days before April 2020, computed by the code in this section and the previous one. Both volatility forecasts jump only after a large move, never before it, and three of the eight GARCH breaches fall in the last 20 days of the window.*

## 31.6 A 1% Value-at-Risk backtest

A 1% one-day VaR is a loss threshold that the return should fall below on only 1% of days. From the GARCH forecast it is `mu + z * sqrt(h)`, with `z` the 1% quantile of a unit-variance Student-t. A well-calibrated forecast has a breach rate near 1%. Over 250 days we expect 2.5 breaches, so the count is small and a Kupiec likelihood-ratio test gives the formal answer.

> **Beyond the library:** py-tidymodels has no VaR backtest yet. The block below is hand-written: `scipy` supplies the Student-t quantile and the chi-squared tail, and `arch` (through `garch_reg`) supplies the variance. Check it before relying on it; it is a teaching sketch and has not been validated as a risk system.

```python
from scipy import stats as sps

nu = params["nu"]
z01 = sps.t.ppf(0.01, nu) * np.sqrt((nu - 2) / nu)   # 1% quantile of the unit-variance Student-t
var_garch = mu + z01 * np.sqrt(h_garch)
var_hist = np.full(HOLD, np.quantile(rt[:k], 0.01))  # fixed historical-simulation VaR
r_oos = rt[k:]

def kupiec_p(breaches, n, p=0.01):
    x = int(breaches)
    ll = lambda q: x * np.log(q) + (n - x) * np.log(1 - q) if 0 < q < 1 else 0.0
    lr = -2 * (ll(p) - ll(x / n))
    return float(sps.chi2.sf(lr, 1))

for name, v in [("GARCH(1,1)-t", var_garch), ("historical simulation", var_hist)]:
    b = int((r_oos < v).sum())
    print(f"{name:22s} breaches {b:2d} of {HOLD} = {b/HOLD:5.1%}  (nominal 1.0%, expected {0.01*HOLD:.1f})  Kupiec p = {kupiec_p(b, HOLD):.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">GARCH(1,1)-t           breaches  8 of 250 =  3.2%  (nominal 1.0%, expected 2.5)  Kupiec p = 0.005
historical simulation  breaches 11 of 250 =  4.4%  (nominal 1.0%, expected 2.5)  Kupiec p = 0.000</div>


Both methods under-cover the tail. GARCH-t breaches 3.2% of days against 1% nominal (8 breaches where 2.5 were expected, Kupiec p = 0.005), and a fixed historical-simulation threshold is worse at 4.4%. Brent's GARCH-t breach rate is 2.8% (7 of 250). The window leads into the March 2020 collapse, which is exactly when a model fitted on calmer years under-reacts. GARCH-t is the better of the two but is not calibrated at the 1% tail; widen the threshold, use a longer-tailed distribution or refit more often before using it for limits.

## 31.7 Trailing versus forward targets, and an honest out-of-sample R-squared

An earlier version of this chapter reported an R-squared of 0.812 for a "5-day return" model on a `stock_prices.csv` file. The file was never in the repository, so the number cannot be reproduced. The setup it described, a 5-day return target built from the same closing prices as the same-day indicators, is the standard way to get a large R-squared by accident, so here is why with real data.

A *trailing* 5-day return covers days t-4 to t and is known at the close of day t. A *forward* 5-day return covers t+1 to t+5 and is the thing you want to forecast. Features built from the last five days (a 5-day mean return, say) are a rearrangement of the trailing target. Scored against the training mean, on a chronological 80/20 split:

```python
px = wti[(wti.index >= "2010-01-01") & (wti.index < "2020-04-01")]
r = 100 * np.log(px).diff()
df = pd.DataFrame({"r": r})
df["trail5"] = r.rolling(5).sum()                    # return over t-4..t  (known at the close of t)
df["fwd5"] = r[::-1].rolling(5).sum()[::-1].shift(-1)  # return over t+1..t+5 (what we want to forecast)
df["mean5"] = r.rolling(5).mean()                    # a typical "momentum" feature built from the last 5 days
df["vol20"] = r.rolling(20).std()
df["lag_r"] = r.shift(1)
df = df.dropna()
feats = ["r", "mean5", "vol20", "lag_r"]

def oos_r2(y_tr, y_te, p_te):
    """R2 against the TRAINING mean: the forecast you could have made."""
    return 1 - np.sum((y_te - p_te) ** 2) / np.sum((y_te - y_tr.mean()) ** 2)

cut = int(len(df) * 0.8)
tr, te = df.iloc[:cut], df.iloc[cut:]
from sklearn.linear_model import LinearRegression
for target in ["trail5", "fwd5"]:
    m = LinearRegression().fit(tr[feats], tr[target])
    print(f"target {target:7s}  in-sample R2 {m.score(tr[feats], tr[target]):6.3f}   out-of-sample R2 {oos_r2(tr[target], te[target], m.predict(te[feats])):7.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">target trail5   in-sample R2  1.000   out-of-sample R2   1.000
target fwd5     in-sample R2  0.008   out-of-sample R2  -0.044</div>


The trailing target is "predicted" perfectly (R-squared 1.000) because the feature is the target divided by five. The forward target, which is a forecast, has out-of-sample R-squared of -0.044: slightly worse than predicting the training mean. That is the plain result for 5-day crude returns from these simple features, and it is typical of liquid markets.

The same trap appears in levels:

```python
lv = px.to_frame("p")
lv["p_fwd5"] = lv["p"].shift(-5)
lv = lv.dropna()
c2 = int(len(lv) * 0.8)
a, b2 = lv.iloc[:c2], lv.iloc[c2:]
m = LinearRegression().fit(a[["p"]], a["p_fwd5"])
print("price level in 5 days from today's price: out-of-sample R2 %.3f" % oos_r2(a["p_fwd5"], b2["p_fwd5"], m.predict(b2[["p"]])))
print("the same forecast, scored as a change:     out-of-sample R2 %.3f" % oos_r2(a["p_fwd5"] - a["p"], b2["p_fwd5"] - b2["p"], m.predict(b2[["p"]]) - b2["p"]))
print("no-change forecast, RMSE %.2f $/bbl" % np.sqrt(np.mean((b2["p_fwd5"] - b2["p"]) ** 2)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">price level in 5 days from today's price: out-of-sample R2 0.973
the same forecast, scored as a change:     out-of-sample R2 -0.015
no-change forecast, RMSE 3.02 $/bbl</div>


Predicting the price level in five days from today's price scores 0.973, which sounds impressive and says only that prices are persistent. Scored on the 5-day change, the identical forecast is -0.015. A no-change forecast is wrong by about $3 per barrel on average (RMSE). Report R-squared on returns or changes, against the training mean, from a chronological split with targets that start after the features end.

## 31.8 Technical indicators as features

The recipe steps for indicators (`step_oscillators`, `step_volatility`, `step_trend`, `step_risk`) build features from the window ending at the current row, so they are safe as predictors of a forward target and unsafe for a trailing one. Column names include the source column:

```python
from py_recipes import Recipe

wti_ohlc = (raw[raw.commodity == "Crude Oil"].sort_values("date")
            .query("date >= '2010-01-01' and date < '2020-04-01'")[["date", "open", "high", "low", "close"]]
            .reset_index(drop=True))
wti_ohlc["target"] = wti_ohlc["close"].shift(-5) / wti_ohlc["close"] - 1      # forward 5-day change
rec = (Recipe("target ~ .")
       .step_oscillators("date", "close", rsi_periods=[14], macd=False, stochastic=False)
       .step_volatility("date", "close", high_col="high", low_col="low", atr=True, atr_periods=[14], bbands=False))
baked = rec.prep(wti_ohlc.dropna()).bake(wti_ohlc.dropna())
print([c for c in baked.columns if c not in ("open", "high", "low", "close", "target")])
feat = [c for c in baked.columns if c.endswith(("rsi_14", "atr_14"))]
print(baked[["date", "close"] + feat].tail(3).round(2).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'close_rsi_14', 'close_atr_14']
      date  close  close_rsi_14  close_atr_14
2020-03-20  22.43         20.91          5.22
2020-03-23  23.36         21.84          5.30
2020-03-24  24.01         23.24          5.32</div>


Panel data uses `group_col`; see the recipe reference for the full parameter lists of `step_trend`, `step_risk` and `step_detect_regime`. Whether such indicators add forecasting skill beyond what Section 31.7 found should be tested out of sample before they are trusted.

## Optional pytimetk path

There is no forced swap. A caller may keep calling pytimetk directly. The recipe steps `step_oscillators`, `step_volatility`, `step_trend` and `step_lag` are a second path for the same indicators inside a recipe. They are not a replacement for a direct pytimetk call. `prep` and `bake` carry the recipe path with the rest of the pipeline. The pytimetk functions stay available on their own.

The comparison below is RSI. `recipe().step_oscillators` bakes the column. `pytimetk.finance.augment_rsi` is called with the same `date_column`, `close_column` and `periods`, and with `reduce_memory=False`, which is what the step passes. The RSI column name is read off the bake. `np.allclose` checks the rows where both copies are finite.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
import pytimetk

rng = np.random.default_rng(31)
n = 80
frame = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "close": 50.0 + np.cumsum(rng.normal(0.0, 0.4, n)),
    }
)
periods = [14]
baked = (
    recipe()
    .step_oscillators("date", "close", rsi_periods=periods, macd=False, stochastic=False)
    .prep(frame)
    .bake(frame)
)
rsi_col = next(column for column in baked.columns if column not in frame.columns and "rsi" in column)
direct = pytimetk.finance.augment_rsi(
    frame,
    date_column="date",
    close_column="close",
    periods=periods,
    reduce_memory=False,
)
finite = np.isfinite(baked[rsi_col].to_numpy(dtype=float)) & np.isfinite(
    direct[rsi_col].to_numpy(dtype=float)
)
print(rsi_col, int(finite.sum()))
assert finite.any()
assert np.allclose(
    baked[rsi_col].to_numpy(dtype=float)[finite],
    direct[rsi_col].to_numpy(dtype=float)[finite],
)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">close_rsi_14 67</div>


The same comparison, written out, is in `notebooks/31-step-oscillators-pytimetk-parity.ipynb`.

## Summary

Crude oil prices are non-stationary (ADF p = 0.92) while their log returns are not (p < 0.0001), and returns show strong ARCH effects. `garch_reg` fits a GARCH(1,1) with Student-t errors (persistence 0.993, nu 7.6 for WTI), matching a direct `arch` fit, and beats both a constant and a 20-day rolling variance on out-of-sample QLIKE for WTI and Brent. Its 1% VaR still breached 3.2% of days. The -37.63 print of 2020-04-20 breaks log returns; stop the sample before it or use differences. A forecast of forward 5-day returns has out-of-sample R-squared of about zero; high values come from trailing targets or from scoring levels.

## Exercises

1. Refit `garch_reg(distribution="t", o=1)` (GJR-GARCH) on the WTI training sample. Does the asymmetry term improve AIC?
2. Repeat the VaR backtest at 5% and compare the breach rate with 5%.
3. Fit WTI with `return_type="diff"` over the full sample including 2020-04-20. What happens to the variance forecast around that date?
4. Re-estimate the GARCH every 20 days instead of freezing parameters. Does the 1% breach rate move toward nominal?
5. Build the forward 5-day target for Brent and report its out-of-sample R-squared. Is it different from WTI?
