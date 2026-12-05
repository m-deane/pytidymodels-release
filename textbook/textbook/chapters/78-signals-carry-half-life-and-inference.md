# Chapter 101: Carry, half-life and overlapping horizons

A gap that closes isn't always a signal. Some of it is the forward's own carry falling away as delivery gets close. Some of it is noise that resets every week. And monthly cohorts that overlap in time make an ordinary p-value look better than it should.

If you act on the signal, here's the short version. Take the carry out of the gap before you read it, because a forward in contango sits above spot for mechanical reasons. Ask how fast a gap fades, and read that as a feature of the noise as much as of the market. Treat a significant slope with suspicion until the standard errors allow for overlap. Then watch the model for a break, because the usual way a signal stops working is that the model drifts. Everything here describes a model's fair value against a market. None of it is a recommendation, and none of it says why a price moved.

If you build the model, the sections below give the formulas the library applies, the unit each number comes in, and the places where the behaviour is easy to misread. The library is `py_signals`, the same package chapters 94 to 98 use.

## Learning Objectives

- Net carry out of divergence with `carry_adjusted_divergence`, choose the sign of `carry_rate` for a contango market, and read `expected_carry`
- Estimate a half-life with `estimate_half_life` and `half_life_by_target`, and state its unit from `dt`
- Explain why overlapping horizons shrink the effective sample, using `effective_sample_size` and `auto_maxlags`
- Test a divergence-to-move slope with `hac_slope_test` and `test_hac_slope`, and bootstrap it in blocks over row indices
- Flag cohorts whose gap widened with `detect_convergence_failures`
- Run `detect_regime_breaks`, read its burn-in and CUSUM columns, and explain the delay and the effect of `metric`

## The shared scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. They aren't market prices, and nothing in them is a finding about coal.

The scenario is thermal coal in USD per tonne. `fwd_df` holds weekly forward prices for target months M+0 to M+6, and each forward carries a premium of 0.8 USD/t per month of horizon that disappears at delivery. It also carries a sentiment term that the fundamentals don't share. `fair_df` holds a house fair value for the same 2009 keys, and from 2023-01-01 the model is 5 USD/t too high on purpose, so the checks at the end have something to find. `settle_df` holds the 78 monthly settlements. Chapter 99 fits a workflow on `drivers`; this chapter takes the fair values as given.

```python
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def make_coal_market(seed=76):
    """Synthetic thermal coal in USD/t: monthly drivers, weekly forwards and fair values."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2018-01-01", "2024-12-01", freq="MS")
    stocks, demand = np.zeros(len(months)), np.zeros(len(months))
    for i in range(1, len(months)):
        stocks[i] = 0.8 * stocks[i - 1] + rng.normal(0, 1.0)
        demand[i] = 0.6 * demand[i - 1] + rng.normal(0, 1.0)
    price = 110 - 6 * stocks + 4 * demand + rng.normal(0, 2.0, len(months))
    drivers = pd.DataFrame({"date": months, "stocks": stocks, "demand": demand, "price": price})
    drivers["publication_date"] = drivers["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15)

    tilt, fwd_rows, fair_rows = 0.0, [], []
    for d in pd.date_range("2019-01-04", "2024-06-28", freq="W-FRI"):
        tilt = 0.9 * tilt + rng.normal(0, 1.0)  # sentiment the fundamentals do not share
        bias = 5.0 if d >= pd.Timestamp("2023-01-01") else 0.0  # the model drifts in 2023
        for h in range(7):
            m = d.to_period("M") + h
            p = float(price[months.get_loc(m.to_timestamp())])
            key = {"observation_date": d, "target_period": str(m)}
            fwd_rows.append({**key, "forward_value": p + 0.8 * h + tilt * h / 2 + rng.normal(0, 1.0)})
            fair_rows.append({**key, "fair_value": p + bias + rng.normal(0, 3.0 + 1.5 * h),
                              "data_vintage": d - pd.Timedelta(days=3)})
    settled = drivers["date"] <= "2024-06-01"
    settle_df = pd.DataFrame({"settlement_period": drivers["date"].dt.strftime("%Y-%m"),
                              "settlement_value": price})[settled].reset_index(drop=True)
    return drivers, pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), settle_df


drivers, fair_df, fwd_df, settle_df = make_coal_market()
print(len(drivers), len(fair_df), len(fwd_df), len(settle_df))
```

```text
84 2009 2009 78
```

The panel is built the way chapter 94 builds it. This chapter also needs a monthly version with one row per target and horizon, which is the shape chapter 99 scores. Keeping each month's first observation date gives it. The weekly panel has about four rows per target at each horizon, and those rows overlap in time almost completely, so the tests below run on the monthly one.

```python
from py_signals import DivergencePanel, ForwardCurve, Settlements, VintagedForecast, align

fund = VintagedForecast.from_dataframe(fair_df, observation_date="observation_date",
    target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
fwd = ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date",
    target_period="target_period", value_col="forward_value")
st = Settlements.from_dataframe(settle_df, settlement_period="settlement_period",
    value_col="settlement_value")
panel = align(fund, fwd, st)

df = panel.to_dataframe()
first = df.groupby(df.observation_date.dt.to_period("M")).observation_date.transform("min")
mpanel = DivergencePanel.from_dataframe(df[df.observation_date == first].reset_index(drop=True))
print(len(df), df.target_period.nunique(), df.observation_date.nunique(), len(mpanel.to_dataframe()))
```

```text
2009 72 287 462
```

## Carry is part of the gap

Start with a plain question. If the market were fairly priced and nothing happened, would the gap between your fair value and the forward be zero? Not when the forward is in contango. A forward for delivery in six months includes the cost of holding the commodity until then, so it starts above spot and slides down to spot as delivery nears. Your fair value is a spot-equivalent, so the gap "closes" for a reason that has nothing to do with the model.

`carry_adjusted_divergence` nets an assumed carry out of the gap. It takes a `DivergencePanel` and returns a new one. The `divergence` column is replaced and an `expected_carry` column is added, so you can see what was removed. The model is simple interest on the forward:

$$\text{expected\_carry} = r \cdot \frac{h}{12} \cdot F, \qquad \text{adjusted divergence} = \text{divergence} - \text{expected\_carry}$$

Here `r` is `carry_rate` (annual), `h` is `relative_horizon` in months and `F` is `forward_value`. The generator's premium of 0.8 USD/t per month on a price near 110 is an annual rate of about 0.8 x 12 / 110 = 0.087. The next block runs the adjustment with that rate in both signs.

```python
from py_signals.analysis import carry_adjusted_divergence

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

by_h = lambda p, col="divergence": p.to_dataframe().groupby("relative_horizon")[col].mean()
pos = carry_adjusted_divergence(panel, carry_rate=0.087)
neg = carry_adjusted_divergence(panel, carry_rate=-0.087)
table = pd.DataFrame({"raw": by_h(panel), "rate +0.087": by_h(pos), "rate -0.087": by_h(neg),
                      "expected_carry (+0.087)": by_h(pos, "expected_carry")}).round(3)
print(table)
```

```text
                    raw  rate +0.087  rate -0.087  expected_carry (+0.087)
relative_horizon                                                          
0                 0.914        0.914        0.914                    0.000
1                 0.681       -0.103        1.465                    0.784
2                -0.383       -1.969        1.203                    1.586
3                -0.667       -3.062        1.729                    2.396
4                -1.836       -5.055        1.383                    3.219
5                -2.209       -6.256        1.838                    4.047
6                -3.132       -8.007        1.743                    4.875
```

![Line chart of mean divergence in USD per tonne against relative horizon from 6 to 0 for the raw panel, a carry rate of +0.087 and a carry rate of -0.087. The positive rate pushes M+6 down to about -8, the negative rate keeps all horizons between about 0.9 and 1.8.](../images/ch78_carry_adjusted_by_horizon.png)

Figure: the table of mean gaps by horizon. A positive rate deepens the slope, and the negative rate flattens it.

The raw gap (first column) falls from +0.91 at M+0 to -3.13 at M+6. That slope is the forward's premium: fair value minus forward goes more negative the further out you look. Every long-horizon number in chapters 94 to 98 inherits it, including the horizon effect that chapter 95's `optimal_timing` reports.

The second column is the surprise. With `carry_rate=0.087` the mean gap at M+6 goes from -3.13 to -8.01, further from zero. The third column, with `carry_rate=-0.087`, is flat: between 0.9 and 1.8 USD/t at every horizon.

## Which way the carry goes

The next block confirms the formula for both signs and the subtraction. The sign follows from it. The gap is fair value minus forward. In this market the forward sits above the fair value by the carry, so the raw gap is negative, and subtracting a positive `expected_carry` makes it more negative. A negative rate adds the carry back and cancels the premium.

A positive `carry_rate` (contango) lowers the divergence by the expected carry. That moves a gap toward zero when the fair value already sits above the forward. It makes the gap more negative for a spot-equivalent fair value against a forward in contango, which is this scenario. The docstring says the same. Check the arithmetic on your own panel before you trust a sign.

```python
d, dn = pos.to_dataframe(), neg.to_dataframe()
by_formula = 0.087 * (d.relative_horizon / 12) * d.forward_value
print(bool(np.allclose(d.expected_carry, by_formula)), bool(np.allclose(dn.expected_carry, -by_formula)))
print(bool(np.allclose(d.divergence, df.divergence - by_formula)))
print(list(dn.columns[-2:]))
```

```text
True True
True
['divergence', 'expected_carry']
```

The flat level after the adjustment isn't zero. It carries the model's 2023 drift, plus whatever the forward's sentiment term did over the sample. Splitting the weekly panel at 2023-01-01 shows the shift.

```python
from_2023 = lambda x: x.observation_date >= "2023-01-01"
split = pd.DataFrame({"raw": df.groupby(from_2023(df)).divergence.mean(),
                      "carry removed": dn.groupby(from_2023(dn)).divergence.mean()}).round(2)
split.index = ["before 2023", "from 2023"]
print(split)
```

```text
              raw  carry removed
before 2023 -1.83           0.58
from 2023    1.41           3.84
```

The raw gap jumps by about 3.2 USD/t at the start of 2023 and the carry-adjusted gap by about 3.3. The generator adds 5, so the measured jump is smaller than the planted one. The forward's sentiment term may have moved over the same stretch, and 18 months is a short sample. This chapter doesn't isolate the cause. For the analyst, removing carry leaves a model's bias in place and stops it hiding behind a slope.

Two last details. `carry_rate` must be a finite number (a `bool` is refused), and `horizon_unit` accepts only `"months"`. The `day_count` argument has no effect in months mode. A per-target override goes in `carry_rates`, a mapping from `target_period` to a rate, and the scalar covers every target the mapping misses.

> **Warning:** the sign of `carry_rate` decides whether the adjustment removes the carry or doubles it. A positive rate moved the M+6 gap from -3.13 to -8.01 here. Print `by_h(panel)` before and after, and check that the horizon slope flattens.

```python
from py_signals import ConfigurationError

for kwargs in ({"carry_rate": True}, {"carry_rate": 0.05, "horizon_unit": "days"}):
    try:
        carry_adjusted_divergence(panel, **kwargs)
    except ConfigurationError as e:
        print(type(e).__name__)

one_off = carry_adjusted_divergence(panel, carry_rate=-0.087, carry_rates={"2024-03": 0.0})
o = one_off.to_dataframe()
print(o[o.target_period == "2024-03"].expected_carry.abs().max(), round(o[o.target_period == "2024-02"].expected_carry.abs().max(), 3))
```

```text
ConfigurationError
ConfigurationError
0.0 4.801
```

## How fast does a gap fade

Now a different question. When the gap is large today, how many weeks until half of it has gone? That number is a half-life. If you act on the signal, it tells you how long a view might need, and it's a diagnostic only.

For a series $x_t$ the library fits an AR(1), $x_t = c + \varphi x_{t-1} + \varepsilon_t$, and converts the coefficient to a half-life:

$$\text{half-life} = \frac{-\ln 2}{\ln \varphi} \cdot \Delta t, \qquad \theta = \frac{-\ln \varphi}{\Delta t}$$

The second form is the Ornstein-Uhlenbeck speed. The two are the same process sampled at interval $\Delta t$, which the `dt` argument sets. With `dt=1` the half-life is in observation steps, and the panel is weekly, so a step is one week. A coefficient at or below 0 or at or above 1 has no smooth-decay half-life, so the result is `None` (NaN in the frame) and `is_mean_reverting` is `False`. That's a finding and no exception is raised.

`half_life_by_target` fits one AR(1) per target month, ordered by observation date. Targets with fewer than `min_obs=5` rows are skipped.

```python
from py_signals.analysis import estimate_half_life, half_life_by_target

hl = half_life_by_target(panel, rng=1)
print(len(hl), int(hl.is_mean_reverting.sum()))
print(hl.head(3).round(3).to_string())
```

```text
70 46
  target_period   n    phi  theta  half_life  ci_low  ci_high  long_run_mean  sigma  is_mean_reverting method
0       2019-02   8 -0.041    NaN        NaN     NaN      NaN          1.567  3.660              False    ar1
1       2019-03  13 -0.320    NaN        NaN     NaN      NaN         -1.346  5.368              False    ar1
2       2019-04  17  0.514  0.665      1.042   0.454    4.098         -1.662  6.043               True    ar1
```

![Two panels. Left: histogram of half-lives in weeks for the 46 targets with mean-reverting AR(1) fits, nearly all below 1.5 weeks, median 0.5. Right: scatter of the AR(1) coefficient phi by target month, with mean-reverting targets in blue above zero and the others in red below zero.](../images/ch78_half_life_by_target.png)

Figure: the per-target fits behind the count. Most half-lives are under one and a half weeks, which fits the reading that weekly noise resets the gap, and the remaining targets have a negative phi and no half-life.

Seventy of the 72 targets had enough rows, and 46 of those came out mean-reverting. The first two rows show the other case: a negative `phi` and no half-life. The third has a half-life of 1.04 weeks, with an interval from 0.45 to 4.10 on 17 observations. Small samples give wide intervals.

The same function works on any one series. Take the M+3 gap sorted by date and estimate it twice, once in weeks and once as an Ornstein-Uhlenbeck process sampled at 1/52 of a year.

```python
s3 = df[df.relative_horizon == 3].sort_values("observation_date").divergence.to_numpy()
a = estimate_half_life(s3, rng=1)
b = estimate_half_life(s3, method="ou", dt=1 / 52, rng=1)
print(len(s3), round(a.half_life, 3), round(a.phi, 3), tuple(round(x, 3) for x in a.ci), a.ci_method)
print(round(b.half_life, 5), round(b.theta, 1), round(b.half_life * 52, 3), round(b.dt, 5))
```

```text
287 0.401 0.177 (0.254, 0.56) basic
0.00771 89.9 0.401 0.01923
```

Both runs fit the same AR(1), with `phi` of 0.177. The first reports 0.401 weeks. The second reports 0.00771 years, and 0.00771 x 52 is the same 0.401 weeks. The unit is whatever `dt` says it is. A half-life with no stated `dt` is a number without a unit.

A half-life of 0.4 weeks should make you suspicious. A market closing half a gap in under three days would be remarkable. In the generator the fair value gets fresh noise every week, so the gap resets each Friday. The half-life is measuring that noise. The default `ci_method="basic"` recentres the bootstrap on the point estimate to correct a known downward bias in block resampling, and the interval of 0.25 to 0.56 weeks is narrow because the series is long and the persistence is low.

> **Note:** read a short half-life as noise that resets quickly before you read it as a market that converges quickly. A single stationary regime is assumed. A series that mixes regimes gives a blended number, and `detect_regime_breaks` later in this chapter is the tool for finding where to split it.

## Overlapping horizons

Now the question that decides whether a p-value can be believed. A cohort for one target month starts at M+3 and ends at M+0. The cohort for the next target month starts a month later and ends a month later. They share two of their three months of market movement. Their forward moves aren't independent draws, and a test that treats 63 cohorts as 63 independent observations counts the same movement more than once.

The usual check is the rank correlation between the entry gap and the forward's later move, which chapter 99 calls `signal_ic`. The next block builds the two arrays by hand, the entry gap `div` and the forward's move to M+0 `move`, the same way `signal_ic` does, and reports the sample size three ways.

```python
from py_signals.tidymodels import signal_ic
from py_signals.analysis import auto_maxlags, effective_sample_size

md = mpanel.to_dataframe()
entry = md[md.relative_horizon == 3].set_index("target_period")
exit_ = md[md.relative_horizon == 0].set_index("target_period")
common = entry.index.intersection(exit_.index)
div = entry.loc[common, "divergence"].to_numpy()
move = (exit_.loc[common, "forward_value"] - entry.loc[common, "forward_value"]).to_numpy()

print(signal_ic(mpanel, 3).round(3).to_string(index=False))
print(len(div), auto_maxlags(len(div)), effective_sample_size(len(div), 3))
print([auto_maxlags(n) for n in (10, 63, 100, 287, 1000)])
```

```text
group    metric  value  n  horizon
  all signal_ic  0.367 63        3
63 3 21.0
[2, 3, 4, 5, 6]
```

There are 63 cohorts. `effective_sample_size(63, 3)` is 63 / 3 = 21. It's labelled in the source as a rough upper bound, a sanity check and not an input to formal inference. It says the evidence behaves more like 21 independent months than 63.

`auto_maxlags` returns the Newey-West rule of thumb, $\lfloor 4 (n/100)^{2/9} \rfloor$ with a floor of 1. It gives 3 for 63 cohorts and grows slowly: 5 for 287 and 6 for 1000.

## A slope with honest errors

Ordinary least squares gives a slope and a standard error, and the standard error is only right when the residuals are independent. Overlap makes them positively correlated, which shrinks the standard error and the p-value. `hac_slope_test` regresses `move` on `div` with statsmodels OLS and `cov_type="HAC"`, the Newey-West estimator. The covariance sums the lag-$j$ autocovariances of the score, each weighted by a Bartlett weight:

$$\hat S = \hat\Gamma_0 + \sum_{j=1}^{L} \Big(1 - \frac{j}{L+1}\Big)\big(\hat\Gamma_j + \hat\Gamma_j^{\top}\big)$$

With $L=3$ the weights are 0.75, 0.5 and 0.25. If `maxlags` is left out, `auto_maxlags(n)` picks $L$. `maxlags=0` is allowed and returns the plain OLS standard error with no lag terms, and a negative value is refused. The block below runs 3, 1 and 0 lags and computes OLS with statsmodels as a check.

```python
import statsmodels.api as sm
from py_signals.analysis import hac_slope_test

h3 = hac_slope_test(div, move)
h1 = hac_slope_test(div, move, maxlags=1)
h0 = hac_slope_test(div, move, maxlags=0)
ols = sm.OLS(move, sm.add_constant(div)).fit()
print({k: round(v, 4) for k, v in h3.items()})
print({k: round(v, 4) for k, v in h1.items()})
print({k: round(v, 4) for k, v in h0.items()})
print(round(ols.bse[1], 4), round(ols.pvalues[1], 4))
```

```text
{'slope': 0.1492, 'intercept': -2.1598, 'hac_se': 0.0543, 't_stat': 2.7495, 'p_value': 0.006, 'maxlags': 3, 'n': 63}
{'slope': 0.1492, 'intercept': -2.1598, 'hac_se': 0.0503, 't_stat': 2.9655, 'p_value': 0.003, 'maxlags': 1, 'n': 63}
{'slope': 0.1492, 'intercept': -2.1598, 'hac_se': 0.0488, 't_stat': 3.0567, 'p_value': 0.0022, 'maxlags': 0, 'n': 63}
0.0488 0.0033
```

The slope of 0.149 is the same in all four. The standard error is what changes: 0.0488 with no lags, which matches the statsmodels OLS value, and 0.0543 with three lags. HAC raised it by about 11 percent here. The p-value moved from 0.0022 with no lags to 0.006 with three; `hac_slope_test` uses a normal reference, so the no-lag value differs a little from the t-based 0.0033 that statsmodels prints. That's a modest correction, which fits cohorts that overlap by two months out of three. With one lag, which only covers neighbours, the standard error is 0.0503 and the p-value 0.003.

The slope reads as follows. A gap of 1 USD/t at M+3 goes with a forward move of about 0.15 USD/t toward the fair value over the next three months. That's a description of this sample, and it shows no cause.

`test_hac_slope` packages the same machinery as a validation test, and `validate_signal` can run it. It is a different regression from the one above. From the source, it pairs the absolute entry gap (at M+3, or M+2 when M+3 is missing) with the amount the gap shrank by M+0, for complete cohorts, then calls `hac_slope_test`. It passes when the HAC p-value is below `significance` and the slope is positive.

```python
from py_signals.analysis import test_hac_slope

for p in (mpanel, panel):
    r = test_hac_slope(p)
    print(r, round(r.statistic, 3), r.details["n"], r.details["maxlags"])
print(round(md[md.relative_horizon == 3].divergence.abs().mean(), 2), round(md[md.relative_horizon == 0].divergence.abs().mean(), 2))
```

```text
ValidationTestResult(hac_slope: pass, p=0.0000) 0.964 64 3
ValidationTestResult(hac_slope: pass, p=0.0000) 0.984 64 3
6.89 3.42
```

Both panels pass, with slopes of 0.96 and 0.98 on 64 pairs and three lags. Read that with care. The slope is close to 1 because the gap at M+0 is small and roughly the same size whatever the entry gap was: the mean absolute gap is 3.42 USD/t at M+0 against 6.89 at M+3. If the exit gap is nearly constant, then the entry gap minus the exit gap rises one for one with the entry gap. A pass says large gaps are followed by small ones, whatever the model's reasons for the large ones.

> **py-tidymodels Extra:** the weekly and monthly panels give the same count of 64 pairs, because `test_hac_slope` works on complete cohorts, one per target, and doesn't see the extra weekly rows.

## Bootstrapping in blocks

HAC is a formula with a large-sample justification. The block bootstrap needs no formula. It resamples the data in runs of consecutive observations so the dependence inside each run survives, then reads the spread of the statistic across resamples.

`stationary_block_bootstrap` is the Politis-Romano version. Block lengths are geometric with mean `block_length`, which defaults to `round(n ** (1/3))`, and the series wraps around the end. `block_bootstrap_ci` and `block_bootstrap_pvalue` sit on top of it. All three take a function and either a one-dimensional array or a two-dimensional array whose rows are the observations, and the source says the data must be strictly stationary.

A slope needs two columns, so pass them as a two-dimensional array. Each resample draws whole rows, so a (`div`, `move`) pair is never split, and the statistic receives an array of the same shape.

```python
from py_signals.analysis import block_bootstrap_ci, block_bootstrap_pvalue

pairs = np.column_stack([div, move])
slope = lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[0]
lo, hi = block_bootstrap_ci(pairs, slope, rng=7)
print(round(slope(pairs), 4), round(lo, 4), round(hi, 4), round(block_bootstrap_pvalue(pairs, slope, rng=7), 5))
```

```text
0.1492 0.0491 0.2395 0.0025
```

![Two panels. Left: scatter of the forward move against the entry gap at M+3 for 63 cohorts with an OLS line of slope 0.149. Right: histogram of 2000 block-bootstrap slopes with dashed lines at the 95 percent interval of 0.049 to 0.239 and a solid line at zero.](../images/ch78_slope_and_bootstrap.png)

Figure: the 63 cohort pairs and the block-bootstrap distribution of their slope. The resampled slopes lie almost entirely above zero, as the interval says, though the scatter around the line is wide.

The slope is 0.149 and the 95 percent interval is 0.049 to 0.240. It excludes zero, and the bootstrap p-value of 0.0025 agrees with HAC about the direction. The two methods disagree on the size of the p-value, which is normal. Neither is exact at 63 observations.

For a statistic that is a mean of a single series, pass the series itself. The product `div * move` has a mean of 11.8, with an interval of 3.2 to 19.4.

```python
mean_cross = block_bootstrap_ci(div * move, np.mean, rng=7)
print(round(np.mean(div * move), 3), tuple(round(x, 3) for x in mean_cross))
```

```text
11.775 (3.194, 19.352)
```

Rows stay together because the statistic sees the resampled array with its columns intact. Arrays with more than 2 dimensions raise `ConfigurationError`.

> **Coming from R?** `sandwich::NeweyWest()` is the counterpart of `hac_slope_test`, and `tseries::tsbootstrap(type = "stationary")` is the counterpart of the stationary block bootstrap. Both take the series directly.

## Cohorts that widened

Each tool so far asks whether the average gap behaves. This one lists the individual months where it didn't. `detect_convergence_failures` compares the absolute gap at each target's furthest observed horizon with the absolute gap at its nearest. If the nearest is larger by more than `threshold` (default 0), the cohort failed. It returns one row per target with at least `min_horizons=2` horizons.

```python
from py_signals.analysis import detect_convergence_failures

fl = detect_convergence_failures(mpanel)
print(len(fl), int(fl.failed.sum()), fl.n_horizons.value_counts().sort_index().to_dict())
print(fl[fl.failed].head(3).round(2).to_string(index=False))
by_year = fl.groupby(fl.target_period.str[:4]).failed.agg(["sum", "count"])
print(by_year.T.to_string())
```

```text
70 11 {2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 60}
target_period  initial_divergence  final_divergence  abs_change  failed  failure_magnitude  n_horizons
      2019-09               -0.47              0.85        0.38    True               0.38           7
      2020-01               -3.37              3.50        0.13    True               0.13           7
      2020-02                2.00              2.86        0.86    True               0.86           7
target_period  2019  2020  2021  2022  2023  2024
sum               1     3     0     2     2     3
count            11    12    12    12    12    11
```

Eleven of 70 targets failed. The second row shows how a failure can look: 2020-01 went from -3.37 to +3.50, a sign flip that happens to be 0.13 larger in absolute terms, so it counts. A flag can come from a model that was wrong while the forward was right, or from fresh noise at M+0 that happened to land far from the earlier gap. The function can't tell which.

Failures by year range from 0 to 0.27, and each year holds about 12 targets, so the counts are 0 to 3 cohorts. That's too few to read as a trend. A count of failed cohorts is a prompt to look at the months, and it won't diagnose a regime on its own. Chapters 96 and 97 show the per-horizon compression rate for the whole panel, and the next section watches for a change over time.

The ten targets at the edges of the sample have fewer than 7 horizons, which is why `n_horizons` shows 2 to 6 for ten of the 70 rows.

## Watching for a break

A signal that worked can stop working because the model drifts. This is the check for it. In plain terms, `detect_regime_breaks` computes one number per observation date, learns what that number looks like in the early months, and raises a flag when it has sat too far from that early level for too long.

The method is a two-sided CUSUM. The first `window` dates (default 24) are a burn-in that sets the in-control mean $\mu_0$ and standard deviation $\sigma_0$. For every later date, with $z_t = (m_t - \mu_0)/\sigma_0$ and slack $k$ (`cusum_k`, default 0.5):

$$S^{+}_t = \max(0,\, S^{+}_{t-1} + z_t - k), \qquad S^{-}_t = \max(0,\, S^{-}_{t-1} - z_t - k)$$

A break is flagged when either statistic exceeds `threshold` (default 4.0). Small, persistent departures add up, which an isolated spike can't do.

```python
from py_signals.analysis import detect_regime_breaks

rb = detect_regime_breaks(mpanel)
print(len(rb), int(rb.is_break.sum()), int(rb.cusum_pos.isna().sum()))
print(rb.iloc[[23, 24]].round(3).to_string(index=False))
print(rb[rb.is_break].head(2).round(3).to_string(index=False))
```

```text
65 5 24
observation_date  metric_value  rolling_mean  rolling_std  z_score  cusum_pos  cusum_neg  is_break
      2021-01-01        -1.622           NaN          NaN      NaN        NaN        NaN     False
      2021-02-05        -1.346         -1.77        1.758    0.241        0.0        0.0     False
observation_date  metric_value  rolling_mean  rolling_std  z_score  cusum_pos  cusum_neg  is_break
      2024-02-02        -0.498         -1.77        1.758    0.724      4.085        0.0      True
      2024-03-01        -0.740         -1.77        1.758    0.586      4.171        0.0      True
```

There are 65 dates, and the first 24 are burn-in, so `cusum_pos` is NaN there. The CUSUM starts on the 25th date, 2021-02-05, with a burn-in mean of -1.77 and standard deviation of 1.758. The first flag is 2024-02-02, with `cusum_pos` at 4.085 although the z-score that day is only 0.72. Small excesses had been adding up. The model started to drift on 2023-01-01, so the alarm came 13 months late. Chapter 98 shows the same problem from the other side, a pooled posterior pulled between two regimes.

The delay has a reason in the source. For the default metric, `compression_rate`, `_build_regime_metric_series` takes each date and computes the mean slope of divergence on horizon over every cohort observed up to that date. That's an expanding mean over all past cohorts, and the docstring says so. New cohorts dilute a long history slowly, so the series moves slowly.

The next block varies the settings and the metric.

```python
rows = []
for label, kw in {"default (window 24, h 4.0)": {}, "window 12": {"window": 12}, "threshold 2.0": {"threshold": 2.0},
                  "mean_divergence": {"metric": "mean_divergence"}, "ic": {"metric": "ic"}}.items():
    r = detect_regime_breaks(mpanel, **kw)
    rows.append({"setting": label, "dates": len(r), "breaks": int(r.is_break.sum()),
                 "first break": r[r.is_break].observation_date.min().date() if r.is_break.any() else None})
print(pd.DataFrame(rows).to_string(index=False))
ab = md.assign(a=md.divergence.abs()).groupby(md.observation_date >= "2023-01-01").agg(signed=("divergence", "mean"), absolute=("a", "mean")).round(2)
ab.index = ["before 2023", "from 2023"]
print(ab)
```

```text
                   setting  dates  breaks first break
default (window 24, h 4.0)     65       5  2024-02-02
                 window 12     65       7  2023-12-01
             threshold 2.0     65      32  2021-11-05
           mean_divergence     66       0        None
                        ic     64      15  2021-08-06
             signed  absolute
before 2023   -1.80      6.78
from 2023      2.32      6.62
```

> **Note:** the default metric is cumulative, so its alarm lags a sudden change. A shorter `window` shortens the lag and raises the odds of a false alarm.

Three things to read from the table.

- **Window and threshold trade lateness against false alarms.** A 12-date window flags 2023-12-01, two months sooner. A threshold of 2.0 flags 2021-11-05, which is before the drift began, and then 32 dates in total. The default threshold of 4.0 stayed quiet until after the planted change.
- **The metric decides what is watched.** `mean_divergence` tracks the mean absolute gap per date and flags nothing. The last two lines of the output show why: on this panel the signed mean gap moved from -1.80 to +2.32 at the start of 2023, while the mean absolute gap went from 6.78 to 6.62. The sign flipped and the size didn't change. `ic` monitors a rank correlation and flagged 15 dates, the first in 2021, before the drift.
- **No setting is correct in general.** Each choice answers a different question, and the choice needs a reason you can state before you see the result.

The last block draws the two CUSUM statistics. It builds a figure and prints its type, with no `.show()`, as chapter 100 recommends.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(rb.observation_date, rb.cusum_pos, label="cusum_pos")
ax.plot(rb.observation_date, rb.cusum_neg, label="cusum_neg")
ax.axhline(4.0, color="grey", linestyle="--", label="threshold")
ax.axvline(pd.Timestamp("2023-01-01"), color="red", linestyle=":", label="bias starts")
ax.legend()
print(type(fig).__name__, len(ax.lines))
plt.close(fig)
```

```text
Figure 4
```

![Line chart of the two CUSUM statistics from 2021 to mid-2024 with a dashed threshold at 4.0 and a dotted vertical line at 2023-01-01. cusum_pos climbs through 2021 and crosses the threshold in early 2024, while cusum_neg stays at zero.](../images/ch78_cusum_regime_break.png)

Figure: the CUSUM drawn by the block above, saved to a file. The positive statistic crosses the threshold in early 2024, more than a year after the bias begins. The statistic also builds through 2021 and 2022, before the planted bias, so the curve reflects the forward premium and noise as well as the drift.

## The pairs behind the score

In plain terms: `signal_ic` and `convergence_hit_rate` each reduce a panel to 1 gap and 1 move per target month. `entry_exit_pairs` hands you those pairs.

A pair is one `(group, target_period)` cohort: the divergence at its earliest observation at M+`horizon` and the forward's change from that entry to its latest M+0 observation. The columns are `group`, `target_period`, `divergence` and `move`, sorted by group and then chronologically. Cohorts with an undefined gap or move are left out, so the row count equals the summed `n` of `signal_ic`. That's the input to everything in this section, and the same arrays the HAC and bootstrap blocks above built by hand.

```python
from scipy import stats
from py_signals.tidymodels import convergence_hit_rate, entry_exit_pairs

pairs = entry_exit_pairs(mpanel, 3)
print(pairs.shape, len(pairs) == signal_ic(mpanel, 3).n.sum())
print(pairs.head(3).round(3).to_string(index=False))
rho, p_naive = stats.spearmanr(pairs.divergence, pairs.move)
print(round(rho, 3), round(p_naive, 4))
```

```text
(63, 4) True
group target_period  divergence   move
  all       2019-04      -5.700 -5.937
  all       2019-05      -2.538 -3.472
  all       2019-06      -8.822 -1.849
0.367 0.0031
```

The 63 pairs match the 63 cohorts `signal_ic` reports. An ordinary Spearman test on them gives a rho of 0.367 and a p-value of 0.0031.

## A p-value that allows for overlap

That p-value assumes the 63 pairs are independent, and they aren't. A cohort scored at M+3 spans 3 months of forward moves, and the next target month's cohort shares 2 of them. Neighbouring pairs are serially dependent, so an i.i.d. test is too confident about how much evidence 63 pairs hold. Adding `inference=True` to `signal_ic` or `convergence_hit_rate` replaces it with the stationary block bootstrap from the sections above. The mean block length is `max(1, horizon)`. You get four more columns: `p_value`, the two-sided bootstrap p-value against an IC of 0 (against a hit rate of 0.5 for the hit rate); `conf_low` and `conf_high`, a percentile interval at `1 - alpha`; and `n_eff`, which is `n` divided by the block length. `n_resamples` and `seed` control the resampling, and the same seed gives the same answer. The columns are NaN where the value itself is NaN. `signals_from_workflow` accepts the same four arguments and passes them through.

```python
cols = ["metric", "value", "n", "p_value", "conf_low", "conf_high", "n_eff"]
print(signal_ic(mpanel, 3, inference=True)[cols].round(3).to_string(index=False))
print(convergence_hit_rate(mpanel, 3, inference=True)[cols].round(3).to_string(index=False))
```

```text
   metric  value  n  p_value  conf_low  conf_high  n_eff
signal_ic  0.367 63    0.003     0.125      0.594   21.0
              metric  value  n  p_value  conf_low  conf_high  n_eff
convergence_hit_rate  0.635 63    0.041     0.508      0.762   21.0
```

At h=3 the IC of 0.367 has a bootstrap p-value of 0.003 and an interval of 0.125 to 0.594. The hit rate of 0.635 has a p-value of 0.041 and an interval of 0.508 to 0.762, so it only just clears a coin flip. Both rest on an `n_eff` of 21 from 63 cohorts.

The difference between the naive test and the bootstrap grows with the horizon, because longer horizons overlap more. This block runs both across h=2 to 6.

```python
rows = []
for h in (2, 3, 4, 5, 6):
    pr = entry_exit_pairs(mpanel, h)
    r, p0 = stats.spearmanr(pr.divergence, pr.move)
    b = signal_ic(mpanel, h, inference=True).iloc[0]
    rows.append({"h": h, "n": len(pr), "n_eff": b.n_eff, "ic": round(r, 3),
                 "naive_p": round(p0, 4), "boot_p": round(b.p_value, 4),
                 "boot_lo": round(b.conf_low, 3), "boot_hi": round(b.conf_high, 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
 h  n  n_eff    ic  naive_p  boot_p  boot_lo  boot_hi
 2 64   32.0 0.322   0.0095  0.0055    0.085    0.527
 3 63   21.0 0.367   0.0031  0.0035    0.125    0.594
 4 62   15.5 0.318   0.0118  0.0170    0.055    0.591
 5 61   12.2 0.469   0.0001  0.0005    0.205    0.665
 6 60   10.0 0.402   0.0014  0.0190    0.027    0.674
```

At h=3 the two p-values agree, 0.0031 and 0.0035. At h=6 they don't: the naive test says 0.0014, the bootstrap says 0.019, and `n_eff` has shrunk to 10 of 60 pairs. The bootstrap interval at h=6 runs from 0.027 to 0.674: about 0.65 wide, and its lower end nearly touches 0. The bootstrap isn't always the more cautious one: at h=2 it gives 0.0055 against the naive 0.0095. With 60 pairs and 2000 resamples the p-values are themselves noisy, so read the pattern across horizons and put little weight on any one cell.

## Looking back from a date

In plain terms: to ask what an analysis would have said on a given day, cut the panel at that day. Every panel-taking function in `py_signals.analysis` can do it for you.

`panel.as_of(d)` keeps only rows observed on or before `d`. The analysis functions whose first argument is a panel, such as `validate_signal`, `optimal_timing`, `carry_adjusted_divergence`, `half_life_by_target` and `detect_convergence_failures`, also take a keyword-only `as_of=d`, and `f(panel, as_of=d)` is the same as `f(panel.as_of(d))`. `as_of=None` is the default and changes nothing. `assess_signal(panel, tp, as_of=d)` is a separate entry point that scores one target period as seen on `d`.

```python
from py_signals.analysis import detect_convergence_failures, half_life_by_target

cut = pd.Timestamp("2022-12-30")
a, b = detect_convergence_failures(mpanel, as_of=cut), detect_convergence_failures(mpanel.as_of(cut))
x = half_life_by_target(mpanel, as_of=cut, rng=1)
y = half_life_by_target(mpanel.as_of(cut), rng=1)
print(a.equals(b), x.equals(y), len(a), len(detect_convergence_failures(mpanel)))
```

```text
True True 52 70
```

Both pairs of calls give identical frames, and the cut leaves 52 targets against 70 for the full sample. The half-life call passes `rng=1` because its confidence intervals are bootstrapped.

The cut at the end of 2022 is just before the planted bias begins, so the same function shows what it would have said then and what it says now.

```python
for label, kw in [("to end of 2022", {"as_of": cut}), ("full sample", {})]:
    f = detect_convergence_failures(mpanel, **kw)
    print(label, int(f.failed.sum()), "of", len(f), "| last target", f.target_period.max())
```

```text
to end of 2022 9 of 52 | last target 2023-05
full sample 11 of 70 | last target 2024-11
```

Up to the end of 2022, 9 of 52 targets had failed to converge; a target needs at least two observed horizons to be scored (`min_horizons=2`), and by the cut 2023-06 had been quoted only once, so the last scored target is 2023-05. The full sample has 11 of 70. Both rates, 17 and 16 percent, are alike, so this particular check wouldn't have flagged the model's drift in advance. The break detector in the next section does that job.

## Where rows were dropped

In plain terms: `align()` can discard rows. It warns when it drops M+0 forward rows, but a warning is easy to miss or filter out (this chapter's setup ignores warnings), so the alignment report keeps the counts on the panel itself.

`panel.alignment_report` is a dict recorded by `align()`: `fundamental_rows`, `forward_rows` and `panel_rows` are the input and output counts; `dropped_m0_forward_rows` counts forward rows at M+0 with no fundamental row; `dropped_vintage_lag_rows` counts rows removed by `vintage_lag_days`; and `cleared_premature_settlements` counts settlement values blanked on rows before the delivery month. Filtering and transforming methods carry the report forward unchanged, so after `as_of()` it still describes the original alignment. A panel built directly, including one rebuilt from `to_dataframe()` as `mpanel` is here, reports `None`.

The first line below is the chapter's panel. The `cleared_premature_settlements` of 1630 is the settlements table being applied as designed: a value for a delivery month shows only on its M+0 row. To see a drop, the block removes the fundamental rows at M+0 for 2019 and aligns again.

```python
print(panel.alignment_report)
m0 = fair_df.target_period == fair_df.observation_date.dt.strftime("%Y-%m")
fund_gap = VintagedForecast.from_dataframe(fair_df[~(m0 & (fair_df.observation_date < "2020-01-01"))],
    observation_date="observation_date", target_period="target_period",
    value_col="fair_value", data_vintage="data_vintage")
gap_panel = align(fund_gap, fwd, st)
print(gap_panel.alignment_report)
print(gap_panel.as_of("2021-12-31").alignment_report == gap_panel.alignment_report, mpanel.alignment_report)
```

```text
{'fundamental_rows': 2009, 'forward_rows': 2009, 'panel_rows': 2009, 'dropped_m0_forward_rows': 0, 'dropped_vintage_lag_rows': 0, 'cleared_premature_settlements': 1630}
{'fundamental_rows': 1957, 'forward_rows': 2009, 'panel_rows': 1957, 'dropped_m0_forward_rows': 52, 'dropped_vintage_lag_rows': 0, 'cleared_premature_settlements': 1630}
True None
```

The second report shows 1957 panel rows against 2009 forward rows, and the 52 missing rows are exactly the `dropped_m0_forward_rows`. `align()` raised a `UserWarning` about them, which this chapter's setup suppresses; the report keeps the count on the panel, where it can't be filtered away, and without those rows the M+0 exit for those months is missing from every score. The report survives `as_of()`, and `mpanel`, rebuilt from a data frame, has none.

## What these checks can't establish

- **The carry rate is an assumption.** `carry_adjusted_divergence` applies one flat annual rate with simple interest, or a rate per target if you supply `carry_rates`. A wrong rate leaves a slope in the result, and a right one is a statement about the market that you have to defend.
- **A half-life describes noise as readily as convergence.** Here it measured weekly noise reset. It assumes one stationary regime and a level that reverts.
- **HAC and the bootstrap each rest on assumptions.** HAC is a large-sample correction and the source warns that coverage is unreliable below about 30 observations. The bootstrap needs a strictly stationary series. At 63 cohorts neither is exact.
- **`effective_sample_size` is a heuristic.** `n / block_length` is a quick check and no degrees-of-freedom calculation.
- **A break flag arrives late and says when, not why.** It can't separate a drifting model from a shifting market. Both change the gap.
- **A significant slope describes this sample.** It isn't a claim that stocks or demand move the price, and a different stretch of data would give a different slope (chapter 119 on why a fitted relationship isn't a lever, and chapter 140 on how one window is one draw).
- **Nothing here recommends a position.** A fair value against a forward is a model output. Whether to act on it takes costs and constraints that these checks don't include.

## Summary

- `carry_adjusted_divergence(panel, carry_rate=r)` subtracts `r * (h / 12) * forward_value` from the gap and adds an `expected_carry` column. With a spot-equivalent fair value and a forward in contango, a negative rate cancels the premium and a positive one doubles it.
- `estimate_half_life` and `half_life_by_target` fit an AR(1) and report `-ln(2) / ln(phi) * dt`. The unit is whatever `dt` says, and `None` or NaN means the series isn't mean-reverting.
- Overlapping cohorts shrink the effective sample: `effective_sample_size(63, 3)` is 21, and `auto_maxlags` gives the Newey-West lag.
- `hac_slope_test` keeps the slope and widens the standard error (0.0488 to 0.0543 here). `test_hac_slope` is a related but different regression of absolute entry gap on shrinkage.
- The block bootstrap functions take a 1-D array or a 2-D array whose rows are observations, so a statistic that needs two columns gets them together.
- `detect_convergence_failures` lists targets whose absolute gap grew, and `detect_regime_breaks` runs a CUSUM on a chosen metric after a burn-in. The default flagged the 2023 drift 13 months late.

## Exercises

1. Loop `carry_rate` over `np.linspace(-0.15, 0.15, 31)` and find the rate that makes the mean gap flattest across horizons 0 to 6 (the smallest standard deviation of `by_h`). How close is it to -0.087?
2. Pass `carry_rates={"2024-03": 0.0, "2024-04": 0.0}` and confirm the two targets keep their raw gap while the rest are adjusted.
3. Run `half_life_by_target` with `method="ou"`, `dt=1/52` and `ci_method="percentile"`. Multiply `half_life` by 52 and compare it with the default run. Which targets change by more than a tenth of a week?
4. Repeat the HAC regression for horizons 2 to 6, building `div` and `move` the same way. Report the slope, `hac_se`, `p_value` and `effective_sample_size(n, h)`. Where does the overlap bite hardest?
5. Call `block_bootstrap_ci(pairs, slope, block_length=b, rng=7)` for `b` in 1, 3 and 6. How does the interval width move, and why?
6. Run `detect_regime_breaks` over a grid of `window` and `threshold`. For each cell record the first break date and whether it falls before 2023-01-01. Which cells give a false alarm?
7. Regenerate the data with `make_coal_market(seed=77)`. Does the default detector still flag the drift, and how many months late?

## Further reading

Chapter 106 scores a known-answer scenario lab with `signal_ic`, `convergence_hit_rate` and `inference=True`, including a carry-only market whose hit rate is high with no skill.
