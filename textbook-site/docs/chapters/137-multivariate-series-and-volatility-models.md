# Chapter 41: Multivariate Series and Volatility Models

Some forecasting problems have more than one outcome moving together (`varmax_reg`, `vecm_reg`, `dynamic_factor_reg`), and some care about the variance of the outcome more than its mean (`garch_reg`, `garch_multivariate_reg`, `stoch_vol_reg`). All of them are raw-path models. The formula puts every outcome on the left: `y1 + y2 ~ date`. The data are the refinery file's Brent and WTI crude prices (monthly, one country's rows, 2006 to 2021, so the series is regular) and daily WTI and Brent futures returns (2022 onward).

## Learning Objectives

- Fit `vecm_reg`, `varmax_reg` and `dynamic_factor_reg` with a multi-outcome formula and forecast them
- Read cointegration and factor loadings from the coefficient tables
- Fit `garch_reg` and read `.pred_variance` / `.pred_volatility`
- Fit a multivariate GARCH and request correlation and covariance predictions
- Know the date-label limitation seen on irregular daily data

## Cointegrated levels: `vecm_reg`

Brent and WTI prices wander, but their spread does not wander far. A vector error correction model uses that: `coint_rank=1` means one long-run relationship. The blocks work on log prices.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r0 = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
m = r0[r0["country"] == "Algeria"][["date", "brent", "wti"]].reset_index(drop=True)
m["lb"], m["lw"] = np.log(m["brent"]), np.log(m["wti"])
train = m.iloc[:-12]
print("monthly rows:", len(m), "| train:", len(train))

fit = workflow().add_formula("lb + lw ~ date").add_model(pp.vecm_reg(k_ar_diff=1, coint_rank=1)).fit(train)
print(fit.forecast(horizon=3).round(4).to_string(index=False))
_, coefs, stats = fit.extract_outputs()
print(coefs[["variable", "coefficient"]].round(4).to_string(index=False))
print(stats[stats["metric"].str.endswith("rmse")][["metric", "value"]].round(4).to_string(index=False))
```

```text
monthly rows: 192 | train: 180
      date  .pred_lb  .pred_lw
2021-01-01    3.9677    3.9169
2021-02-01    3.9886    3.9380
2021-03-01    3.9959    3.9444
  variable  coefficient
 beta_lb_0       1.0000
 beta_lw_0      -1.0160
alpha_lb_0       0.0806
alpha_lw_0       0.2445
 metric  value
lb_rmse 0.0935
lw_rmse 0.1049
```

The `beta` rows are the cointegrating vector, normalised so the first is 1: roughly `log(brent) - 1.02 log(wti)`, i.e. close to a unit log-spread. The `alpha` rows say how fast each series corrects toward it. Outputs are on the log scale; exponentiate to read prices. The VECM needs the series in levels; difference them and you lose the long-run relation.

## Stationary outcomes together: `varmax_reg` and `dynamic_factor_reg`

For monthly percent changes of the same two prices, a VARMAX models each outcome from its own and the other's past; a dynamic factor model explains both with one latent factor.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r0 = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
m = r0[r0["country"] == "Algeria"][["date", "brent", "wti"]].reset_index(drop=True)
d = pd.DataFrame({"date": m["date"], "db": 100 * np.log(m["brent"]).diff(), "dw": 100 * np.log(m["wti"]).diff()}).dropna()
train = d.iloc[:-12]

var = workflow().add_formula("db + dw ~ date").add_model(pp.varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0)).fit(train)
print("VARMAX forecast")
print(var.forecast(horizon=3).round(2).to_string(index=False))

dfm = workflow().add_formula("db + dw ~ date").add_model(pp.dynamic_factor_reg(k_factors=1, factor_order=1)).fit(train)
print("Dynamic factor forecast")
print(dfm.forecast(horizon=3).round(2).to_string(index=False))
print(dfm.extract_outputs()[1][["variable", "coefficient"]].to_string(index=False))
```

```text
VARMAX forecast
      date  .pred_db  .pred_dw
2021-01-01      5.77      6.57
2021-02-01      2.03      2.12
2021-03-01      0.71      0.74
Dynamic factor forecast
      date  .pred_db  .pred_dw
2021-01-01      5.47      5.82
2021-02-01      2.10      2.23
2021-03-01      0.80      0.85
     variable  coefficient
loading.f1.db 9.397900e+00
loading.f1.dw 9.984520e+00
    sigma2.db 8.019645e-09
    sigma2.dw 1.664198e+01
     L1.f1.f1 3.831612e-01
```

The forecasts decay quickly toward zero over three months, which is what a stationary VAR does; they are not a call on prices. In the factor model the printed `sigma2.db` is about 1e-8, effectively zero: the single factor is taken to explain all of the `db` variance, an extreme boundary solution, so treat that decomposition with suspicion rather than as a finding.

## Volatility: `garch_reg`

`garch_reg(p, q, o, mean, ar_lags, distribution, vol, ...)` wraps the `arch` package. The point forecast of a return is nearly flat; the output of interest is `.pred_variance` and `.pred_volatility`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

raw = pd.read_csv("_md/__data/all_commodities_futures_collection.csv", parse_dates=["date"])
p = (raw.pivot_table(index="date", columns="ticker", values="close")
     .loc["2022-01-01":, ["CL=F", "BZ=F"]].dropna().reset_index())
p.columns = ["date", "wti", "brent"]
r = pd.DataFrame({"date": p["date"], "rw": 100 * np.log(p["wti"]).diff(), "rb": 100 * np.log(p["brent"]).diff()}).dropna().reset_index(drop=True)
print("daily returns:", len(r))

fit = workflow().add_formula("rw ~ date").add_model(pp.garch_reg(p=1, q=1)).fit(r)
print(fit.forecast(horizon=3).round(3).to_string(index=False))
coefs = fit.extract_outputs()[1].set_index("variable")["coefficient"]
print(coefs.round(4).to_string())
persistence = coefs["alpha[1]"] + coefs["beta[1]"]
print("persistence alpha+beta:", round(float(persistence), 4))
print("unconditional variance omega/(1-persistence):", round(float(coefs["omega"] / (1 - persistence)), 2))
```

```text
daily returns: 621
 date  .pred  .pred_variance  .pred_volatility
    0  0.039           2.896             1.702
    1  0.039           2.956             1.719
    2  0.039           3.015             1.736
variable
mu          0.0391
omega       0.1108
alpha[1]    0.0865
beta[1]     0.8958
persistence alpha+beta: 0.9824
unconditional variance omega/(1-persistence): 6.28
```

`alpha[1] + beta[1]` is the persistence of volatility shocks; the printed persistence is 0.982, so shocks decay slowly. Two observations from this run. The `date` column of the forecast holds step numbers 0, 1, 2 instead of dates: these are trading days with weekend and holiday gaps, so there is no regular frequency to extend, and I did not trace the code path further. And the forecast variance (2.90, 2.96, 3.02) rises with the horizon toward the unconditional variance printed above, which is the usual GARCH mean reversion: the starting variance sits below the long-run level.

## Joint volatility: `garch_multivariate_reg`

`garch_multivariate_reg(type="dcc")` (or `"ccc"`) fits a dynamic conditional correlation model across several return series; its `predict` supports `type="numeric"`, `"conf_int"`, `"correlation"` and `"covariance"`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

raw = pd.read_csv("_md/__data/all_commodities_futures_collection.csv", parse_dates=["date"])
p = (raw.pivot_table(index="date", columns="ticker", values="close")
     .loc["2022-01-01":, ["CL=F", "BZ=F"]].dropna().reset_index())
p.columns = ["date", "wti", "brent"]
r = pd.DataFrame({"date": p["date"], "rw": 100 * np.log(p["wti"]).diff(), "rb": 100 * np.log(p["brent"]).diff()}).dropna().reset_index(drop=True)

fit = workflow().add_formula("rw + rb ~ date").add_model(pp.garch_multivariate_reg(type="dcc")).fit(r)
fc = fit.forecast(horizon=2)
print(fc.columns.tolist())
print(fc.round(3).to_string(index=False))
```

```text
['date', '.pred_rw', '.pred_rw_variance', '.pred_rw_volatility', '.pred_rb', '.pred_rb_variance', '.pred_rb_volatility']
 date  .pred_rw  .pred_rw_variance  .pred_rw_volatility  .pred_rb  .pred_rb_variance  .pred_rb_volatility
    0     0.039              2.896                1.702     0.028              2.469                1.571
    1     0.039              2.956                1.719     0.028              2.530                1.591
```

## Stochastic volatility

`stoch_vol_reg` (PyMC) models log-variance as a latent random walk. Chapter 42 fits it, compares the smoothed variance against the causal one-step variance, and shows `filter_draws` / `filter_particles`; this chapter does not repeat that run.

![Left: log Brent and log WTI with the 12-month vecm_reg forecast. Right: the conditional variance of WTI daily returns in sample and the garch_reg forecast variance rising toward the unconditional level.](../images/ch137_vecm_and_garch_forecasts.png)

*Left: Algeria's monthly Brent and WTI rows from `refinery_margins.csv`, last 12 months held out. Right: daily WTI returns from 2022 onward in `all_commodities_futures_collection.csv`, 60-day variance forecast.*

```mermaid
flowchart TD
    A["Several series or a variance question?"] --> B{"Levels share<br/>a long-run link?"}
    B -->|"yes"| C["vecm_reg"]
    B -->|"no: stationary"| D{"Interest is the<br/>mean or the variance?"}
    D -->|"mean"| E["varmax_reg or dynamic_factor_reg"]
    D -->|"variance"| F{"One return series<br/>or several?"}
    F -->|"one"| G["garch_reg or stoch_vol_reg"]
    F -->|"several"| H["garch_multivariate_reg"]
```

## Choosing

| Question | Model | Needs | Output to read |
|---|---|---|---|
| Do two level series share a long-run link? | `vecm_reg` | Levels, `coint_rank` | `beta`, `alpha` rows |
| How do stationary series drive each other? | `varmax_reg` | Several outcomes | Forecast frame, `n_outcomes` |
| One latent driver behind several series? | `dynamic_factor_reg` | `k_factors` | `loading.*` rows |
| How volatile is the next period? | `garch_reg` | A return series | `.pred_variance` |
| How do volatilities and correlations co-move? | `garch_multivariate_reg` | Several returns | correlation / covariance predictions |
| Volatility as a latent state | `stoch_vol_reg` | PyMC | Chapter 42 |

## Dashboard

`varmax_reg`, `vecm_reg`, `dynamic_factor_reg`, `garch_reg`, `garch_multivariate_reg` and `stoch_vol_reg` are all entries in the model builder's Time Series category. Multi-outcome models use a multi-outcome formula, and the dashboard's pre-run validation blocks models whose engine's `fit_raw` takes `date_col` when no date role or date-typed column exists (`DATE_REQUIRED_MODEL_TYPES` in `utils/formulaValidation.ts`). I did not run a multivariate model through the dashboard, so I cannot say how its Forecast tab labels several outcomes; there is no capture for these models in the screenshot catalog.

## Exercises

1. Refit `vecm_reg` with `coint_rank=0` and compare the forecasts with the rank-1 fit. Which do you trust, and why?
2. Fit `garch_reg(p=1, q=1, distribution="t")` (if the engine accepts it) and compare the `beta[1]` values.
3. Request `type="correlation"` from the multivariate fit and plot the correlation path.
