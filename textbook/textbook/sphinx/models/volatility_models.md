# Volatility, long memory and regime models

These are raw-path time series specs. The formula needs a date column. `extract_outputs()` returns `(outputs, coefficients, stats)`.

## garch_reg()

Use it when you need the variance path as well as the mean.

`garch_reg(p=1, q=1, o=0, mean="constant", ar_lags=1, distribution="normal", return_type="none", vol="garch", power=2.0, ma_order=0, engine="arch")`.

Engines: `arch` and `pymc`. `mean` is `constant`, `zero` or `ar`. `distribution` is `normal`, `t`, `skewt`, `skewstudent` or `ged`. `vol` is `garch`, `gjr`, `egarch`, `aparch`, `figarch` or `harch`. `return_type` is `none`, `log_return` or `diff`.

`ma_order > 0` is a two-step ARMA-GARCH fit. It is not joint maximum likelihood. From horizon 2, `.pred_variance` is `sum_j psi_j^2 * sigma2_{t+h-j}`.

`predict` returns `.pred`, `.pred_variance` and `.pred_volatility`. `type="conf_int"` is the two-sided `1 - alpha` interval (`alpha` defaults to 0.05, so 95%). Outputs add `conditional_variance` and `conditional_volatility`. Rows on or before the training end are filtered values. Later rows are forecasts on the training frequency.

On a 120-day GARCH(1, 1) draw (seed 2026) the `arch` engine returned 4 coefficient rows and stats `persistence` and `qlike`. The figure is that fit: the noisy line is the return, the smooth line is filtered volatility.

![GARCH filtered volatility sits under a noisy return series and moves when the squared shocks cluster.](../../images/ex_ws7_garch_volatility.png)

Look at the smooth line. It widens where the returns get jumpy.

`pip install -e ".[garch]"` provides `arch`. The `pymc` engine needs the bayes extra.

## garch_multivariate_reg()

Use it for the correlation of two or more return series.

`garch_multivariate_reg(type="dcc", p=1, q=1, a_order=1, b_order=1, distribution="normal", engine="mgarch")`. `type` is `dcc` or `ccc`. At least two outcomes: `"r1 + r2 ~ date"`. No exogenous regressors.

`type="numeric"` returns `.pred_<series>`, `.pred_<series>_variance` and `.pred_<series>_volatility`. `type="correlation"` is a long table with `.pred_correlation`. `type="covariance"` uses `.pred_covariance`. A CCC fit on the same 120 days returned correlation rows with columns `.step`, `series_1`, `series_2`, `date` and `.pred_correlation`.

## stoch_vol_reg()

Use it when the log variance has its own shock, and you can pay for MCMC.

`stoch_vol_reg(mean="constant", distribution="normal", return_type="none", engine="pymc")`. `mean` is `constant` or `zero`. `distribution` is `normal` or `t`. Engine arguments through `set_engine` include `draws`, `tune`, `chains`, `target_accept`, `random_seed`, `filter_draws` and `filter_particles` (default 200).

In-sample `cond_var`, `fitted_sd` and the training qlike are the causal one-step-ahead `E[exp(h_t) | r_1..r_{t-1}]` from a particle filter. `extra_outputs['log_variance']` stays the smoothed state. Fitting needs `pip install -e ".[bayes]"`. The constructor does not sample.

## arfima_reg()

Use it when autocorrelations die off as a power law.

`arfima_reg(non_seasonal_ar=0, fractional_d="estimate", non_seasonal_ma=0, non_seasonal_differences=0, with_intercept=True, method="whittle", engine="mle")`. `method` is `whittle` or `css`. `fractional_d` is `"estimate"` or a float in `(-0.5, 0.5)`. The engine is numpy and scipy only. A fit on the GARCH return series above stored `d`, `sigma2` and `converged` in stats.

## markov_switch_reg()

Use it when the mean (and maybe the variance) jumps between a few regimes.

`markov_switch_reg(k_regimes=2, order=0, switching_variance=True, switching_exog=True, search_reps=10, engine="statsmodels")`. `k_regimes` is at least 2. `order=0` is a Markov regression. `order > 0` is a Markov autoregression. Forecasts past the sample exist for `order=0` only.

Outputs add `prob_regime_<k>` and `regime`. Stats include `expected_duration_regime_0`. A smooth random walk can make the statsmodels EM step raise `LinAlgError: SVD did not converge`. A series with two distinct means fits. The checked example uses that shape.

## unobs_comp_reg()

Use it for a structural level, trend, or season.

`unobs_comp_reg(level="local level", seasonal_period=None, stochastic_seasonal=True, autoregressive=None, engine="statsmodels")`. `level` is a statsmodels specification string such as `"local level"`, `"local linear trend"` or `"smooth trend"`. `seasonal_period` below 2 is rejected. Outputs gain `level`, and `trend` or `seasonal` when that component exists.

## Checked example

```python
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "textbook/ddods_styling_guide")
from graphics.plot_theme import apply_plot_theme
from py_parsnip import (
    arfima_reg,
    garch_multivariate_reg,
    garch_reg,
    markov_switch_reg,
    stoch_vol_reg,
    unobs_comp_reg,
)
from py_workflows import workflow

apply_plot_theme()
rng = np.random.default_rng(2026)
n = 120
dates = pd.date_range("2020-01-01", periods=n, freq="D")
shocks = rng.normal(size=n)
r = np.zeros(n)
sig2 = np.full(n, 1.0)
for t in range(1, n):
    sig2[t] = 0.2 + 0.3 * shocks[t - 1] ** 2 + 0.4 * sig2[t - 1]
    r[t] = np.sqrt(sig2[t]) * shocks[t]
returns = pd.DataFrame({"date": dates, "r": r})
gfit = workflow().add_formula("r ~ date").add_model(garch_reg(p=1, q=1, engine="arch")).fit(returns)
gpred = gfit.predict(returns)
assert {".pred", ".pred_variance", ".pred_volatility"} <= set(gpred.columns)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(returns["date"], returns["r"], label="return", alpha=0.7)
ax.plot(returns["date"], gpred[".pred_volatility"], label="volatility")
ax.set_title("GARCH(1, 1) filtered volatility")
ax.legend()
for folder in (Path("textbook/textbook/images"), Path("docs/_static/images/examples")):
    fig.savefig(folder / "ex_ws7_garch_volatility.png", dpi=120, bbox_inches="tight")
plt.close(fig)

afit = workflow().add_formula("r ~ date").add_model(arfima_reg()).fit(returns)
assert "d" in set(afit.extract_outputs()[2]["metric"])

state = np.zeros(n, dtype=int)
for t in range(1, n):
    stay = 0.95 if state[t - 1] == 0 else 0.9
    state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
series = pd.DataFrame({
    "date": dates,
    "y": np.where(state == 1, 3.0, 0.0) + 0.5 * rng.normal(size=n),
})
mfit = (
    workflow()
    .add_formula("y ~ date")
    .add_model(markov_switch_reg(k_regimes=2, order=0, search_reps=5))
    .fit(series)
)
assert "prob_regime_0" in mfit.extract_outputs()[0].columns
ufit = (
    workflow()
    .add_formula("y ~ date")
    .add_model(unobs_comp_reg(level="local level"))
    .fit(series)
)
assert "level" in ufit.extract_outputs()[0].columns

multi = pd.DataFrame({"date": dates, "r1": r, "r2": 0.6 * r + rng.normal(scale=0.5, size=n)})
mg = (
    workflow()
    .add_formula("r1 + r2 ~ date")
    .add_model(garch_multivariate_reg(type="ccc"))
    .fit(multi)
)
corr = mg.predict(multi.tail(3), type="correlation")
assert ".pred_correlation" in corr.columns
spec = stoch_vol_reg(mean="zero")
assert spec.engine == "pymc" and spec.args["mean"] == "zero"
```
