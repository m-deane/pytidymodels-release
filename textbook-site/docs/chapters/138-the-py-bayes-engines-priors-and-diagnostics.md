# Chapter 49: The py_bayes Engines, Priors and Diagnostics in Practice

Chapter 48 introduces Bayesian modelling. This chapter goes through each engine that `py_bayes` registers, with real fits, and spends its longest section on a result that matters more than any syntax: with the library's default priors, an unstandardised regression can converge cleanly and still be wrong. Requires `pip install -e ".[bayes]"`. Sampling is kept small so every block runs in seconds to a minute; production fits need more draws and chains.

## Learning Objectives

- List which engines `import py_bayes` adds and which other model types have a PyMC engine
- Show that default priors assume standardised data, and fix them
- Read the diagnostics that `extract_outputs()` and `check_convergence()` return
- Fit `pymc_hierarchical`, `poisson_bayes` and `logistic_bayes`
- Request posterior and posterior-predictive draws, and run a posterior predictive check

## What is registered

`py_bayes` registers four engines when it is imported: `linear_reg` with `pymc` and `pymc_hierarchical`, plus the `pymc` engines of `poisson_bayes` and `logistic_bayes`. Several other model types have their own `pymc` engine registered by `py_parsnip` itself.

```python
import py_parsnip
from py_parsnip.engine_registry import ENGINE_REGISTRY

before = set(ENGINE_REGISTRY)
import py_bayes
added = sorted(set(ENGINE_REGISTRY) - before)
print("added by `import py_bayes`:", added)
print("all pymc-family engines now registered:")
for model_type, engine in sorted(ENGINE_REGISTRY):
    if engine.startswith("pymc"):
        print(f"  {model_type:16s} {engine}")
```

```text
added by `import py_bayes`: [('linear_reg', 'pymc'), ('linear_reg', 'pymc_hierarchical'), ('logistic_bayes', 'pymc'), ('poisson_bayes', 'pymc')]
all pymc-family engines now registered:
  arima_reg        pymc
  dynamic_reg      pymc
  exp_smoothing    pymc
  garch_reg        pymc
  gen_additive_mod pymc
  linear_reg       pymc
  linear_reg       pymc_hierarchical
  logistic_bayes   pymc
  mars             pymc
  poisson_bayes    pymc
  stoch_vol_reg    pymc
```

The non-`py_bayes` PyMC engines (`arima_reg`, `exp_smoothing`, `garch_reg`, `stoch_vol_reg`, `dynamic_reg`, `gen_additive_mod`, `mars`) are covered where their model is (Chapters 38, 41, 51 and the GAM and MARS chapters); this chapter is about the four regression-style engines.

## Default priors assume standardised data

`py_bayes.get_default_priors()` returns the defaults. They are tight and centred on zero.

```python
import py_bayes
print(py_bayes.get_default_priors())
```

```text
{'prior_intercept': 'normal(0, 2.5)', 'prior_coefs': 'normal(0, 2.5)', 'prior_sigma': 'half_cauchy(2.5)'}
```

A `normal(0, 2.5)` prior on a coefficient is sensible when predictors and outcome are on a unit scale. The `preem` file's outcome `target` has a mean near 100, so those priors fight the data. The next block fits the same two-predictor model twice on the first 51 rows (4 chains, 500 draws, 500 tune), once on defaults and once with priors on the scale of the data, then scores the last 6 rows.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import py_bayes  # registers the pymc engines
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
train, test = pr.iloc[:-6], pr.iloc[-6:]
print("target mean/sd:", round(pr["target"].mean(), 1), round(pr["target"].std(), 1))
formula = "target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1"
sampling = dict(chains=4, draws=500, tune=500, progressbar=False, random_seed=3)

for label, priors in [
    ("default priors", {}),
    ("scaled priors", dict(prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)")),
]:
    spec = pp.linear_reg(engine="pymc").set_args(**priors, **sampling)
    fit = workflow().add_formula(formula).add_model(spec).fit(train)
    _, coefs, stats = fit.extract_outputs()
    pred = fit.predict(test)[".pred"].to_numpy()
    print(f"== {label}")
    print(coefs[["term", "estimate", "std_error", "lower_ci", "upper_ci"]].round(2).to_string(index=False))
    s = stats.set_index("metric")["value"]
    print("max_rhat", round(float(s["max_rhat"]), 3), "| min_ess_bulk", round(float(s["min_ess_bulk"])),
          "| test rmse", round(float(np.sqrt(np.mean((pred - test["target"].to_numpy()) ** 2))), 1))
```

```text
target mean/sd: 105.8 34.2
== default priors
                                term  estimate  std_error  lower_ci  upper_ci
                           Intercept      2.80       2.42     -1.83      7.47
                 new_sweet_sr_margin     -0.50       2.17     -4.83      3.93
mean_nwe_hsfo_crack_trade_month_lag1     -3.88       0.81     -5.44     -2.31
max_rhat 1.004 | min_ess_bulk 2144 | test rmse 86.4
== scaled priors
                                term  estimate  std_error  lower_ci  upper_ci
                           Intercept    105.35       6.38     92.69    117.32
                 new_sweet_sr_margin      3.27       1.61      0.10      6.53
mean_nwe_hsfo_crack_trade_month_lag1     -0.06       0.42     -0.87      0.76
max_rhat 1.003 | min_ess_bulk 1276 | test rmse 21.6
```

![Line chart of the last six preem months. The scaled-prior predictions stay within about 25 of the actual series; the default-prior predictions sit 60 to 100 below it.](../images/ch138_default_vs_scaled_priors.png)

*Real `preem` rows (the last six months held out); same model and sampler settings, only the prior scale differs. Test RMSE 86.4 against 21.6.*


Both fits report good diagnostics: Rhat near 1.00 and thousands of effective draws for the defaults. Only the test error separates them. The default-prior intercept is a few units when the outcome averages 100, and the model predicts far from the data. **Convergence diagnostics say the sampler explored the posterior; they do not say the posterior is a sensible one.** Standardise inputs and outcome, or set priors on the data's scale, and check the prediction error.

## What the output tables hold

For the `pymc` engine `extract_outputs()` returns coefficients named `term`, `estimate`, `std_error`, `lower_ci`, `upper_ci` (an HDI), plus `ess_bulk`, `ess_tail` and `prob_positive`, and stats that include `max_rhat`, `min_ess_bulk`, `min_ess_tail`, `n_divergences`, WAIC and LOO. `check_convergence(fit)` takes the fitted `ModelFit` (not the inference-data object) and returns `rhat_ok`, `ess_ok`, `divergences_ok` and a warnings list. Its defaults are `rhat_threshold=1.01` and `ess_threshold=400`. The deliberately short fit below shows what a failing check looks like.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_bayes.diagnostics import check_convergence
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=300, tune=300, progressbar=False, random_seed=1)
fit = workflow().add_formula("target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1").add_model(spec).fit(pr.iloc[:-6])
diag = check_convergence(fit.fit, warn=False)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in diag.items() if k != "warnings"})
for w in diag["warnings"]:
    print("-", w)
```

```text
{'rhat_ok': False, 'ess_ok': False, 'divergences_ok': True, 'max_rhat': 1.012, 'min_ess_bulk': 407.496, 'min_ess_tail': 254.665, 'n_divergences': 0}
- Convergence issue: max Rhat = 1.012 (should be < 1.01). Consider increasing draws or tune steps.
- Low effective sample size: min ESS bulk = 407, tail = 255 (should be > 400.0). Consider increasing draws.
```

Two chains and 300 draws are too few: the check flags both Rhat and ESS. Chapter 48 says `rhat_ok` means every Rhat is below 1.05; in this checkout the default threshold is 1.01 (`py_bayes/diagnostics/convergence.py`), so use 1.01.

## Predictions: four types

`type="numeric"` gives the posterior mean, `"conf_int"` adds `.pred_lower` / `.pred_upper` (a credible interval for the mean), `"posterior"` returns one column per posterior draw of the mean, and `"predictive"` draws from the posterior predictive distribution (observation noise included). `"pred_int"` is not supported by this engine.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
train, test = pr.iloc[:-6], pr.iloc[-6:]
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=300, tune=300, progressbar=False, random_seed=1)
fit = workflow().add_formula("target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1").add_model(spec).fit(train)

print(fit.predict(test, type="conf_int").head(2).round(1).to_string())
post = fit.predict(test, type="posterior")
pred = fit.predict(test, type="predictive")
print("posterior draws:", post.shape, "| predictive draws:", pred.shape)
print("mean-interval width (row 0):", round(float(post.iloc[0].quantile(0.975) - post.iloc[0].quantile(0.025)), 1))
print("predictive-interval width (row 0):", round(float(pred.iloc[0].quantile(0.975) - pred.iloc[0].quantile(0.025)), 1))
try:
    fit.predict(test, type="pred_int")
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc))
```

```text
    .pred  .pred_lower  .pred_upper
51  103.1         93.5        113.0
52  102.5         92.9        112.4
posterior draws: (6, 600) | predictive draws: (6, 500)
mean-interval width (row 0): 19.5
predictive-interval width (row 0): 145.5
ValueError: Unsupported prediction type: pred_int. Supported: numeric, conf_int, posterior, predictive
```

The predictive interval is wider than the interval for the mean because it adds the observation noise `sigma`; use it for "where will the next value fall" and the mean interval for "where is the average".

## Posterior predictive check

`py_bayes.diagnostics.posterior_predictive_check(fit, data=None, statistics=None, n_samples=500)` returns a dict with the observed statistics, the replicated means and p-values.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_bayes.diagnostics import posterior_predictive_check
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=300, tune=300, progressbar=False, random_seed=1)
fit = workflow().add_formula("target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1").add_model(spec).fit(pr.iloc[:-6])
ppc = posterior_predictive_check(fit.fit)
print(list(ppc))
for key in ["observed", "replicated_mean", "p_values"]:
    print(key, {k: round(float(v), 3) for k, v in ppc[key].items()})
print("calibrated:", ppc["calibrated"], "| n_samples:", ppc["n_samples"])
```

```text
['observed', 'replicated_mean', 'p_values', 'calibrated', 'n_samples']
observed {'mean': 104.511, 'std': 35.42, 'min': 30.0, 'max': 190.24}
replicated_mean {'mean': 104.617, 'std': 37.419, 'min': 18.709, 'max': 191.652}
p_values {'mean': 0.504, 'std': 0.624, 'min': 0.316, 'max': 0.486}
calibrated: True | n_samples: 500
```

The replicated mean (104.6) reproduces the observed mean (104.5) and the replicated range is close to the observed range. A p-value near 0 or 1 for a statistic would mean the model does not reproduce that feature of the data; none of the four here is that extreme (0.32 to 0.50 for min, max and mean; the printed `std` entry is 0.62). I did not look up how the library defines `calibrated`, so I report it without interpreting it.

## Hierarchical regression: `pymc_hierarchical`

Partial pooling across groups: each group has its own intercept drawn from a shared population. The block uses monthly refinery throughput for four countries from 2016, with `brent` as the predictor, through `fit_global` with the group column.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_workflows import workflow

r0 = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r0[r0["country"].isin(["Germany", "Italy", "Norway", "Denmark"]) & (r0["date"] >= "2016-01-01")]
d = d[["date", "country", "refinery_kbd", "brent"]]
spec = pp.linear_reg(engine="pymc_hierarchical").set_args(
    chains=4, draws=500, tune=500, progressbar=False, random_seed=2)
fit = workflow().add_formula("refinery_kbd ~ brent").add_model(spec).fit_global(d, group_col="country")
_, coefs, stats = fit.extract_outputs()
print(coefs[["group", "term", "estimate", "std_error"]].round(2).to_string(index=False))
s = stats.set_index("metric")["value"]
print({k: round(float(s[k]), 3) for k in ["max_rhat", "min_ess_bulk", "n_divergences"]})
```

```text
  group        term  estimate  std_error
   None    mu_alpha      0.09       2.45
   None sigma_alpha   1143.76     455.30
Denmark   Intercept     92.34      25.96
Germany   Intercept   1749.31      25.93
  Italy   Intercept   1231.87      26.05
 Norway   Intercept    226.65      25.89
   None       brent      1.03       0.40
{'max_rhat': 1.013, 'min_ess_bulk': 405.823, 'n_divergences': 0.0}
```

Read the diagnostic line before the coefficients: `max_rhat` is 1.013, above the 1.01 threshold, so by the library's own standard this fit has not converged. The table also shows the default prior at work. The engine's default `prior_group_intercept_mean` is `normal(0, 2.5)` (`pymc_hierarchical.py`, line 632), and the estimated population mean `mu_alpha` is 0.09, right on that prior, while the group intercepts (92 to 1,749) are carried by a very large `sigma_alpha` (about 1,144). The group estimates are plausible, but the population level is the prior speaking. Set the group-intercept priors on the data's scale (`prior_group_intercept_mean`, `prior_group_intercept_sd`), raise the draws, and note the hierarchical engine names priors by role (Chapter 48): a prior passed under the wrong name is silently ignored.

## Counts and classes: `poisson_bayes`, `logistic_bayes`

No bundled dataset has a count outcome, so the Poisson block uses a seeded synthetic series (200 rows, `y ~ Poisson(exp(0.4 + 0.6 x1 - 0.3 x2))`); the printed posterior can be compared with those generating values. The logistic block derives a binary outcome from the real `preem` data (`target` above its median), with standardised predictors; the signal is weak and the output says so.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import py_bayes
import py_parsnip as pp

rng = np.random.default_rng(5)
n = 200
x1, x2 = rng.normal(size=n), rng.normal(size=n)
counts = pd.DataFrame({"count": rng.poisson(np.exp(0.4 + 0.6 * x1 - 0.3 * x2)), "x1": x1, "x2": x2})
sampling = dict(chains=2, draws=400, tune=400, progressbar=False, random_seed=1)
pf = pp.poisson_bayes(prior_coefs="normal(0, 1)", prior_intercept="normal(0, 2)").set_args(**sampling).fit(counts.iloc[:160], "count ~ x1 + x2")
print("generating values: intercept 0.4, x1 0.6, x2 -0.3")
print(pf.extract_outputs()[1][["term", "estimate", "lower_ci", "upper_ci"]].round(2).to_string(index=False))
print(pf.predict(counts.iloc[160:163]).round(2).to_string())

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
z = pr[["new_sweet_sr_margin", "mean_nwe_hsfo_crack_trade_month_lag1"]].apply(lambda c: (c - c.mean()) / c.std())
z["high"] = (pr["target"] > pr["target"].median()).astype(int)
lf = pp.logistic_bayes(prior_coefs="normal(0, 1)", prior_intercept="normal(0, 2)").set_args(**sampling)
lfit = lf.fit(z.iloc[:-10], "high ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1")
print(lfit.extract_outputs()[1][["term", "estimate", "lower_ci", "upper_ci"]].round(2).to_string(index=False))
print(lfit.predict(z.iloc[-3:], type="prob").round(3).to_string())
print(lfit.predict(z.iloc[-3:], type="class").to_string())
```

```text
generating values: intercept 0.4, x1 0.6, x2 -0.3
     term  estimate  lower_ci  upper_ci
Intercept      0.32      0.18      0.46
       x1      0.54      0.41      0.66
       x2     -0.31     -0.45     -0.19
     .pred
160   1.32
161   2.21
162   2.38
                                term  estimate  lower_ci  upper_ci
                           Intercept     -0.23     -0.84      0.39
                 new_sweet_sr_margin      0.18     -0.36      0.79
mean_nwe_hsfo_crack_trade_month_lag1     -0.02     -0.62      0.58
    .pred_prob
54       0.389
55       0.405
56       0.431
    .pred_class
54            0
55            0
56            0
```

For `poisson_bayes` the 95% intervals contain the generating values and `predict` returns expected counts. For `logistic_bayes` all three coefficient intervals include zero and the probabilities sit near 0.4: the two predictors do not separate high from low `target` in this data, and a Bayesian fit says so honestly rather than inventing a signal. `logistic_bayes` takes `type="prob"` (`.pred_prob`) and `type="class"` (`.pred_class`), not `"numeric"`.

## Sequential updating

`ModelFit.update(new_data)` on these four engines moment-matches the posterior into new priors and refits on the new batch only. Chapter 51 demonstrates it and compares it with a full refit.

## When to use which

```mermaid
flowchart TD
    A["What is the outcome?"] -->|"continuous"| B["Groups to pool?"]
    A -->|"counts"| C["poisson_bayes"]
    A -->|"binary"| D["logistic_bayes"]
    B -->|"yes"| E["pymc_hierarchical"]
    B -->|"no"| F["Need a posterior?"]
    F -->|"yes"| G["linear_reg(engine='pymc')"]
    F -->|"no"| H["linear_reg(engine='sklearn')"]
```

| Need | Engine | Watch for |
|---|---|---|
| Posterior for a linear model | `linear_reg(engine="pymc")` | Priors on the data's scale |
| Groups with partial pooling | `pymc_hierarchical` | Prior names by role; few draws give Rhat above 1.01 |
| Counts | `poisson_bayes` | Overdispersion is not modelled by a plain Poisson |
| Binary outcome | `logistic_bayes` | `prob` / `class`, never `numeric` |
| Fast point estimate | `linear_reg(engine="sklearn")` | No uncertainty |

## Dashboard

The model builder lists two Bayesian entries, `poisson_bayes` and `logistic_bayes`, in the `Bayesian` category, and offers `pymc` (and `pymc_hierarchical` for `linear_reg`) among the engines of the models that have them. The dashboard's SHAP computation answers 422 for PyMC models ("raw-path or PyMC model"), so Explain > SHAP is not available for them; use Relationships (PDP/ICE) or the coefficient table in Model Details. I did not run a Bayesian regression through the dashboard, and the screenshot catalog has no capture of one (its only PyMC capture is `dynamic_reg`, shown in Chapter 51).

## Exercises

1. Standardise `target` and both predictors in the `preem` fit and refit with the default priors. Compare the test error with the scaled-prior fit.
2. Rerun the hierarchical fit with 1,000 draws and report whether `max_rhat` falls below 1.01.
3. Use `posterior_predictive_check` with `statistics=` to test the maximum of `target`.
