# Chapter 174: py_bayes

`py_bayes` is the Bayesian layer of py-tidymodels: four PyMC engines for regression-style models, a prior parser, convergence and posterior-predictive diagnostics, and tools for comparing priors. This page tours its public API, runs it on the bundled `preem` and `refinery_margins` files, and records the traps found along the way. Requires `pip install -e ".[bayes]"` (PyMC, ArviZ). Sampling is kept short so every block finishes in seconds to a minute; production fits need more draws and chains.

## Learning Objectives

- Say where `py_bayes` sits in the stack and what it registers on import
- Enumerate its public API from the code, not from memory
- Compare priors before fitting, then fit and check convergence and a posterior predictive check
- Update a fit sequentially with `update()` and fit a hierarchical model
- Know the dashboard surface for Bayesian models and what it does not show

## Purpose and layer

`py_bayes` is an advanced package that sits beside `py_parsnip`: it registers engines into the parsnip engine registry, so a Bayesian fit is still `spec -> workflow -> fit -> extract_outputs()`. It does not add model constructors of its own; `linear_reg`, `poisson_bayes` and `logistic_bayes` live in `py_parsnip`. Importing the package is what makes the engines available.

```python
from py_parsnip.engine_registry import ENGINE_REGISTRY

before = set(ENGINE_REGISTRY)
import py_bayes
print("added by `import py_bayes`:", sorted(set(ENGINE_REGISTRY) - before))
```

```text
added by `import py_bayes`: [('linear_reg', 'pymc'), ('linear_reg', 'pymc_hierarchical'), ('logistic_bayes', 'pymc'), ('poisson_bayes', 'pymc')]
```

Other PyMC engines (`dynamic_reg`, `arima_reg`, `garch_reg` and more) are registered by `py_parsnip` itself and are covered with their models (Chapters 50, 38, 41 and 51).

## Public API tour

The package `__all__` and the four sub-packages, enumerated with `inspect`:

```python
import inspect
import py_bayes
import py_bayes.analysis, py_bayes.diagnostics, py_bayes.priors, py_bayes.utils

print("py_bayes.__all__ =", py_bayes.__all__)
for sub in ("analysis", "diagnostics", "priors", "utils"):
    mod = getattr(py_bayes, sub)
    print(f"\npy_bayes.{sub}")
    for name in mod.__all__:
        params = ", ".join(inspect.signature(getattr(mod, name)).parameters)
        print(f"  {name}({params})")
```

```text
py_bayes.__all__ = ['PymcLinearRegEngine', 'PymcHierarchicalEngine', 'PymcPoissonEngine', 'PymcLogisticEngine', 'parse_prior', 'get_default_priors', 'check_convergence', 'compare_priors']

py_bayes.analysis
  compare_priors(model_spec, data, formula, priors, test_data, metrics, draws, tune, chains, verbose)
  compare_prior_predictive(model_spec, data, formula, priors, n_samples, verbose)
  summarize_prior_predictive(prior_predictive_results, percentiles)

py_bayes.diagnostics
  check_convergence(fit, rhat_threshold, ess_threshold, warn)
  posterior_predictive_check(fit, data, statistics, n_samples, random_state)

py_bayes.priors
  parse_prior(prior_spec)
  get_default_priors()

py_bayes.utils
  validate_n_samples(n_samples, trace, parameter_name)
  get_available_samples(trace)
  compute_ic_stats(trace)
  stats_dict_to_long(stats_dict)
  posterior_sample_indices(total_samples, n_samples, seed)
```

| Group | Names | Use |
|---|---|---|
| Engines | `PymcLinearRegEngine`, `PymcHierarchicalEngine`, `PymcPoissonEngine`, `PymcLogisticEngine` | Selected through `engine="pymc"` / `"pymc_hierarchical"`, never called directly |
| Priors | `parse_prior`, `get_default_priors` | Prior strings such as `"normal(0, 10)"` |
| Diagnostics | `check_convergence`, `posterior_predictive_check` | Rhat, ESS, divergences; replicated-data checks |
| Analysis | `compare_priors`, `compare_prior_predictive`, `summarize_prior_predictive` | Refit under several priors, or look at what each prior implies before data |
| Utils | `compute_ic_stats`, `posterior_sample_indices`, `validate_n_samples`, `get_available_samples`, `stats_dict_to_long` | Helpers the engines use |

`py_bayes.__all__` does not include `posterior_predictive_check`, `compare_prior_predictive` or `summarize_prior_predictive`; import those from `py_bayes.diagnostics` and `py_bayes.analysis`. The prior parser:

```python
import py_bayes

print(py_bayes.get_default_priors())
print(py_bayes.parse_prior("normal(0, 10)"))
print(py_bayes.parse_prior("half_cauchy(2.5)"))
```

```text
{'prior_intercept': 'normal(0, 2.5)', 'prior_coefs': 'normal(0, 2.5)', 'prior_sigma': 'half_cauchy(2.5)'}
{'dist': 'normal', 'mu': 0.0, 'sigma': 10.0}
{'dist': 'half_cauchy', 'beta': 2.5}
```

## Check priors before you fit

`compare_prior_predictive` samples the outcome that each prior set implies before the data is seen; `summarize_prior_predictive` condenses the draws. The `preem` outcome `target` has mean 105.8 and sd 34.2, so a prior set is sensible when its prior predictive covers roughly that range.

```python
import logging, warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_bayes.analysis import compare_prior_predictive, summarize_prior_predictive

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
formula = "target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1"
print("observed target mean/sd:", round(pr["target"].mean(), 1), round(pr["target"].std(), 1))
priors = {
    "default": {},
    "data_scale": dict(prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)"),
}
draws = compare_prior_predictive(pp.linear_reg(engine="pymc"), pr, formula, priors, n_samples=300, verbose=False)
print(type(draws).__name__, {k: v.shape for k, v in draws.items()})
print(summarize_prior_predictive(draws).round(1).to_string())
```

```text
observed target mean/sd: 105.8 34.2
dict {'default': (57, 300), 'data_scale': (57, 300)}
        prior  mean    std      min      max    p2.5    p25   p50    p75   p97.5
0     default  -1.4  111.5  -3146.0   2756.2  -111.0  -22.1   0.2   21.0   106.4
1  data_scale  53.3  918.8 -11135.1  10981.3 -1779.3 -333.9  84.0  480.8  1765.2
```

Read this honestly: the default set is centred near 0 (wrong for this outcome), while the "data scale" set is centred near the outcome mean but is far too wide, with a standard deviation above 1,000 and extremes in the tens of thousands, because the predictors are unstandardised. The prior predictive call takes no seed, so these numbers change a little from run to run. Neither is a good prior. Standardising predictors and outcome, then using priors on the unit scale, fixes both problems at once; Chapter 49 shows the cost of skipping this (a clean-converging fit with test RMSE 86.4 against 21.6 for scaled priors).

## Fit, then diagnose

`check_convergence` takes the fitted `ModelFit` (`wflow_fit.fit`), not the workflow fit or the ArviZ object. `posterior_predictive_check` replicates data from the posterior and returns p-values for each summary statistic (a value near 0 or 1 flags a statistic the model does not reproduce).

```python
import logging, warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_bayes.diagnostics import check_convergence, posterior_predictive_check
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
formula = "target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1"
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=400, tune=400, progressbar=False, random_seed=7)

fit = workflow().add_formula(formula).add_model(spec).fit(pr.iloc[:30])
diag = check_convergence(fit.fit, warn=False)
print({k: v for k, v in diag.items() if k in ("rhat_ok", "ess_ok", "divergences_ok")})
ppc = posterior_predictive_check(fit.fit, n_samples=200)
print(sorted(ppc))
print("observed:", {k: round(v, 1) for k, v in ppc["observed"].items()})
print("p_values:", {k: round(v, 2) for k, v in ppc["p_values"].items()})
```

```text
{'rhat_ok': True, 'ess_ok': False, 'divergences_ok': True}
['calibrated', 'n_samples', 'observed', 'p_values', 'replicated_mean']
observed: {'mean': 96.7, 'std': 32.1, 'min': 30.0, 'max': 172.7}
p_values: {'mean': 0.47, 'std': 0.69, 'min': 0.44, 'max': 0.48}
```

`ess_ok` is `False` here: with 2 chains and 400 draws each, the minimum effective sample size falls under the default `ess_threshold=400`. That is the check working, not a bug. The p-values are all inside (0.05, 0.95), so on mean, std, min and max the model reproduces the sample.

## Sequential updating

`ModelFit.update(new_data)` and `WorkflowFit.update(new_data)` absorb a new batch by moment-matching the current posterior into new priors and sampling on the new batch alone. It returns a new fit and leaves the original unchanged. Only the `py_bayes` PyMC engines implement it; other engines raise `NotImplementedError`.

```python
import logging, warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
formula = "target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1"
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=400, tune=400, progressbar=False, random_seed=7)
fit = workflow().add_formula(formula).add_model(spec).fit(pr.iloc[:30])
fit2 = fit.update(pr.iloc[30:51])
_, c1, _ = fit.extract_outputs()
_, c2, _ = fit2.extract_outputs()
print(pd.concat([c1.set_index("term")["estimate"].rename("batch1"),
                 c2.set_index("term")["estimate"].rename("after_update")], axis=1).round(2))
print("rows in the original fit after update:", len(fit.fit.fit_data["y_train"]))
```

```text
                                      batch1  after_update
term                                                      
Intercept                             104.70        109.70
new_sweet_sr_margin                     1.44          3.02
mean_nwe_hsfo_crack_trade_month_lag1    0.85         -0.18
rows in the original fit after update: 30
```

The estimates move once the second batch arrives, and with 21 new rows and a moment-matched (Gaussian) prior this is an approximation of the full-data posterior, not an identity. Compare against a batch refit before relying on it.

```mermaid
flowchart LR
    B1["batch 1"] --> F1["fit: MCMC on batch 1"]
    F1 --> P1["posterior"]
    P1 --> M["moment-match to new priors"]
    B2["batch 2 only"] --> F2["fit.update(batch 2)"]
    M --> F2
    F2 --> N["new fit, original unchanged"]
```

*Sequential updating: the first fit's posterior becomes the prior for a fit on the new batch alone.*

## Hierarchical fit

`pymc_hierarchical` takes `group_col` (required) plus `group_varying_intercept`, `group_varying_slopes` and `prior_group_*` arguments. This fit uses four countries from `refinery_margins`, kept short on purpose.

```python
import logging, warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes
import py_parsnip as pp
from py_bayes.diagnostics import check_convergence
from py_workflows import workflow

rm = pd.read_csv("_md/__data/refinery_margins.csv")
countries = sorted(rm["country"].unique())[:4]
df = rm[rm["country"].isin(countries)].dropna(subset=["brent_cracking_nw_europe", "brent", "dubai"]).reset_index(drop=True)
spec = pp.linear_reg(engine="pymc_hierarchical").set_args(
    group_col="country", group_varying_intercept=True,
    prior_group_intercept_mean="normal(0, 10)", prior_group_intercept_sd="half_cauchy(5)",
    prior_fixed_coefs="normal(0, 5)", prior_sigma="half_cauchy(5)",
    chains=2, draws=300, tune=300, progressbar=False, random_seed=1)
fit = workflow().add_formula("brent_cracking_nw_europe ~ brent + dubai").add_model(spec).fit(df)
_, coefs, stats = fit.extract_outputs()
print(len(df), "rows,", countries)
print(coefs[["group", "term", "estimate", "std_error"]].round(2).to_string(index=False))
diag = check_convergence(fit.fit, warn=False)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in diag.items() if k != "warnings"})
```

```text
768 rows, ['Algeria', 'Denmark', 'Germany', 'Italy']
  group        term  estimate  std_error
   None    mu_alpha      4.55       0.30
   None sigma_alpha      0.15       0.20
Algeria   Intercept      4.54       0.28
Denmark   Intercept      4.55       0.28
Germany   Intercept      4.54       0.28
  Italy   Intercept      4.54       0.28
   None       brent      0.14       0.06
   None       dubai     -0.14       0.06
{'rhat_ok': False, 'ess_ok': False, 'divergences_ok': False, 'max_rhat': 1.057, 'min_ess_bulk': 64.126, 'min_ess_tail': 135.849, 'n_divergences': 5}
```

The diagnostics fail on purpose-short sampling: Rhat above 1.01, a few divergences and a low ESS. The estimates are not trustworthy as printed. The remedy is more `draws`/`tune`, a higher `target_accept`, and checking that the group-level scale (`sigma_alpha`) is not pinned near zero. All four group intercepts shrink to almost the same value (4.54 to 4.55), consistent with a `sigma_alpha` near 0.15.

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| Trusting default priors on unstandardised data | Standardise, or set priors on the data scale and inspect `compare_prior_predictive` first |
| `check_convergence(workflow_fit)` | `check_convergence(workflow_fit.fit)` takes the `ModelFit` |
| Treating good Rhat as proof of a sensible posterior | Rhat/ESS say the sampler mixed, not that the model is right; run a posterior predictive check and score held-out data |
| Expecting `linear_reg` priors on `poisson_bayes` | The signatures differ: `linear_reg` defaults are `normal(0, 2.5)`, while `poisson_bayes` and `logistic_bayes` default to `prior_intercept="normal(0, 10)"`, `prior_coefs="normal(0, 5)"` (read with `inspect.signature`) |
| `.update()` on a non-Bayesian fit | Raises `NotImplementedError`; refit instead |
| Importing `posterior_predictive_check` from `py_bayes` | It lives in `py_bayes.diagnostics` (not in `py_bayes.__all__`) |

## Dashboard

The dashboard has no Bayes-specific page. Bayesian models appear as model choices in the model catalogue: `linear_reg` lists the `pymc` and `pymc_hierarchical` engines, and `poisson_bayes`, `logistic_bayes` and `dynamic_reg` are catalogued with the `pymc` engine (`react-dashboard/backend/api/routes/models.py`; `frontend/src/data/modelDefinitions.ts`). A run is submitted from Build & Execute like any other model, and the result is read on Model Details. The one Bayesian capture available is the `dynamic_reg` coefficients view on the `preem` data (a real PyMC fit with 300 draws, 300 tune, 2 chains):

![Model Details, dynamic_reg coefficients (PyMC fit on preem)](../images/dash/dash_details_dynamic_reg_coefficients.png)

No capture is available for the Rhat/ESS diagnostics, prior comparison or sequential update in the dashboard, and I have not verified that the dashboard exposes them.

## When to use it

| Pros | Cons |
|---|---|
| Full posterior and credible intervals, not just point estimates | Sampling is slow next to sklearn/statsmodels |
| Priors encode domain knowledge; partial pooling across groups | Priors need the data on a sensible scale |
| `update()` absorbs new batches without a full refit | Moment-matched updates are approximate |
| Diagnostics are built in | Needs the optional `bayes` extra and a C++ compiler (or numba) for speed |

## Related chapters

Chapter 48 (Bayesian modelling), Chapter 50 (dynamic_reg and online Bayes), Chapter 98 (Bayesian convergence and panel operations), Chapter 49 (engines, priors and diagnostics in practice).
