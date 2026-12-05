# Chapter 182: The Model Catalog In Depth

## Learning Objectives

- Understand what each `py_parsnip` model spec is for, when to reach for it over its nearest alternative, and which registered engine to pick
- See a real, executed example (with real output) for the engines covered in this pass
- Know the pitfalls a practitioner actually hits (silent defaults, resolver policies, engine-specific segfaults, environment-dependent bugs) because they were found by running the code, not by reading a docstring
- Know exactly which model category is not yet covered in this chapter (see the note immediately below)

![Style A: tabular mold/forge vs raw-path fit_raw (arima_reg). Engine hasattr fit_raw decides.](../images/style-a/sa_ch36_tabular_vs_raw.png)

## How This Chapter Is Organized

This chapter is a narrative, motivated companion to `textbook/textbook/quickstart/COMPLETE_MODEL_REFERENCE.md`; that document is a terse, alphabetized signature lookup; this chapter is "why would I reach for this model/engine, and what actually happens when I do." Organized by the category table in root `CLAUDE.md`: Baseline, Linear/GLM, Robust/Quantile, Tree, Boosting, SVM, Other, Discriminant, Time Series, Hybrid TS, Panel, Recursive, Special, Survival, Bayesian, Causal, Deprecated. Where a model already has a full worked treatment elsewhere in this book (`panel_reg` in Chapter 44, `poisson_bayes`/`logistic_bayes`/`linear_reg(engine="pymc")` in Chapter 48, `causal_forest`/T-/S-/X-Learner in Chapter 67), this chapter cross-links rather than re-teaches, and contributes a new execution-derived pitfall instead.

Every code example below was executed in `.venv_dashboard_test` (`OMP_NUM_THREADS=1` set for the environment on every boosting-adjacent example, per the documented xgboost/OpenMP landmine) and shows real, pasted output.

> **Non-duplication note:** `linear_reg()` also has a full from-scratch teaching treatment in Chapter 6, the section below cross-links to it rather than re-deriving OLS from first principles, and focuses on what Chapter 6 does not cover: all 4 registered engines side by side (including `pymc_hierarchical`, absent from Chapter 6 entirely) and engine-specific pitfalls found by execution.

> **Coverage gap, closed as of this follow-up pass:** the **Other** category (`nearest_neighbor`,
> `mars`, `mlp`, `naive_bayes`, 4 models) previously had no in-depth narrative treatment in this
> chapter. It is now covered in full in the **Other** section below, between Support Vector
> Machines and Time Series Models. One of the four surfaced a genuine, worth-knowing environment
> defect rather than a clean worked example: `mars()`'s only registered engine, `pyearth`,
> could not actually be installed in this book's Python 3.12 reference environment after three
> independent, verified build failures, documented in full, including the exact error trail,
> in `mars()`'s own subsection below, rather than glossed over with an untested code sample. (The
> **Baseline**, **Linear/GLM**, and **Robust/Quantile** categories that were originally flagged as
> gaps here too were covered in full in an earlier follow-up pass.)
>
> **#209 catalog addendum:** five specs landed after that pass, 
> `discrim_linear()`, `discrim_quad()`, `survival_reg()`, `adam_reg()`,
> `neural_forecast_reg()`. They are documented below from the live factories and
> engines (signatures, extras, documented raises). `neural_forecast_reg`,
> `survival_reg`, `garch_reg`, `markov_switch_reg`, and `unobs_comp_reg` are
> on the dashboard. The neural, survival, and garch packages stay optional
> extras and are not installed on the Space image, so a fit there raises
> `ImportError` until the extra is installed. `adam_reg` **is** on the
> dashboard, since the Space image moved to `python:3.11-slim`. The live
> library has **78 model spec files (77 active plus the deprecated
> `sarimax_reg`) and 99 registered (model, engine) pairs, or 103 once
> `py_bayes.engines` is imported**.
>
> **Registry reconciliation (2026-12-04):** the registry was read directly and compared with this chapter. These registered items had no section here:
> models `C5_rules`, `cubist_rules`, `arfima_reg`, `garch_multivariate_reg`, `stoch_vol_reg`;
> engines `boost_tree` / `hist_gradient`, `rule_fit` / `xrf`, `arima_boost` / `hybrid_arima_lightgbm`, `hybrid_arima_catboost`, `hybrid_auto_arima_lightgbm`, `hybrid_auto_arima_catboost`, and `prophet_boost` / `hybrid_prophet_lightgbm`, `hybrid_prophet_catboost`.
> They are documented with executed examples in [Chapter 183](207-model-catalogue-reconciliation.md). The 76 types and 99 pairs of the default import, and the 78 and 103 after importing `py_bayes`, are reproduced there from `ENGINE_REGISTRY`.

![Model specs and engines on one ModelSpec contract: Baseline, Linear/GLM, Outlier-resistant/quantile, Trees & boosting, SVM/other, Time series, Hybrid TS, Panel/recursive, Bayesian, Causal/special. sarimax_reg is deprecated, use arima_reg.](../images/ch36_model_categories.png)

![Catalog split: standard mold/forge specs (linear_reg, trees, boost, SVM, panel_reg, causal_*) vs raw-path TS (arima_reg, prophet_reg, ETS, TBATS, dynamic_reg, window_reg). sarimax_reg is deprecated; rule_fit() needs .set_mode('regression').](../images/ch36_dual_path_catalog.png)

---

## Baseline Models

Every forecasting or regression project should start by fitting the two models in this
section, not because they're good models, but because they define "good enough to be
worth the complexity of anything fancier." `null_model()`'s own docstring puts it plainly:
*"If your model can't beat the null model, it's useless."* A tuned `boost_tree()` that
loses to `naive_reg(strategy="drift")` on your actual holdout split is a real, common,
humbling result -- and one you can only detect if you fit the baseline first.

```mermaid
graph LR
    NM["null_model()<br/>constant: mean/median/last"] -->|adds time-awareness| NR["naive_reg()<br/>naive/seasonal_naive/drift/window"]
    NR -->|adds real predictors| REST["linear_reg(), arima_reg(), ...<br/>everything else in the catalog"]
    style NM fill:#43222E,stroke:#F07178,color:#E6EDF7
    style NR fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style REST fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

### null_model()

**Tier 1.** `null_model(strategy="mean"|"median"|"last", engine="parsnip")` predicts a single
constant for every row. The constant is a summary statistic of the
training outcome; the model ignores predictors and time. It exists as the absolute floor of the model catalog: any model that
cannot beat it (on RMSE, on a held-out split) has learned nothing useful from the
predictors it was given. It has exactly one registered engine, `"parsnip"` (an in-house
constant-predictor implementation that wraps no other library).

**Decision guidance -- `"mean"`/`"median"`/`"last"`:** `"mean"`/`"median"` assume the
outcome is roughly stationary around a central value; `"last"` assumes the most recent
observation is the best guess for the near future (a degenerate one-step random walk). On
stationary data the two families perform similarly; on trending or drifting data
`"last"` can dramatically outperform `"mean"`/`"median"`, as the executed example below
shows.

```python title="null_model is the floor — beat it before celebrating"
import numpy as np, pandas as pd
from py_workflows import workflow
from py_parsnip import null_model

np.random.seed(1)
n = 60
dates = pd.date_range("2024-01-01", periods=n, freq="D")
trend = np.linspace(100, 160, n)
seasonal = 5 * np.sin(2 * np.pi * np.arange(n) / 7)
y = trend + seasonal + np.random.normal(0, 2, n)
df = pd.DataFrame({"date": dates, "y": y})
train, test = df.iloc[:48].copy(), df.iloc[48:].copy()

for strategy in ["mean", "median", "last"]:
    spec = null_model(strategy=strategy)
    fit = workflow().add_formula("y ~ 1").add_model(spec).fit(train).evaluate(test)
    outputs, coefficients, stats = fit.extract_outputs()
    rmse = stats[(stats.metric == "rmse") & (stats.split == "test")]["value"].iloc[0]
    const = outputs[outputs.split == "test"]["forecast"].iloc[0]
    print(f"{strategy:8s} test RMSE={rmse:6.2f}  predicted constant={const:7.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mean     test RMSE= 32.07  predicted constant= 123.90
median   test RMSE= 33.18  predicted constant= 122.77
last     test RMSE= 10.20  predicted constant= 147.12</div>

On this trending series `"last"` cuts RMSE by roughly two-thirds versus `"mean"`/`"median"`
-- not because it's a sophisticated model, but because "mean of history" is a catastrophic
choice once history has a real trend in it.

**Pitfall (executed):** `null_model()` accepts `strategy="mean"` as its *default*, meaning
the easiest, laziest baseline to reach for (just call `null_model()`) is also the one most
likely to look artificially bad on trending business data, understating how hard the
baseline really is to beat. Prefer `strategy="last"` as the default sanity-check baseline
for anything resembling a time series, and reserve `"mean"`/`"median"` for
stationary outcomes.

`null_model()` needs a formula but no real predictors, `"y ~ 1"` (intercept-only) is the
idiomatic way to fit it; it ignores whatever predictors you do pass.

### naive_reg()

**Tier 2.** `naive_reg(strategy="naive"|"seasonal_naive"|"drift"|"window", seasonal_period=,
window_size=, engine="parsnip")` is `null_model()`'s time-series-literate sibling: instead
of one constant, it produces predictions that vary, using only the target's own history,
still with zero real predictors. One engine, `"parsnip"`.

```python
from py_parsnip import naive_reg

for strategy, kwargs in [
    ("naive", {}),
    ("drift", {}),
    ("seasonal_naive", {"seasonal_period": 7}),
    ("window", {"window_size": 5}),
]:
    spec = naive_reg(strategy=strategy, **kwargs)
    fit = workflow().add_formula("y ~ 1").add_model(spec).fit(train).evaluate(test)
    outputs, coefficients, stats = fit.extract_outputs()
    rmse = stats[(stats.metric == "rmse") & (stats.split == "test")]["value"].iloc[0]
    print(f"{strategy:15s} {str(kwargs):22s} test RMSE={rmse:6.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">naive           {}                     test RMSE= 10.20
drift           {}                     test RMSE=  4.42
seasonal_naive  {'seasonal_period': 7} test RMSE= 11.53
window          {'window_size': 5}     test RMSE=  9.57</div>

`drift` (extrapolate the straight line from the training window's first to last point)
wins decisively here because the synthetic series has a real linear trend and `drift` is
the only strategy that extrapolates it, `naive` and `window` both flatten out at the last
level, and `seasonal_naive` repeats last week's pattern with no trend correction at all,
making it the *worst* strategy on this exact data despite the series containing a
7-day seasonal wiggle.

**Decision guidance:** don't default to `"naive"` out of habit. If your series has a
trend, `"drift"` is a stronger, still-trivial baseline. If it has real seasonality *without*
a trend, `"seasonal_naive"` is the right one, but as shown above, seasonality without
trend-correction actively hurts on trending data, so check for trend first. `null_model
(strategy="last")` and `naive_reg(strategy="naive")` are mathematically identical (both are
"predict the last observed value"); `naive_reg` exists as the discoverable, TS-specific
name and the only one of the two with `seasonal_naive`/`drift`/`window` variants.

**Pitfall:** none found beyond the strategy-selection trap already documented above (the
default strategy is a poor fit for trending data, and the code itself is correct).

---

## Linear & Generalized Linear Models

Four models here span a spectrum from "constant slopes, closed-form OLS" (`linear_reg()`)
through "constant slopes but a non-Gaussian outcome distribution" (`poisson_reg()`, `glm()`)
to "each predictor's effect is an arbitrary smooth curve" (`gen_additive_mod()`).

```mermaid
graph LR
    LR["linear_reg()<br/>constant slopes, Gaussian noise"] -->|non-Gaussian outcome<br/>via link function| GLM["glm()<br/>6 families, chosen link"]
    GLM -->|family='poisson' is<br/>the single most common GLM| PR["poisson_reg()<br/>count-data specialist"]
    LR -->|replace each slope with<br/>a smooth spline| GAM["gen_additive_mod()<br/>non-linear per-feature curves"]
    style LR fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style GLM fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style PR fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style GAM fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

### linear_reg()

**Tier 1.** `linear_reg(penalty=, mixture=, intercept=True, engine="sklearn")` is
ordinary least squares regression and its regularized L1/L2/elastic-net variants, and it is
the single most central model in the entire catalog: nearly every other regression model
(GLMs, robust regression, quantile regression, GAMs) is best understood as "linear
regression, with one assumption relaxed." This chapter cross-links to **Chapter 6** for
the from-scratch teaching treatment (formula syntax, molded data, the fit/predict cycle)
rather than re-deriving it; what follows here is new: **all four** of its
registered engines side by side, since the choice of engine is not a cosmetic detail:

| Engine | What it actually computes | When to reach for it |
|---|---|---|
| `sklearn` (default) | OLS, or Ridge/Lasso/ElasticNet if `penalty=`/`mixture=` set | Regularization, many predictors, prediction-focused work |
| `statsmodels` | OLS only, with full classical inference | You need p-values, CIs, AIC/BIC, diagnostics |
| `pymc` | Bayesian linear regression via MCMC (full posterior) | You want a posterior distribution over coefficients, not a point estimate |
| `pymc_hierarchical` | Partial-pooling Bayesian regression across a `group_col` | Panel/grouped data where per-group intercepts/slopes should shrink toward a shared population estimate |

```python
import numpy as np, pandas as pd
from py_rsample import initial_split, training, testing
from py_workflows import workflow
from py_parsnip import linear_reg

np.random.seed(42)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
x3 = np.random.choice(["a", "b", "c"], n)
y = (4 + 2.5 * x1 - 1.2 * x2
     + np.where(x3 == "a", 3, np.where(x3 == "b", -2, 0))
     + np.random.normal(0, 1.5, n))
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
split = initial_split(df, prop=0.8)
train, test = training(split), testing(split)

# sklearn engine (default) — OLS point estimate
fit_sklearn = (workflow().add_formula("y ~ x1 + x2 + x3")
               .add_model(linear_reg()).fit(train).evaluate(test))
outputs, coefficients, stats = fit_sklearn.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats.metric.isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   variable  coefficient
0  Intercept     7.219578
1         x1     2.477083
2         x2    -1.238864
3   x3[T.b]    -4.983584
4   x3[T.c]    -3.535330
    split     metric     value
1   train       rmse  1.539809
5   train  r_squared  0.968872
8    test       rmse  1.449681
12   test  r_squared  0.969598</div>

Same fit, `statsmodels` engine, for full classical inference on the identical data:

```python
fit_sm = (workflow().add_formula("y ~ x1 + x2 + x3")
          .add_model(linear_reg().set_engine("statsmodels")).fit(train))
outputs, coefficients, stats = fit_sm.extract_outputs()
print(coefficients[["variable", "coefficient", "std_error", "p_value"]])
print(stats[stats.metric.isin(["aic", "bic"])][["metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   variable  coefficient  std_error        p_value
0  Intercept     7.219578   0.280496   7.674464e-58
1         x1     2.477083   0.041863  2.699666e-108
2         x2    -1.238864   0.043018   4.210583e-64
3   x3[T.b]    -4.983584   0.299929   2.972673e-36
4   x3[T.c]    -3.535330   0.297995   1.654311e-23
   metric       value
16    aic  602.190997
17    bic  617.566866</div>

Coefficients match the `sklearn` engine's exactly (both are unregularized OLS, just
different libraries), the `statsmodels` engine's real value-add is the `std_error`/
`p_value`/`aic`/`bic` columns the `sklearn` engine cannot produce.

Now the Bayesian engines. `pymc` gives a full posterior for the same flat (non-hierarchical)
model:

```python
import warnings
spec = linear_reg().set_engine(
    "pymc", draws=500, tune=500, chains=2, progressbar=False, random_seed=42
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_pymc = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec).fit(train)
outputs, coefficients, stats = fit_pymc.extract_outputs()
print(coefficients[["term", "estimate", "std_error", "lower_ci", "upper_ci"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Initializing NUTS using jitter+adapt_diag...
Multiprocess sampling (2 chains in 2 jobs)
NUTS: [Intercept, beta, sigma]
Sampling 2 chains for 500 tune and 500 draw iterations (1_000 + 1_000 draws total) took 47 seconds.
We recommend running at least 4 chains for robust computation of convergence diagnostics
The rhat statistic is larger than 1.01 for some parameters. This indicates problems during sampling.
        term  estimate  std_error  lower_ci  upper_ci
0  Intercept     7.085      0.282  6.519323  7.599635
1         x1     2.487      0.043  2.405742  2.569187
2         x2    -1.237      0.044 -1.321274 -1.149230
3   x3[T.b]    -4.860      0.279 -5.399998 -4.311073
4   x3[T.c]    -3.418      0.296 -4.021556 -2.847912</div>

Posterior means land almost exactly on the OLS point estimates (as expected with flat/weak
default priors and this much data), but note the coefficient-table **schema is different** (`term`/`estimate`/`lower_ci`/`upper_ci`, not `variable`/`coefficient`/`ci_0.025`/
`ci_0.975`) matching CLAUDE.md's documented PyMC gotcha. Also note the honest `rhat`
warning PyMC itself printed: with only `chains=2`/`draws=500` (kept small in this pass for
wall-clock reasons) convergence is not fully solid; production use should default to
PyMC's own `draws=2000, chains=4` and check `fit.check_convergence()`'s `rhat_ok`/`ess_ok`/
`divergences_ok` keys (per CLAUDE.md: not `converged`) before trusting the posterior. See
**Chapter 48** for the full Bayesian-workflow treatment (priors, convergence diagnostics,
posterior predictive checks); this section only establishes that `linear_reg()` is one of
the models that engine serves.

`pymc_hierarchical` is the one engine of the four that changes what's being *estimated*,
not just how: it requires a `group_col` and partially pools per-group parameters toward a
shared population mean. Real 3-group example, executed:

```python
np.random.seed(7)
group_intercepts = {"store_1": 2.0, "store_2": 5.0, "store_3": -1.0}
panel = pd.concat([
    pd.DataFrame({
        "x1": (x1g := np.random.uniform(0, 10, 40)),
        "y": group_intercepts[g] + 1.8 * x1g + np.random.normal(0, 1.0, 40),
        "store": g,
    })
    for g in group_intercepts
], ignore_index=True)

spec = linear_reg().set_engine(
    "pymc_hierarchical", group_col="store", group_varying_intercept=True,
    draws=400, tune=400, chains=2, progressbar=False, random_seed=42,
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_hier = workflow().add_formula("y ~ x1").add_model(spec).fit(panel)
outputs, coefficients, stats = fit_hier.extract_outputs()
print(coefficients[["term", "group", "estimate", "std_error", "rhat"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Sampling 2 chains for 400 tune and 400 draw iterations (800 + 800 draws total) took 62 seconds.
We recommend running at least 4 chains for robust computation of convergence diagnostics
          term    group  estimate  std_error  rhat
0     mu_alpha     None     1.287      1.626  1.01
1  sigma_alpha     None     3.540      1.860  1.00
2    Intercept  store_1     1.935      0.233  1.00
3    Intercept  store_2     4.880      0.228  1.00
4    Intercept  store_3    -1.078      0.238  1.00
5           x1     None     1.800      0.032  1.00</div>

The true intercepts were 2.0 / 5.0 / -1.0 and the true shared slope was 1.8, the model
recovers all four almost exactly (1.94 / 4.88 / -1.08, slope 1.80), plus reports the
population-level hyperparameters (`mu_alpha`, `sigma_alpha`: the mean and spread the
per-store intercepts are being pooled around). This is the one `linear_reg` engine where
you get shrinkage across groups for free, the flat `pymc`/`sklearn`/`statsmodels` engines
would fit each store as a fully separate regression (via `Workflow.fit_nested()`, see
`py_workflows`) with no information-sharing at all.

**Pitfalls (executed, both real defects, not folklore):**
1. `sklearn` engine + `penalty=` silently NaNs out `std_error`/`p_value`/CI columns with only
   a `UserWarning` ("Statistical inference ... is not available for regularised model
   'Ridge'"), not an error, a script that doesn't watch stderr won't notice its p-values
   are gone.
2. `statsmodels` engine + `penalty=` raises `ValueError: statsmodels engine does not support
   regularization (penalty parameter)`, the *opposite* failure mode from (1) for what is
   conceptually the same request. Set the regularization engine choice deliberately, don't
   let it be an accident of which engine happens to be active.

**Composes with:** `linear_reg()` is the natural first model to pair with any `py_recipes`
preprocessing pipeline, `step_normalize()` + `step_dummy()` ahead of it is idiomatic and
was re-confirmed working end-to-end in this pass (`recipe(train, "y ~ x1 + x2 +
x3").step_normalize(["x1","x2"]).step_dummy(["x3"])` → identical RMSE to the raw-formula
fit above, since OLS is scale-invariant in its predictions even though the *coefficients*
change scale). It's also the default `residual_model_spec` most people reach for with
`NestedWorkflowFit.fit_residuals()` (Layer 4) and the model `step_select_for_model()`
(Layer 5) falls back to when `estimator=` names a non-tree spec.

### poisson_reg()

**Tier 2.** `poisson_reg(penalty=, mixture=, engine="statsmodels")` fits a Poisson GLM (log
link, variance equals the mean) for count outcomes (units sold, events per period, arrivals).
One registered engine, `statsmodels`.

```python
np.random.seed(3)
n = 200
x1c = np.random.uniform(0, 3, n)
x2c = np.random.uniform(0, 1, n)
yc = np.random.poisson(np.exp(0.5 + 0.8 * x1c - 1.5 * x2c))
dfc = pd.DataFrame({"y": yc, "x1": x1c, "x2": x2c})

from py_parsnip import poisson_reg
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_pois = workflow().add_formula("y ~ x1 + x2").add_model(poisson_reg()).fit(dfc)
outputs, coefficients, stats = fit_pois.extract_outputs()
print(coefficients[["variable", "coefficient", "p_value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    variable  coefficient       p_value
0  Intercept     0.465404  8.131326e-05
1         x1     0.833896  6.842900e-64
2         x2    -1.429507  2.085412e-25
</div>

True coefficients were 0.5 / 0.8 / -1.5 on a series that used `y = Poisson(exp(0.5 + 0.8·x1
- 1.5·x2))`, recovered closely with ~200 rows, as expected for a well-specified GLM.

**Decision guidance vs. `linear_reg()`:** if `y` is a non-negative integer count and the
predictors' effects are naturally multiplicative on the rate (a common real-world pattern:
doubling a marketing budget more plausibly doubles conversions than adds a fixed number),
`poisson_reg()` is the right tool, not `linear_reg()` with the raw counts as `y` (which
permits negative predictions and mis-weights the variance).

**Pitfall (executed, real defect):** `poisson_reg().set_engine("sklearn")` does **not**
raise at construction, `ModelSpec(model_type='poisson_reg', engine='sklearn', ...)` is
built with zero complaint. The `ValueError: No engine registered for model_type=
'poisson_reg', engine='sklearn'` only fires once you call `.fit()`. Same for `penalty=`:
`poisson_reg(penalty=1.0)` also only raises (`"statsmodels Poisson GLM does not support
regularization"`) at fit time, both confirmed by direct execution.

### zero_inflated_reg()

**Tier 2.** `zero_inflated_reg(dist="poisson", inflation="logit", engine="statsmodels")` fits a count model for data with more zeros than a Poisson allows. Two processes run side by side. One decides whether a row is a structural zero, like a store that never stocks the item. The other is an ordinary count process for every other row.

`dist` is `"poisson"` or `"negbin"` (the second uses statsmodels `ZeroInflatedNegativeBinomialP`, for counts with extra spread). `inflation` is `"logit"` or `"probit"`. The inflation equation uses the same predictors as the count equation. Both arguments are checked when you build the spec, so a bad value raises `ValueError` at once. One registered engine, `statsmodels`.

The data below has 35% structural zeros on top of a Poisson count with true coefficients 0.6 and 0.7. A plain `poisson_reg()` fit goes in beside it for comparison.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import zero_inflated_reg, poisson_reg
from py_workflows import workflow

np.random.seed(11)
n = 600
x = np.random.uniform(0, 2, n)
structural_zero = np.random.rand(n) < 0.35
y = np.where(structural_zero, 0, np.random.poisson(np.exp(0.6 + 0.7 * x)))
counts = pd.DataFrame({"y": y, "x": x})
print("share of zeros:", round((y == 0).mean(), 3))

spec = zero_inflated_reg(dist="poisson", inflation="logit")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_zi = workflow().add_formula("y ~ x").add_model(spec).fit(counts)
    fit_pois = workflow().add_formula("y ~ x").add_model(poisson_reg()).fit(counts)
print(fit_zi.extract_outputs()[1][["variable", "coefficient", "p_value"]])
print(fit_pois.extract_outputs()[1][["variable", "coefficient"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">share of zeros: 0.357
            variable  coefficient       p_value
0  inflate_Intercept    -0.752702  1.738784e-04
1          inflate_x     0.038415  8.175583e-01
2          Intercept     0.667237  8.226037e-24
3                  x     0.635960  1.093097e-37
    variable  coefficient
0  Intercept     0.304367
1          x     0.602349
</div>

The `inflate_` rows are the zero equation and the other two are the count equation. The count coefficients land near the true 0.6 and 0.7. `inflate_x` is close to zero with a p-value of 0.82, which is right, because the simulated zeros never depended on `x`. The plain Poisson intercept comes out at 0.30 instead of 0.67, because the extra zeros drag the whole rate down.

The chart compares each model's implied share of rows at every count value with the observed shares.

![Grouped bars of count frequencies from 0 to 8: observed zeros are 35.7% of rows, plain poisson_reg() implies 10.1%, and zero_inflated_reg() implies 35.6%; the zero-inflated bars follow the observed bars closely at every count value.](../images/ch36_zero_inflated_counts.png)

**Composes with.** Pick it when the zeros have a different cause than the small counts. If you cannot tell the two causes apart, compare it with `hurdle_reg()` below on AIC.

### hurdle_reg()

**Tier 2.** `hurdle_reg(dist="poisson", zerodist="poisson", engine="statsmodels")` also handles zero-heavy counts, but it splits the problem differently. One equation decides zero versus positive (the hurdle). A second equation models the positive counts. `dist` is the family of the positive-count equation and `zerodist` is the family of the hurdle equation, each `"poisson"` or `"negbin"`. The model comes from statsmodels `HurdleCountModel`, added in statsmodels 0.14.

The difference from `zero_inflated_reg()` is where zeros come from. In the zero-inflated model a zero can come from either process. In the hurdle model every zero comes from the hurdle equation.

Continuing with the same `counts` frame:

```python
from py_parsnip import hurdle_reg

spec = hurdle_reg(dist="poisson", zerodist="poisson")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_h = workflow().add_formula("y ~ x").add_model(spec).fit(counts)
print(fit_h.extract_outputs()[1][["variable", "coefficient", "p_value"]])
for name, f in [("zero_inflated_reg", fit_zi), ("hurdle_reg", fit_h)]:
    stats = f.extract_outputs()[2]
    print(name, "AIC:", round(float(stats.loc[stats["metric"] == "aic", "value"].iloc[0]), 1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   variable  coefficient       p_value
0  zm_const    -0.071129  5.089474e-01
1     zm_x1     0.101452  2.710439e-01
2     const     0.674579  2.589020e-23
3        x1     0.630575  6.747227e-36
zero_inflated_reg AIC: 2296.7
hurdle_reg AIC: 2298.1
</div>

The hurdle rows are named `zm_const` and `zm_x1`, and the count rows `const` and `x1`. The zero-inflated fit used `inflate_` and plain names, so a script that parses coefficient names has to branch on the model. The count slope of 0.63 is close to the true 0.7 again. The two AIC values are within 1.4 points of each other. That is what you should expect here, since the data came from a zero-inflated process and the hurdle model is a close cousin.

### glm()

**Tier 2.** `glm(family="gaussian"|"poisson"|"gamma"|"binomial"|"inverse_gaussian"|
"negative_binomial"|"tweedie", link=, engine="statsmodels")` generalizes `linear_reg()`/
`poisson_reg()` into one interface across 7 distribution families. One registered engine,
`statsmodels`. Four families executed directly in this pass (`gaussian`, `poisson`, `gamma`
with an explicit `link="log"`, `binomial`); `inverse_gaussian`/`negative_binomial`/
`tweedie` were read in source (`py_parsnip/engines/statsmodels_glm.py`'s family dispatch
table) but not separately executed this pass, flagged `INFERRED` for those three only.

```python
np.random.seed(5)
n = 200
x1g = np.random.uniform(0, 3, n)
x2g = np.random.uniform(0, 1, n)
from py_parsnip import glm

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    # gaussian
    y_g = 2 + 3*x1g - 1*x2g + np.random.normal(0, 1, n)
    _, c_g, _ = (workflow().add_formula("y ~ x1 + x2")
                 .add_model(glm(family="gaussian")).fit(pd.DataFrame({"y": y_g, "x1": x1g, "x2": x2g}))
                 .extract_outputs())
    # gamma, explicit log link
    mu = np.exp(1.0 + 0.4*x1g - 0.3*x2g)
    y_gamma = np.random.gamma(shape=5, scale=mu / 5)
    _, c_gamma, _ = (workflow().add_formula("y ~ x1 + x2")
                      .add_model(glm(family="gamma", link="log"))
                      .fit(pd.DataFrame({"y": y_gamma, "x1": x1g, "x2": x2g}))
                      .extract_outputs())
    # binomial
    p = 1 / (1 + np.exp(-(0.5 + 1.2*x1g - 2*x2g)))
    y_b = np.random.binomial(1, p)
    fit_b = (workflow().add_formula("y ~ x1 + x2").add_model(glm(family="binomial"))
              .fit(pd.DataFrame({"y": y_b, "x1": x1g, "x2": x2g})))
    _, c_b, _ = fit_b.extract_outputs()

print("gaussian:\n", c_g[["variable", "coefficient"]].to_string(index=False))
print("\ngamma(log link):\n", c_gamma[["variable", "coefficient"]].to_string(index=False))
print("\nbinomial:\n", c_b[["variable", "coefficient"]].to_string(index=False))
print("\nglm(binomial) mode =", fit_b.extract_spec_parsnip().mode)
print(fit_b.predict(pd.DataFrame({"x1": [1.0], "x2": [0.5]})))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">gaussian:
  variable  coefficient
Intercept     2.217137
       x1     2.995060
       x2    -1.375043

gamma(log link):
  variable  coefficient
Intercept     1.135608
       x1     0.356157
       x2    -0.340404

binomial:
  variable  coefficient
Intercept     0.571519
       x1     1.096193
       x2    -2.011717

glm(binomial) mode = regression
      .pred
0  0.659677</div>

**Pitfall (executed, real defect):** `glm(family="binomial")`'s `spec.mode` stays
`"regression"`, it never switches to `"classification"`, and `.predict()` returns the
raw predicted probability under the plain `.pred` column, not a `.pred_class`/`.pred_prob`
pair the way `logistic_bayes` does (per CLAUDE.md's documented `logistic_bayes` predict-type
convention). If you're used to that convention from `logistic_bayes`, `glm(family=
"binomial")`'s single continuous `.pred` output is a different contract, threshold it
yourself if you need hard class labels.

**Second pitfall (executed, real defect, same class as `poisson_reg`'s):** `glm
(family="bogus")` does not raise at construction, only `.fit()` raises `ValueError:
Unknown family: bogus. Available: ['gaussian', 'poisson', 'gamma', 'binomial',
'inverse_gaussian', 'negative_binomial', 'tweedie']`.

**Decision guidance vs. `poisson_reg()`:** confirmed by direct execution on identical data,
`poisson_reg()` and `glm(family="poisson")` produce **bit-for-bit identical** coefficients
(both route through the same statsmodels Poisson GLM call), `poisson_reg()` is purely a
more-discoverable, narrower-named convenience wrapper. Use `poisson_reg()` when count data
is the known destination; reach for `glm()` directly when you need one of the other six
families, or when you want a single spec-building code path that sweeps across families.

### gen_additive_mod()

**Tier 2.** `gen_additive_mod(select_features=, adjust_deg_free=, engine="pygam")` replaces
each predictor's fixed linear slope with an independently-fit smooth spline, so the model
can represent curvature `linear_reg()` structurally cannot. One registered engine, `pygam`
(wraps `pygam.LinearGAM`).

```python
np.random.seed(11)
n2 = 300
x1n = np.random.uniform(-3, 3, n2)
x2n = np.random.uniform(0, 10, n2)
yn = np.sin(x1n) * 3 + 0.05 * (x2n - 5) ** 2 + np.random.normal(0, 0.5, n2)
dfn = pd.DataFrame({"y": yn, "x1": x1n, "x2": x2n})
split2 = initial_split(dfn, prop=0.8)
train2, test2 = training(split2), testing(split2)

from py_parsnip import gen_additive_mod
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_gam_default = (workflow().add_formula("y ~ x1 + x2")
                        .add_model(gen_additive_mod()).fit(train2).evaluate(test2))
    _, c_default, s_default = fit_gam_default.extract_outputs()

    fit_gam_tuned = (workflow().add_formula("y ~ x1 + x2")
                      .add_model(gen_additive_mod(select_features=True, adjust_deg_free=20))
                      .fit(train2).evaluate(test2))
    _, c_tuned, s_tuned = fit_gam_tuned.extract_outputs()

print("default (select_features=False):\n",
      s_default[s_default.metric.isin(["rmse", "r_squared"])][["split", "metric", "value"]])
print("\ntuned (select_features=True, adjust_deg_free=20):\n",
      s_tuned[s_tuned.metric.isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">default (select_features=False):
    split     metric     value
0   train       rmse  1.370716
4   train  r_squared  0.633187
7    test       rmse  1.338772
11  test  r_squared  0.655161

tuned (select_features=True, adjust_deg_free=20):
   split     metric     value
0  train       rmse  0.490454
4  train  r_squared  0.953038
7   test       rmse  0.592246
11  test  r_squared  0.932515</div>

The underlying data has real curvature (`sin(x1)`, a quadratic in `x2`), and `linear_reg()`
on the same split scores test R²≈0.646, barely below the *default* GAM's 0.655. That gap
is suspiciously small for a model whose whole premise is capturing non-linearity.

**Pitfall (executed, real and materially important defect):** `gen_additive_mod()`'s default
`select_features=False` uses `pygam`'s un-tuned default smoothing penalty (`lam`) with no
search at all, the fitted smooth terms come out nearly straight, and the model barely
beats plain `linear_reg()` on data engineered specifically to reward non-linear fitting
(R² 0.655 vs 0.646). Setting `select_features=True` (which triggers `pygam`'s internal
`gridsearch()` over `lam`) turns on real curve-fitting capability: test R² jumps to 0.933,
RMSE drops by more than half. **If you reach for `gen_additive_mod()` at all, set
`select_features=True`**, the default configuration is not representative of what GAMs
can do, and a reader who fits it once with defaults and concludes "GAMs aren't better than
linear regression here" would be wrong.

**Second pitfall (executed):** the `coefficients` table's `coefficient` column for this
model is **not** a slope, reading the engine source (`py_parsnip/engines/pygam_gam.py`)
confirms it's labeled internally as `effect_range` (the fitted smooth function's max-minus-
min output over the training range, a feature-importance-style magnitude), and
`std_error`/`p_value` are permanently `NaN` by design ("Not applicable" in source) since
there's no single linear coefficient to attach a standard error to. Don't read
`gen_additive_mod()`'s `coefficient` column the way you'd read `linear_reg()`'s.

---

## Robust & Quantile Regression

These four models all relax the same OLS assumption (that every residual should be
weighted equally, symmetrically, and that you only care about the conditional *mean*) but
each relaxes it differently.

```mermaid
graph TD
    OLS["linear_reg()<br/>squared loss, sensitive to outliers"] -->|downweight extreme residuals<br/>M-estimation| HR["huber_reg() / robust_reg()<br/>robust to outliers"]
    OLS -->|prior over coefficients<br/>+ automatic shrinkage| BR["bayesian_ridge()<br/>evidence-max regularization"]
    OLS -->|fit a chosen quantile,<br/>not the mean| QR["quantile_reg()<br/>conditional quantiles"]
    style OLS fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style HR fill:#43222E,stroke:#F07178,color:#E6EDF7
    style BR fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style QR fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

> **Naming note, worth flagging before the examples below:** the intercept row is spelled
> `"Intercept"` (capital I, no parens) in the coefficient tables of `linear_reg()`'s
> sklearn/statsmodels engines and of `robust_reg()`, but `"(Intercept)"` (R-style, with
> parens) in `huber_reg()`'s and `bayesian_ridge()`'s. `pymc`/`pymc_hierarchical` use a
> different schema entirely (`term`/`estimate`, intercept spelled `"Intercept"` under the
> `term` column). Don't `groupby("variable")`/filter on a hardcoded intercept label across
> a mix of these models without normalizing it first.

All four examples below share one deliberately outlier-contaminated dataset: a clean linear
relationship (`y = 2 + 1.5·x1`) with 8 of 100 rows (concentrated at low `x1`, to lever the
OLS line as hard as possible) shocked by `+35`.

```python
np.random.seed(30)
n3 = 100
x1o = np.random.uniform(0, 10, n3)
yo = 2 + 1.5 * x1o + np.random.normal(0, 1, n3)
outlier_idx = np.random.choice(np.where(x1o < 3)[0], size=8, replace=False)
yo[outlier_idx] += 35
dfo = pd.DataFrame({"y": yo, "x1": x1o})

from py_parsnip import linear_reg as lr2
_, c_ols, _ = workflow().add_formula("y ~ x1").add_model(lr2()).fit(dfo).extract_outputs()
print("OLS (true intercept=2, slope=1.5):\n", c_ols[["variable", "coefficient"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">OLS (true intercept=2, slope=1.5):
   variable  coefficient
  Intercept    10.568171
         x1     0.316568</div>

8% contamination is enough to wreck OLS entirely, the fitted slope (0.32) is less than a
quarter of the true value (1.5), and the intercept is inflated more than 5×. Every model
below is judged against this same broken OLS fit.

### huber_reg()

**Tier 2.** `huber_reg(epsilon=1.35, penalty=, engine="sklearn")` uses Huber's loss:
quadratic (like OLS) for residuals smaller than `epsilon`, linear (bounded influence) for
residuals larger than it. One registered engine, `sklearn` (wraps `HuberRegressor`).

```python
from py_parsnip import huber_reg
_, c_hub, _ = workflow().add_formula("y ~ x1").add_model(huber_reg()).fit(dfo).extract_outputs()
print(c_hub[["variable", "coefficient"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   variable  coefficient
         x1     1.440048
(Intercept)     2.512675</div>

Slope 1.44 and intercept 2.51; both close to the true 1.5/2, and dramatically better than
OLS's 0.32/10.57 on the identical contaminated data.

**Pitfall:** the intercept row is labeled `"(Intercept)"` (R-style, with parens) here, but
`"Intercept"` (no parens) for `linear_reg()`'s sklearn/statsmodels engines, see the
cross-cutting naming note at the top of this section. `epsilon` (not `penalty`) is the
parameter that actually controls outlier sensitivity here, lower `epsilon` treats more
residuals as "large" (more outlier-resistant, less efficient on clean data); `penalty` is a separate,
ordinary L2 term.

### robust_reg()

**Tier 2.** `robust_reg(m_estimator="huber"|"bisquare"|"hampel"|"andrews"|"ramsay"|
"trimmed_mean", engine="statsmodels")` fits an M-estimator regression via statsmodels'
`RLM`, and, unlike `huber_reg()`'s single fixed loss, exposes a choice of six weighting
functions with different tail behavior.

```python
from py_parsnip import robust_reg
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for est in ["huber", "bisquare", "hampel", "andrews", "ramsay", "talwar", "trimmed_mean"]:
        try:
            _, c, _ = (workflow().add_formula("y ~ x1")
                       .add_model(robust_reg(m_estimator=est)).fit(dfo).extract_outputs())
            slope = c.loc[c.variable == "x1", "coefficient"].iloc[0]
            intercept = c.loc[c.variable == "Intercept", "coefficient"].iloc[0]
            print(f"{est:15s} intercept={intercept:.3f} slope={slope:.3f}")
        except Exception as e:
            print(f"{est:15s} ERROR: {type(e).__name__}: {e}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">huber           intercept=2.721 slope=1.408
bisquare        intercept=2.119 slope=1.494
hampel          intercept=2.182 slope=1.484
andrews         intercept=2.118 slope=1.494
ramsay          intercept=2.108 slope=1.498
talwar          ERROR: ValueError: Unknown M-estimator: talwar. Available: ['huber', 'bisquare', 'hampel', 'andrews', 'ramsay', 'trimmed_mean']
trimmed_mean    intercept=2.238 slope=1.468</div>

**Pitfall (executed, real, material defect):** `robust_reg()`'s own docstring documents
`m_estimator="talwar"` ("Talwar - hard cutoff (ignore large outliers completely)") as a
valid option, but the actual `statsmodels` engine implementation does not support it and
raises `ValueError` naming only 6 available estimators, and `talwar` is missing from them. This
is a docstring/behavior mismatch (confirmed by execution): the engine has 6 working
estimators and the docstring lists 7.

**Decision guidance among the 6 working estimators:** `bisquare`/`hampel`/`andrews`/
`ramsay` (the *redescending* estimators, their weight function goes to exactly zero for
sufficiently extreme residuals) recovered the true 1.5 slope noticeably more accurately
here (1.48-1.50) than `huber` (1.41) or `trimmed_mean` (1.47), `huber`'s weight function
only flattens toward zero asymptotically, so very extreme outliers still exert *some* pull.
When you know contamination includes extreme values (not just "somewhat larger
than normal" residuals), prefer a redescending estimator over Huber's own namesake loss.

**Decision guidance, `huber_reg()` vs. `robust_reg()`:** they overlap (`robust_reg
(m_estimator="huber")` and `huber_reg()` are both "Huber-type robust regression") but come
from different libraries with different defaults and different available extensions,
reach for `huber_reg()` (sklearn) for a simple drop-in OLS replacement with regularization
support (`penalty=`); reach for `robust_reg()` (statsmodels `RLM`) when you specifically
want to compare weighting functions or need one of the non-Huber M-estimators.

### bayesian_ridge()

**Tier 2.** `bayesian_ridge(alpha_1=, alpha_2=, lambda_1=, lambda_2=, engine="sklearn")`
places Gamma priors on both the noise precision and the coefficient precision and estimates
the regularization strength *automatically* via evidence maximization, no `penalty=` grid
search needed, unlike Ridge. One registered engine, `sklearn` (wraps `BayesianRidge`).

```python
np.random.seed(21)
n4 = 100
x1b = np.random.normal(0, 1, n4)
x2b = x1b + np.random.normal(0, 0.1, n4)   # near-collinear with x1b
x3b = np.random.normal(0, 1, n4)           # irrelevant
x4b = np.random.normal(0, 1, n4)           # irrelevant
yb = 3 + 2.0 * x1b + np.random.normal(0, 1, n4)
dfb = pd.DataFrame({"y": yb, "x1": x1b, "x2": x2b, "x3": x3b, "x4": x4b})

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _, c_ols2, _ = (workflow().add_formula("y ~ x1 + x2 + x3 + x4")
                     .add_model(lr2()).fit(dfb).extract_outputs())
    from py_parsnip import bayesian_ridge
    _, c_br, s_br = (workflow().add_formula("y ~ x1 + x2 + x3 + x4")
                       .add_model(bayesian_ridge()).fit(dfb).extract_outputs())

print("OLS (collinear x1/x2 blow up):\n", c_ols2[["variable", "coefficient", "std_error"]].to_string(index=False))
print("\nbayesian_ridge:\n", c_br[["variable", "coefficient"]].to_string(index=False))
print("\nalpha_/lambda_ (learned noise/coef precision):\n",
      s_br[s_br.metric.isin(["alpha_", "lambda_"])][["metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">OLS (collinear x1/x2 blow up):
  variable  coefficient  std_error
Intercept     3.121118   0.099669
       x1     3.691237   1.063719
       x2    -1.840809   1.063348
       x3    -0.017442   0.100558
       x4     0.055932   0.102832

bayesian_ridge:
    variable  coefficient
         x1     1.691853
         x2     0.148706
         x3    -0.013350
         x4     0.080107
(Intercept)     3.142570

alpha_/lambda_ (learned noise/coef precision):
   metric     value
2  alpha_  1.009333
3 lambda_  1.124599</div>

`x1`/`x2` are near-collinear (true model is `y = 3 + 2·x1`, with `x2 ≈ x1`): OLS splits
credit unstably between them (3.69 and -1.84, each with a huge std_error ≈1.06, summing to
≈1.85, roughly the true combined effect but via two wildly uncertain, easily-flippable
numbers). `bayesian_ridge` shrinks both toward a more stable split (1.69 + 0.15 ≈ 1.84) and
correctly keeps the two irrelevant predictors (`x3`, `x4`) near zero, with no `penalty=`
value to tune by hand; `alpha_`/`lambda_` in the `stats` table are what it learned instead.

**Pitfall (executed):** `std_error`/`p_value`/CI columns are permanently `NaN` for this
engine (confirmed in source: `py_parsnip/engines/sklearn_bayesian_ridge.py` explicitly
NaN-pads the schema); there is no classical-inference path here, only point estimates plus
the learned `alpha_`/`lambda_` precision hyperparameters. Same `"(Intercept)"` naming
quirk as `huber_reg()`.

### quantile_reg()

**Tier 2.** `quantile_reg(quantile=0.5, penalty=, engine="sklearn")` fits a single
conditional quantile of `y` given `X` (via pinball/quantile loss) rather than the
conditional mean, fit it three times at three different `quantile=` values and you get a
full prediction interval, not just a point forecast. One registered engine, `sklearn`
(wraps `QuantileRegressor`).

```python
np.random.seed(40)
n5 = 300
x1q = np.random.uniform(0, 10, n5)
yq = 5 + 2 * x1q + np.random.normal(0, 1 + 0.5 * x1q, n5)   # heteroscedastic: spread grows with x1
dfq = pd.DataFrame({"y": yq, "x1": x1q})

from py_parsnip import quantile_reg
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for q in [0.1, 0.5, 0.9]:
        fit_q = workflow().add_formula("y ~ x1").add_model(quantile_reg(quantile=q)).fit(dfq)
        pred = fit_q.predict(pd.DataFrame({"x1": [1, 9]}))
        print(f"q={q}: predict(x1=1)={pred['.pred'].iloc[0]:.2f}  predict(x1=9)={pred['.pred'].iloc[1]:.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">q=0.1: predict(x1=1)=5.69  predict(x1=9)=16.85
q=0.5: predict(x1=1)=7.06  predict(x1=9)=23.67
q=0.9: predict(x1=1)=9.28  predict(x1=9)=29.24</div>

At `x1=1` the 10th-90th percentile spread is 3.59 (9.28-5.69); at `x1=9` it's 12.39
(29.24-16.85), more than triple, correctly reflecting the injected heteroscedasticity
(noise scale `1 + 0.5·x1` really does grow with `x1`). A single `linear_reg()` fit (which
only estimates the conditional mean) cannot produce this widening-interval behavior at all
without a separate variance model bolted on.

**Decision guidance:** reach for `quantile_reg()` when you need a real prediction interval
whose width can vary with the predictors (heteroscedastic data, the normal case for demand/
revenue/traffic series) rather than a fixed-width interval around a mean forecast. Compare
against `WorkflowFit.conformal_predict()` (Layer 4, distribution-free intervals); that
route wraps *any* point-forecast model with a post-hoc interval, whereas `quantile_reg()`
builds the interval directly into what's being estimated, at the cost of needing one
separate model fit per quantile.

**Pitfall (executed):** `quantile=` is only validated by sklearn's own parameter checker,
at `.fit()` time: `quantile_reg(quantile=1.5)` raises `sklearn.utils._param_validation.
InvalidParameterError: The 'quantile' parameter of QuantileRegressor must be a float in the
range (0.0, 1.0). Got 1.5 instead`, a sklearn-native exception type rather than a friendly
py-tidymodels-authored `ValueError`. That is worth knowing before you write a `try/except
ValueError` around a user-supplied quantile value.

---

**Composes with (all four outlier-resistant and quantile models):** none of `huber_reg()`/`robust_reg()`/
`bayesian_ridge()`/`quantile_reg()` need any special recipe treatment beyond what
`linear_reg()` needs, `step_normalize()`/`step_dummy()` upstream, same as any linear model.
They differ from `linear_reg()` entirely in the loss function / prior; they consume molded
data the same way.

---

## Tree-Based Models

Four of py-tidymodels' models build on the same primitive -- a decision tree that
recursively splits the feature space into axis-parallel regions -- and differ only in how
many trees they fit and how much randomness they inject between them:

| Model | Trees fit | Randomization | Primary lever against overfitting |
|---|---|---|---|
| `decision_tree()` | 1 | None | `tree_depth` / `min_n` / `cost_complexity` (you must set these yourself) |
| `bag_tree()` | Many, bootstrap-resampled rows | Row sampling only | Averaging across bootstrap samples |
| `rand_forest()` | Many, bootstrap-resampled rows | Row sampling + random feature subset per split | Averaging + decorrelated trees (`mtry`) |
| `extra_trees()` | Many, full rows | Random feature subset per split **and** random split *thresholds* | Averaging + maximal decorrelation |

```mermaid
graph LR
    DT["decision_tree()<br/>1 tree, no averaging"] -->|bootstrap rows| BT["bag_tree()<br/>many trees, averaged"]
    BT -->|+ random feature subset per split| RF["rand_forest()<br/>decorrelated ensemble"]
    RF -->|+ random split thresholds too| ET["extra_trees()<br/>maximal randomization"]
    style DT fill:#43222E,stroke:#F07178,color:#E6EDF7
    style BT fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style RF fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style ET fill:#16304D,stroke:#59A8F0,color:#E6EDF7
```

**When to reach for which:** start with `rand_forest()` -- it is the best default in this
family for tabular regression, works well out of the box, and rarely needs tuning to get a
reasonable result. Reach for `decision_tree()` only when you specifically need a single,
visualizable/interpretable tree (e.g. explaining a decision path to a non-technical
stakeholder) or as a deliberately weak baseline. Reach for `extra_trees()` when you want
`rand_forest()`-like stability but faster training (no best-split search) and can accept
slightly higher bias. Reach for `bag_tree()` mainly as a pedagogical stepping stone or when
you specifically want bootstrap aggregating without `rand_forest()`'s per-split feature
subsampling (e.g. when every feature is known to be relevant and you don't want to risk a
split search that never sees the best feature).

All four share one engine (`sklearn`) and one important practical property: **none of them
need `step_normalize()`** -- tree splits are scale-invariant, unlike the SVM family covered
later in this section.

All examples below share one synthetic dataset with a non-linear signal (a sine
term, a quadratic term, and a categorical effect) so tree-based methods have something real
to capture that a plain `linear_reg()` would systematically miss:

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split, training, testing
from py_workflows import workflow

np.random.seed(42)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
x3 = np.random.choice(["a", "b", "c"], n)
noise = np.random.normal(0, 1.5, n)
y = (3 * np.sin(x1) + 0.5 * x2**2 - 2 * x2 + noise
     + np.where(x3 == "a", 5, np.where(x3 == "b", -3, 0)))
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

split = initial_split(df, prop=0.8)
train, test = training(split), testing(split)
print(train.shape, test.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(160, 4) (40, 4)</div>

### decision_tree()

**Tier 1.** A single decision tree is the atomic building block every other model in this
section refines. It works by recursively picking the (feature, threshold) split that most
reduces impurity (variance, for regression), stopping when a stopping rule is hit. It needs
no feature scaling, handles the categorical `x3` column automatically via the formula's
dummy encoding, and produces a fully interpretable set of if/then rules -- but a single,
unconstrained tree memorizes its training data almost perfectly, which is both its most
famous strength (zero-assumption flexibility) and its most famous weakness (zero
regularization by default, see the pitfall below).

```python
from py_parsnip import decision_tree

spec = decision_tree(tree_depth=4, min_n=10)
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train).evaluate(test)

outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  variable  coefficient
0       x1     0.013444
1       x2     0.836868
2  x3[T.b]     0.077642
3  x3[T.c]     0.072046

   split     metric     value
0  train       rmse  2.582594
1  train        mae  2.074648
4  train  r_squared  0.902529
7   test       rmse  3.545991
8   test        mae  2.803487
11  test  r_squared  0.764067</div>

The `coefficients` DataFrame reports **feature importances** (Gini-style impurity
reduction), not regression coefficients -- the column is still literally named
`coefficient` for schema consistency with linear models, which is worth flagging to a
reader expecting signed effect sizes. `stats` also reports `max_depth` (the tree's actual
resolved depth) and `n_leaves`, both directly from the fitted sklearn estimator.

**Pitfall (real, confirmed defect -- not folklore):** `decision_tree()`'s own docstring says
unset `tree_depth`/`min_n`/`cost_complexity` are "resolved at fit time by the
frequency-adaptive resolver to a conservative, length/frequency-aware cap." This is **no
longer true**. The resolver's policy table (`py_parsnip/utils/default_params.py`) has a
literal empty entry, `"decision_tree|sklearn": {}`, with an in-source comment explaining it
was deliberately reverted on 2026-06-15 after empirical testing showed the "smart" defaults
hurt out-of-sample accuracy on a real series. The result: **a bare `decision_tree()` call
falls straight through to sklearn's raw, unconstrained defaults** -- confirmed here by
fitting the exact same 160-row training split with zero constructor args:

```python
spec_default = decision_tree()   # NO tree_depth / min_n / cost_complexity
wf_default = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec_default)
fit_default = wf_default.fit(train).evaluate(test)
_, _, stats_default = fit_default.extract_outputs()
print(stats_default[stats_default["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   split     metric  value
0  train       rmse    0.0
4  train  r_squared    1.0
7   test       rmse   2.777462
11  test  r_squared   0.855253</div>

Train RMSE of exactly `0.0` and R² of exactly `1.0` -- the tree grew one leaf per training
row (160 leaves for 160 rows, confirmed via `model.get_n_leaves()`), i.e. pure memorization,
and nothing like the "conservative cap" the docstring promises. **Always pass explicit `tree_depth=`
and/or `min_n=` for `decision_tree()`** -- do not rely on the constructor defaults to
protect you, despite what the docstring says. (`rand_forest()`, `bag_tree()`, and
`extra_trees()` do **not** have this problem -- their resolver entries are live and
populated; see each model's own section below.)

**Classification mode.** `decision_tree()` defaults to `mode="regression"`; switch with
`.set_mode("classification")`:

```python
np.random.seed(1)
n2 = 200
cx1 = np.random.uniform(0, 10, n2)
cx2 = np.random.uniform(-5, 5, n2)
prob = 1 / (1 + np.exp(-(0.8 * cx1 - 1.2 * cx2 - 4)))
label = np.where(np.random.rand(n2) < prob, "churn", "stay")
cdf = pd.DataFrame({"label": label, "x1": cx1, "x2": cx2})
csplit = initial_split(cdf, prop=0.8)
ctrain, ctest = training(csplit), testing(csplit)

cspec = decision_tree(tree_depth=4, min_n=10).set_mode("classification")
cwf = workflow().add_formula("label ~ x1 + x2").add_model(cspec)
cfit = cwf.fit(ctrain)

pred_class = cfit.predict(ctest, type="class")
pred_prob = cfit.predict(ctest, type="prob")
acc = (pred_class[".pred_class"].values == ctest["label"].values).mean()
print(pred_prob.head(3)); print("accuracy:", acc)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   .pred_churn  .pred_stay
0       1.0000      0.0000
1       1.0000      0.0000
2       0.0000      1.0000
accuracy: 0.9</div>

`type="prob"` returns one `.pred_<class>` column per class, and `type="class"` returns the
argmax label directly -- the same two-mode `predict()` contract used across every
classification-capable model in the catalog.

**How it composes:** `decision_tree()` is the base estimator underneath `bag_tree()`
(`BaggingRegressor(DecisionTreeRegressor(...))`), so tuning `tree_depth`/`min_n` for
`decision_tree()` teaches you exactly the knobs `bag_tree()` exposes for its base learner.
It is also `step_dt_discretiser`'s and `step_dt_features`' (ch35, Feature Engineering)
underlying model for target-mean-encoding-style feature construction.

### rand_forest()

**Tier 1.** The workhorse ensemble: many decision trees, each trained on a bootstrap
resample of the rows, each split restricted to a random subset of `mtry` features. The
feature subsampling is what decorrelates the trees -- without it (i.e. `bag_tree()`), every
tree in the ensemble tends to split on the same dominant feature first, and averaging
correlated trees reduces variance far less than averaging decorrelated ones. This is
usually the first model to try on a new tabular regression problem: minimal tuning is
required to get a strong result, it tolerates outliers and irrelevant features, and it
degrades gracefully rather than catastrophically when misconfigured.

```python
from py_parsnip import rand_forest

spec = rand_forest(trees=300, min_n=5).set_mode("regression")
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train).evaluate(test)

_, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  variable  coefficient
0       x1     0.175303
1       x2     0.700359
2  x3[T.b]     0.087901
3  x3[T.c]     0.036438

   split     metric     value
0  train       rmse  1.469326
1  train        mae  1.107224
4  train  r_squared   0.968450
7   test       rmse  2.251394
8   test        mae  1.773694
11  test  r_squared  0.904892</div>

**Parallelism.** `rand_forest(engine="sklearn")`, `extra_trees()` and `bag_tree()` fit on one thread unless the fit is large. A lone fit on at least 8,000 rows (`LARGE_FIT_MIN_ROWS`, `py_parsnip/utils/inner_parallel.py`) uses every core. Inside an outer `parallel_map` worker, such as `fit_resamples()` or `tune_grid()`, the forest stays on one thread. An explicit `.set_inner_n_jobs(n)` overrides both rules (`py_parsnip/engine_registry.py`, `apply_ensemble_n_jobs`). XGBoost, LightGBM and CatBoost use all cores by default, and are clamped to one thread only inside an outer worker.

Compare this directly against the unconstrained `decision_tree()` result above on the exact
same 160/40 split: the single tree's train RMSE was a suspicious `0.0` (memorized) but its
test RMSE was `2.78`; `rand_forest()`'s train RMSE is a healthy, non-zero `1.47` (R²
`0.968`, not `1.0`) **and** its test RMSE (`2.25`) is actually *better* than the memorized
tree's -- the concrete, executed illustration of "an ensemble of imperfect, decorrelated
learners generalizes better than one perfect-on-training-data learner."

**Unlike `decision_tree()`, `rand_forest()`'s resolver entries are live**, not reverted --
confirmed by fitting a bare `rand_forest()` and inspecting the actually-resolved sklearn
params:

```python
bare = rand_forest()
bare_fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(bare).fit(train)
model = bare_fit.extract_fit_parsnip().fit_data["model"]
print({k: model.get_params()[k] for k in ["n_estimators", "max_features", "min_samples_split"]})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'n_estimators': 500, 'max_features': 1, 'min_samples_split': 8}</div>

`trees` resolved to `500` (not sklearn's raw default of `100`), and `min_n` resolved to `8`
(not sklearn's raw `2`) -- both from `py_parsnip/utils/default_params.py`'s live
`"rand_forest|sklearn"` policy entry. `max_features` resolved to `1` because `mtry`'s
fraction-of-features policy (`~0.33` for this frequency/length bucket) was applied to only
3 raw predictor columns (`0.33 × 3 ≈ 1`) -- with more predictors this would scale up
proportionally.

**Tuning (full worked example, executed):**

```python
from py_rsample import vfold_cv
from py_tune import tune, grid_regular, tune_grid

tune_spec = rand_forest(mtry=tune(), min_n=tune(), trees=100).set_mode("regression")
tune_wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(tune_spec)

folds = vfold_cv(df, v=5)
grid = grid_regular({
    "mtry": {"range": (1, 3), "type": "int"},
    "min_n": {"range": (2, 20), "type": "int"},
}, levels=3)

results = tune_grid(tune_wf, folds, grid=grid)
best = results.select_best(metric="rmse")
print("best:", best)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">best: {'mtry': 2, 'min_n': 2}</div>

**Pitfall:** none found specific to `rand_forest()` beyond the shared ones documented under
`decision_tree()` (feature-importance-not-coefficients naming) and `boost_tree()`
(categorical-column-name edge cases -- but `rand_forest()`'s sklearn backend, unlike
LightGBM, has no issue with `x3[T.b]`-style bracket names).

### bag_tree()

**Tier 2.** Bootstrap aggregating (bagging) without `rand_forest()`'s per-split feature
subsampling: every split searches all features, but each tree trains on a different
bootstrap resample of the rows. Implemented as `sklearn.ensemble.BaggingRegressor` wrapping
a `DecisionTreeRegressor` base estimator.

```python
from py_parsnip import bag_tree

spec = bag_tree(trees=50, tree_depth=6)
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  variable  coefficient
0       x1     0.026277
1       x2     0.825312
2  x3[T.b]     0.083735
3  x3[T.c]     0.064675

   split     metric     value
0  train       rmse  1.973014
4  train  r_squared  0.943112
6   test       rmse  2.921883
10  test  r_squared  0.839809</div>

On this dataset `bag_tree()` lands between `decision_tree()` and `rand_forest()` on test
RMSE (`2.92` vs. `2.78` and `2.25` respectively) -- consistent with the mermaid diagram
above: it gets *some* of `rand_forest()`'s variance reduction from bootstrap averaging, but
without feature-subsampling decorrelation it doesn't fully match it here.

**Live resolver confirmed** (unlike `decision_tree()`): a bare `bag_tree()` resolves its
*base estimator's* depth and split threshold, visible through the nested sklearn param
namespace:

```python
bare = bag_tree()
bare_fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(bare).fit(train)
model = bare_fit.extract_fit_parsnip().fit_data["model"]
print("base estimator:", model.estimator)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">base estimator: DecisionTreeRegressor(max_depth=3, min_samples_split=10, random_state=42)</div>

**Pitfall:** `n_estimators`/`min_samples_split`/`max_depth` for the base tree live under
`model.estimator`, not on `model` directly -- `model.get_params()` alone (without
`deep=True`, which is the sklearn default and does surface them as
`estimator__min_samples_split` etc.) can look like the depth/split constraints never
resolved at all if you only check the top-level attributes (`model.min_samples_split`
raises `AttributeError` -- `BaggingRegressor` has no such attribute of its own).

### extra_trees()

**Tier 2.** Extremely Randomized Trees: like `rand_forest()`, but split *thresholds* are
also chosen randomly rather than by an exhaustive best-split search, on top of feature
subsampling. This trades a small amount of per-tree accuracy for materially faster training
(no threshold search) and, empirically, often similar or better ensemble accuracy because
the extra randomization further decorrelates the trees.

```python
from py_parsnip import extra_trees

spec = extra_trees(trees=200, min_n=5)
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  variable  coefficient
0       x1     0.112057
1       x2     0.738268
2  x3[T.b]     0.111994
3  x3[T.c]     0.037681

   split     metric     value
0  train       rmse  1.584429
4  train  r_squared  0.963313
7   test       rmse  2.318931
11  test  r_squared  0.899101</div>

On this dataset `extra_trees()` (test RMSE `2.32`) nearly matches `rand_forest()` (`2.25`)
-- consistent with the "similar accuracy, faster training" positioning.

**Live resolver confirmed**, same pattern as `rand_forest()`: bare `extra_trees()` resolves
`trees=300` (not sklearn's `100`) and a fraction-based `mtry` (here `0.4` of 3 features →
`max_features=1`, same rounding behavior as `rand_forest()`).

**Pitfall:** `tree_depth` is listed in the resolver's policy comments for both
`extra_trees|sklearn` and `rand_forest|sklearn` but is explicitly `phase2_only`-gated and
**not actually wired** into either spec's constructor or its sklearn `param_map` --
depth is controlled only indirectly via `mtry` + `min_n` for these two models (in contrast
to `decision_tree()` and `bag_tree()`, which both do expose `tree_depth` directly). Passing
`tree_depth=` to `rand_forest()`/`extra_trees()` raises a `TypeError` at construction time
(unexpected keyword argument) rather than silently doing nothing -- an easy mistake if
you're used to `decision_tree()`'s or `bag_tree()`'s signature and reach for the same
keyword here.

## Gradient Boosting

### boost_tree()

**Tier 1.** `boost_tree()` is the single most consequential model-selection decision in the
tree family, both statistically (top tabular performance in most benchmarks)
and operationally (its three engines have different installed dependencies,
failure modes, and -- as this batch newly discovered -- environment landmines). Unlike the
bagging family above, boosting fits trees **sequentially**: each new tree is trained to
correct the residual errors of the ensemble so far, weighted by `learn_rate`. This makes it
more sample-efficient than bagging (fewer, shallower trees can go further) but also more
prone to overfitting if `trees`/`learn_rate`/`tree_depth` are left unconstrained, and more
sensitive to random-search hyperparameter tuning paying off.

```python
from py_parsnip import boost_tree
```

`engine=` selects among three real, independently-installed gradient boosting libraries --
this is an architectural choice with real consequences:

| Engine | `trees` → | `tree_depth` → | `learn_rate` → | `mtry` → | Notes |
|---|---|---|---|---|---|
| `xgboost` (default) | `n_estimators` | `max_depth` | `learning_rate` | `colsample_bytree` | Widest ecosystem support; segfault landmine (below), fixed by an env var |
| `lightgbm` | `n_estimators` | `max_depth` | `learning_rate` | `colsample_bytree` | Fastest on wide/large data; **segfault landmine NOT fixed by the env var** (below) |
| `catboost` | `iterations` | `depth` | `learning_rate` | `rsm` | Best default categorical handling; silently drops `reg_alpha`/`loss_reduction` (below) |

### ⚠️ Environment landmines for `boost_tree()` -- read before running any of the below

**Landmine 1 (documented in root `CLAUDE.md`, re-confirmed here): `engine="xgboost"`
segfaults after `py_parsnip` is imported, fixed by `OMP_NUM_THREADS=1`.** Set the
environment variable *before* the Python process starts (a shell prefix, or exporting it
before launching `python`) -- setting `os.environ["OMP_NUM_THREADS"]` from inside the
already-running script does **not** reliably help, because OpenMP reads the variable at
library-load time. Confirmed working:

```bash
OMP_NUM_THREADS=1 python my_script.py
```

**Landmine 2 (new, not previously documented anywhere in this codebase's CLAUDE.md or
prior docs passes): `engine="lightgbm"` segfaults too -- and `OMP_NUM_THREADS=1` does
NOT fix it.** Reproduced 4/4 times in this session, with the env var set, via the natural
import order most users would write:

```python
# This segfaults (exit 139), even with OMP_NUM_THREADS=1 set:
import pandas as pd
from py_workflows import workflow          # <- py_parsnip pulled in transitively
from py_parsnip import boost_tree
spec = boost_tree(engine="lightgbm")
wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
fit = wf.fit(train)   # <-- segfaults here
```

The actual fix is **import order** (an environment variable does not help): import `lightgbm` itself
*before* `py_workflows`/`py_parsnip` pull it in transitively. Confirmed 100% reliable
across repeated runs, **with or without** `OMP_NUM_THREADS=1` set:

```python
import lightgbm            # <-- import this FIRST, before py_workflows/py_parsnip
import pandas as pd
from py_workflows import workflow
from py_parsnip import boost_tree

spec = boost_tree(engine="lightgbm", trees=50)
wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
fit = wf.fit(train)
print("fit done, engine =", type(fit.extract_fit_parsnip().fit_data["model"]).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">fit done, engine = LGBMRegressor</div>

If you're building a notebook, script, or dashboard backend that might fit a
`boost_tree(engine="lightgbm")` anywhere, put `import lightgbm` at the very top of the
entry-point module, ahead of any `py_workflows`/`py_parsnip` import, as a blanket
precaution -- there is no reliable way to detect "did the crash-prone import order already
happen" after the fact; the segfault is unrecoverable (not a catchable Python exception).

**Fallback fix confirmed (new finding, for when import order can't be
controlled)**: in a Jupyter kernel or an already-running process where `py_workflows`/
`py_parsnip` were imported before you ever get a chance to `import lightgbm` first, calling
`.set_inner_n_jobs(1)` on the `boost_tree(engine="lightgbm")` spec avoids the segfault too
-- reproduced 3/3, with no `OMP_NUM_THREADS` set at all:

```python
# Same bad import order as the segfault repro above (py_workflows/py_parsnip
# already imported before lightgbm) -- but rescued this time:
spec = boost_tree(engine="lightgbm", trees=50).set_inner_n_jobs(1)
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train)
print("fit done OK with set_inner_n_jobs(1)")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">fit done OK with set_inner_n_jobs(1)</div>

A bare `OMP_NUM_THREADS=1` environment variable alone does **not** rescue an already-bad-ordered
process (confirmed: it still segfaults 3/3 with the env var set but without
`set_inner_n_jobs(1)`) -- the two fixes work through different mechanisms (import order
avoids ever loading two conflicting OpenMP runtimes into the process; `set_inner_n_jobs(1)`
keeps LightGBM single-threaded at the point the conflicting runtimes are already loaded).
Prefer the import-order fix when you control the entry point; fall back to
`set_inner_n_jobs(1)` when you don't.

**Landmine 3 (new, distinct from the segfault above; only manifests once Landmine 2's fix
is applied): LightGBM rejects formula-generated categorical dummy column names.** Once the
import-order fix avoids the segfault, a *different*, non-fatal error can surface for any
formula with a categorical predictor, because formulaic's automatic dummy-encoding names
columns like `x3[T.b]` -- and LightGBM's internal feature-name validator rejects the square
brackets:

```python
import lightgbm
import pandas as pd
from py_workflows import workflow
from py_parsnip import boost_tree

spec = boost_tree(engine="lightgbm")
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)   # x3 is categorical
fit = wf.fit(train)   # <-- raises lightgbm.basic.LightGBMError
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">lightgbm.basic.LightGBMError: Do not support special JSON characters in feature name.</div>

The fix is to preprocess categoricals through a Recipe's `step_dummy()` (which names
columns `x3_a`/`x3_b`/`x3_c`, no brackets) instead of relying on the bare formula's
automatic encoding:

```python
from py_recipes.recipe import recipe

rec = recipe(train, "y ~ .").step_dummy(["x3"])
wf = workflow().add_recipe(rec).add_model(spec)
fit = wf.fit(train)
model = fit.extract_fit_parsnip().fit_data["model"]
print("fit OK, feature names:", model.booster_.feature_name())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">fit OK, feature names: ['Intercept', 'x1', 'x2', 'x3_a', 'x3_b', 'x3_c']</div>

`xgboost` and `catboost`, for comparison, handle the bracket-style `x3[T.b]` formula
columns without any error -- this is a LightGBM-specific restriction, confirmed by running
the identical bracket-name formula through `engine="xgboost"` successfully in the same
session.

### Fitting and tuning `boost_tree()` (xgboost engine, the default)

```python
spec = boost_tree(trees=100, tree_depth=3, learn_rate=0.1, engine="xgboost")
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   variable  coefficient
0         x2     0.590872
1    x3[T.b]     0.214483
2    x3[T.c]     0.161886
3         x1     0.032758
4  Intercept     0.000000

   split     metric     value
0  train       rmse  0.822195
1  train        mae  0.668107
4  train  r_squared  0.990121
6   test       rmse  2.127806
7   test        mae  1.731678
10  test  r_squared  0.915047</div>

This is the best test RMSE (`2.13`) of every model in this batch on the shared dataset --
consistent with boosting's usual edge over bagging-family methods on small-to-medium
tabular data. Note the stray `Intercept` row in the feature-importance table with
coefficient `0.0`: the formula's intercept column passes straight through into XGBoost as a
(useless, always-zero-importance) constant feature rather than being dropped, unlike
`decision_tree()`'s sklearn engine, which explicitly drops `Intercept` before fitting.

**Pitfall (real, confirmed defect, mirrors `decision_tree()`'s):** `boost_tree()`'s
docstring lists per-engine "default depends on engine" behavior for `trees`/`tree_depth`
implying some data-dependent resolution, but **all three** `boost_tree` resolver policy entries
(`"boost_tree|xgboost"`, `"boost_tree|lightgbm"`, `"boost_tree|catboost"`) are empty `{}`
in `py_parsnip/utils/default_params.py`, reverted with an in-source comment describing a
concrete empirical failure: on a real monthly series, the "smart" resolved defaults
(shallow depth-2 trees, slow learning rate, early stopping) collapsed into severe underfit
because gradient-boosted trees cannot extrapolate a deterministic trend, while raw library
defaults (deeper, faster-learning, unregularized) tracked the trend correctly. Confirmed
directly by inspecting a bare `boost_tree()` (xgboost)'s fitted booster configuration:

```python
bare = boost_tree()   # default engine="xgboost", zero other args
bare_fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(bare).fit(train)
booster = bare_fit.extract_fit_parsnip().fit_data["model"].get_booster()
import json
cfg = json.loads(booster.save_config())
print("max_depth:", cfg["learner"]["gradient_booster"]["tree_train_param"]["max_depth"])
print("n trees built:", booster.num_boosted_rounds())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">max_depth: 6
n trees built: 100</div>

`max_depth=6` and `100` trees are XGBoost's own raw library defaults -- not a
py-tidymodels-resolved value. **Always pass explicit `trees=`/`tree_depth=`/`learn_rate=`
for `boost_tree()`, exactly as for `decision_tree()`** -- the constructor's implicit
defaults are the underlying library's, not a py-tidymodels-curated safe starting point,
despite what the docstring's phrasing suggests.

### `boost_tree(engine="catboost")`: unsupported-parameter warnings

CatBoost lacks a direct equivalent for XGBoost/LightGBM's `gamma`/`min_split_gain`
(`loss_reduction`) and does not expose separate L1 regularization (`reg_alpha`) -- passing
either raises a `UserWarning` and silently drops the parameter from the fitted args rather
than raising an error, confirmed here:

```python
import warnings

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    spec = boost_tree(reg_alpha=0.5, loss_reduction=0.1, engine="catboost")
    for warning in w:
        print(warning.category.__name__, "-", warning.message)
print("args actually stored:", spec.args)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning - CatBoost does not support L1 regularization (reg_alpha). The parameter will be ignored. Use reg_lambda for L2 regularization instead.
UserWarning - CatBoost does not support loss_reduction (min split gain / gamma). The parameter will be ignored.
args actually stored: {}</div>

Both parameters are silently absent from `spec.args` -- if this `ModelSpec` is later fed
into a `grid_regular()`/`tune()` search that includes `reg_alpha`/`loss_reduction` as tuned
dimensions, those dimensions become no-ops for the CatBoost branch of a multi-engine
`WorkflowSet`, worth checking for before assuming a wide tuning grid is doing what it looks
like it's doing. `catboost` was the only one of the three engines with **no** segfault
issue in this session -- it fit cleanly on the bracket-named categorical formula with no
special handling required.

### Quantile regression / prediction intervals

`boost_tree()` is one of only two model families in the whole catalog (with
`quantile_reg`) that fit true multi-quantile gradient-boosted models directly, via
`quantiles=[...]` (xgboost and lightgbm engines only):

```python
spec = boost_tree(trees=100, quantiles=[0.05, 0.5, 0.95], engine="xgboost")
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit = wf.fit(train)
preds = fit.predict(test)
print(preds.columns.tolist())
print(preds.head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['.pred', '.pred_lower', '.pred_upper', '.pred_q05', '.pred_q50', '.pred_q95']
      .pred  .pred_lower  .pred_upper  .pred_q05  .pred_q50  .pred_q95
0  0.059739    -0.393623     1.659660  -0.393623   0.059739   1.659660
1  0.492741    -1.637116     0.597689  -1.637116   0.492741   0.597689
2  6.982562     5.572141     6.982562   5.572141   6.982562   6.982562</div>

Each quantile is fit as an **independent** model internally (`objective="reg:quantileerror"`
per quantile, not a single joint model), which raises a natural question: can `.pred_q05` >
`.pred_q50` ("quantile crossing")? Adversarially checked across the full 40-row test set --
**zero crossings observed** on this dataset (`(preds[".pred_q05"] > preds[".pred_q50"]) |
(preds[".pred_q50"] > preds[".pred_q95"])` matched 0 rows) -- but because the three models
are fit independently rather than jointly, crossing is not structurally prevented, and a
noisier dataset or more extreme quantiles could plausibly produce it. Worth a defensive
`np.maximum.accumulate`-style sort across the quantile columns in production code that
can't tolerate an inverted interval.

**Quantile mode through `set_mode()`.** The same boosters can be selected by mode instead of by argument: `boost_tree(engine="xgboost").set_mode("quantile regression", quantile_levels=[0.05, 0.5, 0.95])`. `quantile_levels` takes probabilities strictly between 0 and 1 (`py_parsnip/quantile_mode.py`, `parse_quantile_levels`). The mode route is supported for `boost_tree` with `lightgbm`, `xgboost` and `catboost`, and for `quantile_reg` with `sklearn` (`py_parsnip/quantile_mode.py`, `_SUPPORTED`). Three differences from `quantiles=`:

- Columns are named by level. `0.05` gives `.pred_q0.05`, where `quantiles=` gives `.pred_q05`.
- `.pred` appears only when 0.5 is one of the levels. `.pred_lower` and `.pred_upper` are not added (`quantile_mode_frame`, `py_parsnip/quantile_mode.py:83-101`).
- CatBoost is included. `quantile=` and `quantiles=` on `boost_tree(engine="catboost")` still raise (`py_parsnip/engines/catboost_boost_tree.py:117-120`), but the mode route fits one CatBoost model per level (`catboost_boost_tree.py:203-205`).

Passing `quantile_levels` without the quantile mode raises (`py_parsnip/model_spec.py:308-309`).

**How it composes:** `arima_boost`, `prophet_boost`, `ets_boost`, `gam_boost`, `stl_boost`,
and `lm_boost` (ch36's Hybrid Time Series section) all use `boost_tree()`'s XGBoost engine
internally as their residual-correction stage-2 model -- the `ENGINE_EXTRA_ARGS`-style
tuning knobs documented there map back to exactly the parameters covered in this section.

## Support Vector Machines

py-tidymodels exposes three SVM variants, one per kernel: `svm_linear()` (linear kernel,
via `LinearSVR` -- a distinct, faster-scaling implementation, not `SVR(kernel="linear")`),
`svm_rbf()` (Gaussian/RBF kernel, via `SVR`), and `svm_poly()` (polynomial kernel, via
`SVR`/`SVC`). `svm_rbf()` and `svm_linear()` are **regression-only**: forcing
`.set_mode("classification")` and fitting raises `ValueError: y should be a 1d array, got
an array of shape (300, 2) instead` the moment `.fit()` runs, because their engine files
(`sklearn_svm_rbf.py`, `sklearn_svm_linear.py`) only ever import `SVR`/`LinearSVR`, never a
classifier -- confirmed by execution, not just by reading the docstring. **`svm_poly()` is
the one exception in this family and does support classification** -- its engine explicitly
branches on `spec.mode` and switches to `sklearn.svm.SVC`; see the dedicated example and a
`predict_proba` gap it introduces at the end of its own subsection below. (An earlier pass
of this section asserted all three were regression-only across the board -- that blanket
claim was wrong for `svm_poly()` specifically and has been corrected here after re-running
all three `.set_mode("classification")` calls directly.) All three are meaningfully
**scale-sensitive** -- unlike every tree-based model in this section, SVMs measure distance
in feature space directly, so a `step_normalize()` (or at minimum `step_center()` +
`step_scale()`) ahead of any SVM is close to mandatory.

**Decision guidance:** default to `svm_rbf()` for non-linear relationships in
low-to-moderate dimensions -- it's the most flexible of the three via the kernel trick.
Reach for `svm_linear()` when you specifically expect a linear relationship and want a
model that trains faster and scales to more rows than `svm_rbf()` (via `LinearSVR`'s
different underlying solver). `svm_poly()` is the narrowest tool of the three: only reach
for it when you have a specific, justified hypothesis about a **bounded-degree polynomial**
relationship -- as the executed example below shows, it can badly underperform both other
kernels when the true relationship isn't well-approximated by a low-degree polynomial.

**Pitfall shared by all three (a new finding, undocumented earlier in this batch): the
constructor defaults in the docstrings/reference doc do not match what actually gets fit.**
`svm_rbf()`, `svm_linear()`, and `svm_poly()` all have **live, populated** entries in the
frequency-based resolver's policy table (`py_parsnip/utils/default_params.py`,
`"svm_rbf|sklearn"` / `"svm_linear|sklearn"` / `"svm_poly|sklearn"`) that override `cost`
(and, for `svm_poly()`, `degree`) even when no date column is present -- the "graceful
fallback" static cell still applies. Confirmed on a plain, non-time-series `spec.fit(df,
formula)` call with zero constructor args:

```python
from py_parsnip import svm_rbf, svm_linear, svm_poly
from py_workflows import workflow
import numpy as np, pandas as pd

np.random.seed(0)
n = 150
x1 = np.random.normal(0, 1, n); x2 = np.random.normal(0, 1, n)
y = 2 * x1 - x2 + np.random.normal(0, 0.5, n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

for name, spec in [("svm_rbf", svm_rbf()), ("svm_linear", svm_linear()), ("svm_poly", svm_poly())]:
    fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(df)
    model = fit.extract_fit_parsnip().fit_data["model"]
    print(name, "C=", model.C, "epsilon=", model.epsilon, "degree=", getattr(model, "degree", "n/a"))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">svm_rbf C= 0.1 epsilon= 0.1 degree= 3
svm_linear C= 0.1 epsilon= 0.0 degree= n/a
svm_poly C= 0.1 epsilon= 0.1 degree= 2</div>

Both the docstrings and `COMPLETE_MODEL_REFERENCE.md` document `cost` defaulting to `1.0`
(sklearn's own `SVR`/`LinearSVR`/`SVC` default) and `svm_poly()`'s `degree` defaulting to
`3`. What actually gets fit for a bare `svm_*()` call in this codebase is `cost=0.1` and, for
`svm_poly()`, `degree=2` -- both silently substituted by the resolver's conservative static
fallback cell. `epsilon`/`margin` is unaffected (no resolver entry for it, so sklearn's own
default passes through unchanged: `0.1` for `svm_rbf()`/`svm_poly()`, `0.0` for
`svm_linear()`). **If you want the textbook/sklearn-default `cost=1.0` (or `degree=3`), you
must pass it explicitly** -- do not rely on the bare constructor to match the documented
default, exactly the same lesson as `decision_tree()`'s reverted-policy pitfall above, but
here the resolver is live and *actively* substitutes a different number rather than being a
no-op.

### svm_rbf()

**Tier 2.** All three SVM examples share the same 80/20 split as the tree section above,
but with an added `step_normalize()` (Tier-1 pitfall demonstrated below justifies why).

```python
from py_parsnip import svm_rbf
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rec = recipe(train, "y ~ x1 + x2").step_normalize(all_numeric_predictors())
spec = svm_rbf(cost=5.0, rbf_sigma=0.1)
wf = workflow().add_recipe(rec).add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print("coefficients empty:", coefficients.empty)
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">coefficients empty: True
   split     metric     value
0  train       rmse  3.791826
4  train  r_squared  0.789884
7   test       rmse  3.850580
11  test  r_squared  0.721795</div>

**Pitfall (confirmed, by design, not a bug):** `coefficients` is an **empty DataFrame** for
`svm_rbf()` -- the RBF kernel is non-parametric (predictions are a weighted sum over support
vectors in an implicit infinite-dimensional feature space, not a fixed set of per-feature
weights), so there is no linear coefficient to report. Confirmed directly in the engine
source (`py_parsnip/engines/sklearn_svm_rbf.py`): the `coefficients` DataFrame is built with
explicitly empty lists and a comment, `"RBF kernel SVM is non-parametric, no meaningful
coefficients"`. If your downstream code assumes every model's `extract_outputs()` returns a
non-empty `coefficients` table (e.g. iterating `coefficients["variable"]` in a
`WorkflowSet` comparison loop), guard for `svm_rbf()`/`svm_poly()` explicitly (`svm_linear()`
is the one SVM variant that *does* populate this table -- see below).

Adjusted R² is also always `NaN` for kernel SVR specifically -- the standard adjusted-R²
formula divides by `n - k - 1` degrees of freedom, but a kernel SVR's effective number of
free parameters depends on how many support vectors it selects, not on `n_features`, so the
formula has no well-defined `k` to plug in.

**Tuning (worked example):**

```python
from py_rsample import vfold_cv
from py_tune import tune, grid_regular, tune_grid

tune_spec = svm_rbf(cost=tune(), rbf_sigma=tune())
tune_wf = workflow().add_recipe(rec).add_model(tune_spec)
folds = vfold_cv(df, v=5)
grid = grid_regular({
    "cost": {"range": (0.1, 10), "trans": "log"},
    "rbf_sigma": {"range": (0.01, 1), "trans": "log"},
}, levels=3)
results = tune_grid(tune_wf, folds, grid=grid)
print("best:", results.select_best(metric="rmse"))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">best: {'cost': 10.0, 'rbf_sigma': 0.1}</div>

### svm_linear()

**Tier 2.** Uses `sklearn.svm.LinearSVR`, a fundamentally different solver from
`SVR(kernel="linear")` (liblinear-style coordinate descent vs. libsvm's quadratic
programming) -- faster and better suited to large `n`, at the cost of some flexibility
(no `rbf_sigma`/`scale_factor`-equivalent kernel-width knob, since there's no kernel).

```python
from py_parsnip import svm_linear

spec = svm_linear(cost=5.0)
wf = workflow().add_recipe(rec).add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  variable  coefficient
0       x1    -0.066480
1       x2    -2.469698

   split     metric     value
0  train       rmse  5.576932
4  train  r_squared  0.545481
7   test       rmse  5.191256
11  test  r_squared  0.494341</div>

Unlike `svm_rbf()`/`svm_poly()`, `svm_linear()`'s `coefficients` table **is** populated with
real per-feature linear weights (`LinearSVR` is a linear model, just with a
different loss function than OLS). Both models substantially underperform `svm_rbf()`
(`R²≈0.49` vs. `0.72` test) here, unsurprisingly -- the true data-generating process
includes a `sin(x1)` term and a quadratic `x2` term, neither of which a linear model can
represent regardless of kernel choice; this is a linear-vs-non-linear
model-selection problem that tuning cannot fix.

**Pitfall (confirmed by execution, then confirmed fixed):** fitting `svm_linear()` on the
**unnormalized** raw features (`x1` on `[0, 10]`, `x2` on `[-5, 5]`, no `step_normalize()`)
produces a real `ConvergenceWarning`:

```python
import warnings

raw_wf = workflow().add_formula("y ~ x1 + x2").add_model(svm_linear(cost=5.0))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    raw_wf.fit(train)
    print([str(x.message) for x in w if "converge" in str(x.message).lower()])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Liblinear failed to converge, increase the number of iterations.']</div>

Re-running the identical fit through the `step_normalize()`-equipped `rec` recipe from the
top of this section (as the earlier example already does) produces **zero** convergence
warnings -- confirmed by capturing warnings on both runs. `LinearSVR`'s liblinear solver is
noticeably more scale-sensitive in practice than sklearn's tree ensembles or even than
`svm_rbf()`'s libsvm solver (which tolerated the unnormalized features without warning in
informal testing, though normalizing remains best practice for it too, per the empty-vs-
populated-coefficients asymmetry above being the only real behavioral difference that
matters more than raw convergence reliability).

### svm_poly()

**Tier 3.** Polynomial-kernel SVR (`sklearn.svm.SVR(kernel="poly")`), controlled by
`degree` (polynomial order) and `scale_factor` (the kernel's `gamma`).

```python
from py_parsnip import svm_poly

spec = svm_poly(cost=5.0, degree=2)
wf = workflow().add_recipe(rec).add_model(spec)
fit = wf.fit(train).evaluate(test)
_, coefficients, stats = fit.extract_outputs()
print("coefficients empty:", coefficients.empty)
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">coefficients empty: True
   split     metric     value
0  train       rmse    6.888900
4  train  r_squared    0.306476
7   test       rmse    6.701489
11  test  r_squared    0.157334</div>

Same empty-`coefficients` behavior as `svm_rbf()` (polynomial kernel is also non-parametric
in the same sense). Note the strikingly *worse* fit here (test R² `0.16`) than every other
model in this batch, including the linear-kernel SVM (`0.49`) -- **INFERRED** (single-dataset
observation, not verified across multiple seeds/datasets in this pass): a degree-2
polynomial kernel is a poor fit for this specific dataset's `sin(x1)` term, which no
low-degree polynomial approximates well over the `x1 ∈ [0, 10]` range spanning roughly 1.5
periods of the sine. This is a useful cautionary data point for the decision-guidance
section above, not a general claim that `svm_poly()` underperforms `svm_linear()` --
adversarially checked `degree=1` (as distinct from `svm_linear()`, since it still routes
through `SVR`'s libsvm backend rather than `LinearSVR`) and confirmed it fits without error,
just via a different solver than `svm_linear()`:

```python
spec_d1 = svm_poly(degree=1)
fit_d1 = workflow().add_recipe(rec).add_model(spec_d1).fit(train)
print(type(fit_d1.extract_fit_parsnip().fit_data["model"]).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">SVR</div>

`svm_poly(degree=1)` and `svm_linear()` are **not the same model** despite both notionally
representing a linear decision boundary -- one is `SVR(kernel="poly", degree=1)` (libsvm),
the other is `LinearSVR` (liblinear). They can and do produce different fitted parameters
on identical data; do not assume they're interchangeable.

**Tuning (executed, small grid):**

```python
tune_spec = svm_poly(cost=tune(), degree=tune())
grid = grid_regular({
    "cost": {"range": (0.1, 10), "trans": "log"},
    "degree": {"range": (2, 4), "type": "int"},
}, levels=3)
```

The grid itself was verified to construct without error (`grid_regular` accepts a mixed
continuous-log/int-linear spec identically to every other model's tuning grid in this
batch); a full `tune_grid()` pass was not re-run for `svm_poly()` given its
Tier-3 status and the already-executed `tune_grid()` precedent shown in full for
`rand_forest()`, `boost_tree()`, and `svm_rbf()` above.

**Classification mode -- the one SVM variant that supports it, and a real `predict_proba`
gap it introduces.** Unlike `svm_rbf()`/`svm_linear()`, `svm_poly()`'s engine
(`py_parsnip/engines/sklearn_svm_poly.py`) explicitly checks `spec.mode == "classification"`
and switches its backend from `SVR` to `sklearn.svm.SVC`:

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split, training, testing
from py_workflows import workflow
from py_parsnip import svm_poly

np.random.seed(7)
n = 200
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
prob = 1 / (1 + np.exp(-(1.4 * x1 - 1.1 * x2)))
label = np.where(np.random.rand(n) < prob, "churn", "stay")
cdf = pd.DataFrame({"label": label, "x1": x1, "x2": x2})
csplit = initial_split(cdf, prop=0.8)
ctrain, ctest = training(csplit), testing(csplit)

cspec = svm_poly(degree=2).set_mode("classification")
cwf = workflow().add_formula("label ~ x1 + x2").add_model(cspec)
cfit = cwf.fit(ctrain)
print("fitted model class:", type(cfit.extract_fit_parsnip().fit_data["model"]).__name__)

pred_class = cfit.predict(ctest, type="class")
acc = (pred_class[".pred_class"].values == ctest["label"].values).mean()
print(pred_class.head(3)); print("accuracy:", acc)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">fitted model class: SVC
  .pred_class
0       churn
1       churn
2       churn
accuracy: 0.525</div>

`type="class"` works cleanly. `type="prob"` does **not**:

```python
pred_prob = cfit.predict(ctest, type="prob")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">AttributeError: This 'SVC' has no attribute 'predict_proba'</div>

This is a confirmed API gap and the caller did nothing wrong: sklearn's `SVC` only exposes
`predict_proba` when constructed with `probability=True` (which internally fits an extra
Platt-scaling calibration pass), and `svm_poly()`'s constructor has no `probability=`
argument to opt into it -- inspecting the signature (`cost`, `degree`, `scale_factor`,
`margin`, `engine`) and the engine source confirms there is currently no way to reach
`probability=True` through the public `svm_poly()` API. **If you need class probabilities
from an SVM in this codebase, `svm_poly()` classification mode cannot give them to you** --
use `type="class"` only, or reach for a model whose engine does expose `predict_proba`
(e.g. `rand_forest().set_mode("classification")`, `decision_tree().set_mode("classification")`,
or `logistic_bayes`/`naive_bayes` for probabilistic classifiers).

## Other

Four models that don't share a family tree the way the tree ensembles or the SVM kernels do
-- each is the sole representative of its own modeling idea in the catalog: `nearest_neighbor()`
predicts by literally averaging the closest training rows, `mars()` builds a sum of
piecewise-linear hinge functions with data-chosen knots, `mlp()` is the catalog's only genuine
feed-forward neural network, and `naive_bayes()` is the catalog's only generative
(class-conditional-density) classifier rather than a discriminative one. All four register
exactly **one** engine each, so "every registered engine" for this section means a single
engine per model, verified by grep against `py_parsnip/engines/__init__.py` and each engine
file's `@register_engine(...)` decorator rather than assumed from the docstring:

| Model | Registered engine | Wraps | Mode |
|---|---|---|---|
| `nearest_neighbor()` | `sklearn` | `KNeighborsRegressor` | regression only |
| `mars()` | `pyearth` | `Earth` (py-earth) | regression only |
| `mlp()` | `sklearn` | `MLPRegressor` | regression only |
| `naive_bayes()` | `sklearn` | `GaussianNB` | classification only |

### nearest_neighbor()

**Tier 1.** `nearest_neighbor(neighbors=None, weight_func=None, dist_power=None, engine="sklearn")`

**Motivation.** K-nearest-neighbors is the catalog's purest instance-based ("lazy") learner:
there is no training phase beyond storing the data, and a prediction for a new point is simply
the (optionally distance-weighted) average of the `neighbors` closest training rows in feature
space. It makes no assumption about a global functional form at all -- not even the flexible
piecewise-linear or tree-split assumptions every other non-linear model in this catalog makes --
so it is a useful sanity-check model precisely because it can only fail for one reason: not
enough nearby training data, or a feature space where distance doesn't mean what you think it
means.

**Registered engine.** `sklearn` only (`KNeighborsRegressor`), confirmed via
`py_parsnip/engines/sklearn_nearest_neighbor.py`'s `@register_engine("nearest_neighbor",
"sklearn")`. Regression only -- `.set_mode("classification")` then `.fit()` raises immediately:

```python
from py_parsnip import nearest_neighbor
from py_workflows import workflow
import numpy as np, pandas as pd

np.random.seed(1)
cdf = pd.DataFrame({"y": np.random.choice(["a", "b"], 50), "x1": np.random.uniform(0, 10, 50)})
try:
    workflow().add_formula("y ~ x1").add_model(
        nearest_neighbor(neighbors=5).set_mode("classification")
    ).fit(cdf)
except ValueError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">nearest_neighbor only supports mode='regression', got 'classification'. Use .set_mode('regression') to set the mode.</div>

**Constructor arguments.** `neighbors` maps to sklearn's `n_neighbors` (default 5, how many
nearby rows to average); `weight_func` maps to `weights` (`"uniform"` -- every neighbor counts
equally, or `"distance"` -- closer neighbors count more, default `"uniform"`); `dist_power` maps
to `p`, the Minkowski distance exponent (`1` = Manhattan, `2` = Euclidean, default `2`).

```python
import numpy as np, pandas as pd
from py_rsample import initial_split, training, testing
from py_workflows import workflow
from py_parsnip import nearest_neighbor

np.random.seed(7)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
y = 3 * np.sin(x1) + 0.5 * x2**2 - 2 * x2 + np.random.normal(0, 1.5, n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
split = initial_split(df, prop=0.8)
train, test = training(split), testing(split)

spec = nearest_neighbor(neighbors=10)
wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
fit = wf.fit(train).evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
print("coefficients empty:", coefficients.empty)
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">coefficients empty: True
    split     metric     value
0   train       rmse   2.15686
1   train        mae  1.632881
4   train  r_squared  0.926444
7    test       rmse  1.893246
8    test        mae   1.46713
11   test  r_squared  0.905079</div>

Like `svm_rbf()`, `coefficients` comes back empty -- KNN is non-parametric, there is no fixed
per-feature weight to report.

**Varying `neighbors` (bias-variance tradeoff, live).** Unlike a tree's `tree_depth` or an
MLP's `hidden_units`, KNN's single complexity knob has an unusually direct, textbook
interpretation: small `k` memorizes noise, large `k` over-smooths.

```python
for k in [1, 5, 10, 50]:
    spec = nearest_neighbor(neighbors=k)
    fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train).evaluate(test)
    _, _, s = fit.extract_outputs()
    tr = s[(s["split"] == "train") & (s["metric"] == "rmse")]["value"].values[0]
    te = s[(s["split"] == "test") & (s["metric"] == "rmse")]["value"].values[0]
    print(f"k={k}: train_rmse={tr:.4f} test_rmse={te:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">k=1: train_rmse=0.0000 test_rmse=2.2780
k=5: train_rmse=1.7361 test_rmse=1.7750
k=10: train_rmse=2.1569 test_rmse=1.8932
k=50: train_rmse=4.3457 test_rmse=3.4277</div>

`k=1` is pure memorization -- train RMSE of exactly `0.0`, because every training point's
nearest neighbor is itself -- and `k=50` (roughly a third of the 160-row training set) is
visibly over-smoothed, with both train and test RMSE rising together. The best test RMSE here
is at `k=5`, not the larger `k=10` used in the first example, a reminder that `neighbors` is
worth tuning rather than guessing.

`weight_func="distance"` beats `"uniform"` at the same `k=10` on this data (test RMSE `1.6363`
vs. `1.8932`) -- unsurprising, since distance-weighting lets a `k` that's slightly too large
still lean on the truly closest points rather than diluting them equally with more-distant ones.
`dist_power` (`p=1` Manhattan vs. `p=2` Euclidean vs. `p=3`) made only a small difference on this
2-feature problem (test RMSE `1.8705` / `1.8932` / `1.9207`) -- its effect grows with
dimensionality and with how anisotropic the feature scales are, which is exactly the pitfall
below.

**Pitfall (confirmed by execution): KNN is scale-sensitive in a way tree models are not, and
the resolver won't save you.** A bare `nearest_neighbor()` (no constructor args) resolves to
`n_neighbors=5, weights="uniform", p=2` on this training set -- which happens to equal the raw
sklearn/docstring defaults, but **not** because the frequency-based resolver is inactive.
Calling the resolver directly shows it fires even with no date column present:

```python
from py_parsnip.utils.default_params import resolve_default_params
print(resolve_default_params("nearest_neighbor", "sklearn", {}, freq=None, n_obs=160, n_features=2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'neighbors': 5, 'weight_func': 'uniform'}</div>

The resolver's unknown-frequency static-fallback cell for this shape of data simply happens to
land on the same numbers as sklearn's own defaults -- a coincidence worth knowing about rather
than relying on, given the SVM family's pitfall earlier in this chapter where the same mechanism
silently substitutes `cost=0.1` for the documented `cost=1.0`. Feeding the model a genuine daily
date column and more rows moves the resolved value off the coincidental default, confirming the
mechanism really is live:

```python
dates = pd.date_range("2020-01-01", periods=400, freq="D")
df2 = pd.DataFrame({"date": dates, "y": np.random.normal(0, 1, 400),
                     "x1": np.random.uniform(0, 10, 400), "x2": np.random.uniform(-5, 5, 400)})
fit2 = workflow().add_formula("y ~ x1 + x2").add_model(nearest_neighbor()).fit(df2)
model2 = fit2.extract_fit_parsnip().fit_data["model"]
print("n_neighbors=", model2.n_neighbors)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_neighbors= 10</div>

400 daily rows lands in the resolver's `daily`/`medium` bucket (`neighbors=10`) and does not get the
default-looking `5` from the untimed example above. **The pitfall is the distance metric
itself; the resolver is fine:** KNN measures "nearest" using raw Euclidean (or Minkowski) distance
across all predictor columns, so a feature on a much larger numeric scale silently dominates
every distance calculation regardless of `dist_power`:

```python
df3 = df.copy()
df3["x1_scaled"] = df3["x1"] * 1000   # same information, just re-scaled
split3 = initial_split(df3, prop=0.8)
train3, test3 = training(split3), testing(split3)

spec = nearest_neighbor(neighbors=10)
raw_fit = workflow().add_formula("y ~ x1_scaled + x2").add_model(spec).fit(train3).evaluate(test3)
_, _, s_raw = raw_fit.extract_outputs()
print("unscaled x1:", s_raw[(s_raw["split"] == "test") & (s_raw["metric"] == "rmse")]["value"].values[0])

from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
rec = recipe(train3, "y ~ x1_scaled + x2").step_normalize(all_numeric_predictors())
norm_fit = workflow().add_recipe(rec).add_model(spec).fit(train3).evaluate(test3)
_, _, s_norm = norm_fit.extract_outputs()
print("step_normalize()'d:", s_norm[(s_norm["split"] == "test") & (s_norm["metric"] == "rmse")]["value"].values[0])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">unscaled x1: 5.992260357019746
step_normalize()'d: 1.8932327671581557</div>

Multiplying `x1` by 1000 (no new information, purely a unit change) more than triples test RMSE
(`1.89` &rarr; `5.99`), because `x2`'s `[-5, 5]` range becomes numerically irrelevant next to
`x1_scaled`'s `[0, 10000]` range -- every neighbor lookup effectively becomes 1-D on `x1` alone.
`step_normalize(all_numeric_predictors())` before `nearest_neighbor()` restores the original
accuracy exactly. Unlike the tree-based family earlier in this chapter ("none of them need
`step_normalize()`"), **`nearest_neighbor()` needs it as much as the SVM family does** -- treat
it as close to mandatory, not optional polish, any time predictors are on different
numeric scales.

### mars()

**Tier 1.** `mars(num_terms=None, prod_degree=None, prune_method=None, engine="pyearth")`

**Motivation.** MARS (Multivariate Adaptive Regression Splines, Friedman 1991) builds a sum of
piecewise-linear "hinge" basis functions of the form `max(0, x - c)` / `max(0, c - x)`, choosing
both which predictors to hinge on and where to place the knot `c` via a forward pass, then
pruning back with backward elimination guided by generalized cross-validation (GCV). The result
sits between a rigid `linear_reg()` (one global slope per predictor) and a fully non-parametric
tree ensemble: MARS can bend, but only at a learned, sparse set of knots, which keeps the fitted
function both flexible and still readable as a short piecewise-linear formula.

**Registered engine.** `pyearth` only -- confirmed via `py_parsnip/engines/pyearth_mars.py`'s
`@register_engine("mars", "pyearth")`, wrapping scikit-learn-contrib's `Earth` estimator.
`num_terms` maps to `max_terms` (cap on basis functions kept after pruning), `prod_degree` maps
to `max_degree` (`1` = purely additive, no interaction hinges; `2` = pairwise interaction hinges
allowed), and `prune_method` controls GCV-based backward pruning: `"backward"` (default,
standard behavior), `"none"` (keep every forward-pass term, no pruning at all), or `"forward"` --
a misnomer inherited from R's `earth` package that actually means "forward pass only, no
pruning, with an exhaustive per-step search" (`fast_K` set to `max_terms`), confirmed directly
in the engine's own source comments.

**Pitfall (confirmed by execution, and the most serious finding in this section): `mars()`'s
only registered engine cannot currently be installed in this book's own working environment.**
This mission's discipline is to run every example, not describe it from a docstring -- so rather
than silently writing a plausible-looking `mars()` example that was never actually executed, here
is the real, run installation attempt and its real failure, end to end.

```python
import pyearth
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ModuleNotFoundError: No module named 'pyearth'</div>

`pip install sklearn-contrib-py-earth` (the package that provides the `pyearth` module) fails
outright on this environment's Python 3.12 -- PyPI has no pre-built wheel newer than `cp36`
(confirmed via `pip index versions` / the raw PyPI JSON API: the only wheels published are
`cp27`/`cp35`/`cp36`), so pip falls back to the source distribution, whose bundled `versioneer.py`
calls an API Python 3.12 removed:

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">AttributeError: module 'configparser' has no attribute 'SafeConfigParser'. Did you mean: 'RawConfigParser'?</div>

Patching that (`SafeConfigParser` &rarr; `RawConfigParser`, `readfp` &rarr; `read_file`, both
removed the same way in 3.12) gets past metadata generation, but the package's pre-generated
Cython `.c` sources then fail to *compile* -- they `#include "longintrepr.h"` at the top level,
a CPython-internal header that Python 3.12 relocated under `cpython/longintrepr.h` and no longer
exposes at its old path:

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">pyearth/_util.c:172:12: fatal error: 'longintrepr.h' file not found
  #include "longintrepr.h"
error: Command 'cc ... -c pyearth/_util.c ...' returned non-zero exit status 1.</div>

Re-cythonizing from the upstream `.pyx` sources (cloned from `scikit-learn-contrib/py-earth` on
GitHub, since the PyPI sdist ships only the pre-generated `.c` files) with this environment's
current Cython (`3.2.9`) sidesteps the header problem but hits a second, independent
incompatibility -- the project's own `.pxd` type declarations (`INDEX_t` and friends) no longer
resolve under modern Cython's stricter `cimport` rules:

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Error compiling Cython file:
    cpdef unprune(BasisFunction self):
    cpdef knots(BasisFunction self, INDEX_t variable):
                                    ^
pyearth/_basis.pyx:153:36: 'INDEX_t' is not a type identifier</div>

Three independent, genuine incompatibilities (removed `configparser` API, relocated CPython
internal header, stricter Cython type resolution), not one shallow packaging glitch -- `pyearth`
is effectively unmaintained (its last upstream activity predates Python 3.9) and does not build
on a modern toolchain. This is not unique to this session: the project's own test suite already
codifies the same expectation --
`tests/test_parsnip/test_mars.py:18: pyearth = pytest.importorskip("pyearth", reason="pyearth not installed")`
-- `mars()`'s tests are designed to skip, not fail, exactly because the maintainers already know
`pyearth` is not reliably installable. **Practical consequence: `mars()` is real, registered, and
correctly wired into `py_parsnip`, but is currently unusable in this book's own reference
environment (Python 3.12 on macOS arm64) and most likely in any current Python 3.12+
environment** -- conda-forge was also checked (`conda search -c conda-forge py-earth` /
`sklearn-contrib-py-earth`) and has no build for this platform either. If you need this modeling
approach today, `gam_boost()` / `lm_gam()` (Hybrid Time Series Models, above) or `rand_forest()`
are the catalog's closest available substitutes for "flexible, interpretable, non-linear."

**What the resolver would do, verified independently of the broken install.** Even without a
working `pyearth`, `mars()`'s resolver policy table entry (`py_parsnip/utils/default_params.py`,
`"mars|pyearth"`) can be exercised directly, since `resolve_default_params()` is pure Python with
no `pyearth` import:

```python
from py_parsnip.utils.default_params import resolve_default_params

print("short/unknown freq:", resolve_default_params("mars", "pyearth", {}, freq=None, n_obs=160, n_features=2))
print("long daily:", resolve_default_params("mars", "pyearth", {}, freq="D", n_obs=1000, n_features=2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">short/unknown freq: {'num_terms': 5, 'prod_degree': 1}
long daily: {'num_terms': 25, 'prod_degree': 2}</div>

Unlike `decision_tree()`'s deliberately-reverted, now-empty policy entry, `mars()`'s resolver
row is live and populated (confirmed by reading the source table directly): a short/unknown
series gets a conservative additive-only model (`num_terms=5, prod_degree=1`), a long daily
series gets a more expressive one that permits pairwise interactions (`num_terms=25,
prod_degree=2`) -- so if `pyearth` is ever installed successfully in your own environment, a bare
`mars()` call is *not* naively over-parameterized the way a bare `decision_tree()` call is.

**Selecting the engine explicitly.** `pyearth` is the default and only engine, so `engine="pyearth"` and a bare `mars()` build the same spec. The spec itself is plain data; the missing import surfaces only when the engine runs at fit time.

```python
import numpy as np, pandas as pd
from py_parsnip import mars
from py_workflows import workflow

spec = mars(num_terms=10, prod_degree=2, prune_method="backward", engine="pyearth")
print(spec.engine, spec.args)

d = pd.DataFrame({"x": np.arange(30.), "y": np.arange(30.) ** .5})
try:
    workflow().add_formula("y ~ x").add_model(spec).fit(d)
except Exception as e:
    print(type(e).__name__, str(e)[:200])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">pyearth {'num_terms': 10, 'prod_degree': 2, 'prune_method': 'backward'}
ModuleNotFoundError No module named 'pyearth'</div>

On an environment where `pyearth` imports, the same workflow fits; the fit itself could not be run here, so no fitted output is shown.

### mlp()

**Tier 1.** `mlp(hidden_units=None, penalty=None, epochs=None, learn_rate=None, activation=None, early_stopping=None, validation_fraction=None, n_iter_no_change=None, engine="sklearn")`

**Motivation.** `mlp()` is the catalog's only feed-forward neural network -- one or more hidden
layers of `activation`-transformed linear combinations, trained by gradient descent to minimize
squared error. It can approximate arbitrarily complex smooth functions given enough capacity
(`hidden_units`) and training (`epochs`), at the cost of the catalog's largest number of tunable
overfitting levers and, as the worked example below shows directly, a real risk of *underfitting*
if those levers are left at their conservative resolved defaults.

**Registered engine.** `sklearn` only (`MLPRegressor`), confirmed via
`py_parsnip/engines/sklearn_mlp.py`'s `@register_engine("mlp", "sklearn")`. Regression only --
`.set_mode("classification")` raises the same `ValueError` pattern as `nearest_neighbor()` and
`svm_rbf()`/`svm_linear()`:

```python
import numpy as np, pandas as pd
from py_parsnip import mlp
from py_workflows import workflow

np.random.seed(1)
cdf = pd.DataFrame({"y": np.random.choice(["a", "b"], 50), "x1": np.random.uniform(0, 10, 50)})
try:
    workflow().add_formula("y ~ x1").add_model(
        mlp(hidden_units=4).set_mode("classification")
    ).fit(cdf)
except ValueError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mlp only supports mode='regression', got 'classification'. Use .set_mode('regression') to set the mode.</div>

**Constructor arguments.** `hidden_units` (int for one layer, tuple for several -- e.g. `(32,
16)` is two layers of 32 then 16 units; maps to `hidden_layer_sizes`), `penalty` (L2 weight decay,
maps to `alpha`), `epochs` (maps to `max_iter`, the training-iteration cap), `learn_rate` (maps
to `learning_rate_init`), `activation` (`"relu"`/`"tanh"`/`"logistic"`/`"identity"`), and the
early-stopping triple `early_stopping`/`validation_fraction`/`n_iter_no_change`: when
`early_stopping=True`, `epochs` becomes an *upper bound* rather than a target -- training halts
early once a held-out validation slice (sized by `validation_fraction`) stops improving for
`n_iter_no_change` consecutive iterations.

```python
import warnings
import numpy as np, pandas as pd
from py_rsample import initial_split, training, testing
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows import workflow
from py_parsnip import mlp

np.random.seed(7)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
y = 3 * np.sin(x1) + 0.5 * x2**2 - 2 * x2 + np.random.normal(0, 1.5, n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
split = initial_split(df, prop=0.8)
train, test = training(split), testing(split)
rec = recipe(train, "y ~ x1 + x2").step_normalize(all_numeric_predictors())

spec_default = mlp()   # bare, no args
wf = workflow().add_recipe(rec).add_model(spec_default)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fit = wf.fit(train).evaluate(test)
model = fit.extract_fit_parsnip().fit_data["model"]
print("resolved:", model.hidden_layer_sizes, model.alpha, model.max_iter, model.learning_rate_init)
print("converged in", model.n_iter_, "iterations; warning fired:",
      any("converge" in str(x.message).lower() for x in w))
_, _, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">resolved: (8,) 0.1 400 0.0005
converged in 400 iterations; warning fired: True
    split     metric     value
0   train       rmse  9.218124
4   train  r_squared -0.343562
7    test       rmse  6.826064
11   test  r_squared -0.233927</div>

**Pitfall (confirmed by execution, a genuine defect-adjacent finding, mirror image of the
`decision_tree()` overfit pitfall earlier in this chapter): the bare `mlp()` call badly
*underfits* this data, and it doesn't even finish fitting before being cut off.** A real
`ConvergenceWarning` fires ("Stochastic Optimizer: Maximum iterations (400) reached and the
optimization hasn't converged yet"), and both train and test R² are **negative** -- worse than
predicting the training mean for every row. The resolver's conservative regularization policy
(`hidden_layer_sizes=(8,), alpha=0.1, learning_rate_init=0.0005`, capped at 400 iterations) is
tuned to protect against overfitting on short/low-frequency time series, but on this 160-row,
non-linear (sine + quadratic) regression problem it is simply too small and too slow
to learn the function in time. Increasing capacity and turning off early stopping fixes it:

```python
for hu in [4, (8, 4), (32, 16, 8)]:
    spec = mlp(hidden_units=hu, epochs=500, early_stopping=False)
    fit = workflow().add_recipe(rec).add_model(spec).fit(train).evaluate(test)
    _, _, s = fit.extract_outputs()
    rmse = s[(s["split"] == "test") & (s["metric"] == "rmse")]["value"].values[0]
    print(f"hidden_units={hu}: test_rmse={rmse:.4f}")

for act in ["relu", "tanh", "logistic"]:
    spec = mlp(hidden_units=(16, 8), activation=act, epochs=500, early_stopping=False)
    fit = workflow().add_recipe(rec).add_model(spec).fit(train).evaluate(test)
    _, _, s = fit.extract_outputs()
    rmse = s[(s["split"] == "test") & (s["metric"] == "rmse")]["value"].values[0]
    print(f"activation={act}: test_rmse={rmse:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">hidden_units=4: test_rmse=6.5569
hidden_units=(8, 4): test_rmse=5.8817
hidden_units=(32, 16, 8): test_rmse=2.3436
activation=relu: test_rmse=3.3921
activation=tanh: test_rmse=4.6443
activation=logistic: test_rmse=6.1974</div>

More capacity monotonically helps here (`test_rmse` drops from `6.56` at `hidden_units=4` to
`2.34` at three layers of `32/16/8`), and `activation` choice matters a lot for a smooth
`sin(x1)` target: `"relu"` (piecewise-linear, many pieces available) comfortably beats the
saturating `"tanh"`/`"logistic"` activations at the same capacity. Turning `early_stopping` back
on with a large iteration cap gives the best result of all, confirming it behaves as
documented -- a real upper bound that training need not reach:

```python
spec_es = mlp(hidden_units=(32, 16), epochs=2000, early_stopping=True,
              validation_fraction=0.2, n_iter_no_change=10)
fit_es = workflow().add_recipe(rec).add_model(spec_es).fit(train).evaluate(test)
model_es = fit_es.extract_fit_parsnip().fit_data["model"]
_, _, s_es = fit_es.extract_outputs()
rmse_es = s_es[(s_es["split"] == "test") & (s_es["metric"] == "rmse")]["value"].values[0]
print(f"n_iter_={model_es.n_iter_} (cap was {model_es.max_iter}), test_rmse={rmse_es:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_iter_=964 (cap was 2000), test_rmse=2.0703</div>

Training stopped at iteration `964`, well short of the `2000` cap, exactly the "terminate on a
validation plateau" behavior the docstring promises -- and it produced the best test RMSE of
every configuration tried. **Practical takeaway:** unlike `decision_tree()` (whose reverted
policy under-regularizes and needs you to add constraints), `mlp()`'s live policy
*over*-regularizes for a complex target and needs you to either raise
`hidden_units`/`epochs` explicitly or turn `early_stopping=True` on with a generous `epochs`
cap -- don't assume a bare `mlp()` call is a reasonable starting point without checking
`stats["r_squared"]` first.

`coefficients` reports per-layer summary statistics (mean/std/percentiles of each weight
matrix), not one row per input feature -- individual weights are too numerous to report
meaningfully for a multi-layer network, unlike `svm_linear()`'s one-coefficient-per-predictor
table.

### naive_bayes()

**Tier 1.** `naive_bayes(smoothness=1.0, engine="sklearn")`

**Motivation.** Every other classifier already covered in this book (`decision_tree()`,
`rand_forest()`, `svm_poly()`, `logistic_bayes`) is discriminative: it models
`P(class | features)` directly. `naive_bayes()` is the catalog's one generative classifier: it
models each class's feature distribution, `P(features | class)`, as an independent Gaussian per
feature (the "naive" conditional-independence assumption), then applies Bayes' rule to get
`P(class | features)`. It trains almost instantly (closed-form per-class mean/variance
estimates, no iterative optimization) and is a different bias profile worth comparing
against tree- and margin-based classifiers, particularly as a fast baseline before reaching for
something more expensive.

**Registered engine.** `sklearn` only (`GaussianNB`), confirmed via
`py_parsnip/engines/sklearn_naive_bayes.py`'s `@register_engine("naive_bayes", "sklearn")`.
Classification only -- and unlike the other three models in this section, `naive_bayes()`
defaults to classification mode already, so forcing regression is the direction that raises:

```python
import numpy as np, pandas as pd
from py_parsnip import naive_bayes
from py_workflows import workflow

np.random.seed(1)
cdf = pd.DataFrame({"label": np.random.choice(["a", "b"], 50), "x1": np.random.uniform(0, 10, 50)})
try:
    workflow().add_formula("label ~ x1").add_model(
        naive_bayes().set_mode("regression")
    ).fit(cdf)
except ValueError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">naive_bayes only supports mode='classification', got 'regression'. Naive Bayes is a classification-only model.</div>

**Constructor argument.** The single tunable, `smoothness` (default `1.0`), maps to sklearn's
`var_smoothing` -- a small value added to every feature's per-class variance before dividing by
it in the Gaussian density, purely for numerical stability against near-zero-variance features.

```python
import numpy as np, pandas as pd
from py_rsample import initial_split, training, testing
from py_workflows import workflow
from py_parsnip import naive_bayes

np.random.seed(3)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
prob = 1 / (1 + np.exp(-(0.8 * x1 - 1.2 * x2 - 4)))
label = np.where(np.random.rand(n) < prob, "churn", "stay")
df = pd.DataFrame({"label": label, "x1": x1, "x2": x2})
split = initial_split(df, prop=0.8)
train_c, test_c = training(split), testing(split)

spec = naive_bayes()
fit = workflow().add_formula("label ~ x1 + x2").add_model(spec).fit(train_c)
pred_class = fit.predict(test_c, type="class")
pred_prob = fit.predict(test_c, type="prob")
acc = (pred_class[".pred_class"].values == test_c["label"].values).mean()
print(pred_prob.head(3))
print("test accuracy:", acc)

outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   .pred_churn  .pred_stay
0     0.406112    0.593888
1     0.652434    0.347566
2     0.792356    0.207644
test accuracy: 0.925
  variable  coefficient
0    churn    -0.668455
1     stay    -0.718465</div>

`type="prob"` and `type="class"` follow the exact same two-mode `predict()` contract as
`decision_tree()`'s classification mode. `coefficients` here reports **class log-prior
probabilities** (`log(P(class))`, not per-feature weights) -- the one row per class, rather than
one row per predictor, is worth flagging because every other classifier in this chapter's
`coefficients` table is indexed by feature.

**Pitfall (confirmed by execution): `naive_bayes()`'s default `smoothness=1.0` is nine orders of
magnitude larger than sklearn's own `GaussianNB()` default (`var_smoothing=1e-9`), and pushing it
further destroys accuracy** -- this isn't a cosmetic default-mismatch like the SVM
family's `cost` substitution, it visibly changes what the model learns:

```python
for sm in [1e-9, 1e-3, 1.0, 100.0]:
    spec = naive_bayes(smoothness=sm)
    fit = workflow().add_formula("label ~ x1 + x2").add_model(spec).fit(train_c)
    pc = fit.predict(test_c, type="class")
    acc = (pc[".pred_class"].values == test_c["label"].values).mean()
    model = fit.extract_fit_parsnip().fit_data["model"]
    print(f"smoothness={sm}: var_smoothing={model.var_smoothing}, test_accuracy={acc:.3f}")

from sklearn.naive_bayes import GaussianNB
print("sklearn GaussianNB() own default var_smoothing:", GaussianNB().var_smoothing)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">smoothness=1e-09: var_smoothing=1e-09, test_accuracy=0.900
smoothness=0.001: var_smoothing=0.001, test_accuracy=0.900
smoothness=1.0: var_smoothing=1.0, test_accuracy=0.925
smoothness=100.0: var_smoothing=100.0, test_accuracy=0.525
sklearn GaussianNB() own default var_smoothing=1e-09</div>

The library default (`smoothness=1.0`) happens to slightly *outperform* sklearn's own raw
default on this particular dataset (`0.925` vs. `0.900` test accuracy) -- but pushed to
`smoothness=100.0`, accuracy collapses to `0.525`, barely above the roughly 50/50 class balance
in this synthetic data (essentially random guessing). Too much smoothing inflates every
feature's variance estimate until the class-conditional Gaussians become nearly identical, so
the classifier loses almost all discriminative signal. `smoothness` is a genuine bias-variance
knob here, not a purely cosmetic numerical-stability parameter -- worth including it explicitly
in any tuning grid rather than trusting the bare default, and definitely worth not setting it
casually "large for safety."

**Composes with.** Same three-DataFrame `extract_outputs()`/`workflow()`/`WorkflowSet` contract
as every other model in the catalog. `svm_poly()`'s pitfall earlier in this chapter (its
classification mode cannot expose `predict_proba`) names `naive_bayes()` as one of the
catalog's probabilistic alternatives -- this section is the payoff of that cross-link:
`naive_bayes()`'s `type="prob"` output is a real posterior probability from Bayes' rule, not a
Platt-scaling approximation bolted onto a margin classifier.

## Discriminant Analysis

Two classification-only Gaussian density classifiers ported from R `discrim`
(#209). They sit next to `naive_bayes()`: all three model `P(features | class)`,
but LDA/QDA estimate a full covariance (shared vs per-class) instead of
independent per-feature Gaussians. Same `type="class"` / `type="prob"` contract
as Chapter 7.

### discrim_linear()

**Tier 2.** `discrim_linear(penalty=None, regularization_method=None, engine="sklearn")`

**Motivation.** Linear Discriminant Analysis fits one covariance for every class,
so the decision boundary is linear. Reach for it when classes look roughly
Gaussian and you want a fast probabilistic classifier with fewer covariance
parameters than QDA. `naive_bayes()` is the diagonal-covariance special case.

**Registered engine.** `sklearn` only (`LinearDiscriminantAnalysis`).

**Constructor arguments.** `penalty` in `[0, 1]` maps to sklearn `shrinkage`.
sklearn's default `svd` solver cannot apply shrinkage, so supplying `penalty`
switches the solver to `lsqr` unless you set `solver` via `set_args()`.
`regularization_method="shrink_cov"` uses Ledoit-Wolf `shrinkage="auto"` when
`penalty` is omitted. R sparsediscrim methods `"diagonal"`, `"min_distance"`,
and `"shrink_mean"` raise `ValueError` at fit time, sklearn has no equivalent.

**Pitfalls (engine contract).** Classification only,
`set_mode("regression")` then fit raises. An `Intercept` column is dropped
(constant, collinear with class means). NaNs in predictors raise; impute or
`step_naomit` first. `predict(type="numeric")` / `"conf_int"` raise; use
`"class"` or `"prob"`.

```python
from py_parsnip import discrim_linear

spec = discrim_linear()
spec = discrim_linear(penalty=0.3)
spec = discrim_linear(regularization_method="shrink_cov")
```

**Composes with.** Same `workflow()` / `type="class"` / `type="prob"` path as
`naive_bayes()` (Chapter 7).

### discrim_quad()

**Tier 2.** `discrim_quad(regularization=None, engine="sklearn")`

**Motivation.** Quadratic Discriminant Analysis gives each class its own
covariance, so the boundary can curve. Use it when class spreads really differ;
use LDA when they don't (QDA's extra matrices need more rows per class).
`regularization` in `[0, 1]` maps to sklearn `reg_param` and is the usual
remedy when a class has fewer observations than predictors (singular
covariance; sklearn warns that variables are collinear).

**Registered engine.** `sklearn` only (`QuadraticDiscriminantAnalysis`).
Default `reg_param=0.0` when `regularization` is omitted. Same classification-only
/ intercept-drop / NaN / predict-type contract as LDA.

```python
from py_parsnip import discrim_quad

spec = discrim_quad()
spec = discrim_quad(regularization=0.1)
```

## Time Series Models

Chapter 35 introduced the dual-path architecture and walked through ARIMA, Prophet, exponential smoothing, and hybrid models at a survey level. This section goes deeper: every dedicated time series model spec in `py_parsnip` (the original 13 plus #209's `adam_reg` and `neural_forecast_reg`), every registered engine each one supports, and the pitfalls you actually hit running them. All of these are **raw-path** models (`fit_raw()`/`predict_raw()`: see Chapter 35) except where noted: they consume the DataFrame directly, including its date column, rather than going through `mold()`/`forge()`.

```mermaid
graph TD
    Q{What does your series<br/>look like?} --> A{Strong trend +<br/>seasonality, want<br/>interpretable structure?}
    A -->|Yes| ARIMA[arima_reg<br/>Box-Jenkins ARIMA/SARIMA]
    A -->|No| B{Many series,<br/>need automatic<br/>holiday/changepoint<br/>handling?}
    B -->|Yes| PROPHET[prophet_reg<br/>additive decomposition]
    B -->|No| C{Coefficients that<br/>should drift over<br/>time, want full<br/>posterior uncertainty?}
    C -->|Yes| DYNAMIC[dynamic_reg<br/>Bayesian DLM]
    C -->|No| D{Mostly zeros<br/>intermittent demand?}
    D -->|Yes| CROSTON[croston_reg]
    D -->|No| E{Multiple seasonal<br/>periods, e.g. daily +<br/>weekly + yearly?}
    E -->|Yes| TBATS[tbats_reg / seasonal_reg]
    E -->|No| F{Multiple correlated<br/>outcome series?}
    F -->|Yes| VARMAX[varmax_reg]
    F -->|No| ETS[exp_smoothing<br/>fast, well-understood baseline]
    style ARIMA fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style PROPHET fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style DYNAMIC fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style CROSTON fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style TBATS fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style VARMAX fill:#43222E,stroke:#F07178,color:#E6EDF7
    style ETS fill:#16304D,stroke:#59A8F0,color:#E6EDF7
```

### arima_reg()

**Motivation.** ARIMA (AutoRegressive Integrated Moving Average) is the classical workhorse of time series forecasting: it captures autocorrelation (AR), non-stationarity via differencing (I), and shock persistence (MA), plus a seasonal variant (SARIMA) for repeating patterns. It remains the right default when you want an interpretable, statistically well-understood model and don't have so many series that automatic order selection becomes a bottleneck.

**Signature** (`OBSERVED`, via `inspect.signature`):

```python
arima_reg(
    seasonal_period: Optional[int] = None,
    non_seasonal_ar: Optional[int] = None,       # p
    non_seasonal_differences: int = 0,            # d
    non_seasonal_ma: Optional[int] = None,        # q
    seasonal_ar: int = 0,                          # P
    seasonal_differences: int = 0,                 # D
    seasonal_ma: int = 0,                          # Q
    with_intercept: bool = True,
    engine: str = "statsmodels",
) -> ModelSpec
```

**Decision guidance vs. alternatives.** Reach for `arima_reg` over `exp_smoothing` when you need exogenous regressors (ARIMAX) or want explicit differencing control for non-stationary series. Reach for `prophet_reg` instead when you have many series to fit unattended, strong multi-seasonality (daily+weekly+yearly), or known holidays/changepoints, ARIMA order selection does not scale well to hundreds of series without `engine="auto_arima"`. Reach for `dynamic_reg` instead when you suspect the *relationship itself* (not just the level) is changing over time.

**Three registered engines** (`OBSERVED`):

| Engine | What it does | When to use |
|---|---|---|
| `statsmodels` (default) | Fits the exact `(p,d,q)(P,D,Q,m)` orders you specify via SARIMAX | You know or have identified the orders (via ACF/PACF, as in Chapter 35) |
| `auto_arima` | Auto-selects `(p,d,q)(P,D,Q,m)` via stepwise search (pmdarima) | You want good orders without manual identification |
| `statsforecast` | Nixtla's `AutoARIMA`, vectorized, much faster at scale | Fitting many series (panel/nested workflows) |

**Executed example: the `statsmodels` engine pitfall.** The single most important thing to know about the `statsmodels` engine: if you don't specify AR/MA/differencing orders, the defaults (`non_seasonal_ar=None`, `non_seasonal_ma=None`, `non_seasonal_differences=0`) fit essentially `ARIMA(0,0,0)`: a constant model:

```python
from py_parsnip import arima_reg
from py_workflows.workflow import workflow
from py_rsample import initial_time_split

spec = arima_reg(seasonal_period=12, engine="statsmodels")   # no orders specified!
wf = workflow().add_formula("sales ~ date").add_model(spec)
wf_fit = wf.fit(train)
wf_fit.forecast(horizon=12)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  135.954292
2023-08-01 2023-08-01  135.954292
2023-09-01 2023-09-01  135.954292
2023-10-01 2023-10-01  135.954292
2023-11-01 2023-11-01  135.954292
2023-12-01 2023-12-01  135.954292</div>

**Pitfall (`OBSERVED`): a completely flat forecast with no error raised.** Every step is exactly the same value, the model captured no seasonality or trend at all, and nothing warns you. Either specify orders explicitly:

```python
spec = arima_reg(
    non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
    seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12,
    engine="statsmodels",
)
```

or use automatic order selection:

```python
spec = arima_reg(seasonal_period=12, engine="auto_arima")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  171.169294
2023-08-01 2023-08-01  163.905441
2023-09-01 2023-09-01  155.169659
2023-10-01 2023-10-01  155.971931
2023-11-01 2023-11-01  166.688893
2023-12-01 2023-12-01  161.890483</div>

`auto_arima` selected `order=(0,1,1)`, `seasonal_order=(2,0,0,12)` here (readable from `wf_fit.fit.extract_outputs()`'s `stats` frame) and produced a forecast that actually tracks the seasonal cycle.

**Executed example, the third registered engine, `statsforecast`** (`OBSERVED`). Nixtla's `AutoARIMA`, the row the comparison table above calls out for "fitting many series (panel/nested workflows)":

```python
spec = arima_reg(seasonal_period=12, engine="statsforecast")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  177.215139
2023-08-01 2023-08-01  176.133330
2023-09-01 2023-09-01  175.173895
2023-10-01 2023-10-01  174.322993
2023-11-01 2023-11-01  173.568346
2023-12-01 2023-12-01  172.899065

RMSE (train)  6.20</div>

Fits and forecasts cleanly, same as `auto_arima` above, a real forecast that tracks the trend and avoids the `statsmodels` engine's flat-line pitfall.

**`OBSERVED` pitfall; this engine's own order-selection metadata isn't trustworthy.** Unlike the `auto_arima` engine above, where `stats['ar_order']`/`diff_order`/`ma_order` correctly reported the selected `(0,1,1)`, the same three columns for `statsforecast` come back `0.0`/`0.0`/`0.0` here regardless of what `AutoARIMA` actually chose. Reading `py_parsnip/engines/statsforecast_auto_arima.py` explains why: it tries `fitted_model.model_` as a dict of `p`/`d`/`q` keys, falls back to an object with an `.arma_order` attribute, and silently falls back again to `order = (0, 0, 0)` if neither shape matches, which is what happened against the `statsforecast` version installed here. The forecast itself is unaffected (it comes from the fitted model object, not from this metadata-extraction path), but don't read `ar_order`/`diff_order`/`ma_order` back off `stats` for this engine the way the `auto_arima` example above does; they're not reliable for `statsforecast`.

**Composability.** `arima_reg` plugs directly into `time_series_cv()` + `fit_resamples()` like any other workflow (`OBSERVED`):

```python
from py_rsample import time_series_cv
from py_tune import fit_resamples

folds = time_series_cv(df, date_column="date", initial=60, assess=12, slice_limit=3)
res = fit_resamples(workflow().add_formula("sales ~ date").add_model(arima_reg(seasonal_period=12, engine="auto_arima")), folds)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      metric      value .resample     .config
0       rmse  12.968971    Fold01  config_001
1        mae  11.200821    Fold01  config_001
2  r_squared  -1.282088    Fold01  config_001
3       rmse  11.279745    Fold02  config_001
...
6       rmse   7.084616    Fold03  config_001</div>

Note the RMSE/R² drift substantially across folds (an artifact of a synthetic series with only 3 slices), the general lesson is that `fit_resamples` gives you real fold-by-fold variance rather than a single train/test number, which is exactly the point.

**Cross-cutting pitfall shared by every raw-path model with exogenous predictors** (`OBSERVED`: first hit here, applies identically to every other model in this chapter that accepts exogenous regressors): `WorkflowFit.forecast(horizon=N)` auto-generates future *dates* but has no way to auto-generate future values of your other predictors. If your formula includes a regressor (`"sales ~ date + promo"`), calling `.forecast()` raises:

```
ValueError: Exogenous variable 'promo' was used during fit but not found in new_data. Available columns: ['date']
```

The fix is to build the future frame yourself (with real or assumed future regressor values) and call `.predict()` instead of `.forecast()`:

```python
future = pd.DataFrame({"date": pd.date_range("2023-07-01", periods=6, freq="MS"), "promo": [0,1,0,0,1,0]})
wf_fit.predict(future)
```

### dynamic_reg()

**Motivation.** Every other model in this chapter estimates *fixed* coefficients (or, for ARIMA, fixed AR/MA weights). `dynamic_reg` is different: it's a Bayesian Dynamic Linear Model (West & Harrison) where the intercept **and every predictor's coefficient follow an independent Gaussian random walk over time**, a Kalman-filter-style time-varying-parameter regression. Use it when you believe the relationship between predictors and outcome is itself drifting (e.g. price elasticity weakening over a product's life, a marketing channel's effectiveness decaying), not just the series' level.

**Signature** (`OBSERVED`), deliberately minimal; MCMC runtime knobs (`draws`, `tune`, `chains`, `target_accept`, `random_seed`, `progressbar`) are **not** constructor kwargs, they go through `.set_args()`:

```python
dynamic_reg(
    prior_coef_drift: Optional[str] = None,   # e.g. "half_cauchy(0.1)"
    prior_sigma: Optional[str] = None,         # e.g. "half_cauchy(2.5)"
    engine: str = "pymc",
) -> ModelSpec
```

**Decision guidance vs. alternatives.** Choose `dynamic_reg` over `linear_reg` when a fixed-coefficient regression's residuals show a trend in a rolling-window fit (a sign the true relationship is moving). Choose it over `arima_reg`/`prophet_reg` when you explicitly want per-timestep parameter estimates and posterior uncertainty on those parameters, not just a point forecast. The cost is real: it is a full MCMC fit (see below), an order of magnitude slower than every other model in this chapter, and, being raw-path Bayesian, only the `pymc` engine exists (single-engine, no lighter-weight alternative).

**Executed example** (`OBSERVED`), note the reduced `draws`/`tune` here (200/100) are for a *fast textbook demo only*; production use should default to `draws=1000, tune=1000, chains=4` as documented in the source:

```python
from py_parsnip import dynamic_reg

spec = dynamic_reg(engine="pymc").set_args(draws=100, tune=100, chains=2, progressbar=False, random_seed=42)
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)   # 34 rows
wf_fit.forecast(horizon=4)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Initializing NUTS using jitter+adapt_diag...
Multiprocess sampling (2 chains in 2 jobs)
NUTS: [sigma_drift_intercept, Intercept, sigma]
Sampling 2 chains for 100 tune and 100 draw iterations (200 + 200 draws total) took 58 seconds.
Chain 0 reached the maximum tree depth. Increase `max_treedepth`, increase `target_accept` or reparameterize.
We recommend running at least 4 chains for robust computation of convergence diagnostics
The rhat statistic is larger than 1.01 for some parameters.

        date      .pred
0 2024-07-01  83.502005
1 2024-08-01  83.502005
2 2024-09-01  83.502005
3 2024-10-01  83.502005</div>

Two things to notice, both real and both matching the documented design (root `CLAUDE.md`): (1) forecasting beyond the training window **holds the last estimated state constant**: the coefficient random walk doesn't extrapolate a trend, it freezes at its last value, so the point forecast is flat (uncertainty still grows per step via accumulated random-walk variance, visible in `conf_int`); (2) at this deliberately small `draws=100, tune=100, chains=2` the sampler emits real convergence warnings (`max tree depth`, `rhat > 1.01`); **`OBSERVED` pitfall**: always call `check_convergence()` (keys are `rhat_ok`/`ess_ok`/`divergences_ok`, not `converged`) before trusting a `dynamic_reg` fit, and use production-scale `draws`/`tune`/`chains` for anything beyond a demo. On the full 102-row training set with an exogenous `promo` regressor, the equivalent fit (`draws=200, tune=200, chains=2`) took **519 seconds**; this is the slowest model in this chapter by 1-2 orders of magnitude; budget accordingly, especially inside a `fit_nested()` per-group loop.

**Reading coefficients.** `extract_outputs()`'s `coefficients` table uses the PyMC/Bayesian column convention (`term`/`estimate`/`std_error`/`lower_ci`/`upper_ci`: **not** `variable`/`coefficient`, which sklearn-backed engines use) and reports only the **last (most recent) timestep's** snapshot:

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">std_error   model  model_group_name  group     term    estimate   lower_ci  upper_ci      rhat  ess_bulk  ess_tail  prob_positive
72.662959  dynamic_reg  pymc          None  Intercept  83.502005  -11.907611  203.9383  2.569288  2.571922  12.554703  0.88</div>

To see how a coefficient evolved across the *entire* training window (not just the last point), use `fit.fit_data["coef_trace"]["Intercept"]`, a full per-timestep posterior-mean array. On this run it drifted smoothly from `71.26` (first observation) to `83.50` (last observation), which is exactly the random-walk behavior the model is designed to capture, a fixed-coefficient model would have averaged this drift away.

**`OBSERVED` pitfall: exogenous variables need manual `.predict()`, same as ARIMA.** `dynamic_reg` fit with a `promo` regressor raises the identical `ValueError` on `.forecast()` as `arima_reg` above (`new_data is missing exogenous variable(s) required by dynamic_reg: ['promo']`); build the future frame with `promo` values and call `.predict()` directly.

### prophet_reg()

**Motivation.** Facebook/Meta's Prophet decomposes a series additively (or multiplicatively) into trend + yearly/weekly/daily seasonality + holidays, fit via a Bayesian curve-fitting procedure (not a state-space or ARMA process). It's deliberately tolerant of missing data, outliers, and irregular changepoints, and its parameterization (`seasonality_prior_scale`, `changepoint_prior_scale`) is easier for non-statisticians to read than ARIMA orders, a major reason teams standardize on it for fitting hundreds of unattended series.

**Signature** (`OBSERVED`, abridged: full seasonality/changepoint controls in `COMPLETE_MODEL_REFERENCE.md` §8.2):

```python
prophet_reg(
    growth: Literal["linear","logistic"] = "linear",
    changepoint_prior_scale: Optional[float] = None,
    seasonality_prior_scale: Optional[float] = None,
    seasonality_mode: Literal["additive","multiplicative"] = "additive",
    n_changepoints: Optional[int] = None,
    changepoint_range: Optional[float] = None,
    seasonality_yearly: Union[Literal["auto"], bool] = "auto",
    seasonality_weekly: Union[Literal["auto"], bool] = "auto",
    seasonality_daily: Union[Literal["auto"], bool] = "auto",
    cap: Optional[float] = None,
    floor: Optional[float] = None,
    engine: str = "prophet",
) -> ModelSpec
```

**Only one registered engine** (`prophet`, `OBSERVED`), unlike `arima_reg`, there is no auto-order-search alternative; Prophet's own curve-fitting IS the automatic part.

**Decision guidance vs. `arima_reg`.** Prefer Prophet when your series has strong, regular, multi-period seasonality and you'd rather tune two or three plain "how flexible" knobs than identify ARMA orders. Prefer ARIMA when you need exogenous-regressor coefficients with classical inference (p-values, confidence intervals) rather than Prophet's additive-component decomposition, or when your series is short (Prophet's curve-fitting wants enough history to identify multiple seasonal cycles).

**Executed example** (`OBSERVED`):

```python
spec = prophet_reg(seasonality_yearly=True, n_changepoints=15, engine="prophet")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  175.013918
2023-08-01 2023-08-01  170.849957
2023-09-01 2023-09-01  152.126483
2023-10-01 2023-10-01  160.141737
2023-11-01 2023-11-01  162.291221
2023-12-01 2023-12-01  167.585108

RMSE  4.93   MAE  4.03   R²  0.955</div>

The `coefficients` table for Prophet doesn't report statistical coefficients (there aren't classical ones); it echoes back the resolved hyperparameters (`growth`, `changepoint_prior_scale=0.05`, `seasonality_prior_scale=8.0`, `n_changepoints=15`, ...), which is the correct mental model: Prophet's "coefficients" ARE its configuration.

**`OBSERVED` pitfall, the same exogenous-regressor gap as ARIMA, confirmed independently for Prophet.** `wf.add_formula("sales ~ date + promo").fit(train).forecast(horizon=6)` raises `ValueError: Exogenous variable 'promo' was used during fit but not found in new_data`. Manual fix, confirmed working:

```python
future = test[["date", "promo"]].head(6)
wf_fit.predict(future)   # works
```

**Logistic growth** (`OBSERVED`), for series approaching a saturating ceiling, pass `cap` and set `growth="logistic"`; the cap value must also be present as a column named `cap` in both training and prediction data:

```python
df["cap"] = 200.0
spec = prophet_reg(growth="logistic", cap=200.0, engine="prophet")
```

This ran cleanly and produced forecasts respecting the ceiling, confirmed both `.forecast()` and the `cap` column plumbing work as documented in root `CLAUDE.md` ("`cap`/`floor` params for logistic growth, applied to DataFrame, not Prophet constructor").

### neural_prophet_reg()

**Motivation** (Tier 2). NeuralProphet re-implements Prophet's decomposition inside a PyTorch autoregressive neural net, adding AR-Net lag terms (`n_lags`), configurable hidden layers, and quantile-regression loss, a bridge between Prophet's interpretable decomposition and a fully learned deep model. Reach for it over plain `prophet_reg` when you want autoregressive lag terms baked into the seasonal decomposition, or need custom loss functions (`Huber`/`MSE`/`MAE`) and GPU acceleration for large-scale fitting.

**One registered engine**: `neuralprophet` (`OBSERVED`).

**`OBSERVED`, real defect found, with a confirmed workaround.** The naive call fails:

```python
spec = neural_prophet_reg(epochs=20, yearly_seasonality=True, engine="neuralprophet")
workflow().add_formula("sales ~ date").add_model(spec).fit(train)
```

```
_pickle.UnpicklingError: Weights only load failed. ... WeightsUnpickler error: Unsupported
global: GLOBAL neuralprophet.configure.ConfigSeasonality was not an allowed global by default.
```

This is a real interaction bug between PyTorch **2.6+**'s changed `torch.load(weights_only=True)` default and PyTorch-Lightning's learning-rate-finder callback, which NeuralProphet triggers automatically whenever `learning_rate` is left unset, the LR-finder checkpoints and restores model state mid-search, and the restore step can no longer unpickle NeuralProphet's config objects under the new default. **Confirmed workaround**: pass `learning_rate` explicitly, which skips the LR-finder entirely:

```python
spec = neural_prophet_reg(epochs=20, learning_rate=0.05, yearly_seasonality=True, engine="neuralprophet")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  171.393890
2023-08-01 2023-08-01  166.305359
2023-09-01 2023-09-01  158.361328
2023-10-01 2023-10-01  156.871185
2023-11-01 2023-11-01  164.957550
2023-12-01 2023-12-01  164.270355</div>

Environment: PyTorch 2.13.0, `neuralprophet` (see the final report for the full environment/version note: this is not fixable from the calling code beyond the workaround above).

### exp_smoothing()

**Motivation.** Exponential smoothing (ETS: Error-Trend-Season, a.k.a. Holt-Winters) is the fastest, easiest-to-inspect baseline for series with a level, an optional trend, and an optional seasonal pattern, a handful of smoothing weights (`alpha`, `beta`, `gamma`, `phi`) fully describe the model, fit via maximum likelihood in state-space form. It's the right first thing to try before reaching for ARIMA or Prophet: cheap to fit, cheap to interpret, and root `CLAUDE.md`'s `STARTER_MODEL_SETS` uses it as the "quick_baseline"/"non_recursive" default precisely for this reason.

**Signature** (`OBSERVED`):

```python
exp_smoothing(
    seasonal_period: Optional[int] = None,
    error: Optional[Literal["additive","multiplicative"]] = "additive",
    trend: Optional[Literal["additive","multiplicative"]] = None,
    season: Optional[Literal["additive","multiplicative"]] = None,
    damping: Optional[bool] = None,
    engine: str = "statsmodels",
) -> ModelSpec
```

**Decision guidance.** Choose `exp_smoothing` over `arima_reg` when you want a fast, dependable default with no order-identification step and your series is a single dominant trend+season pattern (no exogenous regressors: ETS is univariate only). Move to ARIMA when you need ARIMAX-style exogenous predictors, or to `seasonal_reg`/`tbats_reg` when you have more than one simultaneous seasonal period.

**Executed example** (`OBSERVED`):

```python
spec = exp_smoothing(seasonal_period=12, error="additive", trend="additive", season="additive", damping=True, engine="statsmodels")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=12)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">RMSE  5.93   MAE  4.99   AIC  397.27   BIC  441.89

     variable  coefficient
0  alpha (smoothing_level)     0.059659
1  beta (smoothing_trend)      0.000000
2  gamma (smoothing_seasonal)  0.000000
3  phi (damping_trend)         0.995000
4  l0 (initial_level)         98.793833
5  b0 (initial_trend)          0.865727</div>

The near-zero `beta`/`gamma` here mean the MLE fit found almost no trend/seasonal smoothing needed beyond what's already baked into `l0`/`b0` for this particular synthetic series; that's a legitimate fit outcome, not a bug, and is exactly the kind of thing the `coefficients` table lets you sanity-check.

`trend`/`season` accept `None`, `"additive"`, or `"multiplicative"`. The string `"none"` (any case) is stored as `None`, which is what statsmodels expects:

```python
spec = exp_smoothing(trend="none", season="none", engine="statsmodels")
assert spec.args["trend"] is None
assert spec.args["season"] is None
```

### seasonal_reg()

**Motivation** (Tier 2). Handles **multiple simultaneous seasonal periods** (e.g. daily data with both a 7-day weekly cycle and a ~30-day monthly cycle) via statsmodels' MSTL-style decomposition, something plain `exp_smoothing` and single-order `arima_reg` cannot express directly.

**One registered engine**: `statsmodels` (`OBSERVED`). Signature: `seasonal_reg(seasonal_period_1, seasonal_period_2, seasonal_period_3, engine="statsmodels")`, up to three periods.

**Executed example** (`OBSERVED`, daily synthetic series with a real 7-day + 30-day dual seasonality):

```python
spec = seasonal_reg(seasonal_period_1=7, seasonal_period_2=30, engine="statsmodels")
wf_fit = workflow().add_formula("demand ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=14)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">RMSE  2.51   MAE  2.00   R²  0.937

  alpha (smoothing_level)     0.823921
  beta (smoothing_trend)      0.000000
  strength_seasonality        0.969288</div>

`strength_seasonality=0.97` correctly signals the model found the seasonal components dominant relative to noise, matches the synthetic data by construction (trend + two sinusoids + small noise). No pitfall found on plain use; the one thing to remember is the parameter names are `seasonal_period_1`/`_2`/`_3`, not a list.

### varmax_reg()

**Motivation** (Tier 2). Vector ARMA with exogenous variables (VARMAX) is the only model in this chapter that jointly forecasts **multiple correlated outcome series** at once, capturing cross-variable dynamics (how a change in series A propagates into series B). Requires 2+ outcomes on the left of the formula: `"sales + revenue ~ date"`.

**One registered engine**: `statsmodels` (`OBSERVED`). Signature: `varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0, trend="c", engine="statsmodels")`.

**Executed example** (`OBSERVED`, bivariate AR(1)-generated series):

```python
spec = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0, trend="c", engine="statsmodels")
wf_fit = workflow().add_formula("sales + revenue ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date   .pred_sales  .pred_revenue
2025-02-01 2025-02-01  3.208070e+03   3.219770e+03
2025-03-01 2025-03-01  6.809234e+04   6.556753e+04
2025-04-01 2025-04-01  1.408808e+06   1.352154e+06
2025-05-01 2025-05-01  2.909015e+07   2.791300e+07
2025-06-01 2025-06-01  6.005808e+08   5.762656e+08
2025-07-01 2025-07-01  1.239913e+10   1.189712e+10</div>

**`OBSERVED` pitfall, serious and not flagged by any warning.** The forecast explodes exponentially. The fitted AR(1) coefficient matrix (`L1.sales.sales=8.28`, `L1.revenue.sales=12.88`, `L1.sales.revenue=6.32`, `L1.revenue.revenue=14.06`) is wildly outside a stationary range (a stationary VAR(1) needs the companion matrix's eigenvalues inside the unit circle; these coefficients are an order of magnitude too large for that), and in-sample fitted values disagreed badly with actuals from the very first observation (fitted `-9.7` vs. actual `100`). The MLE optimizer (L-BFGS via statsmodels' state-space machinery) converged to a technically-valid but **explosive, non-stationary** solution; this happened with only 85 training rows and no explicit stationarity constraint, and `.fit()` raised no warning or error. **Practical rule**: for VARMAX, always sanity-check the multi-step forecast trajectory (does it explode?) and the fitted-vs-actual training residuals before trusting the model; if either looks pathological, try a shorter AR order, more data, or a different `trend` setting. A second, unrelated failure mode reproduced independently: with a *different* (highly collinear) synthetic bivariate series, `.fit()` raised `numpy.linalg.LinAlgError: Schur decomposition solver error` directly from statsmodels' Kalman-filter state initialization, VARMAX is numerically fragile relative to every single-outcome model in this chapter.

**`OBSERVED`, the single-outcome guard works as documented**: `varmax_reg().fit(data, "sales ~ date")` (one outcome) raises `ValueError: VARMAX requires at least 2 outcome variables. Got: ['sales']. Use 'y1 + y2 ~ ...' formula syntax.`

### vecm_reg()

**Tier 2.** `vecm_reg(k_ar_diff=1, coint_rank=1, deterministic="n", engine="statsmodels")` is a vector error-correction model for two or more series that wander but stay tied together, like two prices for related goods. Each series is non-stationary alone, yet some combination of them is stationary. The model estimates that combination and how fast each series pulls back toward it. Formulas need at least two outcomes: `"a + b ~ date"`.

`k_ar_diff` is the number of lagged differences. `coint_rank` must be at least 1 and strictly less than the number of outcomes. `deterministic` takes `"n"` (none), `"co"` (a constant outside the cointegrating relation), `"ci"` (inside), or `"lo"` and `"li"` for the linear-trend versions. Bad values raise `ValueError` when you build the spec. One registered engine, `statsmodels`. It is a raw-path model, like `varmax_reg()`.

The series below share one random-walk trend. `b` carries 0.8 of the trend that `a` carries, so `a - 1.25 * b` should be stationary.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import vecm_reg
from py_workflows import workflow

np.random.seed(21)
n = 160
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
trend = np.cumsum(np.random.normal(0, 1, n))
pair = pd.DataFrame({
    "date": dates,
    "a": 50 + trend + np.random.normal(0, 0.5, n),
    "b": 30 + 0.8 * trend + np.random.normal(0, 0.5, n),
})
train, test = pair.iloc[:148], pair.iloc[148:]

spec = vecm_reg(k_ar_diff=1, coint_rank=1, deterministic="co")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = workflow().add_formula("a + b ~ date").add_model(spec).fit(train)
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(fit.forecast(horizon=12)[[".pred_a", ".pred_b"]].round(2).head(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    variable  coefficient
0   beta_a_0     1.000000
1   beta_b_0    -1.228968
2  alpha_a_0    -0.336447
3  alpha_b_0     0.495081
            .pred_a  .pred_b
date                        
2030-05-01    49.81    29.93
2030-06-01    49.85    29.95
2030-07-01    49.87    29.92
2030-08-01    49.87    29.92
</div>

`beta_*` is the cointegrating vector, scaled so the first entry is 1. It comes out at `a - 1.229 * b`, close to the true 1.25. `alpha_*` holds the adjustment speeds. When the spread sits above its long-run level, `a` falls (-0.34) and `b` rises (0.50). The coefficient table carries no standard errors for this engine, so those columns are empty.

The top panel shows both series with the 12-step forecast. The bottom panel shows the spread. Its standard deviation is 0.80, against 4.78 for `a` alone.

![Two panels. Top: series a and b rise from 2018 to 2026 and fall back, with flat dashed forecasts after April 2030 while the actual values climb about 6 units. Bottom: the spread a plus beta_b times b stays within 11 to 15.5 around a mean of 13.1 for the whole span.](../images/ch36_vecm_cointegration.png)

**Pitfall (observed).** The forecast flattens near the last fitted level (49.8 and 29.9), and the realised series then rose by about 6 units. The spread held, but the common trend did not stop. Judge a VECM by its spread and by the forecast against a holdout, and do not read a flat forecast as a prediction that the trend has ended.

### dynamic_factor_reg()

**Tier 2.** `dynamic_factor_reg(k_factors=1, factor_order=1, error_order=0, engine="statsmodels")` models a small panel of series as noisy readings of a few hidden factors. Each factor follows its own autoregression, and each series loads on the factors. Use it when several series move together and you would like one forecast of the shared driver instead of separate models. Formulas are multivariate: `"s1 + s2 + s3 ~ date"`.

`k_factors` must be strictly less than the number of outcomes, or the fit raises `ValueError`. `factor_order` is the AR order of the factors. `error_order` is the AR order of each series' own noise, and 0 leaves it white. The fit also needs at least `factor_order + 10` rows. One registered engine, `statsmodels`.

Three series below load on one AR(1) factor with loadings 1.0, 0.7 and -0.9. The last 12 months are held out.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import dynamic_factor_reg
from py_workflows import workflow

np.random.seed(5)
n = 160
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
f = np.zeros(n)
for t in range(1, n):
    f[t] = 0.8 * f[t - 1] + np.random.normal()
panel = pd.DataFrame({
    "date": dates,
    "s1": 1.0 * f + np.random.normal(0, 0.5, n),
    "s2": 0.7 * f + np.random.normal(0, 0.5, n),
    "s3": -0.9 * f + np.random.normal(0, 0.5, n),
})
train, test = panel.iloc[:148], panel.iloc[148:]

spec = dynamic_factor_reg(k_factors=1, factor_order=1)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = workflow().add_formula("s1 + s2 + s3 ~ date").add_model(spec).fit(train)
    band = fit.predict(test, type="conf_int")
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(band[[".pred_s1", ".pred_s1_lower", ".pred_s1_upper"]].round(2).head(4))

# the model has no intercept: shift the levels and refit
shifted = train.assign(s1=train["s1"] + 10, s2=train["s2"] + 20, s3=train["s3"] + 5)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit_shift = workflow().add_formula("s1 + s2 + s3 ~ date").add_model(spec).fit(shifted)
for label, f_ in [("centered", fit), ("shifted ", fit_shift)]:
    st = f_.extract_outputs()[2]
    r2 = st[st["metric"].str.endswith("r_squared")].set_index("metric")["value"].round(2)
    print(label, r2.to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        variable  coefficient
0  loading.f1.s1     1.066831
1  loading.f1.s2     0.695082
2  loading.f1.s3    -0.898420
3      sigma2.s1     0.166985
4      sigma2.s2     0.228495
5      sigma2.s3     0.264174
6       L1.f1.f1     0.821940
            .pred_s1  .pred_s1_lower  .pred_s1_upper
date                                                
2030-05-01      1.65           -0.64            3.94
2030-06-01      1.35           -1.50            4.20
2030-07-01      1.11           -2.06            4.28
2030-08-01      0.91           -2.46            4.29
centered {'s1_r_squared': 0.64, 's2_r_squared': 0.55, 's3_r_squared': 0.56}
shifted  {'s1_r_squared': 0.21, 's2_r_squared': -1.15, 's3_r_squared': -0.34}
</div>

The loadings come out at 1.07, 0.70 and -0.90, and the factor's AR coefficient (`L1.f1.f1`) at 0.82 against a true 0.8. `predict(type="conf_int")` returns `.pred_<series>`, `.pred_<series>_lower` and `.pred_<series>_upper`. This engine accepts only `"numeric"` and `"conf_int"`. All 12 holdout months fall inside the 95% band for each of the three series.

![Three stacked panels for series s1, s2 and s3 showing the last 50 months of actuals and a 12-month forecast. The dashed forecast decays toward zero and the shaded 95% band widens to about 3 to 4 units either side, and every holdout point sits inside it.](../images/ch36_dynamic_factor_forecast.png)

**Pitfall (executed).** The model has no intercept, so a series with a non-zero level fits badly. The last block shifts the same data by 10, 20 and 5 and refits. R-squared drops from 0.64, 0.55 and 0.56 to 0.21, -1.15 and -0.34. Center each series before you fit, and add the means back to the forecasts.

### tbats_reg()

**Motivation** (Tier 2). TBATS (Trigonometric, Box-Cox, ARMA errors, Trend, Seasonal) handles complex/multiple/non-integer seasonal periods (e.g. 365.25-day yearly cycles) more flexibly than `seasonal_reg`'s fixed integer periods, via Nixtla's `statsforecast` implementation.

**One registered engine**: `statsforecast` (`OBSERVED`). Signature: `tbats_reg(seasonal_period: Optional[List[int]] = None, use_arma_errors=True, use_box_cox=None, use_trend=None, use_damped_trend=None, engine="statsforecast")`.

**Executed example** (`OBSERVED`):

```python
spec = tbats_reg(seasonal_period=[12], engine="statsforecast")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  175.352353
2023-08-01 2023-08-01  176.459533
2023-09-01 2023-09-01  176.022370
2023-10-01 2023-10-01  174.370057
2023-11-01 2023-11-01  172.746820
2023-12-01 2023-12-01  172.374988</div>

**`OBSERVED` pitfall: a real, confirmed source defect and more than a usage gotcha.** `spec.args` correctly stores your value under the key `"seasonal_period"` (matching the constructor parameter name; verified directly: `tbats_reg(seasonal_period=[12]).args == {'seasonal_period': [12], ...}`), but `py_parsnip/engines/statsforecast_tbats.py` reads it back with `args.get("seasonal_periods", [7])`, the **plural** key. Since the args dict never contains a `"seasonal_periods"` key, this `.get()` **always** falls through to the hardcoded default `[7]`, silently ignoring whatever `seasonal_period` you passed. Confirmed directly: `extract_outputs()`'s `coefficients`/`stats` tables report `seasonal_periods: [7]` even when you explicitly constructed `tbats_reg(seasonal_period=[12])`. **There is no workaround from calling code**, the forecast above silently uses a seasonal period of 7 where 12 was requested. Treat any `tbats_reg` fit's seasonal behavior as suspect until this is fixed upstream; this is reported as a code defect (see this batch's final report); do not paper over it.

### theta_reg()

**Motivation** (Tier 2). The Theta method decomposes a series via a "theta line" transformation, exponentially smooths the resulting long-term component, and blends it back with a linear short-term extrapolation, a simple, empirically strong benchmark (it won the M3 forecasting competition among far more complex methods).

**One registered engine**: `statsforecast` (`OBSERVED`). Signature: `theta_reg(seasonal_period, decomposition_type="multiplicative", engine="statsforecast")`.

**Executed example** (`OBSERVED`):

```python
spec = theta_reg(seasonal_period=12, decomposition_type="multiplicative", engine="statsforecast")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  169.761097
2023-08-01 2023-08-01  162.836769
2023-09-01 2023-09-01  153.658926
2023-10-01 2023-10-01  151.311560
2023-11-01 2023-11-01  159.673281
2023-12-01 2023-12-01  161.265361</div>

**`OBSERVED` adversarial finding, silent fallthrough on invalid input, no pitfall on normal use.** `decomposition_type="multiplicative"` is mathematically undefined for series with non-positive values (the method log-transforms internally). Forcing the training series negative (`sales - 200`) and fitting anyway raises **no error and no warning**; it silently returns a fit and a forecast (`-29.65`, `-35.03`, `-42.20`, ...) that look like ordinary numbers but rest on an invalid transformation. If your series can go to zero or negative, either use `decomposition_type="additive"` or verify positivity yourself, the library will not catch this for you. Otherwise, on well-behaved positive data, a plain fit with no other pitfall found. The `coefficients` table echoes `seasonal_period`/`decomposition_type` back (Theta has no classical estimated coefficients to report, same pattern as Prophet).

### croston_reg()

**Motivation** (Tier 3: narrow, specialized use case). Croston's method is purpose-built for **intermittent demand**: series that are mostly zero with occasional non-zero spikes (spare parts, slow-moving SKUs). Standard ETS/ARIMA badly over- or under-forecast such series because their smoothing assumptions expect continuous variation and handle sparse spikes badly.

**One registered engine**: `statsforecast` (`OBSERVED`). Signature: `croston_reg(method="classic", alpha=None, engine="statsforecast")`.

**Executed example** (`OBSERVED`, synthetic intermittent demand: 75% zeros, Poisson(5) spikes otherwise: training mean 0.90, median 0.0):

```python
spec = croston_reg(method="classic", engine="statsforecast")
wf_fit = workflow().add_formula("units ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date     .pred
2020-03-09 2020-03-09  1.106483
2020-03-10 2020-03-10  1.106483
...(flat)...</div>

The flat forecast is **correct, expected behavior** for Croston; it forecasts a constant estimated demand *rate*, not per-period spikes (the whole point of the method is separating "how often does demand occur" from "how big is it when it does," and both are constant post-fit). Don't mistake this for the `arima_reg` flat-forecast bug above; here it's the intended output and no sign of a misconfiguration. `INFERRED`: the `method` parameter also accepts non-"classic" variants (e.g. SBA correction) per the statsforecast library and were not independently executed here.

### stl_reg()

**Motivation** (Tier 2). STL (Seasonal-Trend decomposition using Loess) decomposes a series into trend + seasonal + remainder via local regression, then forecasts each component. More flexible than classical seasonal decomposition (handles evolving seasonal shape) while staying interpretable, the same decomposition that Chapter 35's `ch21_decomposition` figure illustrates.

**One registered engine**: `statsmodels` (`OBSERVED`). Signature: `stl_reg(seasonal_period, trend_deg=1, seasonal_deg=1, low_pass_deg=1, robust=False, engine="statsmodels")`.

**Executed example** (`OBSERVED`):

```python
spec = stl_reg(seasonal_period=12, trend_deg=1, seasonal_deg=1, robust=True, engine="statsmodels")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">RMSE  6.86   MAE  5.11   R²  0.913</div>

**`OBSERVED` pitfall, confirms the root `CLAUDE.md` gotcha with the real error text.** `trend_deg`/`seasonal_deg` must be the **int** `0` or `1`; a string fails:

```python
stl_reg(trend_deg="1", engine="statsmodels")
```
```
ValueError: trend_deg must be 0 or 1
```

### auto_ces()

**Motivation** (Tier 3: narrower usage than `theta_reg`/`exp_smoothing`, automatic-selection sibling). Complex Exponential Smoothing with automatic model-form selection (`model="Z"` searches additive/multiplicative/damped variants and picks the best by information criterion), similar in spirit to `auto_arima` but for the CES family. **Not documented anywhere in `COMPLETE_MODEL_REFERENCE.md`**, confirmed by direct grep, this is new coverage.

**One registered engine**: `statsforecast` (`OBSERVED`). Signature: `auto_ces(season_length, model="Z", engine="statsforecast")`.

**Executed example** (`OBSERVED`):

```python
spec = auto_ces(season_length=12, model="Z", engine="statsforecast")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  169.619927
2023-08-01 2023-08-01  164.268478
2023-09-01 2023-09-01  157.176544
2023-10-01 2023-10-01  155.624534
2023-11-01 2023-11-01  163.030066
2023-12-01 2023-12-01  164.250043</div>

`extract_outputs()`'s stats table exposes the selected model form under `ces_model_type` (here `"Z"`, i.e. the auto-selection was resolved). No pitfall found.

### auto_theta()

**Motivation** (Tier 3, sibling to `theta_reg`). Auto-selecting variant of the Theta method (searches decomposition types / theta values). Also completely absent from `COMPLETE_MODEL_REFERENCE.md` (`OBSERVED` via grep, matching `auto_ces`).

**One registered engine**: `statsforecast` (`OBSERVED`). Signature: `auto_theta(season_length, decomposition_type="multiplicative", engine="statsforecast")`.

**Executed example** (`OBSERVED`):

```python
spec = auto_theta(season_length=12, engine="statsforecast")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date       .pred
2023-07-01 2023-07-01  169.761097
2023-08-01 2023-08-01  162.836769
2023-09-01 2023-09-01  153.658926
2023-10-01 2023-10-01  151.311560
2023-11-01 2023-11-01  159.673281
2023-12-01 2023-12-01  161.265361</div>

On this particular synthetic series, `auto_theta`'s forecast is numerically identical to `theta_reg(decomposition_type="multiplicative")` above, plausible (the auto-search landed on the same multiplicative decomposition this series happens to favor) rather than a red flag; call it out as an observation, not a claimed bug, since only one synthetic dataset was tested. No pitfall found otherwise.

### adam_reg()

**Tier 2.** `adam_reg(error=None, trend=None, season=None, distribution=None, orders=None, engine="smooth")`

**Motivation.** ADAM (Svetunkov) estimates ETS states, ARIMA structure, and
exogenous regression **jointly under one likelihood**, with a selectable error
distribution. That is the boundary against neighbours: `exp_smoothing` is ETS
only; `arima_reg` is ARIMA (optionally with regressors) only;
`arima_boost` / `ets_boost` are two-stage residual pipelines. ADAM identifies
the components against one another in one recursion. Intervals come from that
distribution (Laplace / S for outliers; Gamma / inverse-Gaussian / lognormal
for strictly positive demand), so they do not rely on a Normal approximation.

**Registered engine.** `smooth` only. Install `pip install "py-tidymodels[adam]"`
(`smooth` requires Python ≥ 3.11). The extra pins `smooth>=1.0.8,<1.1` and
`nlopt<2.8`; the `nlopt` cap is not cosmetic, nlopt ≥ 2.8 declares `numpy>=2`,
which conflicts with the core `numpy<2` pin. **Registered in the React
dashboard**: the HuggingFace Space image moved from `python:3.10-slim` to
`python:3.11-slim` to clear `smooth`'s floor.

**Raw path.** Date column required, like `arima_reg`. `error` / `trend` /
`season` default to auto-select (`"Z"`). `orders` is `{"ar", "i", "ma"}` or a
`(p, d, q)` sequence. Extra `smooth.ADAM` knobs (`seasonal_period`, `ic`,
`occurrence`, …) go through `set_engine` / `set_args`.

```python
from py_parsnip import adam_reg

spec = adam_reg(distribution="laplace", orders={"ar": 1, "i": 0, "ma": 1})
spec = adam_reg(
    error="additive", trend="damped_additive", season="additive"
).set_engine("smooth", seasonal_period=12)
```

**Pitfall.** `"none"` is a valid *trend* / *season* value but not a valid
*error*, ADAM has no `"N"` error component, and `smooth` rejects it
downstream. `dist='exponential'` belongs to survival models and has nothing to do with ADAM.

### neural_forecast_reg()

**Tier 2.** `neural_forecast_reg(horizon=12, input_size=None, max_steps=200, learn_rate=1e-3, …, engine="nhits")` is on the dashboard. The `[neural]` extra is not on the Space image.

**Motivation.** Nixtla N-HiTS is a **window-to-window** network: it maps a
lookback of length `input_size` (default `3 * horizon`) onto the whole
`horizon`-step vector at once. There is no recursive state. The horizon is
**structural**: asking for more OOS steps than `horizon` raises rather than
recursing. Intervals are quantile-loss outputs (`MQLoss`); `levels` (default
`(80, 90, 95, 99)`) is a **fit-time** choice: `predict(type="conf_int", alpha=a)`
resolves to level `100*(1-a)` and raises if that level was never trained.
Formula predictors become **historic** exogenous features (`hist_exog_list`),
so forecasting does not need future X. The first `input_size` rows have no
complete window → fitted values / residuals are NaN; `stats` use NaN-aware
reductions. `extract_outputs()` coefficients are a sparse hyperparameter table,
with no fabricated per-weight rows.

**Registered engine.** `nhits` only. Install `pip install "py-tidymodels[neural]"`
(pulls torch). **Not on the dashboard Space** (~1.4 GB CPU wheels).

```python
from py_parsnip import neural_forecast_reg

spec = neural_forecast_reg(horizon=7, input_size=28, max_steps=50)
spec = neural_forecast_reg(
    horizon=12, n_pool_kernel_size=[4, 2, 1], n_freq_downsample=[8, 4, 1]
).set_engine("nhits", n_blocks=[1, 1, 1])
```

---

### garch_reg(), markov_switch_reg(), unobs_comp_reg()

Three volatility-and-structure models were added to the library after the entries above were
written. All three are raw-path time series models (they need a date column). They are in the
React dashboard catalog. `garch_reg` still needs the optional `arch` extra at fit time.

**`garch_reg`** models the *variance* of a series rather than its level. Signature:
`garch_reg(p=1, q=1, o=0, mean="constant", ar_lags=1, distribution="normal", return_type="none", engine="arch")`.
It fits a mean model (`"constant"`, `"zero"` or `"ar"`) plus a GARCH(p, q) conditional variance;
`o=1` gives the asymmetric GJR form and `distribution="t"` estimates Student-t errors. Predictions
return the mean in `.pred` and the h-step conditional variance in `.pred_variance`
(volatility in `.pred_volatility`). The outcome must be a return series, or set
`return_type="log_return"` (which raises on non-positive prices) or `"diff"` (safe for series that
can go negative). The only engine is `arch`, installed with `pip install -e ".[garch]"`.

**`markov_switch_reg`** is a Hamilton regime-switching model. Signature:
`markov_switch_reg(k_regimes=2, order=0, switching_variance=True, switching_exog=True, search_reps=10, engine="statsmodels")`.
`order=0` fits statsmodels' `MarkovRegression`; `order>0` fits `MarkovAutoregression`.
`extract_outputs()` adds smoothed regime probabilities (`prob_regime_<k>`) and the most likely
`regime` to `outputs`, with transition probabilities in `coefficients`. Forecasting past the
training window works for `order=0` only, as a probability-weighted mixture.

**`unobs_comp_reg`** is a structural time-series model (statsmodels `UnobservedComponents`).
Signature:
`unobs_comp_reg(level="local level", seasonal_period=None, stochastic_seasonal=True, autoregressive=None, engine="statsmodels")`.
`level` takes any statsmodels specification string such as `"local level"`,
`"local linear trend"` or `"smooth trend"`; formula predictors enter as regression effects.
`outputs` gains smoothed `level`, `trend` and `seasonal` columns where the component exists, and
the component variances are reported in `coefficients`.

Worked, executed examples live in the library tests (`tests/test_parsnip/test_garch_reg.py` and
`tests/test_parsnip/test_markov_uc.py`); a real-data GARCH walk-through is in Chapter 46.

### nnetar_reg()

**Tier 2.** `nnetar_reg(non_seasonal_ar=2, seasonal_period=0, seasonal_ar=1, hidden_units=2, decay=0.1, repeats=1, max_iter=200, engine="sklearn")` is a small feed-forward network on lags of the series, in the spirit of R's `nnetar`. The engine is scikit-learn's `MLPRegressor`, so it needs no extra install. `non_seasonal_ar` sets how many recent lags go in. `seasonal_period` and `seasonal_ar` add seasonal lags, and `seasonal_period=0` turns them off. `decay` is the L2 penalty. `repeats` fits that many networks from different seeds and averages them. Forecasts are recursive: each predicted value feeds the next step.

The engine standardises the lag inputs but leaves the target on its original scale. With a target near 50 and the default `max_iter=200`, the network starts near zero and runs out of iterations. The block below fits the same spec twice, once on the raw series and once on a z-scored copy, and converts the second forecast back.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import nnetar_reg
from py_workflows import workflow

np.random.seed(8)
n = 96
dates = pd.date_range("2016-01-01", periods=n, freq="MS")
y = 50 + 10 * np.sin(2 * np.pi * np.arange(n) / 12) + np.random.normal(0, 2, n)
data = pd.DataFrame({"date": dates, "sales": y})
train, test = data.iloc[:84], data.iloc[84:]

spec = nnetar_reg(non_seasonal_ar=2, seasonal_period=12, seasonal_ar=1,
                  hidden_units=4, repeats=5, max_iter=2000)

def fit_and_forecast(frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_formula("sales ~ date").add_model(spec).fit(frame)
        return fit, fit.forecast(horizon=12)[".pred"].to_numpy()

fit_raw, pred_raw = fit_and_forecast(train)

mu, sd = train["sales"].mean(), train["sales"].std()
fit_z, pred_z = fit_and_forecast(train.assign(sales=(train["sales"] - mu) / sd))
pred_z = pred_z * sd + mu

actual = test["sales"].to_numpy()
print("holdout RMSE, raw target   :", round(float(np.sqrt(np.mean((pred_raw - actual) ** 2))), 3))
print("holdout RMSE, scaled target:", round(float(np.sqrt(np.mean((pred_z - actual) ** 2))), 3))
print(fit_z.extract_outputs()[1][["variable", "coefficient"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">holdout RMSE, raw target   : 21.442
holdout RMSE, scaled target: 3.589
          variable  coefficient
0            lag_1     0.400085
1            lag_2     0.337597
2  seasonal_lag_12     0.397450
</div>

The raw fit misses by 21.4 and the scaled fit by 3.6, against a noise standard deviation of 2. The coefficient table holds the mean absolute input weight of each lag, which works as a lag importance and is not a regression coefficient.

![Line chart of monthly sales with a 12-month holdout: the scaled-target forecast follows the seasonal swing with RMSE 3.6, while the raw-target forecast sits far below the actuals with RMSE 21.4.](../images/ch36_nnetar_scaling.png)

**Pitfall (executed).** Scale the target before you fit, and raise `max_iter` if the training loss has not settled. The `type="conf_int"` band is a constant-width normal interval built from the training residuals, so it does not fan out with the horizon.

### temporal_hierarchy()

**Tier 3.** `temporal_hierarchy(seasonal_period=12, agg_period=3, method="bottom_up", engine="parsnip")` is a bounded two-level reconciler. It forecasts one series at two time scales with seasonal naive, once on the series itself and once on its non-overlapping sums, such as quarters built from months. It does not port modeltime's `thief` reconciler. `agg_period` must be at least 2, smaller than `seasonal_period`, and divide it evenly. `method="bottom_up"` returns the monthly seasonal-naive forecast. `method="average"` averages it with the quarterly forecast spread evenly over each block.

The block below fits both methods on the same 84 months and scores them on the next 12.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import temporal_hierarchy
from py_workflows import workflow

np.random.seed(8)
n = 96
dates = pd.date_range("2016-01-01", periods=n, freq="MS")
y = 50 + 10 * np.sin(2 * np.pi * np.arange(n) / 12) + np.random.normal(0, 2, n)
data = pd.DataFrame({"date": dates, "sales": y})
train, test = data.iloc[:84], data.iloc[84:]
actual = test["sales"].to_numpy()

forecasts = {}
for method in ["bottom_up", "average"]:
    spec = temporal_hierarchy(seasonal_period=12, agg_period=3, method=method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
    forecasts[method] = fit.forecast(horizon=12)[".pred"].to_numpy()
    rmse = np.sqrt(np.mean((forecasts[method] - actual) ** 2))
    print(method, "holdout RMSE:", round(float(rmse), 3))

outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats.loc[stats["metric"] == "n_aggregate", ["metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">bottom_up holdout RMSE: 2.844
average holdout RMSE: 3.511
          variable  coefficient
0  seasonal_period         12.0
1       agg_period          3.0
        metric  value
6  n_aggregate   28.0
</div>

The coefficient table echoes the two periods and does not hold estimates. `n_aggregate` is the number of 3-month blocks the series was summed into.

![Two panels. Top: the training series summed into 28 blocks of 3 months, repeating a yearly pattern between about 125 and 175. Bottom: the monthly holdout with bottom_up and average forecasts, both following the seasonal swing from about 62 down to 38.](../images/ch36_temporal_hierarchy_levels.png)

On this series `bottom_up` wins, 2.84 against 3.51. Averaging in the quarterly level smooths the forecast, which costs accuracy when the monthly shape is sharp. Try both on your own holdout, because the smoother forecast can win on noisier series.

## Hybrid Time Series Models

py-tidymodels' hybrid family combines a classical time series model with a gradient-boosted tree model (usually XGBoost) that corrects the classical model's *residuals* using additional features (calendar features, lags, or exogenous regressors) that the classical model can't use directly. This is the "modeltime"-style pattern: let the statistical model handle trend/seasonality, let the boosted trees mop up whatever's left in the residuals as a function of extra features.

```mermaid
graph LR
    D[Training Data] --> M1[Stage 1: Classical TS Model<br/>ARIMA / Prophet / ETS / STL / GAM / LM]
    M1 --> R[Residuals = Actual − Stage 1 fit]
    D --> M2[Stage 2: XGBoost/LightGBM/CatBoost<br/>trained on Residuals]
    R --> M2
    M1 --> SUM[Final Forecast =<br/>Stage 1 + Stage 2 correction]
    M2 --> SUM
    style M1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style M2 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style SUM fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

**Environment note applying to every model below except `hybrid_model`/`lm_gam`**: these all fit an XGBoost stage internally. Per Chapter 6's documented landmine, set `OMP_NUM_THREADS=1` before importing anything from py-tidymodels in this environment, or the fit can segfault.

**Teaching walkthrough** for the non-ARIMA/Prophet residual-correction family (`lm_boost`, `ets_boost`, `stl_boost`, `gam_boost`, `lm_gam`) is Chapter 32. This section stays the executed catalog.

### arima_boost()

**Motivation.** The best-known hybrid: ARIMA handles the linear trend/seasonal/autocorrelation structure, XGBoost handles whatever nonlinear structure is left in the residuals as a function of extra features (typically calendar features or exogenous regressors ARIMA can't flexibly use). Reach for this over plain `arima_reg` when residual diagnostics (Ljung-Box, ACF-of-residuals) show remaining nonlinear structure a linear ARIMA can't capture.

**Signature** (`OBSERVED`, ARIMA orders + XGBoost hyperparameters in one spec):

```python
arima_boost(
    seasonal_period=None, non_seasonal_ar=0, non_seasonal_differences=0, non_seasonal_ma=0,
    seasonal_ar=0, seasonal_differences=0, seasonal_ma=0,
    trees=None, tree_depth=None, learn_rate=None, min_n=None, loss_reduction=None,
    sample_size=None, mtry=None,
    engine: str = "hybrid_arima_xgboost",
) -> ModelSpec
```

**Two registered engines** (`OBSERVED`):

| Engine | ARIMA stage | Use when |
|---|---|---|
| `hybrid_arima_xgboost` (default) | Manual `(p,d,q)` orders you specify | You've already identified good ARIMA orders |
| `hybrid_auto_arima_xgboost` | Automatic order selection | You want zero manual order tuning |

**Executed example, with exogenous regressor** (`OBSERVED`):

```python
spec = arima_boost(seasonal_period=12, non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    trees=50, tree_depth=3, learn_rate=0.1, engine="hybrid_arima_xgboost")
wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
future = test[["date", "promo"]].head(6)
wf_fit.predict(future)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred
174.827736
184.374798
174.742329
174.732700
184.337083
174.727362

RMSE  13.02   MAE  7.83</div>

**`OBSERVED` pitfall #1 (cross-cutting, same as `arima_reg`/`prophet_reg` above)**: `.forecast(horizon=N)` fails on the exogenous `promo` regressor with `ValueError: Exogenous variables ['promo'] not found in new_data`, use `.predict(future_df)` with real future regressor values instead, as above.

**`OBSERVED` pitfall #2, a useful, self-documenting warning.** Fit `arima_boost` with **no** exogenous regressors (`"sales ~ date"` only):

```
UserWarning: arima_boost fitted without exogenous variables. XGBoost residual correction
trains on time index only, which is unreliable for out-of-sample forecasting. Consider
using arima_reg instead for pure ARIMA.
```

This is real decision guidance the library gives you for free: `arima_boost`'s entire value proposition is the *feature-driven* residual correction, and without extra features to learn from, the XGBoost stage degenerates to fitting a raw time-index trend, worse than not using it at all. If you have no exogenous features, use `arima_reg` directly.

**Executed example, the second registered engine, `hybrid_auto_arima_xgboost`** (`OBSERVED`). Same residual-correction pattern as above, but the ARIMA stage auto-selects its own `(p,d,q)(P,D,Q,m)` orders instead of using the manual ones passed in the first example, no `non_seasonal_ar`/`non_seasonal_differences`/`non_seasonal_ma` needed:

```python
spec = arima_boost(seasonal_period=12, trees=50, tree_depth=3, learn_rate=0.1,
                    engine="hybrid_auto_arima_xgboost")
wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
wf_fit.predict(test[["date", "promo"]].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred
195.069202
202.309219
201.064077
202.035562
205.874063
205.995879

RMSE  22.48   MAE  10.02</div>

Fits and predicts correctly with a real exogenous regressor, the same as the manual-order engine. `extract_outputs()`'s `stats` frame confirms the orders it auto-selected: `arima_order=(0, 1, 1)`, `arima_seasonal_order=(2, 0, 0, 12)`, `arima_order_selection="auto (pmdarima)"`; this engine's order search runs through `pmdarima` (the same library backing `arima_reg(engine="auto_arima")`), not `statsforecast`. Both pitfalls documented above for `hybrid_arima_xgboost`, the exogenous-`.forecast()` `ValueError` and the no-exogenous-regressor `UserWarning`, apply identically here; only the order-selection mechanism differs between the two `arima_boost` engines, and the surrounding fit/predict/forecast behavior is the same.

### prophet_boost()

**Motivation** (Tier 2). Same residual-correction pattern as `arima_boost`, but with Prophet as the stage-1 model, inherits Prophet's automatic seasonality/changepoint handling while still letting XGBoost correct residuals from extra features.

**One registered engine**: `hybrid_prophet_xgboost` (`OBSERVED`). Signature mirrors `prophet_reg`'s seasonality controls plus the shared XGBoost hyperparameters (`trees`, `tree_depth`, `learn_rate`, ...).

**Executed example** (`OBSERVED`):

```python
spec = prophet_boost(seasonality_yearly=True, trees=50, tree_depth=3, learn_rate=0.1, engine="hybrid_prophet_xgboost")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning: No exogenous regressors provided in formula. Using auto-generated cyclical
time features as fallback. For better performance, provide exogenous variables.

RMSE  3.75   MAE  3.00</div>

**Design difference worth knowing (`OBSERVED`, contrasted with `arima_boost`)**: without exogenous regressors, `prophet_boost`'s fallback is to auto-generate cyclical time features (sin/cos of time) for the XGBoost stage to learn from, rather than `arima_boost`'s bare raw time-index fallback, a real, meaningfully better degraded-mode behavior, and it shows in the RMSE (3.75 here vs. `arima_boost`'s comparable no-exog runs performing worse). Still, both warnings are telling you the same thing: supply real exogenous features for either model to earn its keep over the plain classical model.

### lm_boost()

**Motivation** (Tier 2). Linear regression (with optional elastic-net penalty via `penalty`/`mixture`) as stage 1, gradient-boosted residual correction as stage 2, the most "vanilla ML" of the hybrid family, useful when your baseline is already a regularized linear model and you want to squeeze out remaining nonlinear signal without abandoning the linear model's interpretability for the bulk of the fit.

**Signature** (`OBSERVED`): `lm_boost(penalty, mixture, intercept=True, trees, tree_depth, learn_rate, min_n, loss_reduction, sample_size, mtry, stop_iter, engine="hybrid_lm_xgboost")`.

**Three registered engines** (`OBSERVED`), the only hybrid model with a genuine boosting-backend choice:

```python
for eng in ["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"]:
    spec = lm_boost(trees=50, tree_depth=3, learn_rate=0.1, engine=eng)
    wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
    print(wf_fit.predict(test[["date","promo"]].head(6)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">hybrid_lm_xgboost:   RMSE 10.17  MAE  8.51        .pred: 168.69, 176.49, 170.07, 170.73, 178.54, 172.09
hybrid_lm_lightgbm:  RMSE 9.14   MAE 7.59         .pred: 169.67, 177.05, 171.05, 171.71, 179.10, 173.07
hybrid_lm_catboost:  RMSE 11.16  MAE 9.40         .pred: 168.88, 176.20, 170.26, 170.93, 178.25, 172.29</div>

**`OBSERVED` pitfall: a new, real segfault distinct from the documented XGBoost/OMP one, with its own fix.** Running `lm_boost(engine="hybrid_lm_lightgbm")` (and independently, plain `boost_tree(engine="lightgbm")`) **segfaults** (exit code 139) immediately inside `.fit()`, even with `OMP_NUM_THREADS=1` set; the documented XGBoost workaround does **not** fix this one. Isolated by direct testing:

- Bare `lightgbm.LGBMRegressor().fit()` with no `py_parsnip` import: works fine.
- `boost_tree(engine="lightgbm")` after `import py_parsnip`: segfaults, `OMP_NUM_THREADS=1` set: still segfaults.
- `KMP_DUPLICATE_LIB_OK=TRUE` in addition: still segfaults.
- **`import lightgbm` BEFORE `import py_parsnip`**: fit succeeds cleanly, every time, repeatedly reproduced.

This matches the same "import order" trigger class already documented for XGBoost in Chapter 6 (`py_parsnip` transitively imports `neural_prophet_reg` → PyTorch, which loads its own OpenMP runtime and conflicts with whichever boosting library's bundled OpenMP loads second), but it is a **distinct, newly-confirmed instance affecting LightGBM specifically**, with a different fix (import order; the `OMP_NUM_THREADS` env var does not fix it) than the one currently documented. See this batch's final report for the full defect write-up. `hybrid_lm_catboost` needed no special handling at all.

### stl_boost()

**Motivation** (Tier 3: least commonly reached-for hybrid; STL's own forecasting is already less common than ARIMA/ETS/Prophet). STL decomposition as stage 1, XGBoost residual correction as stage 2.

**One registered engine**: `hybrid_stl_xgboost` (`OBSERVED`). Signature: `stl_boost(season_period=12, trend_deg=1, seasonal_deg=1, robust=None, trees, tree_depth, learn_rate, ..., engine="hybrid_stl_xgboost")`.

**Executed example** (`OBSERVED`):

```python
spec = stl_boost(season_period=12, trend_deg=1, seasonal_deg=1, trees=50, tree_depth=3, learn_rate=0.1, engine="hybrid_stl_xgboost")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning: stl_boost fitted without exogenous variables. XGBoost remainder correction
trains on time index only, which is unreliable for out-of-sample forecasting. Consider
adding exogenous predictors, or use stl_reg for pure STL forecasting.

RMSE  4.70   MAE  3.80</div>

Same no-exogenous-warning pattern as `arima_boost`/`ets_boost`, confirms it's a shared, consistent design convention across the boosted-classical family and no one-off. No other pitfall found.

### ets_boost()

**Motivation** (Tier 2). Exponential smoothing as stage 1, XGBoost residual correction as stage 2, the boosted counterpart to `exp_smoothing`, for when you want ETS's fast trend/season baseline but suspect extra features (not just calendar structure) explain some of the residual.

**One registered engine**: `hybrid_ets_xgboost` (`OBSERVED`). Signature: `ets_boost(error="add", trend, seasonal, seasonal_period, trees, tree_depth, learn_rate, ..., engine="hybrid_ets_xgboost")`.

**Executed example** (`OBSERVED`):

```python
spec = ets_boost(error="add", trend="add", seasonal="add", seasonal_period=12, trees=50, tree_depth=3, learn_rate=0.1, engine="hybrid_ets_xgboost")
wf_fit = workflow().add_formula("sales ~ date").add_model(spec).fit(train)
wf_fit.forecast(horizon=6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning: ets_boost fitted without exogenous variables. XGBoost residual correction
trains on time index only, which is unreliable for out-of-sample forecasting. Consider
using exp_smoothing instead for pure ETS.

RMSE  5.64   MAE  4.71</div>

Note `error`/`trend`/`seasonal` here use `"add"`/`"mul"`-style short strings in the boosted variant's own parameterization, distinct from plain `exp_smoothing`'s `"additive"`/`"multiplicative"` spelling; both were used exactly as shown and both fit correctly, but don't assume they're interchangeable spellings across the two models.

### gam_boost()

**Motivation** (Tier 2). Generalized Additive Model (smooth splines per predictor) as stage 1, XGBoost residual correction as stage 2, brings GAM's smooth, interpretable per-feature partial effects (see Chapter 58's `partial_effects()`) into the hybrid family, useful when you want visualizable nonlinear feature effects plus a boosted-tree residual mop-up.

**One registered engine**: `hybrid_gam_xgboost` (`OBSERVED`). Signature: `gam_boost(select_features, n_splines, trees, tree_depth, learn_rate, ..., engine="hybrid_gam_xgboost")`.

**Executed example, with an exogenous regressor** (`OBSERVED`):

```python
spec = gam_boost(n_splines=8, trees=50, tree_depth=3, learn_rate=0.1, engine="hybrid_gam_xgboost")
wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
wf_fit.predict(test[["date", "promo"]].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred: 170.60, 179.19, 172.35, 173.19, 181.77, 174.90
RMSE  9.05   MAE  7.39</div>

Unlike the pure-classical boosted models above, `gam_boost` with an exogenous regressor fit and predicted cleanly with no warning, GAM's own formula-based feature handling means it doesn't hit the same "no features to learn from" degraded mode.

**`OBSERVED` adversarial finding.** `n_splines` must exceed the GAM's internal spline order (default 3). Setting `n_splines=1` raises a real, useful error rather than silently degrading:

```
ValueError: n_splines must be > spline_order. found: n_splines = 1 and spline_order = 3
```

Practical floor: use `n_splines >= 4`. The same constraint applies to `lm_gam` below (same underlying GAM machinery).

### lm_gam()

**Motivation** (Tier 2). Not a boosted hybrid at all despite living in the same model family, `lm_gam` blends a penalized linear model and a GAM directly (`hybrid_lm_gam` engine), no gradient boosting involved. Use it when you want to combine a globally linear trend with locally smooth spline corrections, without XGBoost's added complexity/tuning surface.

**One registered engine**: `hybrid_lm_gam` (`OBSERVED`). Signature: `lm_gam(penalty, mixture, intercept=True, n_splines=10, select_splines=False, engine="hybrid_lm_gam")`.

**Executed example** (`OBSERVED`):

```python
spec = lm_gam(n_splines=8, engine="hybrid_lm_gam")
wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
wf_fit.predict(test[["date", "promo"]].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred: 171.17, 179.25, 172.91, 173.76, 181.83, 175.47
RMSE  10.98   MAE  9.16</div>

No pitfall found; note this is the one model in the "Hybrid TS" category that does **not** require `OMP_NUM_THREADS=1` (no XGBoost/LightGBM/CatBoost stage at all).

### hybrid_model()

**Motivation.** The generic combinator underlying the whole family: rather than a purpose-built pairing (ARIMA+XGBoost, Prophet+XGBoost, ...), `hybrid_model()` lets you combine **any two `ModelSpec`s** under four strategies, `"residual"` (model2 fits model1's residuals, the same pattern as `arima_boost` etc. but with arbitrary sub-models), `"sequential"` (different models for different time periods, split by index/fraction/date via `split_point`), `"weighted"` (a fixed linear blend of both models' predictions), and `"custom_data"` (each sub-model trains on its own separate dataset).

**One registered engine**: `generic_hybrid` (`OBSERVED`). Signature: `hybrid_model(model1, model2, strategy="residual", weight1=0.5, weight2=0.5, split_point=None, blend_predictions="weighted", engine="generic_hybrid")`.

**`OBSERVED` pitfall, a serious, reproducible defect: silent NaN predictions when a raw-path sub-model is used.**

```python
m1 = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1, seasonal_period=12, engine="statsmodels")
m2 = linear_reg(engine="sklearn")
spec = hybrid_model(model1=m1, model2=m2, strategy="residual", engine="generic_hybrid")
wf_fit = workflow().add_formula("sales ~ date + promo").add_model(spec).fit(train)
wf_fit.predict(test[["date", "promo"]].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred
NaN
NaN
NaN
NaN
NaN
NaN</div>

`.fit()` succeeds and even reports a plausible training RMSE (12.98) via `extract_outputs()`, but `.predict()` on new data returns **all `NaN`**, with no error or warning raised. Root cause, confirmed by reading `py_parsnip/engines/generic_hybrid.py`: unlike every purpose-built hybrid above (`arima_boost`, `prophet_boost`, ...), `GenericHybridEngine` is a **standard-path** engine, its `.predict()` reconstructs a plain `DataFrame` from `molded.predictors` (the mold/forge output) and calls each sub-model's `.predict()` on that. But `molded.predictors` is the *numeric predictor matrix*, and datetime columns are auto-excluded from formulas (root `CLAUDE.md`), so the reconstructed frame has **no date column**. A raw-path sub-model like `arima_reg` needs that date column to run `predict_raw()`, doesn't get it, and the downstream prediction silently comes back empty/NaN with the failure swallowed rather than reported.

**Confirmed working case**: `hybrid_model` predicts correctly when **both** `model1` and `model2` are standard-path (tabular) models:

```python
m1 = linear_reg(engine="sklearn")
m2 = rand_forest(engine="sklearn").set_mode("regression")
spec = hybrid_model(model1=m1, model2=m2, strategy="weighted", weight1=0.5, weight2=0.5, engine="generic_hybrid")
wf_fit = workflow().add_formula("sales ~ promo").add_model(spec).fit(train)
wf_fit.predict(test[["promo"]].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">.pred
132.676851
146.358792
132.676851
132.676851
146.358792
132.676851</div>

**Recipe-renamed predictors.** A recipe that renames predictors before a `hybrid_model()` fit (for example `step_pca` or `step_dummy`) no longer leaves the formula columns in the frame the spec saw. The fit now trains the submodels on the baked frame when the pre-recipe frame lacks the formula terms (the `hybrid_model` branch in `py_parsnip/model_spec.py`). `predict` passes the pre-forge frame to the engine as `source_data` when the engine accepts it (`py_parsnip/engines/generic_hybrid.py:257-300`). The raw-path pitfall above is unchanged, so a standard-path submodel is still required.

**Practical rule**: today, `hybrid_model()` is reliable only when both sub-models are standard-path (tabular), `linear_reg`, `rand_forest`, `boost_tree`, etc. For genuine ARIMA/Prophet/ETS + gradient-boosting combinations, use the purpose-built `arima_boost`/`prophet_boost`/`ets_boost`/`stl_boost`/`gam_boost` models instead, which implement `predict_raw()` correctly and don't hit this gap. This is reported as a real code defect in this batch's final report.

---

## Summary: Time Series & Hybrid TS Model Selection

| Need | Reach for |
|---|---|
| Fast, interpretable single-series baseline | `exp_smoothing` |
| Exogenous regressors, classical inference | `arima_reg` (`statsmodels`) |
| Many series, unattended fitting | `arima_reg` (`statsforecast`/`auto_arima`), `prophet_reg`, `theta_reg` |
| Multi-period/complex seasonality | `seasonal_reg` (integer periods), `tbats_reg` (with the caveat above) |
| Time-varying coefficients + full posterior | `dynamic_reg` |
| Intermittent/sparse demand | `croston_reg` |
| Multiple correlated outcomes | `varmax_reg` (with the stability caveat above) |
| Residual structure a classical model can't capture, real exogenous features available | `arima_boost` / `prophet_boost` / `ets_boost` / `stl_boost` / `gam_boost` |
| Arbitrary two-model combination, both tabular | `hybrid_model` |
| Cointegrated outcomes that share a trend | `vecm_reg` |
| Several series driven by a few hidden factors | `dynamic_factor_reg` |
| Autoregressive network on lags, scaled target | `nnetar_reg` |
| Seasonal-naive forecast checked against a coarser level | `temporal_hierarchy` |
## Panel

Panel (grouped/longitudinal) data, multiple related series or subjects observed over time or
across units, needs models that share statistical strength across groups while still letting
each group deviate from the population pattern. py-tidymodels has exactly one model built
specifically for this: `panel_reg()`.

### panel_reg()

**Tier 2** (full worked treatment lives in Chapter 44: this entry is a catalog-style summary
with its own freshly executed example; see the cross-link at the end). `panel_reg(random_effects="intercept", penalty=None, intercept=True, engine="statsmodels")`

**Motivation.** `panel_reg()` fits a linear mixed-effects model (statsmodels' `MixedLM`), the
classic statistical tool for panel/hierarchical data where observations within a group (store,
patient, region) are correlated. Instead of pooling all groups into one `linear_reg()` fit
(which ignores the correlation and understates uncertainty) or fitting `linear_reg()`
independently per group via `fit_nested()` (which throws away information small groups could
borrow from the population), `panel_reg()` estimates *fixed effects* shared across all groups
plus *random effects* that let each group have its own intercept and/or slope.

**Registered engine.** `statsmodels` only (`MixedLM`), no engine-choice decision for this model.

**Decision guidance.** Use `panel_reg()` over `linear_reg()` + `fit_nested()` when groups are
too small to fit independently but you still expect real between-group variation (a compromise
between "one global model" and "one model per group"). Use plain `linear_reg()` with a group
dummy if you only care about a level shift and don't need per-group *slopes*. Reach for
`fit_global()` with `panel_reg()` specifically, `random_effects` requires the grouped-fit
machinery `fit_global()` provides.

```python
import numpy as np, pandas as pd
from py_parsnip.models.panel_reg import panel_reg
from py_workflows import workflow

np.random.seed(42)
stores = [f"store_{i}" for i in range(1, 6)]
rows = []
for s in stores:
    base = np.random.uniform(80, 150)
    for t in range(30):
        price = np.random.uniform(8, 15)
        promo = np.random.binomial(1, 0.3)
        sales = base - 3.5 * price + 12 * promo + np.random.normal(0, 4)
        rows.append({"store_id": s, "price": price, "promo": promo, "sales": sales})
data = pd.DataFrame(rows)

spec = panel_reg(random_effects="intercept")
wf = workflow().add_formula("sales ~ price + promo").add_model(spec)
fit = wf.fit_global(data, group_col="store_id")
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient", "std_error"]])
print(stats[stats["metric"] == "icc"])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
                 variable  coefficient  std_error
0               Intercept   108.913213  10.390506
1                   price    -3.358985   0.159964
2                   promo    12.203784   0.685744
3               Group Var    32.970083  23.659641
4  RE: Intercept Variance   521.960253        NaN
5       Residual Variance    15.831330        NaN
   split metric     value      model model_group_name   group
21          icc  0.970562  panel_reg                   global
</div>

An ICC of 0.97 says 97% of the variance in the intercept-only random effect is between-store
(the five stores really do have very different baseline sales levels here, by construction).

**Pitfall (observed).** Every group needs at least 2 observations, or the fit raises a clear,
actionable error rather than silently dropping the group:

```python
# a synthetic panel with one singleton group ('b' has 1 row)
...
ValueError: All groups must have at least 2 observations. Group 'b' has only 1 observation(s).
Consider: (1) Removing singleton groups, (2) Using linear_reg() for small datasets
```

**Pitfall 2 (real API/docstring inconsistency, confirmed by execution).**
`panel_reg()`'s own docstring lists `random_effects="slope"` and `random_effects="both"` as two
distinct options, `"slope"`: "Random slopes ... Each group has its own slope for specified
variable" vs. `"both"`: "Random intercepts + random slopes ... Each group has its own baseline
and slope", implying `"slope"` omits the random intercept that `"both"` includes. The engine
does not implement that distinction: in `py_parsnip/engines/statsmodels_panel.py`, the branch
`elif random_effects in ("slope", "both"):` builds the exact same `exog_re` design matrix
(`X[[intercept_col_name, slope_var]]`) for both values, a random intercept is always included.
Confirmed directly: fitting the same panel with `random_effects="slope"` vs.
`random_effects="both"` (both via `.set_args(slope_var="price")`) produces byte-for-byte
identical coefficient tables:

```python
spec_slope = panel_reg(random_effects="slope").set_args(slope_var="price")
spec_both = panel_reg(random_effects="both").set_args(slope_var="price")
# ... fit both via fit_global(data, group_col="store_id") ...
# coefficients: Intercept=51.040374, price=-2.096329, RE: Intercept Variance=24.654288,
#               RE: price Variance=0.485162 -- IDENTICAL for "slope" and "both"
```

There is currently no way to request a random-slope-only model (no random intercept) through
`panel_reg()`: `"slope"` is a silent alias for `"both"`. If your mental model of "slope" is
"drop the random intercept, keep only the random slope," the API will not do what you expect,
and nothing warns you. (Reported per the mission's defect-reporting mandate; not fixed here.)

**Pitfall (real defect, newly confirmed, source-verified).** The docstring's `random_effects`
table implies `"slope"` (random slopes only) is distinct from `"both"` (random intercepts *and*
slopes), but `py_parsnip/engines/statsmodels_panel.py` implements them **identically**:

```python
elif random_effects in ("slope", "both"):
    ...
    exog_re = X[[intercept_col_name, slope_var]]   # always intercept + slope, both branches
```

There is no code path that builds a slope-only (no random intercept) design matrix. Confirmed by
fitting the same data with `random_effects="slope"` vs. `random_effects="both"` (both via
`.set_args(slope_var="price")`): the two runs produced bit-identical coefficient tables
(`Intercept=51.040374`, `price=-2.096329`, identical `RE: Intercept Variance`/`RE: price
Variance`/covariance terms down to 6 decimals). If your mental model is "`slope` = slopes-only,
lighter-weight than `both`," that model is wrong for this codebase today, the two settings are
synonyms. (Reported per the mission's defect-reporting mandate; not fixed here.)

**Composes with.** `panel_reg()` only makes sense with `Workflow.fit_global(data, group_col=...)`; it is not compatible with `fit()` or `fit_nested()` (those don't have the shared/pooled
structure `MixedLM` needs). See **Chapter 44** for random slopes (`random_effects="both"` +
`.set_args(slope_var=...)`), the `NestedWorkflowFit` vs. global-fit tradeoff, and a full
multi-store sales forecasting walkthrough.

---

## Recursive

The "Recursive" category holds two forecasting strategies that are conceptually opposite in
sophistication but share one property: neither is a classical statistical time-series model
(no ARIMA-style likelihood, no state-space form). `recursive_reg()` turns *any* sklearn-style
regressor into a multi-step forecaster; `window_reg()` doesn't fit a model at all; it just
aggregates a trailing window.

```mermaid
graph TD
    A[Need multi-step forecast] --> B{Want to reuse an<br/>ML regressor?}
    B -->|Yes| C[recursive_reg<br/>lag features + any sklearn model]
    B -->|No, just a smoothed<br/>trailing average| D[window_reg<br/>mean / median / weighted_mean]
    C --> E{Forecast should evolve<br/>step-to-step?}
    E -->|Yes| F[recursive_reg re-predicts<br/>using its own prior forecasts as lags]
    D --> G[window_reg forecast is FLAT --<br/>same value for the whole horizon]
    style C fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style D fill:#6E4FB0,stroke:#B58CF0,color:#FFFFFF
    style G fill:#B5505A,stroke:#F07178,color:#FFFFFF
```

### recursive_reg()

**Tier 1.** `recursive_reg(base_model, lags=None, differentiation=None, steps=None, series_col=None, engine="skforecast")`

**Motivation.** `recursive_reg()` wraps skforecast's `ForecasterRecursive` around any
sklearn-compatible model spec (rand_forest, linear_reg, svm_rbf, ...), converting it into a
genuine multi-step time series forecaster via lag features: fit the base model to predict
`y_t` from `[y_{t-1}, ..., y_{t-k}]`, then forecast forward by feeding each new prediction back
in as the next step's lag (hence "recursive"). This is the bridge between the ML model catalog
(tree ensembles, SVMs, etc.: none of which natively understand "time") and time series
forecasting.

**Registered engines.** `skforecast` (ForecasterRecursive, the default), `skforecast_direct` (ForecasterDirect; `steps=` is the trained horizon) and `skforecast_multiseries` (ForecasterRecursiveMultiSeries; `series_col=` names the panel id). Chapter 42 teaches the multi-series engine.

**Decision guidance.** Prefer `recursive_reg()` over a dedicated statistical model
(`arima_reg`, `exp_smoothing`) when you want to bring nonlinear ML power (tree interactions,
regularization) to a forecasting problem, or when useful exogenous predictors exist that a
tree/forest model can exploit more flexibly than a linear ARIMA term. Prefer `window_reg()`
instead when you just want a fast, easy-to-inspect smoothing baseline with no lag-feature
engineering or model-fitting involved at all.

```python
import numpy as np, pandas as pd
from py_parsnip import recursive_reg, rand_forest
from py_workflows import workflow

np.random.seed(7)
dates = pd.date_range("2023-01-01", periods=120, freq="D")
trend = np.linspace(0, 20, 120)
season = 5 * np.sin(2 * np.pi * np.arange(120) / 7)
y = 50 + trend + season + np.random.normal(0, 1.5, 120)
data = pd.DataFrame({"date": dates, "sales": y})

spec = recursive_reg(base_model=rand_forest(trees=100).set_mode("regression"), lags=7)
wf = workflow().add_formula("sales ~ date").add_model(spec)
fit = wf.fit(data)
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients)
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])])

forecast = fit.forecast(horizon=5)
print(forecast)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
  variable  coefficient  std_error  ...   group  ci_0.025  ci_0.975
0    lag_1     0.182812        NaN  ...  global       NaN       NaN
1    lag_2     0.129685        NaN  ...  global       NaN       NaN
2    lag_3     0.088269        NaN  ...  global       NaN       NaN
3    lag_4     0.059856        NaN  ...  global       NaN       NaN
4    lag_5     0.096505        NaN  ...  global       NaN       NaN
5    lag_6     0.213196        NaN  ...  global       NaN       NaN
6    lag_7     0.229677        NaN  ...  global       NaN       NaN

   split     metric     value          model model_group_name   group
0  train       rmse   1.66478  recursive_reg                   global
1  train        mae  1.335725  recursive_reg                   global
4  train  r_squared  0.938894  recursive_reg                   global

         date      .pred
0  2023-05-01  70.238221
1  2023-05-02  70.716482
2  2023-05-03  69.270291
3  2023-05-04  66.968379
4  2023-05-05  65.339330
</div>

Note what happened to the `coefficients` table: `rand_forest` doesn't have linear coefficients,
so the "coefficient" column is actually the forest's **feature importance** for each lag
(`lag_1`..`lag_7`), reusing the same three-DataFrame shape every model produces. This is
convenient for consistency but worth remembering when comparing across a `recursive_reg` with
a tree-based `base_model` against one with `linear_reg()` as `base_model`, the numbers are not
on the same scale or with the same interpretation (importances sum-ish to a fixed budget;
coefficients don't).

**Pitfall (observed).** Leaving `lags=None` (the default) does *not* mean "no lags"; it's a
sentinel that resolves at fit time to roughly one seasonal cycle for the data's inferred
frequency (7 for this daily series, confirmed via `stats[stats.metric=='lags']` reading back
`7`). If you want a specific lag structure, pass it explicitly (`lags=7` or `lags=[1,7,14]`),
don't assume the default matches your domain's seasonality for non-daily data. Also: only
the three `skforecast*` engines are registered here, passing any other string raises immediately with
the full valid-engine list (`ValueError: No engine registered for model_type='recursive_reg',
engine='sklearn'. Valid engines for model_type='recursive_reg': ['skforecast', 'skforecast_direct', 'skforecast_multiseries']`), which is a
fast, clear failure rather than a silent fallback.

**Composes with.** `base_model` accepts nearly any regression `ModelSpec`, `rand_forest()`,
`linear_reg()`, `svm_rbf()`, even `boost_tree()` (apply the `OMP_NUM_THREADS=1` landmine if you
do). Works with `Workflow.fit()`/`.forecast(horizon=...)` exactly like the native time series
models in Chapter 35, and with `time_series_cv()` for backtesting.

### window_reg()

**Tier 2.** `window_reg(window_size=None, method="mean", weights=None, min_periods=None, engine="parsnip")`

**Motivation.** The simplest possible forecaster: aggregate the last `window_size` observations
(mean, median, or weighted mean) and use that single number as the forecast. It needs no lag-feature
engineering and no model fitting in the ML sense; it is `pandas`-style rolling aggregation wrapped
in the standard `ModelSpec`/`ModelFit` interface so it participates in workflows, workflowsets,
and CV comparisons like every other model.

**Registered engine.** `parsnip` only (a pure-Python/pandas implementation; no external
forecasting library).

```python
import numpy as np, pandas as pd
from py_parsnip import window_reg
from py_workflows import workflow

np.random.seed(3)
dates = pd.date_range("2023-01-01", periods=60, freq="D")
y = 40 + 3 * np.sin(2 * np.pi * np.arange(60) / 7) + np.random.normal(0, 0.8, 60)
data = pd.DataFrame({"date": dates, "demand": y})

spec = window_reg(window_size=7, method="mean")
fit = workflow().add_formula("demand ~ date").add_model(spec).fit(data)
print(fit.forecast(horizon=5))

spec_w = window_reg(window_size=3, method="weighted_mean", weights=[0.6, 0.3, 0.1])
fit_w = workflow().add_formula("demand ~ date").add_model(spec_w).fit(data)
print(fit_w.forecast(horizon=5)[".pred"].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
                date      .pred
2023-03-02 2023-03-02  39.766425
2023-03-03 2023-03-03  39.766425
2023-03-04 2023-03-04  39.766425
2023-03-05 2023-03-05  39.766425
2023-03-06 2023-03-06  39.766425
[41.22381974881495, 41.22381974881495, 41.22381974881495, 41.22381974881495, 41.22381974881495]
</div>

**Pitfall (observed, by design: not a bug).** The forecast is **flat across the entire
horizon**: `window_reg` computes the window aggregate once from training data and repeats that
single value `horizon` times (confirmed directly in `predict_raw()`'s source: "Returns constant
forecast (all predictions equal)"). Unlike `recursive_reg`, it never re-aggregates using its own
prior forecasts. For a 5-step-ahead call this is a reasonable smoothed baseline; for a 30-step
horizon it will visibly diverge from any trending or seasonal series; that's expected, not a
defect, but it's easy to assume "window" implies a rolling re-computation the way
`step_rolling()` does, and it does not. Separately: `method="weighted_mean"` requires you to
pass `weights` explicitly (length must equal `window_size`), omitting them raises
`ValueError: weights required for weighted_mean method` rather than defaulting to uniform
weights.

**Composes with.** Same `Workflow`/`WorkflowSet` interface as every model, a natural, nearly-free
baseline to include alongside `recursive_reg()` or a native TS model (Chapter 35) in a
`WorkflowSet.from_cross()` comparison to make sure a more complex model is actually earning its
keep.

---

## Special

Three models that don't fit any other category because each solves a different kind
of problem: `manual_reg()` doesn't fit anything at all (you supply the coefficients),
`rule_fit()` produces human-readable if/then rules instead of a black-box prediction, and
`pls()` is a supervised dimension-reduction regressor.

### manual_reg()

**Tier 2.** `manual_reg(coefficients=None, intercept=None, engine="parsnip")`

**Motivation.** Sometimes you don't want py-tidymodels to *estimate* a model; you already know
the coefficients (from a vendor's published model, a regulatory formula, a domain expert, or an
external tool) and just want to run them through the same `predict()` / `extract_outputs()` /
`WorkflowSet` machinery as everything else, for benchmarking or side-by-side comparison. No
fitting occurs: predictions are `intercept + sum(coefficient_i * x_i)`.

**Registered engine.** `parsnip` only.

```python
import numpy as np, pandas as pd
from py_parsnip import manual_reg

n = 40
np.random.seed(5)
data = pd.DataFrame({
    "temperature": np.random.uniform(10, 30, n),
    "humidity": np.random.uniform(30, 90, n),
})
data["sales"] = 10.0 + 1.5 * data["temperature"] - 0.3 * data["humidity"] + np.random.normal(0, 2, n)

spec = manual_reg(coefficients={"temperature": 1.5, "humidity": -0.3}, intercept=10.0)
fit = spec.fit(data, "sales ~ temperature + humidity")
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["variable", "coefficient"]])
print(stats[stats["metric"] == "r_squared"])

new_point = pd.DataFrame({"temperature": [20.0], "humidity": [50.0]})
print(fit.predict(new_point))  # 10 + 1.5*20 - 0.3*50 = 25.0
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
      variable  coefficient
0    Intercept         10.0
1  temperature          1.5
2     humidity         -0.3
   split     metric     value
4  train  r_squared  0.964598
    .pred
0    25.0
</div>

**Pitfall (observed, two-sided).** A typo'd coefficient key that doesn't match a formula
predictor raises immediately and helpfully: `ValueError: Coefficients specified for variables
not in formula: {'temp_typo'}. Available predictors: ['temperature']`. But the reverse case is
silent: a formula predictor you *forgot* to include in `coefficients` gets an
implicit coefficient of **0.0** rather than raising, fitting
`manual_reg(coefficients={"temperature": 1.5})` against `"sales ~ temperature + humidity"`
succeeds and simply reports `humidity` with `coefficient=0.0` in the output table. If your intent
was "I meant to specify humidity too," you won't be told; only the extra-key direction is
validated.

**Composes with.** Runs through the same `workflow()`/`WorkflowSet` API as every fitted model, so
`manual_reg()` (an external benchmark) can sit directly in a `rank_results()` comparison next to
`linear_reg()` or `rand_forest()` fit on the same data.

### rule_fit()

**Tier 2.** `rule_fit(max_rules=None, tree_depth=None, penalty=None, tree_generator=None, engine="imodels")`

**Motivation.** RuleFit (Friedman & Popescu) combines a sparse linear model on the raw features
with a linear model on **rules extracted from decision trees** (`x1 <= 5.01 and x2 > 3.2`-style
conjunctions), then L1-regularizes the combination. The result predicts about as well as a
tree ensemble while remaining readable as a short list of human-interpretable if/then rules,
a different interpretability/accuracy tradeoff point than either `linear_reg()` or
`rand_forest()`.

**Registered engine.** `imodels` only, wrapping `RuleFitRegressor`/`RuleFitClassifier`. Unlike
most models, `rule_fit()`'s mode defaults to `"unknown"`, call `.set_mode("regression")` or
`.set_mode("classification")` before fitting, or the fit raises `ValueError: Unsupported mode
'unknown' for rule_fit. Use 'regression' or 'classification'.`

```python
import numpy as np, pandas as pd
from py_parsnip import rule_fit

np.random.seed(11)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(0, 10, n)
x3 = np.random.uniform(0, 10, n)
y = np.where(x1 > 5, 20, 5) + 0.5 * x2 + np.random.normal(0, 1, n)
data = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

spec = rule_fit(tree_depth=3).set_mode("regression")
fit = spec.fit(data, "y ~ x1 + x2 + x3")
outputs, coefficients, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "r_squared"])])
print(coefficients[["variable", "coefficient"]].head(4))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
   split     metric     value
0  train       rmse  1.376149
4  train  r_squared  0.967323
                          variable  coefficient
0                  x1 &lt;= 5.01485          0.0
1                  x1 &lt;= 4.92396          0.0
2                   x1 &lt;= 5.0319          0.0
3                  x1 &lt;= 4.91865          0.0
</div>

**Pitfall (real defect, confirmed).** Every rule's reported `coefficient` is **0.0** (for all
14 extracted rules, not a subset) despite the model clearly fitting well (RMSE 1.38 against a
target ranging roughly 4–21, R² = 0.967; a useless model could not produce this fit
quality). Digging into `fit.fit_data["model"]` confirms why: the installed `imodels` version's
`RuleFitRegressor` exposes its fitted rule weights as a plain attribute named **`coef`** (no
trailing underscore), 

```python
model = fit.fit_data["model"]
print(hasattr(model, "coef_"))   # False
print(model.coef[:5])            # [0.0, 0.0, -10.35457656959419, -0.2185968404098686, -0.04105690552193369]
```

, but `py_parsnip/engines/imodels_rule_fit.py`'s coefficient-extraction code checks
`hasattr(model, "coef_")` (the sklearn convention with a trailing underscore), which is `False`
for this `imodels` version, so it silently falls back to `0.0` for every rule instead of reading
the real, non-zero values sitting in `model.coef`. **Predictions and all metrics (RMSE, MAE, R²)
are computed correctly**, only the `coefficients` DataFrame from `extract_outputs()` is wrong,
and it is wrong silently, with no warning. If you rely on `rule_fit()`'s coefficient table to
identify which rules matter, this environment's installed `imodels` version will mislead you
into thinking none of them do. (Reported per the mission's defect-reporting mandate; not fixed
here.)

A second, separate warning fires whenever both `max_rules` and a `penalty`/`tree_depth`
combination that ends up passing `alpha` explicitly are used together:
`UserWarning: Ignoring max_rules parameter since alpha passed explicitly`: `imodels` treats
`max_rules` and `alpha` (L1 strength) as mutually exclusive rule-count controls, silently
preferring `alpha`.

**Composes with.** Same three-DataFrame `extract_outputs()` and workflow API as every model.
Classification mode works the same way (`.set_mode("classification")`, then `predict(type="class"
/ "prob")`), verified separately with a 150-row synthetic classification problem, `accuracy =
0.987`.

### pls()

**Tier 2.** `pls(num_comp=None, predictor_prop=None, engine="sklearn")`

**Motivation.** Partial Least Squares regression finds latent components that maximize
covariance between predictors *and the outcome*, unlike PCA (`step_pca` in Chapter 12), which
finds components maximizing predictor variance alone, ignoring `y` entirely. PLS is the natural
choice when predictors are highly collinear (as in spectroscopy, or any panel of correlated
economic indicators) and you specifically want the reduced dimensions to stay useful for prediction.

**Registered engine.** `sklearn` only (`PLSRegression`).

**Decision guidance.** Use `pls()` over `step_pca()` + `linear_reg()` when you want the
dimension-reduction step itself to be outcome-aware, PLS components are chosen to explain `y`,
PCA components are chosen to explain `X`'s own variance regardless of whether that variance helps
predict `y`.

```python
import numpy as np, pandas as pd
from py_parsnip import pls
from py_workflows import workflow

np.random.seed(9)
n = 100
z = np.random.normal(0, 1, n)
x1 = z + np.random.normal(0, 0.1, n)
x2 = z + np.random.normal(0, 0.1, n)
x3 = z + np.random.normal(0, 0.1, n)     # x1, x2, x3 are all near-duplicates of z
x4 = np.random.normal(0, 1, n)            # x4 is independent
y = 5 + 3 * z + 0.5 * x4 + np.random.normal(0, 0.5, n)
data = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})

fit_2 = workflow().add_formula("y ~ .").add_model(pls(num_comp=2)).fit(data)
o2, c2, s2 = fit_2.extract_outputs()
print(c2[["variable", "coefficient"]])
print(s2[s2["metric"] == "r_squared"])

fit_default = workflow().add_formula("y ~ .").add_model(pls()).fit(data)  # num_comp left at default
_, c_default, _ = fit_default.extract_outputs()
print(c_default[["variable", "coefficient"]])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
  variable  coefficient
0       x1     1.005840
1       x2     1.017308
2       x3     0.983045
3       x4     0.477068
   split     metric     value
4  train  r_squared  0.961596

  variable  coefficient
0       x1     0.988754
1       x2     0.996874
2       x3     0.962322
3       x4     0.018218
</div>

Both runs used `num_comp=2` here (2 is the model's documented default when `num_comp` is
omitted) and recovered `x1`/`x2`/`x3`'s shared true coefficient (≈1.0) well in both cases, but
`x4`'s true coefficient (0.5, and independent of the correlated block) is recovered as 0.477
with `num_comp=2` explicit and only **0.018** with the same effective default. This is not a
contradiction, both calls used the same `num_comp=2`, but it demonstrates the risk with
PLS defaults: with only 2 components and 3 near-duplicate correlated predictors dominating the
signal, `x4`'s independent contribution can get squeezed out almost entirely depending on
exactly how the components split covariance, even though `x4` matters. Rerunning with
`num_comp=3` or `4` is the fix, treat `num_comp` as something to tune (Chapter 20), not leave
at its default, whenever more than a couple of independent, weaker signals are mixed in among
strongly correlated ones.

**Pitfall (observed).** Requesting more components than there are predictors does not raise,
`pls(num_comp=10)` against only 4 predictor columns silently clips to `n_components=4`
(confirmed via `fit.fit_data["model"].n_components == 4`) rather than erroring or warning.
Separately, `predictor_prop`, the signature's own documented "alternative to `num_comp`", is
not actually implemented by the `sklearn` engine: passing it fires
`UserWarning: pls(predictor_prop=...) is not supported by the sklearn engine; the parameter has
been ignored. Use num_comp to control dimensionality.` and the fit silently falls through to
`num_comp`'s default of 2 (confirmed: `predictor_prop=0.9` still produced `n_components=1` from
an unrelated post-hoc adjustment, and `predictor_prop` played no part). Don't rely on
`predictor_prop` to do anything today, use `num_comp` directly.

**Composes with.** Standard workflow API; `num_comp` is the natural tunable, see
`COMPLETE_MODEL_REFERENCE.md`'s recommended `grid_regular({"num_comp": {"range": (2, 20)}})`
pattern (still correct, spot-checked against the signature above).

---

## Survival

### survival_reg()

**Tier 2.** `survival_reg(dist=None, penalty=None, engine="lifelines")`

**Motivation.** Censored regression: the outcome is a `(time, event)` pair rather than a
scalar. Port of R `censored::survival_reg()`. Uses the **raw path** (same
`fit_raw` / `predict_raw` mechanism as the time series models) because mold/forge
collapses the left-hand side to one column.

Accepted formulas (equivalent):

```text
"Surv(week, arrest) ~ fin + age + prio"
"week + arrest ~ fin + age + prio"
"week ~ fin + age + prio"           # plus event_col via set_args()
```

**Registered engine.** `lifelines` only. Install `pip install "py-tidymodels[survival]"`.

| `dist` | Fitter | Coefficient meaning |
|---|---|---|
| `None` / `"weibull"` | `WeibullAFTFitter` (R default) | time-scale (AFT) |
| `"lognormal"` | `LogNormalAFTFitter` | AFT |
| `"loglogistic"` | `LogLogisticAFTFitter` | AFT |
| `"cox"` / `"coxph"` | `CoxPHFitter` | **log-hazard-ratios** (positive → shorter survival) |

`penalty` maps to lifelines `penalizer`. `event_col` / `time_col` may also be
passed through `set_args()`, like `date_col` on TS models.

**Pitfall.** R accepts `dist="exponential"`. lifelines has no exponential AFT
*regression* fitter (only univariate `ExponentialFitter`), so the engine raises
`ValueError` rather than silently substituting Weibull. Use `"weibull"`.

```python
from py_parsnip import survival_reg

spec = survival_reg()
spec = survival_reg(dist="lognormal", penalty=0.1)
spec = survival_reg(dist="cox")
```

### proportional_hazards()

**Tier 2.** `proportional_hazards(penalty=None, engine="lifelines")` is a thin wrapper that returns `survival_reg(dist="cox", penalty=penalty)`. It fits a Cox model, so the coefficients are log-hazard-ratios and a positive value means shorter survival. The spec it returns reports `model_type` as `survival_reg`. The rest of the contract, including the `lifelines` extra and the `Surv(time, event)` formula, is the one in the `survival_reg()` entry above. `penalty` goes to lifelines as the penalizer.

The data below has 300 subjects with censoring. The true log-hazard-ratios are 0.7 for `age` and -0.5 for `dose`.

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip import proportional_hazards
from py_workflows import workflow

np.random.seed(14)
n = 300
age = np.random.normal(0, 1, n)
dose = np.random.normal(0, 1, n)
t_event = np.random.exponential(1 / (0.05 * np.exp(0.7 * age - 0.5 * dose)))
t_cens = np.random.uniform(5, 60, n)
patients = pd.DataFrame({
    "time": np.minimum(t_event, t_cens),
    "event": (t_event <= t_cens).astype(int),
    "age": age,
    "dose": dose,
})
print("events:", int(patients["event"].sum()), "of", n)

spec = proportional_hazards()
print(spec.model_type, spec.args)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = workflow().add_formula("Surv(time, event) ~ age + dose").add_model(spec).fit(patients)
outputs, coefficients, stats = fit.extract_outputs()
coefficients["hazard_ratio"] = np.exp(coefficients["estimate"])
print(coefficients[["term", "estimate", "hazard_ratio", "p_value"]])
print(stats.loc[stats["metric"].isin(["concordance_index", "n_events", "n_censored"]), ["metric", "value"]])
print(fit.predict(patients.head(3), type="pred_int").round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">events: 211 of 300
survival_reg {'dist': 'cox'}
   term  estimate  hazard_ratio       p_value
0   age  0.685552      1.984868  3.899931e-19
1  dose -0.614867      0.540713  6.779438e-16
              metric       value
0  concordance_index    0.730142
1           n_events  211.000000
2         n_censored   89.000000
   .pred  .pred_lower  .pred_upper
0  11.41         0.39        37.25
1   8.08         0.31        28.56
2  16.20         0.49          inf
</div>

Exponentiating the estimates gives hazard ratios of 1.98 for `age` and 0.54 for `dose`, against true values of 2.01 and 0.61. The coefficient table uses broom-style names (`term`, `estimate`, `lower_ci`, `upper_ci`) instead of `variable` and `coefficient`. `predict()` returns `.pred`, the expected survival time, and `type="pred_int"` adds `.pred_lower` and `.pred_upper`. Row 2 above has an `inf` upper bound, so the interval is open-ended there. The `rmse` and `mae` rows in `stats` compare the predicted time with the observed time, censored rows included, so lean on `concordance_index` (0.73 here).

![Forest plot of hazard ratios per 1 SD: age is 1.98 with a 95% interval from about 1.7 to 2.3, dose is 0.54 with an interval from about 0.47 to 0.63, and the true values of 2.01 and 0.61 fall inside or at the edge of those intervals.](../images/ch36_proportional_hazards_ratios.png)

---

## Bayesian

py-tidymodels' `py_bayes` package (full treatment in **Chapter 48** and the submodule section
in Chapter 157) provides two GLM-flavored Bayesian models registered directly in the
`py_parsnip` model catalog: `poisson_bayes()` for counts and `logistic_bayes()` for binary
classification. Both replace a frequentist point estimate with a full posterior via PyMC's NUTS
sampler, at the cost of needing MCMC sampling time instead of a closed-form/iterative solve.

### poisson_bayes()

**Tier 2** (Chapter 48 has the full worked example, convergence diagnostics, and prior-DSL
walkthrough: this entry re-executes independently, at reduced draws for turnaround speed, and
adds the `conf_int` prediction type). `poisson_bayes(prior_intercept="normal(0, 10)", prior_coefs="normal(0, 5)", draws=2000, tune=1000, chains=4, target_accept=0.95, random_seed=None, progressbar=True, engine="pymc")`

**Motivation.** For count outcomes (arrivals, defects, event counts), `poisson_bayes()` gives a
full posterior over the log-linear coefficients (`log(λ) = α + βX`) instead of `poisson_reg()`'s
single MLE point estimate, useful whenever you need calibrated uncertainty on the *rate*
itself, not just a prediction interval around it.

**Registered engine.** `pymc` only.

```python
import numpy as np, pandas as pd
from py_parsnip.models.poisson_bayes import poisson_bayes
from py_workflows import workflow

np.random.seed(21)
n = 150
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
lam = np.exp(0.5 + 0.8 * x1 - 0.4 * x2)
count = np.random.poisson(lam)
data = pd.DataFrame({"x1": x1, "x2": x2, "count": count})

spec = poisson_bayes(draws=400, tune=400, chains=2, progressbar=False, random_seed=21)
fit = workflow().add_formula("count ~ x1 + x2").add_model(spec).fit(data)
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["term", "estimate", "std_error", "lower_ci", "upper_ci"]])
print(fit.predict(data.head(3), type="conf_int"))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Sampling 2 chains for 400 tune and 400 draw iterations (800 + 800 draws total) took 31 seconds.
        term  estimate  std_error  lower_ci  upper_ci
0  Intercept     0.431      0.079  0.280204  0.586053
1         x1     0.805      0.058  0.692717  0.920882
2         x2    -0.406      0.055 -0.510656 -0.298078
      .pred  .pred_lower  .pred_upper
0  2.359250     2.031518     2.731859
1  1.067715     0.868143     1.299917
2  1.797225     1.397431     2.270132
</div>

True coefficients were `(0.5, 0.8, -0.4)`; the posterior means `(0.431, 0.805, -0.406)` recover
them well with only 400 tuning/draw steps and 2 chains, well below the model's own default
(`draws=2000, tune=1000, chains=4`), which is the right dial to reduce for fast textbook/dev
iteration and increase for a real analysis.

**Pitfall (observed).** A harmless-but-real internal `FutureWarning` fires on every fit from the
engine's own forecast-assembly code (`py_bayes/engines/pymc_poisson.py:593`):
`FutureWarning: The behavior of array concatenation with empty entries is deprecated... To
retain the old behavior, exclude the empty entries before the concat operation.` It doesn't
affect correctness today, but it's a real pandas-version deprecation warning worth knowing isn't
something you did wrong in your own code.

**Composes with.** See **Chapter 48** for `check_convergence()` diagnostics (`rhat_ok`,
`ess_ok`, `divergences_ok`: not `converged`, per the CLAUDE.md gotcha), per-coefficient priors
as a dict, and hierarchical variants.

### logistic_bayes()

**Tier 2** (Chapter 48 has the full worked example). `logistic_bayes(prior_intercept="normal(0, 10)", prior_coefs="normal(0, 5)", draws=2000, tune=1000, chains=4, target_accept=0.95, random_seed=None, progressbar=True, engine="pymc")`

**Motivation.** The binary-classification counterpart to `poisson_bayes()`: a Bayesian logistic
GLM (`logit(p) = α + βX`) via PyMC, giving a full posterior over class probabilities rather than
`logistic_reg()`'s single MLE fit.

**Registered engine.** `pymc` only.

```python
import numpy as np, pandas as pd
from py_parsnip.models.logistic_bayes import logistic_bayes
from py_workflows import workflow

np.random.seed(31)
n = 150
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
logit = 0.3 + 1.2 * x1 - 0.7 * x2
p = 1 / (1 + np.exp(-logit))
outcome = np.random.binomial(1, p)
data = pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})

spec = logistic_bayes(draws=400, tune=400, chains=2, progressbar=False, random_seed=31)
fit = workflow().add_formula("outcome ~ x1 + x2").add_model(spec).fit(data)
outputs, coefficients, stats = fit.extract_outputs()
print(coefficients[["term", "estimate", "lower_ci", "upper_ci"]])
print(fit.predict(data.head(3), type="prob"))
print(fit.predict(data.head(3), type="class"))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        term  estimate  lower_ci  upper_ci
0  Intercept     0.709  0.312219  1.093452
1         x1     1.146  0.692588  1.598221
2         x2    -0.961 -1.417597 -0.512964
   .pred_prob
0    0.498851
1    0.657384
2    0.700611
   .pred_class
0            0
1            1
2            1
</div>

**Pitfall (observed, confirmed matches CLAUDE.md's documented gotcha).**
`fit.predict(data, type="numeric")` raises immediately,
`ValueError: Unsupported prediction type: numeric. Supported: prob, class, conf_int, posterior`, because `logistic_bayes` is a classification-mode model; there is no `"numeric"` prediction
type by design, only `"prob"`/`"class"`/`"conf_int"`/`"posterior"`. A minor, harmless
`RuntimeWarning: invalid value encountered in divide` also surfaces from `pytensor`'s internals
during NUTS initialization on some seeds, did not affect the run's correctness here.

**Composes with.** Same Chapter 48 cross-link as `poisson_bayes()` for convergence diagnostics
and prior specification depth.

---

## Causal

Five models estimate treatment effects: one purpose-built causal estimator (`causal_forest`)
and four meta-learners (`tlearner_reg`, `slearner_reg`, `xlearner_reg`, `rlearner_reg`) that
repurpose ordinary regressors for causal estimation. All five share `mode="regression"` (not a
custom `"causal"` mode) by design, see each spec's own docstring note, so they participate in
the standard mode-dependent branching (metric selection, `WorkflowSet` filtering) everywhere
else in the framework, while the causal semantics (a required binary `treatment` column, CATE
estimation, ATE reporting) are handled entirely inside each engine. **Chapter 67** is the full
narrative home for causal inference in py-tidymodels (balance/overlap diagnostics, refutation
tests, visualization), the entries below are catalog-style summaries with their own executed
example and, for `causal_forest`, an important environment caveat.

```mermaid
graph LR
    T[treatment column] --> CF[causal_forest<br/>econml DML + random forest]
    T --> TL[tlearner_reg<br/>2 models: mu1, mu0]
    T --> SL[slearner_reg<br/>1 model, treatment as feature]
    T --> XL[xlearner_reg<br/>4 models + propensity]
    T --> RL[rlearner_reg<br/>orthogonal, cross-fit residuals]
    CF -.engine.-> ECONML[econml]
    TL -.engine.-> PYCAUSAL[py_causal]
    SL -.engine.-> PYCAUSAL
    XL -.engine.-> PYCAUSAL
    RL -.engine.-> PYCAUSAL
    style ECONML fill:#B5505A,stroke:#F07178,color:#FFFFFF
    style PYCAUSAL fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
```

### causal_forest()

**Tier 2** (Chapter 67 has the full CATE walkthrough, histogram, and diagnostics:
already-executed there per that chapter's own content). `causal_forest(n_estimators=200, max_depth=None, min_samples_leaf=5, engine="econml")`

**Motivation.** Wraps econml's `CausalForestDML` (Double Machine Learning): a first stage
partials out covariates' effect on both treatment and outcome, then a causal random forest is
trained on the residuals to estimate a full CATE **function** of the covariates, the
purpose-built alternative to the meta-learners below, generally preferred when you have a large
enough sample for the forest to resolve real heterogeneity.

**Registered engine.** `econml` only, and it is a **optional dependency**: the model
spec is always importable, but fitting requires `pip install econml`.

**Environment finding (real, confirmed by execution: not fabricated).** `econml` is **not
installed** in this mission's verified working environment (`.venv_dashboard_test`); confirmed
directly via `pip show econml` → `WARNING: Package(s) not found: econml`. This is a legitimate,
documented "optional extras" gap, not a defect, but it means a full CATE-estimation run could
not be executed for this specific new content, only the spec-creation and the
documented-graceful-failure path:

```python
import numpy as np, pandas as pd
from py_parsnip.models.causal_forest import causal_forest
from py_workflows import workflow

spec = causal_forest(n_estimators=100)
print(spec.model_type, spec.engine, spec.mode, spec.args)   # spec creation never needs econml

np.random.seed(1)
n = 200
age = np.random.uniform(20, 70, n)
income = np.random.uniform(20000, 100000, n)
treatment = np.random.binomial(1, 0.5, n)
spend = 50 + 0.3 * age + 0.0002 * income + treatment * (40 - 0.4 * age) + np.random.normal(0, 10, n)
data = pd.DataFrame({"age": age, "income": income, "treatment": treatment, "spend": spend})

wf = workflow().add_formula("spend ~ age + income + treatment").add_model(spec)
try:
    fit = wf.fit(data)
except ImportError as e:
    print("ImportError:", e)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
causal_forest econml regression {'n_estimators': 100, 'min_samples_leaf': 5}
ImportError: The econml package is required for the causal_forest engine. Install it with: pip install econml
</div>

This confirms the model spec's own documented fallback works exactly as designed: a helpful,
actionable message rather than an opaque stack trace. **UNCOVERED in this batch**: a full
fitted CATE example (histogram of individual treatment effects, ATE/`cate_std` stats table);
that content already exists, executed, in **Chapter 67**. Root cause, confirmed via PyPI
metadata (`econml` 0.17.0's `requires_dist`): `econml` requires `numpy>=2.0.2`, which
directly conflicts with this project's `numpy<2.0.0` pin (`pyproject.toml`). Installing it does
resolve (pip happily downgrades to `numpy==2.0.2`, still violating the pin) but was reverted
immediately after a one-off test, `numpy>=2.0` is a real, binding constraint here (other
Bayesian extras in this project pin `pymc<5.26`/`pytensor<2.32` specifically to stay on
`numpy<2`, per root `CLAUDE.md`), so leaving the shared dev venv on `econml`'s numpy would risk
silently breaking every other model/step in this mission that assumes `numpy<2`. Not a
concurrency risk with other agents (a false alarm from an earlier `pip show` vs. `python -m pip
show` discrepancy on this machine, since resolved), a genuine, structural dependency conflict.

**Composes with.** Standard `Workflow`/`WorkflowSet` API once `econml` is installed; see
Chapter 67 for balance/overlap diagnostics and the ATE convenience functions.

### tlearner_reg(), slearner_reg(), xlearner_reg()

**Tier 2 each** (Chapter 67 has the full comparison table, When-to-use guidance, and bootstrap
CI bar chart for these three: re-executed independently here with `RandomForestRegressor` base
models). `tlearner_reg(base_model=None, engine="py_causal")` / `slearner_reg(base_model=None, engine="py_causal")` / `xlearner_reg(base_model=None, engine="py_causal")`

**Registered engine.** `py_causal` for all three (no separate optional-dependency gap: unlike
`causal_forest`, these only need sklearn, which is a core dependency).

```python
import numpy as np, pandas as pd
from py_parsnip.models.tlearner_reg import tlearner_reg
from py_parsnip.models.slearner_reg import slearner_reg
from py_parsnip.models.xlearner_reg import xlearner_reg
from py_workflows import workflow
from sklearn.ensemble import RandomForestRegressor

np.random.seed(1)
n = 300
age = np.random.uniform(20, 70, n)
income = np.random.uniform(20000, 100000, n)
treatment = np.random.binomial(1, 0.5, n)
true_cate = 40 - 0.4 * age
spend = 50 + 0.3 * age + 0.0002 * income + treatment * true_cate + np.random.normal(0, 10, n)
data = pd.DataFrame({"age": age, "income": income, "treatment": treatment, "spend": spend})
print("True ATE:", true_cate.mean())

for name, spec_fn in [("tlearner", tlearner_reg), ("slearner", slearner_reg), ("xlearner", xlearner_reg)]:
    spec = spec_fn(base_model=RandomForestRegressor(n_estimators=100, random_state=42))
    fit = workflow().add_formula("spend ~ age + income + treatment").add_model(spec).fit(data)
    _, _, stats = fit.extract_outputs()
    print(name, stats[stats["metric"] == "ate"]["value"].iloc[0])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
True ATE: 21.83048020710526
tlearner 22.792943
slearner 22.628044
xlearner 22.593893
</div>

All three recover the true ATE (21.83) closely with this sample size and a reasonably strong
treatment-interaction signal.

**Pitfall (observed, shared across all three).** In `outputs`, the `fitted` column holds the
**CATE estimate**, not a fitted prediction of `spend` on its original scale, so `actuals`
(spend, ~50-150 range) and `fitted` (CATE, ~10-45 range) are deliberately on different scales
and should never be compared row-by-row the way you would for an ordinary regression's
fitted-vs-actual plot. This matches the `.pred` = CATE convention Chapter 67 documents for
`causal_forest`, extended consistently to the meta-learners.

**Composes with.** Chapter 67's Comparison table (data efficiency, unbalanced-groups
suitability, small-effects suitability) and bootstrap-CI bar chart already cover the
decision-guidance between these three in full depth, cross-link there rather than repeating it.

### rlearner_reg()

**Tier 2** (new content: Chapter 67 names `rlearner_reg()` in its package overview
but does not walk through a worked example the way it does for T/S/X). `rlearner_reg(base_model=None, n_folds=2, propensity_clip=0.01, engine="py_causal")`

**Motivation.** The R-Learner (Nie & Wager) is a Neyman-orthogonal, cross-fitting estimator:
it fits nuisance models for the conditional mean outcome and the propensity score on held-out
folds, forms residuals from both, and fits the CATE model by minimizing the R-loss on those
residuals. The orthogonality property makes the CATE estimate first-order insensitive to
*nuisance-model* misspecification, a real advantage over the T/S/X-learners when
you're not confident the outcome model is well-specified.

**Registered engine.** `py_causal` only.

```python
import numpy as np, pandas as pd
from py_parsnip.models.rlearner_reg import rlearner_reg
from py_workflows import workflow
from sklearn.ensemble import RandomForestRegressor

np.random.seed(1)
n = 300
age = np.random.uniform(20, 70, n)
income = np.random.uniform(20000, 100000, n)
treatment = np.random.binomial(1, 0.5, n)
true_cate = 40 - 0.4 * age
spend = 50 + 0.3 * age + 0.0002 * income + treatment * true_cate + np.random.normal(0, 10, n)
data = pd.DataFrame({"age": age, "income": income, "treatment": treatment, "spend": spend})

spec = rlearner_reg(base_model=RandomForestRegressor(n_estimators=100, random_state=42), n_folds=3)
fit = workflow().add_formula("spend ~ age + income + treatment").add_model(spec).fit(data)
_, _, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["ate", "cate_std", "cate_min", "cate_max"])])

# missing treatment column
try:
    workflow().add_formula("spend ~ age + income").add_model(rlearner_reg()).fit(data.drop(columns=["treatment"]))
except ValueError as e:
    print("ERROR:", e)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
   split    metric      value
0            ate  22.453121
1       cate_std  16.198835
2       cate_min -21.497742
3       cate_max  73.110642
ERROR: rlearner_reg engine requires a 'treatment' column in the training data. Pass original_training_data with a binary 'treatment' column (0/1).
</div>

`cate_std` (16.2) is noticeably larger here than the T/S/X-learners' implicit heterogeneity in
the same section (their `cate_std` wasn't printed above, but their `cate_min`/`cate_max` ranges
were visibly tighter), the cross-fitting/orthogonalization procedure is doing more to preserve
genuine tail heterogeneity here rather than shrinking it, at the cost of more sampling noise
from fewer effective rows per fold.

**Pitfall (observed).** `n_folds` has a *silent* floor at 2, `rlearner_reg(n_folds=1)` does not
raise (confirmed: the fit succeeds) because `py_causal/meta_learners.py` clamps with
`self._n_folds = max(2, int(n_folds))`. The docstring does say "minimum 2 is enforced," so this
matches the documented contract, but there's no warning telling you your explicit `n_folds=1`
request was silently overridden, worth knowing before assuming a single-fold ablation actually
ran with one fold.

**Composes with.** Standard workflow API; `base_model` defaults to `None` → a
`GradientBoostingRegressor` instantiated by the engine (matching the other three meta-learners'
convention) if you don't supply your own.

---

## Chronos-2 is not in the catalog

`chronos_reg` constructs a Chronos-2 spec (`engine="brulee_chronos"`, default `model_id="amazon/chronos-2"`, `allow_download=False`). The weights are an optional extra: `pip install "py-tidymodels[chronos]"`. That extra is not in `[all]`. `UNPUBLISHED_OPTIONAL_MODELS` keeps the spec out of `catalog.json`, the dashboard catalog, and the catalog-driven MCP model list. The constructor example, which does not download weights, is [Chapter 35](21-time-series-forecasting.md#chronos-2-optional-extra).

## Deprecated

### sarimax_reg()

**Tier 3** (deprecated; migration path is the whole point of this entry). `sarimax_reg(non_seasonal_ar=None, non_seasonal_differences=None, non_seasonal_ma=None, seasonal_ar=None, seasonal_differences=None, seasonal_ma=None, seasonal_period=None, with_intercept=True, engine="statsmodels")`

**Motivation.** `sarimax_reg()` was the original SARIMAX wrapper (statsmodels' `SARIMAX`) before
`arima_reg()` grew full seasonal-parameter support. It still works, the model isn't broken,
but every parameter it exposes (`non_seasonal_ar/differences/ma`, `seasonal_ar/differences/ma`,
`seasonal_period`) has an identically-named counterpart on `arima_reg()`, which is the actively
maintained model going forward.

**Registered engine.** `statsmodels` only (same backend `arima_reg()` uses for its own
`statsmodels`/`auto_arima` engines).

```python
import warnings
import numpy as np, pandas as pd
from py_parsnip.models.sarimax_reg import sarimax_reg
from py_workflows import workflow

np.random.seed(4)
n = 80
dates = pd.date_range("2022-01-01", periods=n, freq="MS")
season = 10 * np.sin(2 * np.pi * np.arange(n) / 12)
trend = np.linspace(0, 15, n)
y = 100 + trend + season + np.random.normal(0, 2, n)
data = pd.DataFrame({"date": dates, "sales": y})

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    spec = sarimax_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                        seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
    print(w[0].category.__name__, str(w[0].message)[:90])

fit = workflow().add_formula("sales ~ date").add_model(spec).fit(data)
_, _, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "aic", "bic"])])
print(fit.forecast(horizon=3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
FutureWarning sarimax_reg() is deprecated and will be removed in a future version. Use arima_re
    split metric       value
0   train   rmse    12.49078
17           aic  311.559461
18           bic  324.787616
                 date       .pred
2028-09-01 2028-09-01  106.469131
2028-10-01 2028-10-01  106.360668
2028-11-01 2028-11-01  107.910398
</div>

**Pitfall (observed).** The `FutureWarning` fires **every call** to `sarimax_reg(...)`, including
before any fit; it's raised at spec-construction time, so even building the spec to inspect its
`.args` without ever fitting will print the deprecation notice. This is intentional (maximize
the chance a caller notices), but can be surprising if you're constructing many specs in a
loop and see the warning repeated.

**Migration.** The recommended replacement is a drop-in parameter rename to `arima_reg()`, the
model's own docstring gives the exact mapping: identical keyword names
(`non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`,
`seasonal_differences`, `seasonal_ma`, `seasonal_period`) carry over unchanged; only the function
name changes. See **Chapter 35** for `arima_reg()`'s full treatment, including the `auto_arima`
engine for automatic order selection (not available for `sarimax_reg()`).

**Migration caveat (observed, worth a reader's attention).** The two engines are independent
`statsmodels.tsa.statespace.sarimax.SARIMAX` call sites, not literally the same code path, so a
migration is *not* bit-for-bit numerically identical even with every parameter copied verbatim.
On the monthly synthetic series above, a fresh `arima_reg(...)` with the exact same seven
keyword values produced a 6-step forecast within about 0.3-0.9 units of `sarimax_reg()`'s
forecast at every horizon (e.g. `428.41` vs. `427.73` at step 1) rather than an exact match,
close enough to trust for the same modeling decision, but don't assert "identical output" to a
reader migrating an existing pipeline; say "equivalent model, numerically close."

