# Chapter 48: Bayesian Modeling

![Concept visual: a wide purple fog of prior belief passing through an evidence lens into a narrow teal posterior beam.](../images/art/concept-ch22-bayesian-update.jpg)

## Learning Objectives

- Understand the Bayesian framework: priors, likelihood, and posterior
- Fit Bayesian linear regression with the `pymc` engine
- Specify priors as string keyword arguments
- Assess convergence with diagnostics (Rhat, ESS, divergences)
- Generate predictions from the posterior distribution
- Fit hierarchical models with the `pymc_hierarchical` engine
- Use Bayesian Poisson and logistic regression

## The Bayesian Perspective

Frequentist models produce point estimates: a single coefficient for each predictor. Bayesian models produce distributions: a full posterior distribution for each coefficient, quantifying uncertainty.

This difference matters when:
- **Data is scarce**: Priors encode domain knowledge, stabilizing estimates
- **Uncertainty quantification is critical**: The posterior distribution tells you not just the best estimate but how confident you should be
- **Regularization is desired**: Priors act as a principled form of regularization

## Bayesian Linear Regression

### Basic Usage

```python
import numpy as np
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

# synthetic data, seed 22: y depends on x1 and x2; x3 is pure noise
rng = np.random.default_rng(22)
n = 120
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.8 + 0.7 * data["x1"] - 0.4 * data["x2"] + rng.normal(scale=0.5, size=n)
train_data, test_data = data.iloc[:90], data.iloc[90:]

spec = linear_reg(engine="pymc")
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
wf_fit = wf.fit(train_data)
```

The `pymc` engine uses Markov Chain Monte Carlo (MCMC) sampling to draw from the posterior distribution. By default, it uses weakly informative priors and runs 2,000 sampling iterations.

### Specifying Priors

Priors are specified as string arguments on the model specification. `linear_reg()` only accepts the model-factory parameters; PyMC priors are engine arguments, so they go through `set_args()`:

```python
spec = linear_reg(engine="pymc").set_args(
    prior_intercept="normal(0, 10)",
    prior_coefs="normal(0, 1)",
    prior_sigma="half_cauchy(2)",
)
```

Available prior distributions:

| Distribution | Syntax | Use Case |
|-------------|--------|----------|
| Normal | `"normal(mu, sigma)"` | Coefficients, intercept |
| Student-t | `"student_t(nu, mu, sigma)"` | Tolerates outliers |
| Half-Cauchy | `"half_cauchy(beta)"` (one number: the scale) | Positive-only parameters (sigma) |
| Uniform | `"uniform(lower, upper)"` | Bounded parameters |
| Exponential | `"exponential(lam)"` | Positive-only parameters |

The prior string format matches PyMC's distribution parameterization.

> **Warning:** `"half_cauchy(0, 2)"` is not location 0 and scale 2. The parser reads the first number as the scale, so it gives `beta=0`, a prior with zero scale, and sampling fails to start. Write `"half_cauchy(2)"` or `"half_cauchy(beta=2)"`.

![Common Prior Distributions: Four panels showing the key prior families. Normal priors (top-left) center coefficients around zero with varying spread. Student-t priors (top-right) have heavier tails than Normal, which tolerates outliers. Half-Cauchy priors (bottom-left) are restricted to positive values, used for scale parameters like sigma. Uniform priors (bottom-right) assign equal probability within fixed bounds.](../images/ch22_priors.png)

### Sampling Control

Control the MCMC sampling:

```python
spec = linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 1)",
    chains=4,
    draws=2000,
    tune=1000,
    target_accept=0.95,
)
```

- `chains`: Number of independent MCMC chains (default: 4). Multiple chains help diagnose convergence.
- `draws`: Number of posterior samples per chain (default: 2000)
- `tune`: Burn-in samples discarded before drawing (default: 1000)
- `target_accept`: Target acceptance rate for NUTS sampler (higher = more conservative, slower)

## Convergence Diagnostics

After fitting, check that the MCMC sampler converged:

```python
outputs, coefficients, stats = wf_fit.extract_outputs()
print(coefficients[["term", "estimate", "std_error", "lower_ci", "upper_ci", "rhat", "ess_bulk"]].round(3))
```

```text
        term  estimate  std_error  lower_ci  upper_ci  rhat  ess_bulk
0  Intercept     1.860      0.052     1.757     1.963   1.0   12246.0
1         x1     0.709      0.045     0.619     0.796   1.0   12898.0
2         x2    -0.382      0.058    -0.498    -0.266   1.0   10619.0
3         x3     0.014      0.054    -0.094     0.121   1.0   10317.0
```

The posterior means recover the generating values (0.7 and -0.4) and the interval for the noise variable `x3` straddles zero.

The `coefficients` DataFrame includes:
- `term`: Parameter name
- `estimate`: Posterior mean
- `std_error`: Posterior standard deviation
- `lower_ci`, `upper_ci`: 95% highest density interval (HDI)

The `stats` DataFrame includes convergence diagnostics:

```python
diag_rows = ["n_divergences", "max_rhat", "min_ess_bulk", "min_ess_tail", "waic", "loo"]
print(stats[stats["metric"].isin(diag_rows)][["metric", "value"]].round(3).to_string(index=False))
```

```text
       metric     value
n_divergences     0.000
     max_rhat     1.002
 min_ess_bulk 10316.805
 min_ess_tail  5149.134
         waic   127.399
          loo   127.453
```

Zero divergences, a worst-case R-hat of 1.002 and effective sample sizes in the thousands: this fit passes. `check_convergence(fit)` turns the same numbers into the booleans `rhat_ok`, `ess_ok` and `divergences_ok` (Chapter 49 shows it on a deliberately short fit).


### Interpreting Diagnostics

- **Rhat**: `check_convergence()` defaults to 1.01 for `rhat` and 400 for ESS. Rhat well above 1.01 (and certainly above 1.1) indicates chains have not converged.
- **ESS (Effective Sample Size)**: Should be > 100 per chain. Low ESS means samples are highly autocorrelated.
- **Divergences**: Should be 0. Divergent transitions indicate the sampler is struggling with the posterior geometry.

If diagnostics indicate problems:
- Increase `tune` (more burn-in)
- Increase `draws` (more samples)
- Increase `target_accept` (more conservative)
- Reparameterize the model (use stronger priors)

```mermaid
flowchart LR
    A["spec + priors"] --> B["fit: MCMC sampling"]
    B --> C["extract_outputs: rhat, ess, divergences"]
    C --> D{"all pass?"}
    D -->|"yes"| E["predict: numeric, conf_int, predictive"]
    D -->|"no"| F["more tune/draws, higher target_accept, rescale priors"]
    F --> B
```

![MCMC Convergence Diagnostics](../images/ch22_trace_plots.png)

**Trace plots** (top row): Four chains should look like "hairy caterpillars" --- well-mixed, stationary, overlapping. Bad convergence (bottom row) shows chains stuck in different regions. **R-hat values** should all be < 1.01; values > 1.1 indicate poor convergence. **ESS (Effective Sample Size)** should be > 400 per chain; low ESS means high autocorrelation between samples.

![Posterior vs Prior: Two parameters showing how data updates beliefs. Left: the intercept's wide prior (Normal(0,2), dashed blue) concentrates into a tight posterior (green, centered at 1.80). Right: the coefficient's prior (Normal(0,1)) updates to a narrow posterior (centered at 0.72) with a 95% HDI shown. The posterior is always narrower than the prior --- data reduces uncertainty.](../images/ch22_posterior_vs_prior.png)

## Prediction Types

Bayesian models support four prediction types:

```python
# Point predictions (posterior mean)
preds = wf_fit.predict(test_data, type="numeric")
# Column: .pred

# Confidence intervals (credible intervals for the mean)
preds = wf_fit.predict(test_data, type="conf_int")
# Columns: .pred, .pred_lower, .pred_upper (first rows: 1.88 [1.68, 2.08], 2.84 [2.70, 2.99], 2.17 [2.03, 2.30])

# Full posterior samples
preds = wf_fit.predict(test_data, type="posterior")
# One column per posterior draw

# Posterior predictive (includes observation noise)
preds = wf_fit.predict(test_data, type="predictive")
# Full posterior predictive distribution
```

![Four Bayesian Prediction Types: Top-left shows point predictions (posterior mean). Top-right adds 95% credible intervals around the mean (uncertainty about the mean). Bottom-left shows individual posterior draws (40 regression lines from the posterior). Bottom-right shows posterior predictive draws that include observation noise, producing wider uncertainty bands than credible intervals alone.](../images/ch22_prediction_types.png)

The distinction between `"conf_int"` and `"predictive"` matters:
- `"conf_int"` gives uncertainty about the mean prediction (narrow)
- `"predictive"` gives uncertainty about individual observations (wider, includes noise)

## Hierarchical Models

The `pymc_hierarchical` engine fits hierarchical (multilevel) models with partial pooling:

```python
spec = linear_reg(engine="pymc_hierarchical").set_args(
    prior_fixed_coefs="normal(0, 1)",
    prior_group_intercept_mean="normal(0, 10)",
    prior_group_intercept_sd="half_cauchy(2)",
    prior_sigma="half_cauchy(2)",
)

wf = workflow().add_formula("sales ~ price + promotion").add_model(spec)
wf_fit = wf.fit_global(data, group_col="store_id")
```

The hierarchical engine names its priors by role. `prior_fixed_coefs` sets the slopes shared by every group, `prior_group_intercept_mean` and `prior_group_intercept_sd` set the population of group intercepts, and `prior_group_slope_mean` and `prior_group_slope_sd` set a slope listed in `group_varying_slopes`. It does not read `prior_coefs`, and it reads `prior_intercept` only with `group_varying_intercept=False`. A prior passed under the wrong name raises no error and leaves that parameter on its default.

Hierarchical models estimate group-specific parameters as deviations from a shared population mean. This achieves partial pooling: groups with little data are pulled toward the population average, while groups with ample data are estimated more freely.

## Bayesian Poisson Regression

For count data (non-negative integers), use `poisson_bayes`:

```python
from py_parsnip.models.poisson_bayes import poisson_bayes

spec = poisson_bayes(
    prior_coefs="normal(0, 1)",
    prior_intercept="normal(0, 5)",
)

wf = workflow().add_formula("count ~ x1 + x2").add_model(spec)
wf_fit = wf.fit(train_data)
```

> **Note:** `poisson_bayes` uses the PyMC engine. The standard `poisson_reg` uses the statsmodels engine (frequentist). Choose based on whether you need posterior distributions or just point estimates.

## Bayesian Logistic Regression

For binary classification:

```python
from py_parsnip.models.logistic_bayes import logistic_bayes

spec = logistic_bayes(
    prior_coefs="normal(0, 1)",
    prior_intercept="normal(0, 5)",
)

wf = workflow().add_formula("outcome ~ x1 + x2").add_model(spec)
wf_fit = wf.fit(train_data)

# Probability predictions
probs = wf_fit.predict(test_data, type="prob")
# Column: .pred_prob

# Class predictions
classes = wf_fit.predict(test_data, type="class")
# Column: .pred_class
```

> **Important:** For `logistic_bayes`, use `type="prob"` for probabilities and `type="class"` for class labels. Do not use `type="numeric"`.

### Resampling a Bayesian logistic model

`fit_resamples()` asks each fold for a numeric prediction. `logistic_bayes` has no numeric type, so this used to fail on every fold. The resampling code now predicts probabilities for this model and scores the posterior-mean probability against the 0/1 outcome, the same convention binomial `glm` uses for its `numeric` type.

```python
import numpy as np, pandas as pd
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(42); n = 120
x1, x2 = rng.normal(size=n), rng.normal(size=n)
p = 1 / (1 + np.exp(-(0.5 + x1 - 0.8 * x2)))
binary = pd.DataFrame({"x1": x1, "x2": x2, "outcome": rng.binomial(1, p)})

wf = workflow().add_formula("outcome ~ x1 + x2").add_model(
    logistic_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42))
res = fit_resamples(wf, vfold_cv(binary, v=3, seed=42), metrics=metric_set(rmse, mae))
print(res.collect_metrics())
```

```text
  metric     value .resample     .config
0   rmse  0.433010    Fold01  config_001
1    mae  0.361671    Fold01  config_001
2   rmse  0.392277    Fold02  config_001
3    mae  0.303355    Fold02  config_001
4   rmse  0.444446    Fold03  config_001
5    mae  0.317665    Fold03  config_001
```

Because the estimate is a probability and the truth is 0 or 1, the RMSE here is the square root of the Brier score. It rewards well-calibrated probabilities. It is not accuracy, and class-label metrics aren't available through this route. The other classifiers that reject `type="numeric"` (`discrim_linear`, `discrim_quad` and `naive_bayes`) are not handled by this change.

## A Complete Bayesian Workflow

```python
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_rsample.initial_split import initial_time_split

# --- 1. Split data ---
split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()

# --- 2. Define Bayesian model with informative priors ---
spec = linear_reg(engine="pymc").set_args(
    prior_intercept="normal(0, 10)",
    prior_coefs="normal(0, 1)",        # Mildly regularizing
    prior_sigma="half_cauchy(2)",
    chains=4,
    draws=2000,
    tune=1000,
)

# --- 3. Fit ---
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
wf_fit = wf.fit(train)

# --- 4. Check convergence ---
outputs, coefficients, stats = wf_fit.extract_outputs()
print("Convergence diagnostics:")
print(stats)

# --- 5. Examine posterior ---
print("\nCoefficients (posterior summary):")
print(coefficients[["term", "estimate", "std_error", "lower_ci", "upper_ci"]])

# --- 6. Predictions with uncertainty ---
preds = wf_fit.predict(test, type="conf_int")
print(preds.head())
```


## Bayesian engines for time series, smooths and trees

Four more model types accept `engine="pymc"` and give you posterior uncertainty where the default engine gives a point fit. The PyMC engines for these types live in `py_parsnip/engines/pymc_arima.py`, `pymc_exp_smoothing.py`, `pymc_gam.py` and `pymc_bart.py`. They share the sampling arguments you met above (`draws`, `tune`, `chains`, `target_accept`, `random_seed`), which go through `set_engine("pymc", ...)`.

| Spec | What the `pymc` engine fits | Predictions | Use it when |
|------|-----------------------------|-------------|-------------|
| `arima_reg` | Bayesian SARIMA(p,d,q)(P,D,Q)s with regression errors | `numeric`, `conf_int`, `pred_int`, `quantile` | You need forecast bands that carry parameter uncertainty on a short series |
| `exp_smoothing` | Additive ETS state space, or the local-global-trend (LGT) model | same four | You want a smoothing model with uncertainty on its smoothing weights |
| `gen_additive_mod` | Penalised-spline additive model with a learned smoothness | `numeric`, `conf_int`, `pred_int` | You need smooth curves plus a credible band, such as demand against temperature |
| `mars` | BART, a sum of many small trees (`num_terms` trees) | `numeric`, `conf_int`, `pred_int` | You want a flexible nonlinear fit with a Bayesian band |

The `mars` row needs an explanation. R's `bayesmodels` has a reversible-jump Bayesian MARS, and the PyMC stack has no faithful sampler for it. This engine registers BART under the `mars` model type instead. `num_terms` becomes the number of trees (default 50), and `prod_degree` and `prune_method` have no BART meaning, so setting them raises a `UserWarning` and they are ignored.

The block below builds all four specs and registers nothing: it checks that each `(model, "pymc")` pair is in the engine registry, shows the arguments each spec carries, and then tries one fit on a synthetic monthly TTF series. The data is synthetic (a seeded random walk plus a 12-month cycle). This chapter was built in an environment without PyMC, so the fit is expected to stop at the dependency check, and the output shows the library's real message.

```python
import warnings
warnings.simplefilter("ignore")
import numpy as np
import pandas as pd
from py_parsnip import arima_reg, exp_smoothing, gen_additive_mod, mars
from py_parsnip.engine_registry import ENGINE_REGISTRY

rng = np.random.default_rng(22)
n = 96
ttf = pd.DataFrame({
    "date": pd.date_range("2018-01-01", periods=n, freq="MS"),
    "ttf": 20 + np.cumsum(rng.normal(0, 1, n)) + 4 * np.sin(2 * np.pi * np.arange(n) / 12),
})

mcmc = dict(draws=500, tune=500, chains=2, random_seed=1)
specs = {
    "arima_reg": arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                           seasonal_period=12, seasonal_ar=1).set_engine("pymc", **mcmc),
    "exp_smoothing": exp_smoothing(seasonal_period=12, trend="additive",
                                   season="additive").set_engine("pymc", **mcmc),
    "gen_additive_mod": gen_additive_mod(select_features=True,
                                         adjust_deg_free=8).set_engine("pymc", **mcmc),
    "mars": mars(num_terms=40).set_engine("pymc", **mcmc),
}

for name, spec in specs.items():
    registered = (name, "pymc") in ENGINE_REGISTRY
    print(f"{name:17s} registered={registered}  engine={spec.engine}")

try:
    specs["arima_reg"].fit(ttf, "ttf ~ date")
except ImportError as err:
    print("fit stopped:", err)
```

```text
arima_reg         registered=True  engine=pymc
exp_smoothing     registered=True  engine=pymc
gen_additive_mod  registered=True  engine=pymc
mars              registered=True  engine=pymc
fit stopped: PyMC and ArviZ are required for the 'pymc' engines. Install the Bayesian extra: pip install -e ".[bayes]"
```

Install the Bayesian extra with `pip install -e ".[bayes]"` to run the fits below. It pins `pymc` below 5.26 so it installs on NumPy 1.x, and it includes `pymc-bart` for the `mars` engine. The ARIMA likelihood runs a PyTensor scan for the moving-average terms, so keep `draws` and `chains` small while you iterate. The snippets after this are display only: PyMC isn't installed where this chapter was built, so none of them was run and no output is shown.

### Bayesian ARIMA and exponential smoothing

`arima_reg(engine="pymc")` differences the series with `(1 - B)^d (1 - B^s)^D`, then models the differenced series as a regression plus a multiplicative seasonal ARMA error. The likelihood is the conditional Gaussian likelihood, where innovations before the first full lag window are set to zero, as in the Stan programs behind R's `bayesmodels`. Forecasts are posterior predictive: every retained draw is simulated forward with fresh innovations and summed back through the differencing, so the bands include both parameter and innovation noise.

```py
fit = specs["arima_reg"].fit(ttf, "ttf ~ date")
outputs, coefficients, stats = fit.extract_outputs()
future = pd.DataFrame({"date": pd.date_range(ttf["date"].iloc[-1], periods=13, freq="MS")[1:]})
band = fit.predict(future, type="conf_int")      # .pred, .pred_lower, .pred_upper
```

Engine arguments specific to this model are `prior_coef_scale` (the standard deviation of the truncated-normal AR and MA priors, default 0.5), `pp_draws` (forecast draws kept, default 500) and `level` (credible level of the coefficient table, default 0.95). The seasonal arguments need `seasonal_period >= 2`, and the engine raises a `ValueError` when fewer than 10 differenced rows remain beyond the lag window.

`exp_smoothing(engine="pymc")` is univariate. It rejects exogenous predictors, so write the formula as `ttf ~ date`. The default is additive-error ETS where the smoothing weights keep the usual ordering (`beta` below `alpha`, `gamma` below `1 - alpha`) and the starting level, trend and seasonal states are sampled. `damping=True` adds a damping parameter with a prior between 0.8 and 0.98. Pass `trend_type="lgt"` to `set_engine` for Smyl's local-global-trend model, which needs a strictly positive series and no seasonal component. Multiplicative error, trend or season raises `NotImplementedError`; use the `statsmodels` engine for those.

```py
lgt = exp_smoothing().set_engine("pymc", trend_type="lgt", **mcmc)
lgt_fit = lgt.fit(ttf, "ttf ~ date")
```

### Bayesian smooths and BART

`gen_additive_mod(engine="pymc")` builds a cubic B-spline basis for every numeric predictor with more than `adjust_deg_free` distinct values (default 10, minimum 4). The spline weights follow a second-order random walk, so the smoothing penalty is learned from the data instead of chosen. `select_features=True` swaps the penalty prior for a half-Cauchy that can shrink a whole term to near zero. Predictors with few distinct values enter linearly. Values beyond the training range are clamped to it for the smooth part, so the fitted curve goes flat outside the data while any linear terms keep extrapolating.

`mars(engine="pymc")` samples BART trees with PGBART and the noise scale with NUTS. The coefficient table reports each predictor's posterior variable-inclusion proportion as `estimate`, which tells you how often the trees split on that column. Read it as a ranking of how much the trees use a column, and don't read it as an effect size.

```py
gam_fit = specs["gen_additive_mod"].fit(demand, "gas_demand ~ temperature + wind + price")
bart_fit = specs["mars"].fit(demand, "gas_demand ~ temperature + wind + price")
_, bart_coefs, _ = bart_fit.extract_outputs()   # term, estimate (inclusion share), ...
bart_fit.predict(demand.tail(10), type="pred_int")
```

Here `demand` stands for a table you supply. For both of these engines `conf_int` is a credible interval for the mean function and `pred_int` adds the observation noise, the same distinction as in the prediction-types section above.

### Checking these fits

These engines report convergence in `stats` as the rows `max_rhat`, `min_ess_bulk`, `min_ess_tail` and `n_divergences` (raw values, not the `rhat_ok` flags above), and the state-space and tree models need those checks more than linear regression does. Tree structure can mix slowly, so a BART fit may report a low effective sample size; raise `draws` before you trust its band. A seasonal ARIMA with many parameters on 5 years of monthly data can sit on a ridge in the posterior, so compare its forecast with `arima_reg(engine="statsmodels")` on the same split. If the two disagree by more than the Bayesian band is wide, find out why before you use either.

## When to Go Bayesian

Use Bayesian models when:
- You have strong prior knowledge that should inform estimates
- Uncertainty quantification is a primary goal
- Data is limited and you need regularization through priors
- You want full posterior distributions, not just point estimates
- You need to propagate uncertainty through downstream analyses

Stick with frequentist models when:
- Speed is critical (MCMC is slower than OLS or gradient boosting)
- You have ample data and priors do not matter
- You only need point predictions, not distributions
- Convergence diagnostics add unwanted complexity

> **R Equivalent:** R's tidymodels ecosystem interfaces with Stan (via `rstanarm` or `brms`) for Bayesian modeling. py-tidymodels uses PyMC instead of Stan. The prior specification differs: R packages use function-based prior specification (`prior(normal(0, 1), class = b)`), while py-tidymodels uses string kwargs (`prior_coefs="normal(0, 1)"`).

## Deeper dives and the dashboard

The first fit, its coefficient table and its diagnostics above were run on seeded synthetic data and the printed output is real. The other blocks show the API shape and build on that fit; hand-written output that used to sit under two of them has been removed. Chapter 49 runs the same ideas with real printed results: the default priors assume standardised data (a default-prior fit on an unscaled target had test RMSE 86.4 against 21.6 with scaled priors, although both converged), the actual `check_convergence` thresholds, the four `predict` types (`numeric`, `conf_int`, `posterior`, `predictive`; `pred_int` is not supported), posterior predictive checks, and hierarchical, Poisson and logistic engines. Chapter 51 covers `dynamic_reg` and sequential updating.

**Dashboard.** `poisson_bayes` and `logistic_bayes` are in the dashboard's model catalogue under Bayesian; the PyMC `linear_reg` engines are library-only there, and SHAP for PyMC models returns a 422 from the dashboard.

## Summary

Bayesian modeling in py-tidymodels provides full posterior inference:

1. The `pymc` engine fits Bayesian linear regression with MCMC sampling
2. Priors are specified as string kwargs: `prior_coefs="normal(0, 1)"`
3. Convergence is checked via `rhat_ok`, `ess_ok`, and `divergences_ok` in stats
4. Four prediction types: `"numeric"`, `"conf_int"`, `"posterior"`, `"predictive"`
5. The `pymc_hierarchical` engine supports multilevel models with partial pooling
6. `poisson_bayes` and `logistic_bayes` extend to count and binary outcomes

## Exercises

1. **Prior Sensitivity**: Fit the same model with `prior_coefs="normal(0, 0.1)"` (strong regularization), `"normal(0, 1)"` (moderate), and `"normal(0, 100)"` (weak). How do the posterior coefficient estimates and intervals change?

2. **Convergence Practice**: Fit a model with only 100 draws and 50 tune steps. Check convergence diagnostics. Then increase to 2000/1000. How do the diagnostics improve?

3. **Bayesian vs. Frequentist**: Fit the same formula with `linear_reg()` (OLS) and `linear_reg(engine="pymc")`. Compare coefficients. With enough data, do they converge?

4. **Posterior Predictive Checks**: Generate predictions with `type="predictive"` for the training data. Compare the distribution of predictions to the distribution of actual values. Are they similar?

5. **Hierarchical Pooling**: Fit a hierarchical model on panel data where one group has only 5 observations. Compare that group's coefficients to those from a non-hierarchical `fit_nested()`. Does partial pooling stabilize the estimates?
