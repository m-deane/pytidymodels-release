# Chapter 50: Time-Varying Regression and Sequential Bayes Update

Chapter 48 teaches `linear_reg(engine="pymc")` and `check_convergence()`. Chapter 182 catalogs `dynamic_reg`. This chapter is the teaching walkthrough that was missing: a time-varying linear model (a DLM) whose *coefficients walk*, and the four engines that can `update()` a posterior without refitting the whole history.

Companion notebook: `_md/48-dynamic-reg-and-online-bayes.ipynb`. Requires `[bayes]` (`pymc<5.26`). MCMC is slow; the snippets use tiny `draws`/`tune`.

![Style A: dynamic_reg walks β_t; ModelFit.update() on four PyMC engines moment-matches a new batch. DLM has no update().](../images/style-a/sa_ch41_walk_vs_update.png)

## Learning Objectives

- Fit `dynamic_reg` and read `coef_trace` vs last-timestep coefficients
- Check convergence with `rhat_ok` / `ess_ok` / `divergences_ok` (not `converged`)
- Sequentially update `linear_reg(engine="pymc")` with `ModelFit.update(new_data)`
- State the two documented holes: `dynamic_reg.update()` and SHAP on raw-path TS

## `dynamic_reg` is not `linear_reg` with a date column

`linear_reg` estimates one intercept and one coefficient per predictor. `dynamic_reg` (West & Harrison DLM; `pymc` engine only) lets the intercept **and each coefficient** follow an independent Gaussian random walk. Use it when the *relationship* is drifting, such as a fading elasticity or a regime that `arima_reg` would absorb into the residual.

It is a raw-path time series model: the training frame needs a date column, like `arima_reg` / `prophet_reg`.

![Walking coefficients vs sequential posterior update: linear_reg estimates one β for the window; dynamic_reg lets β_t random-walk (coef_trace is the trajectory, the coefficients table is the last t); ModelFit.update() moment-matches and reruns MCMC on four PyMC engines only; dynamic_reg.update() is a documented hole.](../images/ch41_dlm_walk_and_update.png)

Factory kwargs are only `prior_coef_drift`, `prior_sigma`, and `engine`. Dashboard MCMC knobs (`draws`, `chains`, `tune`, `target_accept`) are **not** factory arguments. Pass them to `set_engine` / `set_args`.

![Walking coefficients vs a single OLS snapshot: true β drifts from 1.8 to 0.4; dynamic_reg's coef_trace (schematic) follows the walk; linear_reg sits on the window average. extract_outputs() coefficients are the LAST t.](../images/ch41_coef_walk.png)

```python title="Fit dynamic_reg and read coef_trace vs last-t coefficients"
import numpy as np
import pandas as pd
from py_parsnip import dynamic_reg, linear_reg
from py_workflows import workflow

rng = np.random.default_rng(7)
n = 36
x1 = rng.standard_normal(n)
true_beta = np.linspace(1.8, 0.4, n)
dlm = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
    "x1": x1,
    "y": true_beta * x1 + rng.standard_normal(n) * 0.25,
})

spec = dynamic_reg().set_engine(
    "pymc", chains=1, draws=60, tune=60, progressbar=False, random_seed=0,
)
fit = workflow().add_formula("y ~ x1").add_model(spec).fit(dlm)

beta = np.asarray(fit.fit.fit_data["coef_trace"]["beta_x1"])
print(len(beta), float(beta[2]), float(beta[-1]))
_, coefs, stats = fit.extract_outputs()
print(coefs[["term", "estimate", "std_error", "lower_ci", "upper_ci"]].round(3))  # LAST timestep only
```

```text
36 1.8074187547860496 0.7992596425727754
        term  estimate  std_error  lower_ci  upper_ci
0  Intercept    -0.067      0.093    -0.246     0.120
1         x1     0.799      0.220     0.435     1.229
```

The trace has one value per time step: 1.81 at the third step (true value 1.78) and 0.80 at the last (true value 0.40). The last-step interval, 0.44 to 1.23, does not cover the true 0.40. That is what a 60-draw, one-chain demo gives you; the walk is followed, with a lag and a wide band.

Forecasting beyond the training window **holds the last state constant**. Uncertainty still grows (accumulated random-walk variance). A formula with exogenous `x1` needs `new_data` on `predict()` / `forecast()`, the same contract as ARIMAX.

```python
future = pd.DataFrame({
    "date": pd.date_range(dlm["date"].iloc[-1] + pd.Timedelta(days=1), periods=4, freq="D"),
    "x1": [0.0, 0.5, -0.5, 0.2],
})
print(fit.predict(future).head())
```

```text
      .pred
0 -0.067144
1  0.332486
2 -0.466774
3  0.092708
```

The four forecasts are the held last state applied to each future `x1`: intercept -0.067 plus 0.799 times `x1`.

Production fits need larger `draws`/`tune`/`chains` than this demo. Always call:

```python
from py_bayes.diagnostics import check_convergence
diag = check_convergence(fit.fit)   # ModelFit, not the idata blob
print(diag["rhat_ok"], diag["ess_ok"], diag["divergences_ok"])
```

```text
False False True
```

R-hat and ESS fail, as expected for 60 draws on one chain; there are no divergences.

One chain cannot compute a reliable Rhat. The tiny demo will warn; that is expected.

## Sequential update: four engines only

`ModelFit.update(new_data)` / `WorkflowFit.update(new_data)` moment-match the *current* posterior into new priors and run MCMC on **just the new batch**. Returns a new fit; the original is unchanged.

Supported: `linear_reg` (`pymc` / `pymc_hierarchical`), `poisson_bayes` (`pymc`), `logistic_bayes` (`pymc`). Hierarchical update draws brand-new groups from the moment-matched hyperprior.

```python
batch1 = pd.DataFrame({"x1": rng.standard_normal(24), "x2": rng.standard_normal(24)})
batch1["y"] = 1.5 * batch1["x1"] - 0.8 * batch1["x2"] + rng.standard_normal(24) * 0.3
batch2 = pd.DataFrame({"x1": rng.standard_normal(16), "x2": rng.standard_normal(16)})
batch2["y"] = 1.5 * batch2["x1"] - 0.8 * batch2["x2"] + rng.standard_normal(16) * 0.3

bayes = linear_reg().set_engine(
    "pymc", chains=1, draws=80, tune=80, progressbar=False, random_seed=1,
)
fit1 = bayes.fit(batch1, "y ~ x1 + x2")
fit2 = fit1.update(batch2)
print(fit1.fit_data["n_obs"], "->", fit2.fit_data["n_obs"])
print(fit1.fit_data.get("n_updates"), "->", fit2.fit_data.get("n_updates"))
```

This is an approximation (moment-matched priors) and falls short of a true sequential MCMC state. Use it for streaming batches; do a full-history refit when the approximation drifts.

## Documented holes (observed)

```python
try:
    fit.fit.update(dlm.tail(8))
except NotImplementedError as exc:
    print(exc)
# Sequential updating is not supported by the 'pymc' engine for model type
# 'dynamic_reg'. ... dynamic_reg does not implement update().

sk = linear_reg().fit(batch1, "y ~ x1 + x2")
try:
    sk.update(batch2)
except NotImplementedError:
    pass  # sklearn linear_reg has no update()

# py_interpret has ShapEngine / partial_effects — no top-level explain()
print(fit.explain(dlm))
# NotImplementedError: SHAP ... raw-path time-series engines (model_type='dynamic_reg')
```

Use `fit.sensitivity(method="pfi")` (Chapter 134) on raw-path TS fits; `explain()` / `explain_plot()` do not apply there.

Set `RUN_DYNAMIC_REG=0` in the companion notebook to skip the DLM cell.

## Executed re-run and the dashboard

Chapter 51 re-runs `dynamic_reg` and sequential updating with printed output. Two findings change how to read this chapter. First, `dynamic_reg` is hard to sample: a 2-chain, 300-draw fit on the `preem` file gave `max_rhat` 1.75 and a bulk ESS near 3, a 4-chain, 800-draw run on the raw scale still gave `max_rhat` 1.84, and z-scoring the data brought it to 1.28 (still not converged), so treat coefficient paths as a demonstration of the mechanics unless diagnostics pass. Second, `update()` on the first 40 `preem` rows versus a full refit gave slopes of 2.54 (updated) and 3.04 (refit) against 3.46 before the update; an update is an approximation to the refit, not a replacement. The hierarchical engine's update accepts a brand-new group.

**Dashboard.** `dynamic_reg` is in the model catalogue, and Model Details shows its coefficient table (screenshot `../images/dash/dash_details_dynamic_reg_coefficients.png`). The catalogue notes that a `dynamic_reg` run cannot be forecast from the Forecast tab because the PyMC workflow cannot be pickled, and the MCMC knobs (`draws`, `chains`, `tune`, `target_accept`) are routed through the executor, not `dynamic_reg()` arguments.

![dynamic_reg coefficients in Model Details](../images/dash/dash_details_dynamic_reg_coefficients.png)

## Exercises

1. Plot `coef_trace["beta_x1"]` against the known drifting `true_beta`. Does a `linear_reg` coefficient sit near the average of that path?
2. Call `update()` twice on `linear_reg(engine="pymc")`. Assert `n_updates` goes `0 → 1 → 2` and the first `ModelFit` is unchanged.
3. Confirm `dynamic_reg.update()` and sklearn `linear_reg.update()` both raise `NotImplementedError`.
