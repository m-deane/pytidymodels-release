# Bayesian price elasticity

Decision memo. 2026-12-02. Inbox `cmtwlzzp20015f0v5czoi3xoi`.

**Working assumption (`pypricing-home`).** The sketch below lives in this repository, as a documented use of `py_bayes`, `py_sensitivity`, and `py_optimize`. A standalone repository is the alternative, with the trade-off in the last section. No `pypricing` package exists here. A search of this tree found no `pypricing` directory.

## Problem

A pricing question has three parts that this library already splits across packages:

1. A demand equation whose price coefficient is an elasticity, with a posterior rather than a point estimate.
2. A check that the fitted prediction actually moves by about that percent when price moves by one percent.
3. A search for a price, inside bounds, that improves a margin or revenue objective on that fitted model.

Building a new estimator before those three calls are written down would duplicate engines that already sample, shock, and search.

## What `py_bayes` and `py_sensitivity` already give

`py_bayes` registers four PyMC engines on existing specs (`py_bayes/__init__.py`): `linear_reg` / `pymc`, `linear_reg` / `pymc_hierarchical`, plus Poisson and logistic. Priors are strings (`normal(0, 5)`, `half_cauchy(5)`). `check_convergence` reports R-hat, ESS, and divergences. `compare_priors` refits under alternate priors. Install is the optional extra `pip install -e ".[bayes]"` (`pyproject.toml`).

Hierarchical partial pooling is `linear_reg().set_engine("pymc_hierarchical", group_varying_slopes=[...])` and `fit_global(..., group_col=)`. A slope that varies by group is the usual partial-pooled elasticity when that slope is on `log(price)` and the outcome is `log(quantity)`.

`dynamic_reg` (raw path, `pymc` only) lets each coefficient follow a Gaussian random walk. The factory docstring names a fading marketing elasticity as the motivating case (`py_parsnip/models/dynamic_reg.py`). It needs a date column. It is a different model from `pymc_hierarchical`. This pass found no engine that is both hierarchical and a dynamic linear model.

`py_sensitivity` method `"elasticity"` is a finite difference on a fitted model (`py_sensitivity/engines/scenario.py`, `run_elasticity`). Importance is the absolute value of `(% change in mean prediction) / (% change in the input)` at `shock_pct` (default 0.01). The signed number is `sign_elasticity`. A baseline prediction whose mean is about 0 returns NaN and warns. On a recipe workflow the method is raw-input only (`py_sensitivity/core.py`, `_RAW_ONLY_ON_RECIPE`). Call shape, forwarded through `WorkflowFit.sensitivity`:

```python
fit.sensitivity(data, method="elasticity", variables=["price"], shock_pct=0.01)
```

Chapter 63 of the textbook is PDP, ICE, and ALE on a synthetic gasoil crack. Chapter 64 is the shock, tornado, and elasticity reader. Those chapters describe how a fitted model moves. They do not estimate a demand elasticity.

`optimize_inputs` searches decision columns on a stored fit by calling `predict`. It does not refit and it does not push posterior draws through the objective (`docs/design/optimisation.md`).

These are different numbers. On `log(q) ~ log(p)`, the posterior of the `log_p` coefficient is the elasticity. `method="elasticity"` shocks whatever column you name. Shocking a column that is already a log moves the log by one percent, which is not a one-percent move in price. The finite-difference check belongs on raw price, with the log applied inside the formula or the recipe.

## Proposed API sketch

No new function is required for the posterior. This is the existing call, with names that make the elasticity the coefficient:

```python
spec = linear_reg().set_engine(
    "pymc_hierarchical",
    group_varying_intercept=True,
    group_varying_slopes=["log_price"],
    prior_group_slope_mean="normal(-1, 1)",
    prior_group_slope_sd="half_cauchy(0.5)",
)
fit = spec.fit_global(
    data,
    "log_qty ~ log_price + promo",
    group_col="sku",
)
```

`extract_outputs()` already returns the coefficient table (variable, coefficient, std_error, interval). For this formula the `log_price` row is the elasticity summary. Group-varying slopes come back per group from the hierarchical engine. Confirm the column layout against `tidy()` before anyone builds a helper on top of it.

A finite-difference check on the same fit, shocking raw price, needs the recipe or the formula to own the log. One shape:

```python
fit.sensitivity(frame, method="elasticity", variables=["price"], shock_pct=0.01)
```

A later helper, only if the calls above are awkward in practice, would be a reader and not an engine:

```python
posterior_elasticity(fit, term="log_price", hdi_prob=0.9) -> DataFrame
# columns: group, term, mean, sd, hdi_low, hdi_high
```

That reader would pull draws from the fitted InferenceData. It would not sample again. A posterior over the optimal price (push each draw through `optimize_inputs`) is a second helper and a larger job, because `optimize_inputs` today scores the posterior mean prediction.

## Data needs

| Column | Role |
| --- | --- |
| quantity, strictly positive | log outcome |
| price, strictly positive | log regressor; the shocked column in the finite-difference check |
| sku or other group id | partial pooling via `group_col` |
| date | only for `dynamic_reg` |
| promo, season, or other shifters | so price is not the only thing moving with quantity |
| unit cost or margin | only if the third step searches a price |

This memo uses no private series. Zeros and missing prices have to be dropped or modelled outside the log. The regression posterior equals a causal price elasticity only when the equation is the demand equation. This catalogue has `causal_forest` and the T/S/X/R learners. It has no 2SLS or instrumental-variable spec (model list in `CLAUDE.md` and `py_parsnip/models/`).

## Effort

| Slice | Size | What it is |
| --- | --- | --- |
| Write the three calls into a notebook or a short user-guide page | S | No new package |
| `posterior_elasticity` reader on an existing PyMC fit | M | One function, tests on a simulated log-log draw |
| Posterior over the optimal price | M to L | Repeated `optimize_inputs` across draws |
| Standalone product with its own UI | L | Separate repository, dependency pin, no engine copies |

## Risks

- Log of zero or of a non-positive price.
- Shocking `log_price` and reading the result as a price elasticity.
- Treating the regression coefficient as causal when price is chosen by the seller.
- Hierarchical MCMC cost (`[bayes]` extra, PyMC and PyTensor). `dynamic_reg` does not implement `ModelFit.update`.
- Elasticity NaN when the mean prediction is about 0. On a log outcome the prediction is a log, and the finite difference is then an elasticity of the log unless the check is done on the exp scale. The helper should document which scale it reports.
- A new repository that copies `pymc_linear_reg.py` or `scenario.py` will drift from this tree.

## Standalone repository

If the product has to ship under its own name, licence, or client boundary, the home is a new repository that depends on this package and calls `linear_reg`, `WorkflowFit.sensitivity`, and `optimize_inputs`. The trade-off: a clean boundary and a licence that can differ for the pricing layer, against a pin to keep, a second test suite, and no right to fork the engines. Copying the PyMC engines into that repository duplicates sampling code that this tree already maintains.

Under the working assumption, do not open that repository yet. The first useful artefact is the existing three calls on a log-log formula.

## Decisions needed from the user

1. Accept the in-repo recipe (log-log hierarchical fit, raw-price elasticity check, `optimize_inputs` only when a margin column exists), defer it, or kill it.
2. Home: stay inside py-tidymodels2, or open a standalone repository that depends on it and does not copy engines. The assumption in this memo is the in-repo home.
3. Whether a `posterior_elasticity` reader is worth a follow-up, or the coefficient table is enough.
4. Whether any series in hand is a demand equation (price set outside the quantity) or only a predictive relationship. That choice decides if the coefficient may be used as a price elasticity.
