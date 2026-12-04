# LM + GAM Residuals Model Guide

**Last Updated:** 2026-03-16
**Status:** Production Ready
**Audience:** Analysts familiar with linear regression who need smooth non-linear corrections
**Estimated Reading Time:** 10 minutes

---

## Table of Contents

1. [What is lm_gam?](#what-is-lm_gam)
2. [When to Use It](#when-to-use-it)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Parameter Reference](#parameter-reference)
6. [Linear Stage Variants](#linear-stage-variants)
7. [GAM Stage Configuration](#gam-stage-configuration)
8. [Confidence Intervals](#confidence-intervals)
9. [Interpreting Outputs](#interpreting-outputs)
10. [Comparison with Related Models](#comparison-with-related-models)
11. [Tuning Guide](#tuning-guide)
12. [Troubleshooting](#troubleshooting)

---

## What is lm_gam?

`lm_gam` is a two-stage hybrid regression model:

1. **Stage 1 — Linear Model**: fits OLS, Ridge, Lasso, or ElasticNet on the predictors
2. **Stage 2 — GAM on Residuals**: fits a `LinearGAM` (via `pygam`) on the linear model's residuals

**Combined prediction:**
```
prediction = linear_pred + gam_residual_correction
```

This design keeps the **linear coefficients interpretable** (they tell the primary story) while letting the GAM pick up **smooth non-linear patterns** that a pure linear model misses.

`lm_gam` is the inverse of `gam_boost`:
- `lm_gam`: Linear first → GAM on residuals (prioritize linear interpretability)
- `gam_boost`: GAM first → XGBoost on residuals (prioritize non-linear flexibility)

---

## When to Use It

**Good fit for `lm_gam`:**
- Your domain requires interpretable linear coefficients (e.g., economics, clinical studies)
- You suspect smooth non-linear deviations from linearity (e.g., diminishing returns, seasonal curves)
- You want a transparent baseline + correction architecture
- Stakeholders need to understand the model in terms of linear effects

**Not ideal for `lm_gam`:**
- Highly non-linear data with no linear structure — use `gen_additive_mod` directly
- Data with complex interactions and discontinuous patterns — use `boost_tree` or `rand_forest`
- Time series with autocorrelation — use `arima_reg`, `prophet_reg`, or hybrid time series models

---

## Installation

`lm_gam` requires `pygam`:

```bash
pip install pygam
```

All other dependencies (`scikit-learn`, `pandas`, `numpy`) are already included in py-tidymodels.

---

## Quick Start

```python title="Illustrative: fail. FileNotFoundError: [Errno 2] No such file or directory: 'your_data.csv'"
from py_parsnip import lm_gam
from py_workflows import workflow
from py_rsample import initial_time_split

# Load your data
import pandas as pd
df = pd.read_csv("your_data.csv")
train, test = initial_time_split(df, prop=0.8)

# 1. Create model spec (default: OLS + GAM with 10 splines)
spec = lm_gam()

# 2. Build and fit workflow
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
fit_result = wf.fit(train)

# 3. Predict
preds = fit_result.predict(test)
print(preds.head())

# 4. Extract outputs (3-DataFrame pattern)
outputs, coefs, stats = fit_result.extract_outputs()
print(coefs[["variable", "coefficient"]])  # linear stage coefficients
```

**Direct fit shorthand** (without explicit workflow):
```python title="Illustrative: NameError. NameError: name 'lm_gam' is not defined"
spec = lm_gam()
fit_result = spec.fit(train, "y ~ x1 + x2 + x3")
preds = fit_result.predict(test)
```

---

## Parameter Reference

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `penalty` | float or None | `None` | Regularization strength for linear stage. `None` or `0.0` = OLS; `>0` enables Ridge/Lasso/ElasticNet. |
| `mixture` | float or None | `None` | L1/L2 mixing ratio. `0.0` = Ridge, `1.0` = Lasso, `(0, 1)` = ElasticNet. Only used when `penalty > 0`. |
| `intercept` | bool | `True` | Whether to fit an intercept in the linear stage. |
| `n_splines` | int | `10` | Number of spline basis functions per predictor in the GAM stage. Higher = more flexible, more risk of overfitting. |
| `select_splines` | bool | `False` | If `True`, uses `pygam.gridsearch()` to auto-tune GAM lambda. Slower but can improve accuracy. |
| `engine` | str | `"hybrid_lm_gam"` | Computational engine. Only one engine available. |

---

## Linear Stage Variants

The `penalty` and `mixture` parameters control which linear estimator is used in Stage 1:

```python title="Illustrative: NameError. NameError: name 'lm_gam' is not defined"
# OLS (default) — no regularization
spec = lm_gam()

# Ridge — L2 regularization, keeps all features but shrinks coefficients
spec = lm_gam(penalty=0.5, mixture=0.0)

# Lasso — L1 regularization, can zero out coefficients (feature selection)
spec = lm_gam(penalty=0.5, mixture=1.0)

# ElasticNet — blend of L1 and L2
spec = lm_gam(penalty=0.5, mixture=0.5)

# No intercept (rare — use when data is already centered)
spec = lm_gam(intercept=False)
```

**Choosing regularization strength:**
- Start with `penalty` in the range `[0.01, 10.0]`
- Use `tune_grid()` or `tune_random()` for data-driven selection (see [Tuning Guide](#tuning-guide))
- Ridge (`mixture=0.0`) is preferred when all features are expected to contribute
- Lasso (`mixture=1.0`) is preferred when you want automatic feature selection

---

## GAM Stage Configuration

The GAM stage corrects smooth non-linear residuals from the linear stage.

```python title="Illustrative: NameError. NameError: name 'lm_gam' is not defined"
# More flexible GAM (more splines)
spec = lm_gam(n_splines=20)

# Less flexible GAM (fewer splines, reduces overfitting on small datasets)
spec = lm_gam(n_splines=5)

# Auto-tune GAM lambda via gridsearch (slower but robust)
spec = lm_gam(select_splines=True)

# Combined: Ridge + flexible GAM with auto-selection
spec = lm_gam(penalty=0.1, mixture=0.0, n_splines=15, select_splines=True)
```

**Guidelines for `n_splines`:**
- Default (`10`) works well for most datasets with 100–10,000 rows
- Decrease to `5–7` for small datasets (< 100 rows) to avoid overfitting
- Increase to `15–25` for large datasets or highly curved relationships
- `select_splines=True` makes the choice automatically but adds computation time

---

## Confidence Intervals

`lm_gam` supports prediction intervals via `type="conf_int"`:

```python title="Illustrative: NameError. NameError: name 'fit_result' is not defined"
preds_ci = fit_result.predict(test, type="conf_int")
# Returns: .pred, .pred_lower, .pred_upper
print(preds_ci.head())
```

The intervals come from `pygam`'s built-in prediction intervals for the GAM correction stage.
They represent **95% prediction intervals** by default.

You can also use conformal prediction for distribution-free coverage guarantees:
```python title="Illustrative: NameError. NameError: name 'fit_result' is not defined"
preds_conformal = fit_result.conformal_predict(test, alpha=0.05)
```

---

## Interpreting Outputs

`extract_outputs()` returns the standard three-DataFrame pattern:

```python title="Illustrative: NameError. NameError: name 'fit_result' is not defined"
outputs, coefs, stats = fit_result.extract_outputs()
```

### 1. `outputs` — Observation-Level

Includes standard columns plus `lm_gam`-specific decomposition:

| Column | Description |
|--------|-------------|
| `actuals` | True target values |
| `fitted` | Combined prediction (linear + GAM correction) |
| `residuals` | `actuals - fitted` |
| `lm_fitted` | Linear stage prediction only |
| `gam_correction` | GAM residual correction only |
| `split` | `"train"` or `"test"` |

```python title="Illustrative: NameError. NameError: name 'outputs' is not defined"
# Inspect the decomposition
print(outputs[["actuals", "lm_fitted", "gam_correction", "fitted"]].head())

# How large is the GAM correction?
print("Mean abs GAM correction:", outputs["gam_correction"].abs().mean())
```

### 2. `coefs` — Linear Stage Coefficients

```python title="Illustrative: NameError. NameError: name 'coefs' is not defined"
print(coefs[["variable", "coefficient"]])
# variable     coefficient
# (Intercept)  1.234
# x1           2.501
# x2          -0.891
```

Note: Standard errors and p-values are `NaN` for Ridge/Lasso/ElasticNet (regularized estimators
do not provide valid inferential statistics). Use OLS (`penalty=None`) if inference is needed.

### 3. `stats` — Model-Level Metrics

```python title="Illustrative: NameError. NameError: name 'stats' is not defined"
# Performance metrics (train and test splits)
mask = stats["split"].isin(["train", "test"])
print(stats[mask][["metric", "value", "split"]])

# GAM-specific diagnostics
gam_cols = ["gam_aic", "gam_gcv", "gam_pseudo_r2", "n_splines"]
print(stats[stats["metric"].isin(gam_cols)][["metric", "value"]])
```

| GAM Metric | Description |
|-----------|-------------|
| `gam_aic` | Akaike Information Criterion (lower = better) |
| `gam_gcv` | Generalized Cross-Validation score (lower = better) |
| `gam_pseudo_r2` | GAM pseudo-R² (explained deviance of the residual stage) |
| `n_splines` | Splines used per term |

---

## Comparison with Related Models

| Model | Stage 1 | Stage 2 | Interpretability | Flexibility | Best for |
|-------|---------|---------|-----------------|-------------|---------|
| `linear_reg` | Linear | — | High | Low | Fully linear data |
| `gen_additive_mod` | GAM | — | Medium | Medium | Non-linear, no linear story needed |
| `lm_gam` | Linear | GAM | High (linear coefs) | Medium | Linear story + smooth corrections |
| `gam_boost` | GAM | XGBoost | Medium | High | Non-linear primary + complex residuals |
| `boost_tree` | — | XGBoost | Low | Very High | Highly non-linear, interactions |

**Rule of thumb:**
- If the domain calls for a linear equation as the "model summary," use `lm_gam`
- If you need maximum predictive accuracy and interpretability is secondary, use `boost_tree`
- If you just need non-linearity without a linear baseline, use `gen_additive_mod`
- If residuals after GAM have complex patterns (not smooth), upgrade to `gam_boost`

---

## Tuning Guide

```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_tune import tune_grid, tune_random, tune
from py_tune import grid_regular, grid_random
from py_parsnip import lm_gam
from py_rsample import time_series_cv

# Define tunable spec
spec_tunable = lm_gam(
    penalty=tune(),
    mixture=tune(),
    n_splines=tune(),
)

# Define resamples
resamples = time_series_cv(train, initial=100, assess=30, skip=15, date_column='date')

# Grid search
grid = grid_regular(
    {
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"values": [0.0, 0.5, 1.0]},
        "n_splines": {"values": [5, 10, 15]},
    },
    levels=3,
)

wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec_tunable)

results = tune_grid(
    wf,
    resamples=resamples,
    grid=grid,
    metrics=["rmse", "mae"],
)

best = results.select_best(metric="rmse")
print(best)

# Finalize with best parameters
final_spec = lm_gam(
    penalty=best["penalty"].iloc[0],
    mixture=best["mixture"].iloc[0],
    n_splines=int(best["n_splines"].iloc[0]),
)
```

**Random search** (faster for large grids):
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec_tunable)

results = tune_random(
    wf,
    resamples=resamples,
    n_iter=20,
    metrics=["rmse"],
)
```

---

## Troubleshooting

### `ImportError: pygam is required for lm_gam`
```bash
pip install pygam
```

### `ValueError: Predictors contain NaN values`
Add imputation to a recipe before `lm_gam`:
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_recipes import recipe
from py_workflows import workflow

rec = recipe("y ~ x1 + x2 + x3", data=train)
rec = rec.step_impute_median(["x1", "x2", "x3"])

wf = workflow().add_recipe(rec).add_model(lm_gam())
fit_result = wf.fit(train)
```

### GAM warnings about convergence
These are usually harmless but can indicate:
- Too many splines for the data size: try `n_splines=5` or `n_splines=7`
- Highly multicollinear features: consider `step_pca()` or `step_vif()` in a recipe
- Very large datasets: `select_splines=True` with `gridsearch()` may help stabilize

### Standard errors are NaN in coefficients
This is expected for Ridge/Lasso/ElasticNet. If you need inferential statistics (p-values,
confidence intervals on coefficients), use `penalty=None` (OLS) for the linear stage.

### GAM pseudo-R² is low despite good overall RMSE
This means the GAM residual correction is small — the linear stage is already capturing
most of the signal. This is actually a good sign: it confirms the data is predominantly
linear and `lm_gam` is appropriate.

---

## See Also

- **Example notebook**: `examples/40_lm_gam_demo.ipynb`
- **Complete Model Reference**: `quickstart/COMPLETE_MODEL_REFERENCE.md` (Section 9: Hybrid Models)
- **Workflow Reference**: `quickstart/COMPLETE_WORKFLOW_REFERENCE.md`
- **Related model — GAM**: `gen_additive_mod` in `py_parsnip/models/gen_additive_mod.py`
- **Related model — GAM+Boost**: `gam_boost` in `py_parsnip/models/gam_boost.py`
