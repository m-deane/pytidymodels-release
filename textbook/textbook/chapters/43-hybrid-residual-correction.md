# Chapter 32: The Hybrid Residual-Correction Family

Chapter 35 works `arima_boost` and `prophet_boost`. Chapter 182 catalogs the rest of the hybrid family. Chapter 33 teaches *panel-level* residual boosting (`NestedWorkflowFit.fit_residuals()`). This chapter is the missing walkthrough for the **purpose-built residual-correction specs**: `lm_boost`, `ets_boost`, `stl_boost`, `gam_boost`, and `lm_gam`.

Companion QuickStart: [LM_GAM_GUIDE.md](../quickstart/LM_GAM_GUIDE.md) (linear first, then a GAM on residuals, the inverse of `gam_boost`).

![Style A: stage-1 (lm / ETS / STL) → remainder → stage-2 (boost / GAM). Not hybrid_model().](../images/style-a/sa_ch43_stage_stack.png)

## Learning Objectives

- Map each hybrid: classical / linear / GAM / STL / ETS stage-1 plus XGB (or GAM) stage-2
- Fit one non-ARIMA hybrid (`lm_gam` or `ets_boost`) and read `extract_outputs()`
- Choose `lm_gam` vs `gam_boost` (interpretable linear stage vs flexible stage-1)
- Contrast model-level hybrids with `NestedWorkflowFit.fit_residuals()` (Chapter 33)
- Know `hybrid_model()`'s raw-path limitation (Chapter 182: prefer purpose-built `*_boost`)

## One stack, five pairings

Every model in this chapter is the same arithmetic:

```
prediction = stage1_pred + residual_correction
```

Stage 1 is the story you can name (linear coefficients, ETS components, STL trend/seasonal, GAM smooths). Stage 2 is a booster (or, for `lm_gam`, a second smoother) that is allowed to eat only what stage 1 left behind.

![Hybrid residual-correction stack: lm_boost, ets_boost, stl_boost, and gam_boost add an XGBoost (or LightGBM/CatBoost) remainder; lm_gam adds a LinearGAM remainder. ŷ = stage-1 + stage-2. Prefer purpose-built specs over hybrid_model() for ARIMA/ETS.](../images/ch43_residual_boost_stack.png)

| Spec | Stage 1 | Stage 2 | Default engine | When it is the right tool |
|------|---------|---------|----------------|---------------------------|
| `lm_boost` | OLS / Ridge / Lasso / ElasticNet (`penalty`, `mixture`) | Gradient boosting | `hybrid_lm_xgboost` (also LightGBM / CatBoost) | Tabular mix of linear + leftover non-linearity |
| `ets_boost` | ETS (`error`, `trend`, `seasonal`) | XGBoost | `hybrid_ets_xgboost` | Seasonal level/trend you trust, plus exogenous leftovers |
| `stl_boost` | STL (`season_period`, `trend_deg` 0/1, `seasonal_deg` 0/1) | XGBoost | `hybrid_stl_xgboost` | Strong seasonal decomposition; remainder still structured |
| `gam_boost` | `LinearGAM` (`n_splines`, `select_features`) | XGBoost | `hybrid_gam_xgboost` | Smooth non-linearity first; trees mop interactions |
| `lm_gam` | Linear (same `penalty` / `mixture` as `lm_boost`) | `LinearGAM` | `hybrid_lm_gam` | Stakeholders need the linear equation; residuals are *smooth* |

`arima_boost` / `prophet_boost` (Chapter 35) sit on the same stack. `hybrid_model()` is the generic combinator underneath. **Do not** use it to invent an ARIMA+XGB pair. Chapter 182's executed pitfall: `hybrid_model()` is reliable only when **both** sub-models are standard-path (tabular). For genuine TS + booster pairings, use the purpose-built specs (they implement `predict_raw()`).

> **ETS / STL strings.** `trend` and `seasonal` on `ets_boost` are `None` or `"additive"` / `"multiplicative"` (aliases `"add"` / `"mul"`). The string `"none"`, in any case, is stored as `None` (`_ets_component` in `py_parsnip/engines/hybrid_ets_xgboost.py`), which leaves that component off. `stl_boost`: `trend_deg` and `seasonal_deg` are integers `0` or `1`. Booster knobs (`trees`, `tree_depth`, `learn_rate`, `stop_iter`, …) default to `None` = auto-resolved at fit time; pass an explicit value only to override.

## Worked example: `lm_gam` (no booster)

`lm_gam` is the teaching default here because it does not pull XGBoost (Chapter 182: LightGBM `lm_boost` can segfault in this environment; XGB wants `OMP_NUM_THREADS=1`). Install `pygam`. Stage 1 coefficients stay readable; stage 2 is a smooth correction.

```python title="lm_gam: linear story, then LinearGAM on the leftover"
import numpy as np
import pandas as pd
from py_parsnip import lm_gam, gam_boost
from py_workflows import workflow

rng = np.random.default_rng(42)
n = 80
x1 = rng.normal(0, 1, n)
x2 = rng.normal(0, 1, n)
# Linear main effects + a smooth leftover the OLS stage will miss
y = 2.0 * x1 - 0.8 * x2 + 0.35 * np.sin(2.0 * x1) + rng.normal(0, 0.2, n)
train = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

spec = lm_gam(n_splines=8)  # engine="hybrid_lm_gam"
fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train)
outputs, coefs, stats = fit.extract_outputs()

print(coefs[["variable", "coefficient"]].head())
print(outputs[["actuals", "lm_fitted", "gam_correction", "fitted"]].head())
```

```text
      variable  coefficient
0  (Intercept)     0.010835
1           x1     2.233020
2           x2    -0.843463
    actuals  lm_fitted  gam_correction    fitted
0  0.251332   0.306002        0.045534  0.351536
1 -2.001075  -1.753160       -0.056462 -1.809622
2  2.566185   1.992831        0.069957  2.062788
3  2.355524   2.433117        0.045085  2.478202
4 -2.536457  -3.337219        0.472870 -2.864349
```

![Left, the residual of the linear stage against x1 with the learned gam_correction curve and the true 0.35 sin(2 x1) leftover. Right, fitted against actual for the linear stage and the linear plus GAM fit.](../images/ch43_lm_gam_correction.png)

*Synthetic data, seed 42, 80 rows: y = 2 x1 - 0.8 x2 + 0.35 sin(2 x1) + noise.*

The correction curve follows the sine the linear stage cannot express. Training RMSE falls from 0.233 for the linear stage to 0.186 after the correction, and the mean absolute correction is 0.075.

The linear stage recovers the main effects (the true coefficients are 2.0 and -0.8; the fitted `x1` coefficient is a little high because the sine term leaks into it). In row 4 the correction is 0.47, the largest of these five rows, and it pulls `fitted` from -3.34 toward the actual value of -2.54.

`extract_outputs()` keeps the usual three frames. On `lm_gam`, `outputs` also carries `lm_fitted` and `gam_correction` so you can see how large the second stage is. A tiny mean-abs `gam_correction` is a *good* sign: the linear stage already had the story.

Ridge / Lasso / ElasticNet on stage 1:

```python
ridge = lm_gam(penalty=0.1, mixture=0.0, n_splines=8)
lasso = lm_gam(penalty=0.1, mixture=1.0, n_splines=8)
```

Standard errors on coefficients are `NaN` once `penalty > 0`, because regularized estimators do not give classical inference. Use `penalty=None` (OLS) when you need p-values.

> **Tip:** Prediction intervals via `predict(..., type="conf_int")` come from pygam on the correction stage. For a distribution-free wrap, call `fit.conformal_predict(test, alpha=0.05)` (Chapter 29 / 85).

## `lm_gam` vs `gam_boost`

They are inverses of each other, and neither aliases the other.

| Question | `lm_gam` | `gam_boost` |
|----------|----------|-------------|
| What is the *primary* story? | Linear coefficients | Smooth GAM terms |
| What eats the leftover? | `LinearGAM` | XGBoost |
| Flexibility of the remainder | Smooth only | Interactions, jumps |
| Extra install | `pygam` | `pygam` + XGBoost |

```python title="Same data, inverted stages — pick the story you will present"
# Interpretable linear + smooth leftover
lm_first = lm_gam(n_splines=8)

# Flexible smooth first + tree leftover (booster knobs auto-resolved if omitted)
gam_first = gam_boost(n_splines=8, trees=50, tree_depth=3, learn_rate=0.1)
```

If the leftover after a GAM is *not* smooth (interactions, spikes), `gam_boost` is the upgrade. If there is no linear story to defend, skip the hybrid and use `gen_additive_mod` or `boost_tree`.

## Time-series hybrids: `ets_boost` / `stl_boost`

These are raw-path models (date column required), like `arima_boost`. Stage 1 is a classical decomposer; stage 2 is XGBoost on the remainder. Fitting without exogenous columns emits a `UserWarning` (a shared family convention: the booster has nothing but the remainder series to learn from).

```python title="ETS then XGBoost; the string none is stored as None"
from py_parsnip import ets_boost, stl_boost

ets = ets_boost(
    error="add",
    trend="additive",
    seasonal="additive",
    seasonal_period=12,
    trees=50,
    tree_depth=3,
    learn_rate=0.1,
)
stl = stl_boost(
    season_period=12,
    trend_deg=1,
    seasonal_deg=1,
    trees=50,
    tree_depth=3,
    learn_rate=0.1,
)
```

`lm_boost` is the tabular cousin of the same idea (linear then trees). Engines: `hybrid_lm_xgboost` (default), `hybrid_lm_lightgbm`, `hybrid_lm_catboost`. Do not treat Chapter 182's LightGBM segfault as a reason to skip the XGB engine.

### Dates after recipes and row drops

`arima_boost`, `prophet_boost`, `ets_boost` and `stl_boost` share one date path. Each engine calls `ensure_dates_for_fit` (`py_parsnip/engines/hybrid_arima_boost.py:107`, `hybrid_prophet_boost.py:169`, `hybrid_ets_xgboost.py:187`, `hybrid_stl_xgboost.py:162`). If a recipe removed the date column, the helper restores it from the original training frame (`py_parsnip/utils/time_series_utils.py:268`). Row drops can leave gaps in the training index. `arima_boost` then forecasts with an explicit datetime index, so statsmodels can extend the series (`hybrid_arima_boost.py`, `_forecast_kwargs`). Use these specs rather than `hybrid_model()` when a recipe sits between the data and a TS model.

## Not Chapter 33's `fit_residuals()`

| | Model-level hybrid (`lm_boost`, `ets_boost`, …) | `NestedWorkflowFit.fit_residuals()` |
|---|---|---|
| What is stage 1? | Frozen into the spec | Whatever you already fitted per group |
| Scope | One series / one table | One residual model **per group** |
| Mutability | New `ModelFit` | Returns a **new** nested fit; original unchanged |
| Use when | You chose the pairing up front | Stage 1 is already in production and the leftover is structured |

Reach for Chapter 33 when the panel already has a nested linear (or other) fit and you want a second pass. Reach for this chapter when the *spec itself* is the two-stage model.

## What this chapter does not add

- Catalog pitfalls and executed LightGBM notes stay in Chapter 182.
- `arima_boost` / `prophet_boost` walkthrough stays in Chapter 35.
- Operator helpers (`detect_anomalies`, `predict_nowcast`) stay a Chapter 35 sidebar.

## Exercises

1. Fit `lm_gam()` and `linear_reg()` on the same frame. Compare `outputs["gam_correction"].abs().mean()` to the RMSE gap. When is the GAM stage doing real work?
2. Invert the stages: `lm_gam(n_splines=8)` vs `gam_boost(n_splines=8, trees=40)`. Which coefficients table can you read to a stakeholder?
3. Fit `ets_boost` with `seasonal=None` (auto) and again with `seasonal="additive"`. On a short series, which warning or residual pattern appears?
4. Try `hybrid_model(model1=arima, model2=boost)` only to confirm Chapter 182's raw-path hole, then replace it with `ets_boost` or `arima_boost`.
