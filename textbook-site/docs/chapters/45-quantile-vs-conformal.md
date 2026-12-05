# Chapter 30: Quantile Intervals vs Conformal Prediction

Chapter 13 defines `pinball_loss`. Chapter 29 teaches five conformal methods. Chapter 81 shows two `boost_tree` fits via `set_args(quantile=)`. Chapter 182 catalogs `.pred_q05` / crossing risk. This chapter is the **decision lesson** that those four pieces never had: when the interval should be a *model*, and when it should be a *wrap*.

## Learning Objectives

- Fit `boost_tree(quantiles=[0.05, 0.5, 0.95], engine="xgboost")` and read `.pred_q*` / `.pred_lower`
- Fit `quantile_reg(quantile=0.9)` as a single-quantile linear alternative
- Score with `pinball_loss` / `quantile_score` vs `interval_coverage` / `winkler_score`
- Decide: conformal wraps *any* point model (Chapter 29); quantile *is* the model (asymmetric, can want to cross)
- Prefer `quantiles=` on one spec over two `set_args(quantile=)` workflows unless engines differ

## Two different questions

| | Quantile path | Conformal path |
|---|---|---|
| What you fit | A model whose loss *is* a quantile (`quantile_reg`, `boost_tree(quantile=)` / `quantiles=`) | Any point model (`linear_reg`, `arima_reg`, …) |
| What you call | `predict()` → `.pred_q05`, `.pred_q50`, `.pred_q95` | `conformal_predict(alpha=, method=)` → `.pred_lower` / `.pred_upper` |
| Contract | “This is the 5th / 50th / 95th percentile of *y \| x*.” | “At least \(1-\alpha\) of new points fall in the interval” (exchangeable / enbpi) |
| Tails | Can be asymmetric | Width set by residual scores, not a named percentile of \(y\) |
| Score | `pinball_loss`, `quantile_score` | `interval_coverage`, `interval_width`, `winkler_score` (Chapter 31) |

![Style A: quantiles= is the model (pinball, asymmetric tails); conformal_predict wraps any point model into a coverage band.](../images/style-a/sa_ch45_quantile_vs_wrap.png)

![Decision tree: wrap any point model with conformal_predict (coverage contract; score coverage/width/Winkler) versus fit boost_tree(quantiles=) or quantile_reg (distributional story; score pinball). Prefer one quantiles= spec over two set_args(quantile=) workflows. Both paths can stack.](../images/ch45_quantile_vs_conformal.png)

Use conformal when you already trust a point forecast and need a coverage guarantee. Use quantiles when the *decision* is a percentile (inventory at the 90th, a median that ignores outliers) or when the lower and upper tails should be allowed to move independently.

### The same data, both ways

The data below are heteroscedastic: the noise standard deviation grows from 0.4 to 3.9 as `x` runs from 0 to 10. One workflow fits `boost_tree(quantiles=[0.05, 0.5, 0.95])`; the other fits `linear_reg()` and wraps it with split conformal at `alpha=0.10`. Both give a 90 percent band, scored on 240 held-out rows.

```python
import numpy as np, pandas as pd
from py_parsnip import boost_tree, linear_reg
from py_workflows import workflow

rng = np.random.default_rng(45)
n = 800
x = rng.uniform(0, 10, n)
df = pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(0, 0.4 + 0.35 * x)})
train, test = df.iloc[:560], df.iloc[560:].sort_values("x").reset_index(drop=True)

q_spec = boost_tree(trees=80, tree_depth=3, learn_rate=0.1, quantiles=[0.05, 0.5, 0.95], engine="xgboost")
qp = workflow().add_formula("y ~ x").add_model(q_spec).fit(train).predict(test)
cp = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train).conformal_predict(test, alpha=0.10, method="split", random_state=45)

for lab, lo, hi in [("quantile", qp[".pred_q05"], qp[".pred_q95"]), ("conformal", cp[".pred_lower"], cp[".pred_upper"])]:
    inside = ((test["y"] >= lo) & (test["y"] <= hi)).mean()
    w = hi - lo
    print(f"{lab:9s} coverage {inside:.3f} | mean width {w.mean():.2f} | x<5 {w[test['x'] < 5].mean():.2f} | x>=5 {w[test['x'] >= 5].mean():.2f}")
```

```text
quantile  coverage 0.921 | mean width 10.60 | x<5 9.34 | x>=5 11.87
conformal coverage 0.963 | mean width 9.70 | x<5 9.70 | x>=5 9.70
```

![Two panels of the same 240 test points. Left, the quantile band from boost_tree is narrow at small x and widens as x grows but is stepped and ragged. Right, the conformal band around the linear fit has one constant width.](../images/ch45_quantile_vs_conformal_band.png)

*Synthetic data, seed 45: y = 2x plus noise whose spread grows with x; 560 training rows, 240 test rows. Both use the split conformal calibration draw fixed by `random_state=45`, so the right panel matches the block above (coverage 0.96, width 9.7). Without `random_state` each call draws a new calibration split.*

Both bands cover at least the nominal 90 percent here (the quantile band 0.92; the conformal band 0.96 for this split, and 0.85 to 0.96 with a median of 0.93 over 20 calibration splits), so coverage alone does not separate them. The widths do. Split conformal on one linear fit uses a single residual quantile, so its band has one width at every `x` (9.7 for this split; 6.6 to 10.1 over the 20 splits): too wide where the noise is small and too narrow where it is large. The quantile model lets the band follow the noise. Its price is a jagged edge, a wider band overall, and a decision to make about which of the two stories your reader needs.

## Model-side: `boost_tree(quantiles=)`

`quantile` and `quantiles` are mutually exclusive. XGBoost and LightGBM only (CatBoost raises). `quantiles=[…]` fits **one booster per level**, then returns the median as `.pred`, the lowest/highest as `.pred_lower` / `.pred_upper`, and every level as `.pred_qXX` (`0.05` → `.pred_q05`).

```python title="One spec, three quantile boosters — not two set_args workflows"
from py_parsnip import boost_tree, quantile_reg
from py_workflows import workflow

# Multi-quantile (preferred when you want a band from one fit)
spec = boost_tree(
    trees=80,
    tree_depth=3,
    learn_rate=0.1,
    quantiles=[0.05, 0.5, 0.95],
    engine="xgboost",
)

# Single percentile (pinball at one level)
q90 = boost_tree(trees=80, quantile=0.9, engine="xgboost")
```

```python
# Illegal — ValueError: Cannot set both 'quantile' and 'quantiles'.
# boost_tree(quantile=0.9, quantiles=[0.1, 0.9])
```

Chapter 81's production pattern of two workflows (`.set_args(quantile=0.10)` and `.set_args(quantile=0.90)`) is valid when you truly want two independently tuned engines. For one XGB spec, pass `quantiles=` once.

Independent per-quantile boosters can *want* to cross (`.pred_q05 > .pred_q50`). The XGB/LGB engines apply a per-row cumulative-max so the returned columns are monotone. That is a post-process and no joint quantile model, so do not treat the band as a single generative distribution.

`type="quantile"` on `predict()` requires a fit that used `quantiles=`. Otherwise you get a `ValueError` telling you to set `quantiles=[…]` on the spec.

## Model-side: `quantile_reg`

Linear (sklearn `QuantileRegressor`). One quantile per spec. Default `0.5` is median regression.

```python title="Linear quantile — one percentile per spec"
median = quantile_reg()                    # quantile=0.5
upper = quantile_reg(quantile=0.9)
ridge_q = quantile_reg(quantile=0.9, penalty=0.1)

wf = workflow().add_formula("y ~ x1 + x2").add_model(upper)
```

For a band you fit two (or three) specs. There is no `quantiles=` list on `quantile_reg`. That is the right API when you want a *linear* 90th percentile you can read as coefficients, which a tree band cannot give you.

## Quantile mode via `set_mode()` and MCP

The same models accept the quantile mode directly, with the levels given as probabilities:

```python
from py_parsnip import boost_tree, quantile_reg

lin_q = quantile_reg(engine="sklearn").set_mode("quantile regression", quantile_levels=[0.1, 0.9])
gbm_q = boost_tree(engine="xgboost").set_mode("quantile regression", quantile_levels=[0.05, 0.5, 0.95])
```

Supported engines are `quantile_reg` with `sklearn`, and `boost_tree` with `lightgbm`, `xgboost` or `catboost` (`py_parsnip/quantile_mode.py`, `_SUPPORTED`). Other engines raise. Columns are named by level (`.pred_q0.1`, `.pred_q0.9`, `.pred_q0.05`). `.pred` appears only when 0.5 is requested, and `.pred_lower` / `.pred_upper` are not added. Use the level names when you score with `pinball_loss`. `quantile_levels` given without the quantile mode raises `ValueError` from `ModelSpec.set_mode` (`py_parsnip/spec.py`). The factory argument `quantiles=` on `boost_tree(engine="catboost")` is a different path: `catboost_boost_tree.py` refuses it and tells you to use `xgboost` or `lightgbm`.

The MCP tools `add_model` and `build_and_fit_workflow` take the same pair as `mode="quantile regression"` and `quantile_levels="0.1,0.5,0.9"`. The values are applied with `set_mode` rather than passed to the factory (`py_mcp/tools/model_params.py`, `build_model_spec`). Pass both arguments together.

## Scoring: do not mix the metrics

```python title="Pinball for a named quantile; coverage/Winkler for an interval"
from py_yardstick.metrics import (
    pinball_loss,
    quantile_score,
    interval_coverage,
    interval_width,
    winkler_score,
)

# After boost_tree(quantiles=[0.05, 0.5, 0.95]) …
# preds has .pred_q05 / .pred_q50 / .pred_q95
pinball_loss(y, preds[".pred_q95"], quantile=0.95)
quantile_score(y, preds, alphas=[0.05, 0.5, 0.95])

# After conformal_predict(test, alpha=0.05) …
# coverage: (truth, lower, upper) — no alpha argument
# width: (lower, upper) only
# winkler: (truth, lower, upper, alpha=)
interval_coverage(y, preds[".pred_lower"], preds[".pred_upper"])
interval_width(preds[".pred_lower"], preds[".pred_upper"])
winkler_score(y, preds[".pred_lower"], preds[".pred_upper"], alpha=0.05)
```

`pinball_loss` returns the usual `metric` / `value` frame. At `quantile=0.5` it is \(0.5 \times\) MAE. `quantile_score` averages pinball across `.pred_qXX` columns.

Coverage / Winkler belong to **intervals**, including conformal bands *and* a quantile model's `.pred_lower` / `.pred_upper`. They do not know whether the band came from MAPIE or from two quantiles.

## Wrap-any-model: conformal (Chapter 29)

```python title="Distribution-free wrap — five methods, one API"
preds = wf_fit.conformal_predict(test, alpha=0.05, method="auto")
# .pred, .pred_lower, .pred_upper, .conf_method
```

Methods: `split`, `cv+`, `jackknife+`, `enbpi` (serial dependence), `auto`. Details and `compare_conformal()` stay in Chapter 29. Time series: prefer `enbpi` when exchangeability is a lie.

You can stack the paths: fit `boost_tree(quantiles=…)` for a distributional story, then still call `conformal_predict()` if a downstream SLA is a coverage number rather than a named percentile.

## Decision checklist

1. **Need a coverage SLA on a model you already like?** Conformal. Do not refit as a quantile model just to draw a band.
2. **Need the 90th percentile of demand / loss?** `quantile_reg` (linear, readable) or `boost_tree(quantile=0.9)` (flexible).
3. **Need a 5–95 band from trees?** One `boost_tree(quantiles=[0.05, 0.5, 0.95])` replaces two Chapter 81 `set_args` workflows.
4. **Need both a percentile and a coverage wrap?** Quantile first, conformal second, and say which metric you are quoting.

## What this chapter does not add

- The five conformal method trade-offs: Chapter 29 (already taught).
- Interval metric algebra: Chapter 31.
- Catalog crossing-check on a 40-row frame: Chapter 182.

## Exercises

1. Fit `boost_tree(quantiles=[0.1, 0.5, 0.9], engine="xgboost")`. List the prediction columns. Confirm `.pred` equals `.pred_q50`.
2. Fit `quantile_reg(quantile=0.9)` and `boost_tree(quantile=0.9)` on the same table. Compare `pinball_loss(..., quantile=0.9)`.
3. Wrap a plain `linear_reg` with `conformal_predict(alpha=0.05, method="cv+")`. Compare `interval_width` to the `.pred_q05` to `.pred_q95` width from exercise 1. Which is a coverage contract?
4. Try `boost_tree(quantile=0.5, quantiles=[0.1, 0.9])` and quote the `ValueError`.
