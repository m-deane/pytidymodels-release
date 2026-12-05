# Chapter 40: Hybrid and Machine-Learning Forecasters

Statistical models capture trend and season with few parameters; tree learners capture non-linear structure but cannot extrapolate a trend. The library offers three ways to combine them: hybrid specs that boost a statistical model's residuals (`arima_boost`, `ets_boost`, `stl_boost`, `prophet_boost`), the generic `hybrid_model`, and `recursive_reg`, which turns any tabular model into a forecaster on its own lags. This chapter runs each on the airline passengers series (12-month holdout) and records the numbers.

## Learning Objectives

- Fit `arima_boost`, `ets_boost` and `stl_boost` and read their coefficient tables
- Wrap a tree model in `recursive_reg` and see why trees need `differentiation`
- Combine two tabular models with `hybrid_model`
- Know which hybrids are runnable here and which need an optional package

## Boosting a statistical model's residuals

An `*_boost` spec fits the statistical model first, then fits a gradient-boosted model to its residuals and adds the two predictions. The tree arguments are `trees`, `tree_depth`, `learn_rate`, `min_n`, `loss_reduction` and so on. `arima_boost` has six registered engines (`hybrid_arima_xgboost`, `_lightgbm`, `_catboost`, and `hybrid_auto_arima_*`).

```python
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]
sarima = dict(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
              seasonal_differences=1, seasonal_ma=1, seasonal_period=12)

specs = {
    "arima_reg (no boosting)": pp.arima_reg(**sarima),
    "arima_boost (xgboost)": pp.arima_boost(trees=100, tree_depth=3, learn_rate=0.1, **sarima),
    "arima_boost (lightgbm)": pp.arima_boost(trees=100, tree_depth=3, **sarima).set_engine("hybrid_arima_lightgbm"),
    "ets_boost": pp.ets_boost(error="add", trend="add", seasonal="mul", seasonal_period=12, trees=100),
    "stl_boost": pp.stl_boost(season_period=12, trees=100),
}
for name, spec in specs.items():
    t0 = time.time()
    pred = spec.fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
    err = float(np.sqrt(np.mean((pred - test["passengers"].to_numpy()) ** 2)))
    print(f"{name:26s} rmse={err:6.1f}  {time.time() - t0:.1f}s")
```

```text
arima_reg (no boosting)    rmse=  16.9  0.2s
arima_boost (xgboost)      rmse=  18.1  12.1s
arima_boost (lightgbm)     rmse=  18.0  14.3s
ets_boost                  rmse=  22.8  8.4s
stl_boost                  rmse=  23.8  7.7s
```

Boosting did not help here: the plain SARIMA has the lowest RMSE and both `arima_boost` engines are slightly worse. That is a single 12-point holdout with default boosting settings, and it is the expected outcome when the statistical model's residuals are close to noise: the boosted stage then fits noise. Hybrids earn their keep when the residual has structure the statistical model cannot represent (calendar effects, predictors with non-linear effects). Always score the un-boosted base model next to the hybrid.

The coefficient table of a hybrid prefixes the statistical part:

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
spec = pp.arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                      seasonal_differences=1, seasonal_ma=1, seasonal_period=12, trees=100)
fit = spec.fit(train, "passengers ~ date")
print(sorted(fit.fit_data.keys()))
print(fit.extract_outputs()[1][["variable", "coefficient"]].round(3).to_string(index=False))
```

```text
['_baked_training_data', 'arima_fitted', 'arima_model', 'date_col', 'dates', 'exog_vars', 'fitted', 'n_obs', 'order', 'outcome_name', 'residuals', 'seasonal_order', 'xgb_fitted', 'xgb_model', 'xgb_params', 'y_train']
      variable  coefficient
   arima_ar.L1       -0.055
   arima_ma.L1       -1.000
arima_ma.S.L12       -1.000
  arima_sigma2      191.556
```

`prophet_boost` needs the `prophet` package, which is not installed in this environment, so it is not run here (the engines `hybrid_prophet_xgboost`, `_lightgbm` and `_catboost` are registered).

### Choosing the booster: auto-ARIMA and Prophet engines

The engine name encodes the statistical stage and the booster. `hybrid_arima_*` fits the ARIMA order you give in the spec. `hybrid_auto_arima_*` searches the order itself (the `pmdarima` package) and then boosts the residuals, so the `non_seasonal_*` and `seasonal_*` arguments are not needed; set `seasonal_period` so the search knows the cycle. The suffix (`xgboost`, `lightgbm`, `catboost`) picks the residual learner, and the tree arguments (`trees`, `tree_depth`, `learn_rate`, `min_n`, ...) keep the same meaning for all three. Choose a non-default booster when its library is already part of your stack; none is expected to win on every series. `prophet_boost` follows the same pattern with `hybrid_prophet_xgboost`, `hybrid_prophet_lightgbm` and `hybrid_prophet_catboost`, and its Prophet arguments (`growth`, `seasonality_mode`, `changepoint_prior_scale`, ...) replace the ARIMA ones.

```python
import time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]
auto = dict(seasonal_period=12, trees=100, tree_depth=3)
for eng in ["hybrid_auto_arima_lightgbm", "hybrid_auto_arima_catboost"]:
    t0 = time.time()
    fit = pp.arima_boost(**auto).set_engine(eng).fit(train, "passengers ~ date")
    pred = fit.predict(test)[".pred"].to_numpy()
    err = float(np.sqrt(np.mean((pred - test["passengers"].to_numpy()) ** 2)))
    print(f"{eng:30s} rmse={err:6.1f}  {time.time() - t0:.1f}s")

# Prophet hybrids: the spec is built, not fitted (prophet is not installed here).
for eng in ["hybrid_prophet_lightgbm", "hybrid_prophet_catboost"]:
    s = pp.prophet_boost(trees=100, seasonality_mode="multiplicative").set_engine(eng)
    print(s.model_type, s.engine, s.args["trees"], s.args["seasonality_mode"])
```

```text
hybrid_auto_arima_lightgbm     rmse=  16.9  14.5s
hybrid_auto_arima_catboost     rmse=  16.9  14.8s
prophet_boost hybrid_prophet_lightgbm 100 multiplicative
prophet_boost hybrid_prophet_catboost 100 multiplicative
```

Both auto-ARIMA engines land on the same 16.9 RMSE as the plain SARIMA above, which is what you expect when the searched ARIMA leaves residuals the trees cannot improve; it is one series and one holdout, not a ranking of the boosters. The two Prophet engines are shown as specs only: fitting them needs the `prophet` package, which this environment does not have, so no Prophet-hybrid result is reported.

![Left: arima_reg and arima_boost forecasts of the last 12 airline months against the actual series. Right: the difference between the hybrid and base forecasts at each horizon step.](../images/ch136_hybrid_vs_base_airline.png)

*Air passengers (monthly), SARIMA orders as in the block above, 100 boosted trees. The tree stage shifts every horizon step down by about 9.6 passengers, a near-constant correction, which here moves the forecast away from the truth (RMSE 16.9 to 18.1).*

## `recursive_reg`: a tabular model on its own lags

`recursive_reg(base_model, lags=, differentiation=, steps=, series_col=, engine=)` builds lagged features of the target, fits the base model on them, and forecasts by feeding predictions back as lags (Chapter 42 covers the engines and the multi-series contract). Any tabular spec can be the base. The comparison below uses lags 1 to 12.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]
xgb = pp.boost_tree(trees=100).set_mode("regression").set_engine("xgboost")
rf = pp.rand_forest(trees=200).set_mode("regression")

def score(label, spec):
    pred = spec.fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
    print(f"{label:34s} rmse={np.sqrt(np.mean((pred - test['passengers'].to_numpy()) ** 2)):6.1f}")

score("linear, lags=12", pp.recursive_reg(pp.linear_reg(), lags=12))
score("linear, lags=12, differentiation=1", pp.recursive_reg(pp.linear_reg(), lags=12, differentiation=1))
score("linear, lags=[1, 12]", pp.recursive_reg(pp.linear_reg(), lags=[1, 12]))
score("xgboost, lags=12", pp.recursive_reg(xgb, lags=12))
score("xgboost, lags=12, differentiation=1", pp.recursive_reg(xgb, lags=12, differentiation=1))
score("random forest, lags=12", pp.recursive_reg(rf, lags=12))
score("random forest, lags=12, diff=1", pp.recursive_reg(rf, lags=12, differentiation=1))
```

```text
linear, lags=12                    rmse=  17.3
linear, lags=12, differentiation=1 rmse=  15.6
linear, lags=[1, 12]               rmse=  21.1
xgboost, lags=12                   rmse=  23.5
xgboost, lags=12, differentiation=1 rmse=  23.1
random forest, lags=12             rmse=  48.9
random forest, lags=12, diff=1     rmse=  28.9
```

Trees predict values inside the range of their training targets. The passengers series trends upward, so the forest on raw lags (worst row) under-predicts the final year; differencing once removes the trend and moves both tree models much closer. The linear base copes without differencing and does slightly better with it. These are observations on one series, one holdout and untuned trees.

## `hybrid_model`: two tabular models, one forecast

`hybrid_model(model1=, model2=, strategy=)` combines two ordinary specs. With `strategy="residual"` model 2 is fitted to model 1's residuals. `sequential` requires a `split_point`. The inputs here are a time index and the month number, so future rows need no lagged value.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
ap["t"] = np.arange(len(ap))
ap["month"] = ap["date"].dt.month.astype(float)
train, test = ap.iloc[:-12], ap.iloc[-12:]
xgb = pp.boost_tree(trees=100).set_mode("regression").set_engine("xgboost")

def rmse_of(spec):
    pred = spec.fit(train, "passengers ~ t + month").predict(test)[".pred"].to_numpy()
    return round(float(np.sqrt(np.mean((pred - test["passengers"].to_numpy()) ** 2))), 1)

print("linear_reg alone      :", rmse_of(pp.linear_reg()))
print("boost_tree alone      :", rmse_of(xgb))
print("hybrid (linear + xgb) :", rmse_of(pp.hybrid_model(model1=pp.linear_reg(), model2=xgb, strategy="residual")))
try:
    pp.hybrid_model(model1=pp.linear_reg(), model2=xgb, strategy="sequential").fit(train, "passengers ~ t + month")
except ValueError as exc:
    print("sequential without split_point ->", exc)
```

```text
linear_reg alone      : 29.1
boost_tree alone      : 32.3
hybrid (linear + xgb) : 19.9
sequential without split_point -> split_point is required for sequential strategy
```

This is the textbook case for a hybrid: the linear model supplies the trend that the tree cannot extrapolate, and the tree fits the seasonal shape the linear model's single month coefficient cannot. The hybrid's RMSE sits below both components.

## Choosing

| Need | Use | Watch for |
|---|---|---|
| Statistical base plus non-linear residual structure | `arima_boost`, `ets_boost`, `stl_boost` | Boosting noise; always compare to the base |
| Many lags or calendar predictors | `recursive_reg` | Trees need `differentiation` on trending series; recursive error compounds |
| Trend from one model, shape from another | `hybrid_model` (residual) | Inputs must be known for future rows |
| Prophet components plus boosting | `prophet_boost` | Needs `prophet`; not run in this book |

## Dashboard

The model builder has a `Hybrid` category with eight models (`arima_boost`, `prophet_boost`, `hybrid_model`, `lm_boost`, `ets_boost`, `lm_gam`, `gam_boost`, `stl_boost`) and a `Recursive` category (`recursive_reg`, `window_reg`). Dashboard runs go through the same `workflow_executor`; engine-only parameters of `ets_boost`, `gam_boost` and `arima_boost` are routed through `ModelSpec.set_args()` by the executor. Model Comparison ranks hybrids against their base models on test RMSE like any other models. No dashboard capture of a hybrid model exists in the screenshot catalog.

![Model Comparison leaderboard: models ranked on test RMSE.](../images/dash/dash_comparison_leaderboard.png)

The image is the catalogue's regression run, shown for the ranking layout.

## Exercises

1. Add `differentiation=1` to a `recursive_reg` with `lags=[1, 2, 12, 13]` and compare it with `lags=12`.
2. Replace `xgboost` in the `hybrid_model` with `rand_forest`. Does the hybrid still beat the linear model?
3. Score `arima_boost` against `arima_reg` on the five rolling origins of Chapter 37.
