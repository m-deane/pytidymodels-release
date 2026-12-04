# Further time series specs

The main time series page covers ARIMA, Prophet, ETS, hybrids and the baselines. This page is the rest of the registry: the specs and engines that page does not name.

## auto_ces() and auto_theta()

Use CES when a complex exponential smoother is enough. Use AutoTheta when you want the theta method to pick its coefficient.

`auto_ces(season_length=None, model="Z", engine="statsforecast")`. `model` is `Z`, `N`, `S`, `P` or `F`.

`auto_theta(season_length=None, decomposition_type="multiplicative", engine="statsforecast")`. `decomposition_type` is `additive` or `multiplicative`.

Both are raw-path. A 120-month sine-plus-trend series (seed 2026) fitted either engine and stored `season_length` in stats. AutoTheta also stored `decomposition_type`.

## adam_reg()

Use ADAM when ETS, ARIMA and regression should be one likelihood, under a chosen error distribution.

`adam_reg(error=None, trend=None, season=None, distribution=None, orders=None, engine="smooth")`. `None` on `error`, `trend` or `season` means ADAM selects the component. The engine is the `smooth` package. Install `pip install -e ".[adam]"`. Python 3.11 or newer is required by that package. The constructor does not import it.

## dynamic_reg()

Use it when the coefficients themselves wander, as a Gaussian random walk.

`dynamic_reg(prior_coef_drift=None, prior_sigma=None, trend=False, damped_trend=False, seasonal=False, seasonal_period=None, prior_level_drift=None, prior_trend_drift=None, prior_seasonal_drift=None, engine="pymc")`. Only the `pymc` engine is registered. `trend=True` adds a local linear trend. `seasonal=True` needs `seasonal_period`. Forecasts hold the last state and let the interval widen with the random-walk variance. `fit.fit_data["coef_trace"]` is the posterior-mean path. The coefficient table is the last timestep. `ModelFit.update` is not implemented for this raw-path model. MCMC knobs (`draws`, `chains`, `tune`, `target_accept`) go through `set_engine` or `set_args`. They are not factory arguments. Fitting needs the bayes extra.

## vecm_reg() and dynamic_factor_reg()

Use a VECM when two or more series are cointegrated. Use a dynamic factor model when a few latent factors drive a small panel.

`vecm_reg(k_ar_diff=1, coint_rank=1, deterministic="n", engine="statsmodels")`. `deterministic` is `n`, `co`, `ci`, `lo` or `li`. `coint_rank` is at least 1 and strictly less than the number of outcomes.

`dynamic_factor_reg(k_factors=1, factor_order=1, error_order=0, engine="statsmodels")`. `k_factors` is strictly less than the number of outcomes.

Formula: `"y1 + y2 ~ date"`. Outputs carry `outcome_variable`. Stats are prefixed by the outcome name (`y1_rmse`, `y2_rmse`).

## nnetar_reg() and temporal_hierarchy()

`nnetar_reg(non_seasonal_ar=2, seasonal_period=0, seasonal_ar=1, hidden_units=2, decay=0.1, repeats=1, max_iter=200, engine="sklearn")`. `seasonal_period=0` means no seasonal lags. The engine is an sklearn MLP on lags. `decay` is the L2 penalty (`alpha`).

`temporal_hierarchy(seasonal_period=12, agg_period=3, method="bottom_up", engine="parsnip")`. `agg_period` must divide `seasonal_period` and be smaller. `method` is `bottom_up` or `average`. This is a two-level seasonal-naive reconciler. It is not a full modeltime thief port. Stats include `n_aggregate`.

## neural_forecast_reg() and chronos_reg()

`neural_forecast_reg(horizon=12, input_size=None, max_steps=200, learn_rate=1e-3, n_pool_kernel_size=None, n_freq_downsample=None, scaler_type="standard", levels=None, random_seed=1, engine="nhits")`. The horizon is structural: asking for more than `horizon` steps raises `ValueError`. `input_size` defaults to `3 * horizon`. `levels` defaults to `(80, 90, 95, 99)`. There are no coefficient-like weights in the coefficient table. The `nhits` engine needs `pip install -e ".[neural]"`.

`chronos_reg(prediction_length=None, quantile_levels=None, model_id="amazon/chronos-2", revision=None, device=None, cache_dir=None, id_column=None, allow_download=False, engine="brulee_chronos")`. Fit does not train. It stores context. `allow_download=False` refuses to fetch weights. `.pred` is the 0.5 quantile. The spec is not in the React dashboard. The constructor with `allow_download=False` does not download anything.

## sarimax_reg()

`sarimax_reg` still fits, and it warns at construction time: use `arima_reg`. The seasonal and nonseasonal order arguments, including `with_intercept`, have the same names on `arima_reg`. The engine is `statsmodels`.

## Recursive engines, and knobs the other pages should name

`recursive_reg` engines are `skforecast` (recursive), `skforecast_direct` (`steps` is the trained horizon; `series_col` is unsupported) and `skforecast_multiseries` (`series_col` is the panel id; `steps` is unsupported). Shared arguments: `lags`, `differentiation`, `steps`, `series_col`.

`lm_gam` engine is `hybrid_lm_gam`. It also accepts `select_splines`.

`gen_additive_mod` engines are `pygam` and `pymc`. `adjust_deg_free` is a factory argument.

`exp_smoothing` accepts `damping`. `seasonal_reg` accepts `seasonal_period_1`, `seasonal_period_2` and `seasonal_period_3`.

`prophet_reg` and `prophet_boost` accept `growth`, `seasonality_mode`, `changepoint_range`, `seasonality_yearly`, `seasonality_weekly` and `seasonality_daily`. `neural_prophet_reg` accepts `growth` (`linear`, `discontinuous` or `off`), `changepoints_range`, `trend_reg`, `yearly_seasonality`, `weekly_seasonality`, `daily_seasonality`, `seasonality_mode`, `seasonality_reg`, `num_hidden_layers`, `d_hidden`, `batch_size`, `loss_func`, `quantiles`, `device` and `random_seed`.

`tbats_reg` accepts `use_arma_errors`, `use_box_cox`, `use_trend` and `use_damped_trend`. `theta_reg` accepts `decomposition_type`. `arima_reg` accepts `with_intercept`.

`mlp` accepts `early_stopping`, `validation_fraction` and `n_iter_no_change`.

`poisson_bayes` and `logistic_bayes` use engine `pymc` (registered in `py_bayes`). Factory arguments include `prior_intercept`, `prior_coefs`, `random_seed` and `progressbar`.

`boost_tree` engines are `xgboost`, `lightgbm`, `catboost` and `hist_gradient`. `hist_gradient` ignores `reg_alpha`, `loss_reduction`, `sample_size`, `mtry`, `quantile` and `quantiles`, and `predict` accepts `type="numeric"` only. `quantile` and `quantiles` are the xgboost and lightgbm interval knobs. Do not pass both. `seed` sets the random state. `reg_alpha` and `reg_lambda` are the L1 and L2 weights. CatBoost ignores `reg_alpha` and `loss_reduction`.

Hybrid engines, each a residual booster on a base forecast: `hybrid_arima_xgboost`, `hybrid_arima_lightgbm`, `hybrid_arima_catboost`, `hybrid_auto_arima_xgboost`, `hybrid_auto_arima_lightgbm`, `hybrid_auto_arima_catboost`, `hybrid_prophet_xgboost`, `hybrid_prophet_lightgbm`, `hybrid_prophet_catboost`. The shared booster arguments include `loss_reduction` and `sample_size`. `stl_boost` also takes `season_period`. `ets_boost` and `gam_boost` take the same booster arguments.

`resolve_default_params` in `py_parsnip/utils/default_params.py` fills unset knobs at fit time from a frequency and length table. An explicit value is left alone.

Causal meta-learners `tlearner_reg`, `slearner_reg`, `xlearner_reg` and `rlearner_reg` use engine `py_causal`. Each takes `base_model` (`None` builds a gradient boosting regressor). `rlearner_reg` also takes `n_folds` (default 2) and `propensity_clip` (default 0.01). The formula must include a binary `treatment` column. Predictions are conditional average treatment effects. Stats include `ate`.

## Checked example

```python
import numpy as np
import pandas as pd
from py_parsnip import (
    adam_reg,
    auto_ces,
    auto_theta,
    chronos_reg,
    dynamic_factor_reg,
    dynamic_reg,
    neural_forecast_reg,
    nnetar_reg,
    sarimax_reg,
    temporal_hierarchy,
    tlearner_reg,
    vecm_reg,
)
from py_workflows import workflow
import warnings

rng = np.random.default_rng(2026)
n = 120
y = 20 + np.sin(2 * np.pi * np.arange(n) / 12) * 3 + np.linspace(0, 4, n)
y = y + rng.normal(scale=0.3, size=n)
ts = pd.DataFrame({"date": pd.date_range("2016-01-01", periods=n, freq="MS"), "y": y})
for spec in (
    auto_ces(season_length=12),
    auto_theta(season_length=12, decomposition_type="additive"),
    nnetar_reg(non_seasonal_ar=2, hidden_units=3, max_iter=80),
    temporal_hierarchy(seasonal_period=12, agg_period=3, method="average"),
):
    fit = workflow().add_formula("y ~ date").add_model(spec).fit(ts)
    assert spec.mode == "regression"
    assert len(fit.extract_outputs()[2]) > 0

panel = pd.DataFrame({"date": ts["date"], "y1": y, "y2": y + rng.normal(scale=0.5, size=n)})
for spec in (vecm_reg(k_ar_diff=1, coint_rank=1), dynamic_factor_reg(k_factors=1)):
    fit = workflow().add_formula("y1 + y2 ~ date").add_model(spec).fit(panel)
    assert "outcome_variable" in fit.extract_outputs()[0].columns

assert adam_reg().engine == "smooth"
assert dynamic_reg(trend=True).engine == "pymc"
assert neural_forecast_reg().engine == "nhits"
assert neural_forecast_reg().args["scaler_type"] == "standard"
assert chronos_reg(allow_download=False).engine == "brulee_chronos"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    old = sarimax_reg(non_seasonal_ar=1)
assert old.engine == "statsmodels"
assert any(issubclass(w.category, FutureWarning) for w in caught)

treat = pd.DataFrame({
    "x": rng.normal(size=80),
    "treatment": rng.integers(0, 2, size=80),
})
treat["y"] = rng.normal(size=80) + 1.5 * treat["treatment"] + 0.4 * treat["x"]
tfit = workflow().add_formula("y ~ x + treatment").add_model(tlearner_reg()).fit(treat)
assert "ate" in set(tfit.extract_outputs()[2]["metric"])
```
