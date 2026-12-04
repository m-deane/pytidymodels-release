Further time series specs
========================

``auto_ces(season_length=None, model="Z", engine="statsforecast")``. ``model`` is Z, N, S, P or F.
``auto_theta(season_length=None, decomposition_type="multiplicative", engine="statsforecast")``.
``adam_reg(error=None, trend=None, season=None, distribution=None, orders=None, engine="smooth")``.
``dynamic_reg(prior_coef_drift=None, prior_sigma=None, trend=False, damped_trend=False, seasonal=False, seasonal_period=None, prior_level_drift=None, prior_trend_drift=None, prior_seasonal_drift=None, engine="pymc")``.
``vecm_reg(k_ar_diff=1, coint_rank=1, deterministic="n", engine="statsmodels")``.
``dynamic_factor_reg(k_factors=1, factor_order=1, error_order=0, engine="statsmodels")``.
``nnetar_reg(non_seasonal_ar=2, seasonal_period=0, seasonal_ar=1, hidden_units=2, decay=0.1, repeats=1, max_iter=200, engine="sklearn")``.
``temporal_hierarchy(seasonal_period=12, agg_period=3, method="bottom_up", engine="parsnip")``. ``method`` is ``bottom_up`` or ``average``.
``neural_forecast_reg(horizon=12, input_size=None, max_steps=200, learn_rate=1e-3, n_pool_kernel_size=None, n_freq_downsample=None, scaler_type="standard", levels=None, random_seed=1, engine="nhits")``.
``chronos_reg(..., allow_download=False, engine="brulee_chronos")``. Arguments: ``prediction_length``, ``quantile_levels``, ``model_id``, ``revision``, ``device``, ``cache_dir``, ``id_column``.
``sarimax_reg`` is deprecated. Use ``arima_reg``. Engine ``statsmodels``. ``with_intercept`` carries over.

``recursive_reg`` engines: ``skforecast``, ``skforecast_direct``, ``skforecast_multiseries``. Arguments include ``differentiation``, ``steps``, ``series_col``.
``lm_gam`` engine: ``hybrid_lm_gam``. It also accepts ``select_splines``.
``gen_additive_mod`` engines include ``pygam``. Argument ``adjust_deg_free``.
``exp_smoothing`` accepts ``damping``. ``seasonal_reg`` accepts ``seasonal_period_1``, ``seasonal_period_2``, ``seasonal_period_3``.
``prophet_reg`` and ``prophet_boost`` accept ``growth``, ``seasonality_mode``, ``changepoint_range``, ``seasonality_yearly``, ``seasonality_weekly``, ``seasonality_daily``, plus booster ``loss_reduction`` and ``sample_size``.
``neural_prophet_reg`` accepts ``growth``, ``changepoints_range``, ``trend_reg``, ``yearly_seasonality``, ``weekly_seasonality``, ``daily_seasonality``, ``seasonality_mode``, ``seasonality_reg``, ``num_hidden_layers``, ``d_hidden``, ``batch_size``, ``loss_func``, ``quantiles``, ``device``, ``random_seed``.
``tbats_reg`` accepts ``use_arma_errors``, ``use_box_cox``, ``use_trend``, ``use_damped_trend``. ``theta_reg`` accepts ``decomposition_type``.
``mlp`` accepts ``early_stopping``, ``validation_fraction``, ``n_iter_no_change``.
``poisson_bayes`` and ``logistic_bayes`` engine ``pymc``, with ``prior_intercept``, ``prior_coefs``, ``random_seed``, ``progressbar``.
``boost_tree`` engines: ``xgboost``, ``lightgbm``, ``catboost``, ``hist_gradient``. Arguments include ``loss_reduction``, ``sample_size``, ``reg_alpha``, ``reg_lambda``, ``quantile``, ``quantiles``, ``seed``.
Hybrid engines: ``hybrid_arima_xgboost``, ``hybrid_arima_lightgbm``, ``hybrid_arima_catboost``, ``hybrid_auto_arima_xgboost``, ``hybrid_auto_arima_lightgbm``, ``hybrid_auto_arima_catboost``, ``hybrid_prophet_xgboost``, ``hybrid_prophet_lightgbm``, ``hybrid_prophet_catboost``.
``stl_boost`` takes ``season_period``. ``ets_boost`` and ``gam_boost`` and ``lm_boost`` and ``arima_boost`` take ``loss_reduction`` and ``sample_size``.
``tlearner_reg``, ``slearner_reg``, ``xlearner_reg``, ``rlearner_reg`` use engine ``py_causal``. ``rlearner_reg`` takes ``n_folds`` and ``propensity_clip``.
