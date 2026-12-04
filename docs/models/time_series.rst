Time Series Models
==================

Specialized models for forecasting and time series analysis.

arima_reg()
-----------

**Purpose**: ARIMA/SARIMAX models

**Engines**:
- statsmodels (manual specification)
- auto_arima (automatic order selection)
- statsforecast (Nixtla AutoARIMA)

``with_intercept`` defaults to True.

**Example**:

.. code-block:: python

   from py_parsnip import arima_reg

   # Manual ARIMA
   spec = arima_reg(
       non_seasonal_ar=1,
       non_seasonal_differences=1,
       non_seasonal_ma=1,
       seasonal_period=7
   )

   # Auto ARIMA
   spec = arima_reg(non_seasonal_ar=5).set_engine("auto_arima")

   fit = spec.fit(train, "sales ~ date")

.. image:: ../_static/images/examples/arima_fitted_example.png
   :alt: ARIMA model fitted values versus actuals with a 16-week forecast and 95% confidence interval
   :width: 100%
   :align: center

prophet_reg()
-------------

**Purpose**: Facebook Prophet for additive time series

**Best For**: Multiple seasonality, holidays, trend changes

**Example**:

.. code-block:: python

   from py_parsnip import prophet_reg

   spec = prophet_reg(
       n_changepoints=25,
       changepoint_prior_scale=0.05,
       seasonality_prior_scale=10.0
   )

   fit = spec.fit(train, "sales ~ date + promotion")

.. image:: ../_static/images/examples/prophet_forecast_example.png
   :alt: Prophet forecast showing historical weekly sales, a 16-week forecast, and 80% uncertainty intervals
   :width: 100%
   :align: center

exp_smoothing()
---------------

**Purpose**: Exponential smoothing / ETS models

**Example**:

.. code-block:: python

   from py_parsnip import exp_smoothing

   # Automatic selection
   spec = exp_smoothing()

   # Specific model
   spec = exp_smoothing(error="add", trend="add", season="add")

   fit = spec.fit(train, "sales ~ date")

seasonal_reg()
--------------

**Purpose**: STL decomposition

**Example**:

.. code-block:: python

   from py_parsnip import seasonal_reg

   spec = seasonal_reg(seasonal_period=7)
   fit = spec.fit(train, "sales ~ date")

stl_reg()
---------

.. autofunction:: py_parsnip.models.stl_reg.stl_reg

Seasonal-Trend decomposition using LOESS (STL) via ``statsmodels.tsa.forecasting.stl.STLForecast``.
Decomposes the series into trend, seasonal, and residual components, then forecasts using
an ARIMA(1,1,0) model on the trend-adjusted series.

**Parameters:**

- ``seasonal_period`` (int, default 12): Seasonal period (12=monthly, 4=quarterly, 7=daily).
- ``trend_deg`` (int, default 1): Degree of local polynomial for trend (0 or 1).
- ``seasonal_deg`` (int, default 1): Degree for seasonal component.
- ``low_pass_deg`` (int, default 1): Degree for low-pass filter.
- ``robust`` (bool, default False): Use robust fitting to reduce outlier influence.

**Example:**

.. code-block:: python

   from py_parsnip import stl_reg

   model = stl_reg(seasonal_period=12, robust=True).set_engine("statsmodels")
   fit = model.fit(train_data, formula="y ~ date")
   outputs, coefs, stats = fit.extract_outputs(test_data)

recursive_reg()
---------------

**Purpose**: Multi-step ML forecasting

**Example**:

.. code-block:: python

   from py_parsnip import recursive_reg, rand_forest

   spec = recursive_reg(
       base_model=rand_forest(trees=100),
       lags=[1, 7, 14, 28]
   )

   fit = spec.fit(train, "sales ~ .")

neural_prophet_reg()
---------------------

**Purpose**: Deep learning time series with AR-Net

**Engine**: neuralprophet

**Best For**: Complex non-linear patterns, auto-regression with neural networks

**Example**:

.. code-block:: python

   from py_parsnip import neural_prophet_reg

   spec = neural_prophet_reg(
       n_changepoints=10,
       n_lags=14,
       learning_rate=0.01,
       epochs=100
   )

   fit = spec.fit(train, "sales ~ date")

tbats_reg()
-----------

**Purpose**: TBATS models for complex seasonality

**Engine**: statsforecast

**Best For**: Multiple seasonal periods, non-integer seasonality

**Example**:

.. code-block:: python

   from py_parsnip import tbats_reg

   spec = tbats_reg(seasonal_period=7)
   fit = spec.fit(train, "sales ~ date")

theta_reg()
-----------

**Purpose**: Theta method for simple, robust forecasting

**Engine**: statsforecast

**Best For**: Simple univariate forecasting, competition benchmarks

**Example**:

.. code-block:: python

   from py_parsnip import theta_reg

   spec = theta_reg(seasonal_period=12)
   fit = spec.fit(train, "sales ~ date")

croston_reg()
-------------

**Purpose**: Croston's method for intermittent demand

**Engine**: statsforecast

**Best For**: Sparse/intermittent time series (e.g., slow-moving inventory)

**Example**:

.. code-block:: python

   from py_parsnip import croston_reg

   spec = croston_reg()
   fit = spec.fit(train, "demand ~ date")

panel_reg()
-----------

**Purpose**: Panel/grouped regression with fixed or random effects

**Engine**: statsmodels

``random_effects`` is ``"intercept"`` (default), ``"slope"``, ``"both"``, or None.
Grouped fits use ``Workflow.fit_global(..., group_col=)``. ``"slope"`` still includes a random intercept. Pass the slope column with ``set_args(slope_var=...)``.

**Example**:

.. code-block:: python

   from py_parsnip import panel_reg
   from py_workflows import workflow

   spec = panel_reg(random_effects="intercept")
   spec = panel_reg(random_effects="both").set_args(slope_var="x1")
   fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit_global(data, group_col="store_id")

varmax_reg()
------------

**Purpose**: Vector Autoregression for multivariate time series

**Example**:

.. code-block:: python

   from py_parsnip import varmax_reg

   spec = varmax_reg(non_seasonal_ar=2, non_seasonal_ma=1)
   fit = spec.fit(data, "y1 + y2 ~ date + x1")

Hybrid Models
-------------

arima_boost()
~~~~~~~~~~~~~

ARIMA + XGBoost:

.. code-block:: python

   from py_parsnip import arima_boost

   spec = arima_boost(non_seasonal_ar=1, trees=100)

prophet_boost()
~~~~~~~~~~~~~~~

Prophet + XGBoost:

.. code-block:: python

   from py_parsnip import prophet_boost

   spec = prophet_boost(n_changepoints=25, trees=100)

When to Use
-----------

**ARIMA**: Statistical approach, linear patterns, few covariates
**Prophet**: Multiple seasonality, holidays, interpretable decomposition
**NeuralProphet**: Complex non-linear patterns, deep learning time series
**ETS**: Automatic model selection, simple exponential smoothing
**STL** (seasonal_reg): Decompose trend/seasonal/residual
**STL+ARIMA** (stl_reg): STL decomposition with ARIMA residual model, robust to outliers
**TBATS**: Complex/multiple seasonality, non-integer seasonal periods
**Theta**: Simple robust baseline, competition benchmarks
**Croston**: Intermittent/sparse demand forecasting
**Recursive**: ML forecasting, many covariates, complex patterns
**Hybrid**: Combine strengths of statistical + ML
**Panel**: Group-level heterogeneity, fixed/random effects
**VARMAX**: Multivariate time series, cross-variable dependencies

See Also
--------

* :doc:`../user_guide/time_series` - Detailed time series guide
* :doc:`../api/parsnip` - Complete API reference
