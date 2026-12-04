Baseline Models
===============

Simple baseline models for comparison.

null_model()
------------

**Purpose**: Simple statistical baselines

**Strategies**:
- mean: Predict mean of training data
- median: Predict median of training data

**Example**:

.. code-block:: python

   from py_parsnip import null_model

   # Mean baseline
   spec = null_model(strategy="mean")
   fit = spec.fit(train, "y ~ .")

   # Median baseline
   spec = null_model(strategy="median")

naive_reg()
-----------

**Purpose**: Time series naive forecasts

**Strategies**:
- naive: Last observation
- seasonal_naive: Last seasonal observation
- drift: Linear trend from first to last

**Example**:

.. code-block:: python

   from py_parsnip import naive_reg

   # Naive: y_t = y_{t-1}
   spec = naive_reg(strategy="naive")

   # Seasonal naive: y_t = y_{t-s}
   spec = naive_reg(strategy="seasonal_naive", seasonal_period=7)

   # Drift: linear trend
   spec = naive_reg(strategy="drift")

   fit = spec.fit(train, "sales ~ date")

Seasonal Naive Shorthand
^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``seasonal_period`` automatically activates seasonal naive forecasting:

.. code-block:: python

   # Equivalent forms
   naive_reg(seasonal_period=12)
   naive_reg(strategy="seasonal_naive", seasonal_period=12)

   # Quarterly
   naive_reg(seasonal_period=4)

manual_reg()
------------

**Purpose**: User-specified coefficients for regression. No fitting occurs -- coefficients
are fixed at the values you provide. Useful for comparing with external forecasts,
incorporating domain expertise, or benchmarking against known models.

**Engines**: parsnip

**Parameters**:

- ``coefficients``: Dictionary mapping variable names to coefficient values
- ``intercept``: Intercept/constant term (default: 0.0)

**Example**:

.. code-block:: python

   from py_parsnip import manual_reg

   # Domain expert model
   spec = manual_reg(
       coefficients={"temperature": 1.5, "humidity": -0.3},
       intercept=10.0
   )
   fit = spec.fit(train, "sales ~ temperature + humidity")
   preds = fit.predict(test)

   # Compare with external forecast coefficients
   spec = manual_reg(
       coefficients={"marketing_spend": 2.1, "seasonality": 0.8},
       intercept=5.0
   )
   fit = spec.fit(train, "revenue ~ marketing_spend + seasonality")
   outputs, coefs, stats = fit.extract_outputs()

window_reg()
------------

**Purpose**: Sliding window forecasting using rolling aggregates of past observations.
Predicts by applying mean, median, or weighted mean to a window of recent values.

**Engines**: parsnip

**Parameters**:

- ``window_size``: Size of the rolling window (default: 7)
- ``method``: Aggregation -- ``"mean"``, ``"median"``, or ``"weighted_mean"`` (default: ``"mean"``)
- ``weights``: Weights for weighted_mean (length must equal ``window_size``)
- ``min_periods``: Minimum observations in window (default: None, uses ``window_size``)

**Example**:

.. code-block:: python

   from py_parsnip import window_reg

   # 7-day simple moving average
   spec = window_reg(window_size=7, method="mean")
   fit = spec.fit(train, "sales ~ date")
   preds = fit.predict(test)

   # Median of last 14 observations
   spec = window_reg(window_size=14, method="median")
   fit = spec.fit(train, "y ~ date")

   # Weighted moving average (more weight to recent)
   spec = window_reg(
       window_size=3,
       method="weighted_mean",
       weights=[0.5, 0.3, 0.2]
   )
   fit = spec.fit(train, "y ~ date")

When to Use
-----------

Always fit baseline models first:

1. Establish performance floor
2. Quick sanity check
3. Compare complex models against simple benchmarks

If complex model doesn't beat baseline -- investigate!

**null_model()**:
- Simplest possible baseline
- Mean or median prediction

**naive_reg()**:
- Time series baseline (last value, seasonal, drift)
- Must-have comparison for any forecasting task

**manual_reg()**:
- Comparing with external/pre-existing models
- Domain expert coefficient values
- Testing specific hypotheses about relationships

**window_reg()**:
- Simple rolling average forecasting
- Smooth time series where recent past predicts future
- Fast, interpretable baseline for time series

See Also
--------

* :doc:`../api/parsnip` - Complete API reference
