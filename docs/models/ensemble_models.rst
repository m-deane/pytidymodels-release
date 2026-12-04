Ensemble Models
===============

Models that combine multiple base learners.

boost_tree()
------------

**Gradient Boosting** via XGBoost, LightGBM, or CatBoost.

See :doc:`tree_models` for details.

Hybrid Time Series
------------------

arima_boost()
~~~~~~~~~~~~~

Combines ARIMA with gradient boosting:

.. code-block:: python

   from py_parsnip import arima_boost

   spec = arima_boost(
       non_seasonal_ar=1,
       trees=100,
       tree_depth=6
   )

prophet_boost()
~~~~~~~~~~~~~~~

Combines Prophet with gradient boosting:

.. code-block:: python

   from py_parsnip import prophet_boost

   spec = prophet_boost(
       n_changepoints=25,
       trees=100
   )

lm_boost()
~~~~~~~~~~

**Purpose**: Combines linear regression with gradient boosting. The linear model
captures linear patterns, then boosting captures non-linear structure in the residuals.

**Engines**: hybrid_lm_xgboost, hybrid_lm_lightgbm, hybrid_lm_catboost

**Parameters** (linear):

- ``penalty``: Regularization strength (None=OLS, >0=regularized)
- ``mixture``: L1/L2 mix (0=Ridge, 1=Lasso)
- ``intercept``: Whether to fit intercept (default: True)

**Parameters** (boosting):

- ``trees``: Boosting rounds (default: 100)
- ``tree_depth``: Max depth per tree (default: 6)
- ``learn_rate``: Shrinkage (default: 0.1)
- ``stop_iter``: Early stopping rounds

.. code-block:: python

   from py_parsnip import lm_boost

   # OLS + XGBoost (default)
   spec = lm_boost(trees=100, tree_depth=3)
   fit = spec.fit(train, "y ~ .")

   # Ridge + LightGBM
   spec = lm_boost(
       penalty=1.0, mixture=0.0,
       trees=200, learn_rate=0.05,
       engine="hybrid_lm_lightgbm"
   )
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   outputs, coefs, stats = fit.extract_outputs()

stl_boost()
~~~~~~~~~~~

**Purpose**: STL decomposition + gradient boosting hybrid. Decomposes the time series
via STL, then fits XGBoost on the remainder component.

**Engines**: hybrid_stl_xgboost

**Parameters**:

- ``seasonal_period``: Period of the seasonal component
- ``trees``: Boosting rounds (default: 100)
- ``tree_depth``: Max depth per tree (default: 6)
- ``learn_rate``: Shrinkage (default: 0.3)

.. code-block:: python

   from py_parsnip import stl_boost

   spec = stl_boost(
       seasonal_period=12,
       trees=200,
       tree_depth=4,
       learn_rate=0.1
   )
   fit = spec.fit(train, "y ~ date")

ets_boost()
~~~~~~~~~~~

**Purpose**: ETS (Error-Trend-Seasonal) + gradient boosting hybrid. Fits an ETS model
first, then boosts the residuals with XGBoost.

**Engines**: hybrid_ets_xgboost

**Parameters** (ETS):

- ``error``: Error type -- ``"add"`` or ``"mul"`` (default: ``"add"``)
- ``trend``: Trend type -- ``"add"``, ``"mul"``, or None (default: ``"add"``)
- ``seasonal``: Seasonal type -- ``"add"``, ``"mul"``, or None (default: None)
- ``seasonal_period``: Period of the seasonal component

**Parameters** (boosting):

- ``trees``: Boosting rounds (default: 100)
- ``tree_depth``: Max depth per tree (default: 6)
- ``learn_rate``: Shrinkage (default: 0.3)

.. code-block:: python

   from py_parsnip import ets_boost

   spec = ets_boost(
       error="add",
       trend="add",
       seasonal="add",
       seasonal_period=12,
       trees=150,
       learn_rate=0.1
   )
   fit = spec.fit(train, "y ~ date")

gam_boost()
~~~~~~~~~~~

**Purpose**: GAM (Generalized Additive Model) + gradient boosting hybrid. Fits a GAM
to capture smooth non-linear relationships, then boosts the residuals with XGBoost.

**Engines**: hybrid_gam_xgboost

**Parameters** (GAM):

- ``select_features``: Whether to use feature selection in GAM (default: False)
- ``n_splines``: Number of splines per feature (default: 25)

**Parameters** (boosting):

- ``trees``: Boosting rounds (default: 100)
- ``tree_depth``: Max depth per tree (default: 6)
- ``learn_rate``: Shrinkage (default: 0.3)

.. code-block:: python

   from py_parsnip import gam_boost

   spec = gam_boost(
       n_splines=20,
       trees=150,
       tree_depth=4,
       learn_rate=0.1
   )
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   outputs, coefs, stats = fit.extract_outputs()

hybrid_model()
~~~~~~~~~~~~~~

**Purpose**: Flexible hybrid model that combines any two models with configurable
combination strategies. Unlike the specific hybrids above, this supports arbitrary
model pairs.

**Engines**: generic_hybrid

**Strategies**:

- ``"residual"`` (default): Train model2 on residuals from model1. Prediction = model1_pred + model2_pred.
- ``"sequential"``: Train models on different time periods (requires ``split_point``).
- ``"weighted"``: Weighted combination of both predictions.
- ``"custom_data"``: Train models on different/overlapping datasets.

**Parameters**:

- ``model1``: First model specification (required)
- ``model2``: Second model specification (required)
- ``strategy``: Combination strategy (default: ``"residual"``)
- ``weight1``, ``weight2``: Weights for weighted/custom_data strategies (default: 0.5 each)
- ``split_point``: Row index, proportion, or date string for sequential strategy

.. code-block:: python

   from py_parsnip import hybrid_model, linear_reg, rand_forest

   # Residual strategy: linear captures trend, forest captures non-linearity
   spec = hybrid_model(
       model1=linear_reg(),
       model2=rand_forest(trees=100),
       strategy="residual"
   )
   fit = spec.fit(train, "y ~ x1 + x2")
   preds = fit.predict(test)

   # Weighted ensemble
   spec = hybrid_model(
       model1=linear_reg(),
       model2=rand_forest(trees=100),
       strategy="weighted",
       weight1=0.6,
       weight2=0.4
   )
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

Model Stacking
--------------

Stack multiple models with elastic net:

.. code-block:: python

   import pandas as pd
   from py_stacks import stacks
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Fit base models
   fit1 = linear_reg().fit(train, "y ~ .")
   fit2 = rand_forest(trees=100).fit(train, "y ~ .")
   fit3 = boost_tree(trees=100).fit(train, "y ~ .")

   # Each candidate frame pairs a model's predictions with the observed target;
   # pass fitted_models so the blend can predict on new data.
   def candidate(fit):
       return pd.DataFrame({
           ".pred": fit.predict(train)[".pred"].values,
           "actual": train["y"].values,
       })

   # Stack and blend with an elastic-net meta-learner
   stack_fit = (
       stacks()
       .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
       .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
       .add_candidates(candidate(fit3), name="boost_tree", fitted_models={"boost_tree": fit3})
       .blend_predictions(penalty=0.1, non_negative=True)
   )

   # Get weights
   weights = stack_fit.get_model_weights()

See Also
--------

* :doc:`../api/stacks` - Stacking API
* :doc:`time_series` - Time series models
