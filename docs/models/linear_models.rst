Linear Models
=============

py-tidymodels provides 3 linear modeling approaches for regression tasks.

linear_reg()
------------

**Purpose**: Linear regression with optional regularization

**Engines**:
- sklearn (Ridge, Lasso, ElasticNet, OLS)
- statsmodels (OLS with full statistical inference)

**Parameters**:
- penalty: Regularization strength (0 = OLS)
- mixture: L1/L2 mixing (0 = Ridge, 1 = Lasso, 0.5 = ElasticNet)

**Example**:

.. code-block:: python

   from py_parsnip import linear_reg

   # OLS
   spec = linear_reg()

   # Ridge regression
   spec = linear_reg(penalty=0.1, mixture=0)

   # Lasso
   spec = linear_reg(penalty=0.1, mixture=1)

   # ElasticNet
   spec = linear_reg(penalty=0.1, mixture=0.5)

   # With statsmodels engine (full inference)
   spec = linear_reg().set_engine("statsmodels")

   fit = spec.fit(train, "y ~ x1 + x2")
   outputs, coefs, stats = fit.extract_outputs()

.. image:: ../_static/images/examples/linear_coefficients.png
   :alt: OLS regression coefficient plot showing point estimates and 95% confidence intervals, colored by sign
   :width: 100%
   :align: center

Regularization (Ridge / Lasso / Elastic Net)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Control regularization strength via ``penalty`` and ``mixture``:

.. code-block:: python

   from py_parsnip import linear_reg

   # Ridge (L2)
   linear_reg(penalty=1.0, mixture=0.0).set_engine("sklearn")

   # Lasso (L1) — sparse coefficients
   linear_reg(penalty=0.1, mixture=1.0).set_engine("sklearn")

   # Elastic Net (L1 + L2 mix)
   linear_reg(penalty=0.1, mixture=0.5).set_engine("sklearn")

   # Tune the penalty
   from py_tune import tune_random
   results = tune_random(
       workflow=wf,
       resamples=cv_folds,
       param_info={"penalty": {"type": "float", "min": 0.001, "max": 1.0, "scale": "log"}},
       size=20,
   )

+-------------------------------+---------+-----------+
| Setting                       | penalty | mixture   |
+===============================+=========+===========+
| OLS (no regularization)       | None    | any       |
+-------------------------------+---------+-----------+
| Ridge (L2)                    | > 0     | 0.0       |
+-------------------------------+---------+-----------+
| Lasso (L1)                    | > 0     | 1.0       |
+-------------------------------+---------+-----------+
| Elastic Net                   | > 0     | (0, 1)    |
+-------------------------------+---------+-----------+

poisson_reg()
-------------

**Purpose**: Poisson regression for count data

**Use Cases**:
- Count data (0, 1, 2, 3, ...)
- Event counts
- Rare events

**Example**:

.. code-block:: python

   from py_parsnip import poisson_reg

   spec = poisson_reg()
   fit = spec.fit(train, "count ~ x1 + x2")

gen_additive_mod()
------------------

**Purpose**: Generalized Additive Models (GAMs) with splines

**Benefits**:
- Non-linear relationships
- Interpretable via partial dependence plots
- Automatic smoothing

**Example**:

.. code-block:: python

   from py_parsnip import gen_additive_mod

   spec = gen_additive_mod()
   fit = spec.fit(train, "y ~ s(x1) + s(x2)")  # Splines on x1, x2

pls()
-----

**Purpose**: Partial Least Squares regression. Finds latent components that maximize
covariance between predictors and outcomes, providing dimension reduction while
maintaining predictive power. Ideal when predictors are highly correlated.

**Engines**: sklearn

**Parameters**:

- ``num_comp``: Number of PLS components to extract (default: 2)
- ``predictor_prop``: Proportion of predictor variance to explain (alternative to ``num_comp``)

**Example**:

.. code-block:: python

   from py_parsnip import pls

   # PLS with 2 components (default)
   spec = pls(num_comp=2)
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # More components for high-dimensional data
   spec = pls(num_comp=10)
   fit = spec.fit(train, "y ~ x1 + x2 + x3 + x4 + x5")
   outputs, coefs, stats = fit.extract_outputs()

svm_rbf()
---------

**Purpose**: Support Vector Machine with Radial Basis Function (RBF) kernel. Effective
for non-linear regression by mapping data into a higher-dimensional space.

**Engines**: sklearn

**Parameters**:

- ``cost``: Regularization parameter C (default: 1.0). Higher = less regularization.
- ``rbf_sigma``: RBF kernel coefficient gamma (default: ``"scale"``). Controls influence radius.
- ``margin``: Epsilon tube width for SVR (default: 0.1). No penalty within this margin.

**Example**:

.. code-block:: python

   from py_parsnip import svm_rbf

   # Default SVM with RBF kernel
   spec = svm_rbf()
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # Higher cost (less regularization) with specific gamma
   spec = svm_rbf(cost=10.0, rbf_sigma=0.1)
   fit = spec.fit(train, "y ~ x1 + x2 + x3")

   # Custom epsilon tube
   spec = svm_rbf(cost=5.0, rbf_sigma=0.05, margin=0.15)
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

svm_linear()
------------

**Purpose**: Support Vector Machine with linear kernel. Fast SVM variant for
linear regression problems with epsilon-insensitive loss.

**Engines**: sklearn

**Parameters**:

- ``cost``: Regularization parameter C (default: 1.0). Higher = less regularization.
- ``margin``: Epsilon tube width for SVR (default: 0.0).

**Example**:

.. code-block:: python

   from py_parsnip import svm_linear

   # Default linear SVM
   spec = svm_linear()
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # Higher cost with wider epsilon tube
   spec = svm_linear(cost=10.0, margin=0.1)
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   outputs, coefs, stats = fit.extract_outputs()

svm_poly()
----------

**Purpose**: Support Vector Machine with polynomial kernel. Models polynomial
relationships between features, from quadratic to higher-order.

**Engines**: sklearn

**Parameters**:

- ``cost``: Regularization parameter C (default: 1.0)
- ``degree``: Polynomial degree (default: 3). Use 2 for quadratic, 3 for cubic, etc.
- ``scale_factor``: Kernel coefficient gamma (default: ``"scale"``)
- ``margin``: Epsilon tube width for SVR (default: 0.1)

**Example**:

.. code-block:: python

   from py_parsnip import svm_poly

   # Cubic SVM (default degree=3)
   spec = svm_poly()
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # Quadratic SVM with higher cost
   spec = svm_poly(degree=2, cost=10.0)
   fit = spec.fit(train, "y ~ x1 + x2")

   # Fourth-order polynomial with custom gamma
   spec = svm_poly(degree=4, cost=5.0, scale_factor=0.1, margin=0.2)
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

When to Use
-----------

**linear_reg()**:
- Linear relationships
- Need interpretability
- Want statistical inference
- Regularization for high-dimensional data

**poisson_reg()**:
- Count data
- Non-negative outcomes
- Rare events

**gen_additive_mod()**:
- Non-linear relationships
- Want interpretability
- Smooth curves needed

**pls()**:
- Highly correlated predictors (multicollinearity)
- More predictors than observations
- Dimension reduction with predictive focus

**svm_rbf()**:
- Non-linear relationships
- Medium-sized datasets
- Robust to outliers in feature space

**svm_linear()**:
- Linear relationships with margin-based loss
- Alternative to linear_reg with different loss function
- Fast training for large feature spaces

**svm_poly()**:
- Polynomial relationships between features
- When degree of non-linearity is roughly known
- Alternative to RBF when polynomial structure is expected

See Also
--------

* :doc:`../api/parsnip` - Complete API reference
* :doc:`../user_guide/quickstart` - Examples
* :doc:`classification_models`
* :doc:`count_robust_models`
* :doc:`volatility_models`
* :doc:`additional_time_series`

.. toctree::
   :hidden:

   classification_models
   count_robust_models
   volatility_models
   additional_time_series
