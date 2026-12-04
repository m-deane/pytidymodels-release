Core Concepts
=============

Architecture Overview
---------------------

py-tidymodels follows a layered architecture inspired by R's tidymodels ecosystem:

.. image:: ../_static/architecture.png
   :alt: Architecture Diagram
   :align: center

.. note::
   Architecture diagram coming soon. See :doc:`/api/index` for the full package reference.

Layer 1: py-hardhat
~~~~~~~~~~~~~~~~~~~

**Purpose**: Low-level data preprocessing abstraction

**Key Components**:

* **Blueprint**: Immutable preprocessing metadata (formula, factor levels, column order)
* **MoldedData**: Preprocessed data ready for modeling (predictors, outcomes, extras)
* **mold()**: Formula → model matrix conversion (training phase)
* **forge()**: Apply blueprint to new data (prediction phase)

**Why It Matters**: Ensures consistent transformations between training and prediction. The same categorical encodings, column order, and transformations are applied to test data.

Layer 2: py-parsnip
~~~~~~~~~~~~~~~~~~~

**Purpose**: Unified model specification interface

**Key Design Patterns**:

1. **Immutable Specifications**: ModelSpec is a frozen dataclass
2. **Registry-Based Engines**: Decorator pattern for engine registration
3. **Dual-Path Preprocessing**: Standard vs Raw data handling
4. **Standardized Outputs**: Three-DataFrame pattern

**Models Available**: 53 production-ready models across 15 categories

Layer 3: py-rsample
~~~~~~~~~~~~~~~~~~~

**Purpose**: Train/test splitting and cross-validation

**Features**:

* Time series splits with period parsing
* K-fold cross-validation with stratification
* Rolling and expanding window CV
* Explicit date range support

Layer 4-8: Higher-Level Tools
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **py-workflows**: Compose preprocessing + model + postprocessing
* **py-recipes**: 138 preprocessing steps across 70 step files for feature engineering
* **py-yardstick**: 25 predictive metrics plus 4 diagnostic tests
* **py-tune**: 7 hyperparameter optimization methods (grid, random, racing, simulated annealing, Bayesian)
* **py-workflowsets**: Multi-model comparison

Additional Packages
~~~~~~~~~~~~~~~~~~~

* **py-visualize**: Interactive Plotly visualizations
* **py-stacks**: Model ensembling via stacking
* **py-bayes**: Bayesian modeling with PyMC (linear, hierarchical, Poisson, logistic)
* **py-interpret**: SHAP-based model interpretability
* **py-backtest**: Vintage data backtesting and point-in-time CV
* **py-mlflow**: MLflow experiment tracking, model registry, and deployment
* **py-story**: Model storytelling and stakeholder-friendly reporting
* **py-reconcile**: Hierarchical time series reconciliation (5 methods)
* **py-causal**: Causal inference with causal forest (econml)
* **py-mcp**: Model Context Protocol server for AI tool integration

Key Design Principles
---------------------

Immutability
~~~~~~~~~~~~

Model specifications are immutable to prevent side effects:

.. code-block:: python

   spec = linear_reg(penalty=0.1)

   # Create new spec instead of modifying
   new_spec = spec.set_args(penalty=0.2)

   # Original spec unchanged
   assert spec.args["penalty"] == 0.1
   assert new_spec.args["penalty"] == 0.2

Composability
~~~~~~~~~~~~~

Components can be combined in flexible ways:

.. code-block:: python

   # Compose preprocessing + model
   wf = (
       workflow()
       .add_formula("y ~ x1 + x2")
       .add_model(linear_reg())
   )

   # Or use recipes
   rec = recipe().step_normalize().step_dummy(["category"])
   wf = workflow().add_recipe(rec).add_model(linear_reg())

Method Chaining
~~~~~~~~~~~~~~~

Fluent interfaces enable readable pipelines:

.. code-block:: python

   outputs, coefs, stats = (
       workflow()
       .add_formula("y ~ .")
       .add_model(linear_reg())
       .fit(train)
       .evaluate(test)
       .extract_outputs()
   )

Standardized Outputs
~~~~~~~~~~~~~~~~~~~~

All models return three DataFrames:

1. **Outputs**: Observation-level results (actuals, fitted, residuals)
2. **Coefficients**: Model parameters with statistical inference
3. **Stats**: Model-level metrics and diagnostics

This consistency makes it easy to compare models and visualize results.

Data Flow
---------

Training Flow
~~~~~~~~~~~~~

.. code-block:: text

   Raw Data → mold() → MoldedData → Engine.fit() → ModelFit
                ↓
            Blueprint (saved for prediction)

Prediction Flow
~~~~~~~~~~~~~~~

.. code-block:: text

   New Data → forge(blueprint) → Transformed Data → Engine.predict() → Predictions

The blueprint ensures test data gets the same transformations as training data.

Working with Formulas
---------------------

Basic Formulas
~~~~~~~~~~~~~~

.. code-block:: python

   # Simple formula
   "y ~ x1 + x2"

   # All predictors
   "y ~ ."

   # Interactions
   "y ~ x1 + x2 + I(x1*x2)"

   # Polynomials
   "y ~ x1 + I(x1**2) + I(x1**3)"

Categorical Variables
~~~~~~~~~~~~~~~~~~~~~

Automatically one-hot encoded:

.. code-block:: python

   # If 'category' has levels ['A', 'B', 'C']
   molded = mold("y ~ category", data)

   # Creates columns: category_B, category_C
   # (A is reference level)

Working with Recipes
--------------------

Recipe Workflow
~~~~~~~~~~~~~~~

.. code-block:: python

   # 1. Define recipe
   rec = recipe().step_normalize().step_dummy(["cat"])

   # 2. Prep on training data (learn parameters)
   rec_prepped = rec.prep(train)

   # 3. Bake data (apply transformations)
   train_processed = rec_prepped.bake(train)
   test_processed = rec_prepped.bake(test)

Why prep/bake?
~~~~~~~~~~~~~~

* **prep()**: Learns parameters from training data (means, std devs, factor levels)
* **bake()**: Applies learned parameters to any data (train or test)
* This prevents data leakage - test data never influences preprocessing parameters

Time Series Considerations
--------------------------

Date Column Handling
~~~~~~~~~~~~~~~~~~~~

Time series models need special handling:

.. code-block:: python

   # Date as predictor (auto-detected)
   spec = prophet_reg()
   fit = spec.fit(data, "sales ~ date + feature1")

   # Or specify explicitly
   spec = spec.set_args(date_col="date")

Raw vs Standard Path
~~~~~~~~~~~~~~~~~~~~

* **Standard Path**: Uses mold/forge (linear models, tree models)
* **Raw Path**: Bypasses mold/forge (Prophet, ARIMA)

Raw path is needed when datetime columns cause issues with formulaic's categorical encoding.

Panel/Grouped Modeling
----------------------

Nested Approach
~~~~~~~~~~~~~~~

Fit separate model per group:

.. code-block:: python

   wf = workflow().add_formula("y ~ x").add_model(linear_reg())

   # One model per store
   nested_fit = wf.fit_nested(data, group_col="store_id")

Global Approach
~~~~~~~~~~~~~~~

Single model with group as feature:

.. code-block:: python

   # Group becomes a predictor
   global_fit = wf.fit_global(data, group_col="store_id")

When to Use Each
~~~~~~~~~~~~~~~~

* **Nested**: Groups have different patterns (e.g., premium vs budget stores)
* **Global**: Groups share patterns, or limited data per group

Conformal Prediction
--------------------

Distribution-free prediction intervals with finite-sample coverage guarantees:

.. code-block:: python

   # Get 95% conformal prediction intervals
   conformal_preds = fit.conformal_predict(test, alpha=0.05)

   # 5 methods available: split, cv+, jackknife+, enbpi, auto
   conformal_preds = fit.conformal_predict(test, alpha=0.05, method='cv+')

   # Integrate with extract_outputs
   outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)

Bayesian Modeling
-----------------

PyMC integration for probabilistic inference:

.. code-block:: python

   from py_parsnip import linear_reg
   from py_bayes.priors import normal, student_t, half_cauchy

   # Bayesian linear regression with custom priors
   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': student_t(nu=3, mu=0, sigma=2.5),
       'sigma': half_cauchy(beta=5)
   })

   # Hierarchical models with partial pooling
   hier_spec = linear_reg().set_engine("pymc_hierarchical", group_col='store_id')

Model Interpretability
----------------------

SHAP-based model explanations:

.. code-block:: python

   from py_interpret import explain, explain_plot

   # Explain predictions
   shap_values = explain(fit, data)

   # 5 visualization types
   fig = explain_plot(fit, data, plot_type='summary')     # Beeswarm
   fig = explain_plot(fit, data, plot_type='waterfall')   # Single prediction
   fig = explain_plot(fit, data, plot_type='force')       # Force plot
   fig = explain_plot(fit, data, plot_type='dependence')  # Feature interaction
   fig = explain_plot(fit, data, plot_type='temporal')    # Time series

Next Steps
----------

* :doc:`recipes` - Master feature engineering
* :doc:`time_series` - Deep dive into time series
* :doc:`workflows` - Build complex pipelines
* :doc:`bayesian` - Bayesian modeling with PyMC
* :doc:`interpretability` - Model explanations with SHAP
* :doc:`conformal` - Conformal prediction intervals
* :doc:`../api/parsnip` - 78 model spec files (77 active, and the deprecated sarimax_reg)
