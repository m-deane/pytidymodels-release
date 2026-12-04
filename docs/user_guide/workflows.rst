Workflow Guide
==============

Workflows compose preprocessing, model fitting, and prediction into unified pipelines.

Basic Workflow
--------------

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import linear_reg

   wf = (
       workflow()
       .add_formula("y ~ x1 + x2")
       .add_model(linear_reg())
   )

   # Fit
   wf_fit = wf.fit(train)

   # Predict
   predictions = wf_fit.predict(test)

   # Evaluate
   wf_fit = wf_fit.evaluate(test)
   outputs, coefs, stats = wf_fit.extract_outputs()

Method Chaining
---------------

Complete pipeline in one chain:

.. code-block:: python

   outputs, coefs, stats = (
       workflow()
       .add_formula("y ~ .")
       .add_model(linear_reg())
       .fit(train)
       .evaluate(test)
       .extract_outputs()
   )

Post-processing
---------------

``add_postprocessor()`` clips, rounds, or thresholds the prediction frame
after ``predict()``, ``forecast()``, and ``conformal_predict()``. It can also
fit a calibrator and mark an equivocal band.

Calibration (``calibrate="logistic"``, ``"isotonic"``, ``"beta"``, or
``"linear"``) trains on predictions from rows the model did not fit.
Pass ``calibration_prop`` to hold out the time-ordered tail (the first
datetime column, or row order when there is no datetime), or pass
``data_calibration=`` to ``fit()``. The two cannot be combined, and omitting
both raises. ``fit.extract_postprocessor()`` reports ``calibrate`` and
``calibration_rows``. Probability calibrators clip to ``[0, 1]``.

``buffer`` with ``threshold`` writes the class ``equivocal`` when
``abs(score - threshold) <= buffer``. Accuracy, precision, recall,
F-measure, specificity, balanced accuracy, and Matthews correlation drop
that label and record the removed count on ``attrs["n_equivocal"]``.

.. code-block:: python

   wf = (
       workflow()
       .add_formula("sales ~ price")
       .add_model(linear_reg())
       .add_postprocessor(clip=(0, None), round=2)
   )
   wf_fit = wf.fit(train)
   predictions = wf_fit.predict(test)  # .pred is >= 0 and rounded to 2 decimals

``clip`` is ``(lower, upper)``. Either bound may be ``None``. ``threshold``
writes ``.pred_class`` from a numeric ``.pred`` (label ``positive_class`` when
``.pred >= threshold``) or from ``.pred_<class>`` probability columns.

.. code-block:: python

   wf = (
       workflow()
       .add_formula("default ~ .")
       .add_model(logistic_reg())
       .add_postprocessor(calibrate="isotonic", calibration_prop=0.2)
   )
   fit = wf.fit(train)
   fit.predict(test, type="prob")  # probabilities in [0, 1]
   fit.extract_postprocessor()     # {"calibrate": "isotonic", "calibration_rows": n}

With Recipes
------------

Integrate preprocessing:

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_normalize()
       .step_dummy(["category"])
   )

   rec_prepped = rec.prep(train)
   train_proc = rec_prepped.bake(train)
   test_proc = rec_prepped.bake(test)

   wf = (
       workflow()
       .add_formula("y ~ .")
       .add_model(linear_reg())
   )

   wf_fit = wf.fit(train_proc)
   wf_fit = wf_fit.evaluate(test_proc)

Parallel Processing
-------------------

All fit methods support parallel execution via the ``n_jobs`` parameter:

.. code-block:: python

   # Use all available CPU cores
   nested_fit = wf.fit_nested(data, group_col="store_id", n_jobs=-1)

   # Use specific number of cores
   nested_fit = wf.fit_nested(data, group_col="store_id", n_jobs=4)

   # Sequential execution (default)
   nested_fit = wf.fit_nested(data, group_col="store_id", n_jobs=1)

**n_jobs values:**

* ``1`` or ``None``: Sequential execution (default)
* ``-1``: Use all CPU cores
* ``-2``: Use all cores minus 1
* ``N > 1``: Use exactly N workers

Uses loky backend (true multiprocessing) for 3-6x speedup on CPU-bound tasks.

Recipe Preprocessing Control
----------------------------

When using recipes with cross-validation, you can control when preprocessing is applied:

.. code-block:: python

   from py_tune import fit_resamples
   from py_rsample import vfold_cv

   folds = vfold_cv(train, v=5)

   # Pre-prep recipe once (default, efficient for large datasets)
   results = fit_resamples(wf, resamples=folds)

   # Prep recipe per fold (better for small CV folds to avoid data leakage)
   results = fit_resamples(wf, resamples=folds, pre_prep_recipes=False)

**When to use ``pre_prep_recipes=False``:**

* Small CV folds where recipe parameters might differ significantly between folds
* Recipes with data-dependent steps (e.g., target encoding, PCA)
* When maximum protection against data leakage is needed

Panel/Grouped Models
--------------------

Nested Approach
~~~~~~~~~~~~~~~

Separate model per group:

.. code-block:: python

   # One model per store
   nested_fit = wf.fit_nested(data, group_col="store_id")

   # Predict for all stores
   predictions = nested_fit.predict(test)

   # Extract outputs (includes store_id column)
   outputs, coefs, stats = nested_fit.extract_outputs()

Global Approach
~~~~~~~~~~~~~~~

Single model with group as feature:

.. code-block:: python

   # Group becomes a predictor
   global_fit = wf.fit_global(data, group_col="store_id")

When to Use Each:
- **Nested**: Different patterns per group (e.g., premium vs budget stores)
- **Global**: Similar patterns, or limited data per group

Forecasting
-----------

Generate h-step ahead forecasts with automatic date generation:

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import prophet_reg

   wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   wf_fit = wf.fit(train)

   # Generate 30-step ahead forecast
   forecast_df = wf_fit.forecast(horizon=30)

   # Works with nested fits too
   nested_fit = wf.fit_nested(data, group_col="store_id")
   nested_forecast = nested_fit.forecast(horizon=30)  # Per-group forecasts

Extracting Components
----------------------

.. code-block:: python

   # Fit workflow
   wf_fit = wf.fit(train)

   # Extract individual pieces
   model_fit = wf_fit.extract_fit_parsnip()
   preprocessor = wf_fit.extract_preprocessor()
   model_spec = wf_fit.extract_spec_parsnip()

   # Access underlying engine
   sklearn_model = model_fit.extract_fit_engine()

Conformal Prediction
--------------------

Get prediction intervals with coverage guarantees:

.. code-block:: python

   # Fit model
   wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
   wf_fit = wf.fit(train)

   # Get 95% conformal prediction intervals
   preds = wf_fit.conformal_predict(test, alpha=0.05)
   print(preds[['.pred', '.pred_lower', '.pred_upper']])

   # Or include in extract_outputs
   outputs, coefs, stats = wf_fit.extract_outputs(conformal_alpha=0.05)

5 methods available: ``split``, ``cv+``, ``jackknife+``, ``enbpi``, ``auto``.

See :doc:`conformal` for details.

Model Interpretability
----------------------

Explain predictions with SHAP:

.. code-block:: python

   from py_interpret import explain, explain_plot

   # Explain predictions
   shap_values = explain(wf_fit, test)

   # Visualize
   fig = explain_plot(wf_fit, test, plot_type='summary')
   fig.show()

See :doc:`interpretability` for details.

Bayesian Models
---------------

Use Bayesian inference with workflows:

.. code-block:: python

   from py_bayes.priors import normal, half_cauchy

   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': normal(mu=0, sigma=5),
       'sigma': half_cauchy(beta=5)
   })

   wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
   wf_fit = wf.fit(train)

   # Get predictions with credible intervals
   preds = wf_fit.predict(test, type='conf_int')

See :doc:`bayesian` for details.

SQL scoring
-----------

``to_sql`` turns a fitted workflow into one ``SELECT`` statement. The
centring, scaling, and other training constants are the ones learned on the
training rows. ``sqlite``, ``ansi``, ``postgres``, and ``duckdb`` share this
subset. Natural logs are ``LN`` (SQLite ``LOG`` is base 10). A poisson log
``glm`` is ``EXP`` of the linear predictor. A sklearn ``decision_tree`` is
nested ``CASE WHEN``. ``step_mutate`` accepts arithmetic on columns and
numbers, plus ``log``, ``exp``, ``sqrt``, and ``abs``.

.. code-block:: python

   from py_workflows import to_sql, workflow_to_script

   sql = to_sql(wf_fit, table="scoring", dialect="sqlite")
   script = workflow_to_script(wf_fit)

``step_pca`` and other unsupported steps or models raise ``NotImplementedError``
naming the first one. ``workflow_to_script`` returns source whose
``build_workflow()`` rebuilds the spec, the recipe steps, and the formula.

Best Practices
--------------

1. **Use workflows for consistency**: Ensures same preprocessing for train/test
2. **Method chain for clarity**: Read top-to-bottom pipeline
3. **Extract for diagnostics**: Get fitted model for detailed analysis
4. **Panel models for heterogeneity**: Use nested when groups differ significantly
5. **Add conformal intervals**: Use ``conformal_predict()`` for uncertainty
6. **Explain predictions**: Use SHAP for model interpretability
7. **Enable parallel processing**: Use ``n_jobs=-1`` for faster fitting
8. **Use pre_prep_recipes=False for small CV folds**: Prevents data leakage in recipes
9. **Where sensitivity fits in the workflow**: score the test split with ``evaluate()``, call ``sensitivity()`` on those same rows, then write the story. See :doc:`sensitivity`.

See Also
--------

* :doc:`../api/workflows` - Complete API reference
* :doc:`recipes` - Preprocessing with recipes
* :doc:`conformal` - Conformal prediction intervals
* :doc:`bayesian` - Bayesian modeling
* :doc:`interpretability` - Model explanations
* :doc:`sensitivity` - Where sensitivity fits in the workflow
* :doc:`../examples/panel_models` - Panel modeling examples
