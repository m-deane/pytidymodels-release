Conformal Prediction
====================

py-tidymodels provides distribution-free prediction intervals with finite-sample coverage guarantees through conformal prediction methods.

Overview
--------

Conformal prediction provides:

* **Distribution-free**: No assumptions about data distribution
* **Finite-sample guarantees**: Valid coverage for any sample size
* **Model-agnostic**: Works with any prediction model
* **Adjustable coverage**: Control confidence level via alpha parameter

5 Methods Available
-------------------

* **split**: O(1) complexity, fastest, uses calibration set
* **cv+**: O(K) complexity, better data efficiency
* **jackknife+**: O(n) complexity, tightest intervals
* **enbpi**: Ensemble batch prediction intervals for time series
* **auto**: Automatic selection based on model/data characteristics

Quick Start
-----------

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import linear_reg

   # Fit model
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())
   fit = wf.fit(train)

   # Get 95% conformal prediction intervals
   preds = fit.conformal_predict(test, alpha=0.05)

   print(preds[['.pred', '.pred_lower', '.pred_upper']])

Basic Usage
-----------

Direct Conformal Predict
~~~~~~~~~~~~~~~~~~~~~~~~

Call ``conformal_predict()`` on any fitted model or workflow:

.. code-block:: python

   # With default settings (auto method)
   preds = fit.conformal_predict(test, alpha=0.05)

   # Specify method
   preds = fit.conformal_predict(test, alpha=0.05, method='cv+')

   # Change coverage level
   preds = fit.conformal_predict(test, alpha=0.10)  # 90% intervals

Via extract_outputs()
~~~~~~~~~~~~~~~~~~~~~

Integrate with the standard output extraction:

.. code-block:: python

   # Include conformal intervals in outputs
   outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)

   # Outputs now include prediction intervals
   print(outputs[['actuals', 'fitted', '.pred_lower', '.pred_upper']])

Method Details
--------------

Split Conformal
~~~~~~~~~~~~~~~

Fastest method using a held-out calibration set:

.. code-block:: python

   preds = fit.conformal_predict(test, alpha=0.05, method='split')

**Pros**: Very fast, O(1) complexity
**Cons**: Less data efficient, wider intervals

CV+ (Cross-Validation+)
~~~~~~~~~~~~~~~~~~~~~~~

Uses cross-validation for better data efficiency:

.. code-block:: python

   preds = fit.conformal_predict(test, alpha=0.05, method='cv+')

**Pros**: Better data efficiency, tighter intervals than split
**Cons**: Slower, O(K) complexity where K is number of folds

Jackknife+
~~~~~~~~~~

Leave-one-out approach for tightest intervals:

.. code-block:: python

   preds = fit.conformal_predict(test, alpha=0.05, method='jackknife+')

**Pros**: Tightest intervals, best coverage
**Cons**: Slowest, O(n) complexity

EnbPI (Ensemble Batch Prediction Intervals)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Designed for time series with temporal dependencies:

.. code-block:: python

   # For time series models
   preds = fit.conformal_predict(test, alpha=0.05, method='enbpi')

**Pros**: Handles temporal correlation, good for forecasting
**Cons**: Requires ensemble-capable model

Auto Selection
~~~~~~~~~~~~~~

Automatically selects best method based on model and data:

.. code-block:: python

   preds = fit.conformal_predict(test, alpha=0.05, method='auto')

   # Selection criteria:
   # - Time series model → enbpi
   # - Small dataset (< 500) → jackknife+
   # - Large dataset → cv+
   # - Very large dataset → split

WorkflowSet Comparison
----------------------

Compare conformal intervals across multiple models:

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Create workflow set
   wf_set = WorkflowSet.from_cross(
       preproc=['y ~ x1 + x2'],
       models=[linear_reg(), rand_forest(), boost_tree()]
   )

   # Fit all workflows
   wf_set_fit = wf_set.fit(train)

   # Compare conformal intervals
   comparison = wf_set_fit.compare_conformal(test, alpha=0.05)

   # View interval widths and coverage
   print(comparison[['wflow_id', 'mean_interval_width', 'coverage']])

Visualization
-------------

Plot prediction intervals:

.. code-block:: python

   from py_visualize import plot_forecast

   # Get conformal predictions
   preds = fit.conformal_predict(test, alpha=0.05)

   # Plot with intervals
   fig = plot_forecast(
       outputs,
       date_column='date',
       show_intervals=True,
       interval_cols=['.pred_lower', '.pred_upper']
   )
   fig.show()

Coverage Verification
---------------------

Verify empirical coverage matches target:

.. code-block:: python

   # Get predictions
   preds = fit.conformal_predict(test, alpha=0.05)

   # Calculate empirical coverage
   in_interval = (
       (test['y'] >= preds['.pred_lower']) &
       (test['y'] <= preds['.pred_upper'])
   )
   empirical_coverage = in_interval.mean()

   print(f"Target coverage: {1 - 0.05:.0%}")
   print(f"Empirical coverage: {empirical_coverage:.0%}")

   # Coverage guarantee: empirical >= 1 - alpha with high probability

Time Series Applications
------------------------

For time series forecasting:

.. code-block:: python

   from py_parsnip import prophet_reg

   # Fit Prophet model
   spec = prophet_reg()
   fit = spec.fit(train, 'sales ~ date + promotion')

   # Get conformal intervals (auto selects enbpi)
   preds = fit.conformal_predict(test, alpha=0.05)

   # Compare with Prophet's built-in intervals
   outputs, _, _ = fit.extract_outputs(conformal_alpha=0.05)

   # Conformal intervals are more reliable:
   # - No distributional assumptions
   # - Finite-sample guarantees
   # - Adaptive to model errors

Multiple Coverage Levels
------------------------

Get intervals at different confidence levels:

.. code-block:: python

   # 90%, 95%, and 99% intervals
   preds_90 = fit.conformal_predict(test, alpha=0.10)
   preds_95 = fit.conformal_predict(test, alpha=0.05)
   preds_99 = fit.conformal_predict(test, alpha=0.01)

   # Combine for visualization
   combined = test.copy()
   combined['lower_90'] = preds_90['.pred_lower']
   combined['upper_90'] = preds_90['.pred_upper']
   combined['lower_95'] = preds_95['.pred_lower']
   combined['upper_95'] = preds_95['.pred_upper']
   combined['lower_99'] = preds_99['.pred_lower']
   combined['upper_99'] = preds_99['.pred_upper']

Nested Model Integration
------------------------

Conformal prediction works with nested (per-group) models:

.. code-block:: python

   # Fit nested model
   wf = workflow().add_formula('y ~ x1').add_model(linear_reg())
   nested_fit = wf.fit_nested(data, group_col='store_id')

   # Get per-group conformal intervals
   preds = nested_fit.conformal_predict(test, alpha=0.05)

   # Intervals are computed per group
   for group in preds['store_id'].unique():
       group_preds = preds[preds['store_id'] == group]
       print(f"{group}: mean width = {(group_preds['.pred_upper'] - group_preds['.pred_lower']).mean():.2f}")

Best Practices
--------------

1. **Choose method based on dataset size**:
   - Small (< 500): jackknife+
   - Medium (500-5000): cv+
   - Large (> 5000): split or cv+

2. **Use enbpi for time series**: Handles temporal dependencies

3. **Verify coverage**: Check empirical coverage matches target

4. **Consider computational cost**: jackknife+ is O(n), split is O(1)

5. **Report interval widths**: Narrower intervals are more useful

6. **Combine with point predictions**: Use both for decision making

Comparison with Bayesian Intervals
----------------------------------

.. list-table::
   :header-rows: 1

   * - Aspect
     - Conformal
     - Bayesian
   * - Assumptions
     - None
     - Prior + likelihood
   * - Coverage guarantee
     - Finite-sample
     - Asymptotic
   * - Interpretation
     - Frequentist
     - Probabilistic
   * - Computational cost
     - Low to medium
     - High
   * - Model changes
     - Easy
     - Requires new inference

See Also
--------

* :doc:`../api/parsnip` - Model API reference
* :doc:`../api/workflows` - Workflow API reference
* :doc:`bayesian` - Bayesian prediction intervals
