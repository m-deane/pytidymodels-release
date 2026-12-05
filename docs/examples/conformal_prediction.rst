Conformal Prediction Examples
=============================

Complete examples for distribution-free prediction intervals.

Basic Conformal Intervals
-------------------------

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import linear_reg
   import pandas as pd
   import numpy as np

   # Sample data
   np.random.seed(42)
   n = 200
   data = pd.DataFrame({
       'x1': np.random.randn(n),
       'x2': np.random.randn(n),
       'y': np.random.randn(n) * 2 + 5
   })

   train = data.iloc[:160]
   test = data.iloc[160:]

   # Fit model
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())
   fit = wf.fit(train)

   # Get 95% conformal prediction intervals
   preds = fit.conformal_predict(test, alpha=0.05)
   print(preds[['.pred', '.pred_lower', '.pred_upper']])

Method Comparison
-----------------

Compare different conformal methods:

.. code-block:: python

   methods = ['split', 'cv+', 'jackknife+']

   for method in methods:
       preds = fit.conformal_predict(test, alpha=0.05, method=method)
       interval_width = (preds['.pred_upper'] - preds['.pred_lower']).mean()
       # preds has a fresh 0..n-1 index, test keeps its original one: compare arrays
       coverage = ((test['y'].to_numpy() >= preds['.pred_lower'].to_numpy()) &
                   (test['y'].to_numpy() <= preds['.pred_upper'].to_numpy())).mean()
       print(f"{method}: width={interval_width:.2f}, coverage={coverage:.1%}")

Integration with extract_outputs()
----------------------------------

``WorkflowFit.extract_outputs()`` takes no arguments, so the intervals are
added by joining the ``conformal_predict()`` frame onto the test rows:

.. code-block:: python

   # Fit and evaluate
   fit = wf.fit(train).evaluate(test)
   outputs, coefs, stats = fit.extract_outputs()

   # Conformal intervals for the same rows, as a separate frame
   preds = fit.conformal_predict(test, alpha=0.05)
   test_rows = outputs[outputs['split'] == 'test'].reset_index(drop=True)
   combined = pd.concat([test_rows[['actuals', 'fitted']], preds[['.pred_lower', '.pred_upper']]], axis=1)
   print(combined.head())

Time Series Forecasting
-----------------------

Use EnbPI method for time series:

.. code-block:: python

   from py_parsnip import prophet_reg
   from py_rsample import initial_time_split, training, testing

   # Time series data
   dates = pd.date_range('2020-01-01', periods=200, freq='D')
   ts_data = pd.DataFrame({
       'date': dates,
       'sales': np.cumsum(np.random.randn(200)) + 100
   })

   # Split
   split = initial_time_split(
       ts_data,
       date_column='date',
       train_end='2020-06-01',
       test_start='2020-06-02'
   )
   train_ts = training(split)
   test_ts = testing(split)

   # Fit Prophet
   spec = prophet_reg()
   fit = spec.fit(train_ts, 'sales ~ date')

   # Use enbpi for time series
   preds = fit.conformal_predict(test_ts, alpha=0.05, method='enbpi')

   # Or auto-select (will choose enbpi for time series)
   preds = fit.conformal_predict(test_ts, alpha=0.05, method='auto')

Coverage Verification
---------------------

Check empirical coverage:

.. code-block:: python

   def verify_coverage(test_y, preds, alpha):
       """Verify empirical coverage matches target."""
       test_y = np.asarray(test_y)
       in_interval = (
           (test_y >= preds['.pred_lower'].to_numpy()) &
           (test_y <= preds['.pred_upper'].to_numpy())
       )
       empirical = in_interval.mean()
       target = 1 - alpha
       print(f"Target: {target:.1%}, Empirical: {empirical:.1%}")
       return empirical

   # Test multiple alpha levels
   for alpha in [0.01, 0.05, 0.10, 0.20]:
       preds = fit.conformal_predict(test, alpha=alpha)
       verify_coverage(test['y'], preds, alpha)

Multiple Coverage Levels
------------------------

Get intervals at different confidence levels:

.. code-block:: python

   # Multiple levels
   intervals = {}
   for alpha in [0.10, 0.05, 0.01]:
       preds = fit.conformal_predict(test, alpha=alpha)
       intervals[f'{int((1-alpha)*100)}%'] = {
           'lower': preds['.pred_lower'],
           'upper': preds['.pred_upper']
       }

   # Combine for visualization
   combined = test.copy()
   for level, bounds in intervals.items():
       combined[f'lower_{level}'] = bounds['lower']
       combined[f'upper_{level}'] = bounds['upper']

WorkflowSet Comparison
----------------------

Compare intervals across models:

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Create workflow set
   wf_set = WorkflowSet.from_cross(
       preproc=['y ~ x1 + x2'],
       models=[linear_reg(), rand_forest(trees=100), boost_tree(trees=100)]
   )

   # compare_conformal() fits every workflow itself, then reports intervals on
   # the data it was given. Because it fits and calibrates on that same frame,
   # the widths and coverage are in-sample (the method warns about this).
   comparison = wf_set.compare_conformal(train, alpha=0.05)

   print("Interval Comparison:")
   print(comparison[['wflow_id', 'avg_interval_width', 'coverage']])

   # Select model with narrowest intervals
   best = comparison.loc[comparison['avg_interval_width'].idxmin()]
   print(f"\nBest model: {best['wflow_id']}")

Nested Model Integration
------------------------

Conformal intervals for per-group models:

.. code-block:: python

   # Panel data
   panel_data = pd.concat([
       pd.DataFrame({
           'group': f'g{i}',
           'x1': np.random.randn(100),
           'y': np.random.randn(100) + i
       }) for i in range(3)
   ])

   train_panel = panel_data.groupby('group').head(80)
   test_panel = panel_data.groupby('group').tail(20)

   # Fit nested model
   wf = workflow().add_formula('y ~ x1').add_model(linear_reg())
   nested_fit = wf.fit_nested(train_panel, group_col='group')

   # Get per-group conformal intervals
   preds = nested_fit.conformal_predict(test_panel, alpha=0.05)

   # Analyze by group
   for group in preds['group'].unique():
       group_preds = preds[preds['group'] == group]
       width = (group_preds['.pred_upper'] - group_preds['.pred_lower']).mean()
       print(f"{group}: mean interval width = {width:.2f}")

Visualization
-------------

Plot predictions with intervals:

.. code-block:: python

   import matplotlib.pyplot as plt

   # Get predictions
   preds = fit.conformal_predict(test, alpha=0.05)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 6))

   x = range(len(test))
   ax.scatter(x, test['y'], label='Actual', alpha=0.7)
   ax.plot(x, preds['.pred'], color='red', label='Prediction')
   ax.fill_between(x, preds['.pred_lower'], preds['.pred_upper'],
                   alpha=0.3, label='95% CI')

   ax.set_xlabel('Observation')
   ax.set_ylabel('Value')
   ax.legend()
   ax.set_title('Conformal Prediction Intervals')
   plt.show()

Comparison with Bayesian
------------------------

Compare conformal vs Bayesian intervals:

.. code-block:: python

   from py_bayes.priors import normal, half_cauchy

   # Conformal intervals
   conformal_preds = fit.conformal_predict(test, alpha=0.05)

   # Bayesian intervals
   spec_bayes = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': normal(mu=0, sigma=5),
       'sigma': half_cauchy(beta=5)
   })
   fit_bayes = spec_bayes.fit(train, 'y ~ x1 + x2')
   bayes_preds = fit_bayes.predict(test, type='conf_int')

   # Compare widths
   conformal_width = (conformal_preds['.pred_upper'] - conformal_preds['.pred_lower']).mean()
   bayes_width = (bayes_preds['.pred_upper'] - bayes_preds['.pred_lower']).mean()

   print(f"Conformal interval width: {conformal_width:.2f}")
   print(f"Bayesian interval width: {bayes_width:.2f}")

See Also
--------

* :doc:`../user_guide/conformal` - Conformal prediction guide
* :doc:`../user_guide/bayesian` - Bayesian intervals for comparison
