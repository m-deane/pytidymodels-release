SHAP Interpretability Examples
==============================

Complete examples for model explanations with SHAP.

Basic Feature Importance
------------------------

.. code-block:: python

   from py_interpret import explain, explain_plot
   from py_parsnip import rand_forest
   from py_workflows import workflow
   import pandas as pd
   import numpy as np

   # Sample data
   np.random.seed(42)
   n = 200
   data = pd.DataFrame({
       'price': np.random.rand(n) * 100,
       'advertising': np.random.rand(n) * 50,
       'temperature': np.random.randn(n) * 10 + 20,
       'promotion': np.random.choice([0, 1], n),
       'sales': np.random.rand(n) * 1000
   })

   train = data.iloc[:160]
   test = data.iloc[160:]

   # Fit model
   wf = workflow().add_formula('sales ~ .').add_model(rand_forest(trees=100))
   fit = wf.fit(train)

   # Get SHAP values
   shap_values = explain(fit, test)
   print(f"SHAP values shape: {shap_values.shape}")

Summary Plot (Beeswarm)
-----------------------

Global feature importance with value distributions:

.. code-block:: python

   # Basic summary plot
   fig = explain_plot(fit, test, plot_type='summary')
   fig.show()

   # Customize display
   fig = explain_plot(fit, test, plot_type='summary',
                      max_display=10,      # Top 10 features
                      show_values=True)
   fig.show()

Waterfall Plot
--------------

Explain individual predictions:

.. code-block:: python

   # Single observation
   fig = explain_plot(fit, test.iloc[[0]], plot_type='waterfall')
   fig.show()

   # Specific observation by index
   fig = explain_plot(fit, test, plot_type='waterfall', observation=5)
   fig.show()

   # Compare two observations
   for i in [0, 10]:
       fig = explain_plot(fit, test, plot_type='waterfall', observation=i)
       fig.show()

Force Plot
----------

Interactive visualization of prediction breakdown:

.. code-block:: python

   # Single observation
   fig = explain_plot(fit, test, plot_type='force', observation=0)
   fig.show()

   # Multiple observations (stacked)
   fig = explain_plot(fit, test.iloc[:20], plot_type='force')
   fig.show()

Dependence Plot
---------------

Feature effects with interaction detection:

.. code-block:: python

   # Single feature dependence
   fig = explain_plot(fit, test, plot_type='dependence', feature='price')
   fig.show()

   # With specific interaction variable
   fig = explain_plot(fit, test, plot_type='dependence',
                      feature='price', interaction='advertising')
   fig.show()

   # All main features
   for feature in ['price', 'advertising', 'temperature']:
       fig = explain_plot(fit, test, plot_type='dependence', feature=feature)
       fig.show()

Temporal Plot
-------------

SHAP values over time for time series:

.. code-block:: python

   # Add date column
   test_ts = test.copy()
   test_ts['date'] = pd.date_range('2024-01-01', periods=len(test), freq='D')

   # SHAP values over time
   fig = explain_plot(fit, test_ts, plot_type='temporal', date_column='date')
   fig.show()

   # Focus on specific features
   fig = explain_plot(fit, test_ts, plot_type='temporal',
                      date_column='date',
                      features=['price', 'promotion'])
   fig.show()

SHAP Interaction Values
-----------------------

Pairwise feature interactions:

.. code-block:: python

   # Compute interaction values (slower)
   interactions = explain(fit, test, interactions=True)

   # Shape: (n_samples, n_features, n_features)
   print(f"Interaction shape: {interactions.shape}")

   # Main effects on diagonal
   # Interaction effects off-diagonal

Per-Group SHAP (Nested Models)
------------------------------

Explain predictions for each group:

.. code-block:: python

   from py_interpret import explain_nested

   # Create panel data
   panel_data = pd.concat([
       pd.DataFrame({
           'store_id': f'store_{i}',
           'price': np.random.rand(50) * 100,
           'sales': np.random.rand(50) * 1000
       }) for i in range(3)
   ])

   # Fit nested model
   wf = workflow().add_formula('sales ~ price').add_model(rand_forest(trees=50))
   nested_fit = wf.fit_nested(panel_data, group_col='store_id')

   # Explain each group
   group_shap = explain_nested(nested_fit, panel_data, group_col='store_id')

   # Plot for specific group
   store_a_data = panel_data[panel_data['store_id'] == 'store_0']
   fig = explain_plot(nested_fit, store_a_data, plot_type='summary')
   fig.show()

Model Comparison
----------------

Compare feature importance across models:

.. code-block:: python

   from py_parsnip import linear_reg, boost_tree

   # Fit multiple models
   models = {
       'linear': linear_reg(),
       'rf': rand_forest(trees=100),
       'xgb': boost_tree(trees=100).set_engine('xgboost')
   }

   results = {}
   for name, model in models.items():
       wf = workflow().add_formula('sales ~ .').add_model(model)
       fit = wf.fit(train)
       shap_values = explain(fit, test)
       results[name] = shap_values

   # fit.explain() returns a long frame (observation_id, variable, shap_value,
   # abs_shap, ...), so average abs_shap per variable
   for name, shap_vals in results.items():
       mean_abs = shap_vals.groupby('variable')['abs_shap'].mean()
       print(f"\n{name}:")
       print(mean_abs.sort_values(ascending=False))

Explainer Selection
-------------------

Control which SHAP explainer is used:

.. code-block:: python

   # Auto-selects based on model type:
   # - TreeExplainer: Random forests, gradient boosting (fast, exact)
   # - LinearExplainer: Linear models (fast, exact)
   # - KernelExplainer: Any model (slower, approximate)

   # Force specific explainer
   shap_values = explain(fit, test, explainer='kernel')

   # For complex models where tree/linear don't apply
   shap_values = explain(fit, test, explainer='sampling')

See Also
--------

* :doc:`../user_guide/interpretability` - Interpretability guide
* :doc:`../api/interpret` - Interpret API reference
