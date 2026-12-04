Model Interpretability
======================

py-tidymodels integrates with SHAP for model explanations, helping you understand feature importance and individual predictions.

Overview
--------

The py-interpret package provides:

* Auto-explainer selection (TreeExplainer, LinearExplainer, KernelExplainer)
* 5 visualization types
* SHAP interaction values
* Per-group SHAP for nested models
* Integration with ModelFit and WorkflowFit

Quick Start
-----------

.. code-block:: python

   from py_interpret import explain, explain_plot

   # Fit a model
   fit = linear_reg().fit(data, 'y ~ x1 + x2 + x3')

   # Explain predictions
   shap_values = explain(fit, data)

   # Visualize feature importance
   fig = explain_plot(fit, data, plot_type='summary')
   fig.show()

Visualization Types
-------------------

Summary Plot (Beeswarm)
~~~~~~~~~~~~~~~~~~~~~~~

Global feature importance with value distributions:

.. code-block:: python

   fig = explain_plot(fit, data, plot_type='summary')
   fig.show()

   # Customize
   fig = explain_plot(fit, data, plot_type='summary',
                      max_display=10,  # Top 10 features
                      show_values=True)

Waterfall Plot
~~~~~~~~~~~~~~

Explain a single prediction:

.. code-block:: python

   # Single observation
   fig = explain_plot(fit, data.iloc[[0]], plot_type='waterfall')
   fig.show()

   # Specify observation index
   fig = explain_plot(fit, data, plot_type='waterfall', observation=5)

Force Plot
~~~~~~~~~~

Interactive visualization of prediction breakdown:

.. code-block:: python

   # Single observation
   fig = explain_plot(fit, data, plot_type='force', observation=10)
   fig.show()

   # Multiple observations
   fig = explain_plot(fit, data.iloc[:20], plot_type='force')

Dependence Plot
~~~~~~~~~~~~~~~

Feature effect with interaction detection:

.. code-block:: python

   # Single feature
   fig = explain_plot(fit, data, plot_type='dependence', feature='price')
   fig.show()

   # With specific interaction
   fig = explain_plot(fit, data, plot_type='dependence',
                      feature='price', interaction='quantity')

Temporal Plot
~~~~~~~~~~~~~

SHAP values over time for time series:

.. code-block:: python

   fig = explain_plot(fit, data, plot_type='temporal',
                      date_column='date')
   fig.show()

   # Focus on specific features
   fig = explain_plot(fit, data, plot_type='temporal',
                      date_column='date',
                      features=['price', 'promotion'])

SHAP Interaction Values
-----------------------

Capture pairwise feature interactions:

.. code-block:: python

   # Compute interaction values (slower)
   interactions = explain(fit, data, interactions=True)

   # Access interaction matrix
   print(interactions.shape)  # (n_samples, n_features, n_features)

Per-Group SHAP for Nested Models
--------------------------------

Explain predictions for each group:

.. code-block:: python

   from py_workflows import workflow
   from py_interpret import explain_nested

   # Fit nested model
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())
   nested_fit = wf.fit_nested(data, group_col='store_id')

   # Explain each group
   group_shap = explain_nested(nested_fit, data, group_col='store_id')

   # Plot for specific group
   fig = explain_plot(nested_fit, data[data['store_id'] == 'A'],
                      plot_type='summary')

Workflow Integration
--------------------

SHAP works with workflows:

.. code-block:: python

   from py_workflows import workflow

   wf = (
       workflow()
       .add_formula("sales ~ price + promotion + temperature")
       .add_model(rand_forest(trees=100))
   )

   fit = wf.fit(train)

   # Explain workflow predictions
   shap_values = explain(fit, test)
   fig = explain_plot(fit, test, plot_type='summary')

Explainer Selection
-------------------

SHAP automatically selects the appropriate explainer:

* **TreeExplainer**: Random forests, gradient boosting (fast, exact)
* **LinearExplainer**: Linear models (fast, exact)
* **KernelExplainer**: Any model (slower, approximate)

Force specific explainer:

.. code-block:: python

   shap_values = explain(fit, data, explainer='kernel')

Best Practices
--------------

1. **Use representative data**: SHAP values depend on the data distribution
2. **Limit features for visualization**: Use max_display parameter
3. **Check interaction effects**: Use dependence plots to detect interactions
4. **Consider model type**: Tree-based models get exact SHAP values
5. **Background data**: For kernel explainer, use a representative sample

See Also
--------

* :doc:`../api/interpret` - Complete API reference
* :doc:`../examples/shap_interpretability` - Detailed examples
