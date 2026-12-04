Model Storytelling
===================

This guide covers py-story, which generates stakeholder-friendly model explanations and reports.

Overview
--------

py-story bridges the gap between technical model outputs and business understanding by providing:

* **ModelStory**: Generate explanations for a single model
* **StorySet**: Compare explanations across multiple models
* Feature importance analysis (unified across SHAP, permutation, coefficients)
* Relationship visualization (PDPs, ICE, ALE plots)
* Causal vs predictive distinction
* LLM-enhanced narrative generation
* Interactive dashboards and HTML/PDF/PPTX report exports

Quick Start
-----------

.. code-block:: python

   from py_story import ModelStory

   # Create story from fitted workflow
   story = ModelStory(wf_fit, data)

   # Analyze feature importance
   importance = story.feature_importance(method='shap')

   # Visualize relationships
   fig = story.plot_relationship(feature='price', plot_type='pdp')
   fig.show()

   # Export HTML report
   story.export_html('model_report.html')

Feature Importance
------------------

Unified interface across multiple importance methods:

.. code-block:: python

   from py_story import ModelStory

   story = ModelStory(wf_fit, data)

   # SHAP-based importance
   shap_importance = story.feature_importance(method='shap')

   # Permutation-based importance
   perm_importance = story.feature_importance(method='permutation')

   # Coefficient-based (for linear models)
   coef_importance = story.feature_importance(method='coefficients')

   # Plot importance comparison
   fig = story.plot_importance(top_n=10)
   fig.show()

.. note::
   The feature importance chart shows a horizontal bar plot with features ranked by importance score.
   For linear models the bars reflect coefficient magnitudes (with sign); for tree-based models they
   reflect permutation or SHAP-based importance. Colors distinguish positive (blue) from negative
   (red) contributions.

Relationship Visualization
---------------------------

Partial Dependence Plots (PDPs)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Single feature PDP
   fig = story.plot_relationship(
       feature='price',
       plot_type='pdp'
   )
   fig.show()

   # Multiple features
   for feature in ['price', 'advertising', 'temperature']:
       fig = story.plot_relationship(feature=feature, plot_type='pdp')

.. note::
   A Partial Dependence Plot (PDP) shows the marginal effect of a single feature on the predicted
   outcome. The x-axis is the feature range; the y-axis is the average predicted response. Flat
   lines indicate little influence; steep monotonic lines indicate strong directional effects;
   non-linear curves suggest complex interactions that a simple coefficient cannot capture.

ICE Plots
~~~~~~~~~

Individual Conditional Expectation plots show per-observation effects:

.. code-block:: python

   fig = story.plot_relationship(
       feature='price',
       plot_type='ice'
   )

ALE Plots
~~~~~~~~~

Accumulated Local Effects -- unbiased alternative to PDPs:

.. code-block:: python

   fig = story.plot_relationship(
       feature='price',
       plot_type='ale'
   )

.. note::
   ALE plots are the recommended alternative to PDPs when predictor features are correlated.
   Unlike PDPs (which marginalize over the full feature distribution), ALE computes local
   effects in small feature windows, avoiding extrapolation into unrealistic regions of
   the feature space. Use ALE when ``price`` and ``advertising`` are correlated.

Multi-Model Comparison
-----------------------

Compare explanations across models with StorySet:

.. code-block:: python

   from py_story import StorySet

   # Create story set from multiple fits
   story_set = StorySet([fit1, fit2, fit3], data)

   # Compare feature importance across models
   comparison = story_set.compare_importance()

   # Export comparison report
   story_set.export_comparison('comparison_report.html')

Report Export
-------------

Generate stakeholder-friendly reports in multiple formats:

.. code-block:: python

   # HTML report
   story.export_html('report.html')

   # PDF report (requires weasyprint)
   story.export_pdf('report.pdf')

   # PowerPoint report
   story.export_pptx('report.pptx')

LLM-Enhanced Narratives
-------------------------

Generate natural language explanations using LLM integration:

.. code-block:: python

   # Generate narrative explanation
   narrative = story.generate_narrative()
   print(narrative)

   # Custom narrative focus
   narrative = story.generate_narrative(
       focus='feature_importance',
       audience='executive'
   )

Interactive Dashboard
---------------------

Launch an interactive Dash dashboard for model exploration:

.. code-block:: python

   from py_story import ModelStory

   story = ModelStory(wf_fit, data)

   # Launch interactive dashboard
   story.launch_dashboard(port=8050)

Visualization Modules
---------------------

``py_story.visualizations`` provides six dedicated plotting modules. All functions
are importable from the top-level package:

.. code-block:: python

   from py_story.visualizations import (
       plot_coefficient_forest, plot_coefficient_comparison, plot_vif_chart,
       plot_residuals_vs_fitted, plot_qq, plot_residual_histogram,
       plot_scale_location, plot_residual_diagnostics_panel,
       plot_residuals_vs_predictor, plot_variable_deepdive,
       plot_variable_comparison, create_enhanced_dashboard,
       create_stakeholder_summary, create_diagnostic_report,
       plot_model_metrics_comparison, plot_feature_importance_heatmap,
       create_model_comparison_dashboard, plot_prediction_comparison,
       plot_model_ranking_table,
   )

Coefficient Plots
~~~~~~~~~~~~~~~~~

Three functions for visualising model coefficients and multicollinearity:

.. code-block:: python

   from py_story.visualizations import (
       plot_coefficient_forest,
       plot_coefficient_comparison,
       plot_vif_chart,
   )

   # Forest plot: point estimates + confidence intervals for one model
   fig = plot_coefficient_forest(fit.coefficients)
   fig.show()

   # Side-by-side coefficient comparison across models
   coef_dict = {"Linear": lm_fit.coefficients, "Ridge": ridge_fit.coefficients}
   fig = plot_coefficient_comparison(coef_dict)
   fig.show()

   # VIF bar chart — bars above 5 or 10 are highlighted
   fig = plot_vif_chart(fit.coefficients)
   fig.show()

.. note::
   ``coefficients_df`` must be the DataFrame returned by ``extract_outputs()``
   (the second element of the three-DataFrame tuple). It must contain at minimum
   the columns ``variable``, ``coefficient``, ``lower_ci``, and ``upper_ci``.
   ``plot_vif_chart`` additionally requires a ``vif`` column.

Residual Diagnostics
~~~~~~~~~~~~~~~~~~~~

Six functions covering the standard residual diagnostic suite. All accept the
``outputs`` DataFrame (first element of ``extract_outputs()``):

.. code-block:: python

   from py_story.visualizations import (
       plot_residuals_vs_fitted,
       plot_qq,
       plot_residual_histogram,
       plot_scale_location,
       plot_residual_diagnostics_panel,
       plot_residuals_vs_predictor,
   )

   outputs = fit.extract_outputs()[0]

   # Residuals vs fitted values
   fig = plot_residuals_vs_fitted(outputs)
   fig.show()

   # Normal Q-Q plot
   fig = plot_qq(outputs)
   fig.show()

   # Histogram of residuals
   fig = plot_residual_histogram(outputs)
   fig.show()

   # Scale-location (sqrt |residuals| vs fitted)
   fig = plot_scale_location(outputs)
   fig.show()

   # 2x2 panel combining the four plots above
   fig = plot_residual_diagnostics_panel(outputs)
   fig.show()

   # Residuals vs a specific predictor
   fig = plot_residuals_vs_predictor(outputs, "advertising")
   fig.show()

.. note::
   ``plot_residual_diagnostics_panel`` is the fastest route to a publication-ready
   diagnostic grid. It combines residuals vs fitted, Q-Q, histogram, and
   scale-location into a single Plotly figure.

Variable Deep-Dive
~~~~~~~~~~~~~~~~~~

Combine outputs and coefficients into a single-variable analysis:

.. code-block:: python

   from py_story.visualizations import (
       plot_variable_deepdive,
       plot_variable_comparison,
   )

   outputs, coefficients, stats = fit.extract_outputs()

   # All available views for one variable in a single figure
   fig = plot_variable_deepdive(outputs, coefficients, "price")
   fig.show()

   # Cross-model comparison for the same variable
   coef_dict = {"LM": lm_fit.coefficients, "XGB": xgb_fit.coefficients}
   fig = plot_variable_comparison(outputs, coef_dict)
   fig.show()

Enhanced Dashboard
~~~~~~~~~~~~~~~~~~

Three functions for building richer, audience-targeted dashboards:

.. code-block:: python

   from py_story.visualizations import (
       create_enhanced_dashboard,
       create_stakeholder_summary,
       create_diagnostic_report,
   )

   outputs, coefficients, stats = fit.extract_outputs()

   # Full interactive Dash app with diagnostics, coefficients, and residuals
   app = create_enhanced_dashboard(outputs, coefficients)
   app.run_server(port=8051)

   # One-page stakeholder summary (Plotly figure, export-ready)
   fig = create_stakeholder_summary(outputs, coefficients)
   fig.show()

   # Technical diagnostic report (Plotly figure)
   fig = create_diagnostic_report(outputs, coefficients)
   fig.show()

Model Comparison Dashboard
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare multiple fitted models side-by-side:

.. code-block:: python

   from py_story.visualizations import (
       plot_model_metrics_comparison,
       plot_feature_importance_heatmap,
       create_model_comparison_dashboard,
       plot_prediction_comparison,
       plot_model_ranking_table,
   )

   metrics_dict = {
       "Linear": lm_fit.extract_outputs()[2],
       "XGBoost": xgb_fit.extract_outputs()[2],
       "Prophet": prophet_fit.extract_outputs()[2],
   }
   coef_dict = {
       "Linear": lm_fit.extract_outputs()[1],
       "XGBoost": xgb_fit.extract_outputs()[1],
   }
   outputs_dict = {
       "Linear": lm_fit.extract_outputs()[0],
       "XGBoost": xgb_fit.extract_outputs()[0],
   }

   # Bar/scatter chart of RMSE, MAE, R² across models
   fig = plot_model_metrics_comparison(metrics_dict)
   fig.show()

   # Heatmap of feature coefficients/importances across models
   fig = plot_feature_importance_heatmap(coef_dict)
   fig.show()

   # Overlay actual vs predicted for multiple models
   fig = plot_prediction_comparison(outputs_dict)
   fig.show()

   # Ranked summary table as a Plotly table figure
   fig = plot_model_ranking_table(metrics_dict)
   fig.show()

   # Full interactive comparison dashboard (Dash app)
   models_data = {
       "metrics": metrics_dict,
       "coefficients": coef_dict,
       "outputs": outputs_dict,
   }
   app = create_model_comparison_dashboard(models_data)
   app.run_server(port=8052)

Diagnostic Analysis
~~~~~~~~~~~~~~~~~~~

``DiagnosticAnalyzer`` runs statistical tests on residuals and outputs a
structured results dict:

.. code-block:: python

   from py_story.visualizations.analysis.diagnostics import DiagnosticAnalyzer

   outputs, coefficients, stats = fit.extract_outputs()
   analyzer = DiagnosticAnalyzer(outputs, coefficients)

   # Run all tests at once
   results = analyzer.run_all_diagnostics()
   print(results)

   # Or run individual tests
   print(analyzer.normality_test())         # Shapiro-Wilk / Jarque-Bera
   print(analyzer.homoscedasticity_test())  # Breusch-Pagan
   print(analyzer.autocorrelation_test())   # Durbin-Watson / Ljung-Box

.. note::
   ``run_all_diagnostics()`` returns a dict with keys ``normality``,
   ``homoscedasticity``, and ``autocorrelation``. Each sub-dict includes
   the test statistic, p-value, and a plain-language ``verdict`` string.

Variable report
---------------

``variable_report`` writes a one-page EDA pack for one column: distribution,
an Augmented Dickey-Fuller check, the autocorrelation function, the
relationship to an optional target, and any selection votes supplied for
that column. ``variable_reports`` does the same for a shortlist. ``output="pdf"``
uses WeasyPrint when it is installed. The page describes the observed series
and does not fit a model.

.. code-block:: python

   from py_story import variable_report

   html = variable_report(data, "price", target="sales", date_col="date")

See Also
--------

* :doc:`../api/story` - Complete API reference
* :doc:`interpretability` - SHAP-based model interpretability
* :doc:`../examples/shap_interpretability` - SHAP examples
