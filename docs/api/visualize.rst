py-visualize: Interactive Visualizations
==========================================

The ``py_visualize`` package provides interactive Plotly visualizations for model diagnostics and results.

Main Functions
--------------

Forecast Visualization
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_forecast

.. image:: ../_static/images/examples/forecast_example.png
   :alt: Example forecast plot showing predicted values with confidence intervals
   :width: 100%
   :align: center

Residual Diagnostics
~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_residuals

.. image:: ../_static/images/examples/residuals_example.png
   :alt: Four-panel residual diagnostic plot including histogram, Q-Q plot, residuals vs fitted, and residuals over time
   :width: 100%
   :align: center

Time Series Diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_acf
.. autofunction:: py_visualize.plot_pacf

``plot_pacf`` warns and shortens ``max_lags`` when the series cannot support it.
On 36 observations with ``max_lags=20`` the bar trace has 18 values.

.. autofunction:: py_visualize.plot_calibration

.. image:: ../_static/images/examples/acf_example.png
   :alt: ACF bar chart with 95% confidence interval bands showing autocorrelation at each lag
   :width: 100%
   :align: center

.. image:: ../_static/images/examples/pacf_example.png
   :alt: PACF bar chart with 95% confidence interval bands showing partial autocorrelation at each lag
   :width: 100%
   :align: center

ACF and PACF plots help diagnose autocorrelation structure in model residuals:

- **ACF**: identify MA order — significant lags indicate moving average terms
- **PACF**: identify AR order — significant lags indicate autoregressive terms

Both functions return ``plotly.graph_objects.Figure`` with 95% confidence bands.

**Example:**

.. code-block:: python

   from py_visualize import plot_acf, plot_pacf

   fig_acf  = plot_acf(residuals, max_lags=24)
   fig_pacf = plot_pacf(residuals, max_lags=24)
   fig_acf.show()

Multi-Series Forecast Comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_forecast_multi

Model Comparison
~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_model_comparison

.. image:: ../_static/images/examples/model_comparison_example.png
   :alt: Bar chart comparing RMSE, MAE, and R-squared across four models on the test set
   :width: 100%
   :align: center

Tuning Visualizations
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_tune_results

.. image:: ../_static/images/examples/tune_results_example.png
   :alt: Heatmap of RMSE values across a grid of trees and min_n hyperparameter combinations
   :width: 100%
   :align: center

Decomposition Plots
~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_decomposition

.. image:: ../_static/images/examples/decomposition_example.png
   :alt: Seasonal decomposition plot showing trend, seasonal, and residual components
   :width: 100%
   :align: center

Forecast Components
~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_forecast_components

Correlation Plots
~~~~~~~~~~~~~~~~~

.. autofunction:: py_visualize.plot_correlation

.. image:: ../_static/images/examples/correlation_heatmap_example.png
   :alt: Correlation heatmap showing pairwise feature correlations with hierarchical clustering
   :width: 100%
   :align: center

.. autofunction:: py_visualize.plot_correlation_pairs

Examples
--------

Forecast Plot
~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_forecast
   from py_parsnip import prophet_reg

   # Fit model
   spec = prophet_reg()
   fit = spec.fit(train_data, "sales ~ date + feature1")
   fit = fit.evaluate(test_data)

   # Extract outputs
   outputs, coefs, stats = fit.extract_outputs()

   # Create interactive forecast plot
   fig = plot_forecast(outputs, title="Sales Forecast")
   fig.show()

Residual Diagnostics
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_residuals

   # Four diagnostic plots
   fig = plot_residuals(
       outputs,
       plot_type="all",  # "scatter", "histogram", "qq", "acf", "all"
       title="Residual Diagnostics"
   )
   fig.show()

Model Comparison
~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_model_comparison
   import pandas as pd

   # Combine stats from multiple models
   all_stats = pd.concat([
       stats_prophet.assign(model="Prophet"),
       stats_arima.assign(model="ARIMA"),
       stats_linear.assign(model="Linear")
   ])

   # Compare test metrics
   fig = plot_model_comparison(
       all_stats[all_stats['split'] == 'test'],
       metric="rmse",
       title="Model Comparison: Test RMSE"
   )
   fig.show()

Decomposition Plot
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_decomposition
   from py_parsnip import seasonal_reg

   # Fit STL model
   spec = seasonal_reg(seasonal_period=7)
   fit = spec.fit(train_data, "sales ~ date")

   # Extract components
   components = fit.fit_data["components"]

   # Plot decomposition
   fig = plot_decomposition(
       components,
       title="STL Decomposition"
   )
   fig.show()

Multi-Series Forecast Comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_forecast_multi
   from py_workflows import workflow
   from py_parsnip import linear_reg, prophet_reg
   import pandas as pd

   # Fit multiple models
   wf1 = workflow().add_formula("sales ~ date").add_model(linear_reg())
   wf2 = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   fit1 = wf1.fit(train).evaluate(test)
   fit2 = wf2.fit(train).evaluate(test)

   # Option 1: Pass list of fits
   fig = plot_forecast_multi([fit1, fit2], model_names=["Linear", "Prophet"])
   fig.show()

   # Option 2: Combine outputs DataFrames with a 'model' column
   out1, _, _ = fit1.extract_outputs()
   out2, _, _ = fit2.extract_outputs()
   out1["model"] = "Linear"
   out2["model"] = "Prophet"
   combined = pd.concat([out1, out2])

   fig = plot_forecast_multi(combined, include_residuals=True)
   fig.show()

Tuning Visualization
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_tune_results
   from py_tune import tune, tune_grid
   from py_parsnip import rand_forest
   from py_workflows import workflow
   from py_rsample import vfold_cv

   # Set up tuning
   spec = rand_forest(trees=tune(), min_n=tune()).set_mode("regression")
   wf = workflow().add_formula("y ~ .").add_model(spec)
   folds = vfold_cv(train_data, v=5)
   results = tune_grid(wf, resamples=folds, grid=10)

   # Auto-selects plot type based on number of parameters
   fig = plot_tune_results(results, metric="rmse", show_best=3)
   fig.show()

   # Force specific plot types
   fig = plot_tune_results(results, metric="rmse", plot_type="heatmap")
   fig = plot_tune_results(results, metric="rmse", plot_type="parallel")

Forecast Components
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_forecast_components
   from py_parsnip import arima_reg
   from py_workflows import workflow

   # Fit model
   wf = workflow().add_formula("sales ~ date").add_model(arima_reg())
   fit = wf.fit(train_data).evaluate(test_data)

   # Plot model-native components (actual, fitted, residuals)
   fig = plot_forecast_components(fit)
   fig.show()

Correlation Heatmap
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_correlation, plot_correlation_pairs

   # Full correlation matrix heatmap
   fig = plot_correlation(
       data,
       method="spearman",
       mask_upper=True,       # Show lower triangle only
       threshold=0.7,         # Bold annotations above 0.7
       cluster=True,          # Reorder by hierarchical clustering
       title="Feature Correlations"
   )
   fig.show()

   # Top correlated pairs as horizontal bar chart
   fig = plot_correlation_pairs(
       data,
       n_top=15,
       method="pearson",
       title="Top 15 Correlated Feature Pairs"
   )
   fig.show()

Customization
~~~~~~~~~~~~~

.. code-block:: python

   from py_visualize import plot_forecast
   import plotly.graph_objects as go

   # Create base plot
   fig = plot_forecast(outputs)

   # Customize layout
   fig.update_layout(
       template="plotly_dark",
       width=1200,
       height=600,
       font=dict(size=14)
   )

   # Add custom annotations
   fig.add_annotation(
       text="Forecast period",
       x="2024-01-01",
       y=100,
       showarrow=True
   )

   fig.show()

See Also
--------

* :doc:`../user_guide/visualization` - User guide for visualizations
* `Chapter 30 Notebook <../../_md/30-visualize-gallery.ipynb>`_ - Textbook gallery demonstrating all 11 plot functions

Read next
---------

..
   api-read-next:start

Plot helpers take a fit or a frame and return a Plotly figure.

* :doc:`Visualization <../user_guide/visualization>`
* Textbook chapter ``30-interactive-visualizations-and-dashboards`` (Interactive visualizations and dashboards)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   chart_fact_sheet(plot_type: 'str', outputs: 'pd.DataFrame', split: 'Optional[str]' = 'train') -> 'Dict[str, Any]'
       Key statistics and alt text for ''plot_type'' drawn from ''outputs''. Args: plot_type: ''residuals'', ''acf'', ''pacf'', ''diagnostics'' or ''forecast''. outputs: First frame returned by ''extract_outputs()''. split:...
   plot_forecast(fit, prediction_intervals: bool = True, title: Optional[str] = None, height: int = 500, width: Optional[int] = None, show_legend: bool = True, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Create interactive forecast plot with actual vs predicted values. Displays actuals as one continuous line, fitted values split by train/test, and optional prediction intervals. Parameters ---------- fit : WorkflowFit...
   plot_forecast_multi(outputs: Union[pandas.core.frame.DataFrame, list], model_names: Optional[list] = None, group: Optional[str] = None, include_residuals: bool = False, title: Optional[str] = None, height: int = 500, width: Optional[int] = None, show_legend: bool = True) -> plotly.graph_objs._figure.Figure
       Create interactive forecast plot comparing multiple models. Plots multiple models on the same chart, differentiated by the 'model' column in the outputs DataFrame. Supports filtering by group and optional residuals su...
   plot_residuals(fit, plot_type: str = 'all', split: str = 'train', title: Optional[str] = None, height: int = 600, width: Optional[int] = None, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Create residual diagnostic plots for model validation. Provides comprehensive diagnostic plots including residuals vs fitted, Q-Q plot, residuals over time, and histogram. Parameters ---------- fit : WorkflowFit or Ne...
   plot_acf(residuals: Union[numpy.ndarray, ForwardRef('pd.Series')], max_lags: int = 20, title: str = 'Autocorrelation Function (ACF)', alpha: float = 0.05, theme: str = 'emerald_dark', height: int = 500, width: Optional[int] = None) -> plotly.graph_objs._figure.Figure
       Plot autocorrelation function of residuals. Displays the ACF as a bar chart with ±1.96/√n white-noise confidence bands (dashed lines) and individual lag confidence intervals from statsmodels as error bars. Parameters...
   plot_pacf(residuals: Union[numpy.ndarray, ForwardRef('pd.Series')], max_lags: int = 20, title: str = 'Partial Autocorrelation Function (PACF)', alpha: float = 0.05, theme: str = 'emerald_dark', height: int = 500, width: Optional[int] = None) -> plotly.graph_objs._figure.Figure
       Plot partial autocorrelation function of residuals. Displays the PACF as a bar chart with ±1.96/√n white-noise confidence bands (dashed lines) and individual lag confidence intervals from statsmodels as error bars. Pa...
   plot_quantile_scatter(data, x_col: str, y_col: str, n_quantiles: int = 4, group_col: str = None, theme: str = 'emerald_dark', title: str = None) -> plotly.graph_objs._figure.Figure
       Scatter plot stratified by response-quantile group. Colours points by which quantile of y_col they fall in, making it easy to see if the x-y relationship changes at the tails of the distribution. Args: data: DataFrame...
   plot_model_comparison(stats_list: List[pandas.core.frame.DataFrame], model_names: Optional[List[str]] = None, metrics: Optional[List[str]] = None, split: str = 'test', plot_type: str = 'bar', title: Optional[str] = None, height: int = 500, width: Optional[int] = None, show_legend: bool = True, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Compare multiple models by performance metrics. Creates interactive visualizations comparing model performance across different metrics. Parameters ---------- stats_list : list of DataFrame List of stats DataFrames fr...
   plot_tune_results(tune_results, metric: str = 'rmse', plot_type: str = 'auto', title: Optional[str] = None, height: int = 500, width: Optional[int] = None, show_best: int = 0, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Visualize hyperparameter tuning results. Creates interactive visualizations showing how model performance varies with hyperparameter values. Parameters ---------- tune_results : TuneResults Results from tune_grid() or...
   plot_decomposition(data: pandas.core.frame.DataFrame, value_col: str, date_column: Optional[str] = None, period: Optional[int] = None, model: str = 'additive', method: str = 'stl', title: Optional[str] = None, height: int = 800, width: Optional[int] = None, theme: str = 'emerald_dark', *, date_col: Optional[str] = None) -> 'go.Figure'
       Plot seasonal decomposition showing trend, seasonal, and residual components. Uses statsmodels seasonal_decompose or STL decomposition to break a time series into its components and plots them as 4 vertically-stacked...
   plot_forecast_components(fit, data: Optional[pandas.core.frame.DataFrame] = None, title: Optional[str] = None, height: int = 700, width: Optional[int] = None, theme: str = 'emerald_dark') -> 'go.Figure'
       Plot individual model components for models that expose them. Extracts and plots model-native components such as trend, seasonality, and residuals from fitted workflow objects. For ARIMA/SARIMAX: fitted values and res...
   plot_correlation(data: pandas.core.frame.DataFrame, columns: Optional[List[str]] = None, method: str = 'pearson', threshold: Optional[float] = None, mask_upper: bool = False, annotate: bool = True, cluster: bool = False, title: Optional[str] = None, height: int = 600, width: Optional[int] = None, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Create an interactive correlation matrix heatmap. Parameters ---------- data : pd.DataFrame Input data. Non-numeric columns are automatically excluded. columns : list of str, optional Columns to include. If None, all...
   plot_correlation_pairs(data: pandas.core.frame.DataFrame, columns: Optional[List[str]] = None, n_top: int = 10, method: str = 'pearson', title: Optional[str] = None, height: int = 500, width: Optional[int] = None, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
       Show top correlated feature pairs as a horizontal bar chart. Parameters ---------- data : pd.DataFrame Input data. Non-numeric columns are automatically excluded. columns : list of str, optional Columns to include. If...
   plot_panel_eda(data: 'pd.DataFrame', date_col: 'str', target_col: 'str', group_col: 'str', metrics: 'List[str]' = None, facet_by: 'Optional[str]' = None, max_groups: 'int' = 16, height_per_row: 'int' = 200, width: 'Optional[int]' = None, theme: 'str' = 'emerald_dark', title: 'Optional[str]' = None) -> 'go.Figure'
       Faceted EDA grid: one panel per group showing the target series. Renders one subplot per group (e.g. per country) so you can quickly compare levels, trends, and seasonal patterns across all series in a panel dataset....
   plot_panel_acf(data: 'pd.DataFrame', date_col: 'str', target_col: 'str', group_col: 'str', max_lags: 'int' = 20, alpha: 'float' = 0.05, max_groups: 'int' = 9, height_per_row: 'int' = 220, width: 'Optional[int]' = None, theme: 'str' = 'emerald_dark', title: 'Optional[str]' = None) -> 'go.Figure'
       Faceted ACF grid: one ACF panel per group. Plots the Autocorrelation Function for each group in a panel dataset. Useful for quickly diagnosing whether different series share the same autocorrelation structure. Paramet...
   plot_series_with_events(data: 'pd.DataFrame', date_col: 'str', value_col: 'str', event_columns: 'Union[str, List[str]]', marker_symbol: 'str' = 'diamond', marker_size: 'int' = 12, title: 'Optional[str]' = None, height: 'int' = 450, width: 'Optional[int]' = None, theme: 'str' = 'emerald_dark') -> 'go.Figure'
       Plot a single time series with event/holiday markers overlaid. Draws the series as a line and overlays a marker (diamonds by default, matching the "little diamonds" event-callout style) on every row where an event/hol...
   plot_lag_coverage(data: "Union[pd.DataFrame, 'Recipe', 'PreparedRecipe']", columns: 'Optional[List[str]]' = None, plot_type: 'str' = 'bar', title: 'Optional[str]' = None, height: 'int' = 500, width: 'Optional[int]' = None, theme: 'str' = 'emerald_dark') -> 'go.Figure'
       Visualize non-missing coverage per lagged/rolling engineered feature. Lag, rolling-window, expanding-window, and EWM steps all leave the first N rows of their output column as NaN (the "warm-up" period). This makes it...
   plot_cv_splits(splits: 'Iterable[Any]', target_col: 'Optional[str]' = None, date_col: 'Optional[str]' = None, max_folds: 'Optional[int]' = None, height_per_fold: 'int' = 150, train_color: 'str' = '#10b981', test_color: 'str' = '#ef4444', boundary_line_color: 'str' = '#f59e0b', theme: 'str' = 'emerald_dark', title: 'Optional[str]' = None) -> 'go.Figure'
       Faceted train/test plot of py_rsample CV folds (one subplot per fold). Accepts the output of ''py_rsample'''s ''time_series_cv()'' / ''vfold_cv()'' (a ''TimeSeriesCV''/''VFoldCV'', or any iterable of ''RSplit'' object...
   create_dashboard(*args, **kwargs)
       Create the Model Health Check Dashboard (requires the [dashboard] extra). Thin lazy wrapper: ''dash'' / ''dash_bootstrap_components'' are only pulled in when this function is actually called, so ''import py_visualize'...
   run_dashboard(*args, **kwargs)
       Run the Model Health Check Dashboard (requires the [dashboard] extra). Thin lazy wrapper: ''dash'' / ''dash_bootstrap_components'' are only pulled in when this function is actually called. See :func:'py_visualize.dash...
   plot_rec(truth, estimate, error: 'str' = 'absolute', title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Regression Error Characteristic curve(s); legend shows each model's AOC.
   plot_rroc(truth, estimate, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Regression ROC curve(s) with each model's unshifted point marked.
   plot_halfnormal(x, n_sim: 'int' = 99, seed: 'Optional[int]' = None, level: 'float' = 0.95, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Half-normal plot with simulated envelope; ''x'' is residuals or a fit.
   plot_pr(truth, prob, positive_class=1, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Precision-recall curve(s); legend shows AUPRC, dashed line = prevalence.
   plot_gain(truth, estimate, positive_class=1, mode: 'str' = 'auto', n_bins: 'Optional[int]' = None, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Cumulative gain chart with random (diagonal) and perfect reference lines.
   plot_lift(truth, estimate, positive_class=1, mode: 'str' = 'auto', n_bins: 'Optional[int]' = 10, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Cumulative lift chart (default deciles) with the lift = 1 baseline.
   plot_ecdf_residuals(residuals, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450) -> 'go.Figure'
       Two-sided ECDF of residuals (negative and positive parts separately).
   plot_influence(fit: 'Any', cooks_threshold='4/n', resid_threshold: 'Optional[float]' = 3.0, leverage_threshold='2p/n', title: 'Optional[str]' = None, height: 'int' = 550, width: 'Optional[int]' = None, max_bubble_size: 'float' = 40.0, theme: 'str' = 'emerald_dark') -> 'go.Figure'
       Leverage vs externally studentized residual bubble plot. Each training observation is a point at ''(leverage, student_resid)'' with marker area proportional to Cook's distance. Rows exceeding the Cook's D or studentiz...
   plot_prediction(fit, split: 'str' = 'train', truth_col: 'Optional[str]' = None, pred_col: 'Optional[str]' = None, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 500, width: 'Optional[int]' = None) -> 'go.Figure'
       Predicted vs observed scatter with a 45-degree reference line. Parity with the auditor package's ''plot_prediction''. Parameters ---------- fit : WorkflowFit, ModelFit or pandas.DataFrame A fit exposing ''extract_outp...
   plot_residual_lag1(fit, split: 'str' = 'train', truth_col: 'Optional[str]' = None, pred_col: 'Optional[str]' = None, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 500, width: 'Optional[int]' = None) -> 'go.Figure'
       Scatter of each residual against the previous one (lag-1). Parity with the auditor package's ''plot_autocorrelation''. Uses :func:'py_yardstick.residual_stats.residual_lag1'; the lag-1 correlation is shown in the titl...
   plot_residual_boxplot(models, split: 'str' = 'train', truth_col: 'Optional[str]' = None, pred_col: 'Optional[str]' = None, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450, width: 'Optional[int]' = None) -> 'go.Figure'
       Boxplot of absolute residuals, one box per model. Parity with the auditor package's ''plot_residual_boxplot''. Parameters ---------- models : dict, list, fit, or WorkflowSetResults ''{name: fit_or_frame}'', a list of...
   plot_residual_density(models, split: 'str' = 'train', truth_col: 'Optional[str]' = None, pred_col: 'Optional[str]' = None, n_points: 'int' = 200, title: 'Optional[str]' = None, theme: 'str' = 'emerald_dark', height: 'int' = 450, width: 'Optional[int]' = None) -> 'go.Figure'
       Overlaid Gaussian-KDE residual densities, one curve per model. Parity with the auditor package's ''plot_residual_density''. Inputs are as in :func:'plot_residual_boxplot'. Parameters ---------- models, split, truth_co...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_visualize.chart_fact_sheet

.. autofunction:: py_visualize.plot_quantile_scatter

.. autofunction:: py_visualize.plot_panel_eda

.. autofunction:: py_visualize.plot_panel_acf

.. autofunction:: py_visualize.plot_series_with_events

.. autofunction:: py_visualize.plot_lag_coverage

.. autofunction:: py_visualize.plot_cv_splits

.. autofunction:: py_visualize.create_dashboard

.. autofunction:: py_visualize.run_dashboard

.. autofunction:: py_visualize.plot_rec

.. autofunction:: py_visualize.plot_rroc

.. autofunction:: py_visualize.plot_halfnormal

.. autofunction:: py_visualize.plot_pr

.. autofunction:: py_visualize.plot_gain

.. autofunction:: py_visualize.plot_lift

.. autofunction:: py_visualize.plot_ecdf_residuals

.. autofunction:: py_visualize.plot_influence

.. autofunction:: py_visualize.plot_prediction

.. autofunction:: py_visualize.plot_residual_lag1

.. autofunction:: py_visualize.plot_residual_boxplot

.. autofunction:: py_visualize.plot_residual_density

..
   api-autodoc-missing:end
