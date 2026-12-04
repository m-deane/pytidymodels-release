py-backtest: Vintage Data Backtesting
=====================================

Point-in-time cross-validation for as-of-date analysis.

Overview
--------

The py-backtest package provides vintage data backtesting capabilities:

* VintageCV for vintage-aware cross-validation
* VintageSplit/VintageRSplit for vintage-aware train/test splits
* BacktestResults and BacktestResultsGrouped for results analysis
* Data revision tracking and drift analysis
* WorkflowSet integration via ``fit_backtests()``
* Utility functions: ``select_vintage()``, ``create_vintage_data()``, ``validate_vintage_data()``, ``get_latest_vintage_data()``, ``audit_point_in_time()``
* ``BacktestResults.compute_horizon_metrics(metrics_list=None, zero_based=None, by_vintage=False)``. ``by_vintage=True`` adds ``vintage_date`` and scores a vintage that has one prediction. The default pools vintages and skips a horizon with fewer than 2 predictions.
* 11 visualization functions for comprehensive backtest analysis

Vintage CV
----------

.. automodule:: py_backtest.vintage_cv
   :members:
   :undoc-members:
   :show-inheritance:

Vintage Split
-------------

.. automodule:: py_backtest.vintage_split
   :members:
   :undoc-members:
   :show-inheritance:

Backtest Results
----------------

.. automodule:: py_backtest.backtest_results
   :members:
   :undoc-members:
   :show-inheritance:

Grouped Backtest Results
-------------------------

.. automodule:: py_backtest.backtest_results_grouped
   :members:
   :undoc-members:
   :show-inheritance:

Utility Functions
-----------------

.. automodule:: py_backtest.vintage_utils
   :members:
   :undoc-members:
   :show-inheritance:

Visualizations
--------------

The package provides 11 visualization functions for comprehensive backtest analysis:

.. autofunction:: py_backtest.plot_accuracy_over_time
.. autofunction:: py_backtest.plot_horizon_comparison
.. autofunction:: py_backtest.plot_horizon_error_timeline
.. autofunction:: py_backtest.plot_horizon_model_comparison
.. autofunction:: py_backtest.plot_vintage_drift
.. autofunction:: py_backtest.plot_revision_impact
.. autofunction:: py_backtest.plot_residual_diagnostics
.. autofunction:: py_backtest.plot_forecast_vs_actual
.. autofunction:: py_backtest.plot_model_comparison_matrix
.. autofunction:: py_backtest.plot_confidence_intervals
.. autofunction:: py_backtest.plot_vintage_cv_folds

Usage Examples
--------------

Basic Backtesting
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_backtest import VintageCV, BacktestResults
   from py_backtest import (
       plot_accuracy_over_time,
       plot_horizon_comparison,
       plot_vintage_drift,
       plot_revision_impact,
       plot_forecast_vs_actual,
       plot_residual_diagnostics,
   )

   # Create vintage CV with period-based splits
   vintage_cv = VintageCV(
       data=vintage_data,
       as_of_col='as_of_date',
       date_column='date',
       initial='2 years',
       assess='3 months'
   )

   # Fit workflow on each vintage
   backtest_results = wf_set.fit_backtests(vintage_cv, metrics=metric_set(rmse, mae))

   # Visualize accuracy over time
   fig = plot_accuracy_over_time(backtest_results, metric='rmse')
   fig.show()

   # Compare forecast horizons
   fig = plot_horizon_comparison(backtest_results, metric='rmse')
   fig.show()

   # Vintage drift analysis
   fig = plot_vintage_drift(backtest_results, metric='rmse')
   fig.show()

   # Forecast vs actual overlay
   fig = plot_forecast_vs_actual(backtest_results)
   fig.show()

   # Residual diagnostics across vintages
   fig = plot_residual_diagnostics(backtest_results)
   fig.show()

Creating Synthetic Vintage Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_backtest import create_vintage_data, validate_vintage_data

   # Create synthetic vintage data with simulated revisions
   vintage_df = create_vintage_data(
       final_data=df,
       date_column='date',
       n_revisions=3,
       revision_std=0.05
   )

   # Validate the vintage dataset structure
   validate_vintage_data(vintage_df, as_of_col='as_of_date', date_column='date')

Grouped Backtesting
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_backtest import BacktestResultsGrouped

   # Backtest with group-aware analysis
   grouped_results = wf_set.fit_backtests(
       vintage_cv,
       metrics=metric_set(rmse, mae),
       group_col='region'
   )

   # Compare performance across groups
   group_comparison = grouped_results.compare_groups('rmse')

   # Identify problem groups (worst performers)
   problems = grouped_results.identify_problem_groups('rmse', threshold_percentile=75)

   # Analyze consistency across groups
   stability = grouped_results.analyze_group_stability('rmse')

   # Get results for a specific group
   usa_results = grouped_results.get_group_results('USA')

Important Notes
---------------

**select_vintage() uses vintage_date parameter:**
The ``select_vintage()`` function uses ``vintage_date`` (not ``as_of``):

.. code-block:: python

   from py_backtest import select_vintage

   latest_vintage = select_vintage(
       vintage_df,
       vintage_date=vintage_df['as_of_date'].max(),
       as_of_col='as_of_date',
       date_column='date'
   )

**analyze_revision_magnitude() requires vintage_data:**
This method requires the full vintage DataFrame — it cannot infer it from the ``BacktestResults`` object alone:

.. code-block:: python

   revision_info = backtest_results.analyze_revision_magnitude(
       vintage_data=vintage_df,
       as_of_col='as_of_date',
       date_column='date',
       value_cols=['y']
   )

**VintageCV vs time_series_cv:**
Use ``VintageCV`` when your data has multiple versions of the same observation (data revisions) and you need to simulate the information available at each publication date.  Use the standard ``time_series_cv`` for datasets without revision history.

See Also
--------

* :doc:`../user_guide/backtesting` - User guide for vintage data backtesting
* `Chapter 29 Notebook <../../_md/29-backtest-vintage-cv.ipynb>`_ - Textbook chapter with worked example

Read next
---------

..
   api-read-next:start

``VintageCV`` and ``vintage_cv`` take ``date_column`` and ``group_col``. ``date_col`` and ``group_by`` still bind, and each emits a deprecation warning. Supplying both names for one setting raises ``TypeError``.

* :doc:`Backtesting <../user_guide/backtesting>`
* Textbook chapter ``28-vintage-backtesting`` (Vintage backtesting)
* Textbook chapter ``93-point-in-time-backtests`` (Point-in-time backtests)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   select_vintage(data: pandas.core.frame.DataFrame, as_of_col: str, date_column: Optional[str] = None, vintage_date: Optional[pandas._libs.tslibs.timestamps.Timestamp] = None, vintage_selection: str = 'latest', *, date_col: Optional[str] = None, group_col: Union[str, List[str], NoneType] = None, group_by: Union[str, List[str], NoneType] = None) -> pandas.core.frame.DataFrame
       Select appropriate vintage for given forecast date. Args: data: Full vintage dataset as_of_col: Vintage date column name date_column: Observation date column name. Canonical kwarg. vintage_date: Forecast date (point i...
   create_vintage_data(final_data: pandas.core.frame.DataFrame, date_column: Optional[str] = None, n_revisions: int = 3, revision_std: float = 0.05, revision_lag: Union[str, pandas._libs.tslibs.timedeltas.Timedelta] = '1 month', as_of_col: str = 'as_of_date', seed: Optional[int] = None, *, date_col: Optional[str] = None, noise_cols: Union[str, List[str], NoneType] = None) -> pandas.core.frame.DataFrame
       Generate synthetic vintage data from final/revised data. Creates multiple vintages per observation by adding measurement noise that decreases over time (earlier vintages are noisier). Args: final_data: DataFrame with...
   validate_vintage_data(data: pandas.core.frame.DataFrame, as_of_col: str, date_column: Optional[str] = None, *, date_col: Optional[str] = None) -> None
       Validate vintage dataset has required columns and correct structure. Args: data: DataFrame with vintage data as_of_col: Name of vintage date column (as_of_date) date_column: Name of observation date column (date). Can...
   get_latest_vintage_data(data: pandas.core.frame.DataFrame, as_of_col: str = 'as_of_date', date_column: Optional[str] = None, *, date_col: Optional[str] = None, group_col: Union[str, List[str], NoneType] = None, group_by: Union[str, List[str], NoneType] = None) -> pandas.core.frame.DataFrame
       Get all observations with their most recent vintage for production use. This is a convenience wrapper around select_vintage() that handles the common use case of getting the latest available data for each observation...
   final_revision_metrics(vintage_data: pandas.core.frame.DataFrame, *, actual_col: str, pred_col: str, as_of_col: str = 'as_of_date', date_column: str = 'date', group_col: Union[str, List[str], NoneType] = None, group_by: Union[str, List[str], NoneType] = None) -> pandas.core.frame.DataFrame
       Score predictions against the last revision of each observation date. Uses :func:'get_latest_vintage_data' so panel series are not collapsed when ''group_col'' is set (''group_by'' is a deprecated alias). Returns one...
   VintageSplit(data: pandas.core.frame.DataFrame, in_id: numpy.ndarray, out_id: numpy.ndarray, id: str, vintage_date: pandas._libs.tslibs.timestamps.Timestamp, training_start: pandas._libs.tslibs.timestamps.Timestamp, training_end: pandas._libs.tslibs.timestamps.Timestamp, test_start: pandas._libs.tslibs.timestamps.Timestamp, test_end: pandas._libs.tslibs.timestamps.Timestamp, as_of_col: str, date_col: str, vintage_selection: str, outcome_col: str = None, group_by: Union[str, List[str], NoneType] = None, future_predictors: Union[str, Callable] = 'unavailable', known_in_advance: Union[str, List[str], NoneType] = None, _warn_state: Optional[dict] = None) -> None
       Vintage-aware split containing train/test indices with vintage metadata. Extends Split to add vintage-specific attributes and methods for point-in-time backtesting. Attributes: data: Original vintage DataFrame in_id:...
   VintageRSplit(split: py_backtest.vintage_split.VintageSplit)
       Vintage-aware RSplit for extracting training/testing data with correct vintages. Extends RSplit to handle vintage selection when accessing training/testing data. Training data uses the vintage available at vintage_dat...
   VintageCV(data: pandas.core.frame.DataFrame, as_of_col: str, date_column: Optional[str] = None, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, vintage_selection: str = 'latest', slice_limit: int = None, expanding: bool = False, outcome_col: Optional[str] = None, group_col: Union[str, List[str], NoneType] = None, *, date_col: Optional[str] = None, group_by: Union[str, List[str], NoneType] = None, future_predictors: Union[str, Callable] = 'unavailable', known_in_advance: Union[str, List[str], NoneType] = None, step: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta, NoneType] = None)
       Vintage cross-validation with point-in-time data. Creates multiple chronological train/test splits for backtesting with data vintages. Each fold uses only data available at that point in time, simulating production fo...
   vintage_cv(data: pandas.core.frame.DataFrame, as_of_col: str, date_column: Optional[str] = None, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, vintage_selection: str = 'latest', slice_limit: int = None, expanding: bool = False, outcome_col: Optional[str] = None, group_col: Union[str, List[str], NoneType] = None, future_predictors: Union[str, Callable] = 'unavailable', known_in_advance: Union[str, List[str], NoneType] = None, *, date_col: Optional[str] = None, group_by: Union[str, List[str], NoneType] = None, step: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta, NoneType] = None) -> py_backtest.vintage_cv.VintageCV
       Create vintage cross-validation splits for backtesting. Convenience function that creates VintageCV object with vintage-aware train/test splits for point-in-time backtesting. Args: data: DataFrame with vintage data as...
   BacktestResults(results: dict, errors: Optional[Dict[str, str]] = None, date_column: Optional[str] = None, *, date_col: Optional[str] = None, workflows: Optional[Dict[str, Any]] = None, resamples: Optional[Any] = None)
       Results from backtesting workflows with data vintages. Similar to WorkflowSetResults but with vintage-specific analysis methods for evaluating forecast accuracy with point-in-time data. Attributes: results: Dictionary...
   BacktestResultsGrouped(results: Dict[str, Dict], group_col: str, groups: List[str], errors: Optional[Dict[Tuple[str, Any], str]] = None, date_column: Optional[str] = None, *, date_col: Optional[str] = None)
       Results from backtesting workflows across multiple groups. Extends BacktestResults with group-aware analysis methods for panel/hierarchical time series forecasting. Attributes: results: Dictionary mapping (workflow_id...
   plot_accuracy_over_time(backtest_results, metric: str = 'rmse', by_workflow: bool = True, workflows: Optional[List[str]] = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot metric performance over time/vintages (interactive Plotly). Shows how model accuracy evolves across different backtest vintages, helping identify temporal stability and regime changes. Args: backtest_results: Bac...
   plot_horizon_comparison(backtest_results, metric: str = 'rmse', workflows: Optional[List[str]] = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot forecast horizon degradation (interactive Plotly). Shows how model accuracy changes with different forecast horizons, helping understand short-term vs long-term forecast quality. Args: backtest_results: BacktestR...
   plot_horizon_error_timeline(backtest_results, metric: str = 'rmse', workflow: str = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot error metric over time for each forecast horizon. Shows how forecast accuracy at each horizon changes across vintages, helping identify whether certain horizons degrade over time. Computes per-vintage, per-horizo...
   plot_horizon_model_comparison(backtest_results, metric: str = 'rmse', workflows: list = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', plot_type: str = 'bar', **kwargs) -> 'go.Figure'
       Compare models across forecast horizons. Shows model performance at each horizon using bar charts or box plots, enabling comparison of which models degrade more at longer horizons. For bar mode, shows the aggregated m...
   plot_vintage_drift(backtest_results, metric: str = 'rmse', workflows: Optional[List[str]] = None, show: bool = False, height: int = 600, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot vintage drift analysis (interactive Plotly). Shows how model accuracy changes over vintages relative to the first vintage, helping identify model degradation and regime changes. Args: backtest_results: BacktestRe...
   plot_revision_impact(backtest_results, metric: str = 'rmse', workflows: Optional[List[str]] = None, vintage_vs_final_data: Optional[pandas.core.frame.DataFrame] = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot data revision impact on predictions (interactive Plotly). Compares model performance using vintage (point-in-time) data vs final revised data, showing how much data revisions affect forecast accuracy. Args: backt...
   plot_residual_diagnostics(backtest_results, workflow: str, vintage_date: Optional[pandas._libs.tslibs.timestamps.Timestamp] = None, show: bool = False, height: int = 700, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot residual diagnostics (4-panel) for backtest results. Shows diagnostic plots to assess forecast quality: - Histogram of residuals - Q-Q plot (residuals vs theoretical normal) - ACF plot (autocorrelation of residua...
   plot_forecast_vs_actual(backtest_results, workflow: str, vintage_date: Optional[pandas._libs.tslibs.timestamps.Timestamp] = None, date_column: Optional[str] = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', *, date_col: Optional[str] = None, **kwargs) -> 'go.Figure'
       Plot forecast vs actual time series. Shows predicted values against actual outcomes over time. Args: backtest_results: BacktestResults object from fit_backtests() workflow: Workflow ID to plot vintage_date: Optional s...
   plot_model_comparison_matrix(backtest_results, metric: str = 'rmse', workflows: Optional[List[str]] = None, show: bool = False, height: int = 600, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot pairwise model comparison matrix. Shows scatter plot matrix comparing metrics between all pairs of models, helping identify which model performs better in each vintage. Args: backtest_results: BacktestResults obj...
   plot_confidence_intervals(backtest_results, metric: str = 'rmse', confidence: float = 0.95, workflows: Optional[List[str]] = None, show: bool = False, height: int = 500, theme: str = 'emerald_dark', **kwargs) -> 'go.Figure'
       Plot confidence intervals for workflow metrics. Shows mean metric with confidence intervals for each workflow, useful for understanding statistical uncertainty in comparisons. Args: backtest_results: BacktestResults o...
   plot_vintage_cv_folds(vintage_cv, target_col: str = 'target', max_folds: Optional[int] = None, height_per_fold: int = 150, train_color: str = '#2ecc71', test_color: str = '#e74c3c', vintage_line_color: str = '#f39c12', theme: str = 'emerald_dark', show: bool = False, **kwargs) -> 'go.Figure'
       Faceted time series plot of VintageCV folds (interactive Plotly). Each subplot shows one fold with training observations in one colour, test observations in another, and a vertical dashed line at the vintage (as-of) d...

..
   api-signature-catalog:end
