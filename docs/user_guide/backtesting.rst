Vintage Data Backtesting
========================

py-tidymodels provides specialized tools for point-in-time cross-validation and vintage data analysis, essential for evaluating models on data as it existed at specific historical points.

Overview
--------

The py-backtest package provides:

* VintageCV for point-in-time cross-validation
* Data revision tracking and drift analysis
* WorkflowSet integration via ``fit_backtests()``
* 11 visualization functions for backtest analysis
* Support for as-of-date analysis

Why Vintage Backtesting?
------------------------

Traditional cross-validation uses the final revised data, but in practice:

* Economic data gets revised over time
* Reports may be restated
* Data available at prediction time differs from final values

Vintage backtesting evaluates models on data *as it existed* at each historical point.

Quick Start
-----------

.. code-block:: python

   from py_backtest import VintageCV, vintage_split
   from py_workflows import workflow
   from py_parsnip import linear_reg

   # Create vintage CV splits
   vcv = VintageCV(
       vintage_dates=['2023-01', '2023-02', '2023-03'],
       forecast_horizon=3
   )

   # Create workflow
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())

   # Fit across vintages
   results = vcv.fit(wf, vintage_data)

   # Analyze results
   print(results.summary())

VintageCV
---------

Create point-in-time cross-validation folds:

.. code-block:: python

   from py_backtest import VintageCV

   # Basic vintage CV
   vcv = VintageCV(
       vintage_dates=['2023-01', '2023-02', '2023-03', '2023-04'],
       forecast_horizon=3
   )

   # With custom training window
   vcv = VintageCV(
       vintage_dates=['2023-01', '2023-02', '2023-03'],
       forecast_horizon=3,
       min_train_size=12,  # Minimum training observations
       expanding=True       # Expanding window (vs rolling)
   )

   # Generate splits
   splits = vcv.split(data)

Future predictors policy
~~~~~~~~~~~~~~~~~~~~~~~~

A test date often has no predictor revision published by the vintage date.
``future_predictors`` decides what ``testing()`` does with those rows:

* ``"unavailable"`` (default): strict point-in-time. Those predictor values
  are set to NaN, so models must use lagged or vintage-available features.
* ``"first_release"``: use the date's first release. That value is usually
  published after the forecast date, so it treats the predictors as known in
  advance (planned or scenario inputs).
* ``"persistence"``: each blanked predictor takes its last non-null value in
  the fold's training frame (per ``group_col`` group when set). Requires
  ``outcome_col``.
* a callable ``fill(train_frame, test_keys)``: returns a frame with exactly
  the blanked keys and any subset of the blanked columns. Requires
  ``outcome_col``.

Any other value raises ``ValueError`` (accepted values:
``py_backtest.vintage_split.FUTURE_PREDICTOR_POLICIES``).

The default flipped from ``"first_release"`` to ``"unavailable"`` (planned
1.2.0 migration; the package version is not bumped for this change). Pass
``future_predictors="first_release"`` to keep the previous fallback. When that
fallback fills test keys with values published after ``vintage_date``, a
``FutureWarning`` is emitted, once per ``VintageCV``. A standalone
``VintageSplit`` warns on every ``testing()`` call.

A panel (more than one row for the same observation date and as-of vintage)
without ``group_col`` raises ``ValueError``. Pass ``group_col=`` so each series
keeps its own row. A single series with several revisions of one date does
not raise.

.. code-block:: python

   vcv = VintageCV(
       data=vintage_data,
       as_of_col='as_of_date',
       date_column='date',
       initial='2 years',
       assess='3 months',
       future_predictors='unavailable',
   )

Known-in-advance columns
^^^^^^^^^^^^^^^^^^^^^^^^

Calendar and other deterministic columns (``month``, ``day_of_week``, holiday
flags) and scheduled inputs are known at forecast time. Without an exemption,
``"unavailable"`` sets them to NaN and ``"persistence"`` copies the
training-end value onto every test row (so every test row gets the last
training month). ``known_in_advance=[...]`` (on ``VintageCV``, ``vintage_cv``
and ``VintageSplit``) lists columns that
are exempt from blanking and filling. On unpublished test keys those columns
keep the key's earliest-release value, which is its real recorded value. A
fill callable never receives these columns and must not return them.

Nothing is exempted automatically: there is no dtype guessing, and the
default ``None`` leaves strict point-in-time unchanged. Listing the date,
as-of, outcome or ``group_col`` column, or a column that is not in the data,
raises ``ValueError``. ``VintageCV`` passes the list to every fold.

.. code-block:: python

   cv = VintageCV(
       data, as_of_col='as_of_date', date_column='date',
       initial='365 days', assess='30 days',
       outcome_col='y',
       future_predictors='persistence',
       known_in_advance=['month', 'day_of_week'],
   )

Vintage Splits
--------------

Create individual vintage splits:

.. code-block:: python

   from py_backtest import vintage_split

   # Create single vintage split
   split = vintage_split(
       data,
       vintage_date='2023-03-01',
       date_column='date',
       forecast_horizon=3
   )

   # Access training and test data
   train = split.training()
   test = split.testing()

   # Data as of the vintage date
   print(f"Training data as of: {split.vintage_date}")

WorkflowSet Integration
-----------------------

Compare multiple models across vintages:

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Create workflow set
   wf_set = WorkflowSet.from_cross(
       preproc=['y ~ x1 + x2'],
       models=[linear_reg(), rand_forest(), boost_tree()]
   )

   # Fit backtests across all workflows
   results = wf_set.fit_backtests(
       vintage_data,
       vintage_dates=['2023-01', '2023-02', '2023-03'],
       forecast_horizon=3
   )

   # Rank by backtest performance
   rankings = results.rank_results('rmse')

``rank_results(metric, by_vintage=False)`` returns one row per workflow with
``mean_<metric>``, ``std_<metric>`` and ``n_vintages``, computed across the
per-vintage metric values. ``by_vintage=True`` ranks separately per vintage.

Comparing two models
~~~~~~~~~~~~~~~~~~~~

``BacktestResults.diebold_mariano_test(model_a, model_b, h=None,
loss="squared", alternative="two-sided", alpha=0.05, hln=True, by=None)``
runs a Diebold-Mariano test on per-prediction loss differentials. Predictions
are paired on ``vintage_date`` and ``date`` (plus any ``by`` columns). The
variance is Newey-West with ``h - 1`` lags, and ``hln=True`` applies the
Harvey-Leybourne-Newbold small-sample correction with a t(T-1) reference.
``h=None`` uses the largest number of predictions any one vintage made.

.. code-block:: python

   dm = results.diebold_mariano_test('prep_1_linear_reg_1', 'prep_1_rand_forest_1')
   print(dm['statistic'], dm['p_value'], dm['winner'])

``test_model_significance`` is a different, coarser test: a fold-level paired
t-test on per-vintage metric values, with no per-prediction losses and no
Newey-West or HLN correction.

Data Revision Analysis
----------------------

Track how data revisions affect model performance using ``BacktestResults.analyze_vintage_drift()``:

.. code-block:: python

   from py_backtest import VintageCV, BacktestResults
   from py_yardstick import metric_set, rmse

   # Run backtests and get results
   vcv = VintageCV(
       data=vintage_data,
       as_of_col='as_of_date',
       date_column='date',
       initial='2 years',
       assess='3 months'
   )
   results = wf_set.fit_backtests(vcv, metrics=metric_set(rmse))

   # Analyze vintage drift across backtest periods
   drift_summary = results.analyze_vintage_drift('rmse')
   print(drift_summary)

Drift Detection
---------------

Detect concept drift across vintages using ``analyze_vintage_drift()``:

.. code-block:: python

   from py_backtest import BacktestResults

   # Analyze drift in RMSE across vintage dates
   drift_summary = results.analyze_vintage_drift('rmse')
   print(drift_summary)

``drift_pct`` is ``+/-inf`` when the first vintage's value is 0 and a later
one is not, and NaN when either value is missing.

Visualizations
--------------

py-backtest provides 11 individual plot functions. Import them directly from ``py_backtest``.

Accuracy Over Time
~~~~~~~~~~~~~~~~~~

Track model performance across vintages:

.. code-block:: python

   from py_backtest import plot_accuracy_over_time

   fig = plot_accuracy_over_time(results)
   fig.show()

Horizon Comparison
~~~~~~~~~~~~~~~~~~

Compare accuracy at different forecast horizons:

.. code-block:: python

   from py_backtest import plot_horizon_comparison

   fig = plot_horizon_comparison(results)
   fig.show()

Horizon labels come from ``collect_predictions_by_horizon()`` and
``compute_horizon_metrics()``. A prediction in the same calendar month as its
vintage (a nowcast, M+0) is labelled by ``zero_based``:

* ``zero_based=True``: ``"0M ahead"`` (recommended).
* ``zero_based=False``: legacy labelling, clamped to ``"1M ahead"``.
* ``zero_based=None`` (default): legacy labelling plus a ``FutureWarning``
  when a same-month prediction is relabelled. The default is planned to become
  ``True`` in a future minor release.

``plot_horizon_error_timeline`` and ``plot_horizon_model_comparison`` pass
``zero_based=False`` explicitly, so they keep the legacy labels and do not
warn.

Vintage Drift
~~~~~~~~~~~~~

Visualize how predictions change as data gets revised:

.. code-block:: python

   from py_backtest import plot_vintage_drift

   fig = plot_vintage_drift(results)
   fig.show()

Revision Impact
~~~~~~~~~~~~~~~

Show impact of data revisions on model accuracy:

.. code-block:: python

   from py_backtest import plot_revision_impact

   fig = plot_revision_impact(results)
   fig.show()

Best Practices
--------------

1. **Use multiple vintages**: At least 4-6 vintages for reliable analysis
2. **Match production timing**: Vintage dates should match when models would run in production
3. **Consider revision patterns**: Some data revises more than others
4. **Test across economic cycles**: Include different market conditions
5. **Document data sources**: Track which vintage of data was used for each model

See Also
--------

* :doc:`../api/backtest` - Complete API reference
* :doc:`../examples/backtesting` - Detailed examples
