Resampling Guide
================

Cross-Validation and Train/Test Splits for reliable model evaluation.

Overview
--------

**Resampling** is the process of creating multiple training/testing splits to evaluate model performance more reliably than a single train/test split.

Key Resampling Methods
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Method
     - Use Case
     - Function
   * - Train/Test Split
     - Single evaluation
     - ``initial_split()``, ``initial_time_split()``
   * - K-Fold CV
     - General ML
     - ``vfold_cv()``
   * - Time Series CV
     - Forecasting
     - ``time_series_cv()``
   * - Nested CV
     - Grouped forecasting
     - ``time_series_nested_cv()``
   * - Global CV
     - Global models
     - ``time_series_global_cv()``
   * - Repeated CV
     - Reduce variance
     - ``vfold_cv(repeats=3)``

Why Resampling Matters
----------------------

Problem: Single Split Can Be Misleading
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.model_selection import train_test_split

   # Single split
   train, test = train_test_split(data, test_size=0.2, random_state=42)

   # Model achieves 95% accuracy
   # But is it truly 95% or just lucky split?

**Issues with single split:**

- High variance in performance estimates
- May select easy/hard test samples by chance
- Can't assess model stability
- Overfitting to test set if you tune based on it

Solution: Multiple Splits via Cross-Validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import vfold_cv
   from py_tune import fit_resamples
   from py_yardstick import metric_set, rmse, mae

   # 5-fold cross-validation
   folds = vfold_cv(data, v=5)

   # Evaluate across all folds
   results = fit_resamples(workflow, resamples=folds, metrics=metric_set(rmse, mae))

   # Aggregate metrics (mean and std across folds)
   metrics = results.collect_metrics()
   print(metrics)

Train/Test Splits
-----------------

Basic Train/Test Split
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import initial_split

   # 80/20 split
   split = initial_split(data, prop=0.8)

   # Extract training and testing sets
   train = split.training()
   test = split.testing()

   print(f"Train size: {len(train)}, Test size: {len(test)}")

Stratified Split (Classification)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For classification, stratify by outcome to maintain class proportions:

.. code-block:: python

   split = initial_split(data, prop=0.75, strata='species')

   train = split.training()
   test = split.testing()

   # Both train and test have same class proportions
   print(train['species'].value_counts(normalize=True))
   print(test['species'].value_counts(normalize=True))

Time-Based Split
~~~~~~~~~~~~~~~~

For time series, use chronological splits:

.. code-block:: python

   from py_rsample import initial_time_split

   # Split at specific time point
   split = initial_time_split(data, prop=0.8)

   train = split.training()  # Earlier 80%
   test = split.testing()    # Later 20%

.. warning::

   Always use chronological splits for time series (never random)!

Standard Cross-Validation
-------------------------

V-Fold Cross-Validation
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import vfold_cv

   # 10-fold CV
   folds = vfold_cv(data, v=10)

   # 5-fold CV (common default)
   folds = vfold_cv(data, v=5)

**Typical values:**

- **v=5:** Faster, higher bias
- **v=10:** Good balance (most common)
- **v=20:** Lower bias, slower

Stratified V-Fold CV
~~~~~~~~~~~~~~~~~~~~

For classification with imbalanced classes:

.. code-block:: python

   folds = vfold_cv(data, v=10, strata='outcome')

   # Ensures each fold has similar class proportions

Repeated V-Fold CV
~~~~~~~~~~~~~~~~~~

Reduce variance by repeating CV multiple times:

.. code-block:: python

   # 5-fold CV repeated 3 times = 15 total fits
   folds = vfold_cv(data, v=5, repeats=3)

   results = fit_resamples(workflow, resamples=folds, metrics=metrics)

   # Metrics averaged across 15 evaluations
   metrics = results.collect_metrics()

Time Series Cross-Validation
----------------------------

Why Time Series CV is Different
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Standard CV (WRONG for time series):**

.. code-block:: text

   Fold 1: [Test][Train][Train][Train][Train]
            ^^^^^ Uses future data to predict past!

**Time Series CV (CORRECT):**

.. code-block:: text

   Fold 1: [Train      ][Test]
   Fold 2: [Train           ][Test]
   Fold 3: [Train                ][Test]
            Always predict future from past!

Rolling Window CV
~~~~~~~~~~~~~~~~~

Each fold uses fixed-size training window:

.. code-block:: python

   from py_rsample import time_series_cv

   folds = time_series_cv(
       data,
       date_column='date',
       initial='2 years',      # First training window: 2 years
       assess='3 months',      # Test window size: 3 months
       skip='1 month',         # Skip 1 month between folds
       cumulative=False        # Rolling window (not expanding)
   )

Expanding Window CV
~~~~~~~~~~~~~~~~~~~

Training window grows with each fold:

.. code-block:: python

   folds = time_series_cv(
       data,
       date_column='date',
       initial='2 years',
       assess='3 months',
       skip='1 month',
       cumulative=True         # Expanding window
   )

**When to use:**

- **Rolling:** Recent data most relevant (concept drift)
- **Expanding:** More training data improves model

Group-Aware Cross-Validation
----------------------------

For panel/grouped time series (e.g., sales across multiple stores):

Nested CV (Per-Group Models)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each group gets independent CV splits:

.. code-block:: python

   from py_rsample import time_series_nested_cv

   # Create per-group CV folds
   cv_folds = time_series_nested_cv(
       train_data,
       group_col='store_id',
       date_column='date',
       initial='18 months',
       assess='3 months',
       skip='2 months',
       cumulative=False
   )

   # Returns dict: {'Store_A': cv_A, 'Store_B': cv_B, ...}

Global CV (Global Models)
~~~~~~~~~~~~~~~~~~~~~~~~~

All groups share same CV splits:

.. code-block:: python

   from py_rsample import time_series_global_cv

   # Create global CV folds (same for all groups)
   cv_folds = time_series_global_cv(
       train_data,
       group_col='store_id',
       date_column='date',
       initial='18 months',
       assess='3 months',
       skip='2 months',
       cumulative=False
   )

Choosing the Right Strategy
---------------------------

Decision Tree
~~~~~~~~~~~~~

.. code-block:: text

   Is your data time series?
   |-- YES
   |   |-- Multiple groups (stores, regions)?
   |   |   |-- YES --> Per-group models?
   |   |   |   |-- YES --> time_series_nested_cv()
   |   |   |   +-- NO (global model) --> time_series_global_cv()
   |   |   +-- NO (single entity) --> time_series_cv()
   |   +-- Need simple split? --> initial_time_split()
   |
   +-- NO (general ML)
       |-- Classification with imbalanced classes?
       |   |-- YES --> vfold_cv(strata='outcome')
       |   +-- NO --> vfold_cv()
       |-- Small dataset (need low variance)?
       |   +-- YES --> vfold_cv(repeats=3)
       +-- Need simple split? --> initial_split()

Best Practices
--------------

1. Never Use Random Splits for Time Series
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # WRONG
   split = initial_split(time_series_data, prop=0.8)  # Random!

   # CORRECT
   split = initial_time_split(time_series_data, prop=0.8)  # Chronological

2. Use Enough Folds
~~~~~~~~~~~~~~~~~~~

**Rule of thumb:** v=10 for most datasets, v=5 for very large datasets.

3. Match Assessment Period to Forecast Horizon
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # If you need 3-month forecasts:
   folds = time_series_cv(
       data,
       date_column='date',
       initial='2 years',
       assess='3 months',  # Match your forecast horizon!
       skip='1 month'
   )

4. Don't Overfit to CV Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # 1. Use CV to select best hyperparameters
   best_params = tune_results.select_best('rmse')

   # 2. Fit on full training data
   final_wf = finalize_workflow(wf, best_params)
   final_fit = final_wf.fit(train)

   # 3. Evaluate on held-out test set (never used in CV!)
   evaluated = final_fit.evaluate(test)

Common Pitfalls
---------------

Pitfall 1: Using Standard CV for Time Series
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # WRONG - Random splits for time series
   folds = vfold_cv(time_series_data, v=5)
   # Uses future to predict past!

   # CORRECT
   folds = time_series_cv(time_series_data, date_column='date',
                          initial='2 years', assess='3 months')

Pitfall 2: Ignoring Data Leakage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # WRONG - Normalize before CV
   data_normalized = (data - data.mean()) / data.std()  # Uses ALL data!
   folds = vfold_cv(data_normalized, v=5)
   # Test folds contaminated by training statistics

   # CORRECT - Normalize INSIDE CV (via recipe)
   rec = recipe().step_normalize()
   wf = workflow().add_recipe(rec).add_model(linear_reg())

   folds = vfold_cv(data, v=5)
   results = fit_resamples(wf, folds, metrics)
   # Each fold normalizes independently

Pitfall 3: Reporting CV Performance as Final
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # WRONG
   cv_results = fit_resamples(wf, folds, metrics)
   print(f"Final RMSE: {cv_results.collect_metrics().iloc[0]['mean']}")

   # CORRECT
   # CV for model selection
   cv_results = fit_resamples(wf, folds, metrics)

   # Fit on full train
   final_fit = wf.fit(train)

   # Evaluate on test
   evaluated = final_fit.evaluate(test)
   _, _, stats = evaluated.extract_outputs()
   print(f"Final RMSE: {stats[stats['split']=='test']['rmse'].values[0]}")

Code References
---------------

- Train/test splits: ``py_rsample/initial_split.py``
- Time series CV: ``py_rsample/time_series_cv.py``
- V-fold CV: ``py_rsample/vfold_cv.py``
- Split classes: ``py_rsample/split.py``
- Group-aware CV: ``time_series_nested_cv()``, ``time_series_global_cv()``

See Also
--------

- :doc:`quickstart` - Basic CV examples
- :doc:`tuning` - Using CV for hyperparameter tuning
- :doc:`workflows` - Workflow pipelines
- :doc:`time_series` - Time series forecasting strategies
