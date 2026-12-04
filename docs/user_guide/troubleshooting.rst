Troubleshooting Guide
=====================

Common issues and solutions for py-tidymodels.

Quick Diagnostics
-----------------

First Steps When Something Goes Wrong
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**1. Check Python and package versions:**

.. code-block:: bash

   python --version  # Should be 3.10+
   pip list | grep -E "(pandas|numpy|sklearn|statsmodels|prophet)"

**2. Verify installation:**

.. code-block:: python

   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_recipes import recipe

   print("py-tidymodels imports successfully")

**3. Run a simple test:**

.. code-block:: python

   import pandas as pd
   from py_parsnip import linear_reg

   data = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 4, 6]})
   spec = linear_reg()
   fit = spec.fit(data, 'y ~ x')
   print("Basic model fitting works")

**4. Check data types:**

.. code-block:: python

   print(data.dtypes)
   print(data.head())
   print(f"Shape: {data.shape}")
   print(f"Missing: {data.isna().sum()}")

Installation Issues
-------------------

ModuleNotFoundError: No module named 'py_parsnip'
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Package not installed or wrong Python environment.

**Solution:**

.. code-block:: bash

   # Activate virtual environment
   source py-tidymodels-env/bin/activate  # Linux/Mac

   # Install package
   pip install -e .

   # Verify
   python -c "from py_parsnip import linear_reg; print('Installed')"

numpy.dtype size changed (binary incompatibility)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** pmdarima compiled against numpy 1.x, but numpy 2.x installed.

**Solution:**

.. code-block:: bash

   # Option 1: Use statsmodels ARIMA instead
   spec = arima_reg().set_engine('statsmodels')

   # Option 2: Downgrade numpy (if auto_arima essential)
   pip install 'numpy<2.0'

Jupyter Not Finding Package After Install
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Jupyter using wrong kernel.

**Solution:**

.. code-block:: bash

   # Install kernel for virtual environment
   python -m ipykernel install --user --name=py-tidymodels-env

   # In Jupyter: Kernel -> Change Kernel -> py-tidymodels-env

Model Fitting Errors
--------------------

set_mode() missing required argument
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** sklearn models use ``.set_mode()`` method, not constructor parameter.

.. code-block:: python

   # WRONG
   spec = decision_tree(mode='regression')

   # CORRECT
   spec = decision_tree().set_mode('regression')

**Affected models:** decision_tree, nearest_neighbor, svm_rbf, svm_linear, mlp

FormulaError: model is missing required formula
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Missing tilde (~) in formula.

.. code-block:: python

   # WRONG
   fit = spec.fit(data, 'y')

   # CORRECT
   fit = spec.fit(data, 'y ~ x1 + x2')
   # OR
   fit = spec.fit(data, 'y ~ .')  # All predictors

KeyError: 'column_name'
~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Column doesn't exist in data.

.. code-block:: python

   # Check column names
   print(data.columns.tolist())

   # Fix typo or use correct name (case-sensitive!)
   fit = spec.fit(data, 'sales ~ Price')

LinAlgError: Singular matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Perfect multicollinearity (duplicate columns or linear combinations).

.. code-block:: python

   # Check for duplicates
   print(data[['x1', 'x2']].corr())

   # Option 1: Remove duplicate columns
   data = data.drop('x2', axis=1)

   # Option 2: Use regularization
   from py_parsnip import linear_reg
   spec = linear_reg(penalty=0.01, mixture=1.0)  # Lasso

Prediction Errors
-----------------

Required columns missing
~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Test data missing columns from training formula.

.. code-block:: python

   # Ensure test has all predictor columns
   train_cols = set(train.columns)
   test_cols = set(test.columns)
   missing = train_cols - test_cols
   print(f"Missing in test: {missing}")

Index mismatch when comparing predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Test data has different index than predictions.

.. code-block:: python

   # Use .values to compare underlying arrays
   rmse = np.sqrt(np.mean((test['y'].values - predictions['.pred'].values)**2))

Recipe and Preprocessing Issues
-------------------------------

Cannot perform 'xor' with dtype
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Old version before 2025-11-09 fix (column names had ``^``).

**Solution:** Update to latest version or use I() in formula:

.. code-block:: python

   'sales ~ price + I(price**2)'

ValueError: could not convert string to float
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Trying to normalize non-numeric columns.

.. code-block:: python

   # Only normalize numeric columns
   from py_recipes import all_numeric_predictors

   rec = recipe().step_normalize(all_numeric_predictors())

Formula Parsing Errors
----------------------

FormulaError: observation does not match expected levels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Test data has categorical level not in training.

.. code-block:: python

   # Option 1: Ensure test categories exist in train
   test = test[test['category'].isin(train['category'])]

   # Option 2: Use recipe with dummy encoding
   rec = recipe().step_dummy()
   wf = workflow().add_recipe(rec).add_model(spec)

Date column causing categorical error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Formulaic treats datetime as categorical.

.. code-block:: python

   # Option 1: Use time series models (bypass formulaic)
   from py_parsnip import prophet_reg
   spec = prophet_reg()
   fit = spec.fit(train, 'y ~ date + x1')  # Uses fit_raw()

   # Option 2: Remove date from formula
   fit = spec.fit(train, 'y ~ x1')

   # Option 3: Extract date features
   from py_recipes import recipe
   rec = (recipe()
       .step_date(['date'], features=['month', 'dow', 'year'])
       .step_rm(['date']))
   wf = workflow().add_recipe(rec).add_model(spec)

Time Series Specific Issues
---------------------------

DatetimeIndex has no frequency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Index frequency not inferred.

.. code-block:: python

   # Set frequency explicitly
   data.index = pd.DatetimeIndex(data.index, freq='D')  # Daily

Prophet model failed to fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Data issues (missing values, outliers, insufficient data).

.. code-block:: python

   # Check for issues
   print(data.isna().sum())
   print(data['y'].describe())

   # Clean data
   data = data.dropna()
   data = data[data['y'] > 0]  # Prophet requires positive values for multiplicative

   # Or use additive seasonality
   spec = prophet_reg(seasonality_mode='additive')

Cross-Validation Errors
-----------------------

Not enough data for time_series_cv()
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Dataset smaller than initial + assess.

.. code-block:: python

   # Check data size
   print(f"Date range: {data['date'].min()} to {data['date'].max()}")

   # Reduce periods
   folds = time_series_cv(data, initial='1 year', assess='3 months')

CV taking too long
~~~~~~~~~~~~~~~~~~

**Cause:** Too many folds x hyperparameter configs.

.. code-block:: python

   # Reduce folds
   folds = vfold_cv(data, v=5)  # Instead of v=10

   # Or reduce grid
   grid = grid_regular(params, levels=3)  # Instead of levels=5

   # Or use random search
   from py_tune import grid_random
   grid = grid_random(params, size=20)

Workflow Errors
---------------

Workflow missing model
~~~~~~~~~~~~~~~~~~~~~~

**Cause:** No model added to workflow.

.. code-block:: python

   wf = workflow().add_recipe(rec).add_model(linear_reg())
   fit = wf.fit(data)

Workflow missing preprocessor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** No recipe or formula added.

.. code-block:: python

   # Option 1: Add formula
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())

   # Option 2: Add recipe
   wf = workflow().add_recipe(recipe()).add_model(linear_reg())

Performance and Memory Issues
-----------------------------

Model fitting very slow
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Option 1: Sample data
   sampled = large_data.sample(frac=0.1)  # Use 10%
   fit = spec.fit(sampled, 'y ~ .')

   # Option 2: Use faster model
   from py_parsnip import linear_reg
   spec = linear_reg()  # Faster than random forest

   # Option 3: Reduce features
   rec = recipe().step_select_corr(threshold=0.9)

   # Option 4: Reduce tree model complexity
   spec = rand_forest(trees=50, min_n=20).set_mode('regression')

Notebook kernel dying
~~~~~~~~~~~~~~~~~~~~~

**Cause:** Out of memory.

.. code-block:: python

   # Reduce data size
   data = data.sample(frac=0.5)

   # Reduce model complexity
   spec = rand_forest(trees=50).set_mode('regression')

   # Clear variables
   del large_variable
   import gc
   gc.collect()

Common Error Messages
---------------------

ValueError: Input contains NaN
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Option 1: Remove rows
   data = data.dropna()

   # Option 2: Impute
   from py_recipes import recipe
   rec = recipe().step_impute_median()

   # Option 3: Check specific columns
   print(data.isna().sum())

ValueError: Input contains Inf
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Option 1: Remove rows
   data = data.replace([np.inf, -np.inf], np.nan).dropna()

   # Option 2: Use recipe (latest version)
   rec = recipe().step_naomit()  # Removes NaN and Inf

   # Option 3: Cap values
   data = data.clip(lower=-1e10, upper=1e10)

ValueError: Sample size too small
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Cause:** Not enough data for operation.

.. code-block:: python

   # Check data size
   print(len(data))

   # Need more data or simpler model
   # Minimum recommended: 30+ observations

Common Debugging Workflow
-------------------------

1. **Isolate the issue:**

   .. code-block:: python

      # Test with minimal example
      data = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 4, 6]})
      spec = linear_reg()
      fit = spec.fit(data, 'y ~ x')
      # Does this work?

2. **Check data:**

   .. code-block:: python

      print(data.dtypes)
      print(data.head())
      print(data.isna().sum())
      print(data.shape)

3. **Verify versions:**

   .. code-block:: bash

      pip list | grep -E "(pandas|numpy|sklearn)"

4. **Enable logging:**

   .. code-block:: python

      import logging
      logging.basicConfig(level=logging.DEBUG)

Most Common Issues Summary
--------------------------

- Forgetting ``.set_mode('regression')`` for sklearn models
- Missing ``~`` in formulas
- Index mismatches (use ``.values``)
- Old versions (update for latest fixes!)
- Using random splits for time series

See Also
--------

- :doc:`quickstart` - Basic patterns
- :doc:`recipes` - Recipe debugging
- :doc:`resampling` - CV troubleshooting
- :doc:`workflows` - Workflow patterns
