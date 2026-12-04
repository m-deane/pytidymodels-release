Recipe Guide
============

Recipes provide a powerful framework for feature engineering and data preprocessing in py-tidymodels. This guide covers the core concepts and common patterns.

py-tidymodels provides **139 preprocessing steps** across **58 step files**, covering imputation, normalization, encoding, feature engineering, filtering, supervised filtering, advanced feature selection, causal selection, ensemble selection, genetic algorithm selection, regime detection, time series, and financial indicators.

.. image:: ../_static/images/examples/recipe_pipeline.png
   :alt: Flow diagram showing a recipe pipeline with sequential preprocessing steps from raw data to processed output
   :width: 100%
   :align: center

What Are Recipes?
-----------------

Recipes are preprocessing specifications that:

* Define a sequence of preprocessing steps
* Learn parameters from training data (prep)
* Apply transformations consistently to new data (bake)
* Prevent data leakage by separating training and application
* Enable reusable preprocessing pipelines

The prep/bake Pattern
----------------------

Basic Workflow
~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # 1. Define recipe (specification)
   rec = (
       recipe()
       .step_normalize()
       .step_dummy(["category"])
   )

   # 2. Prep on training data (learn parameters)
   rec_prepped = rec.prep(train_data)

   # 3. Bake data (apply transformations)
   train_processed = rec_prepped.bake(train_data)
   test_processed = rec_prepped.bake(test_data)

Why Separate prep and bake?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**prep()** learns parameters from training data:
- Normalization: means and standard deviations
- Encoding: factor levels for categorical variables
- Imputation: median/mean values for filling missing data
- PCA: principal components and loadings

**bake()** applies learned parameters to any data:
- Uses training means/SDs for test data normalization
- Uses training factor levels for test data encoding
- Uses training medians for test data imputation
- Uses training PCA components for test data transformation

This prevents **data leakage** - test data never influences preprocessing parameters.

Recipe Steps by Category
-------------------------

Imputation Steps
~~~~~~~~~~~~~~~~

Fill missing values:

.. code-block:: python

   rec = (
       recipe()
       .step_impute_median(["numeric_col1", "numeric_col2"])
       .step_impute_mean(["other_numeric"])
       .step_impute_mode(["categorical_col"])
       .step_impute_knn(["complex_numeric"], neighbors=5)
   )

Normalization Steps
~~~~~~~~~~~~~~~~~~~

Scale numeric features:

.. code-block:: python

   rec = (
       recipe()
       .step_normalize()  # Z-score: (x - mean) / sd
       .step_range()      # Min-max: (x - min) / (max - min)
       .step_center()     # Center only: x - mean
       .step_scale()      # Scale only: x / sd
   )

Encoding Steps
~~~~~~~~~~~~~~

Transform categorical variables:

.. code-block:: python

   from py_recipes.selectors import all_nominal

   rec = (
       recipe()
       .step_dummy(all_nominal())         # One-hot encoding (contrasts="treatment")
       .step_dummy(["color"], contrasts="sum")  # R contr.sum, n-1 columns
       .step_target_encode(["category"])  # Target encoding
       .step_ordinal(["size"])            # Ordinal: small=1, medium=2, large=3
   )

Feature Engineering Steps
~~~~~~~~~~~~~~~~~~~~~~~~~~

Create new features:

.. code-block:: python

   rec = (
       recipe()
       .step_poly(["x1"], degree=3)                    # x1, x1^2, x1^3
       .step_interact([("x1", "x2")])                  # x1 * x2
       .step_ns(["age"], df=4)                         # Natural splines
       .step_log(["price", "income"])                  # Log transform
       .step_pca(["var1", "var2", "var3"], num_comp=2) # PCA
   )

Filtering Steps
~~~~~~~~~~~~~~~

Remove problematic features:

.. code-block:: python

   rec = (
       recipe()
       .step_corr(threshold=0.9)          # Remove highly correlated
       .step_nzv()                        # Remove zero variance
       .step_filter_missing(threshold=0.5) # Remove columns with >50% missing
   )

Feature Selection Steps
~~~~~~~~~~~~~~~~~~~~~~~

``step_select_auto`` blends training-only scores. ``score_corr``,
``score_variance``, and ``score_mutual_info`` each return a ``ScoreResult``
(``name``, ``direction``, ``scores``, ``fallback``). ``step_predictors_best``
and ``step_predictors_desirability`` (and the singular spellings) call
``step_select_auto`` and keep the same columns. Desirability defaults to all
three scores. None of them fit on assessment rows.

.. code-block:: python

   from py_recipes import score_corr

   scores = score_corr(train, ["x1", "x2"], "y")
   rec = recipe().step_predictors_desirability(top_n=2, outcome="y")

Advanced feature selection methods:

.. code-block:: python

   # Supervised selection (requires outcome)
   rec = (
       recipe()
       .step_select_shap(["x1", "x2", "x3"], top_n=10)        # SHAP importance
       .step_select_permutation(top_n=10)                     # Permutation importance
       .step_select_rf_importance(top_n=10)                   # RF importance
       .step_select_mutual_info(top_n=10)                     # Mutual information
   )

   # Causal selection (experimental)
   rec = (
       recipe()
       .step_select_pcmci(top_n=10)     # PCMCI causal discovery
       .step_select_varlingam(top_n=10) # VAR-LiNGAM causal selection
   )

   # Genetic algorithm selection (single-objective)
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           max_features=10,
           population_size=50,
           generations=100
       )
   )

   # Multi-objective NSGA-II selection
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           max_features=10,
           population_size=50,
           generations=100,
           multi_objective=True,
           objectives=['rmse', 'n_features']
       )
   )

   # Ensemble feature selection (voting across methods)
   rec = (
       recipe()
       .step_select_ensemble(
           methods=['shap', 'permutation', 'rf_importance'],
           top_n=10,
           strategy='voting'
       )
   )

Additional Encoding Steps
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Indicate missing values (create binary flags)
   rec = recipe().step_indicate_na(["price", "income"])

   # Integer/label encoding (for tree models)
   rec = recipe().step_integer(["color", "brand"])

   # Handle novel categories at test time
   rec = recipe().step_novel(["product_id"])

   # Quantile-based target encoding (robust to skewed outcomes)
   rec = recipe().step_quantile_encode(
       outcome='price',
       columns=['brand', 'city'],
       quantile=0.5,   # median encoding
       smoothing=5.0
   )

   # Weight of evidence encoding (binary classification)
   rec = recipe().step_woe(outcome='churn', columns=['segment'])

Additional Feature Engineering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Auto-select best normalizing transform per column
   rec = recipe().step_best_normalize(["price", "income"])

   # Row-wise aggregations across column groups
   rec = recipe().step_math_features(
       columns=['q1_sales', 'q2_sales', 'q3_sales'],
       functions=['sum', 'mean', 'range']
   )

   # Features relative to a reference column
   rec = recipe().step_relative_features(
       columns=['store_a', 'store_b'],
       reference='national_avg',
       functions=['ratio', 'pct_diff']
   )

   # Breakpoint dummy features
   rec = recipe().step_breakpoint_dummies(["gdp"], penalty=5.0)

   # Optimal supervised binning
   rec = recipe().step_optimal_bin(
       outcome='target',
       columns=['age', 'income'],
       monotonic_trend='auto'
   )

Additional Dimensionality Reduction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Supervised PCA (weight predictors by correlation to outcome)
   rec = recipe().step_scaled_pca(outcome='target', n_components=5)

   # Functional PCA (reduce many lag columns to latent factors)
   rec = (recipe()
          .step_lag(["sales"], lags=list(range(1, 25)))
          .step_fpca(
              columns=[f"sales_lag_{i}" for i in range(1, 25)],
              n_components=4
          ))

   # Supervised dimension reduction (SIR)
   rec = recipe().step_sir(outcome='target', n_directions=3)

   # Variational Mode Decomposition (multi-scale signal decomposition)
   rec = recipe().step_vmd(["price"], n_modes=4)

Advanced Feature Selection
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Short names (verified correct API):
   rec = recipe().step_vif(threshold=10.0, outcome='target')
   rec = recipe().step_pvalue(outcome='target', threshold=0.05)
   rec = recipe().step_vip(outcome='target', threshold=1.0)
   rec = recipe().step_boruta(outcome='target', max_iter=100)
   rec = recipe().step_rfe(outcome='target', n_features=10)
   rec = recipe().step_mrmr(outcome='target', n_features=10)

   # SHAP-based RFE with cross-validation (requires probatus)
   rec = recipe().step_select_shaprfecv(
       outcome='target',
       n_features_to_select=10,
       cv=5
   )

   # PowerSHAP bootstrap hypothesis testing for features (requires powershap)
   rec = recipe().step_select_powershap(
       outcome='target',
       iterations=20,
       power_alpha=0.01
   )

   # Sparse Group LASSO selection (group structure)
   rec = recipe().step_select_sgl(
       outcome='target',
       groups={'group1': ['x1','x2'], 'group2': ['x3','x4']},
       alpha=0.05,
       l1_ratio=0.5
   )

   # Two-stage screening for wide data (p >> n)
   rec = recipe().step_select_screening(
       outcome='target',
       screening_method='mutual_info',
       screening_top_n=100,
       refined_method='lasso',
       refined_top_n=20
   )

   # Monotonic feature selection (interpretable models)
   rec = recipe().step_select_monotonic(
       outcome='target',
       threshold=0.3
   )

Causal Selection
~~~~~~~~~~~~~~~~

Select features with causal relationships (not just correlations):

.. code-block:: python

   # Granger causality (time series)
   rec = recipe().step_select_granger(
       outcome='gdp',
       max_lag=4,
       alpha=0.05
   )

   # PCMCI causal discovery (multivariate, accounts for confounders)
   rec = recipe().step_select_pcmci(
       outcome='target',
       tau_max=3,
       top_n=10
   )

   # VARLiNGAM (non-Gaussian causal structure)
   rec = recipe().step_select_varlingam(
       outcome='target',
       lags=2,
       top_n=10
   )

Regime Detection
~~~~~~~~~~~~~~~~

Detect changepoints and regime shifts:

.. code-block:: python

   # Changepoint detection via ruptures
   rec = (
       recipe()
       .step_detect_regime(
           columns=["sales"],
           method="pelt",
           penalty=3.0
       )
   )

Financial Indicators
~~~~~~~~~~~~~~~~~~~~

For financial time series with OHLC data:

.. code-block:: python

   # Oscillators: RSI, MACD, Stochastic
   rec = recipe().step_oscillators(
       date_col="date",
       close_col="close",
       rsi_periods=[14, 28],
       macd=True
   )

   # Volatility: Bollinger Bands, ATR
   rec = recipe().step_volatility(
       date_col="date",
       close_col="close",
       bbands=True
   )

   # Trend: ADX
   rec = recipe().step_trend(
       date_col="date",
       close_col="close",
       high_col="high",
       low_col="low"
   )

   # Risk: Drawdown, Hurst Exponent (requires pytimetk)
   rec = recipe().step_risk(
       date_col="date",
       close_col="close",
       drawdown=True,
       hurst=True,
       hurst_window=100
   )

Time Series Steps
~~~~~~~~~~~~~~~~~

Create temporal features:

.. code-block:: python

   rec = (
       recipe()
       .step_lag(["sales"], lags=[1, 7, 14, 28])           # Lagged features
       .step_lead(["price"], lags=[1, 3])                  # Lead (future) features
       .step_diff(["sales"], lag=1)                        # First difference
       .step_pct_change(["sales"])                         # Percentage change
       .step_timeseries_signature(["date"])                # Extract time features
       .step_fourier(["date"], period=52, K=2)             # Fourier seasonality terms
       .step_holiday("date", country="US")                 # Holiday indicators
       .step_rolling(["sales"], window=7, stats=["mean", "std"])  # Rolling stats
       .step_expanding(["sales"], statistics=["mean"])     # Expanding stats
       .step_ewm(["sales"], statistics=["mean"], span=7)   # EWM stats
       .step_stationary(["gdp"], test="adf")               # Differencing for stationarity
       .step_deseasonalize(["sales"], period=52)           # Remove seasonal component
       .step_naomit()                                      # Drop NaN rows from lags
   )

**Data Leakage Prevention in Time Series Steps:**

Time series steps include built-in data leakage prevention:

* ``step_rolling``: Uses ``closed='left'`` by default, which excludes the current observation from the rolling window calculation
* ``step_expanding``: Uses ``exclude_current=True`` by default, which excludes the current observation from the expanding window

These defaults ensure that when creating features for prediction at time t, only information available before time t is used.

Complete Example
----------------

Real-World Pipeline
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe
   from py_recipes.selectors import all_numeric, all_nominal
   from py_workflows import workflow
   from py_parsnip import boost_tree

   # Complex preprocessing pipeline
   rec = (
       recipe()
       # 1. Handle missing data
       .step_impute_median(all_numeric())
       .step_impute_mode(all_nominal())

       # 2. Create features
       .step_log(["price", "income"])
       .step_poly(["age"], degree=2)
       .step_interact([("price", "income")])

       # 3. Normalize numerics
       .step_normalize(all_numeric())

       # 4. Encode categoricals
       .step_dummy(all_nominal())

       # 5. Remove problematic features
       .step_select_corr("y", threshold=0.9, method="multicollinearity")  # replace "y" with your outcome column
       .step_nzv()
   )

   # Prep and bake
   rec_prepped = rec.prep(train_data)
   train_processed = rec_prepped.bake(train_data)
   test_processed = rec_prepped.bake(test_data)

   # Use with workflow
   wf = (
       workflow()
       .add_formula("y ~ .")
       .add_model(boost_tree(trees=100))
   )

   fit = wf.fit(train_processed)
   fit = fit.evaluate(test_processed)

Time Series Example
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Time series feature engineering
   rec = (
       recipe()
       # Create lagged features
       .step_lag(["sales", "price"], lags=[1, 7, 14, 21, 28])

       # Create rolling statistics
       .step_mutate(
           sales_ma7="sales.rolling(7).mean()",
           sales_ma28="sales.rolling(28).mean()"
       )

       # Extract time features from date
       .step_timeseries_signature(["date"])

       # First difference for stationarity
       .step_diff(["sales"], lag=1)

       # Handle missing (from lag/diff)
       .step_impute_median()

       # Normalize
       .step_normalize()
   )

   rec_prepped = rec.prep(train_ts)
   train_processed = rec_prepped.bake(train_ts)
   test_processed = rec_prepped.bake(test_ts)

Selectors
---------

Use selectors to apply steps to groups of columns:

Built-in Selectors
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes.selectors import (
       all_numeric,             # All numeric columns
       all_nominal,             # All categorical columns
       all_predictors,          # All predictor columns
       all_outcomes,            # All outcome columns
       all_numeric_predictors,  # Numeric predictors only
       has_role,                # Columns with specific role
       has_type,                # Columns with specific type
   )

   rec = (
       recipe()
       .step_normalize(all_numeric())
       .step_dummy(all_nominal())
   )

**Context-Aware Selectors:**

Selectors like ``all_numeric_predictors()`` are context-aware and automatically exclude the outcome column when used within a recipe. The outcome is extracted from the formula and propagated via DataFrame attribute.

.. code-block:: python

   # all_numeric_predictors() automatically excludes 'y' (the outcome)
   rec = (
       recipe()
       .add_formula("y ~ x1 + x2 + x3")
       .step_normalize(all_numeric_predictors())  # Only normalizes x1, x2, x3
   )

Custom Selection
~~~~~~~~~~~~~~~~

.. code-block:: python

   # Specific columns
   rec = recipe().step_normalize(["x1", "x2", "x3"])

   # Pattern matching
   rec = recipe().step_log(starts_with("price_"))
   rec = recipe().step_center(ends_with("_amount"))

Best Practices
--------------

Order of Operations
~~~~~~~~~~~~~~~~~~~

Apply steps in this order for best results:

1. **Imputation** - Fill missing values first
2. **Feature Creation** - Log, polynomial, interactions
3. **Normalization** - Scale numeric features
4. **Encoding** - Transform categoricals
5. **Filtering** - Remove problematic features

.. code-block:: python

   rec = (
       recipe()
       .step_impute_median()      # 1. Impute
       .step_log(["price"])       # 2. Transform
       .step_normalize()          # 3. Normalize
       .step_dummy(["category"])  # 4. Encode
       .step_corr(threshold=0.9)  # 5. Filter
   )

Avoid Data Leakage
~~~~~~~~~~~~~~~~~~

**Always prep on training data only:**

.. code-block:: python

   # CORRECT
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)
   test_baked = rec_prepped.bake(test_data)

   # WRONG - Data leakage!
   rec_prepped = rec.prep(all_data)  # Don't use test data

Reuse Prepped Recipes
~~~~~~~~~~~~~~~~~~~~~~

Save and reuse preprocessing:

.. code-block:: python

   import pickle

   # Save prepped recipe
   with open('recipe.pkl', 'wb') as f:
       pickle.dump(rec_prepped, f)

   # Load and apply to new data
   with open('recipe.pkl', 'rb') as f:
       rec_loaded = pickle.load(f)

   new_data_processed = rec_loaded.bake(new_data)

Common Patterns
---------------

Handling Missing Data
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Strategy 1: Median imputation
   rec = recipe().step_impute_median()

   # Strategy 2: Indicator variables
   rec = (
       recipe()
       .step_mutate(price_missing="price.isna()")
       .step_impute_median(["price"])
   )

   # Strategy 3: Advanced imputation
   rec = (
       recipe()
       .step_impute_knn(["numeric_col"], neighbors=5)
       .step_impute_bag(["complex_col"])
   )

Dealing with Skewness
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Log transform for right-skewed data
   rec = recipe().step_log(["price", "income"])

   # Box-Cox for more flexibility
   rec = recipe().step_BoxCox(["price"])

   # Yeo-Johnson (handles zeros/negatives)
   rec = recipe().step_YeoJohnson(["price"])

Reducing Dimensionality
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # PCA for many correlated features
   rec = (
       recipe()
       .step_normalize()  # PCA needs normalized data
       .step_pca(all_numeric(), num_comp=10)
   )

   # Remove correlated features
   rec = recipe().step_select_corr("y", threshold=0.9, method="multicollinearity")  # replace "y" with your outcome column

Rare Categories
~~~~~~~~~~~~~~~

.. code-block:: python

   # Pool infrequent categories
   rec = recipe().step_other(["category"], threshold=0.05)

   # Or remove rare categories
   rec = (
       recipe()
       .step_filter("category.value_counts() / len(category) > 0.05")
   )

Next Steps
----------

* :doc:`../api/recipes` - Complete API reference
* :doc:`workflows` - Integrate recipes with workflows
* :doc:`time_series` - Time series specific recipes
* :doc:`../examples/basic_regression` - More examples
