Causal Feature Selection
=========================

py-tidymodels provides causal discovery-based feature selection methods specifically designed for time series data. Unlike supervised methods that measure predictive association, causal methods identify features that have genuine causal influence on the outcome.

.. contents:: On This Page
   :local:
   :depth: 2

Overview
--------

Causal feature selection goes beyond correlation to identify features that actually *cause* changes in the outcome. This is important because:

* **Predictive features may not be causal** -- a feature correlated with the outcome through a confounder provides no genuine signal.
* **Causal features are robust** -- they remain predictive under distribution shift.
* **Causal selection enables intervention planning** -- knowing which features to change to affect the outcome.

py-tidymodels provides three causal selection methods:

1. **PCMCI** (``step_select_pcmci``) -- Causal discovery via conditional independence testing
2. **VARLiNGAM** (``step_select_varlingam``) -- Causal discovery via non-Gaussianity
3. **Granger Causality** (``step_select_granger``) -- Temporal precedence-based selection

PCMCI (step_select_pcmci)
---------------------------

PCMCI is a causal discovery algorithm specifically designed for multivariate time series. It identifies causal parents by testing conditional independence while accounting for temporal structure and confounders.

**How it works:**

1. **PC algorithm**: Removes spurious links via conditional independence tests
2. **MCI (Momentary Conditional Independence)**: Tests remaining links more rigorously

**Best for:** Multivariate time series with potential confounding variables.

**Assumptions:** Stationarity, causal sufficiency, faithfulness.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Select top 10 causal parents of the outcome
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='sales',
           tau_max=5,
           pc_alpha=0.05,
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Return All Significant Parents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``return_all_significant=True`` to get all features with significant causal links, instead of just the top N:

.. code-block:: python

   from py_recipes import recipe

   # Return ALL significant causal parents
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='sales',
           tau_max=5,
           pc_alpha=0.01,
           return_all_significant=True,
           min_effect_size=0.1  # Filter out weak effects
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Non-Linear Independence Tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PCMCI supports different conditional independence test methods for different data characteristics:

.. code-block:: python

   from py_recipes import recipe

   # Linear relationships (fastest)
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='y',
           method='parcorr',  # Partial correlation (default)
           tau_max=3
       )
   )

   # Non-linear relationships via Gaussian process distance correlation
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='y',
           method='gpdc',  # Requires dcor package
           tau_max=3
       )
   )

   # Non-linear via conditional mutual info (k-NN based)
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='y',
           method='cmi_knn',
           tau_max=3
       )
   )

Excluding Contemporaneous Effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, PCMCI includes contemporaneous (lag=0) effects. To focus on lagged effects only:

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_pcmci(
           outcome='y',
           tau_max=5,
           include_contemporaneous=False  # Only lagged effects
       )
   )

Stationarity Checking
~~~~~~~~~~~~~~~~~~~~~

PCMCI assumes stationarity. By default, it checks for non-stationarity via ADF/KPSS tests and warns if issues are detected:

.. code-block:: python

   from py_recipes import recipe

   # With stationarity check (default)
   rec = (
       recipe()
       .step_select_pcmci(
           outcome='y',
           tau_max=3,
           check_stationarity=True,       # Default
           stationarity_alpha=0.05         # Significance level
       )
   )

   # If data is non-stationary, first difference it
   rec = (
       recipe()
       .step_diff(['y', 'x1', 'x2'], lag=1)
       .step_select_pcmci(
           outcome='y',
           tau_max=3,
           check_stationarity=False  # Already differenced
       )
   )

Explaining Causal Results
~~~~~~~~~~~~~~~~~~~~~~~~~

The prepared step provides an ``explain()`` method for stakeholder-friendly interpretation:

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_pcmci(
           outcome='sales',
           tau_max=5,
           return_all_significant=True
       )
   )
   rec_prepped = rec.prep(train_data)

   # Get the prepared PCMCI step
   pcmci_step = rec_prepped._steps[-1]  # Last step
   explanation = pcmci_step.explain()

   # explanation contains:
   # - 'selected': list of selected features
   # - 'rationale': plain-English explanation per feature
   # - 'effect_sizes': maximum effect size per feature
   # - 'causal_links': detailed link info (lag, strength, p-value)

**Key Parameters:**

* ``outcome`` (str): Target variable name.
* ``tau_max`` (int, default=3): Maximum time lag to consider.
* ``pc_alpha`` (float, default=0.05): Significance level for conditional independence tests.
* ``top_n`` (int, default=10): Number of top causal parents to select (when ``return_all_significant=False``).
* ``method`` (str, default='parcorr'): Independence test method -- ``'parcorr'``, ``'gpdc'``, or ``'cmi_knn'``.
* ``return_all_significant`` (bool, default=False): Return ALL features with significant causal links.
* ``min_effect_size`` (float, optional): Minimum absolute effect size to consider.
* ``include_contemporaneous`` (bool, default=True): Include lag=0 causal effects.
* ``check_stationarity`` (bool, default=True): Check stationarity before running.
* ``stationarity_alpha`` (float, default=0.05): Significance level for stationarity tests.
* ``verbosity`` (int, default=0): Output verbosity (0=silent, 1=basic, 2=detailed).

**Effect Size Interpretation:**

* ``|effect| > 0.5``: Strong causal effect
* ``|effect| > 0.3``: Moderate causal effect
* ``|effect| > 0.1``: Weak causal effect

.. note::

   PCMCI requires the ``tigramite`` package. Install with: ``pip install tigramite``

VARLiNGAM (step_select_varlingam)
----------------------------------

VARLiNGAM discovers causal relationships in multivariate time series by leveraging non-Gaussianity to identify causal ordering. Unlike Granger causality, it can discover contemporaneous (instantaneous) causal relationships.

**How it works:**

1. **ICA decomposition**: Uses FastICA to find independent components
2. **Causal ordering**: Finds permutation that makes the unmixing matrix lower triangular
3. **Lagged effects**: Estimates lagged causal coefficients via VAR model
4. **Edge pruning**: Removes weak causal links below threshold

**Best for:** Non-Gaussian time series with instantaneous effects.

**Assumptions:** Non-Gaussianity, linearity, acyclicity, no hidden confounders.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Select top 10 causal parents
   rec = (
       recipe()
       .step_select_varlingam(
           outcome='y',
           lags=3,
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

With Edge Pruning
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Prune weak edges (threshold on causal coefficient)
   rec = (
       recipe()
       .step_select_varlingam(
           outcome='y',
           lags=2,
           prune=True,
           threshold=0.1,  # Minimum absolute causal coefficient
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # No pruning (keep all detected edges)
   rec = (
       recipe()
       .step_select_varlingam(
           outcome='y',
           lags=3,
           prune=False,
           top_n=15
       )
   )

Accessing Causal Structure
~~~~~~~~~~~~~~~~~~~~~~~~~~

The prepared step stores the discovered causal matrix and ordering:

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_varlingam(outcome='y', lags=2, top_n=10)
   )
   rec_prepped = rec.prep(train_data)

   varlingam_step = rec_prepped._steps[-1]
   print("Selected features:", varlingam_step.selected_features)
   print("Causal ordering:", varlingam_step.causal_order)
   # varlingam_step.causal_matrix contains the full causal matrix

**Key Parameters:**

* ``outcome`` (str): Target variable name.
* ``lags`` (int, default=1): Number of time lags to consider.
* ``top_n`` (int, default=10): Number of top causal parents to select.
* ``prune`` (bool, default=True): Prune insignificant edges.
* ``threshold`` (float, default=0.1): Threshold for pruning edges (minimum absolute causal coefficient).

Granger Causality (step_select_granger)
----------------------------------------

Tests whether past values of each feature help predict the outcome beyond what the outcome's own history provides. Supports bidirectional testing and instantaneous causality.

**How it works:** Compares two models:

1. Restricted: outcome predicted from its own lags only
2. Unrestricted: outcome predicted from its own lags + feature lags

If the unrestricted model is significantly better, the feature Granger-causes the outcome.

**Best for:** Time series data where temporal precedence is a reasonable proxy for causality.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Basic Granger causality selection
   rec = (
       recipe()
       .step_select_granger(
           outcome='sales',
           max_lag=5,
           alpha=0.05
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Bidirectional Testing
~~~~~~~~~~~~~~~~~~~~~

Test for feedback loops -- does the feature cause the outcome AND does the outcome cause the feature?

.. code-block:: python

   from py_recipes import recipe

   # Bidirectional test, flag feedback loops
   rec = (
       recipe()
       .step_select_granger(
           outcome='price',
           max_lag=10,
           bidirectional=True
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Only keep pure predictors (no feedback loops)
   rec = (
       recipe()
       .step_select_granger(
           outcome='price',
           max_lag=10,
           bidirectional=True,
           require_unidirectional=True  # Exclude features that outcome also causes
       )
   )

Instantaneous Causality
~~~~~~~~~~~~~~~~~~~~~~~~

Test for contemporaneous (same time step) causal relationships using correlation of VAR residuals:

.. code-block:: python

   from py_recipes import recipe

   # With instantaneous causality test
   rec = (
       recipe()
       .step_select_granger(
           outcome='returns',
           max_lag=5,
           test_instantaneous=True
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Optimal Lag Selection
~~~~~~~~~~~~~~~~~~~~~

Automatically select the optimal lag per feature using information criteria:

.. code-block:: python

   from py_recipes import recipe

   # Optimal lag per feature using AIC
   rec = (
       recipe()
       .step_select_granger(
           outcome='y',
           optimal_lag=True,
           lag_criterion='aic'
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Optimal lag using BIC (more conservative)
   rec = (
       recipe()
       .step_select_granger(
           outcome='y',
           optimal_lag=True,
           lag_criterion='bic'
       )
   )

Accessing Detailed Results
~~~~~~~~~~~~~~~~~~~~~~~~~~

The prepared step stores detailed causality information:

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_granger(
           outcome='sales',
           max_lag=5,
           bidirectional=True,
           test_instantaneous=True
       )
   )
   rec_prepped = rec.prep(train_data)

   granger_step = rec_prepped._steps[-1]

   # Access results
   print("Selected:", granger_step._selected_features)
   print("Forward p-values:", granger_step._pvalues)
   print("Reverse p-values:", granger_step._reverse_pvalues)
   print("Instantaneous p-values:", granger_step._instantaneous_pvalues)
   print("F-statistics:", granger_step._f_statistics)
   print("Causality types:", granger_step._causality_type)
   # Types: 'unidirectional', 'bidirectional', 'feedback', 'none'

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable (must be time series).
* ``max_lag`` (int, default=5): Maximum number of lags to test.
* ``test`` (str, default='ssr_ftest'): Test type -- ``'ssr_ftest'``, ``'ssr_chi2test'``, ``'lrtest'``, ``'params_ftest'``.
* ``alpha`` (float, default=0.05): Significance level.
* ``bidirectional`` (bool, default=False): Also test outcome -> feature direction.
* ``require_unidirectional`` (bool, default=False): Only keep features that cause outcome but are NOT caused by it.
* ``test_instantaneous`` (bool, default=False): Test for contemporaneous causality.
* ``optimal_lag`` (bool, default=False): Select optimal lag per feature via AIC/BIC.
* ``lag_criterion`` (str, default='aic'): Criterion for optimal lag -- ``'aic'`` or ``'bic'``.
* ``min_effect_size`` (float, optional): Minimum F-statistic to consider.
* ``columns`` (optional): Which columns to test. If None, uses all numeric columns.

Comparing Causal Methods
--------------------------

+-----------------------+-------------------+-------------------+-------------------+
| Feature               | PCMCI             | VARLiNGAM         | Granger           |
+=======================+===================+===================+===================+
| **Handles confounders**| Yes              | No                | No                |
+-----------------------+-------------------+-------------------+-------------------+
| **Contemporaneous**    | Optional          | Yes               | Optional          |
+-----------------------+-------------------+-------------------+-------------------+
| **Non-linear**         | Optional (gpdc)   | No                | No                |
+-----------------------+-------------------+-------------------+-------------------+
| **Assumptions**        | Stationarity,     | Non-Gaussianity,  | Stationarity      |
|                        | faithfulness      | linearity         |                   |
+-----------------------+-------------------+-------------------+-------------------+
| **Complexity**         | O(N * tau^2 * p^2)| O(N * p^3)        | O(N * p * L)      |
+-----------------------+-------------------+-------------------+-------------------+
| **Dependencies**       | tigramite         | sklearn, scipy    | statsmodels       |
+-----------------------+-------------------+-------------------+-------------------+

Complete Example
-----------------

.. code-block:: python

   import pandas as pd
   import numpy as np
   from py_recipes import recipe

   # Create sample time series data
   np.random.seed(42)
   n = 500
   dates = pd.date_range('2020-01-01', periods=n, freq='D')

   # x1 causes y with lag 1, x2 is noise, x3 correlates via confounder
   x1 = np.random.randn(n).cumsum()
   x2 = np.random.randn(n)
   confounder = np.random.randn(n).cumsum()
   x3 = confounder + np.random.randn(n) * 0.5
   y = np.zeros(n)
   y[1:] = 0.7 * x1[:-1] + 0.3 * confounder[:-1] + np.random.randn(n - 1) * 0.5
   y[0] = np.random.randn()

   data = pd.DataFrame({
       'date': dates,
       'y': y, 'x1': x1, 'x2': x2, 'x3': x3
   })

   # First difference for stationarity
   rec = (
       recipe()
       .step_diff(['y', 'x1', 'x2', 'x3'], lag=1)
       .step_naomit()  # Remove NaN from differencing
       .step_select_granger(
           outcome='y',
           max_lag=5,
           alpha=0.05,
           bidirectional=True
       )
   )

   rec_prepped = rec.prep(data)
   data_baked = rec_prepped.bake(data)
   print("Selected columns:", data_baked.columns.tolist())

Best Practices
--------------

1. **Ensure stationarity** before applying causal methods. Use ``step_diff()`` or ``step_stationary()`` first.
2. **Use PCMCI when confounders are suspected** -- it handles spurious correlations from confounders.
3. **Use VARLiNGAM for non-Gaussian data** -- it leverages non-Gaussianity for identification.
4. **Use Granger for quick screening** -- it is fastest and has fewest dependencies.
5. **Combine with supervised methods** -- use causal selection to narrow candidates, then supervised methods for final ranking.

Next Steps
----------

* :doc:`supervised_feature_selection` -- Supervised feature selection methods
* :doc:`genetic_algorithm_selection` -- Genetic algorithm-based feature selection
* :doc:`recipes` -- Complete recipe guide
* :doc:`time_series` -- Time series modeling guide
