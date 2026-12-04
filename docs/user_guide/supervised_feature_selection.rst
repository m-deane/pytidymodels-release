Supervised Feature Selection
=============================

py-tidymodels provides a comprehensive suite of supervised feature selection methods that use the relationship between predictors and an outcome variable to identify the most important features. This guide covers all available supervised selection steps.

.. contents:: On This Page
   :local:
   :depth: 2

Overview
--------

Supervised feature selection methods evaluate features based on their relationship with the outcome variable. These methods fall into several categories:

* **Statistical tests**: VIF, p-value (with BY-FDR correction), ANOVA
* **Model-based importance**: SHAP, purged-background SHAP, SAGE, permutation, block permutation, RF importance, VIP
* **Wrapper methods**: Boruta, RFE, stepwise, LOFO (with embargo + feature groups)
* **Regularization-based**: Lasso, Ridge, Elastic Net, knockoff (FDR-controlled)
* **Robustness methods**: Stability selection, probe features, block permutation stability index
* **Correlated-feature methods**: HSIC Lasso, grouped selection, auto-clustered block permutation
* **Constraint-based**: Domain constraints (must-keep, forbidden, monotonicity)
* **Ensemble**: Combine multiple methods for robust selection

All supervised selection steps follow the prep/bake pattern: ``prep()`` learns which features to keep from training data, and ``bake()`` applies the selection to any dataset.

VIF-Based Selection (step_vif)
-------------------------------

Remove features with high Variance Inflation Factor (VIF) to address multicollinearity. Features with VIF > threshold are iteratively removed.

.. code-block:: python

   from py_recipes import recipe

   # Remove features with VIF > 10 (moderate threshold)
   rec = (
       recipe()
       .step_vif(threshold=10.0, outcome='y')
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Stricter threshold (VIF > 5)
   rec = (
       recipe()
       .step_vif(threshold=5.0, outcome='y')
   )

**Key Parameters:**

* ``threshold`` (float, default=10.0): VIF threshold. Features with VIF > threshold are removed. VIF < 5 is stringent, VIF < 10 is moderate.
* ``columns`` (optional): Which columns to check. If None, uses all numeric columns.
* ``outcome`` (str, optional): Outcome variable name (excluded from VIF calculation).

**How it works:** VIF for feature i is ``1 / (1 - R_i^2)`` where ``R_i^2`` is from regressing feature i on all other features. VIF = 1 means no correlation, VIF = 10 means ``R^2 = 0.9``.

P-Value Based Selection (step_pvalue)
--------------------------------------

Select features with statistically significant coefficients from a linear or logistic regression model, with FDR correction for multiple comparisons.

.. code-block:: python

   from py_recipes import recipe

   # BY-FDR correction (default — recommended for correlated predictors)
   rec = (
       recipe()
       .step_pvalue(outcome='y', threshold=0.05)
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # No FDR correction — raw p-value threshold
   rec = (
       recipe()
       .step_pvalue(outcome='y', threshold=0.05, fdr_method=None)
   )

   # Logistic regression for classification
   rec = (
       recipe()
       .step_pvalue(
           outcome='species',
           model_type='logistic',
           threshold=0.01
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``threshold`` (float, default=0.05): P-value threshold. Features with adjusted p-value < threshold are selected.
* ``model_type`` (str, default='auto'): Model type -- ``'auto'``, ``'linear'``, or ``'logistic'``. Auto-detects from outcome.
* ``fdr_method`` (str or None, default=``'by'``): FDR correction method applied to raw p-values.

  * ``'by'`` (**default**): Benjamini-Yekutieli — valid under **arbitrary** test-statistic dependence. Recommended for time series and datasets with correlated predictors.
  * ``'bh'``: Benjamini-Hochberg — less conservative, valid only under independence or positive dependence. Deprecated; emits ``DeprecationWarning``.
  * ``None``: No correction — ``threshold`` applied directly to raw p-values.

* ``columns`` (optional): Which columns to test. If None, uses all numeric columns.

.. note::

   The default changed from ``fdr_method=None`` (no correction) to ``fdr_method='by'`` (BY-FDR). If you rely on raw p-value thresholds, pass ``fdr_method=None`` explicitly. BY-FDR is the safer default because OLS/Logit p-values for correlated predictors are positively dependent — BH's independence assumption is violated.

SHAP-Based Selection (step_select_shap)
----------------------------------------

Select features using SHAP (SHapley Additive exPlanations) values. Uses cross-validated SHAP importance with time series awareness by default.

.. code-block:: python

   from py_recipes import recipe
   from sklearn.ensemble import RandomForestRegressor

   model = RandomForestRegressor(n_estimators=50, random_state=42)

   # Keep top 10 features by SHAP importance
   rec = (
       recipe()
       .step_select_shap(
           outcome='y',
           model=model,
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Keep top 20% of features
   rec = (
       recipe()
       .step_select_shap(
           outcome='y',
           model=model,
           top_p=0.2,
           cv_folds=5,
           cv_type='timeseries'
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``model``: sklearn-compatible model with ``fit()`` and ``predict()`` methods.
* ``top_n`` (int, optional): Keep top N features by SHAP value.
* ``top_p`` (float, optional): Keep top proportion of features.
* ``threshold`` (float, optional): Minimum SHAP value to keep.
* ``cv_folds`` (int, default=5): Number of cross-validation folds.
* ``cv_type`` (str, default='timeseries'): CV type -- ``'timeseries'``, ``'blocked'``, or ``'kfold'``.
* ``cv_gap`` (int, default=0): Gap between train/test for blocked CV.
* ``shap_samples`` (int, optional): Number of samples for KernelExplainer (speeds up non-tree models).

.. note::

   SHAP selection uses time series CV by default (``cv_type='timeseries'``) to prevent temporal data leakage. Only use ``'kfold'`` for non-time-series data.

Permutation Importance (step_select_permutation)
--------------------------------------------------

Select features using permutation importance -- measures the decrease in model performance when feature values are randomly shuffled. Model-agnostic.

.. code-block:: python

   from py_recipes import recipe
   from sklearn.ensemble import GradientBoostingRegressor

   model = GradientBoostingRegressor(n_estimators=100, random_state=42)

   # Keep top 10 features by permutation importance
   rec = (
       recipe()
       .step_select_permutation(
           outcome='y',
           model=model,
           top_n=10,
           n_repeats=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # With custom scoring metric
   rec = (
       recipe()
       .step_select_permutation(
           outcome='y',
           model=model,
           top_n=15,
           scoring='neg_mean_squared_error',
           cv_type='timeseries',
           cv_folds=5
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``model``: sklearn-compatible model with ``fit()`` and ``predict()`` methods.
* ``top_n`` (int, optional): Keep top N features by importance.
* ``top_p`` (float, optional): Keep top proportion of features.
* ``threshold`` (float, optional): Minimum importance to keep.
* ``n_repeats`` (int, default=10): Number of times to permute each feature per fold.
* ``scoring`` (str or callable, optional): Scoring metric (e.g., ``'r2'``, ``'neg_mean_squared_error'``).
* ``cv_folds`` (int, default=5): Number of CV folds.
* ``cv_type`` (str, default='timeseries'): CV type -- ``'timeseries'``, ``'blocked'``, or ``'kfold'``.
* ``n_jobs`` (int, optional): Number of parallel jobs.

Boruta (step_boruta)
---------------------

All-relevant feature selection using the Boruta algorithm. Identifies features that are statistically more important than random shadow features.

.. code-block:: python

   from py_recipes import recipe

   # Boruta feature selection
   rec = (
       recipe()
       .step_boruta(
           outcome='y',
           max_iter=100,
           random_state=42
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # With stricter significance level
   rec = (
       recipe()
       .step_boruta(
           outcome='y',
           max_iter=200,
           alpha=0.01,
           perc=95
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome column (required).
* ``max_iter`` (int, default=100): Maximum number of iterations.
* ``random_state`` (int, optional): Random seed for reproducibility.
* ``perc`` (int, default=100): Percentile of shadow feature importance to compare against.
* ``alpha`` (float, default=0.05): P-value threshold for feature importance test.

.. note::

   If the ``boruta`` package is installed (``pip install boruta``), it uses BorutaPy for the full algorithm. Otherwise, falls back to a Random Forest importance-based approximation.

RFE -- Recursive Feature Elimination (step_rfe)
-------------------------------------------------

Recursively removes features and builds models to find the optimal subset. Uses model coefficients or feature importances to rank features.

.. code-block:: python

   from py_recipes import recipe

   # Select 10 features via RFE
   rec = (
       recipe()
       .step_rfe(
           outcome='y',
           n_features=10,
           step=1
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # RFE with custom estimator
   from sklearn.ensemble import RandomForestRegressor
   rec = (
       recipe()
       .step_rfe(
           outcome='y',
           n_features=15,
           estimator=RandomForestRegressor(n_estimators=50, random_state=42)
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome column (required).
* ``n_features`` (int, optional): Number of features to select. Default selects half.
* ``step`` (int, default=1): Number of features to remove at each iteration.
* ``estimator`` (optional): sklearn estimator. If None, auto-selects LinearRegression or LogisticRegression.

VIP -- Variable Importance in Projection (step_vip)
-----------------------------------------------------

Select features based on Variable Importance in Projection scores from a PLS (Partial Least Squares) model. Features with VIP > threshold are kept.

.. code-block:: python

   from py_recipes import recipe

   # Keep features with VIP > 1.0 (standard threshold)
   rec = (
       recipe()
       .step_vip(
           outcome='y',
           threshold=1.0,
           num_comp=2
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # More selective threshold
   rec = (
       recipe()
       .step_vip(
           outcome='y',
           threshold=1.2,
           num_comp=3
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome column (required).
* ``threshold`` (float, default=1.0): VIP threshold. Variables with VIP > threshold are kept.
* ``num_comp`` (int, default=2): Number of PLS components to use.

ANOVA Filter (step_filter_anova)
---------------------------------

Filter features using ANOVA F-test. Tests whether feature-outcome relationships are statistically significant.

.. code-block:: python

   from py_recipes import recipe

   # Keep top 10 features by ANOVA F-test
   rec = (
       recipe()
       .step_filter_anova(
           outcome='y',
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Keep top 20% of features
   rec = (
       recipe()
       .step_filter_anova(
           outcome='y',
           top_p=0.2,
           use_pvalue=True
       )
   )

   # Keep features with p-value < 0.05 (score > 1.3 on -log10 scale)
   rec = (
       recipe()
       .step_filter_anova(
           outcome='y',
           threshold=1.3,
           use_pvalue=True
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``top_n`` (int, optional): Keep top N features by score.
* ``top_p`` (float, optional): Keep top proportion (e.g., 0.2 for top 20%).
* ``threshold`` (float, optional): Minimum score to keep.
* ``use_pvalue`` (bool, default=True): Use ``-log10(p-value)`` as score. If False, uses F-statistic.

.. note::

   Exactly one of ``threshold``, ``top_n``, or ``top_p`` must be specified.

RF Importance Filter (step_filter_rf_importance)
-------------------------------------------------

Filter features using Random Forest feature importance. Handles non-linear relationships and feature interactions.

.. code-block:: python

   from py_recipes import recipe

   # Keep top 10 features by RF importance
   rec = (
       recipe()
       .step_filter_rf_importance(
           outcome='y',
           top_n=10,
           trees=200
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Keep top 30% with custom RF parameters
   rec = (
       recipe()
       .step_filter_rf_importance(
           outcome='y',
           top_p=0.3,
           trees=100,
           min_n=5,
           random_state=42
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``top_n`` (int, optional): Keep top N features.
* ``top_p`` (float, optional): Keep top proportion.
* ``threshold`` (float, optional): Minimum importance score.
* ``trees`` (int, default=100): Number of trees in random forest.
* ``mtry`` (int, optional): Features to sample per split. Default: ``sqrt(n_features)``.
* ``min_n`` (int, default=2): Minimum samples per leaf.
* ``random_state`` (int, optional): Random seed.

Mutual Information Filter (step_filter_mutual_info)
----------------------------------------------------

Filter features using mutual information (information gain). Captures non-linear dependencies between features and outcome.

.. code-block:: python

   from py_recipes import recipe

   # Keep top 10 features by mutual information
   rec = (
       recipe()
       .step_filter_mutual_info(
           outcome='y',
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # With custom neighbors for MI estimation
   rec = (
       recipe()
       .step_filter_mutual_info(
           outcome='y',
           top_n=15,
           n_neighbors=5,
           random_state=42
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``top_n`` (int, optional): Keep top N features.
* ``top_p`` (float, optional): Keep top proportion.
* ``threshold`` (float, optional): Minimum MI score.
* ``n_neighbors`` (int, default=3): Number of neighbors for MI estimation.
* ``random_state`` (int, optional): Random seed.

Regularization-Based Selection
-------------------------------

Lasso Selection (step_select_lasso)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use L1 regularization to select features. Lasso shrinks coefficients to exactly zero, performing automatic feature selection.

.. code-block:: python

   from py_recipes import recipe

   # Select features with non-zero Lasso coefficients
   rec = (
       recipe()
       .step_select_lasso(
           outcome='y',
           alpha=1.0
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Keep top 10 features by absolute coefficient
   rec = (
       recipe()
       .step_select_lasso(
           outcome='y',
           alpha=0.5,
           top_n=10
       )
   )

**Key Parameters:**

* ``outcome`` (str): Outcome variable name.
* ``alpha`` (float, default=1.0): Regularization strength. Larger = more regularization.
* ``threshold`` (float, optional): Keep features with ``|coefficient| >= threshold``.
* ``top_n`` (int, optional): Keep top N features by ``|coefficient|``.
* ``max_iter`` (int, default=1000): Maximum solver iterations.

Ridge Selection (step_select_ridge)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use L2 regularization to rank features. Ridge does not zero out coefficients but provides stable importance estimates.

.. code-block:: python

   from py_recipes import recipe

   # Keep top 10 features by Ridge coefficient magnitude
   rec = (
       recipe()
       .step_select_ridge(
           outcome='y',
           alpha=1.0,
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

**Key Parameters:**

* ``outcome`` (str): Outcome variable name.
* ``alpha`` (float, default=1.0): Regularization strength.
* ``threshold`` (float, optional): Keep features with ``|coefficient| >= threshold``.
* ``top_n`` (int, optional): Keep top N features by ``|coefficient|``.

Elastic Net Selection (step_select_elastic_net)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Combines L1 and L2 regularization. Can zero out coefficients (like Lasso) while maintaining stability (like Ridge).

.. code-block:: python

   from py_recipes import recipe

   # Elastic Net with 50/50 L1/L2 balance
   rec = (
       recipe()
       .step_select_elastic_net(
           outcome='y',
           alpha=1.0,
           l1_ratio=0.5
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # More Lasso-like (70% L1)
   rec = (
       recipe()
       .step_select_elastic_net(
           outcome='y',
           alpha=0.5,
           l1_ratio=0.7,
           top_n=15
       )
   )

**Key Parameters:**

* ``outcome`` (str): Outcome variable name.
* ``alpha`` (float, default=1.0): Overall regularization strength.
* ``l1_ratio`` (float, default=0.5): L1 vs L2 balance. 1.0 = pure Lasso, 0.0 = pure Ridge.
* ``threshold`` (float, optional): Keep features with ``|coefficient| >= threshold``.
* ``top_n`` (int, optional): Keep top N features by ``|coefficient|``.
* ``max_iter`` (int, default=1000): Maximum solver iterations.

Stability Selection (step_select_stability)
--------------------------------------------

Performs feature selection on multiple bootstrap samples and selects features that appear frequently across samples. Provides more robust selection than single-sample methods.

.. code-block:: python

   from py_recipes import recipe

   # Features selected in >= 80% of bootstrap samples
   rec = (
       recipe()
       .step_select_stability(
           outcome='y',
           threshold=0.8,
           n_bootstrap=100,
           sample_fraction=0.5
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Time series-aware block bootstrap
   rec = (
       recipe()
       .step_select_stability(
           outcome='y',
           threshold=0.7,
           n_bootstrap=50,
           cv_type='timeseries',
           random_state=42
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``threshold`` (float, default=0.8): Selection frequency threshold (0-1). Features selected in at least this fraction of samples are kept.
* ``n_bootstrap`` (int, default=100): Number of bootstrap samples.
* ``sample_fraction`` (float, default=0.5): Fraction of data per bootstrap sample.
* ``estimator`` (optional): sklearn estimator with ``feature_importances_`` or ``coef_``. Default: RandomForest.
* ``cv_type`` (str, default='timeseries'): Bootstrap type -- ``'timeseries'`` (block bootstrap), ``'blocked'``, or ``'kfold'``.
* ``block_size`` (int, optional): Block size for block bootstrap. Default: ``n_samples^(1/3)``.

LOFO -- Leave-One-Feature-Out (step_select_lofo)
--------------------------------------------------

Measures each feature's importance by comparing model performance with and without that feature. Captures interactions and dependencies between features. Supports embargo (gap rows at fold boundaries) to prevent autocorrelation leakage, and feature groups for evaluating correlated feature clusters jointly.

.. code-block:: python

   from py_recipes import recipe

   # Keep top 10 features by LOFO importance
   rec = (
       recipe()
       .step_select_lofo(
           outcome='y',
           top_n=10,
           cv_folds=5
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # With embargo to prevent autocorrelation leakage at fold boundaries
   rec = (
       recipe()
       .step_select_lofo(
           outcome='y',
           top_n=10,
           cv_type='timeseries',
           embargo=5,        # drop 5 rows at each fold boundary
           cv_folds=5
       )
   )

   # Evaluate correlated feature clusters jointly
   rec = (
       recipe()
       .step_select_lofo(
           outcome='y',
           top_n=5,
           feature_groups={
               'price_cluster': ['price', 'discount', 'margin'],
               'weather': ['temp', 'rain'],
           },
           embargo=3,
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``top_n`` (int, optional): Keep top N features.
* ``top_p`` (float, optional): Keep top proportion.
* ``threshold`` (float, optional): Minimum importance to keep.
* ``estimator`` (optional): sklearn estimator. Default: RandomForest.
* ``cv_folds`` (int, default=5): Number of CV folds.
* ``cv_type`` (str, default='timeseries'): CV type -- ``'timeseries'``, ``'blocked'``, or ``'kfold'``.
* ``cv_gap`` (int, default=0): Gap for blocked CV.
* ``embargo`` (int, default=0): Number of rows to drop at each train/test fold boundary to prevent autocorrelation leakage. Set to the autocorrelation horizon of your data (e.g., 5 for weekly seasonality in daily data).
* ``feature_groups`` (dict or None): Group correlated features for joint LOFO evaluation. Format: ``{'group_name': ['col_a', 'col_b']}``. Ungrouped features are evaluated per-feature. Group importance is split equally among members.

.. note::

   **When to use embargo**: Without an embargo, observations at the fold boundary are temporally adjacent, leaking autocorrelation signal across the train/test split. This inflates LOFO importance for features correlated with the target's past values. ``embargo=k`` removes k rows at each boundary.

   **When to use feature_groups**: Correlated predictors can "mask" each other under LOFO — removing one feature from a cluster leaves the others intact, making each individual feature appear unimportant. Evaluating the cluster jointly reveals its true importance.

Stepwise Selection (step_select_stepwise)
------------------------------------------

Forward, backward, or bidirectional stepwise selection based on AIC/BIC information criteria.

.. code-block:: python

   from py_recipes import recipe

   # Bidirectional stepwise selection using AIC
   rec = (
       recipe()
       .step_select_stepwise(
           outcome='y',
           direction='both',
           criterion='aic'
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Forward selection with BIC
   rec = (
       recipe()
       .step_select_stepwise(
           outcome='y',
           direction='forward',
           criterion='bic',
           max_steps=20
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``direction`` (str, default='both'): Selection direction -- ``'forward'``, ``'backward'``, or ``'both'``.
* ``criterion`` (str, default='aic'): Information criterion -- ``'aic'`` or ``'bic'``.
* ``max_steps`` (int, optional): Maximum number of steps. If None, continues until no improvement.
* ``model_type`` (str, default='auto'): Model type -- ``'auto'``, ``'linear'``, or ``'logistic'``.

Probe Feature Selection (step_select_probe)
---------------------------------------------

Creates random probe features and keeps only real features that are more important than probes. Ensures selected features are genuinely predictive.

.. code-block:: python

   from py_recipes import recipe

   # Select features more important than random probes
   rec = (
       recipe()
       .step_select_probe(
           outcome='y',
           n_probes=10,
           random_state=42
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # With 95th percentile threshold (slightly less conservative)
   rec = (
       recipe()
       .step_select_probe(
           outcome='y',
           n_probes=20,
           threshold_percentile=95
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``n_probes`` (int, default=10): Number of random probe features to create.
* ``estimator`` (optional): sklearn estimator with ``feature_importances_`` or ``coef_``. Default: RandomForest.
* ``threshold_percentile`` (float, default=100): Percentile of probe importances to use as threshold (0-100). 100 = max probe, 95 = 95th percentile.
* ``random_state`` (int, optional): Random seed.

Monotonic Selection (step_select_monotonic)
--------------------------------------------

Select features with monotonic (consistently increasing or decreasing) relationships with the outcome. Preferred for interpretable models and stakeholder communication.

.. code-block:: python

   from py_recipes import recipe

   # Features with strong monotonic relationships
   rec = (
       recipe()
       .step_select_monotonic(
           outcome='y',
           threshold=0.5
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Only positive relationships, top 10
   rec = (
       recipe()
       .step_select_monotonic(
           outcome='sales',
           top_n=10,
           direction='positive'
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``threshold`` (float, default=0.5): Minimum absolute Spearman correlation.
* ``direction`` (str, default='any'): Required direction -- ``'any'``, ``'positive'``, or ``'negative'``.
* ``top_n`` (int, optional): Keep top N features by monotonicity strength (overrides threshold).
* ``test_significance`` (bool, default=True): Also test for statistical significance.
* ``alpha`` (float, default=0.05): Significance level for correlation test.

Ensemble Feature Selection (step_select_ensemble)
---------------------------------------------------

Combine multiple selection methods via voting, rank aggregation, or intersection for more robust feature selection.

.. code-block:: python

   from py_recipes import recipe

   # Majority voting across 4 methods
   rec = (
       recipe()
       .step_select_ensemble(
           outcome='y',
           methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
           aggregation='voting',
           min_votes=2
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

   # Top 15 features by Borda count
   rec = (
       recipe()
       .step_select_ensemble(
           outcome='y',
           methods=['lasso', 'rf_importance', 'anova'],
           aggregation='borda',
           top_n=15
       )
   )

   # Only features selected by ALL methods
   rec = (
       recipe()
       .step_select_ensemble(
           outcome='y',
           methods=['lasso', 'ridge', 'elastic_net', 'rf_importance'],
           aggregation='intersection'
       )
   )

**Key Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``methods`` (List[str], default=['lasso', 'rf_importance', 'mutual_info']): Methods to combine. Options: ``'lasso'``, ``'ridge'``, ``'elastic_net'``, ``'rf_importance'``, ``'mutual_info'``, ``'correlation'``, ``'anova'``, ``'variance'``.
* ``aggregation`` (str, default='voting'): Aggregation strategy -- ``'voting'``, ``'rank_sum'``, ``'borda'``, ``'intersection'``, ``'union'``.
* ``min_votes`` (int, optional): For ``'voting'`` aggregation, minimum methods that must select a feature. Default: majority.
* ``top_n`` (int, optional): Keep top N features after aggregation.
* ``features_per_method`` (int or float, optional): Features per method. Float in (0,1) treated as proportion.
* ``random_state`` (int, optional): Random seed.

Consensus Boruta (step_select_consensus_boruta)
-------------------------------------------------

Multi-run Boruta with bootstrap aggregation for more stable all-relevant feature selection.

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_consensus_boruta(
           outcome='y',
           n_runs=10,
           consensus_threshold=0.7,
           random_state=42
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Meta-Aggregator (step_select_aggregator)
-----------------------------------------

Meta-step that aggregates N heterogeneous selection strategies into a single robust selection.

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_aggregator(
           outcome='y',
           methods=['lasso', 'rf_importance', 'mutual_info'],
           aggregation='voting',
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Two-Stage Screening (step_select_screening)
---------------------------------------------

Fast screening followed by refined selection. Useful for high-dimensional datasets where running expensive methods on all features is impractical.

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_screening(
           outcome='y',
           screening_method='correlation',
           screening_top_n=50,
           refined_method='rf_importance',
           refined_top_n=15
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Regime-Aware Selection (step_select_regime_aware)
--------------------------------------------------

Feature selection that accounts for different data regimes (e.g., bull/bear markets). Selects features that are important across regimes or within specific regimes.

.. code-block:: python

   from py_recipes import recipe

   rec = (
       recipe()
       .step_select_regime_aware(
           outcome='y',
           regime_column='market_regime',
           top_n=10
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Autocorrelation Filter (step_select_autocorr_filter)
-----------------------------------------------------

Removes features whose autocorrelation structure conflicts with the target's autocorrelation. Keeps features where the autocorrelation profile (ACF at specified lags) is correlated with the target's ACF.

**File**: ``py_recipes/steps/autocorr_selection.py``

.. code-block:: python

   rec = (
       recipe("sales ~ .", data)
       .step_select_autocorr_filter(lags=[1, 2, 3, 7, 14], threshold=0.6)
   )
   prepared = rec.prep(train_data)

**Key Parameters:**

* ``lags`` (List[int], default=[1,2,3]): Lags to compute ACF for.
* ``threshold`` (float, default=0.5): Minimum Pearson correlation between feature ACF and target ACF.
* ``method`` (str, default='pearson'): Correlation method — ``'pearson'`` or ``'spearman'``.

**When to use**: Time series data where you want predictors that share the same temporal dependence structure as the outcome. Helps remove features with unrelated temporal dynamics.

Time Series Stability Selection (step_select_ts_stability)
-----------------------------------------------------------

Wraps any other base selection step and requires features to be selected consistently across multiple TimeSeriesSplit folds. A feature must be chosen in at least ``frequency_threshold`` fraction of folds to survive. Automatically tightens the threshold for early (data-scarce) folds when used inside ``fit_resamples`` or ``tune_grid``.

**File**: ``py_recipes/steps/ts_stability_selection.py``

.. code-block:: python

   from py_recipes.steps.ts_stability_selection import StepSelectTsStability
   from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

   # Wrap any selection step for stability
   rec = (
       recipe("sales ~ .", data)
       .step_select_ts_stability(
           base_step=StepSelectFoldAwareImportance(outcome='sales', top_n=10),
           frequency_threshold=0.7,
           cv_folds=5,
       )
   )
   prepared = rec.prep(train_data)
   # Inspect stability scores
   print(prepared.steps[-1].selection_frequencies)

**Key Parameters:**

* ``base_step``: Any fitted selection step (e.g., ``StepSelectShap(...)``).
* ``frequency_threshold`` (float, default=0.7): Fraction of folds in which a feature must be selected.
* ``cv_folds`` (int, default=5): Number of TimeSeriesSplit folds.
* ``gap`` (int, default=0): Gap between train and test in each fold.

**Attributes after prep():**

* ``selection_frequencies``: dict mapping feature name to fraction of folds it was selected.
* ``_effective_threshold``: threshold used (may be tighter than ``frequency_threshold`` for early folds via FoldContext).

**FoldContext integration**: When used with ``fit_resamples``/``tune_grid``, the threshold is automatically tightened for early folds (less training data) by up to +0.15. This prevents selecting unstable features when history is short.

Fold-Aware Importance (step_select_fold_aware_importance)
----------------------------------------------------------

Random forest feature importance selection with two guard modes to prevent leakage in time series: ``'inner_cv'`` (default — TimeSeriesSplit inner loop) and ``'holdout'`` (fixed fraction, vintage-aligned when FoldContext is available).

**File**: ``py_recipes/steps/fold_aware_selection.py``

.. code-block:: python

   rec = (
       recipe("y ~ .", data)
       .step_select_fold_aware_importance(
           outcome="y",
           n_features_to_select=15,
           guard='inner_cv',
           n_splits=3,
       )
   )
   prepared = rec.prep(train_data)

**Key Parameters:**

* ``top_n`` (int, optional): Keep top N features by importance.
* ``top_p`` (float, optional): Keep top fraction of features.
* ``threshold`` (float, optional): Importance threshold.
* ``guard`` (str, default='inner_cv'): Leakage guard — ``'inner_cv'`` (TimeSeriesSplit inner CV) or ``'holdout'`` (last ``holdout_frac`` rows).
* ``n_splits`` (int, default=3): Inner CV splits when ``guard='inner_cv'``.
* ``holdout_frac`` (float, default=0.2): Fraction of training data held out when ``guard='holdout'``.
* ``n_estimators`` (int, default=100): Number of trees.
* ``random_state`` (int, optional): Random seed.

**Attributes after prep():**

* ``_importances``: dict of feature to importance score.
* ``_selected_features``: list of selected feature names.

**FoldContext integration**: When ``as_of_date`` is available (vintage backtest), the holdout boundary aligns to the vintage date instead of a fixed fraction — preventing look-ahead leakage where future vintages contaminate importance estimates.

Block Permutation Importance (step_select_block_permutation)
-------------------------------------------------------------

Block permutation importance for time series — preserves autocorrelation structure during permutation by shuffling contiguous blocks of rows rather than individual rows. Supports grouped permutation (for correlated feature clusters), FDR-controlled selection via BY-FDR, and stability assessment across CV folds.

**File**: ``py_recipes/steps/block_permutation.py``

.. code-block:: python

   # Basic usage: weekly blocks for daily time series
   rec = (
       recipe("y ~ .", data)
       .step_select_block_permutation(
           outcome='y',
           n_features_to_select=10,
           block_size=7,
           n_repeats=10,
       )
   )
   prepared = rec.prep(train_data)

   # BY-FDR controlled selection (recommended default)
   rec = (
       recipe("y ~ .", data)
       .step_select_block_permutation(
           outcome='y',
           fdr_method='by',
           alpha=0.10,
           block_size=7,
       )
   )

   # Auto-cluster correlated features, then select groups
   rec = (
       recipe("y ~ .", data)
       .step_select_block_permutation(
           outcome='y',
           feature_groups='auto',   # requires scipy
           n_features_to_select=5,
           block_size=7,
       )
   )

**Key Parameters:**

* ``outcome`` (str, **required**): Name of outcome variable — extracted internally from the full DataFrame passed to ``prep()``.
* ``n_features_to_select`` (int, optional): Keep exactly this many features (or feature groups).
* ``top_p`` (float, optional): Keep top fraction of features.
* ``threshold`` (float, optional): Importance threshold; fallback always keeps at least 1 feature.
* ``block_size`` (int or ``'auto'``, default=20): Size of contiguous blocks shuffled during permutation. ``'auto'`` estimates optimal size via the ``arch`` package.
* ``n_repeats`` (int, default=5): Number of permutation repeats per feature or group.
* ``fdr_method`` (str or None, default=``'by'``): FDR correction applied to block-PIMP permutation p-values.

  * ``'by'`` (**default**): Benjamini-Yekutieli — recommended for correlated/dependent features.
  * ``'bh'``: Benjamini-Hochberg.
  * ``None``: No FDR — apply ``threshold`` directly to raw importance scores.

* ``alpha`` (float, default=0.10): FDR significance level (0, 1]. Used when ``fdr_method`` is not None.
* ``feature_groups`` (dict, ``'auto'``, or None):

  * ``dict``: ``{'group_name': ['col_a', 'col_b']}`` — permute and score group columns jointly.
  * ``'auto'``: Auto-detect clusters via Spearman rank correlation + agglomerative clustering (|ρ| ≥ 0.7 within cluster). Requires ``scipy``.
  * ``None`` (default): Per-feature permutation (backward-compatible singleton groups).

* ``cv_splitter`` (sklearn CV splitter, optional): If provided, computes per-fold importances for stability analysis.
* ``random_state`` (int, optional): Random seed.

**Attributes after prep():**

* ``_importances``: dict of feature/group to mean importance score.
* ``_effective_block_size``: block size actually used (may differ from ``block_size`` when FoldContext scales it).
* ``_resolved_groups``: final group → column mapping (populated for ``'auto'`` and explicit groups).
* ``_pvalues``: dict of BY/BH-adjusted p-values per group (None when ``fdr_method=None``).
* ``_selected_features``: list of retained feature column names.
* ``stability_``: dict ``{'phi_hat', 'ci_lo', 'ci_hi', 'passes_gate'}`` when ``cv_splitter`` provided.
* ``fold_importances_``: DataFrame of shape ``(n_groups, n_folds)`` when ``cv_splitter`` provided.

.. note::

   **Grouped permutation** prevents masking: permuting a single feature from a correlated cluster leaves the cluster's signal intact (other members compensate). Permuting the whole cluster jointly reveals its true importance.

   **BY-FDR default**: Block-PIMP p-values for correlated features are positively dependent. BY (Benjamini-Yekutieli) controls the false discovery rate under arbitrary dependence — safer than BH for typical predictor correlation structures.

**FoldContext integration**: When ``train_indices`` is available from the fold context, ``block_size`` is scaled proportionally to the fold's training length — preventing over-permutation when early vintage folds have shorter series.

Purged Background SHAP (step_select_purged_background_shap)
------------------------------------------------------------

Computes SHAP feature importance using a time-purged background dataset to prevent look-ahead contamination. Supports TreeExplainer (fast, tree models) and PartitionExplainer (Owen values, any model).

.. note::

   Requires the ``shap`` package: ``pip install shap``

**File**: ``py_recipes/steps/purged_background_shap.py``

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   rec = (
       recipe("y ~ .", data)
       .step_select_purged_background_shap(
           outcome='y',
           estimator=RandomForestRegressor(n_estimators=100, random_state=42),
           top_n=10,
           embargo_periods=5,
       )
   )
   prepared = rec.prep(train_data)

   # Use PartitionExplainer (Owen values) for any model type
   from sklearn.linear_model import Ridge
   rec = (
       recipe("y ~ .", data)
       .step_select_purged_background_shap(
           outcome='y',
           estimator=Ridge(alpha=1.0),
           top_n=10,
           use_partition_explainer=True,
           embargo_periods=5,
       )
   )

**Key Parameters:**

* ``outcome`` (str, **required**): Name of outcome variable.
* ``estimator`` (optional): sklearn estimator. Default: RandomForestRegressor.
* ``top_n`` (int, optional): Keep top N features by mean |SHAP|.
* ``threshold`` (float, default=0.0): Minimum mean |SHAP| to retain a feature.
* ``n_background`` (int, default=100): Number of background samples drawn from the purged background set.
* ``embargo_periods`` (int, default=5): Rows removed before the test window to build the purged background — prevents leakage from temporally-adjacent background observations.
* ``feature_perturbation`` (str, default=``'interventional'``): SHAP perturbation mode. Must be ``'interventional'`` or ``'tree_path_dependent'``. **``'auto'`` is forbidden** to prevent silent fallback to non-interventional SHAP semantics.
* ``use_partition_explainer`` (bool, default=False): When True, uses ``shap.PartitionExplainer`` (Owen values) instead of TreeExplainer. Required for non-tree models or when interventional SHAP is not natively supported.
* ``random_state`` (int, optional): Random seed.

**Attributes after prep():**

* ``_importances``: dict of feature to mean |SHAP|.
* ``_shap_values``: raw SHAP value matrix (shape: n_test × n_features).
* ``_selected_features``: list of retained feature names.

.. note::

   **Purged background**: Standard SHAP uses background samples from the full training set, including observations adjacent to the test window. For time series, this leaks temporal signal. Setting ``embargo_periods=k`` removes ``k`` rows before each test window from the background — ensuring causal ordering.

   **Why ban ``feature_perturbation='auto'``**: SHAP's ``'auto'`` silently falls back to ``'tree_path_dependent'`` for some tree structures, changing the SHAP semantics without warning. Use explicit ``'interventional'`` or ``'tree_path_dependent'``.

SAGE Selection (step_select_sage)
----------------------------------

SAGE (Shapley Additive Global importancE) feature selection using a model-agnostic marginal imputer. Unlike TreeSHAP, SAGE correctly handles correlated features by sampling from marginal (not conditional) distributions — avoiding spurious importance inflation for correlated predictors.

.. note::

   Requires the ``sage-importance`` package: ``pip install sage-importance``

**File**: ``py_recipes/steps/sage_selection.py``

.. code-block:: python

   # pip install sage-importance
   rec = (
       recipe("y ~ .", data)
       .step_select_sage(
           outcome='y',
           top_n=10,
           n_background=256,
           n_permutations=512,
           random_state=42,
       )
   )
   prepared = rec.prep(train_data)

   # With embargo for temporal data
   from sklearn.ensemble import GradientBoostingRegressor
   rec = (
       recipe("y ~ .", data)
       .step_select_sage(
           outcome='y',
           estimator=GradientBoostingRegressor(n_estimators=100),
           top_n=10,
           embargo_rows=5,
           random_state=42,
       )
   )

**Key Parameters:**

* ``outcome`` (str, **required**): Name of outcome variable.
* ``estimator`` (optional): sklearn estimator. Default: RandomForestRegressor. SAGE calls ``estimator.predict()`` — any sklearn-compatible model works.
* ``loss`` (str, default=``'mse'``): Loss function — ``'mse'`` (regression) or ``'cross_entropy'`` (classification).
* ``n_background`` (int, default=256): Background dataset size for ``MarginalImputer``.
* ``n_permutations`` (int, default=512): Permutations for estimating SAGE values.
* ``top_n`` (int, optional): Keep top N features by SAGE value.
* ``threshold`` (float, default=0.0): Minimum SAGE value to retain a feature.
* ``embargo_rows`` (int, default=0): Rows removed at train/background boundary to prevent temporal leakage.
* ``feature_groups`` (dict or None): Group features for joint SAGE evaluation. Format: ``{'group_name': ['col_a', 'col_b']}``. Group SAGE value split equally among members.
* ``random_state`` (int, optional): Random seed.

**Attributes after prep():**

* ``_importances``: dict of feature to SAGE value.
* ``_selected_features``: list of retained feature names.

.. note::

   **SAGE vs SHAP**: TreeSHAP computes conditional expectations over observed data, which inflates importance for features correlated with genuinely important ones. SAGE uses a model-agnostic marginal imputer — features are masked by sampling from their marginal (unconditional) distribution, correctly attributing importance to the feature that actually drives predictions.

HSIC Lasso Selection (step_select_hsic_lasso)
----------------------------------------------

Nonlinear feature selection using Hilbert-Schmidt Independence Criterion (HSIC) Lasso. Selects features that have the strongest nonlinear dependence with the target while being mutually independent. Particularly effective for detecting nonlinear relationships that correlation-based methods miss.

.. note::

   Requires the ``[hsic]`` extra: ``pip install -e ".[hsic]"``

**File**: ``py_recipes/steps/hsic_lasso_selection.py``

.. code-block:: python

   # pip install -e ".[hsic]"
   rec = (
       recipe("y ~ .", data)
       .step_select_hsic_lasso(n_features=15, B=0, kernel_type='Gaussian')
   )
   prepared = rec.prep(train_data)

**Key Parameters:**

* ``n_features`` (int, default=10): Number of features to select.
* ``B`` (int, default=0): Block size for scalable HSIC (0 = full).
* ``M`` (int, default=1): Number of permutations for block HSIC.
* ``kernel_type`` (str, default='Gaussian'): Kernel — ``'Gaussian'`` or ``'Delta'`` (for discrete targets).

**Attributes after prep():**

* ``_hsic_scores``: dict of feature to HSIC importance score.

**When to use**: When you suspect nonlinear relationships between predictors and the outcome, or when standard linear methods like LASSO miss important features.

Domain Constraints (step_select_domain_constraints)
----------------------------------------------------

Enforces domain knowledge constraints on feature selection. Guarantees certain features are always kept (``must_keep``), certain features are always removed (``forbidden``), and optionally validates monotonicity constraints. Can be combined with any other selection step.

.. note::

   ``y`` is optional — this step does NOT need to be in ``supervised_step_types`` and works in unsupervised recipes.

**File**: ``py_recipes/steps/domain_constraints.py``

.. code-block:: python

   rec = (
       recipe("sales ~ .", data)
       # First, model-based selection
       .step_select_fold_aware_importance(outcome='sales', n_features_to_select=20)
       # Then, enforce domain rules
       .step_select_domain_constraints(
           must_keep=['price', 'promo'],      # always include these
           forbidden=['id', 'internal_code'], # always exclude these
           monotonicity={'price': 'negative', 'quality': 'positive'},
           on_violation='warn',
       )
   )
   prepared = rec.prep(train_data)

**Key Parameters:**

* ``must_keep`` (List[str], optional): Features always retained regardless of other selection.
* ``forbidden`` (List[str], optional): Features always removed.
* ``monotonicity`` (Dict[str, str], optional): Dict of ``{feature: 'positive'|'negative'}`` — validates monotonic relationship with outcome.
* ``on_violation`` (str, default='remove'): What to do when monotonicity is violated — ``'remove'``, ``'warn'``, or ``'error'``.

Model-Type-Aware Selection (step_select_for_model)
---------------------------------------------------

Model-type-aware feature selection that routes to an appropriate selection strategy based on the model family. Avoids applying a selection method that conflicts with the downstream model's assumptions.

**Routing logic:**

* ``tree`` models → Random Forest feature importance
* ``linear`` models → VIF-based selection (remove multicollinear features)
* ``ts`` (time series) models → ADF stationarity test
* ``neural`` models → F-regression (fast univariate screening)
* ``unknown`` → passthrough with warning

**File**: ``py_recipes/steps/model_coupling.py``

.. code-block:: python

   rec = (
       recipe("y ~ .", data)
       .step_select_for_model(model_type='linear', threshold=5.0)  # VIF < 5
   )
   prepared = rec.prep(train_data)

   # For tree models:
   rec = (
       recipe("y ~ .", data)
       .step_select_for_model(model_type='tree', top_n=20)
   )

**Key Parameters:**

* ``model_type`` (str): One of ``'tree'``, ``'linear'``, ``'ts'``, ``'neural'``, ``'unknown'``.
* ``top_n`` (int, optional): Keep top N features.
* ``threshold`` (float, optional): Importance/VIF/p-value threshold.

**Attributes after prep():**

* ``_strategy``: selection strategy used.
* ``_selection_info``: dict with details about the selection performed.

Knockoff Selection (step_select_knockoff)
------------------------------------------

Knockoff-based FDR-controlled feature selection. Generates synthetic "knockoff" copies of each feature and uses them as negative controls to control the false discovery rate at a specified level. Provides statistical guarantees on the proportion of false positives.

.. note::

   Requires the ``[knockoff]`` extra: ``pip install -e ".[knockoff]"``

**File**: ``py_recipes/steps/knockoff_selection.py``

.. code-block:: python

   # pip install -e ".[knockoff]"
   rec = (
       recipe("y ~ .", data)
       .step_select_knockoff(fdr_level=0.1, ko_type='gaussian', statistic='lasso')
   )
   prepared = rec.prep(train_data)
   # Inspect W-statistics
   print(prepared.steps[-1]._knockoff_stats)

**Key Parameters:**

* ``fdr_level`` (float, default=0.1): Target false discovery rate (e.g., 0.1 = allow 10% false positives).
* ``ko_type`` (str, default='gaussian'): Knockoff type — ``'gaussian'`` or ``'sdp'``.
* ``statistic`` (str, default='lasso'): Test statistic — ``'lasso'``, ``'ridge'``, or ``'dlasso'``.
* ``seed`` (int, optional): Random seed.

**Attributes after prep():**

* ``_knockoff_stats``: dict of feature to W-statistic (positive = selected).

**When to use**: When you need statistical guarantees on the false discovery rate — regulatory or publication contexts where you must bound the proportion of spurious features.

Grouped Selection (step_select_grouped)
----------------------------------------

Two-phase panel data feature selection. Phase 1 pools all groups together and selects features using a model-based method. Phase 2 optionally prunes features that are uninformative for individual groups. Ensures the selected feature set is globally relevant while respecting group-level heterogeneity.

The ``group_col`` column is always preserved in ``bake()`` output, even if it would not otherwise survive selection.

**File**: ``py_recipes/steps/grouped_selection.py``

.. code-block:: python

   rec = (
       recipe("sales ~ .", panel_data)
       .step_select_grouped(
           group_col='store_id',
           top_n=15,
           pool_mode='pooled_then_prune',
           local_threshold=0.05,
       )
   )
   prepared = rec.prep(panel_data)
   # Per-group feature sets
   print(prepared.steps[-1]._group_selections)

**Key Parameters:**

* ``group_col`` (str): Name of the group/entity column (e.g., ``'store_id'``).
* ``top_n`` (int, optional): Number of features to keep after pooled selection.
* ``pool_mode`` (str, default='pooled_then_prune'): ``'pooled_then_prune'`` or ``'pooled_only'``.
* ``local_threshold`` (float, default=0.1): Importance threshold for pruning per-group (used with ``pool_mode='pooled_then_prune'``).
* ``n_estimators`` (int, default=100): Number of trees.

**Attributes after prep():**

* ``_group_selections``: dict of group to list of features retained after local pruning.
* ``_n_groups_processed``: number of groups processed during local pruning.

.. note::

   Groups with fewer than 10 rows skip the local pruning phase (insufficient data).

Combining Selection Steps
--------------------------

Selection steps can be chained in a recipe for multi-stage feature selection:

.. code-block:: python

   from py_recipes import recipe

   # Multi-stage selection pipeline
   rec = (
       recipe()
       # Stage 1: Remove multicollinear features
       .step_vif(threshold=5.0, outcome='y')

       # Stage 2: Keep statistically significant features
       .step_pvalue(outcome='y', threshold=0.05)

       # Stage 3: Final selection via SHAP importance
       .step_select_shap(
           outcome='y',
           model=RandomForestRegressor(n_estimators=100, random_state=42),
           top_n=10
       )
   )

   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)
   test_baked = rec_prepped.bake(test_data)

Best Practices
--------------

1. **Always prep on training data only** to prevent data leakage.
2. **Use time series CV** (``cv_type='timeseries'``) for temporal data.
3. **Combine methods** via ``step_select_ensemble`` for robust selection.
4. **Start broad, then refine**: Use VIF or ANOVA first, then SHAP or Boruta.
5. **Check selected features** make domain sense -- statistical selection alone is insufficient.

Next Steps
----------

* :doc:`causal_feature_selection` -- Causal feature selection methods
* :doc:`genetic_algorithm_selection` -- Genetic algorithm-based feature selection
* :doc:`recipes` -- Complete recipe guide
* :doc:`workflows` -- Integrate recipes with workflows
