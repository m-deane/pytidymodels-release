py-recipes: Feature Engineering
=================================

The ``py_recipes`` package provides **164 preprocessing steps** across **78 step files**, covering
imputation, normalization, encoding, feature engineering, filtering, advanced feature selection,
causal selection, ensemble selection, regime detection, time series, and financial indicators.

Core Classes
------------

.. autoclass:: py_recipes.Recipe
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

.. autofunction:: py_recipes.recipe

Selectors
---------

.. automodule:: py_recipes.selectors
   :members:
   :undoc-members:

.. note::

   **Default-selector policy.** Every value/feature step whose ``columns`` argument is
   omitted defaults to :func:`~py_recipes.selectors.all_numeric_predictors` (the outcome is
   excluded), so a bare ``rec.step_normalize()`` never scales the target — preventing the
   outcome-leak class. To include the outcome (for example, autoregressive lags), pass
   :func:`~py_recipes.selectors.all_numeric` explicitly or name the column, e.g.
   ``rec.step_lag(all_numeric(), lags=[1, 7])``.

   **Univariate auto-detection.** When a predictors-style selection resolves to zero columns
   (a univariate series — only the outcome is numeric), steps automatically fall back to
   :func:`~py_recipes.selectors.all_numeric` and use the outcome, so ``rec.step_lag(lags=[1, 7])``
   builds autoregressive features out of the box on a single series. The fallback only fires when
   there are no numeric predictors, so multivariate leak protection is unchanged. See
   :func:`~py_recipes.selectors.resolve_step_columns`.

Imputation Steps (8)
--------------------

Fill missing values before modeling:

.. automethod:: py_recipes.Recipe.step_impute_median
   :no-index:

.. automethod:: py_recipes.Recipe.step_impute_mean
   :no-index:

.. automethod:: py_recipes.Recipe.step_impute_mode
   :no-index:

.. automethod:: py_recipes.Recipe.step_impute_knn
   :no-index:

.. automethod:: py_recipes.Recipe.step_impute_bag
   :no-index:

.. automethod:: py_recipes.Recipe.step_impute_linear
   :no-index:

``step_impute_roll``
   Rolling-window imputation for time series. The default statistic is
   ``np.nanmedian`` (the same default as R ``recipes::step_impute_roll``).
   ``center=True`` (the default) reads both sides of the gap, so later
   rows enter the fill. ``center=False`` keeps the window on earlier rows.

   Key parameters, from ``Recipe.step_impute_roll``:

   - ``columns``: Columns to impute. ``None`` selects numeric columns that contain NA
   - ``window`` (int, default=5): Window length. The step asks for an odd integer >= 3
   - ``statistic``: ``'mean'``, ``'median'``, ``'max'``, ``'min'``, a callable, or ``None`` for ``np.nanmedian``
   - ``center`` (bool, default=True): Two-sided window when True

   .. code-block:: python

      rec = recipe().step_impute_roll(["sales"], window=7, statistic='median')

``step_impute_mice``
   Multiple Imputation by Chained Equations. Iteratively fits regression
   models to impute each column using all other columns as predictors.
   Produces statistically principled imputations but is computationally
   expensive. Requires ``scikit-learn``.

   Key parameters:

   - ``columns`` (List[str], optional): Columns to impute (default: all numeric NaN columns)
   - ``max_iter`` (int, default=10): Chained-equation iterations
   - ``random_state`` (int, optional): Reproducibility seed

   .. code-block:: python

      rec = recipe().step_impute_mice(max_iter=10, random_state=42)

Normalization Steps (4)
------------------------

Scale numeric features:

.. automethod:: py_recipes.Recipe.step_normalize
   :no-index:

.. automethod:: py_recipes.Recipe.step_range
   :no-index:

.. automethod:: py_recipes.Recipe.step_center
   :no-index:

.. automethod:: py_recipes.Recipe.step_scale
   :no-index:

Encoding Steps (9)
-------------------

Transform categorical and ordinal variables:

.. automethod:: py_recipes.Recipe.step_dummy
   :no-index:

``step_integer``
   Encode nominal/ordinal columns as consecutive integers (label encoding).
   Assigns integer codes based on sort order or first-seen order at prep time.
   Unlike one-hot encoding, tree-based models can use integer codes directly.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to encode

   .. code-block:: python

      rec = recipe().step_integer(["color", "size"])

``step_other``
   Pool infrequent categories into an "other" bucket. Categories appearing
   less frequently than ``threshold`` are replaced with the value in ``other``.
   Prevents high-cardinality categoricals from creating sparse dummy matrices.

   Key parameters:

   - ``columns`` (List[str] or selector): Categorical columns
   - ``threshold`` (float, default=0.05): Minimum frequency fraction (0–1)
   - ``other`` (str, default='other'): Label for the pooled bucket

   .. code-block:: python

      rec = recipe().step_other(["city"], threshold=0.01)

``step_novel``
   Flag category levels not seen in training. Adds an indicator column
   ``{col}_is_novel`` that is 1 when a test-time category was absent from
   training. Helps models detect distributional shift in categoricals.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to monitor for novelty

   .. code-block:: python

      rec = recipe().step_novel(["product_id"])

``step_unknown``
   Replace unseen categories at bake time with a designated sentinel value
   (default ``'__unknown__'``). Works in combination with ``step_novel`` when
   downstream steps require a fixed vocabulary.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to protect
   - ``unknown`` (str, default='__unknown__'): Replacement value

.. automethod:: py_recipes.Recipe.step_target_encode
   :no-index:

``step_quantile_encode``
   Encode categorical variables using target quantile values instead of means.
   Computes the specified quantile of the outcome per category, with Bayesian
   smoothing toward the global quantile. More robust than mean encoding for
   skewed targets.

   Key parameters:

   - ``outcome`` (str): Target/outcome column name
   - ``columns`` (List[str] or selector, optional): Columns to encode
   - ``quantile`` (float, default=0.5): Target quantile, e.g., 0.5 = median encoding
   - ``smoothing`` (float, default=1.0): Shrinkage weight toward global quantile
   - ``handle_unknown`` (str, default='global'): How to handle unseen categories: ``'global'``, ``'nan'``, or ``'raise'``

   .. code-block:: python

      rec = recipe().step_quantile_encode(
          outcome='price',
          columns=['brand', 'color'],
          quantile=0.5,
          smoothing=5.0
      )

``step_woe``
   Weight of Evidence encoding for binary classification. Replaces each category
   level with its WoE value: ``ln(P(event|cat) / P(non_event|cat))``. Requires a
   binary 0/1 outcome. Produces monotonically ordered encodings that logistic
   regression models can use without additional transformations.

   Key parameters:

   - ``outcome`` (str): Binary outcome column (0/1)
   - ``columns`` (List[str] or selector): Columns to encode
   - ``min_samples`` (int, default=1): Minimum samples per category

``step_indicate_na``
   Add a binary indicator column for each missing value pattern. Creates
   ``{col}_na`` columns that are 1 when ``col`` was NaN and 0 otherwise.
   Enables models to learn from the missingness pattern itself.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to create indicators for

   .. code-block:: python

      rec = (recipe()
             .step_indicate_na(["price", "income"])
             .step_impute_median(["price", "income"]))

Feature Engineering Steps (18)
-------------------------------

Create and transform features:

.. automethod:: py_recipes.Recipe.step_poly
   :no-index:

.. automethod:: py_recipes.Recipe.step_interact
   :no-index:

.. automethod:: py_recipes.Recipe.step_ns
   :no-index:

.. automethod:: py_recipes.Recipe.step_bs
   :no-index:

.. automethod:: py_recipes.Recipe.step_harmonic
   :no-index:

``step_harmonic``
   Add harmonic (sine + cosine) basis expansion for a numeric column.
   Useful for modeling smooth periodic patterns (e.g., seasonality).
   Complementary to ``step_fourier`` for time-indexed data; this step
   operates on any numeric column.

   Key parameters:

   - ``columns`` (List[str]): Columns to expand
   - ``degree`` (int, default=1): Number of harmonic pairs (sine+cosine)
   - ``period`` (float, default=1.0): Period length

.. automethod:: py_recipes.Recipe.step_pca
   :no-index:

.. automethod:: py_recipes.Recipe.step_log
   :no-index:

.. automethod:: py_recipes.Recipe.step_sqrt
   :no-index:

.. automethod:: py_recipes.Recipe.step_inverse
   :no-index:

.. automethod:: py_recipes.Recipe.step_mutate
   :no-index:

.. automethod:: py_recipes.Recipe.step_discretize
   :no-index:

.. automethod:: py_recipes.Recipe.step_cut
   :no-index:

``step_percentile``
   Bin a numeric column into quantile-based bins (equal-frequency binning).
   The bin boundaries are computed from training data quantiles, ensuring
   equal numbers of observations in each bin.

   Key parameters:

   - ``columns`` (List[str]): Columns to bin
   - ``num_breaks`` (int, default=100): Number of percentile bins (0-100 scale)

``step_optimal_bin``
   Supervised optimal binning with optional monotonicity constraints.
   Uses CART decision trees or MDLP to find bin boundaries that maximize
   the predictive relationship between each predictor and the outcome.

   Key parameters:

   - ``outcome`` (str): Outcome variable (supervised step)
   - ``columns`` (List[str] or selector, optional): Columns to bin (default: all numeric predictors)
   - ``max_n_bins`` (int, default=5): Maximum bins per variable
   - ``min_bin_size`` (float, default=0.05): Minimum fraction of observations per bin
   - ``monotonic_trend`` (str, optional): ``'ascending'``, ``'descending'``, ``'auto'``, ``'peak'``, ``'valley'``, or ``None``
   - ``strategy`` (str, default='cart'): ``'cart'``, ``'quantile'``, ``'uniform'``, or ``'mdlp'``
   - ``output_type`` (str, default='bin_index'): ``'bin_index'``, ``'woe'``, ``'bin_mean'``, or ``'boundaries'``

   .. code-block:: python

      rec = recipe().step_optimal_bin(
          outcome='target',
          columns=['age', 'income'],
          max_n_bins=5,
          monotonic_trend='auto'
      )

.. automethod:: py_recipes.Recipe.step_boxcox
   :no-index:

.. automethod:: py_recipes.Recipe.step_yeojohnson
   :no-index:

``step_best_normalize``
   Cross-validated automatic selection of the best normalizing transformation
   per column. Tests Yeo-Johnson, Box-Cox, log1p, sqrt, arcsinh, and quantile
   normal transformations, selecting the one that produces the most normal
   distribution (lowest Shapiro-Wilk statistic on a held-out fold).

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to transform (default: all numeric)
   - ``transforms`` (List[str], optional): Which transforms to try (from ``yeo_johnson``, ``box_cox``, ``log1p``, ``sqrt``, ``arcsinh``, ``quantile_normal``, ``identity``). Default: all transforms
   - ``normality_test`` (str, default='shapiro'): Test used to score normality
   - ``cv_folds`` (int, default=5): Folds for cross-validated transform selection
   - ``standardize`` (bool, default=True): Standardize after transformation

   .. code-block:: python

      rec = recipe().step_best_normalize(["price", "income"])

``step_ratio``
   Create ratio features by dividing selected columns by a denominator column.
   Useful for creating proportional features (e.g., revenue/cost = margin).

   Key parameters:

   - ``columns`` (List[str]): Numerator columns
   - ``denom`` (str): Denominator column name

``step_math_features``
   Row-wise aggregations across groups of numeric columns. For each specified
   function, computes the aggregation across the selected columns and adds it
   as a new feature. Supports 'sum', 'mean', 'prod', 'min', 'max', 'std',
   'median', 'range', or custom callables.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to aggregate across
   - ``functions`` (List[str or callable]): Aggregation operations
   - ``drop_original`` (bool, default=False): Drop original columns after
   - ``prefix`` (str, optional): Prefix for new column names
   - ``missing_values`` (str, default='ignore'): ``'ignore'`` (NaN-aware), ``'propagate'``, or ``'raise'``

   .. code-block:: python

      rec = recipe().step_math_features(
          columns=['revenue', 'cost', 'volume'],
          functions=['sum', 'mean', 'range']
      )

``step_relative_features``
   Create ratio, difference, or percentage-change features relative to a
   reference column. For example, compute ``(x - baseline) / baseline`` for
   all selected columns against a baseline column.

   Key parameters:

   - ``columns`` (List[str] or selector): Columns to transform
   - ``reference`` (str): Reference column name
   - ``functions`` (List[str]): ``'ratio'``, ``'difference'``, and/or ``'pct_diff'``
   - ``drop_original`` (bool, default=False): Drop original columns after

   .. code-block:: python

      rec = recipe().step_relative_features(
          columns=['rev_q1', 'rev_q2', 'rev_q3'],
          reference='rev_q4',
          functions=['ratio', 'pct_diff']
      )

``step_breakpoint_dummies``
   Detect structural breakpoints in numeric predictors and create segment
   membership dummy features. Uses PELT or Binary Segmentation (with
   optional ruptures backend) to find changepoints, then creates one-hot
   columns for each segment. Useful for capturing structural regime changes
   as features.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to analyze (default: all numeric predictors)
   - ``method`` (str, default='pelt'): ``'pelt'`` or ``'binseg'``
   - ``penalty`` (float, default=3.0): Penalty for adding a breakpoint
   - ``min_size`` (int, default=10): Minimum segment length

   .. code-block:: python

      rec = recipe().step_breakpoint_dummies(["sales", "prices"], penalty=5.0)

``step_eix``
   Expected Incremental Contribution (EIX) interaction detection. Identifies
   significant feature interactions using Shapley-value-based interaction scores.
   Requires the ``eixpy`` package.

``step_other``
   Pool infrequent categories (see Encoding Steps section above).

Dimensionality Reduction Steps (11)
-------------------------------------

.. automethod:: py_recipes.Recipe.step_pca
   :no-index:

``step_ica``
   Independent Component Analysis. Decomposes numeric features into
   statistically independent components. Useful when features are
   generated by independent latent sources (e.g., signals, sources of
   variation).

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to decompose
   - ``num_comp`` (int, default=2): Number of components to retain
   - ``prefix`` (str, default='ICA'): Prefix for output column names
   - ``drop_original`` (bool, default=True): Drop original columns

   .. code-block:: python

      rec = recipe().step_ica(num_comp=5)

``step_kpca``
   Kernel Principal Component Analysis. Non-linear dimensionality reduction
   using kernel methods. Useful when data lies on a non-linear manifold.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to reduce
   - ``num_comp`` (int, default=2): Number of components
   - ``kernel`` (str, default='rbf'): ``'rbf'``, ``'poly'``, ``'sigmoid'``, ``'cosine'``, or ``'linear'``
   - ``gamma`` (float, optional): Kernel coefficient

   .. code-block:: python

      rec = recipe().step_kpca(num_comp=5, kernel='rbf')

``step_pls``
   Partial Least Squares dimensionality reduction (supervised). Finds latent
   components that maximize covariance between predictors and outcome. More
   predictive than PCA when the outcome is correlated with a few latent
   directions.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to reduce
   - ``outcome`` (str): Outcome column name
   - ``num_comp`` (int, default=2): Number of PLS components
   - ``drop_original`` (bool, default=True): Drop original columns

   .. code-block:: python

      rec = recipe().step_pls(outcome='target', num_comp=5)

``step_scaled_pca``
   Supervised PCA with predictive scaling (Bair et al. 2006). Rescales each
   predictor by its regression coefficient onto the outcome before PCA,
   giving higher weight to predictors with stronger linear relationships.
   More predictive than standard PCA.

   Key parameters:

   - ``outcome`` (str): Outcome column name
   - ``columns`` (List[str] or selector, optional): Columns to reduce
   - ``n_components`` (int, default=5): Components to retain
   - ``scale_method`` (str, default='ols'): ``'ols'``, ``'ridge'``, ``'correlation'``, or ``'abs_correlation'``
   - ``standardize`` (bool, default=True): Standardize before scaling and PCA
   - ``prefix`` (str, default='SPCA'): Output column name prefix

   .. code-block:: python

      rec = recipe().step_scaled_pca(outcome='target', n_components=5)

``step_fpca``
   Functional PCA for windowed/panel time series features. Treats a set of
   ordered columns (e.g., lag_1 through lag_24) as a single functional
   observation and extracts principal component scores capturing dominant
   patterns across the window.

   Key parameters:

   - ``columns`` (List[str]): Ordered columns representing the functional observation
   - ``n_components`` (int, default=3): Number of functional PCs to retain
   - ``smooth`` (bool, default=True): Apply B-spline smoothing before FPCA
   - ``n_basis`` (int, default=15): Number of B-spline basis functions
   - ``prefix`` (str, default='FPCA'): Output column name prefix
   - ``drop_original`` (bool, default=True): Drop original window columns

   .. code-block:: python

      # After step_lag, reduce many lags to functional PCs
      rec = (recipe()
             .step_lag(["sales"], lags=list(range(1, 25)))
             .step_fpca(columns=[f"sales_lag_{i}" for i in range(1, 25)], n_components=4))

``step_sir``
   Sliced Inverse Regression (SIR) for supervised dimension reduction.
   Projects predictors onto a central subspace that retains all outcome-relevant
   variation. Unlike PCA, uses the outcome to guide the projection.

   Key parameters:

   - ``outcome`` (str): Outcome column name
   - ``columns`` (List[str] or selector, optional): Columns to project
   - ``n_directions`` (int, default=2): Central subspace directions to retain
   - ``n_slices`` (int, default=10): Number of slices for inverse regression
   - ``standardize`` (bool, default=True): Standardize before computing directions
   - ``prefix`` (str, default='SIR'): Output column name prefix

   .. code-block:: python

      rec = recipe().step_sir(outcome='target', n_directions=3)

``step_vmd``
   Variational Mode Decomposition. Decomposes a time series into band-limited
   intrinsic mode functions (IMFs) using the ADMM algorithm in the frequency
   domain. Useful for multi-scale time series feature extraction — each IMF
   captures oscillations at a different frequency band.

   Key parameters:

   - ``columns`` (List[str]): Time series columns to decompose
   - ``K`` (int, default=3): Number of IMFs to extract
   - ``alpha`` (float, default=2000.0): Bandwidth constraint (higher = narrower modes)
   - ``tau`` (float, default=0.0): Noise tolerance
   - ``drop_original`` (bool, default=True): Drop original columns
   - ``prefix`` (str, default='VMD'): Prefix for mode column names

   .. code-block:: python

      rec = recipe().step_vmd(["price"], K=4)

``step_spectral``
   FFT-based frequency-domain features for time series columns.

   - ``fft_coefficients`` (int, default=10): Number of leading FFT coefficients to retain
   - ``include_phase`` (bool, default=False): Emit phase alongside magnitude
   - ``welch_psd`` (bool, default=True): Add Welch power-spectral-density features
   - ``spectral_entropy`` (bool, default=True): Add spectral entropy
   - ``dominant_frequencies`` (int, default=3): Number of dominant frequencies to extract

``step_wavelet``
   Multi-scale discrete wavelet decomposition coefficients (requires ``PyWavelets``/``pywt``).

   - ``wavelet`` (str, default='db4'): Mother wavelet
   - ``level`` (int, default=4): Decomposition level
   - ``features`` (list, optional): Coefficient statistics to emit (default: standard set)

``step_tsfresh``
   Automated time-series feature extraction via the ``tsfresh`` library (requires ``tsfresh``).

   - ``feature_set`` (str, default='efficient'): ``'minimal'`` | ``'efficient'`` | ``'comprehensive'``
   - ``select_features`` (bool, default=True): FDR-controlled relevance filtering against ``outcome``
   - ``outcome`` (str, optional): Target column for supervised feature selection
   - ``fdr_level`` (float, default=0.05): FDR threshold when ``select_features=True``

Filtering Steps (10)
---------------------

Remove or flag problematic columns:

.. note::

   ``step_corr()`` has been removed. Use :func:`step_select_corr` instead:

   .. code-block:: python

      rec = recipe().step_select_corr("y", threshold=0.9, method="multicollinearity")

``step_zv``
   Remove zero-variance columns. Columns where all values are identical
   contribute no information to models. Slightly less aggressive than
   ``step_nzv`` — only removes columns with exactly zero variance.

   .. code-block:: python

      rec = recipe().step_zv()

.. automethod:: py_recipes.Recipe.step_nzv
   :no-index:

``step_lincomb``
   Detect and remove exact linear combinations among numeric columns.
   Uses QR decomposition to find columns that are exact linear combinations
   of other columns (rank-deficient). Useful before fitting models that
   require full-rank matrices.

   .. code-block:: python

      rec = recipe().step_lincomb()

.. automethod:: py_recipes.Recipe.step_filter_missing
   :no-index:

``step_outlier``
   Detect and optionally remove or clip outliers using IQR or Z-score methods.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to check
   - ``method`` (str, default='iqr'): ``'iqr'`` or ``'zscore'``
   - ``threshold`` (float, default=1.5): IQR multiplier or Z-score threshold
   - ``strategy`` (str, default='flag'): ``'flag'``, ``'remove'``, ``'cap'``, or ``'impute'``

   .. code-block:: python

      rec = recipe().step_outlier(["price"], method='iqr', strategy='cap')

``step_winsorizer``
   Winsorize numeric features — clip extreme values at specified quantile
   boundaries. Less aggressive than removal; preserves all rows while
   capping outliers.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to winsorize
   - ``capping_method`` (str, default='iqr'): ``'iqr'``, ``'gaussian'``, or ``'quantiles'``
   - ``tail`` (str, default='both'): ``'right'``, ``'left'``, or ``'both'``
   - ``fold`` (float, default=1.5): IQR multiplier or number of standard deviations
   - ``quantiles`` (tuple, optional): ``(lower, upper)`` quantiles — used when ``capping_method='quantiles'``

   .. code-block:: python

      rec = recipe().step_winsorizer(capping_method='quantiles', quantiles=(0.01, 0.99))

``step_outlier_trimmer``
   Remove rows where any selected column exceeds a quantile boundary.
   Uses feature_engine's ``OutlierTrimmer``. Requires ``feature-engine``.

``step_select_smart_corr``
   Smart correlation filter from feature_engine. Removes highly correlated
   features while keeping the one with the highest correlation to the outcome.
   Requires ``feature-engine``.

``step_select_psi``
   Population Stability Index filter. Removes features whose distribution
   has shifted significantly between training and reference data.
   Requires ``feature-engine``.

.. automethod:: py_recipes.Recipe.step_select
   :no-index:

.. automethod:: py_recipes.Recipe.step_rm
   :no-index:

Row Operations (1)
------------------

``step_naomit``
   Drop rows that contain any NaN value after all other preprocessing steps.
   Should be the last step in a time series recipe to remove rows made NaN
   by lag/diff/rolling operations.

   .. code-block:: python

      rec = (recipe()
             .step_lag(["sales"], lags=[1, 7])
             .step_naomit())

Supervised Filtering Steps (5)
--------------------------------

Filter features using statistical tests against the outcome:

``step_filter_anova``
   ANOVA F-test filter. Keeps features with F-statistic p-value below
   ``threshold``. Fast univariate filter for regression and classification.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, optional): P-value threshold (default: auto top_n)
   - ``top_n`` (int, optional): Keep top N features by F-score

   .. code-block:: python

      rec = recipe().step_filter_anova(outcome='target', top_n=20)

``step_filter_rf_importance``
   Random Forest feature importance filter. Fits a quick RF model and keeps
   features above an importance threshold or the top N features.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, optional): Minimum importance
   - ``top_n`` (int, optional): Keep top N features
   - ``n_estimators`` (int, default=100): RF trees to use

   .. code-block:: python

      rec = recipe().step_filter_rf_importance(outcome='target', top_n=20)

``step_filter_mutual_info``
   Mutual information filter. Measures non-linear dependence between each
   feature and the outcome. Threshold-free and distribution-free.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, optional): Minimum MI score
   - ``top_n`` (int, optional): Keep top N features

``step_filter_roc_auc``
   ROC-AUC filter for classification. Keeps features with individual ROC-AUC
   above threshold (for binary classification tasks).

   Key parameters:

   - ``outcome`` (str): Binary outcome variable
   - ``threshold`` (float, default=0.55): Minimum ROC-AUC

``step_filter_chisq``
   Chi-squared independence test filter. For categorical predictors against
   a categorical outcome. Keeps features with chi-squared p-value below threshold.

   Key parameters:

   - ``outcome`` (str): Categorical outcome variable
   - ``threshold`` (float, default=0.05): P-value threshold

Feature Selection Steps (21)
------------------------------

Supervised and unsupervised feature selection:

``step_vif``
   Iteratively remove features with high Variance Inflation Factor (VIF).
   VIF measures multicollinearity; features with VIF > threshold are removed
   until all remaining features are below the threshold.

   Key parameters:

   - ``threshold`` (float, default=10.0): VIF threshold
   - ``columns`` (selector, optional): Columns to check
   - ``outcome`` (str, optional): Outcome variable (excluded from VIF)

   .. code-block:: python

      rec = recipe().step_vif(threshold=10.0, outcome='target')

``step_pvalue``
   Select features based on p-values from OLS or logistic regression, with
   optional FDR correction for multiple comparisons.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, default=0.05): Adjusted p-value threshold
   - ``model_type`` (str, default='auto'): ``'auto'``, ``'linear'``, or ``'logistic'``
   - ``fdr_method`` (str or None, default=``'by'``): FDR correction — ``'by'`` (Benjamini-Yekutieli, **default**, valid under arbitrary dependence), ``'bh'`` (Benjamini-Hochberg, deprecated), or ``None`` (no correction)

   .. code-block:: python

      # Default: BY-FDR correction
      rec = recipe().step_pvalue(outcome='target', threshold=0.05)

      # No FDR correction
      rec = recipe().step_pvalue(outcome='target', threshold=0.05, fdr_method=None)

``step_vip``
   Variable Importance in Projection (VIP) from PLS. Computes VIP scores and
   keeps features with VIP > threshold. VIP > 1.0 is the conventional cutoff.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, default=1.0): VIP threshold
   - ``num_comp`` (int, default=2): PLS components to use

   .. code-block:: python

      rec = recipe().step_vip(outcome='target', threshold=1.0)

``step_boruta``
   Boruta all-relevant feature selection. Creates shadow (permuted) features
   and compares real feature importance to the maximum shadow importance.
   Identifies all features that are more important than chance.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``max_iter`` (int, default=100): Iterations
   - ``alpha`` (float, default=0.05): P-value threshold
   - ``random_state`` (int, optional): Seed for reproducibility

   .. code-block:: python

      rec = recipe().step_boruta(outcome='target', max_iter=100)

``step_rfe``
   Recursive Feature Elimination. Repeatedly fits a model, removes the
   least important feature, and repeats until the desired count is reached.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``n_features`` (int, optional): Target feature count (default: half)
   - ``step`` (int, default=1): Features to remove per iteration
   - ``estimator``: sklearn estimator (default: auto-detected)

   .. code-block:: python

      rec = recipe().step_rfe(outcome='target', n_features=10)

``step_mrmr``
   Minimum Redundancy Maximum Relevance feature selection. Jointly optimizes
   feature relevance to the outcome and decorrelation between features.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``columns`` (selector, optional): Candidate columns
   - ``n_features`` (int or float, default=10): Number of features (float = fraction)
   - ``relevance_method`` (str, default='f_regression'): ``'f_regression'``, ``'mutual_info'``, or ``'correlation'``
   - ``redundancy_method`` (str, default='correlation'): ``'correlation'`` or ``'mutual_info'``
   - ``scheme`` (str, default='MID'): ``'MID'`` (relevance minus redundancy) or ``'MIQ'`` (quotient)

   .. code-block:: python

      rec = recipe().step_mrmr(outcome='target', n_features=10, scheme='MID')

.. automethod:: py_recipes.Recipe.step_select_shap
   :no-index:

.. automethod:: py_recipes.Recipe.step_select_permutation
   :no-index:

``step_select_corr``
   Select features by absolute correlation with the outcome. Simple but
   effective baseline filter; removes features with correlation below threshold.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, default=0.1): Minimum absolute correlation

``step_select_stepwise``
   Forward/backward/both-direction stepwise selection by AIC or BIC.
   Computationally expensive for large feature sets; best for p < 50.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``direction`` (str, default='both'): ``'forward'``, ``'backward'``, or ``'both'``
   - ``criterion`` (str, default='aic'): ``'aic'`` or ``'bic'``

``step_select_stability``
   Stability selection with bootstrap. Repeatedly fits Lasso on bootstrap
   subsamples and selects features that are selected in ≥ ``stability_threshold``
   fraction of runs.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``n_bootstrap`` (int, default=50): Bootstrap iterations
   - ``stability_threshold`` (float, default=0.6): Selection frequency threshold
   - ``top_n`` (int, optional): Final feature count

``step_select_lofo``
   Leave-One-Feature-Out importance. Measures each feature's contribution by
   comparing model performance with and without it. Supports embargo (gap rows
   at fold boundaries) and feature groups for joint cluster evaluation.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``top_n`` (int, optional): Features to keep
   - ``cv_folds`` (int, default=5): Cross-validation folds
   - ``cv_type`` (str, default=``'timeseries'``): CV type
   - ``embargo`` (int, default=0): Rows to drop at each fold boundary to prevent autocorrelation leakage
   - ``feature_groups`` (dict or None): Group correlated features for joint LOFO evaluation; group importance split equally among members

``step_select_probe``
   Probe method for feature selection. Adds random noise features and selects
   real features that score better than the best noise feature.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``n_probes`` (int, default=10): Number of noise probe features
   - ``top_n`` (int, optional): Maximum features to keep

``step_splitwise``
   Splitwise feature selection based on regime-conditional importance.
   Selects features that are stable across data splits/regimes.

``step_dt_pred_features``
   Supervised feature generation using shallow decision tree predictions.
   Fits shallow trees on groups of input variables against the outcome,
   using predictions as new features. Captures nonlinear interactions.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``columns`` (List[str] or selector, optional): Input columns (default: all numeric predictors)
   - ``variables_per_tree`` (int or 'all', default='all'): Variables per tree
   - ``max_depth`` (int, default=3): Tree depth
   - ``min_samples_leaf`` (int, default=20): Minimum leaf size
   - ``task`` (str, default='regression'): ``'regression'`` or ``'classification'``
   - ``n_trees`` (int, default=1): Number of trees to fit

   .. code-block:: python

      rec = recipe().step_dt_pred_features(
          outcome='target',
          variables_per_tree=3,
          max_depth=3,
          n_trees=5
      )

``step_select_block_permutation``
   Block permutation importance for time series. Shuffles contiguous blocks
   of rows (not individual rows) to preserve autocorrelation structure during
   permutation. Supports grouped permutation, BY-FDR control, and stability
   assessment.

   Key parameters:

   - ``outcome`` (str, **required**): Outcome variable — extracted from the full DataFrame passed to ``prep()``
   - ``n_features_to_select`` (int, optional): Keep exactly this many features or groups
   - ``block_size`` (int or ``'auto'``, default=20): Contiguous block size; ``'auto'`` uses ``arch``
   - ``n_repeats`` (int, default=5): Permutation repeats per feature or group
   - ``fdr_method`` (str or None, default=``'by'``): FDR correction — ``'by'`` (BY, default), ``'bh'``, or ``None``
   - ``alpha`` (float, default=0.10): FDR significance level
   - ``feature_groups`` (dict, ``'auto'``, or None): Joint group permutation; ``'auto'`` triggers Spearman auto-clustering
   - ``cv_splitter``: sklearn CV splitter for per-fold stability analysis
   - ``random_state`` (int, optional): Seed

``step_select_purged_background_shap``
   Purged background SHAP importance. Computes SHAP values using a
   time-purged background dataset to prevent look-ahead contamination.
   Supports TreeExplainer and PartitionExplainer (Owen values).

   Requires: ``pip install shap``

   Key parameters:

   - ``outcome`` (str, **required**): Outcome variable
   - ``estimator``: sklearn estimator (default: RandomForestRegressor)
   - ``top_n`` (int, optional): Features to keep by mean |SHAP|
   - ``embargo_periods`` (int, default=5): Rows removed from background to prevent temporal leakage
   - ``feature_perturbation`` (str, default=``'interventional'``): ``'interventional'`` or ``'tree_path_dependent'``; ``'auto'`` forbidden
   - ``use_partition_explainer`` (bool, default=False): Use ``shap.PartitionExplainer`` (Owen values) instead of TreeExplainer

``step_select_sage``
   SAGE (Shapley Additive Global importancE) feature selection. Model-agnostic
   marginal imputer correctly handles correlated features by sampling from
   marginal (not conditional) distributions.

   Requires: ``pip install sage-importance``

   Key parameters:

   - ``outcome`` (str, **required**): Outcome variable
   - ``estimator``: sklearn estimator (default: RandomForestRegressor)
   - ``loss`` (str, default=``'mse'``): ``'mse'`` or ``'cross_entropy'``
   - ``n_background`` (int, default=256): Background dataset size
   - ``n_permutations`` (int, default=512): Permutations for SAGE estimation
   - ``top_n`` (int, optional): Features to keep
   - ``embargo_rows`` (int, default=0): Boundary rows removed to prevent temporal leakage
   - ``feature_groups`` (dict or None): Group features for joint SAGE evaluation

``step_select_fold_aware_importance``
   Leak-free random forest importance with three guard modes: holdout, embargo,
   and none. When FoldContext carries an ``as_of_date``, the holdout boundary
   aligns to the vintage date.

   Key parameters:

   - ``top_n`` (int, optional): Keep top N features
   - ``guard`` (str, default=``'holdout'``): Leakage guard — ``'holdout'``, ``'embargo'``, or ``'none'``
   - ``holdout_frac`` (float, default=0.2): Holdout fraction
   - ``embargo_periods`` (int, default=5): Gap periods for embargo guard

``step_select_hsic_lasso``
   HSIC Lasso feature selection — nonlinear dependencies via Hilbert-Schmidt
   Independence Criterion. Detects nonlinear relationships missed by
   correlation-based methods.

   Requires: ``pip install -e ".[hsic]"``

   Key parameters:

   - ``n_features`` (int, default=10): Features to select
   - ``B`` (int, default=0): Block size for scalable HSIC (0 = full)
   - ``kernel`` (str, default=``'Gaussian'``): ``'Gaussian'`` or ``'Delta'``

``step_select_knockoff``
   FDR-controlled knockoff feature selection. Provides statistical guarantees
   on the false positive rate via model-X knockoffs.

   Requires: ``pip install -e ".[knockoff]"``

   Key parameters:

   - ``fdr_level`` (float, default=0.1): Target false discovery rate
   - ``ko_type`` (str, default=``'gaussian'``): ``'gaussian'`` or ``'sdp'``
   - ``statistic`` (str, default=``'lasso'``): ``'lasso'``, ``'ridge'``, or ``'dlasso'``

``step_select_grouped``
   Two-phase panel feature selection. Phase 1 pools all groups; Phase 2
   prunes features uninformative for individual groups.

   Key parameters:

   - ``group_col`` (str): Panel group column (always preserved in output)
   - ``top_n`` (int, optional): Global features to keep
   - ``pool_mode`` (str, default=``'pooled_then_prune'``): Pooling strategy

``step_select_autocorr_filter``
   Filter features based on autocorrelation with the target. Removes features
   whose lag-correlation with the outcome exceeds threshold.

   Key parameters:

   - ``lags`` (list, default=[1,2,3]): Lags to test
   - ``threshold`` (float, default=0.5): Autocorrelation threshold

``step_select_ts_stability``
   Stability-based selection across rolling time windows. Wraps any base
   selection step and keeps features selected in ≥ frequency_threshold
   fraction of windows.

   Key parameters:

   - ``base_step``: Base selection step to wrap
   - ``frequency_threshold`` (float, default=0.7): Minimum selection frequency
   - ``n_splits`` (int, default=5): Rolling windows

``step_select_domain_constraints``
   Hard constraint enforcement on feature sets. Guarantees must-keep features
   are retained and forbidden features are removed. Optionally validates
   monotonicity. Does NOT require outcome — works in unsupervised recipes.

   Key parameters:

   - ``must_keep`` (List[str], optional): Always retained
   - ``forbidden`` (List[str], optional): Always removed
   - ``monotonicity`` (dict, optional): ``{feature: 'positive'|'negative'}``
   - ``on_violation`` (str, default=``'remove'``): ``'remove'``, ``'warn'``, or ``'error'``

``step_select_for_model``
   Model-type-aware routing to the appropriate selection strategy.
   Tree → RF importance; Linear → VIF; TS → ADF; Neural → F-regression.

   Key parameters:

   - ``outcome`` (str, **required**): Outcome variable
   - ``model_type`` (str): ``'tree'``, ``'linear'``, ``'ts'``, ``'neural'``, or ``'unknown'``
   - ``top_n`` (int, optional): Features to keep
   - ``vif_threshold`` (float, default=5.0): VIF threshold for the linear path
   - ``adf_p_threshold`` (float, default=0.05): ADF p-value threshold for the time-series path
   - ``estimator`` (sklearn estimator or parsnip ModelSpec, optional): Override for the tree-importance path; defaults to ``RandomForestRegressor``

``step_select_lasso``
   Lasso (L1) feature selection. Uses Lasso regression to select features
   with non-zero coefficients.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``alpha`` (float, default=0.01): Lasso regularization strength

``step_select_ridge``
   Ridge-ranked feature selection. Fits Ridge regression and selects features
   by coefficient magnitude.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``alpha`` (float, default=1.0): Ridge regularization strength
   - ``top_n`` (int, optional): Features to select

``step_select_elastic_net``
   ElasticNet feature selection. Combines L1 and L2 penalties.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``alpha`` (float, default=0.01): Regularization strength
   - ``l1_ratio`` (float, default=0.5): L1 vs L2 mix

``step_select_univariate``
   Univariate statistical test feature selection. Wrapper around sklearn's
   ``SelectKBest`` and ``SelectPercentile``.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``score_func`` (str, default='f_regression'): Scoring function
   - ``top_n`` (int, optional): Features to keep

``step_select_variance_threshold``
   Keep features with variance above a threshold. Unsupervised; does not
   require an outcome variable.

   Key parameters:

   - ``threshold`` (float, default=0.0): Minimum variance

``step_select_stationary``
   Keep features that pass a stationarity test. Filters non-stationary
   features to prevent spurious correlations in time series models.

   Key parameters:

   - ``test`` (str, default='adf'): ``'adf'`` or ``'kpss'``
   - ``alpha`` (float, default=0.05): Stationarity test significance level

``step_select_cointegration``
   Keep features cointegrated with the outcome. Useful when modeling
   non-stationary series where long-run relationships matter.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``alpha`` (float, default=0.05): Cointegration test significance level

``step_select_seasonal``
   Keep features with significant seasonality. Uses decomposition to
   measure seasonal strength and removes features with low seasonal
   signal.

   Key parameters:

   - ``seasonal_period`` (int): Expected seasonal period
   - ``min_strength`` (float, default=0.4): Minimum seasonal strength

Ensemble Selection Steps (6)
------------------------------

Combine multiple selection methods for robust feature sets:

``step_select_ensemble``
   Aggregate multiple feature selection methods via voting or rank aggregation.
   Provides more robust selection than any single method.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``methods`` (List[str], default=['lasso', 'rf_importance', 'mutual_info']): Methods to combine. Options: ``'lasso'``, ``'ridge'``, ``'elastic_net'``, ``'rf_importance'``, ``'mutual_info'``, ``'correlation'``, ``'anova'``, ``'variance'``
   - ``aggregation`` (str, default='voting'): ``'voting'``, ``'rank_sum'``, ``'borda'``, ``'intersection'``, or ``'union'``
   - ``min_votes`` (int, optional): Minimum methods that must select a feature (for 'voting')
   - ``top_n`` (int, optional): Final feature count
   - ``features_per_method`` (int or float, optional): Features to consider per method

   .. code-block:: python

      rec = recipe().step_select_ensemble(
          outcome='target',
          methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
          aggregation='voting',
          top_n=15
      )

``step_select_consensus_boruta``
   Consensus Boruta runs Boruta multiple times with different random seeds
   and selects features that are confirmed in a majority of runs. More
   conservative and stable than single-run Boruta.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``n_runs`` (int, default=5): Number of Boruta runs
   - ``consensus_threshold`` (float, default=0.6): Fraction of runs that must confirm feature

``step_select_monotonic``
   Select features with a monotonic relationship to the outcome
   (measured by Spearman correlation). Ensures feature interpretability
   for stakeholder-facing models.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``threshold`` (float, default=0.5): Minimum absolute Spearman correlation
   - ``direction`` (str, default='any'): ``'any'``, ``'positive'``, or ``'negative'``
   - ``top_n`` (int, optional): Keep top N features by monotonicity strength
   - ``test_significance`` (bool, default=True): Also filter by statistical significance
   - ``alpha`` (float, default=0.05): Significance level

   .. code-block:: python

      rec = recipe().step_select_monotonic(
          outcome='target',
          threshold=0.3,
          direction='positive'
      )

``step_select_screening``
   Two-stage selection for large feature sets (p >> n). First applies a
   fast univariate screen to reduce to ``screening_top_n`` features, then
   applies an expensive multivariate method for final selection.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``screening_method`` (str, default='correlation'): Fast screen: ``'correlation'``, ``'mutual_info'``, ``'variance'``, or ``'anova'``
   - ``screening_top_n`` (int, default=100): Features after screening
   - ``refined_method`` (str, default='lasso'): Refined selection: ``'lasso'``, ``'rf_importance'``, ``'boruta'``, or ``'rfe'``
   - ``refined_top_n`` (int, optional): Final feature count

   .. code-block:: python

      # For wide data: screen 500 → Lasso refine → top 20
      rec = recipe().step_select_screening(
          outcome='target',
          screening_method='mutual_info',
          screening_top_n=100,
          refined_method='lasso',
          refined_top_n=20
      )

``step_select_aggregator``
   Meta-step that combines already-prepared selection steps. Takes a list
   of prepared step objects and aggregates their ``_selected_features`` using
   voting, intersection, union, or weighted voting.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``steps`` (List[Any]): Prepared selection steps with ``_selected_features``
   - ``aggregation`` (str, default='voting'): ``'voting'``, ``'intersection'``, ``'union'``, or ``'weighted'``
   - ``weights`` (List[float], optional): Per-step weights (for 'weighted')
   - ``top_n`` (int, optional): Final feature count

   .. code-block:: python

      # Combine custom pre-fitted steps
      s1 = StepSelectLasso(outcome='y').prep(train_data)
      s2 = StepBoruta(outcome='y').prep(train_data)
      rec = recipe().step_select_aggregator(
          outcome='y',
          steps=[s1, s2],
          aggregation='intersection'
      )

``step_select_regime_aware``
   Regime-switching feature selection for non-stationary time series.
   Detects regimes (HMM, kmeans, volatility, or trend) and selects features
   important within each regime.

   Key parameters:

   - ``outcome`` (str): Outcome variable
   - ``n_regimes`` (int, default=2): Number of regimes
   - ``regime_method`` (str, default='kmeans'): ``'hmm'``, ``'kmeans'``, ``'volatility'``, or ``'trend'``
   - ``selection_method`` (str, default='rf_importance'): Within-regime method
   - ``top_n_per_regime`` (int, default=10): Features per regime
   - ``aggregate`` (bool, default=True): Aggregate across regimes

   .. code-block:: python

      rec = recipe().step_select_regime_aware(
          outcome='returns',
          n_regimes=3,
          regime_method='hmm',
          top_n_per_regime=10
      )

Causal Selection Steps (3)
---------------------------

Select features with causal relationships to the outcome:

.. automethod:: py_recipes.Recipe.step_select_pcmci
   :no-index:

.. automethod:: py_recipes.Recipe.step_select_varlingam
   :no-index:

``step_select_granger``
   Select features that Granger-cause the outcome. Tests whether past values
   of each feature help predict the outcome beyond the outcome's own history.
   Supports bidirectional and instantaneous causality testing.

   Key parameters:

   - ``outcome`` (str): Outcome variable (time series)
   - ``max_lag`` (int, default=5): Maximum lags to test
   - ``test`` (str, default='ssr_ftest'): ``'ssr_ftest'``, ``'ssr_chi2test'``, ``'lrtest'``, or ``'params_ftest'``
   - ``alpha`` (float, default=0.05): Significance level
   - ``bidirectional`` (bool, default=False): Also test reverse causality
   - ``require_unidirectional`` (bool, default=False): Select only features that cause outcome but are not caused by it
   - ``test_instantaneous`` (bool, default=False): Test contemporaneous causality
   - ``optimal_lag`` (bool, default=False): Use AIC/BIC to select optimal lag per feature
   - ``columns`` (selector, optional): Candidate columns

   .. code-block:: python

      rec = recipe().step_select_granger(
          outcome='gdp',
          max_lag=4,
          alpha=0.05,
          bidirectional=True
      )

Genetic Algorithm Selection (1)
---------------------------------

.. automethod:: py_recipes.Recipe.step_select_genetic_algorithm
   :no-index:

Regime Detection Steps (1)
---------------------------

``step_detect_regime``
   Changepoint/regime detection using the ``ruptures`` library.
   Adds binary regime indicator columns marking structural breaks in a time series.

   Key parameters:

   - ``columns`` (List[str]): Time series columns to analyze
   - ``method`` (str, default='pelt'): ``'pelt'``, ``'binseg'``, or ``'window'``
   - ``penalty`` (float, default=3.0): Penalty for adding a changepoint
   - ``model`` (str, default='rbf'): Cost model: ``'rbf'``, ``'l2'``, ``'l1'``, ``'normal'``

   Requires ``pip install ruptures``.

   .. code-block:: python

      rec = (recipe()
             .step_detect_regime(
                 columns=["sales"],
                 method="pelt",
                 penalty=3.0
             ))

Time Series Steps (16)
-----------------------

Feature engineering for temporal data:

.. automethod:: py_recipes.Recipe.step_lag
   :no-index:

``step_lead``
   Create lead (future) features by shifting values backward in time.
   Only valid for training data; should not be used when forecasting
   without known future values.

   Key parameters:

   - ``columns`` (List[str]): Columns to shift
   - ``leads`` (List[int]): Lead periods (e.g., ``[1, 7]`` creates 1-step and 7-step leads)

   .. code-block:: python

      rec = recipe().step_lead(["price"], leads=[1, 3])

.. automethod:: py_recipes.Recipe.step_diff
   :no-index:

``step_pct_change``
   Compute percentage change between consecutive observations.
   Equivalent to ``(x_t - x_{t-1}) / x_{t-1}`` and useful for returns,
   growth rates, and momentum features.

   Key parameters:

   - ``columns`` (List[str]): Columns to transform
   - ``periods`` (int, default=1): Lag for the denominator

   .. code-block:: python

      rec = recipe().step_pct_change(["price"], periods=1)

``step_rolling``
   Compute rolling window statistics. Creates ``{col}_rolling_{stat}_{window}``
   columns. Uses ``closed='left'`` by default to prevent data leakage.

   Key parameters:

   - ``columns`` (List[str]): Columns to aggregate
   - ``window`` (int): Rolling window size
   - ``statistics`` (List[str]): ``'mean'``, ``'std'``, ``'min'``, ``'max'``, ``'median'``, ``'sum'``, ``'skew'``
   - ``closed`` (str, default='left'): ``'left'`` (excludes current), ``'right'``, ``'both'``, or ``'neither'``

   .. code-block:: python

      rec = recipe().step_rolling(
          ["sales"],
          window=7,
          statistics=["mean", "std"],
          closed='left'   # data-leakage safe default
      )

``step_expanding``
   Compute expanding window statistics (cumulative). Uses ``exclude_current=True``
   by default to prevent data leakage.

   Key parameters:

   - ``columns`` (List[str]): Columns to aggregate
   - ``statistics`` (List[str]): ``'mean'``, ``'std'``, ``'min'``, ``'max'``, ``'sum'``
   - ``exclude_current`` (bool, default=True): Exclude current observation

   .. code-block:: python

      rec = recipe().step_expanding(
          ["sales"],
          statistics=["mean", "std"]
      )

``step_ewm``
   Exponentially weighted moving statistics. Creates features that weight
   recent observations more heavily than older ones.

   Key parameters:

   - ``columns`` (List[str]): Columns to aggregate
   - ``statistics`` (List[str], default=["mean"]): ``'mean'``, ``'std'``, ``'var'``
   - ``alpha`` (float, optional): Smoothing factor (0–1). Alternative to ``span``/``com``
   - ``span`` (float, optional): Span for decay computation (alternative to ``alpha``)
   - ``halflife`` (float, optional): Half-life for decay (alternative to ``alpha``)

   .. code-block:: python

      rec = recipe().step_ewm(["sales"], statistics=["mean", "std"], span=7)

.. automethod:: py_recipes.Recipe.step_date
   :no-index:

.. automethod:: py_recipes.Recipe.step_timeseries_signature
   :no-index:

``step_fourier``
   Add Fourier sine/cosine terms for seasonal patterns. Creates
   ``{col}_sin_{k}`` and ``{col}_cos_{k}`` columns.

   Key parameters:

   - ``columns`` (List[str]): Date columns
   - ``period`` (int or float): Seasonal period (e.g., 12 for monthly, 52 for weekly)
   - ``K`` (int, default=1): Number of harmonics (Fourier order)

   .. code-block:: python

      rec = recipe().step_fourier(["date"], period=12, K=3)

``step_holiday``
   Add binary holiday indicator features from a date column. Supports
   country-specific holiday calendars via ``holidays`` package.

   Key parameters:

   - ``date_column`` (str): Date column name
   - ``country`` (str, default='US'): Country code for holiday calendar
   - ``holidays`` (List[str], optional): Specific holidays to include (None = all major holidays)

   .. code-block:: python

      rec = recipe().step_holiday("date", country="US")

``step_cyclic_encode``
   Encode a numeric column with cyclic sine/cosine features. Useful for
   periodic variables like hour-of-day, month, day-of-week where the
   start and end of the period should be equidistant.

   Key parameters:

   - ``columns`` (List[str]): Columns to encode
   - ``period`` (float): Full cycle period (e.g., 24 for hours, 12 for months)

``step_stationary``
   Test each column for stationarity and apply a differencing transform
   if non-stationary.

   Key parameters:

   - ``columns`` (List[str] or selector, optional): Columns to test
   - ``test`` (str, default='adf'): ``'adf'``, ``'kpss'``, or ``'both'``
   - ``alpha`` (float, default=0.05): Significance level
   - ``max_diff`` (int, default=2): Maximum differencing order

   .. code-block:: python

      rec = recipe().step_stationary(["gdp", "cpi"], test="adf")

``step_deseasonalize``
   Remove seasonal component from a time series using STL decomposition
   or moving-average decomposition.

   Key parameters:

   - ``columns`` (List[str]): Columns to deseasonalize
   - ``period`` (int): Seasonal period
   - ``method`` (str, default='stl'): ``'stl'`` or ``'ma'``

``step_detrend``
   Remove a deterministic trend from a time series. Supports linear,
   polynomial, and Hodrick-Prescott filter detrending.

   Key parameters:

   - ``columns`` (List[str]): Columns to detrend
   - ``method`` (str, default='linear'): ``'linear'``, ``'poly'``, or ``'hp'``
   - ``degree`` (int, default=1): Polynomial degree (if ``method='poly'``)

``step_clean_anomalies``
   Detect and interpolate anomalous values in time series using IQR or
   seasonal-decomposition methods.

   Key parameters:

   - ``columns`` (List[str]): Columns to clean
   - ``method`` (str, default='iqr'): Detection method
   - ``replace_with`` (str, default='interpolate'): ``'interpolate'``, ``'median'``, or ``'na'``

``step_best_lag``
   Automatically select the most predictive lag for each column based on
   cross-correlation with the outcome.

   Key parameters:

   - ``columns`` (List[str]): Columns to find best lag for
   - ``outcome`` (str): Outcome variable
   - ``max_lag`` (int, default=14): Maximum lag to test

``step_h_stat``
   Hurst exponent and related statistics for time series features.
   Measures long-range memory/persistence in time series.

``step_lag_auto``
   Information-criterion automatic lag-order selection (supervised).

   - ``outcome`` (str): Target column the lags are scored against
   - ``max_lag`` (int, default=20): Maximum lag to consider
   - ``method`` (str, default='acf'): ``'acf'`` | ``'pacf'`` | ``'ccf'``
   - ``alpha`` (float, default=0.05): Significance level for lag inclusion
   - ``min_lags`` (int, default=1): Minimum number of lags to keep

Financial Steps (7)
--------------------

Technical indicators for financial time series:

``step_oscillators``
   Add financial oscillator indicators: RSI, MACD, and Stochastic Oscillator.
   Requires ``pytimetk``.

   Key parameters:

   - ``date_col`` (str): Date column name
   - ``close_col`` (str): Close price column
   - ``group_col`` (str, optional): Grouping column (e.g., ticker symbol)
   - ``rsi_periods`` (List[int], default=[14]): RSI periods
   - ``macd`` (bool, default=True): Include MACD
   - ``macd_fast`` (int, default=12): MACD fast period
   - ``macd_slow`` (int, default=26): MACD slow period
   - ``macd_signal`` (int, default=9): MACD signal period
   - ``stochastic`` (bool, default=False): Include Stochastic (requires ``high_col`` / ``low_col``)
   - ``handle_na`` (str, default='keep'): ``'keep'``, ``'drop'``, or ``'fill_forward'``

   .. code-block:: python

      rec = recipe().step_oscillators(
          date_col="date",
          close_col="close",
          rsi_periods=[14, 28],
          macd=True
      )

``step_volatility``
   Add financial volatility indicators: ATR (Average True Range) and Bollinger Bands.
   Requires ``pytimetk``.

   Key parameters:

   - ``date_col`` (str): Date column name
   - ``close_col`` (str): Close price column
   - ``high_col`` (str, optional): High price column (required for ATR)
   - ``low_col`` (str, optional): Low price column (required for ATR)
   - ``group_col`` (str, optional): Grouping column
   - ``atr`` (bool, default=False): Include ATR (requires OHLC data)
   - ``atr_periods`` (List[int], default=[14]): ATR periods
   - ``bbands`` (bool, default=True): Include Bollinger Bands
   - ``bbands_period`` (int, default=20): Bollinger Bands period
   - ``bbands_std`` (float, default=2.0): Bollinger Bands standard deviations

   .. code-block:: python

      rec = recipe().step_volatility(
          date_col="date",
          close_col="close",
          bbands=True,
          bbands_period=20
      )

``step_trend``
   Add trend strength indicators: ADX (Average Directional Index) and
   related directional movement indicators. Requires ``pytimetk``.

   Key parameters:

   - ``date_col`` (str): Date column name
   - ``close_col`` (str): Close price column
   - ``high_col`` (str): High price column (required for ADX)
   - ``low_col`` (str): Low price column (required for ADX)
   - ``group_col`` (str, optional): Grouping column
   - ``adx`` (bool, default=True): Include ADX
   - ``adx_periods`` (List[int], default=[14]): ADX periods

   .. code-block:: python

      rec = recipe().step_trend(
          date_col="date",
          close_col="close",
          high_col="high",
          low_col="low",
          adx_periods=[14, 28]
      )

``step_fractional_diff``
   Fractional differencing for financial time series. Preserves memory while
   achieving stationarity (unlike integer differencing which loses all memory).
   Based on Marcos Lopez de Prado's approach.

   Key parameters:

   - ``columns`` (List[str]): Columns to difference
   - ``d`` (float, default=0.5): Fractional differencing order (0–1)
   - ``threshold`` (float, default=0.01): Weight threshold for truncation

``step_volatility_ewm``
   Exponentially weighted volatility (EWM standard deviation). Computes
   EWMA-based volatility estimates useful as risk features.

   Key parameters:

   - ``columns`` (List[str]): Price/return columns
   - ``spans`` (List[int], default=[21]): EWMA span periods

``step_permutation_entropy``
   Permutation entropy for complexity/regularity measurement in time series.
   Low entropy indicates regular/predictable dynamics; high entropy indicates
   random/chaotic dynamics.

   Key parameters:

   - ``columns`` (List[str]): Time series columns
   - ``order`` (int, default=3): Embedding dimension
   - ``delay`` (int, default=1): Embedding delay

``step_weight_time_decay``
   Exponential time-decay sample weights. Assigns higher weights to
   more recent observations for use with models that support ``sample_weight``.

   Key parameters:

   - ``date_col`` (str): Date column
   - ``halflife`` (float, default=30): Decay half-life in the same units as the date spacing

Transformation Steps (2)
--------------------------

.. automethod:: py_recipes.Recipe.step_boxcox
   :no-index:

.. automethod:: py_recipes.Recipe.step_yeojohnson
   :no-index:

Examples
--------

Basic Recipe
~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Create recipe
   rec = (
       recipe()
       .step_normalize()  # Z-score normalization
       .step_dummy(["category"])  # One-hot encoding
   )

   # Prep on training data
   rec_prepped = rec.prep(train_data)

   # Apply to train and test
   train_processed = rec_prepped.bake(train_data)
   test_processed = rec_prepped.bake(test_data)

Advanced Recipe
~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe
   from py_recipes.selectors import all_numeric, all_nominal

   # Complex preprocessing pipeline
   rec = (
       recipe()
       .step_impute_median(all_numeric())
       .step_impute_mode(all_nominal())
       .step_log(["price", "income"])
       .step_normalize(all_numeric())
       .step_dummy(all_nominal())
       .step_poly(["age"], degree=2)
       .step_interact([("income", "age")])
       .step_select_corr("y", threshold=0.9, method="multicollinearity")
       .step_nzv()
   )

   rec_prepped = rec.prep(train_data)
   train_processed = rec_prepped.bake(train_data)

Feature Selection Recipe
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Multi-method feature selection
   rec = (
       recipe()
       .step_vif(threshold=10.0, outcome='target')          # Remove multicollinear
       .step_pvalue(outcome='target', threshold=0.05)       # Filter by p-value
       .step_select_ensemble(                               # Ensemble selection
           outcome='target',
           methods=['lasso', 'rf_importance', 'mutual_info'],
           aggregation='voting',
           top_n=15
       )
   )

Time Series Recipe
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Time series feature engineering
   rec = (
       recipe()
       .step_lag(["sales"], lags=[1, 7, 14, 28])
       .step_rolling(["sales"], window=7, stats=["mean", "std"])
       .step_ewm(["sales"], statistics=["mean"], span=7)
       .step_pct_change(["sales"])
       .step_diff(["sales"], lag=1)
       .step_timeseries_signature(["date"])
       .step_fourier(["date"], period=52, K=2)
       .step_impute_median()
       .step_normalize()
       .step_naomit()
   )

   rec_prepped = rec.prep(train_data)
   train_processed = rec_prepped.bake(train_data)

Financial Recipe
~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe

   # Financial time series features
   rec = (
       recipe()
       .step_oscillators(
           date_col="date",
           close_col="close",
           rsi_periods=[14, 28],
           macd=True
       )
       .step_volatility(
           date_col="date",
           close_col="close",
           bbands=True
       )
       .step_trend(
           date_col="date",
           close_col="close",
           high_col="high",
           low_col="low"
       )
       .step_normalize()
       .step_naomit()
   )

Read next
---------

..
   api-read-next:start

Steps are methods on ``Recipe``. The outcome stays out of the default selector.

* :doc:`Recipes <../user_guide/recipes>`
* Textbook chapter ``08-feature-engineering-with-recipes`` (Feature engineering with recipes)
* Textbook chapter ``35-recipe-steps-in-depth`` (Recipe steps in depth)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   StepDegreeDays(temperature_column: 'str' = 'temperature', kind: 'str' = 'hdd', base: 'Optional[float]' = None, base_grid: 'Optional[Sequence[float]]' = None, outcome: 'Optional[str]' = None, alpha: 'float' = 0.05, suffix: 'Optional[str]' = None, skip: 'bool' = False, id: 'Optional[str]' = None, is_supervised: 'bool' = True) -> None
       Add ''<temp>_hdd'' / ''<temp>_cdd'' using a base chosen by fit on the training data. Supervised (the base search reads the outcome). ''base'' fixes the base and skips the search. The kink test result is kept in ''prep...
   degree_day_diagnostics(temperature, y, kind: 'str' = 'hdd', base: 'Optional[float]' = None, base_grid: 'Optional[Sequence[float]]' = None, alpha: 'float' = 0.05) -> 'Dict[str, Any]'
       Pick the base temperature by fit and test whether a hinge beats linear temperature. ''r2_linear'' is the R2 of ''y ~ T''; ''r2_degree_day'' that of ''y ~ DD(base)''. The kink test is the nested F-test of adding the hi...
   StepRaggedEdge(date_column: 'str' = 'date', rule: 'str' = 'M', as_of: 'Optional[Union[str, pd.Timestamp]]' = None, agg: 'Union[str, Dict[str, str]]' = 'mean', columns: 'Optional[Union[str, List[str]]]' = None, group_by: 'Optional[Union[str, List[str]]]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Aggregate high-frequency rows to ''rule'' periods using only data up to ''as_of''. Complements ''step_temporal_resample'' (complete periods only): rows dated after ''as_of'' are dropped BEFORE aggregating (no future d...
   StepInverseLog(columns: 'Optional[Union[str, List[str]]]' = None, smearing: 'Union[float, str]' = 1.0, residual_column: 'Optional[str]' = None, offset: 'float' = 0.0, suffix: 'str' = '_orig', inplace: 'bool' = False, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Back-transform log-scale columns: ''exp(x) * smearing - offset''. ''smearing'' is a float, or ''"duan"'' to estimate it at prep time from ''residual_column'' (log-scale residuals present in the TRAINING data). Output...
   smearing_factor(residuals) -> 'float'
       Duan (1983) smearing factor ''mean(exp(e))'' for log-scale residuals ''e''. ''exp(mu) * smearing_factor(e)'' estimates the conditional MEAN on the original scale; plain ''exp(mu)'' estimates the conditional median.
   chow_test(y, X=None, break_index: 'int' = 0) -> 'Dict[str, float]'
       Chow test for a coefficient break at a KNOWN position. ''break_index'' is the first row of the second regime.
   cusum_test(y, X=None) -> 'Dict[str, float]'
       OLS-residual CUSUM test of parameter stability (Ploberger-Kramer).
   sup_f_test(y, X=None, trim: 'float' = 0.15, n_boot: 'int' = 199, seed: 'int' = 0) -> 'Dict[str, float]'
       Quandt-Andrews sup-F test for ONE break at an UNKNOWN date. The statistic is the largest Chow F over candidate dates in the central ''1 - 2*trim'' of the sample. Its null distribution is non-standard, so the p-value c...
   recipe(formula_or_data: Union[str, pandas.core.frame.DataFrame, NoneType] = None, data: Optional[pandas.core.frame.DataFrame] = None) -> py_recipes.recipe.Recipe
       Create a new recipe. Supports multiple calling patterns for flexibility: - recipe() - empty recipe - recipe(data) - recipe with template DataFrame - recipe(formula, data) - recipe with formula and template (tidymodels...
   Recipe(steps: List[Any] = <factory>, template: Optional[pandas.core.frame.DataFrame] = None, roles: Dict[str, List[str]] = <factory>, formula: Optional[str] = None) -> None
       Feature engineering specification. A Recipe is a specification of preprocessing steps that can be: 1. Fitted to training data via prep() 2. Applied to new data via PreparedRecipe.bake() Recipes ensure consistent prepr...
   PreparedRecipe(recipe: py_recipes.recipe.Recipe, prepared_steps: List[Any], template: pandas.core.frame.DataFrame, fold_context: Optional[Any] = None) -> None
       Fitted recipe ready to transform new data. Created by Recipe.prep(), contains fitted preprocessing steps that can be applied to new data via bake(). Attributes: recipe: Original Recipe specification prepared_steps: Li...
   StepDescription(index: int, step_type: str, params: Dict[str, Any], input_columns: Optional[List[str]], input_columns_determined: bool, input_columns_note: Optional[str], output_columns: Optional[List[str]], output_columns_determined: bool, output_columns_note: Optional[str]) -> None
       Static, no-data description of one recipe step's declared inputs/outputs. Built entirely from the step's own selector + params (an unprepared ''RecipeStep'' object) -- this NEVER runs ''prep()''/''bake()'' against rea...
   RecipePreview(n_rows: int, columns_before: List[str], columns_after: List[str], columns_added: List[str], columns_removed: List[str], missingness_pct_before: Dict[str, float], missingness_pct_after: Dict[str, float], missingness_introduced_pct: Dict[str, float], before: pandas.core.frame.DataFrame, after: pandas.core.frame.DataFrame) -> None
       Before/after diff produced by ''Recipe.preview()''. Unlike ''StepDescription'', this DOES run a real ''prep()''+''bake()'' -- against only the first ''n'' rows of the supplied data, per the "preview" contract (fast, s...
   StepTrace(index: int, step_type: str, n_rows: int, n_columns: int, columns: List[str], columns_added: List[str], columns_removed: List[str], missingness_pct: float, per_column_missingness_pct: Dict[str, float]) -> None
       One snapshot in a ''Recipe.trace_pipeline()'' run. ''index=-1'' / ''step_type="__input__"'' denotes the pre-pipeline baseline snapshot (before any step ran); every other entry is captured immediately after the corresp...
   FoldContext(fold_index: 'int' = 0, n_folds: 'int' = 1, train_indices: 'Optional[Any]' = None, test_indices: 'Optional[Any]' = None, as_of_date: 'Optional[Any]' = None, extra: 'Dict[str, Any]' = <factory>) -> None
       Metadata passed through ''PreparedRecipe.bake()'' to make selection steps fold-aware without changing ''bake()'' signatures. Set ''prepared_recipe.fold_context = FoldContext(...)'' before calling ''bake()''. Steps rea...
   MissingOutcomeError <type>
       A supervised recipe step was prepped on a frame that has no outcome. Supervised steps (those with ''is_supervised'' true) fit against the outcome column. Prepping them on predictors only used to be a silent no-op or a...
   VintageContext(as_of_date: 'Any', vintage_index: 'int' = 0, n_vintages: 'int' = 1, extra: 'Dict[str, Any]' = <factory>) -> None
       Point-in-time metadata for vintage backtesting. Carries the as-of date so selection steps can optionally restrict their analysis to data available as of that date, avoiding look-ahead bias. Attributes ---------- as_of...
   suggest_recipe(data: pandas.core.frame.DataFrame, outcome: str, formula: Optional[str] = None, profile: Optional[Any] = None, group_by: Union[str, List[str], NoneType] = None) -> py_recipes.auto_recipe.RecipeSuggestion
       Analyze data and suggest appropriate recipe steps. Inspects columns for missing values, types, scale differences, datetime presence, and correlation structure, then builds a Recipe with suitable preprocessing steps. W...
   RecipeSuggestion(recipe: py_recipes.recipe.Recipe, steps: List[Dict[str, Any]] = <factory>, reasoning: Dict[str, str] = <factory>) -> None
       Result of suggest_recipe() containing a ready-to-use recipe and explanations. Attributes ---------- recipe : Recipe A Recipe object with suggested steps already added. steps : list of dict Each dict has keys: step (st...
   StepNormalize(columns: Union[NoneType, str, List[str], Callable[[pandas.core.frame.DataFrame], List[str]]] = None, method: str = 'zscore') -> None
       Normalize numeric columns using sklearn scalers. Centers and scales numeric features to have standard distribution (zscore) or to a fixed range (minmax). Attributes: columns: Columns to normalize. Can be: - None: defa...
   StepDummy(columns: Union[List[str], Callable], one_hot: bool = True, contrasts: str = 'treatment') -> None
       Create dummy variables from categorical columns. Converts categorical variables to numeric using one-hot encoding. Attributes: columns: Categorical columns to encode (list of strings or selector function) one_hot: Use...
   StepImputeMean(columns: Union[NoneType, str, List[str], Callable[[pandas.core.frame.DataFrame], List[str]]] = None) -> None
       Impute missing values using mean. Replaces NA values in numeric columns with the training mean. Attributes: columns: Columns to impute (None = all numeric with NA, or use selector)
   StepImputeMedian(columns: Union[NoneType, str, List[str], Callable[[pandas.core.frame.DataFrame], List[str]]] = None) -> None
       Impute missing values using median. Replaces NA values in numeric columns with the training median. Attributes: columns: Columns to impute (None = all numeric with NA, or use selector)
   StepMutate(transformations: Dict[str, Callable[[pandas.core.frame.DataFrame], pandas.core.series.Series]]) -> None
       Create or modify columns using custom functions. Applies user-defined transformations to create new columns or modify existing ones. Functions receive the full DataFrame and return a Series. Attributes: transformation...
   StepArrange(columns: Union[NoneType, str, ForwardRef('Desc'), Callable[[pandas.core.frame.DataFrame], Any], Sequence[Union[str, ForwardRef('Desc'), Callable[[pandas.core.frame.DataFrame], Any]]]] = None, extra: Tuple[Union[str, ForwardRef('Desc'), Callable[[pandas.core.frame.DataFrame], Any]], ...] = (), ascending: Union[bool, Tuple[bool, ...]] = True, na_position: str = 'last') -> None
       Sort rows by columns or expressions. Matches ''recipes::step_arrange'' / ''dplyr::arrange'': the same keys run on the training frame during ''prep'' (so later steps see that order) and again when ''bake'' is called on...
   StepCorr(columns: Union[NoneType, str, List[str], Callable] = None, threshold: float = 0.9, method: str = 'pearson', use: str = 'pairwise.complete.obs') -> None
       Remove predictors whose absolute correlation exceeds a threshold. Unsupervised, matching ''recipes::step_corr''. No outcome argument. The columns to drop are learned on the training frame and applied unchanged at bake...
   desc(column: str) -> py_recipes.steps.arrange.Desc
       Return a descending sort key for ''column''. Args: column: Column name. Pass the result to ''step_arrange'', the same way recipes passes ''desc(Sepal.Length)'' to ''dplyr::arrange''. Returns: A frozen key that ''step_...
   StepLag(columns: Union[NoneType, str, List[str], Callable[[pandas.core.frame.DataFrame], List[str]]] = None, lags: List[int] = None, group_by: Union[str, List[str], NoneType] = None, apply_at_inference: bool = True) -> None
       Create lag features for time series data. Creates lagged versions of specified columns to capture temporal patterns. Attributes: columns: Columns to create lags for (selector function, column names, or None for all_nu...
   StepDate(column: str, features: List[str] = None, keep_original_date: bool = False) -> None
       Extract date/time features from datetime columns. Creates features like year, month, day, dayofweek, quarter, etc. Attributes: column: Datetime column to extract features from features: List of features to extract (ye...
   step_filter_anova(recipe, outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, use_pvalue: bool = True, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None)
       Add ANOVA filter step to recipe.
   step_filter_rf_importance(recipe, outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, trees: int = 100, mtry: Optional[int] = None, min_n: int = 2, random_state: Optional[int] = None, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None)
       Add Random Forest importance filter step to recipe.
   step_filter_mutual_info(recipe, outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, n_neighbors: int = 3, random_state: Optional[int] = None, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None)
       Add mutual information filter step to recipe.
   step_filter_roc_auc(recipe, outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, multiclass_strategy: str = 'ovr', columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None)
       Add ROC AUC filter step to recipe.
   step_filter_chisq(recipe, outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, method: str = 'chisq', use_pvalue: bool = True, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None, random_state: int = 0)
       Add chi-squared/Fisher exact test filter step to recipe.
   StepFilterAnova(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, use_pvalue: bool = True, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None) -> None
       Filter features using ANOVA F-test. Tests if groups (for categorical outcome) have different means, or if categorical predictors have different distributions (for numeric outcome). Parameters ---------- outcome : str...
   StepFilterRfImportance(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, trees: int = 100, mtry: Optional[int] = None, min_n: int = 2, random_state: Optional[int] = None, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None) -> None
       Filter features using Random Forest feature importance. Ranks features by the Random Forest's impurity-based importance (''feature_importances_'', mean decrease in impurity) on the training data. This is NOT permutati...
   StepFilterMutualInfo(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, n_neighbors: int = 3, random_state: Optional[int] = None, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None) -> None
       Filter features using mutual information (information gain). Measures the mutual dependence between features and outcome using entropy. Works for both classification and regression, capturing non-linear relationships....
   StepFilterRocAuc(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, multiclass_strategy: str = 'ovr', columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None) -> None
       Filter features using ROC AUC scores. Computes area under ROC curve for each feature individually against the outcome. Works for binary and multiclass classification. For regression, swaps roles to treat numeric outco...
   StepFilterChisq(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, method: str = 'chisq', use_pvalue: bool = True, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and', case_weights: Optional[str] = None, random_state: int = 0) -> None
       Filter features using Chi-squared or Fisher exact test. Tests independence between categorical variables using contingency tables. Works for categorical predictors and categorical outcomes. Parameters ---------- outco...
   step_select_shap(recipe, outcome: str, model: Any, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, shap_samples: Optional[int] = None, random_state: Optional[int] = None, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and')
       Add SHAP value-based feature selection step to recipe.
   step_select_permutation(recipe, outcome: str, model: Any, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, n_repeats: int = 10, scoring: Union[str, Callable, NoneType] = None, n_jobs: Optional[int] = None, random_state: Optional[int] = None, columns=None, skip: bool = False, id: Optional[str] = None, combine: str = 'and')
       Add permutation importance-based feature selection step to recipe.
   StepSelectShap(outcome: str, model: Any, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, cv_folds: int = 5, cv_type: str = 'timeseries', cv_gap: int = 0, cv_initial: Optional[int] = None, cv_assess: Optional[int] = None, cv_skip: int = 0, cv_slice_limit: Optional[int] = None, cv_window: str = 'expanding', shap_samples: Optional[int] = None, random_state: Optional[int] = None, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and') -> None
       Select features using SHAP (SHapley Additive exPlanations) values. Uses SHAP values to explain feature importance and selects the most important features. Supports both tree-based models (TreeExplainer) and other mode...
   StepSelectPermutation(outcome: str, model: Any, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, n_repeats: int = 10, scoring: Union[str, Callable, NoneType] = None, cv_folds: int = 5, cv_type: str = 'timeseries', cv_gap: int = 0, cv_initial: Optional[int] = None, cv_assess: Optional[int] = None, cv_skip: int = 0, cv_slice_limit: Optional[int] = None, cv_window: str = 'expanding', n_jobs: Optional[int] = None, random_state: Optional[int] = None, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, combine: str = 'and') -> None
       Select features using permutation importance with time series CV support. Uses sklearn's permutation_importance to compute feature importance by measuring the decrease in model performance when feature values are rand...
   step_safe_v2(recipe, surrogate_model: Any, outcome: str, penalty: float = 10.0, top_n: Optional[int] = None, max_thresholds: int = 5, keep_original_cols: bool = True, grid_resolution: int = 100, feature_type: str = 'both', columns=None, skip: bool = False, id: Optional[str] = None)
       Add SAFE v2 (UNFITTED model version) step to recipe. This version accepts an UNFITTED surrogate model and fits it during prep(). It also sanitizes feature names for LightGBM compatibility and recalculates importances...
   StepSafeV2(surrogate_model: Any, outcome: str, penalty: float = 10.0, top_n: Optional[int] = None, max_thresholds: int = 5, keep_original_cols: bool = True, grid_resolution: int = 100, feature_type: Literal['numeric', 'categorical', 'both'] = 'both', output_mode: Literal['dummies', 'interactions', 'both'] = 'dummies', importance_method: Literal['lasso', 'ridge', 'permutation', 'hybrid'] = 'lasso', columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None) -> None
       SAFE v2: Surrogate Assisted Feature Extraction with UNFITTED model. This version accepts an UNFITTED surrogate model and fits it during prep(). It also adds max_thresholds parameter to control threshold quantity and s...
   StepSelectPCMCI(outcome: str, tau_max: int = 3, pc_alpha: float = 0.05, top_n: int = 10, method: str = 'parcorr', algorithm: str = 'pcmci', return_all_significant: bool = False, min_effect_size: Optional[float] = None, include_contemporaneous: bool = True, check_stationarity: bool = True, stationarity_alpha: float = 0.05, verbosity: int = 0, skip: bool = False, id: Optional[str] = None) -> None
       Select features using PC algorithm with Momentary Conditional Independence (PCMCI). PCMCI is a causal discovery algorithm specifically designed for time series data. It identifies causal relationships by testing condi...
   StepSelectVARLiNGAM(outcome: str, lags: int = 1, top_n: int = 10, prune: bool = True, threshold: float = 0.1, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Vector Autoregressive Linear Non-Gaussian Acyclic Model (VARLiNGAM). VARLiNGAM discovers causal relationships in multivariate time series by leveraging non-Gaussianity to identify causal ordering...
   StepSelectTransferEntropy(outcome: str, k: int = 5, embedding_dim: int = 1, delay: int = 1, top_n: int = 10, significance_level: float = 0.05, n_permutations: int = 100, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Transfer Entropy for nonlinear causal detection. Transfer Entropy (TE) quantifies directed information transfer from source to target variables. Unlike Granger causality, TE can detect nonlinear...
   StepSelectCausalImpact(outcome: str, intervention_index: Union[int, str], top_n: int = 10, prior_level_sd: float = 0.01, n_samples: int = 1000, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Causal Impact analysis for intervention effects. Causal Impact analyzes the effect of an intervention (treatment) on a time series by constructing a synthetic control from predictor variables. Fe...
   StepSelectCCM(outcome: str, embedding_dim: int = 3, tau: int = 1, lib_sizes: Optional[List[int]] = None, top_n: int = 10, n_neighbors: Optional[int] = None, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Convergent Cross Mapping for nonlinear causality in dynamical systems. CCM detects causality in coupled dynamical systems by testing if the historical record of one variable can be used to estima...
   StepSelectCITests(outcome: str, tests: List[str] = None, alpha: float = 0.05, top_n: int = 10, conditioning_set_size: int = 2, skip: bool = False, id: Optional[str] = None) -> None
       Select features using multiple Conditional Independence (CI) tests. Applies a suite of CI tests (partial correlation, chi-square, mutual information) to identify features that are conditionally independent of the outc...
   StepSelectGES(outcome: str, score_type: str = 'bic', top_n: int = 10, max_parents: int = 5, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Greedy Equivalence Search (GES/GIES) algorithm. GES is a score-based causal discovery algorithm that searches over DAG structures to find the graph that best explains the data. Features that are...
   StepSelectDYNOTEARS(outcome: str, max_lag: int = 1, top_n: int = 10, lambda_1: float = 0.01, lambda_2: float = 0.01, max_iter: int = 100, skip: bool = False, id: Optional[str] = None) -> None
       Select features using DYNOTEARS algorithm for continuous optimization of DAGs. DYNOTEARS extends NOTEARS to time series by learning contemporaneous and temporal DAG structures via continuous optimization with acyclici...
   StepSelectDoWhy(outcome: str, treatment_cols: Union[List[str], Callable, NoneType] = None, method: str = 'backdoor', top_n: int = 10, skip: bool = False, id: Optional[str] = None) -> None
       Select features using DoWhy causal inference library. DoWhy provides a unified interface for causal inference, including identification of causal effects and sensitivity analysis. This step identifies features with si...
   StepSelectIV(outcome: str, treatment_col: str, instrument_cols: Union[List[str], Callable], top_n: int = 10, min_f_stat: float = 10.0, skip: bool = False, id: Optional[str] = None) -> None
       Select features using Instrumental Variables for causal inference. IV estimation identifies causal effects in the presence of unmeasured confounding by using instrumental variables that affect the treatment but not th...
   StepSelectFoldAwareImportance(outcome: 'str', method: 'str' = 'permutation', guard: 'str' = 'inner_cv', n_splits: 'int' = 3, cv_initial: 'Optional[int]' = None, cv_assess: 'Optional[int]' = None, cv_skip: 'int' = 0, cv_slice_limit: 'Optional[int]' = None, cv_window: 'str' = 'expanding', holdout_frac: 'float' = 0.2, threshold: 'float' = 0.0, n_features_to_select: 'Optional[int]' = None, estimator: 'Optional[Any]' = None, random_state: 'Optional[int]' = None) -> 'None'
       Leakage-safe feature selection using fold-aware importance computation. Replaces ''step_select_shap'' / ''step_select_permutation'' in tuning loops and backtests where computing importances on training data causes lea...
   StepSelectPurgedBackgroundSHAP(outcome: 'str', n_background: 'int' = 256, embargo_rows: 'int' = 0, background_mode: "Literal['expanding', 'rolling']" = 'expanding', rolling_window: 'int' = 500, feature_perturbation: "Literal['interventional', 'tree_path_dependent']" = 'interventional', threshold: 'float' = 0.0, n_features_to_select: 'Optional[int]' = None, estimator: 'Optional[Any]' = None, cv_splitter: 'Optional[Any]' = None, random_state: 'Optional[int]' = None, use_partition_explainer: 'bool' = False) -> 'None'
       Feature selection using SHAP mean-absolute-importance computed per fold with a purged, embargo-respecting background dataset. Args: outcome: Name of the outcome (target) column. n_background: Rows to sample from the p...
   StepSelectTsStability(outcome: 'str', base_step, cv_folds: 'int' = 5, initial: 'Union[int, str]' = 100, assess: 'Union[int, str]' = 20, skip: 'int' = 0, slice_limit: 'Optional[int]' = None, cumulative: 'bool' = True, frequency_threshold: 'float' = 0.6, pool_mode: 'str' = 'independent', columns: 'Optional[List[str]]' = None) -> 'None'
       Wraps any supervised selection ''base_step'' and tracks selection frequency across rolling time-series CV folds. Features selected in >= ''frequency_threshold'' fraction of folds are retained. The final ''base_step''...
   StepSelectGrouped(outcome: 'str', group_col: 'str', global_step: 'Any', local_step: 'Optional[Any]' = None, min_global_features: 'int' = 3, min_local_features: 'int' = 1, pool_mode: 'str' = 'pooled_then_prune', columns: 'Optional[List[str]]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> 'None'
       Two-phase grouped feature selection for panel / hierarchical data. Phase 1 (global): runs ''global_step.prep(X_pooled, y_pooled)'' on all groups combined. Phase 2 (local, optional): for each group, runs ''local_step.p...
   StepSelectDomainConstraints(must_keep: 'List[str]' = <factory>, forbidden: 'List[str]' = <factory>, monotonic_increasing: 'List[str]' = <factory>, monotonic_decreasing: 'List[str]' = <factory>, on_violation: 'str' = 'remove', columns: 'Optional[List[str]]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Enforces domain constraints as a final gate on feature sets. Parameters ---------- must_keep : list of str Columns that must be present in the output regardless of any prior selection. If a must_keep column is not pre...
   StepSelectBlockPermutation(outcome: 'str', feature_groups: "Optional[Union[Dict[str, List[str]], Literal['auto']]]" = None, block_size: "Union[int, Literal['auto']]" = 'auto', n_repeats: 'int' = 30, threshold: 'float' = 0.0, n_features_to_select: 'Optional[int]' = None, fdr_method: 'Optional[str]' = 'by', alpha: 'float' = 0.1, estimator: 'Optional[Any]' = None, scoring: 'str' = 'neg_mean_squared_error', cv_splitter: 'Optional[Any]' = None, random_state: 'Optional[int]' = None) -> 'None'
       Time-series-aware feature selection via block permutation importance. Supports two corrections beyond the naive per-feature block shuffle: **Grouped PFI (joint-shuffle invariant)** Pass ''feature_groups'' as a ''dict[...
   StepSelectSAGE(outcome: 'str', estimator: 'Any' = None, loss: 'str' = 'mse', n_background: 'int' = 256, embargo_rows: 'int' = 0, threshold: 'float' = 0.0, top_n: 'Optional[int]' = None, feature_groups: 'Optional[Dict[str, List[str]]]' = None, n_permutations: 'int' = 512, random_state: 'Optional[int]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Feature selection using SAGE (Shapley Additive Global importancE). SAGE measures each feature's contribution to the model's total loss reduction, computed as Shapley values over coalitions drawn from a purged training...
   StepSelectLofo(outcome: str, threshold: Optional[float] = None, top_n: Optional[int] = None, top_p: Optional[float] = None, estimator: Optional[Any] = None, cv_folds: int = 5, cv_type: str = 'timeseries', cv_gap: int = 0, embargo: int = 0, cv_initial: Optional[int] = None, cv_assess: Optional[int] = None, cv_skip: int = 0, cv_slice_limit: Optional[int] = None, cv_window: str = 'expanding', feature_groups: Optional[Dict[str, List[str]]] = None, scoring: Optional[str] = None, columns: Union[NoneType, str, List[str], Callable] = None, random_state: Optional[int] = None, skip: bool = False, id: Optional[str] = None) -> None
       Leave-One-Feature-Out (LOFO) importance for feature selection. Measures each feature's importance by comparing model performance with and without that feature. More robust than single feature importances as it capture...
   StepSelectHsicLasso(outcome: 'str', n_features: 'int' = 10, B: 'int' = 20, M: 'int' = 3, kernel: 'str' = 'Gaussian', discrete_x: 'bool' = False, columns: 'Union[None, str, List[str], Callable]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Nonlinear joint relevance-redundancy feature selection via HSIC Lasso. Wraps ''pyHSICLasso'' (https://github.com/riken-aip/pyHSICLasso) to select features that are *jointly* relevant to the target while avoiding redun...
   StepSelectKnockoff(outcome: 'str', fdr_level: 'float' = 0.1, ko_type: 'str' = 'gaussian', statistic: 'str' = 'lasso', seed: 'int' = 42, columns: 'Union[None, str, List[str], Callable]' = None, skip: 'bool' = False, id: 'Optional[str]' = None) -> None
       Model-X knockoff filter for FDR-controlled feature selection. Wraps ''knockpy'' (https://github.com/amspector100/knockpy) to select features with a rigorous finite-sample False Discovery Rate guarantee. Unlike model-f...
   StepSelectForModel(outcome: str, model_type: str, top_n: int = 20, vif_threshold: float = 5.0, adf_p_threshold: float = 0.05, columns: Optional[List[str]] = None, estimator: Any = None, skip: bool = False, id: Optional[str] = None) -> None
       Model-type-aware automatic feature selection. Inspects ''model_type'' and applies the appropriate selection strategy: - '''rand_forest''', '''boost_tree''', '''decision_tree''', '''bag_tree''', '''extra_trees''', '''c...
   StepSelectAutocorrFilter(outcome: str, p: Optional[int] = None, threshold: float = 0.1, max_lag_ccf: int = 5, columns: Union[NoneType, str, List[str], Callable] = None, skip: bool = False, id: Optional[str] = None, random_state: Optional[int] = None) -> None
       Remove features whose correlation with the target is purely autocorrelation-confounded. For each feature column: 1. Fit AR(p) to the feature series; get residuals. 2. Fit AR(p) to the target series; get residuals (fit...
   StepSelectAuto(scores: 'Optional[List[str]]' = None, prop_terms: 'Optional[float]' = None, top_n: 'Optional[int]' = None, outcome: 'Optional[str]' = None, columns: 'Union[None, str, List[str], Callable]' = None, skip: 'bool' = False, id: 'Optional[str]' = None, is_supervised: 'bool' = True, desirability: 'Optional[Dict[str, Dict[str, Any]]]' = None) -> None
       Keep the columns whose blended training scores rank highest. ''scores'' names the training-only scores to blend (''corr'', ''variance'', ''mutual_info'', or any ''py_recipes.filter_scores'' registry name). ''top_n'' k...
   StepPredictorRetain(expression: 'str' = '', outcome: 'Optional[str]' = None, columns: 'Union[None, str, List[str], Callable]' = None, score_options: 'Optional[Dict[str, Dict[str, Any]]]' = None, skip: 'bool' = False, id: 'Optional[str]' = None, is_supervised: 'bool' = True) -> None
       Keep predictors for which a boolean expression over filter scores is true. Parameters ---------- expression : str Boolean expression over ''py_recipes.filter_scores'' registry names, e.g. ''"cor_pearson > 0.3 | roc_au...
   ScoreResult(name: 'str', direction: 'str', scores: 'pd.DataFrame', fallback: 'bool') -> None
       One training-only column score. ''scores'' is indexed by column name and has a single numeric column named ''name''. ''direction'' is ''maximize'' for every scorer blended here. ''fallback'' is true when at least one...
   score_corr(data: 'pd.DataFrame', columns: 'Sequence[str]', outcome: 'str') -> 'ScoreResult'
       Absolute Pearson correlation of each column with the outcome.
   score_variance(data: 'pd.DataFrame', columns: 'Sequence[str]', outcome: 'str') -> 'ScoreResult'
       Population variance of each column. The outcome selects the training rows.
   score_mutual_info(data: 'pd.DataFrame', columns: 'Sequence[str]', outcome: 'str') -> 'ScoreResult'
       Mutual information of each column with the outcome.
   suggest_model_type(data: 'pd.DataFrame', outcome: 'str') -> 'Dict[str, Any]'
       Return ''{"model_type": ..., "evidence": ...}''. Rules, applied in order to the non-missing outcome values: * two or fewer distinct values → ''binary'' * non-negative integers with at least 30% zeros → ''intermittent'...
   all_numeric() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all numeric columns. Returns a selector function that identifies numeric columns. Returns: Function that takes a DataFrame and returns list of numeric column names Examples: >>> data = pd.DataFrame({'x': [1, 2,...
   all_nominal() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all categorical/nominal columns. Returns a selector function that identifies non-numeric columns. Returns: Function that takes a DataFrame and returns list of nominal column names Examples: >>> data = pd.DataFr...
   all_integer() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all integer columns. Returns a selector function that identifies integer columns. Returns: Function that takes a DataFrame and returns list of integer column names
   all_float() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all float columns. Returns a selector function that identifies float columns. Returns: Function that takes a DataFrame and returns list of float column names
   all_string() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all string columns. Returns a selector function that identifies string/object columns. Returns: Function that takes a DataFrame and returns list of string column names
   all_datetime() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all datetime columns. Returns a selector function that identifies datetime columns. Returns: Function that takes a DataFrame and returns list of datetime column names
   all_predictors() -> Callable
       Select all predictor columns (excludes outcome columns). This selector is context-aware: when used within a Recipe, it will automatically exclude the actual outcome column from the formula. Outside recipe context, it...
   all_outcomes() -> Callable
       Select all outcome columns (target variables). This selector is context-aware: when used within a Recipe, it will return the actual outcome column from the formula. Outside recipe context, it looks for common outcome...
   all_numeric_predictors() -> Callable
       Select all numeric predictor columns (excludes outcome columns). This selector is context-aware: when used within a Recipe, it will automatically exclude the actual outcome column from the formula. Combines numeric ty...
   all_nominal_predictors() -> Callable
       Select all nominal (categorical) predictor columns (excludes outcome columns). This selector is context-aware: when used within a Recipe, it will automatically exclude the actual outcome column from the formula. Combi...
   starts_with(prefix: str, ignore_case: bool = True) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns whose names start with a prefix. Args: prefix: String prefix to match ignore_case: Whether to ignore case (default: True) Returns: Function that takes a DataFrame and returns matching column names Examp...
   ends_with(suffix: str, ignore_case: bool = True) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns whose names end with a suffix. Args: suffix: String suffix to match ignore_case: Whether to ignore case (default: True) Returns: Function that takes a DataFrame and returns matching column names Example...
   contains(substring: str, ignore_case: bool = True) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns whose names contain a substring. Args: substring: String to search for ignore_case: Whether to ignore case (default: True) Returns: Function that takes a DataFrame and returns matching column names Exam...
   matches(pattern: str, ignore_case: bool = True) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns whose names match a regular expression. Args: pattern: Regular expression pattern ignore_case: Whether to ignore case (default: True) Returns: Function that takes a DataFrame and returns matching column...
   everything() -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all columns. Returns: Function that takes a DataFrame and returns all column names Examples: >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]}) >>> selector = everything() >>> selector(data) ['x', 'y', 'z']
   one_of(*columns: str) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns from a list of names. Args: *columns: Column names to select Returns: Function that takes a DataFrame and returns matching column names Examples: >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})...
   none_of(*columns: str) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select all columns except those specified. Args: *columns: Column names to exclude Returns: Function that takes a DataFrame and returns non-matching column names Examples: >>> data = pd.DataFrame({'x': [1], 'y': [2],...
   where(predicate: Callable[[pandas.core.series.Series], bool]) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns where predicate is true. Args: predicate: Function that takes a Series and returns bool Returns: Function that takes a DataFrame and returns matching column names Note: Picklability: a module-level pred...
   union(*selectors: Callable[[pandas.core.frame.DataFrame], List[str]]) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Combine multiple selectors with union (OR). Args: *selectors: Selector functions to combine Returns: Function that returns union of all selector results Examples: >>> data = pd.DataFrame({'x': [1], 'y': ['a']}) >>> se...
   intersection(*selectors: Callable[[pandas.core.frame.DataFrame], List[str]]) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Combine multiple selectors with intersection (AND). Args: *selectors: Selector functions to combine Returns: Function that returns intersection of all selector results Examples: >>> data = pd.DataFrame({'x_num': [1],...
   difference(include: Callable[[pandas.core.frame.DataFrame], List[str]], exclude: Callable[[pandas.core.frame.DataFrame], List[str]]) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns from include selector but not in exclude selector. Args: include: Selector for columns to include exclude: Selector for columns to exclude Returns: Function that returns difference of selectors Examples...
   has_role_selector(role: str) -> Callable[[pandas.core.frame.DataFrame], List[str]]
       Select columns with a specific role. Note: This requires the selector to be used within a Recipe context where roles are defined. Args: role: Role name to filter by Returns: Function that takes a DataFrame and returns...
   resolve_selector(selector: Union[NoneType, str, List[str], Callable], data: pandas.core.frame.DataFrame, outcome: Optional[str] = None) -> List[str]
       Resolve a selector specification to a list of column names. Args: selector: Column specification - can be: - None: select all columns - str: single column name - List[str]: list of column names - Callable: selector fu...
   resolve_step_columns(user_columns, data: pandas.core.frame.DataFrame, *, allow_univariate_fallback: bool = True) -> List[str]
       Resolve a recipe step's target columns, with univariate auto-detection. Behaviour: * ''user_columns'' given (names / list / explicit selector) -> honored as-is. * ''user_columns is None'' -> default to numeric PREDICT...
   make_selector(mode: 'str', columns: 'Union[str, Sequence[str], None]' = None, *, patterns: 'Union[str, Sequence[str], None]' = None, ignore_case: 'bool' = False) -> 'Callable[[pd.DataFrame], List[str]]'
       Build a column-selector callable. Parameters ---------- mode : str One of: - ''"include"'' — select exactly the columns named in ''columns'' (preserving the DataFrame's column order; missing names are skipped). - ''"e...
   make_pattern_selector(*, include_contains: 'Union[str, Sequence[str], None]' = None, include_starts_with: 'Union[str, Sequence[str], None]' = None, include_ends_with: 'Union[str, Sequence[str], None]' = None, exclude_contains: 'Union[str, Sequence[str], None]' = None, exclude_starts_with: 'Union[str, Sequence[str], None]' = None, exclude_ends_with: 'Union[str, Sequence[str], None]' = None, include_combine: 'str' = 'any', ignore_case: 'bool' = False) -> 'Callable[[pd.DataFrame], List[str]]'
       Build a multi-rule pattern selector combining include/exclude rules. This is a richer cousin of :func:'make_selector' that combines several substring / prefix / suffix rules into a single column selector. It mirrors t...
   DatasetVariant(name: 'str', selector: 'Optional[Callable[[pd.DataFrame], List[str]]]' = None, stack: 'Optional[str]' = None, split: 'Optional[str]' = None) -> None
       A named description of one variant (feature subset) of a dataset. A ''DatasetVariant'' bundles a column ''selector'' with light metadata so the same model/recipe can be swept over several feature subsets, each address...
   bind_scores(scores: "'Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame]'", names: 'Optional[Sequence[str]]' = None) -> 'pd.DataFrame'
       Bind several tidy score frames into one wide predictor x score table. Mirrors filtro's ''bind_scores()'': each input is a tidy frame as returned by a registered score (''variable'', ''score'', ''direction''). The resu...
   fill_safe_values(scores: 'pd.DataFrame', directions: 'Optional[Mapping[str, str]]' = None) -> 'pd.DataFrame'
       Replace missing and infinite scores by a safe, finite value (per direction). Mirrors filtro's ''fill_safe_value()'' / ''fill_safe_values()''. For each score column, with the finite observed values as reference: * ''Na...
   rank_best_score(scores: 'pd.DataFrame', directions: 'Optional[Mapping[str, str]]' = None, ties: 'str' = 'min', fill_safe: 'bool' = True) -> 'pd.DataFrame'
       Rank predictors by their best scores, without desirability functions. Mirrors filtro's ''rank_best_score_min()'' / ''rank_best_score_dense()'' for a whole score table: every score is ranked in its own direction (rank...
   tidy_step(prepared: Any) -> pandas.core.frame.DataFrame
       Return a broom-shaped table for a supported prepared recipe step.

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_recipes.StepDegreeDays
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.degree_day_diagnostics

.. autoclass:: py_recipes.StepRaggedEdge
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepInverseLog
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.smearing_factor

.. autofunction:: py_recipes.chow_test

.. autofunction:: py_recipes.cusum_test

.. autofunction:: py_recipes.sup_f_test

.. autoclass:: py_recipes.PreparedRecipe
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepDescription
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.RecipePreview
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepTrace
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.FoldContext
   :no-members:
   :no-inherited-members:

.. autoexception:: py_recipes.MissingOutcomeError
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.VintageContext
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.suggest_recipe

.. autoclass:: py_recipes.RecipeSuggestion
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepNormalize
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepDummy
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepImputeMean
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepImputeMedian
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepMutate
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepArrange
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepCorr
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.desc

.. autoclass:: py_recipes.StepLag
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepDate
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.step_filter_anova

.. autofunction:: py_recipes.step_filter_rf_importance

.. autofunction:: py_recipes.step_filter_mutual_info

.. autofunction:: py_recipes.step_filter_roc_auc

.. autofunction:: py_recipes.step_filter_chisq

.. autoclass:: py_recipes.StepFilterAnova
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepFilterRfImportance
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepFilterMutualInfo
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepFilterRocAuc
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepFilterChisq
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectShap
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectPermutation
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.step_safe_v2

.. autoclass:: py_recipes.StepSafeV2
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectPCMCI
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectVARLiNGAM
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectTransferEntropy
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectCausalImpact
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectCCM
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectCITests
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectGES
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectDYNOTEARS
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectDoWhy
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectIV
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectFoldAwareImportance
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectPurgedBackgroundSHAP
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectTsStability
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectGrouped
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectDomainConstraints
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectBlockPermutation
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectSAGE
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectLofo
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectHsicLasso
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectKnockoff
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectForModel
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectAutocorrFilter
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepSelectAuto
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.StepPredictorRetain
   :no-members:
   :no-inherited-members:

.. autoclass:: py_recipes.ScoreResult
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.score_corr

.. autofunction:: py_recipes.score_variance

.. autofunction:: py_recipes.score_mutual_info

.. autofunction:: py_recipes.suggest_model_type

.. autofunction:: py_recipes.make_selector

.. autofunction:: py_recipes.make_pattern_selector

.. autoclass:: py_recipes.DatasetVariant
   :no-members:
   :no-inherited-members:

.. autofunction:: py_recipes.bind_scores

.. autofunction:: py_recipes.fill_safe_values

.. autofunction:: py_recipes.rank_best_score

.. autofunction:: py_recipes.tidy_step

..
   api-autodoc-missing:end
