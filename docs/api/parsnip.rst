py-parsnip: Model Specification
=================================

The ``py_parsnip`` package provides a unified interface for specifying and fitting machine learning models.

Core Classes
------------

.. autoclass:: py_parsnip.ModelSpec
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_parsnip.ModelFit
   :members:
   :undoc-members:
   :show-inheritance:

Linear Models
-------------

.. autofunction:: py_parsnip.linear_reg

.. autofunction:: py_parsnip.poisson_reg

.. autofunction:: py_parsnip.gen_additive_mod

.. autofunction:: py_parsnip.glm

Robust & Quantile Models
------------------------

.. autofunction:: py_parsnip.huber_reg

.. autofunction:: py_parsnip.robust_reg

.. autofunction:: py_parsnip.bayesian_ridge

.. autofunction:: py_parsnip.quantile_reg

Tree-Based Models
-----------------

.. autofunction:: py_parsnip.decision_tree

.. autofunction:: py_parsnip.rand_forest

.. autofunction:: py_parsnip.extra_trees

.. autofunction:: py_parsnip.boost_tree

.. autofunction:: py_parsnip.naive_bayes

Support Vector Machines & Instance-Based
-----------------------------------------

.. autofunction:: py_parsnip.svm_rbf

.. autofunction:: py_parsnip.svm_linear

.. autofunction:: py_parsnip.svm_poly

Instance-Based Models
---------------------

.. autofunction:: py_parsnip.nearest_neighbor

.. autofunction:: py_parsnip.mars

.. autofunction:: py_parsnip.mlp

Time Series Models
------------------

.. autofunction:: py_parsnip.arima_reg

.. autofunction:: py_parsnip.prophet_reg

.. autofunction:: py_parsnip.exp_smoothing

.. autofunction:: py_parsnip.seasonal_reg

.. autofunction:: py_parsnip.models.stl_reg.stl_reg
   :no-index:

.. autofunction:: py_parsnip.recursive_reg

.. autofunction:: py_parsnip.neural_prophet_reg

.. autofunction:: py_parsnip.varmax_reg

.. autofunction:: py_parsnip.window_reg

Additional Time Series Models
---------------------------------

.. autofunction:: py_parsnip.tbats_reg

.. autofunction:: py_parsnip.theta_reg

.. autofunction:: py_parsnip.croston_reg

.. autofunction:: py_parsnip.auto_ces

.. autofunction:: py_parsnip.auto_theta

Panel/Grouped Models
---------------------

.. autofunction:: py_parsnip.panel_reg

Hybrid Time Series Models
--------------------------

.. autofunction:: py_parsnip.arima_boost

.. autofunction:: py_parsnip.prophet_boost

.. autofunction:: py_parsnip.lm_boost

.. autofunction:: py_parsnip.stl_boost

.. autofunction:: py_parsnip.ets_boost

.. autofunction:: py_parsnip.gam_boost

.. autofunction:: py_parsnip.lm_gam

Causal Models
-------------

.. autofunction:: py_parsnip.causal_forest

Baseline Models
---------------

.. autofunction:: py_parsnip.null_model

.. autofunction:: py_parsnip.naive_reg

Generic Hybrid Models
---------------------

.. autofunction:: py_parsnip.hybrid_model

Bayesian Models
-----------------

.. autofunction:: py_parsnip.poisson_bayes

.. autofunction:: py_parsnip.logistic_bayes

Special Models
-----------------

.. autofunction:: py_parsnip.rule_fit

.. autofunction:: py_parsnip.pls

.. autofunction:: py_parsnip.bag_tree

Manual Coefficient Models
--------------------------

.. autofunction:: py_parsnip.manual_reg

Engine Registry
---------------

.. automodule:: py_parsnip.engine_registry
   :members:
   :undoc-members:
   :show-inheritance:

Examples
--------

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import linear_reg

   # Create model specification
   spec = linear_reg(penalty=0.1, mixture=0.5)

   # Set engine
   spec = spec.set_engine("sklearn")

   # Fit model
   fit = spec.fit(train_data, "y ~ x1 + x2")

   # Predict
   predictions = fit.predict(test_data)

   # Extract outputs
   outputs, coefs, stats = fit.extract_outputs()

Time Series Model
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import prophet_reg

   # Create Prophet specification
   spec = prophet_reg(
       n_changepoints=25,
       changepoint_prior_scale=0.05,
       seasonality_prior_scale=10.0
   )

   # Fit model
   fit = spec.fit(train_data, "target ~ date + feature1 + feature2")

   # Evaluate on test set
   fit = fit.evaluate(test_data)

   # Extract comprehensive outputs
   outputs, coefs, stats = fit.extract_outputs()

Gradient Boosting
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import boost_tree

   # Try different engines
   xgb_spec = boost_tree(trees=100, tree_depth=6).set_engine("xgboost")
   lgb_spec = boost_tree(trees=100, tree_depth=6).set_engine("lightgbm")
   cat_spec = boost_tree(trees=100, tree_depth=6).set_engine("catboost")

   # Fit and compare
   xgb_fit = xgb_spec.fit(train_data, "y ~ .")
   lgb_fit = lgb_spec.fit(train_data, "y ~ .")
   cat_fit = cat_spec.fit(train_data, "y ~ .")

Quantile Regression
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import boost_tree

   # XGBoost quantile regression (90th percentile)
   spec = boost_tree(trees=100, mode="regression").set_engine(
       "xgboost", objective="reg:quantileerror", quantile_alpha=0.9
   )

   # LightGBM quantile regression
   spec = boost_tree(trees=100, mode="regression").set_engine(
       "lightgbm", objective="quantile", alpha=0.9
   )

Forecasting with forecast()
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import prophet_reg
   from py_workflows import workflow

   # Fit workflow
   wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   wf_fit = wf.fit(train)

   # Generate h-step ahead forecasts with auto date generation
   forecast_df = wf_fit.forecast(horizon=30)  # 30 steps ahead

Read next
---------

..
   api-read-next:start

A spec is ``fit``, then ``predict``. Factory signatures are on the complete reference.

* :doc:`Time series <../user_guide/time_series>`
* Textbook chapter ``06-fitting-models-with-parsnip`` (Fitting models with parsnip)
* Textbook chapter ``36-the-model-catalog-in-depth`` (The model catalog in depth)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   ModelSpec(model_type: str, engine: str = 'sklearn', mode: Literal['regression', 'classification', 'censored', 'unknown'] = 'unknown', args: Mapping[str, Any] = <factory>, date_col: Optional[str] = None, inner_n_jobs: Optional[int] = None) -> None
       Immutable model specification. A ModelSpec defines WHAT model to fit, but doesn't contain fitted artifacts. It's frozen (immutable) so it can be safely reused across multiple fits. All nested collections are deeply fr...
   ModelFit(spec: py_parsnip.model_spec.ModelSpec, fit_data: Dict[str, Any], blueprint: Any, fit_time: Optional[float] = None, evaluation_data: Dict[str, Any] = <factory>, model_name: Optional[str] = None, model_group_name: Optional[str] = None) -> None
       Fitted model container. Unlike ModelSpec, ModelFit is MUTABLE and contains fitted artifacts. It stores everything needed for prediction and extraction. Attributes: spec: Original ModelSpec used for fitting fit_data: D...
   NestedModelFit(spec: py_parsnip.model_spec.ModelSpec, group_col: str, group_fits: Dict[Any, py_parsnip.model_spec.ModelFit], formula: str, group_train_data: Dict[Any, pandas.core.frame.DataFrame]) -> None
       Fitted model with separate fits for each group (panel/grouped modeling). This class is parallel to NestedWorkflowFit but operates at the ModelSpec level, enabling grouped/panel modeling without requiring workflow wrap...
   tidy(fit: Any) -> pandas.core.frame.DataFrame
       Tidy a fitted model that implements ''extract_outputs()''. Parameters ---------- fit: A ''ModelFit'' (or any object whose ''extract_outputs()'' returns ''(outputs, coefficients, stats)'').
   multi_predict(fit: 'Any', new_data: 'pd.DataFrame', type: 'str' = 'numeric', **grid: 'Sequence[float]')
       Predict ''new_data'' from several sub-models of ''fit''. Args: fit: A ''ModelFit'' or ''WorkflowFit''. new_data: Data to predict. type: Prediction type passed to ''predict'' (default ''"numeric"''). **grid: Exactly on...
   glance(fit: Any) -> pandas.core.frame.DataFrame
       One-row model summary. Parameters ---------- fit: A ''ModelFit'', ''WorkflowFit'', or anything else with ''extract_outputs()''.
   augment(fit: Any, new_data: Optional[pandas.core.frame.DataFrame] = None) -> pandas.core.frame.DataFrame
       Original rows with ''.pred'' / ''.resid'' and intervals when available. Parameters ---------- fit: A fitted ''ModelFit'' or ''WorkflowFit'' (anything with ''predict''). new_data: Rows to score. When omitted, the train...
   linear_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a linear regression model specification. Args: penalty: Regularization penalty (0 = no penalty, higher = more penalty) - For sklearn Ridge: maps to 'alpha' - For sklearn ElasticNet: maps to 'alpha' mixture: Mix...
   dynamic_reg(prior_coef_drift: Optional[str] = None, prior_sigma: Optional[str] = None, trend: bool = False, damped_trend: bool = False, seasonal: bool = False, seasonal_period: Optional[int] = None, prior_level_drift: Optional[str] = None, prior_trend_drift: Optional[str] = None, prior_seasonal_drift: Optional[str] = None, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
       Create a dynamic (time-varying-coefficient) Bayesian regression specification. Args: prior_coef_drift: Prior DSL string (see py_bayes.priors.parse_prior) for the standard deviation of EACH coefficient's per-step Gauss...
   prophet_reg(growth: Literal['linear', 'logistic'] = 'linear', changepoint_prior_scale: Optional[float] = None, seasonality_prior_scale: Optional[float] = None, seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', n_changepoints: Optional[int] = None, changepoint_range: Optional[float] = None, seasonality_yearly: Union[Literal['auto'], bool] = 'auto', seasonality_weekly: Union[Literal['auto'], bool] = 'auto', seasonality_daily: Union[Literal['auto'], bool] = 'auto', cap: Optional[float] = None, floor: Optional[float] = None, engine: str = 'prophet') -> py_parsnip.model_spec.ModelSpec
       Create a Prophet regression model specification. Prophet is designed for forecasting time series data with strong seasonal patterns and several seasons of historical data. Args: growth: Trend model ('linear' or 'logis...
   arima_reg(seasonal_period: Optional[int] = None, non_seasonal_ar: Optional[int] = None, non_seasonal_differences: int = 0, non_seasonal_ma: Optional[int] = None, seasonal_ar: int = 0, seasonal_differences: int = 0, seasonal_ma: int = 0, with_intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create an ARIMA model specification. ARIMA models time series by combining: - AR (AutoRegressive): Value depends on past values - I (Integrated): Differencing to make series stationary - MA (Moving Average): Value dep...
   sarimax_reg(non_seasonal_ar: Optional[int] = None, non_seasonal_differences: Optional[int] = None, non_seasonal_ma: Optional[int] = None, seasonal_ar: Optional[int] = None, seasonal_differences: Optional[int] = None, seasonal_ma: Optional[int] = None, seasonal_period: Optional[int] = None, with_intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Specify a SARIMAX (Seasonal ARIMA with eXogenous variables) model. .. deprecated:: sarimax_reg() is deprecated and will be removed in a future version. Use arima_reg() instead, which supports all SARIMAX parameters. S...
   exp_smoothing(seasonal_period: Optional[int] = None, error: Optional[Literal['additive', 'multiplicative']] = 'additive', trend: Optional[Literal['additive', 'multiplicative']] = None, season: Optional[Literal['additive', 'multiplicative']] = None, damping: Optional[bool] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create an Exponential Smoothing model specification. Exponential Smoothing models forecast by weighted averaging of past observations with exponentially decaying weights. Different variants handle trend and seasonalit...
   seasonal_reg(seasonal_period_1: Optional[int] = None, seasonal_period_2: Optional[int] = None, seasonal_period_3: Optional[int] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a Seasonal Decomposition model specification. Uses STL (Seasonal-Trend decomposition using LOESS) to decompose the time series, then fits a forecasting model to the seasonally adjusted series. The final forecas...
   rand_forest(mtry: Optional[int] = None, trees: Optional[int] = None, min_n: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a random forest model specification. Args: mtry: Number of variables to sample at each split - For sklearn: maps to 'max_features' - Default: None -> resolved at fit time to ~p/3 (the R randomForest/ ranger con...
   recursive_reg(base_model: py_parsnip.model_spec.ModelSpec, lags: Union[int, List[int], NoneType] = None, differentiation: Optional[int] = None, steps: Optional[int] = None, series_col: Optional[str] = None, engine: str = 'skforecast') -> py_parsnip.model_spec.ModelSpec
       Create recursive forecasting model specification. Wraps any sklearn-compatible model for multi-step time series forecasting using lagged features and recursive prediction. Args: base_model: Base regression model (rand...
   null_model(strategy: Literal['mean', 'median', 'last'] = 'mean', engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
       Create a null/baseline model specification. The null model predicts a constant value for all observations: - Regression: mean, median, or last value of training outcomes - Classification: mode (most frequent class) of...
   naive_reg(strategy: Literal['naive', 'seasonal_naive', 'drift', 'window'] = 'naive', seasonal_period: Optional[int] = None, window_size: Optional[int] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
       Create a naive forecasting model specification. Naive methods are essential baselines for time series forecasting: - **naive**: Predicts last observed value (random walk) y_t = y_{t-1} - **seasonal_naive** (snaive): P...
   boost_tree(trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, mtry: Union[int, float, NoneType] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, stop_iter: Optional[int] = None, reg_alpha: Optional[float] = None, reg_lambda: Optional[float] = None, quantile: Optional[float] = None, quantiles: Optional[List[float]] = None, seed: Optional[int] = None, engine: str = 'xgboost') -> py_parsnip.model_spec.ModelSpec
       Create a boosted tree model specification. Args: trees: Number of boosting iterations (default depends on engine) - Maps to 'n_estimators' in all engines tree_depth: Maximum tree depth (default depends on engine) - Ma...
   arima_boost(seasonal_period: Optional[int] = None, non_seasonal_ar: int = 0, non_seasonal_differences: int = 0, non_seasonal_ma: int = 0, seasonal_ar: int = 0, seasonal_differences: int = 0, seasonal_ma: int = 0, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, engine: str = 'hybrid_arima_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create an ARIMA + XGBoost hybrid model specification. This hybrid model combines the strengths of both methods: - ARIMA captures linear temporal patterns and autocorrelation - XGBoost captures non-linear patterns in t...
   prophet_boost(growth: Literal['linear', 'logistic'] = 'linear', changepoint_prior_scale: Optional[float] = None, seasonality_prior_scale: Optional[float] = None, seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', n_changepoints: Optional[int] = None, changepoint_range: Optional[float] = None, seasonality_yearly: Union[Literal['auto'], bool] = 'auto', seasonality_weekly: Union[Literal['auto'], bool] = 'auto', seasonality_daily: Union[Literal['auto'], bool] = 'auto', trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, engine: str = 'hybrid_prophet_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create a Prophet + XGBoost hybrid model specification. This hybrid model combines the strengths of both methods: - Prophet captures trend, seasonality, and holiday effects - XGBoost captures non-linear patterns in the...
   mars(num_terms: Optional[int] = None, prod_degree: Optional[int] = None, prune_method: Optional[str] = None, engine: str = 'pyearth') -> py_parsnip.model_spec.ModelSpec
       Create a MARS (Multivariate Adaptive Regression Splines) model specification. MARS is an adaptive procedure for regression that uses piecewise linear basis functions (hinge functions) to model non-linear relationships...
   poisson_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a Poisson regression model specification. Poisson regression is a generalized linear model (GLM) for count data. It uses a log link function and assumes the response follows a Poisson distribution, making it id...
   zero_inflated_reg(dist: Literal['poisson', 'negbin'] = 'poisson', inflation: Literal['logit', 'probit'] = 'logit', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a zero-inflated count model specification. ''dist="negbin"'' uses ''ZeroInflatedNegativeBinomialP''. The inflation equation uses the same predictors as the count equation.
   hurdle_reg(dist: Literal['poisson', 'negbin'] = 'poisson', zerodist: Literal['poisson', 'negbin'] = 'poisson', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a hurdle count model specification. ''dist'' is the positive-count distribution. ''zerodist'' is the distribution used for the hurdle (zero vs positive) equation.
   gen_additive_mod(select_features: Optional[bool] = None, adjust_deg_free: Union[int, float, NoneType] = None, engine: str = 'pygam') -> py_parsnip.model_spec.ModelSpec
       Create a Generalized Additive Model (GAM) specification. GAMs extend linear models by replacing linear terms with smooth functions, allowing automatic detection of non-linear relationships while maintaining interpreta...
   decision_tree(tree_depth: Optional[int] = None, min_n: Optional[int] = None, cost_complexity: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a decision tree model specification. Args: tree_depth: Maximum depth of the tree - For sklearn: maps to 'max_depth' - Default: None -> resolved at fit time by the frequency-adaptive resolver to a conservative,...
   nearest_neighbor(neighbors: Optional[int] = None, weight_func: Optional[str] = None, dist_power: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a k-nearest neighbors model specification. Args: neighbors: Number of neighbors to use for predictions - For sklearn: maps to 'n_neighbors' - Default: 5 weight_func: Weight function used in prediction - For skl...
   panel_reg(random_effects: Optional[str] = 'intercept', penalty: Optional[float] = None, intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a panel regression model specification with random effects. Panel regression (mixed linear effects models) are used for data with grouped/hierarchical structure where observations within groups are correlated....
   svm_rbf(cost: Optional[float] = None, rbf_sigma: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a support vector machine model specification with RBF kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying training p...
   svm_linear(cost: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a support vector machine model specification with linear kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying trainin...
   svm_poly(cost: Optional[float] = None, degree: Optional[int] = None, scale_factor: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a support vector machine model specification with polynomial kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying tra...
   mlp(hidden_units: Union[int, Tuple[int, ...], NoneType] = None, penalty: Optional[float] = None, epochs: Optional[int] = None, learn_rate: Optional[float] = None, activation: Optional[str] = None, early_stopping: Optional[bool] = None, validation_fraction: Optional[float] = None, n_iter_no_change: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a multi-layer perceptron (neural network) model specification. Args: hidden_units: Number of hidden units in each layer - For sklearn: maps to 'hidden_layer_sizes' - Can be int (single hidden layer) or tuple (m...
   bag_tree(trees: Optional[int] = None, min_n: Optional[int] = None, cost_complexity: Optional[float] = None, tree_depth: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a bagged tree model specification. Bagging (Bootstrap Aggregating) creates an ensemble of decision trees by training each tree on a bootstrap sample of the data. Reduces variance and overfitting compared to a s...
   hybrid_model(model1: Optional[py_parsnip.model_spec.ModelSpec] = None, model2: Optional[py_parsnip.model_spec.ModelSpec] = None, strategy: Literal['residual', 'sequential', 'weighted', 'custom_data'] = 'residual', weight1: float = 0.5, weight2: float = 0.5, split_point: Union[int, float, str, NoneType] = None, blend_predictions: str = 'weighted', engine: str = 'generic_hybrid') -> py_parsnip.model_spec.ModelSpec
       Create a generic hybrid model combining two arbitrary models. This provides flexibility to combine any two models with different strategies for how they interact. Strategies: ----------- 1. **residual** (default): - T...
   manual_reg(coefficients: Optional[Dict[str, float]] = None, intercept: Optional[float] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
       Create a manual regression model with user-specified coefficients. This model type allows you to manually specify coefficients instead of fitting them from data. Useful for: - Comparing with external/pre-existing mode...
   rule_fit(max_rules: Optional[int] = None, tree_depth: Optional[int] = None, penalty: Optional[float] = None, tree_generator: Optional[str] = None, engine: str = 'imodels', trees: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[int] = None) -> py_parsnip.model_spec.ModelSpec
       Create a RuleFit model specification. RuleFit is an interpretable rule-based model that combines: 1. Linear model on original features 2. Rules extracted from decision trees 3. L1 regularization for sparsity Args: max...
   rule_fit_penalty_path(fit)
       Lasso path of a fitted ''engine="xrf"'' rule_fit. Returns a DataFrame ''penalty'' (decreasing; first value is lambda_max, where every coefficient is zero) and ''n_nonzero'' (non-zero linear + rule terms at that penalty).
   rule_fit_multi_predict(fit, new_data, penalty=None)
       Predictions at several penalties from one fitted ''engine="xrf"'' rule_fit. Mirrors ''parsnip::multi_predict'': the rules are generated once and only the lasso coefficients change. Returns a long DataFrame with ''pena...
   cubist_rules(committees: int = 1, neighbors: int = 0, max_rules: Optional[int] = None, engine: str = 'cubist') -> py_parsnip.model_spec.ModelSpec
       Create a Cubist rule-based regression model specification. Args: committees: Number of committee members (1-100). Each committee after the first is fit to outcomes adjusted by the errors of the previous one; predictio...
   C5_rules(trees: int = 1, min_n: int = 2, engine: str = 'c5') -> py_parsnip.model_spec.ModelSpec
       Create a C5-style rule-based classification model specification. Args: trees: Number of boosted rule sets (1-100). ''1'' fits a single rule set; larger values run SAMME boosting and combine the rule sets with a weight...
   window_reg(window_size: Optional[int] = None, method: Literal['mean', 'median', 'weighted_mean'] = 'mean', weights: Optional[List[float]] = None, min_periods: Optional[int] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
       Create a sliding window forecasting model specification. Uses rolling window aggregates for forecasting. Unlike recursive_reg (which uses lagged features + ML models), window_reg applies simple aggregation functions (...
   add_conformal_intervals(outputs_df: pandas.core.frame.DataFrame, conformal_preds: pandas.core.frame.DataFrame, on: Union[str, List[str], NoneType] = None, how: str = 'left') -> pandas.core.frame.DataFrame
       Merge conformal prediction intervals into outputs DataFrame from extract_outputs(). Preserves all metadata (model, model_group_name, group, date, split, actuals, fitted, etc.) while adding conformal interval columns (...
   save_result_bundle(outputs: 'pd.DataFrame', coefficients: 'pd.DataFrame', stats: 'pd.DataFrame', path: 'Union[str, Path]', processed_data: 'Optional[pd.DataFrame]' = None) -> 'Path'
       Write a three-DataFrame result bundle to ''path'' (a directory). Each frame is written as a CSV file (without its index). Datetime columns are written as ISO strings. ''bundle_meta.json'' lists the datetime columns an...
   load_result_bundle(path: 'Union[str, Path]') -> 'Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]'
       Load a bundle written by :func:'save_result_bundle'. Returns ''(outputs, coefficients, stats, processed_data)''. ''processed_data'' is ''None'' when the optional fourth frame was not saved. The frames come back with a...
   poisson_bayes(prior_intercept: str = 'normal(0, 10)', prior_coefs: str = 'normal(0, 5)', draws: int = 2000, tune: int = 1000, chains: int = 4, target_accept: float = 0.95, random_seed: Optional[int] = None, progressbar: bool = True, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
       Bayesian Poisson regression for count data. Uses log link: log(λ) = α + βX where λ is the expected count (Poisson rate parameter). Args: prior_intercept: Prior specification for intercept (string DSL) prior_coefs: Pri...
   logistic_bayes(prior_intercept: str = 'normal(0, 10)', prior_coefs: str = 'normal(0, 5)', draws: int = 2000, tune: int = 1000, chains: int = 4, target_accept: float = 0.95, random_seed: Optional[int] = None, progressbar: bool = True, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
       Bayesian logistic regression for binary classification. Uses logit link: logit(p) = α + βX where p is the probability of the positive class. Args: prior_intercept: Prior specification for intercept (string DSL) prior_...
   neural_prophet_reg(growth: Literal['linear', 'discontinuous', 'off'] = 'linear', n_changepoints: Optional[int] = None, changepoints_range: float = 0.8, trend_reg: Optional[float] = None, yearly_seasonality: Union[Literal['auto'], bool, int] = 'auto', weekly_seasonality: Union[Literal['auto'], bool, int] = 'auto', daily_seasonality: Union[Literal['auto'], bool, int] = 'auto', seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', seasonality_reg: Optional[float] = None, n_lags: int = 0, ar_reg: Optional[float] = None, num_hidden_layers: int = 0, d_hidden: Optional[int] = None, epochs: Optional[int] = None, learning_rate: Optional[float] = None, batch_size: Optional[int] = None, loss_func: Literal['Huber', 'MSE', 'MAE'] = 'Huber', quantiles: Optional[List[float]] = None, device: Literal['auto', 'cpu', 'cuda', 'mps'] = 'auto', random_seed: Optional[int] = None, engine: str = 'neuralprophet') -> py_parsnip.model_spec.ModelSpec
       Create a NeuralProphet regression model specification. NeuralProphet combines Prophet's decomposable model with neural network autoregression (AR-Net) for improved forecasting accuracy. Args: growth: Trend type - 'lin...
   tbats_reg(seasonal_period: Optional[List[int]] = None, use_arma_errors: bool = True, use_box_cox: Optional[bool] = None, use_trend: Optional[bool] = None, use_damped_trend: Optional[bool] = None, engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
       Create a TBATS regression model specification. TBATS (Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend and Seasonal components) handles complex seasonal patterns including multiple seasonalities....
   theta_reg(seasonal_period: Optional[int] = None, decomposition_type: str = 'multiplicative', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
       Create a Theta method regression model specification. The Theta method decomposes a time series using two theta lines and combines them for forecasting. Parameters ---------- seasonal_period : int, optional Period of...
   adam_reg(error: Optional[str] = None, trend: Optional[str] = None, season: Optional[str] = None, distribution: Optional[str] = None, orders: Optional[Any] = None, engine: str = 'smooth') -> py_parsnip.model_spec.ModelSpec
       Create an ADAM (Augmented Dynamic Adaptive Model) specification. ADAM estimates ETS states, ARIMA structure and exogenous regression coefficients jointly in one state-space model, under a selectable error distribution...
   neural_forecast_reg(horizon: int = 12, input_size: Optional[int] = None, max_steps: int = 200, learn_rate: float = 0.001, n_pool_kernel_size: Optional[Sequence[int]] = None, n_freq_downsample: Optional[Sequence[int]] = None, scaler_type: str = 'standard', levels: Optional[Sequence[int]] = None, random_seed: int = 1, engine: str = 'nhits') -> py_parsnip.model_spec.ModelSpec
       Create a neural forecasting specification (Nixtla ''neuralforecast''). This is a **raw-path time series model** (like ''arima_reg'' / ''prophet_reg''): it requires a date column and is fitted through ''fit_raw''/''pre...
   discrim_linear(penalty: Optional[float] = None, regularization_method: Optional[str] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Linear Discriminant Analysis (LDA) model specification. LDA fits a Gaussian density to each class assuming all classes share one covariance matrix, which yields linear decision boundaries. It mirrors R's ''di...
   discrim_quad(regularization: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Quadratic Discriminant Analysis (QDA) model specification. QDA fits a Gaussian density to each class with its own covariance matrix, which yields quadratic decision boundaries. It mirrors R's ''discrim::discr...
   survival_reg(dist: Optional[str] = None, penalty: Optional[float] = None, engine: str = 'lifelines') -> py_parsnip.model_spec.ModelSpec
       Create a censored (survival) regression model specification. Port of R ''censored::survival_reg()''. The outcome is a ''(time, event)'' pair rather than a single scalar, so this model uses py-parsnip's **raw path** ('...
   proportional_hazards(penalty: Optional[float] = None, engine: str = 'lifelines') -> py_parsnip.model_spec.ModelSpec
       Cox proportional hazards model. Thin wrapper around :func:'survival_reg' with ''dist="cox"''. Coefficients are log-hazard-ratios. Prediction intervals use ''type="pred_int"''. Parameters ---------- penalty : float, op...
   croston_reg(method: str = 'classic', alpha: Optional[float] = None, engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
       Create a Croston's method regression model specification. Croston's method is designed for intermittent demand forecasting where many time periods have zero demand. Parameters ---------- method : str, default="classic...
   varmax_reg(non_seasonal_ar: Optional[int] = None, non_seasonal_ma: Optional[int] = None, trend: Literal['n', 'c', 't', 'ct'] = 'c', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a VARMAX model specification. VARMAX extends ARIMA to multivariate time series, modeling how multiple variables evolve together over time with cross-dependencies. Args: non_seasonal_ar: AR order (p) - number of...
   vecm_reg(k_ar_diff: int = 1, coint_rank: int = 1, deterministic: Literal['n', 'co', 'ci', 'lo', 'li'] = 'n', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a VECM specification. Formula syntax is multivariate: ''"y1 + y2 ~ x"'' (at least two outcomes). ''k_ar_diff'' is the number of lagged differences. ''coint_rank'' must be at least 1 and strictly less than the n...
   dynamic_factor_reg(k_factors: int = 1, factor_order: int = 1, error_order: int = 0, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a dynamic-factor specification. Formula syntax is multivariate: ''"y1 + y2 ~ ."''. ''k_factors'' must be strictly less than the number of outcomes. ''factor_order'' is the AR order of the factors. ''error_order...
   nnetar_reg(non_seasonal_ar: int = 2, seasonal_period: int = 0, seasonal_ar: int = 1, hidden_units: int = 2, decay: float = 0.1, repeats: int = 1, max_iter: int = 200, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create an nnetar model specification. ''seasonal_period=0'' means no seasonal lags. ''repeats'' fits that many networks from different seeds and averages their forecasts. ''decay'' is the L2 penalty (sklearn ''alpha'').
   temporal_hierarchy(seasonal_period: int = 12, agg_period: int = 3, method: Literal['bottom_up', 'average'] = 'bottom_up', engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
       Create a two-level temporal hierarchy specification. ''agg_period'' must be at least 2 and must divide ''seasonal_period''. ''method="bottom_up"'' returns the seasonal-naive forecast of the base series. ''method="aver...
   pls(num_comp: Optional[int] = None, predictor_prop: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Partial Least Squares regression model specification. PLS regression finds latent components that maximize covariance between predictors and outcomes, providing dimension reduction while maintaining predictiv...
   stl_reg(seasonal_period: Optional[int] = None, trend_deg: int = 1, seasonal_deg: int = 1, low_pass_deg: int = 1, robust: bool = False, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create an STL decomposition regression model specification. STL (Seasonal and Trend decomposition using Loess) decomposes a time series into trend, seasonal, and remainder components, then fits an ARIMA model to the s...
   extra_trees(trees: Optional[int] = None, min_n: Optional[int] = None, mtry: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create an Extra Trees regression model specification. Extra Trees (Extremely Randomized Trees) is an ensemble method that builds multiple decision trees with random splits. Parameters ---------- trees : int, optional...
   naive_bayes(smoothness: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Naive Bayes classification model specification. Naive Bayes classifiers are probabilistic classifiers based on Bayes' theorem with strong independence assumptions. Parameters ---------- smoothness : float, op...
   causal_forest(n_estimators: int = 200, max_depth: Optional[int] = None, min_samples_leaf: int = 5, engine: str = 'econml') -> py_parsnip.model_spec.ModelSpec
       Create a causal forest model specification for treatment effect estimation. Uses econml's CausalForestDML (Double Machine Learning) to estimate heterogeneous treatment effects via a causal forest. Note: This model use...
   garch_reg(p: int = 1, q: int = 1, o: int = 0, mean: str = 'constant', ar_lags: int = 1, distribution: str = 'normal', return_type: str = 'none', vol: str = 'garch', power: float = 2.0, ma_order: int = 0, engine: str = 'arch') -> py_parsnip.model_spec.ModelSpec
       Mean model plus GARCH(p, q) conditional variance. Exogenous regressors: any non-date predictors on the formula RHS (''"r ~ x1 + x2 + date"'') enter the *mean* equation (arch ''mean="LS"'' for a constant/zero mean, ''m...
   garch_multivariate_reg(type: str = 'dcc', p: int = 1, q: int = 1, a_order: int = 1, b_order: int = 1, distribution: str = 'normal', engine: str = 'mgarch') -> py_parsnip.model_spec.ModelSpec
       Multivariate GARCH with constant (CCC) or dynamic (DCC) conditional correlation. The formula is multivariate, ''"r1 + r2 + r3 ~ date"'' (at least two outcome series, typically returns). Exogenous regressors are not su...
   stoch_vol_reg(mean: str = 'constant', distribution: str = 'normal', return_type: str = 'none', engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
       Stochastic volatility (SV) model with an AR(1) latent log-variance. Port of R ''bayesmodels::svm_reg'' / ''stochvol::svsample'':: r_t = mu + x_t' beta + exp(h_t / 2) * z_t h_t = mu_h + phi * (h_{t-1} - mu_h) + sigma_h...
   arfima_reg(non_seasonal_ar: int = 0, fractional_d: Union[float, str, NoneType] = 'estimate', non_seasonal_ma: int = 0, non_seasonal_differences: int = 0, with_intercept: bool = True, method: str = 'whittle', engine: str = 'mle') -> py_parsnip.model_spec.ModelSpec
       Create an ARFIMA(p, d, q) model specification. Args: non_seasonal_ar: AR order ''p'' (exact order, non-negative int). fractional_d: The fractional memory parameter ''d''. - ''"estimate"'' (default) or ''None'': estima...
   markov_switch_reg(k_regimes: int = 2, order: int = 0, switching_variance: bool = True, switching_exog: bool = True, search_reps: int = 10, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Hamilton regime-switching model. ''order=0'' fits ''statsmodels'' ''MarkovRegression'' (regime-specific intercept, optional regime-specific slopes and variance). ''order>0'' fits ''MarkovAutoregression'' (AR(order) wi...
   unobs_comp_reg(level: str = 'local level', seasonal_period: Optional[int] = None, stochastic_seasonal: bool = True, autoregressive: Optional[int] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Structural time-series model: stochastic level / trend (+ seasonal, AR, regression). ''level'' is any ''statsmodels'' specification string, e.g. ''"local level"'', ''"local linear trend"'', ''"smooth trend"''. Predict...
   tlearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
       Create a T-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. Th...
   slearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
       Create an S-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
   xlearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
       Create an X-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
   rlearner_reg(base_model: Optional[Any] = None, n_folds: int = 2, propensity_clip: float = 0.01, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
       Create an R-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
   lm_boost(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_lm_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create a Linear Regression + Gradient Boosting hybrid model specification. This hybrid model combines the strengths of both methods: - Linear regression captures linear relationships - Gradient boosting captures non-l...
   ets_boost(error: str = 'add', trend: Optional[str] = None, seasonal: Optional[str] = None, seasonal_period: Optional[int] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_ets_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create an ETS + XGBoost hybrid model specification. Fits an ETS model first, then boosts the residuals with XGBoost. Parameters ---------- error : str, default="add" Error type ("add" or "mul"). trend : str or None, d...
   gam_boost(select_features: Optional[bool] = None, n_splines: Optional[int] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_gam_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create a GAM + XGBoost hybrid model specification. Fits a GAM model first, then boosts the residuals with XGBoost. Fitting requires the optional ''gam'' extra (''pip install "py-tidymodels[gam]"''). Importing this fun...
   stl_boost(season_period: int = 12, trend_deg: int = 1, seasonal_deg: int = 1, robust: Optional[bool] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_stl_xgboost') -> py_parsnip.model_spec.ModelSpec
       Create an STL + XGBoost hybrid model specification. Decomposes the time series using STL, then fits XGBoost on the remainder. Parameters ---------- season_period : int, default=12 Period of the seasonal component (mus...
   lm_gam(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, n_splines: int = 10, select_splines: bool = False, engine: str = 'hybrid_lm_gam') -> py_parsnip.model_spec.ModelSpec
       Create an LM + GAM residuals model specification. Fits a two-stage hybrid model: 1. Linear model (OLS/Ridge/Lasso/ElasticNet) on X → y 2. LinearGAM (pygam) on X → (y - linear_pred) Combined prediction: linear_pred + g...
   quantile_reg(quantile: float = 0.5, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a quantile regression model specification. Quantile regression estimates conditional quantiles of the response, making it useful for: - Robust estimation (median regression is less sensitive to outliers) - Pred...
   bayesian_ridge(alpha_1: float = 1e-06, alpha_2: float = 1e-06, lambda_1: float = 1e-06, lambda_2: float = 1e-06, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Bayesian Ridge regression model specification. Bayesian Ridge regression estimates a probabilistic model of the regression problem using priors on the precision of noise and coefficients. It automatically det...
   huber_reg(epsilon: float = 1.35, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a Huber regression model specification. Huber regression uses a loss function that is quadratic for small residuals and linear for large residuals, making it robust to outliers while still being efficient for n...
   glm(family: str = 'gaussian', link: Optional[str] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a Generalized Linear Model specification. GLMs model the relationship between predictors and response through: - A random component (distribution family) - A systematic component (linear predictor) - A link fun...
   logistic_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
       Create a logistic regression specification. Args: penalty: Regularization amount. ''None'' uses sklearn's default ''C=1''. ''0'' is unpenalized (a very large ''C''). Positive values map to ''C = 1 / penalty''. mixture...
   robust_reg(m_estimator: str = 'huber', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
       Create a Robust Regression model specification. Robust regression uses M-estimators to downweight observations with large residuals, making the regression resistant to outliers. Args: m_estimator: Type of M-estimator...
   auto_theta(season_length: Optional[int] = None, decomposition_type: str = 'multiplicative', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
       Create an Auto Theta model specification. The Theta method decomposes a time series using the theta coefficient, applies linear regression to modified series, then combines forecasts. AutoTheta automatically selects t...
   auto_ces(season_length: Optional[int] = None, model: str = 'Z', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
       Create an Auto CES (Complex Exponential Smoothing) model specification. CES uses complex-valued smoothing parameters to capture both level and growth rate dynamics. AutoCES automatically selects the best model specifi...
   chronos_reg(prediction_length: Optional[int] = None, quantile_levels: Optional[Sequence[float]] = None, model_id: str = 'amazon/chronos-2', revision: Optional[str] = None, device: Optional[str] = None, cache_dir: Optional[str] = None, id_column: Optional[str] = None, allow_download: bool = False, engine: str = 'brulee_chronos') -> py_parsnip.model_spec.ModelSpec
       Create a Chronos-2 forecasting specification. This is a raw-path time series model (like ''arima_reg''). ''fit'' requires a datetime column or a ''DatetimeIndex''; that column orders each series and is not a covariate...
   influence_outliers(fit_or_outputs: 'Any', cooks_threshold: 'ThresholdLike' = '4/n', resid_threshold: 'Optional[float]' = 3.0, leverage_threshold: 'ThresholdLike' = None) -> 'pd.DataFrame'
       Return training rows flagged as influential / outlying. A row is flagged when ANY active rule fires: - ''cooks_d > cooks_threshold'' (default ''"4/n"'') - ''|student_resid| > resid_threshold'' (default ''3.0'') - ''le...
   heteroscedasticity_tests(residuals: 'Any', exog: 'Any', endog: 'Optional[Any]' = None, tests: 'Optional[Iterable[str]]' = None, alternative: 'str' = 'increasing', drop: 'Optional[float]' = None, white_max_cells: 'Optional[int]' = 20000000, _warn_skip: 'bool' = True) -> 'pd.DataFrame'
       Run Breusch-Pagan, White and Goldfeld-Quandt tests on a regression fit. Null hypothesis for every test is homoscedastic errors, so a small ''p_value'' indicates heteroscedasticity. A test that cannot be computed (too...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_parsnip.NestedModelFit
   :no-members:
   :no-inherited-members:

.. autofunction:: py_parsnip.tidy

.. autofunction:: py_parsnip.multi_predict

.. autofunction:: py_parsnip.glance

.. autofunction:: py_parsnip.augment

.. autofunction:: py_parsnip.dynamic_reg

.. autofunction:: py_parsnip.sarimax_reg

.. autofunction:: py_parsnip.zero_inflated_reg

.. autofunction:: py_parsnip.hurdle_reg

.. autofunction:: py_parsnip.rule_fit_penalty_path

.. autofunction:: py_parsnip.rule_fit_multi_predict

.. autofunction:: py_parsnip.cubist_rules

.. autofunction:: py_parsnip.C5_rules

.. autofunction:: py_parsnip.add_conformal_intervals

.. autofunction:: py_parsnip.save_result_bundle

.. autofunction:: py_parsnip.load_result_bundle

.. autofunction:: py_parsnip.adam_reg

.. autofunction:: py_parsnip.neural_forecast_reg

.. autofunction:: py_parsnip.discrim_linear

.. autofunction:: py_parsnip.discrim_quad

.. autofunction:: py_parsnip.survival_reg

.. autofunction:: py_parsnip.proportional_hazards

.. autofunction:: py_parsnip.vecm_reg

.. autofunction:: py_parsnip.dynamic_factor_reg

.. autofunction:: py_parsnip.nnetar_reg

.. autofunction:: py_parsnip.temporal_hierarchy

.. autofunction:: py_parsnip.garch_reg

.. autofunction:: py_parsnip.garch_multivariate_reg

.. autofunction:: py_parsnip.stoch_vol_reg

.. autofunction:: py_parsnip.arfima_reg

.. autofunction:: py_parsnip.markov_switch_reg

.. autofunction:: py_parsnip.unobs_comp_reg

.. autofunction:: py_parsnip.tlearner_reg

.. autofunction:: py_parsnip.slearner_reg

.. autofunction:: py_parsnip.xlearner_reg

.. autofunction:: py_parsnip.rlearner_reg

.. autofunction:: py_parsnip.logistic_reg

.. autofunction:: py_parsnip.chronos_reg

.. autofunction:: py_parsnip.influence_outliers

.. autofunction:: py_parsnip.heteroscedasticity_tests

..
   api-autodoc-missing:end
