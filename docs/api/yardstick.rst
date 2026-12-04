py-yardstick: Model Metrics
=============================

The ``py_yardstick`` package provides 25 predictive metrics plus 4 diagnostic tests for regression, classification, probabilistic forecasting, and model selection.

Main Functions
--------------

Metric Set
~~~~~~~~~~

.. autofunction:: py_yardstick.metric_set

Regression Metrics (10)
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_yardstick.rmse

.. autofunction:: py_yardstick.mae

.. autofunction:: py_yardstick.mape

.. autofunction:: py_yardstick.smape

.. autofunction:: py_yardstick.mase

.. autofunction:: py_yardstick.r_squared

.. autofunction:: py_yardstick.rsq_trad

.. autofunction:: py_yardstick.adjusted_r_squared

.. autofunction:: py_yardstick.rse

.. autofunction:: py_yardstick.mda

Probabilistic Metrics (2)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_yardstick.crps

.. autofunction:: py_yardstick.pinball_loss

Classification Metrics (10)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_yardstick.accuracy

.. autofunction:: py_yardstick.precision

.. autofunction:: py_yardstick.recall

.. autofunction:: py_yardstick.f_meas

.. autofunction:: py_yardstick.specificity

.. autofunction:: py_yardstick.bal_accuracy

.. autofunction:: py_yardstick.mcc

.. autofunction:: py_yardstick.roc_auc

.. autofunction:: py_yardstick.log_loss

.. autofunction:: py_yardstick.brier_score

Information Criteria (3)
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_yardstick.aic
.. autofunction:: py_yardstick.bic
.. autofunction:: py_yardstick.hqic

Information criteria for model selection. Lower values indicate better model fit,
penalizing complexity differently:

- **AIC**: :math:`2k - 2\ln(\hat{L})` — asymptotically efficient
- **BIC**: :math:`k\ln(n) - 2\ln(\hat{L})` — consistent model selection
- **HQIC**: :math:`2k\ln(\ln(n)) - 2\ln(\hat{L})` — intermediate penalty

Where :math:`k` = number of parameters, :math:`n` = sample size.
All three are compatible with :func:`metric_set`.

**Example:**

.. code-block:: python

   from py_yardstick import aic, bic, hqic, metric_set, rmse

   ic_metrics = metric_set(aic, bic, hqic, rmse)
   results = ic_metrics(truth, estimate, n_params=5)

Diagnostic Tests (4)
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: py_yardstick.durbin_watson

.. autofunction:: py_yardstick.ljung_box

.. autofunction:: py_yardstick.shapiro_wilk

.. autofunction:: py_yardstick.adf_test

Examples
--------

Individual Metrics
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_yardstick import rmse, mae, r_squared

   # Calculate metrics (returns DataFrames)
   rmse_df = rmse(y_true, y_pred)
   mae_df = mae(y_true, y_pred)
   r2_df = r_squared(y_true, y_pred)

   # Extract scalar values
   rmse_val = rmse(y_true, y_pred).iloc[0]["value"]
   mae_val = mae(y_true, y_pred).iloc[0]["value"]
   r2_val = r_squared(y_true, y_pred).iloc[0]["value"]

Metric Set
~~~~~~~~~~

.. code-block:: python

   from py_yardstick import metric_set, rmse, mae, r_squared

   # Create metric set
   metrics = metric_set(rmse, mae, r_squared)

   # Evaluate
   results = metrics(y_true, y_pred)
   print(results)
   #      metric     value
   # 0      rmse  5.234567
   # 1       mae  4.123456
   # 2 r_squared  0.856789

Probabilistic Metrics
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_yardstick import crps, pinball_loss

   # CRPS for probabilistic forecasts
   crps_val = crps(y_true, y_pred, y_std)

   # Pinball loss for quantile regression
   pinball_val = pinball_loss(y_true, y_quantile_pred, quantile=0.9)

With DataFrames
~~~~~~~~~~~~~~~

.. code-block:: python

   from py_yardstick import metric_set, rmse, mae
   import pandas as pd

   # DataFrame with predictions
   df = pd.DataFrame({
       'truth': [1, 2, 3, 4, 5],
       'estimate': [1.1, 2.2, 2.9, 4.1, 4.8]
   })

   # Evaluate directly on DataFrame
   metrics = metric_set(rmse, mae)
   results = metrics(df['truth'], df['estimate'])

Classification Metrics
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_yardstick import metric_set, accuracy, precision, recall, f1_score
   import numpy as np

   # Binary classification
   y_true = np.array([0, 1, 1, 0, 1, 1, 0, 1])
   y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 1])

   # Evaluate classification metrics
   metrics = metric_set(accuracy, precision, recall, f1_score)
   results = metrics(y_true, y_pred)
   print(results)
   #       .metric     value
   # 0    accuracy  0.875000
   # 1   precision  1.000000
   # 2      recall  0.800000
   # 3    f1_score  0.888889

Read next
---------

..
   api-read-next:start

Metric functions read a ``.pred`` column. ``r_squared`` is the name on the function.

* Textbook chapter ``09-judging-model-effectiveness`` (Judging model effectiveness)
* Textbook chapter ``95-wape-gini-calibration-and-shared-residuals`` (WAPE, Gini, calibration and shared residuals)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   register_metric_direction(name: str, direction: str) -> None
       Declare whether a metric is better when larger or smaller. Args: name: Metric name as it appears in the ''metric'' column (case-insensitive). direction: ''"maximize"'' or ''"minimize"''.
   get_metric_direction(name: str) -> Optional[str]
       Return ''"maximize"'', ''"minimize"'', or ''None'' if not registered.
   resolve_metric_direction(name: str, *, stacklevel: int = 2) -> str
       Return ''"maximize"'' or ''"minimize"'' for a metric name. Resolution order (name is lower-cased for the registry and table): 1. Registry (''register_metric_direction''). 2. ''.direction'' attribute on the same-named...
   BUILTIN_METRIC_DIRECTIONS <mappingproxy>
   TARGET_VALUED_METRICS <mappingproxy>
   DIAGNOSTIC_METRICS <frozenset>
       frozenset() -> empty frozenset object frozenset(iterable) -> frozenset object Build an immutable unordered collection of unique elements.
   dm_test(e1, e2, h: int = 1, loss: Union[str, Callable] = 'squared', hln: bool = True, alternative: str = 'two-sided') -> pandas.core.frame.DataFrame
       Diebold-Mariano test of equal predictive accuracy. The loss differential is ''d = L(e1) - L(e2)''; a negative statistic means forecast 1 is more accurate. The long-run variance uses Newey-West (rectangular kernel, ''h...
   crps_from_quantiles(truth, quantile_preds, alphas: Optional[Sequence[float]] = None)
       CRPS approximated from a quantile grid: ''2 * mean_alpha pinball(alpha)''. This is the quantile-score representation of the CRPS (exact in the limit of a dense grid), so it equals twice ''quantile_score''.
   quantile_score_grid(truth, quantile_preds, alphas: Optional[Sequence[float]] = None)
       Mean pinball loss at each quantile level. Returns: DataFrame with columns ''quantile'', ''metric'' (''pinball_loss''), ''value''.
   newsvendor_cost(truth, quantile_forecasts, cu: float, co: float) -> pandas.core.frame.DataFrame
       Average asymmetric linear (newsvendor) cost of nominations. ''cost = cu * max(y - q, 0) + co * max(q - y, 0)'': ''cu'' per unit of shortfall (underage), ''co'' per unit of surplus (overage). The cost-optimal nominatio...
   bias(truth, estimate, **kwargs) -> pandas.core.frame.DataFrame
       Mean forecast error ''mean(estimate - truth)''; positive = over-forecasting.
   tracking_signal(truth, estimate, **kwargs) -> pandas.core.frame.DataFrame
       Tracking signal ''sum(estimate - truth) / MAD'' (cumulative error in MADs). Sustained values beyond roughly +/-4 indicate a biased forecast. Returns NaN if the mean absolute deviation is zero.
   pit_values(truth, quantile_preds, alphas: Optional[Sequence[float]] = None) -> numpy.ndarray
       PIT value per observation by linear interpolation of the quantile function. Outside the outermost quantile levels the PIT is clipped to 0 / 1.
   pit_histogram(truth, quantile_preds, alphas: Optional[Sequence[float]] = None, bins: int = 10) -> pandas.core.frame.DataFrame
       PIT histogram data: ''bin_lower'', ''bin_upper'', ''count'', ''density''. A calibrated forecast gives density ~ 1 in every bin.
   reliability_data(truth, quantile_preds, alphas: Optional[Sequence[float]] = None) -> pandas.core.frame.DataFrame
       Reliability data: nominal level vs observed frequency ''mean(y <= q_alpha)''.
   rmse(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Root mean squared error. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consistency with metric_set) Returns: DataFrame with columns: metric, value Examples: >>> truth = pd.S...
   mse(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Mean squared error. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consistency with metric_set) Returns: DataFrame with columns: metric, value Examples: >>> mse(pd.Series([1....
   mae(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Mean absolute error. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consistency with metric_set) Returns: DataFrame with columns: metric, value Examples: >>> truth = pd.Serie...
   mape(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Mean absolute percentage error. Note: MAPE is undefined when truth contains zeros. Zero-actual policy: rows with ''truth == 0'' are EXCLUDED from the mean (not scored as inf or 0), and a ''UserWarning'' reporting how...
   smape(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Symmetric mean absolute percentage error. SMAPE is bounded between 0 and 200, and handles zeros better than MAPE. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consistency w...
   mase(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, train: Optional[pandas.core.series.Series] = None, m: int = 1, **kwargs) -> pandas.core.frame.DataFrame
       Mean absolute scaled error. MASE scales MAE by the naive forecast MAE on the training data. Requires training data to compute the scaling factor. Args: truth: Actual values (test data) estimate: Predicted values (test...
   r_squared(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Coefficient of determination (R²). Standard R² using total sum of squares. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consistency with metric_set) Returns: DataFrame with...
   rsq_trad(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Traditional R² (squared correlation). Computes R² as the square of the correlation between truth and estimate. Always non-negative, unlike standard R². Args: truth: Actual values estimate: Predicted values **kwargs: A...
   durbin_watson(residuals: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Durbin-Watson test statistic for autocorrelation. Tests for first-order autocorrelation in residuals. Values range from 0 to 4, with 2 indicating no autocorrelation. Args: residuals: Model residuals **kwargs: Addition...
   ljung_box(residuals: pandas.core.series.Series, lags: int = 10, **kwargs) -> pandas.core.frame.DataFrame
       Ljung-Box test for autocorrelation. Tests for autocorrelation in residuals up to specified lag. Returns both test statistic and p-value. Args: residuals: Model residuals lags: Number of lags to test (default: 10) **kw...
   runs_test(residuals: pandas.core.series.Series, estimate: Optional[pandas.core.series.Series] = None, **kwargs) -> pandas.core.frame.DataFrame
       Wald-Wolfowitz runs test for randomness of residual signs. Residuals are reduced to their signs (exact zeros are dropped). Under the null of independent signs, the number of runs ''R'' has mean ''2*n1*n2/n + 1'' and v...
   influence_diagnostics(x: 'Any', y: 'Optional[Any]' = None, *, add_intercept: 'bool' = False, leverage_threshold: 'Optional[float]' = None, cooks_threshold: 'Optional[float]' = None, outlier_threshold: 'float' = 2.0, dffits_threshold: 'Optional[float]' = None) -> 'pd.DataFrame'
       Per-observation influence diagnostics for an ordinary least-squares fit. Parameters ---------- x : ModelFit, WorkflowFit, or array-like / DataFrame of shape (n, p) A fitted model, or the design matrix used as-is (incl...
   shapiro_wilk(residuals: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Shapiro-Wilk test for normality of residuals. Tests whether residuals are normally distributed. Returns both test statistic and p-value. Args: residuals: Model residuals **kwargs: Additional arguments (for consistency...
   adf_test(series: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Augmented Dickey-Fuller test for stationarity. Tests the null hypothesis that a unit root is present (non-stationary). Returns test statistic and p-value. Args: series: Time series to test **kwargs: Additional argumen...
   accuracy(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Classification accuracy. Proportion of correctly classified observations. Args: truth: True class labels estimate: Predicted class labels **kwargs: Additional arguments (for consistency with metric_set) Returns: DataF...
   precision(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, positive_class=1, **kwargs) -> pandas.core.frame.DataFrame
       Precision (positive predictive value). Proportion of positive predictions that are correct. Args: truth: True class labels estimate: Predicted class labels positive_class: Label for positive class (default: 1) **kwarg...
   recall(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, positive_class=1, **kwargs) -> pandas.core.frame.DataFrame
       Recall (sensitivity, true positive rate). Proportion of actual positives that are correctly predicted. Args: truth: True class labels estimate: Predicted class labels positive_class: Label for positive class (default:...
   f_meas(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, positive_class=1, beta: float = 1.0, **kwargs) -> pandas.core.frame.DataFrame
       F-measure (F-score, F1 score). Harmonic mean of precision and recall. Args: truth: True class labels estimate: Predicted class labels positive_class: Label for positive class (default: 1) beta: Weight of recall vs pre...
   roc_auc(truth: pandas.core.series.Series, estimate_prob: pandas.core.series.Series, positive_class=1, **kwargs) -> pandas.core.frame.DataFrame
       Area under the ROC curve. Requires predicted probabilities (not class labels). Args: truth: True class labels estimate_prob: Predicted probabilities for positive class positive_class: Label for positive class (default...
   specificity(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, positive_class=1, **kwargs) -> pandas.core.frame.DataFrame
       Specificity (true negative rate). Proportion of actual negatives that are correctly predicted. Args: truth: True class labels estimate: Predicted class labels positive_class: Label for positive class (default: 1) **kw...
   bal_accuracy(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, positive_class=1, **kwargs) -> pandas.core.frame.DataFrame
       Balanced accuracy. Average of sensitivity (recall) and specificity. Useful for imbalanced datasets. Args: truth: True class labels estimate: Predicted class labels positive_class: Label for positive class (default: 1)...
   mcc(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Matthews correlation coefficient. A balanced measure of binary classification quality that accounts for true/false positives and negatives. Returns a value between -1 (total disagreement) and +1 (perfect prediction)....
   log_loss(truth: pandas.core.series.Series, estimate_prob: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Logarithmic loss (cross-entropy loss). Measures the performance of a classification model where the prediction input is a probability between 0 and 1. Lower is better. Args: truth: True class labels (binary: 0/1) esti...
   brier_score(truth: pandas.core.series.Series, estimate_prob: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Brier score. Mean squared difference between predicted probabilities and actual outcomes. Lower is better, ranges from 0 (perfect) to 1 (worst). Args: truth: True class labels (binary: 0/1) estimate_prob: Predicted pr...
   expected_calibration_error(truth: pandas.core.series.Series, estimate_prob: pandas.core.series.Series, n_bins: int = 10, **kwargs) -> pandas.core.frame.DataFrame
       Expected calibration error. Equal-width bins of the predicted probability. Each bin contributes ''|accuracy - confidence|'' weighted by its share of rows. Lower is better. Args: truth: Binary outcomes coded 0/1. estim...
   mda(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Mean directional accuracy. Proportion of times the predicted change direction matches actual change direction. Useful for time series forecasting. Args: truth: Actual values estimate: Predicted values **kwargs: Additi...
   adjusted_r_squared(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, n_predictors: int = 1, **kwargs) -> pandas.core.frame.DataFrame
       Adjusted R² (adjusted coefficient of determination). Adjusts R² for the number of predictors in the model. Penalizes adding predictors that don't improve the model. Args: truth: Actual values estimate: Predicted value...
   rse(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Relative squared error. Ratio of squared error to the variance of truth values. Lower is better, with 0 being perfect. Args: truth: Actual values estimate: Predicted values **kwargs: Additional arguments (for consiste...
   rmsse(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, training_data: Optional[pandas.core.series.Series] = None, seasonal_period: int = 1, **kwargs) -> pandas.core.frame.DataFrame
       Root Mean Squared Scaled Error (M5 competition metric). RMSSE scales RMSE by the naive forecast RMSE on the training data. Requires training data to compute the scaling factor. Formula: sqrt(mean(e_t^2) / (1/(T-m) * s...
   gini(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Normalized Gini coefficient for regression (auditor ''score_gini'' semantics). Observations are sorted by ''estimate'' in decreasing order (ties keep input order). The raw Gini is the mean gap between the cumulative s...
   wape(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Weighted Absolute Percentage Error. WAPE = sum(|y - yhat|) / sum(|y|) Unlike MAPE, WAPE is well-defined when individual truth values are zero, as long as the sum of absolute truth values is non-zero. Args: truth: Actu...
   interval_coverage(truth: pandas.core.series.Series, lower: pandas.core.series.Series, upper: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Empirical coverage: fraction of truth values inside [lower, upper]. Precondition: ''lower <= upper'' for every row (a well-formed prediction interval). Inverted bounds (''lower > upper'') describe an empty set, so suc...
   interval_width(lower: pandas.core.series.Series, upper: pandas.core.series.Series, **kwargs) -> pandas.core.frame.DataFrame
       Mean interval width: average of (upper - lower). Precondition: ''lower <= upper'' for every row (a well-formed prediction interval). "Width" is a magnitude and can never legitimately be negative, so rows with inverted...
   winkler_score(truth: pandas.core.series.Series, lower: pandas.core.series.Series, upper: pandas.core.series.Series, alpha: float = 0.05, **kwargs) -> pandas.core.frame.DataFrame
       Winkler interval score: rewards narrow intervals, penalises misses. Score = width + (2/alpha) * undershoot + (2/alpha) * overshoot. Lower is better. Precondition: ''lower <= upper'' for every row (a well-formed predic...
   weighted_interval_score(truth: pandas.core.series.Series, estimate, lower: Optional[pandas.core.series.Series] = None, upper: Optional[pandas.core.series.Series] = None, quantile_levels: Optional[Sequence[float]] = None, **kwargs) -> pandas.core.frame.DataFrame
       Weighted interval score (WIS) for a point forecast plus central intervals. Lower is better. The metric column is ''weighted_interval_score''. This is the scoringutils / Bracher decomposition with interval scores weigh...
   crps(truth: pandas.core.series.Series, mean=None, std=None, samples=None, **kwargs) -> pandas.core.frame.DataFrame
       Continuous Ranked Probability Score (CRPS). Measures the quality of probabilistic forecasts. Lower is better. Supports two forms: 1. **Gaussian form**: Uses ''mean'' and ''std'' parameters. Formula: std * (z*(2*Phi(z)...
   pinball_loss(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, quantile: float = 0.5, **kwargs) -> pandas.core.frame.DataFrame
       Pinball (quantile) loss for evaluating quantile forecasts. Lower is better. At quantile=0.5, equals 0.5 * MAE. Args: truth: Actual observed values. estimate: Predicted quantile values. quantile: The quantile being eva...
   quantile_score(truth: pandas.core.series.Series, quantile_preds: pandas.core.frame.DataFrame, alphas: list = None, **kwargs) -> pandas.core.frame.DataFrame
       Average pinball loss across multiple quantile predictions. Computes the pinball loss for each quantile and returns the mean across all quantiles, providing a single summary metric for the quality of a set of quantile...
   aic(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, n_params: int, **kwargs) -> pandas.core.frame.DataFrame
       Akaike Information Criterion (AIC). Estimates the relative quality of a statistical model for a given dataset. Lower values indicate a better model. Penalizes model complexity via n_params. The log-likelihood is compu...
   bic(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, n_params: int, **kwargs) -> pandas.core.frame.DataFrame
       Bayesian Information Criterion (BIC). Similar to AIC but penalizes model complexity more strongly for large samples. Lower values indicate a better model. The log-likelihood is computed under an OLS / Gaussian assumpt...
   hqic(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, n_params: int, **kwargs) -> pandas.core.frame.DataFrame
       Hannan-Quinn Information Criterion (HQIC). An information criterion that lies between AIC and BIC in terms of penalty strength. Lower values indicate a better model. The log-likelihood is computed under an OLS / Gauss...
   rank_ic(truth: pandas.core.series.Series, estimate: pandas.core.series.Series, group=None, min_obs: int = 2, **kwargs) -> pandas.core.frame.DataFrame
       Spearman rank information coefficient between outcomes and predictions. This is the rank-IC objective Strategy Lab maximises inside Optuna (''_tune_xgb'' calls ''scipy.stats.spearmanr(pred, target)'' on the pooled val...
   sharpe(returns: 'pd.Series', rf: 'float' = 0.0, periods_per_year: 'int' = 252) -> 'float'
       Annualised Sharpe ratio (''rf'' is an annual rate). Returns a float, matching Strategy Lab. ''returns'' is a daily simple-return series, not a forecast truth/estimate pair.
   sortino(returns: 'pd.Series', rf: 'float' = 0.0, periods_per_year: 'int' = 252) -> 'float'
       Annualised Sortino ratio (downside deviation in the denominator). Returns a float, matching Strategy Lab.
   calmar(equity: 'pd.Series', periods_per_year: 'int' = 252) -> 'float'
       Calmar ratio: CAGR divided by the absolute max drawdown. ''equity'' is a level series, not a return series. Returns a float, matching Strategy Lab.
   deflated_sharpe_ratio(observed_sharpe_pp: 'float', n_trials: 'int', n_obs: 'int', skew: 'float' = 0.0, kurt: 'float' = 3.0, sr_benchmark: 'float' = 0.0) -> 'float'
       Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014). All Sharpe quantities are **per-period** (mean/std of the period returns — NOT annualised); mixing scales inflates the z-score. Returns the probability that the o...
   deflated_sharpe_from_returns(returns: 'pd.Series', n_trials: 'int') -> 'float'
       DSR from a daily-returns series. Returns a float, matching Strategy Lab. The per-period Sharpe uses the population standard deviation (''ddof=0''), and kurtosis is converted from pandas' excess kurtosis to the raw fou...
   compute_pbo(returns_by_strategy: 'dict[str, pd.Series]', n_folds: 'int' = 6, periods_per_year: 'int' = 252) -> 'float'
       Probability of Backtest Overfitting across a set of candidate strategies. ''returns_by_strategy'' maps strategy name -> daily-returns series. Splits the common date range into ''n_folds'' blocks, evaluates every C(n_f...
   metric_set(*metrics: Callable) -> Callable
       Create a metric set that computes multiple metrics at once. ''TypeError'' and ''ValueError'' (programming or shape errors) are re-raised immediately so callers notice mismatched arrays or wrong argument types. Genuine...
   group_evaluate(data: pandas.core.frame.DataFrame, truth_col: str, pred_col: str, group_col: Union[str, List[str]], metrics: Union[Callable, List[Callable]], train_col: Optional[str] = None) -> pandas.core.frame.DataFrame
       Evaluate model performance across subgroups defined by one or more columns. Splits data by group_col values and computes the specified metrics for each group. Supports single or multiple group columns (cross-tabulatio...
   slice_by_time(data: pandas.core.frame.DataFrame, date_col: str, period: str = 'month') -> List[Tuple[str, pandas.core.frame.DataFrame]]
       Slice data into temporal bins for use with group_evaluate. Args: data: DataFrame containing a datetime column. date_col: Name of the datetime column. period: Temporal grouping period. One of "day", "week", "month", "q...
   slice_by_numeric(data: pandas.core.frame.DataFrame, col: str, n_bins: int = 5, method: str = 'quantile', breaks: Optional[Sequence[float]] = None) -> List[Tuple[str, pandas.core.frame.DataFrame]]
       Bin a numeric column into groups for use with group_evaluate. Args: data: DataFrame containing the numeric column. col: Name of the numeric column to bin. n_bins: Number of bins (default 5). Ignored when method="custo...
   AssertionSet()
       Define and check minimum performance thresholds per subgroup. Useful for fairness monitoring, SLA compliance, and automated quality gates. Examples: >>> assertions = AssertionSet() >>> assertions.add_assertion("A", "r...
   rec_curve(truth, estimate, error: 'str' = 'absolute') -> 'pd.DataFrame'
       Regression Error Characteristic curve. For each tolerance ''t'' the curve gives the fraction of observations whose error is ''<= t''. The curve is the empirical CDF of the errors, evaluated at 0 and at every distinct...
   rec_aoc(truth, estimate, error: 'str' = 'absolute', **kwargs) -> 'pd.DataFrame'
       Area over the REC curve (auditor ''score_rec''); 0 for a perfect model. Computed exactly for the step REC curve over tolerances ''[0, max error]'', which equals the mean (absolute or squared) error.
   rroc_curve(truth, estimate) -> 'pd.DataFrame'
       Regression ROC curve (Hernandez-Orallo 2013). Errors are ''e = estimate - truth''. For each shift ''s'' the predictions become ''estimate + s'' and the curve records total over-estimation ''OVER(s) = sum(max(e + s, 0)...
   rroc_aoc(truth, estimate, **kwargs) -> 'pd.DataFrame'
       Area over the RROC curve (auditor ''score_rroc''); 0 for a perfect model.
   halfnormal(x: 'Any', n_sim: 'int' = 99, seed: 'Optional[int]' = None, level: 'float' = 0.95, standardize: 'bool' = True) -> 'pd.DataFrame'
       Half-normal plot data with a simulated envelope. The absolute (studentized or standardized) residuals are sorted and paired with half-normal quantiles ''Phi^-1((n + i - 0.125) / (2n + 0.5))''. The envelope is pointwis...
   roc_curve(truth, prob, positive_class=1) -> 'pd.DataFrame'
       ROC curve points. Thresholds are the distinct predicted probabilities, from highest to lowest; tied scores collapse to one point. Returns: DataFrame with columns ''threshold'', ''fpr'', ''tpr''. The first row is the (...
   pr_curve(truth, prob, positive_class=1) -> 'pd.DataFrame'
       Precision-recall curve. Thresholds are the distinct predicted probabilities, from highest to lowest; an observation is predicted positive when ''prob >= threshold''. A starting point ''(threshold=inf, recall=0, precis...
   auprc(truth, estimate_prob, positive_class=1, **kwargs) -> 'pd.DataFrame'
       Area under the precision-recall curve (average precision, step-wise).
   pr_auc(truth, estimate_prob, positive_class=1, **kwargs) -> 'pd.DataFrame'
       Area under the precision-recall curve by the trapezoidal rule. Matches ''sklearn.metrics.auc(recall, precision)''; contrast :func:'auprc', the step-wise average precision. Returns NaN when the positive class is absent.
   gain_curve(truth, estimate, positive_class=1, mode: 'str' = 'auto', n_bins: 'Optional[int]' = None) -> 'pd.DataFrame'
       Cumulative gain curve. Observations are ranked by ''estimate'' (descending). For classification ''estimate'' is the positive-class probability and ''percent_found'' is the share of all positive events captured in the...
   lift_curve(truth, estimate, positive_class=1, mode: 'str' = 'auto', n_bins: 'Optional[int]' = None) -> 'pd.DataFrame'
       Cumulative lift curve: ''percent_found / percent_tested''. A random ranking has lift 1; an informative one has lift > 1 in the top ranks. Arguments as in :func:'gain_curve'. Returns: DataFrame with columns ''n'', ''pe...
   trend_score(residuals, by=None, estimate=None, method: 'str' = 'spearman', **kwargs) -> 'pd.DataFrame'
       Correlation of residuals with observation order (or a variable). A score near 0 means no monotone (Spearman) or linear (Pearson) trend left in the residuals. Works as ''trend_score(residuals)'', ''trend_score(residual...
   ecdf_residuals(residuals, estimate=None) -> 'pd.DataFrame'
       Two-sided ECDF of residuals (auditor ''plot_tsecdf'' data). Positive and negative residuals get separate ECDFs of their magnitude: ''ecdf'' is the share of same-sign residuals whose absolute value is ''<='' this one....
   residual_trend_score(residuals, estimate=None, x=None, frac: float = 0.6666666666666666, **kwargs) -> pandas.core.frame.DataFrame
       Share of residual size that a smooth trend explains (0 = no trend, ~1 = pure trend). A LOWESS curve (statsmodels, ''frac'' of the data per local fit) is fitted to the residuals against ''x'' (default: row position). T...
   residual_lag1(residuals) -> pandas.core.frame.DataFrame
       Lag-1 residual scatter data: each residual against its predecessor. A pair is kept only when both neighbours are non-NaN. Returns: DataFrame with ''t'' (row position of the later residual), ''resid'' and ''resid_lag1''.
   cross_model_residual_correlation(residuals_by_model: Union[Mapping, pandas.core.frame.DataFrame], method: str = 'pearson') -> pandas.core.frame.DataFrame
       Pairwise residual correlation across models, in long form. Args: residuals_by_model: ''{model_name: residuals}'' (Series align on index, arrays on position) or a wide DataFrame with one column per model. Rows with a m...
   cross_model_residual_pca(residuals_by_model: Union[Mapping, pandas.core.frame.DataFrame], standardize: bool = True) -> pandas.core.frame.DataFrame
       PCA of the residual matrix (rows = observations, columns = models). Highly correlated residuals concentrate variance in PC1, which signals models that make the same mistakes. ''standardize=True'' decomposes the correl...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_yardstick.register_metric_direction

.. autofunction:: py_yardstick.get_metric_direction

.. autofunction:: py_yardstick.resolve_metric_direction

.. autofunction:: py_yardstick.dm_test

.. autofunction:: py_yardstick.crps_from_quantiles

.. autofunction:: py_yardstick.quantile_score_grid

.. autofunction:: py_yardstick.newsvendor_cost

.. autofunction:: py_yardstick.bias

.. autofunction:: py_yardstick.tracking_signal

.. autofunction:: py_yardstick.pit_values

.. autofunction:: py_yardstick.pit_histogram

.. autofunction:: py_yardstick.reliability_data

.. autofunction:: py_yardstick.mse

.. autofunction:: py_yardstick.runs_test

.. autofunction:: py_yardstick.influence_diagnostics

.. autofunction:: py_yardstick.expected_calibration_error

.. autofunction:: py_yardstick.rmsse

.. autofunction:: py_yardstick.gini

.. autofunction:: py_yardstick.wape

.. autofunction:: py_yardstick.interval_coverage

.. autofunction:: py_yardstick.interval_width

.. autofunction:: py_yardstick.winkler_score

.. autofunction:: py_yardstick.weighted_interval_score

.. autofunction:: py_yardstick.quantile_score

.. autofunction:: py_yardstick.rank_ic

.. autofunction:: py_yardstick.sharpe

.. autofunction:: py_yardstick.sortino

.. autofunction:: py_yardstick.calmar

.. autofunction:: py_yardstick.deflated_sharpe_ratio

.. autofunction:: py_yardstick.deflated_sharpe_from_returns

.. autofunction:: py_yardstick.compute_pbo

.. autofunction:: py_yardstick.group_evaluate

.. autofunction:: py_yardstick.slice_by_time

.. autofunction:: py_yardstick.slice_by_numeric

.. autoclass:: py_yardstick.AssertionSet
   :no-members:
   :no-inherited-members:

.. autofunction:: py_yardstick.rec_curve

.. autofunction:: py_yardstick.rec_aoc

.. autofunction:: py_yardstick.rroc_curve

.. autofunction:: py_yardstick.rroc_aoc

.. autofunction:: py_yardstick.halfnormal

.. autofunction:: py_yardstick.roc_curve

.. autofunction:: py_yardstick.pr_curve

.. autofunction:: py_yardstick.auprc

.. autofunction:: py_yardstick.pr_auc

.. autofunction:: py_yardstick.gain_curve

.. autofunction:: py_yardstick.lift_curve

.. autofunction:: py_yardstick.trend_score

.. autofunction:: py_yardstick.ecdf_residuals

.. autofunction:: py_yardstick.residual_trend_score

.. autofunction:: py_yardstick.residual_lag1

.. autofunction:: py_yardstick.cross_model_residual_correlation

.. autofunction:: py_yardstick.cross_model_residual_pca

..
   api-autodoc-missing:end
