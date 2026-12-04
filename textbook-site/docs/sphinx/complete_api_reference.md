<!-- Maintained with docs/complete_api_reference.rst. textbook/scripts/sync_sphinx_to_mkdocs.py is not in the repo, so this mirror is updated by hand. -->

# Complete API Reference

<!-- api-model-inventory:start -->

`list_models()` returns 77 rows. One row is the deprecated `sarimax_reg`. The replacement is `arima_reg`. `chronos_reg` is exported from `py_parsnip` and is not in that catalog.

The signature list at the bottom of this page is `inspect.signature` for every factory exported from a `py_parsnip.models` module, including `chronos_reg`. Where an older section and that list disagree, use the list.

## Model inventory

* **baseline (2):** `null_model`, `naive_reg`
* **linear (10):** `linear_reg`, `poisson_reg`, `zero_inflated_reg`, `hurdle_reg`, `gen_additive_mod`, `bayesian_ridge`, `huber_reg`, `quantile_reg`, `robust_reg`, `glm`
* **tree (4):** `decision_tree`, `rand_forest`, `bag_tree`, `extra_trees`
* **boosting (1):** `boost_tree`
* **svm (3):** `svm_rbf`, `svm_linear`, `svm_poly`
* **instance (3):** `nearest_neighbor`, `mars`, `mlp`
* **timeseries (25):** `arima_reg`, `dynamic_reg`, `adam_reg`, `neural_forecast_reg`, `prophet_reg`, `neural_prophet_reg`, `exp_smoothing`, `seasonal_reg`, `varmax_reg`, `vecm_reg`, `dynamic_factor_reg`, `nnetar_reg`, `temporal_hierarchy`, `tbats_reg`, `theta_reg`, `croston_reg`, `stl_reg`, `garch_reg`, `garch_multivariate_reg`, `stoch_vol_reg`, `arfima_reg`, `markov_switch_reg`, `unobs_comp_reg`, `auto_ces`, `auto_theta`
* **hybrid (8):** `arima_boost`, `prophet_boost`, `hybrid_model`, `lm_boost`, `stl_boost`, `ets_boost`, `gam_boost`, `lm_gam`
* **panel (1):** `panel_reg`
* **recursive (2):** `recursive_reg`, `window_reg`
* **special (4):** `manual_reg`, `rule_fit`, `cubist_rules`, `pls`
* **classification (3):** `C5_rules`, `naive_bayes`, `logistic_reg`
* **bayesian (2):** `poisson_bayes`, `logistic_bayes`
* **causal (5):** `causal_forest`, `tlearner_reg`, `slearner_reg`, `xlearner_reg`, `rlearner_reg`
* **discriminant (2):** `discrim_linear`, `discrim_quad`
* **survival (1):** `survival_reg`
* **deprecated (1):** `sarimax_reg`

`chronos_reg` is the extra export.

<!-- api-model-inventory:end -->


# Linear & Generalized Models

## linear_reg()

**Purpose:** Linear regression for continuous outcomes

**Function Signature:**

```console
   linear_reg(
       penalty: Optional[float] = None,
       mixture: Optional[float] = None,
       intercept: bool = True,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `penalty` (Optional[float], default=None):

  - Regularization penalty parameter (L1/L2)
  - Controls model complexity and overfitting
  - Range: [0, ∞)
  - None = no regularization (ordinary least squares)
  - Higher values = stronger regularization
  - Example: `penalty=0.1` for moderate regularization

* `mixture` (Optional[float], default=None):

  - Mix between L1 (Lasso) and L2 (Ridge) penalties
  - Only used when `penalty` is not None
  - Range: [0, 1]
  - 0 = pure Ridge (L2 penalty)
  - 1 = pure Lasso (L1 penalty)
  - 0.5 = Elastic Net (balanced L1/L2)
  - Example: `mixture=0.5` for Elastic Net

* `engine` (str, default="sklearn"):

  - Computational backend to use
  - Available engines:

    * `"sklearn"`: scikit-learn LinearRegression/ElasticNet
    * `"statsmodels"`: statsmodels OLS with statistical inference

  - Example: `engine="statsmodels"` for p-values and diagnostics

**Available Engines:**

1. **sklearn** (default):

   - Fast, optimized implementation
   - Supports regularization (penalty/mixture)
   - No statistical inference (p-values, confidence intervals)
   - Best for: prediction, large datasets

2. **statsmodels**:

   - Full statistical inference
   - Provides: p-values, confidence intervals, R², diagnostics
   - No regularization support
   - Best for: hypothesis testing, interpretability

**Usage Examples:**

```text
# Ordinary Least Squares (no regularization)
spec = linear_reg()

# Ridge regression
spec = linear_reg(penalty=0.1, mixture=0.0)

# Lasso regression
spec = linear_reg(penalty=0.1, mixture=1.0)

# Elastic Net
spec = linear_reg(penalty=0.1, mixture=0.5)

# Statsmodels with inference
spec = linear_reg(engine="statsmodels")
fit = spec.fit(data, "y ~ x1 + x2")
_, coefs, _ = fit.extract_outputs()  # Get p-values, CI
```

**Output Interpretation:**

* **Coefficients DataFrame**: Includes coefficient, std_error, t_stat, p_value, CI, VIF
* **Stats DataFrame**: Includes RMSE, MAE, R², adjusted R², residual diagnostics

---

## poisson_reg()

**Purpose:** Poisson regression for count data (non-negative integers)

**Function Signature:**

```console
   poisson_reg(
       penalty: Optional[float] = None,
       mixture: Optional[float] = None,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `penalty` (Optional[float], default=None):

  - L1/L2 regularization penalty
  - Same as `linear_reg()`
  - Controls overfitting in Poisson models

* `mixture` (Optional[float], default=None):

  - L1/L2 mixture ratio
  - Same as `linear_reg()`

* `engine` (str, default="statsmodels"):

  - Available engines:

    * `"statsmodels"`: GLM with Poisson family

**Use Cases:**

- Count outcomes: number of events, purchases, visits
- Rate modeling: events per time period
- Always non-negative predictions
- Variance proportional to mean

**Usage Example:**

```text
spec = poisson_reg()
fit = spec.fit(count_data, "num_purchases ~ age + income")
```

---

## gen_additive_mod()

**Purpose:** Generalized Additive Models with smooth non-linear relationships

**Function Signature:**

```console
   gen_additive_mod(
       select_features: Optional[bool] = None,
       adjust_deg_free: Union[int, float, NoneType] = None,
       engine: str = 'pygam',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `select_features` (bool, default=False):

  - Enable automatic feature selection
  - True = GAM will select relevant features via regularization
  - False = use all features in formula
  - Example: `select_features=True` for high-dimensional data

* `adjust_deg_free` (Optional[str], default=None):

  - Method for adjusting degrees of freedom
  - Options: `"GCV"`, `"AIC"`, `"BIC"`, `None`
  - Controls smoothness of fitted curves
  - Example: `adjust_deg_free="GCV"` for cross-validated smoothing

* `engine` (str, default="pygam"):

  - Available engines:

    * `"pygam"`: Python Generalized Additive Models

**Use Cases:**

- Non-linear relationships between predictors and outcome
- Interpretable non-linear models (smoother curves)
- When linearity assumption doesn't hold

**Usage Example:**

```text
spec = gen_additive_mod(select_features=True, adjust_deg_free="GCV")
fit = spec.fit(data, "y ~ x1 + x2 + x3")
```

---

## glm()

**Purpose:** Generalized Linear Model with exponential-family response and link

**Function Signature:**

```console
   glm(family: str = 'gaussian', link: Optional[str] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `family` (str, default="gaussian"): Response distribution —
  `"gaussian"`, `"poisson"`, `"gamma"`, `"binomial"`,
  `"inverse_gaussian"`, `"negative_binomial"`, `"tweedie"`.
* `link` (Optional[str], default=None): Link function; omitted uses the
  family canonical link. Options include `"identity"`, `"log"`,
  `"logit"`, `"inverse"`, `"sqrt"`, `"probit"`, `"cloglog"`.
* `engine` (str, default="statsmodels"): statsmodels GLM backend.

**Usage Example:**

```text
from py_parsnip import glm

spec = glm(family="gamma", link="log")
fit = spec.fit(data, "cost ~ age + usage")
```

---

# Robust & Quantile Models

## bayesian_ridge()

**Purpose:** Bayesian linear regression with automatic regularization via
priors on noise and coefficient precision (sklearn `BayesianRidge`)

**Function Signature:**

```console
   bayesian_ridge(
       alpha_1: float = 1e-06,
       alpha_2: float = 1e-06,
       lambda_1: float = 1e-06,
       lambda_2: float = 1e-06,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `alpha_1` / `alpha_2`: Gamma prior shape / inverse-scale on noise precision.
* `lambda_1` / `lambda_2`: Gamma prior shape / inverse-scale on coefficient precision.
* `engine` (str, default="sklearn"): sklearn `BayesianRidge`.

**Usage Example:**

```text
from py_parsnip import bayesian_ridge

spec = bayesian_ridge(lambda_1=1e-4, lambda_2=1e-4)
fit = spec.fit(data, "y ~ x1 + x2")
```

---

## huber_reg()

**Purpose:** Robust regression with Huber loss (quadratic near zero, linear in the tails)

**Function Signature:**

```console
   huber_reg(epsilon: float = 1.35, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `epsilon` (float, default=1.35): Residual threshold; default is ~95% efficient for Gaussian errors.
* `penalty` (Optional[float], default=None): L2 regularization (sklearn `alpha`).
* `engine` (str, default="sklearn"): sklearn `HuberRegressor`.

**Usage Example:**

```text
from py_parsnip import huber_reg

spec = huber_reg(epsilon=1.0, penalty=0.01)
fit = spec.fit(data, "y ~ x1 + x2")
```

---

## quantile_reg()

**Purpose:** Linear quantile regression (conditional percentiles, not just the mean)

**Function Signature:**

```console
   quantile_reg(quantile: float = 0.5, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `quantile` (float, default=0.5): Quantile in (0, 1); 0.5 is median regression.
* `penalty` (Optional[float], default=None): L1 regularization (sklearn `alpha`).
* `engine` (str, default="sklearn"): sklearn `QuantileRegressor`.

**Usage Example:**

```text
from py_parsnip import quantile_reg

lower = quantile_reg(quantile=0.1)
median = quantile_reg(quantile=0.5)
upper = quantile_reg(quantile=0.9)
```

---

## robust_reg()

**Purpose:** Robust linear model via M-estimators (statsmodels RLM)

**Function Signature:**

```console
   robust_reg(m_estimator: str = 'huber', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `m_estimator` (str, default="huber"): `"huber"`, `"bisquare"`,
  `"hampel"`, `"andrews"`, `"ramsay"`, `"talwar"`, or `"trimmed_mean"`.
* `engine` (str, default="statsmodels"): statsmodels `RLM`.

**Usage Example:**

```text
from py_parsnip import robust_reg

spec = robust_reg(m_estimator="bisquare")
fit = spec.fit(data, "y ~ x1 + x2")
```

---

# Tree-Based Models

## decision_tree()

**Purpose:** Single decision tree for regression or classification

**Function Signature:**

```console
   decision_tree(
       tree_depth: Optional[int] = None,
       min_n: Optional[int] = None,
       cost_complexity: Optional[float] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `tree_depth` (Optional[int], default=None):

  - Maximum depth of the tree
  - Controls model complexity and overfitting
  - Range: [1, ∞)
  - None = unlimited depth (grows until min_n is reached)
  - Smaller values = simpler model, less overfitting
  - Example: `tree_depth=5` for moderate complexity

* `min_n` (Optional[int], default=None):

  - Minimum number of samples required to split a node
  - Prevents overfitting by stopping early splits
  - Range: [2, ∞)
  - None = sklearn default (2 for regression, 1 for classification)
  - Larger values = simpler model
  - Example: `min_n=20` to prevent small splits

* `cost_complexity` (Optional[float], default=None):

  - Complexity parameter for pruning (alpha in sklearn)
  - Controls tree size via pruning
  - Range: [0, ∞)
  - None = no pruning
  - Higher values = more aggressive pruning
  - Example: `cost_complexity=0.01` for moderate pruning

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn DecisionTreeRegressor/Classifier

**Mode Setting:**

Unlike `rand_forest()`, `decision_tree()` requires `set_mode()` call:

```text
# Regression
spec = decision_tree(tree_depth=5).set_mode("regression")

# Classification
spec = decision_tree(tree_depth=5).set_mode("classification")
```

**Usage Examples:**

```text
# Simple regression tree
spec = decision_tree(tree_depth=5, min_n=10).set_mode("regression")

# Classification with pruning
spec = decision_tree(
    tree_depth=8,
    min_n=5,
    cost_complexity=0.01
).set_mode("classification")
```

---

## rand_forest()

**Purpose:** Random Forest ensemble for regression or classification

**Function Signature:**

```console
   rand_forest(
       mtry: Optional[int] = None,
       trees: Optional[int] = None,
       min_n: Optional[int] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `mtry` (Optional[int], default=None):

  - Number of predictors randomly sampled at each split
  - Controls diversity between trees
  - Range: [1, total_predictors]
  - None = sqrt(p) for classification, p/3 for regression
  - Lower values = more diverse trees, less correlation
  - Example: `mtry=5` when you have 15 total predictors

* `trees` (int, default=100):

  - Number of trees in the forest
  - More trees = better performance but slower
  - Range: [1, ∞)
  - Typical values: 100-500
  - Example: `trees=500` for better accuracy

* `min_n` (Optional[int], default=None):

  - Minimum samples to split a node
  - Same as `decision_tree()`
  - Controls individual tree complexity

* `mode` (str, default="unknown"):

  - Task type: `"regression"` or `"classification"`
  - Can also use `.set_mode()` method
  - Example: `mode="regression"` or `.set_mode("regression")`

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn RandomForestRegressor/Classifier

**Usage Examples:**

```text
# Regression forest
spec = rand_forest(mtry=5, trees=300).set_mode("regression")

# Classification forest with set_mode
spec = rand_forest(trees=500).set_mode("classification")
```

---

## extra_trees()

**Purpose:** Extremely Randomized Trees (Extra-Trees) for regression or classification

**Function Signature:**

```console
   extra_trees(
       trees: Optional[int] = None,
       min_n: Optional[int] = None,
       mtry: Optional[int] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `trees` (int, default=100): Number of trees in the ensemble.
* `min_n` (Optional[int], default=None): Minimum samples required to split a node.
* `mtry` (Optional[int], default=None): Max features per split. Defaults to `"sqrt"` for classification, `1.0` for regression.
* `mode` (str, default="unknown"): Task type — `"regression"` or `"classification"`.
* `engine` (str, default="sklearn"): Uses `sklearn.ensemble.ExtraTreesRegressor` / `ExtraTreesClassifier`.

**Key Difference from rand_forest():**

Extra-Trees selects split thresholds completely at random (rather than finding the optimal threshold). This adds extra randomization that can reduce variance on noisy datasets.

**Usage Examples:**

```text
from py_parsnip import extra_trees

# Regression
fit = extra_trees(trees=200).set_engine("sklearn").fit(data, formula="y ~ .")

# Classification
fit = extra_trees().set_engine("sklearn").fit(
    data, formula="class ~ .", mode="classification"
)

# Feature importances are reported in the coefficients DataFrame
outputs, coefs, stats = fit.extract_outputs()
```

---

## boost_tree()

**Purpose:** Gradient boosting trees (XGBoost, LightGBM, CatBoost)

**Function Signature:**

```console
   boost_tree(
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       mtry: Union[int, float, NoneType] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       stop_iter: Optional[int] = None,
       reg_alpha: Optional[float] = None,
       reg_lambda: Optional[float] = None,
       quantile: Optional[float] = None,
       quantiles: Optional[List[float]] = None,
       seed: Optional[int] = None,
       engine: str = 'xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `mtry` (Optional[int], default=None):

  - Number of predictors sampled per tree
  - Same concept as `rand_forest()`
  - None = use all features

* `trees` (int, default=15):

  - Number of boosting iterations
  - More trees = potentially better fit but risk overfitting
  - Range: [1, ∞)
  - Typical values: 50-1000
  - Example: `trees=100` for moderate complexity

* `min_n` (Optional[int], default=None):

  - Minimum samples in terminal nodes
  - Controls leaf size and overfitting
  - Higher values = simpler model

* `tree_depth` (Optional[int], default=None):

  - Maximum depth of each tree
  - Typical values: 3-8
  - Shallow trees (3-4) often work well for boosting
  - Example: `tree_depth=4` for moderate depth

* `learn_rate` (float, default=0.3):

  - Learning rate (shrinkage)
  - Controls how much each tree contributes
  - Range: (0, 1]
  - Lower values = more robust but need more trees
  - Typical values: 0.01-0.3
  - Example: `learn_rate=0.1` with `trees=500`

* `loss_reduction` (Optional[float], default=None):

  - Minimum loss reduction for split (gamma in XGBoost)
  - Controls tree growth
  - Range: [0, ∞)
  - Higher values = more conservative

* `sample_size` (Optional[float], default=None):

  - Fraction of data sampled per tree
  - Range: (0, 1]
  - Example: `sample_size=0.8` for 80% subsampling

* `stop_iter` (Optional[int], default=None):

  - Early stopping rounds
  - Stops if no improvement for N rounds
  - Requires validation set
  - Example: `stop_iter=10` to stop after 10 rounds without improvement

* `mode` (str, default="unknown"):

  - `"regression"` or `"classification"`

* `engine` (str, default="xgboost"):

  - Available engines:

    * `"xgboost"`: XGBoost library
    * `"lightgbm"`: LightGBM library
    * `"catboost"`: CatBoost library

**Engine Comparison:**

1. **XGBoost**: Most popular, excellent performance, GPU support
2. **LightGBM**: Faster training, lower memory, large datasets
3. **CatBoost**: Best for categorical features, less tuning needed

**Quantile Regression:**

All three engines support quantile regression for prediction intervals:

```text
# XGBoost quantile (90th percentile)
spec = boost_tree(trees=100).set_mode("regression").set_engine(
    "xgboost", objective="reg:quantileerror", quantile_alpha=0.9
)

# LightGBM quantile
spec = boost_tree(trees=100).set_mode("regression").set_engine(
    "lightgbm", objective="quantile", alpha=0.9
)
```

**Usage Examples:**

```text
# XGBoost regression
spec = boost_tree(
    trees=100,
    tree_depth=4,
    learn_rate=0.1
).set_mode("regression").set_engine("xgboost")

# LightGBM with early stopping
spec = boost_tree(
    trees=500,
    tree_depth=6,
    learn_rate=0.05,
    stop_iter=20
).set_mode("regression").set_engine("lightgbm")
```

---

## naive_bayes()

**Purpose:** Gaussian Naive Bayes classifier for classification tasks

**Function Signature:**

```console
   naive_bayes(smoothness: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `smoothness` (default `None`): Smoothing parameter. The sklearn Gaussian engine reads it as `var_smoothing`. `None` keeps that engine's default of 1e-9.
* `engine` (default `"sklearn"`): `sklearn.naive_bayes.GaussianNB`.


**Notes:**

* Classification-only model (`mode="classification"`).
* Assumes feature independence (Naive Bayes assumption).
* Fast and memory-efficient, particularly effective on high-dimensional or sparse data.

**Predict types:**

* `type="class"`: Returns `.pred_class` with predicted labels.
* `type="prob"`: Returns `.pred_<classname>` probability columns for each class.

**Usage Example:**

```text
from py_parsnip import naive_bayes

fit = naive_bayes().set_engine("sklearn").fit(
    data, formula="label ~ x1 + x2 + x3"
)

# Probability predictions
preds = fit.predict(test_data, type="prob")   # .pred_<classname> columns

# Class predictions
preds = fit.predict(test_data, type="class")  # .pred_class column
```

---

# Support Vector Machines

## svm_rbf()

**Purpose:** Support Vector Machine with Radial Basis Function kernel

**Function Signature:**

```console
   svm_rbf(
       cost: Optional[float] = None,
       rbf_sigma: Optional[float] = None,
       margin: Optional[float] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `cost` (Optional[float], default=None):

  - Regularization parameter (C in sklearn)
  - Controls trade-off between margin and misclassification
  - Range: (0, ∞)
  - Higher values = harder margin, less regularization
  - Lower values = softer margin, more regularization
  - Example: `cost=1.0` for balanced approach

* `rbf_sigma` (Optional[float], default=None):

  - RBF kernel bandwidth parameter (gamma in sklearn)
  - Controls influence of single training example
  - Range: (0, ∞)
  - Higher values = tighter fit, more complex
  - Lower values = smoother fit, simpler
  - None = sklearn default (1 / n_features)
  - Example: `rbf_sigma=0.1` for smoother decision boundary

* `margin` (Optional[float], default=None):

  - Epsilon in epsilon-SVR for regression
  - Width of epsilon-insensitive tube
  - Predictions within this margin have zero loss
  - Example: `margin=0.1` for regression

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn SVC/SVR

**Mode Setting:**

Requires `set_mode()` call:

```text
# Regression
spec = svm_rbf(cost=1.0, rbf_sigma=0.1).set_mode("regression")

# Classification
spec = svm_rbf(cost=10.0, rbf_sigma=0.5).set_mode("classification")
```

**Usage Examples:**

```text
# Regression with moderate complexity
spec = svm_rbf(cost=1.0, rbf_sigma=0.1, margin=0.1).set_mode("regression")

# Classification with tight decision boundary
spec = svm_rbf(cost=10.0, rbf_sigma=1.0).set_mode("classification")
```

---

## svm_linear()

**Purpose:** Support Vector Machine with linear kernel

**Function Signature:**

```console
   svm_linear(cost: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `cost` (Optional[float], default=None):

  - Same as `svm_rbf()`
  - Regularization parameter

* `margin` (Optional[float], default=None):

  - Same as `svm_rbf()`
  - For regression only

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn LinearSVC/LinearSVR

**Usage Example:**

```text
spec = svm_linear(cost=1.0).set_mode("classification")
```

---

## svm_poly()

**Purpose:** Support Vector Machine with a polynomial kernel

**Function Signature:**

```console
   svm_poly(
       cost: Optional[float] = None,
       degree: Optional[int] = None,
       scale_factor: Optional[float] = None,
       margin: Optional[float] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `cost` (Optional[float], default=None): Regularization parameter C (sklearn default 1.0).
* `degree` (Optional[int], default=None): Polynomial degree (sklearn default 3).
* `scale_factor` (Optional[float], default=None): Kernel coefficient (sklearn `gamma`).
* `margin` (Optional[float], default=None): Epsilon-tube for SVR (sklearn `epsilon`).
* `engine` (str, default="sklearn"): sklearn SVR / SVC with `kernel="poly"`.

Requires `set_mode()` for regression or classification.

**Usage Example:**

```text
from py_parsnip import svm_poly

spec = svm_poly(cost=5.0, degree=2).set_mode("regression")
```

---

# Instance-Based Models

## nearest_neighbor()

**Purpose:** k-Nearest Neighbors for regression or classification

**Function Signature:**

```console
   nearest_neighbor(
       neighbors: Optional[int] = None,
       weight_func: Optional[str] = None,
       dist_power: Optional[float] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `neighbors` (int, default=5):

  - Number of neighbors (k)
  - Higher values = smoother predictions
  - Lower values = more complex, captures local patterns
  - Range: [1, ∞)
  - Odd numbers recommended for classification (avoid ties)
  - Example: `neighbors=10` for smoother predictions

* `weight_func` (str, default="uniform"):

  - Weighting function for neighbors
  - Options:

    * `"uniform"`: All neighbors weighted equally
    * `"distance"`: Closer neighbors weighted more heavily

  - Example: `weight_func="distance"` for distance-weighted k-NN

* `dist_power` (Optional[float], default=None):

  - Minkowski distance power parameter
  - Range: [1, ∞)
  - 1 = Manhattan distance
  - 2 = Euclidean distance (default)
  - Example: `dist_power=1` for Manhattan distance

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn KNeighborsRegressor/Classifier

**Mode Setting:**

Requires `set_mode()` call:

```text
spec = nearest_neighbor(neighbors=10).set_mode("regression")
```

**Usage Examples:**

```text
# Regression with distance weighting
spec = nearest_neighbor(
    neighbors=10,
    weight_func="distance"
).set_mode("regression")

# Classification with 5 neighbors
spec = nearest_neighbor(neighbors=5).set_mode("classification")
```

---

## mars()

**Purpose:** Multivariate Adaptive Regression Splines

**Function Signature:**

```console
   mars(
       num_terms: Optional[int] = None,
       prod_degree: Optional[int] = None,
       prune_method: Optional[str] = None,
       engine: str = 'pyearth',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `num_terms` (Optional[int], default=None):

  - Maximum number of terms in model
  - Controls model complexity
  - None = unlimited (pruned by GCV)
  - Example: `num_terms=20` for moderate complexity

* `prod_degree` (Optional[int], default=None):

  - Maximum degree of interaction terms
  - 1 = additive model (no interactions)
  - 2 = pairwise interactions
  - Higher values = more complex interactions
  - Example: `prod_degree=2` for pairwise interactions

* `prune_method` (str, default="backward"):

  - Pruning strategy
  - Options: `"backward"`, `"none"`
  - `"backward"` = remove terms via cross-validation

* `engine` (str, default="pyearth"):

  - Available engines:

    * `"pyearth"`: py-earth library

**Usage Example:**

```text
spec = mars(num_terms=20, prod_degree=2)
```

---

## mlp()

**Purpose:** Multi-Layer Perceptron neural network

**Function Signature:**

```console
   mlp(
       hidden_units: Union[int, Tuple[int, ...], NoneType] = None,
       penalty: Optional[float] = None,
       epochs: Optional[int] = None,
       learn_rate: Optional[float] = None,
       activation: Optional[str] = None,
       early_stopping: Optional[bool] = None,
       validation_fraction: Optional[float] = None,
       n_iter_no_change: Optional[int] = None,
       engine: str = 'sklearn',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `hidden_units` (Optional[int], default=None):

  - Number of neurons in hidden layer
  - Controls network capacity
  - None = 100 neurons
  - Example: `hidden_units=50` for moderate network

* `penalty` (Optional[float], default=None):

  - L2 regularization (alpha in sklearn)
  - Controls overfitting
  - Example: `penalty=0.001` for light regularization

* `epochs` (int, default=100):

  - Number of training iterations
  - More epochs = potentially better fit
  - Example: `epochs=200` for more training

* `activation` (str, default="relu"):

  - Activation function
  - Options: `"relu"`, `"tanh"`, `"logistic"`
  - `"relu"` = Rectified Linear Unit (most common)

* `learn_rate` (Optional[float], default=None):

  - Learning rate for optimizer
  - Controls gradient descent step size
  - Example: `learn_rate=0.001` for slower learning

* `engine` (str, default="sklearn"):

  - Available engines:

    * `"sklearn"`: scikit-learn MLPRegressor/Classifier

**Mode Setting:**

Requires `set_mode()` call:

```text
spec = mlp(hidden_units=100, epochs=200).set_mode("regression")
```

**Usage Example:**

```text
spec = mlp(
    hidden_units=50,
    penalty=0.001,
    epochs=200,
    activation="relu"
).set_mode("regression")
```

---

# Time Series Models

## arima_reg()

**Purpose:** ARIMA/SARIMAX models for time series forecasting

**Function Signature:**

```console
   arima_reg(
       seasonal_period: Optional[int] = None,
       non_seasonal_ar: Optional[int] = None,
       non_seasonal_differences: int = 0,
       non_seasonal_ma: Optional[int] = None,
       seasonal_ar: int = 0,
       seasonal_differences: int = 0,
       seasonal_ma: int = 0,
       with_intercept: bool = True,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `non_seasonal_ar` (int, default=0):

  - Non-seasonal autoregressive order (p)
  - Number of lagged observations to use
  - Range: [0, ∞)
  - Example: `non_seasonal_ar=2` uses y(t-1) and y(t-2)

* `non_seasonal_differences` (int, default=0):

  - Non-seasonal differencing order (d)
  - Number of differencing operations for stationarity
  - Range: [0, 2]
  - 0 = stationary series
  - 1 = trend removal (most common)
  - 2 = second-order differencing

* `non_seasonal_ma` (int, default=0):

  - Non-seasonal moving average order (q)
  - Number of lagged forecast errors
  - Range: [0, ∞)
  - Example: `non_seasonal_ma=1` uses previous error term

* `seasonal_ar` (int, default=0):

  - Seasonal autoregressive order (P)
  - Seasonal lag component
  - Example: `seasonal_ar=1` for seasonal AR

* `seasonal_differences` (int, default=0):

  - Seasonal differencing order (D)
  - Remove seasonal patterns
  - Range: [0, 1]
  - Example: `seasonal_differences=1` for seasonal differencing

* `seasonal_ma` (int, default=0):

  - Seasonal moving average order (Q)
  - Seasonal error component

* `seasonal_period` (Optional[int], default=None):

  - Seasonal period length (m)
  - Number of observations per season
  - Examples:

    * Daily data with weekly pattern: `seasonal_period=7`
    * Monthly data with yearly pattern: `seasonal_period=12`
    * Hourly data with daily pattern: `seasonal_period=24`

* `engine` (str, default="statsmodels"):

  - Available engines:

    * `"statsmodels"`: statsmodels SARIMAX (exact parameters)
    * `"auto_arima"`: pmdarima auto_arima (parameters become MAX constraints)

**Engine Behavior:**

1. **statsmodels** (exact specification):

```text
spec = arima_reg(non_seasonal_ar=2, non_seasonal_ma=1)
# Fits ARIMA(2,0,1) exactly
```

2. **auto_arima** (automatic selection):

```text
spec = arima_reg(non_seasonal_ar=5).set_engine("auto_arima")
# Searches for best p in [0, 5] using AIC/BIC
```

**ARIMA Order Notation:**

* ARIMA(p,d,q): Non-seasonal components
* SARIMA(p,d,q)(P,D,Q,m): With seasonal components

**Usage Examples:**

```text
# Simple ARIMA(1,1,1)
spec = arima_reg(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1
)

# Seasonal ARIMA(1,1,1)(1,1,1,12)
spec = arima_reg(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_ar=1,
    seasonal_differences=1,
    seasonal_ma=1,
    seasonal_period=12
)

# Auto ARIMA (search up to ARIMA(5,2,5))
spec = arima_reg(
    non_seasonal_ar=5,
    non_seasonal_differences=2,
    non_seasonal_ma=5
).set_engine("auto_arima")
```

---

## prophet_reg()

**Purpose:** Facebook Prophet for time series with strong seasonality and holidays

**Function Signature:**

```console
   prophet_reg(
       growth: Literal['linear', 'logistic'] = 'linear',
       changepoint_prior_scale: Optional[float] = None,
       seasonality_prior_scale: Optional[float] = None,
       seasonality_mode: Literal['additive', 'multiplicative'] = 'additive',
       n_changepoints: Optional[int] = None,
       changepoint_range: Optional[float] = None,
       seasonality_yearly: Union[Literal['auto'], bool] = 'auto',
       seasonality_weekly: Union[Literal['auto'], bool] = 'auto',
       seasonality_daily: Union[Literal['auto'], bool] = 'auto',
       cap: Optional[float] = None,
       floor: Optional[float] = None,
       engine: str = 'prophet',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `growth` (default `"linear"`): `"linear"` or `"logistic"`. Logistic growth needs `cap`.
* `changepoint_prior_scale` (default `None`): Flexibility of automatic changepoint selection. `None` is resolved at fit time. A larger float allows a more flexible trend.
* `seasonality_prior_scale` (default `None`): Flexibility of seasonality. `None` is resolved at fit time.
* `seasonality_mode` (default `"additive"`): `"additive"` or `"multiplicative"`.
* `n_changepoints` (default `None`): Count of potential trend changepoints. `None` is resolved at fit time. Prophet's own default is 25.
* `changepoint_range` (default `None`): Fraction of history that may hold changepoints. `None` is resolved at fit time.
* `seasonality_yearly`, `seasonality_weekly`, `seasonality_daily` (default `"auto"`): `"auto"`, `True`, or `False`.
* `cap` (default `None`): Upper bound for logistic growth, written onto every row.
* `floor` (default `None`): Lower bound for logistic growth.
* `engine` (default `"prophet"`).


**Usage Examples:**

```text
# Standard Prophet with daily data
spec = prophet_reg(
    n_changepoints=25,
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0,
    seasonality_yearly="auto",
    seasonality_weekly="auto"
)

# More flexible Prophet
spec = prophet_reg(
    n_changepoints=50,
    changepoint_prior_scale=0.5,
    seasonality_mode="multiplicative"
)

# Logistic growth with capacity
spec = prophet_reg(growth="logistic")
# Requires 'cap' column in data
```

---

## exp_smoothing()

**Purpose:** Exponential Smoothing (ETS) for trend and seasonal patterns

**Function Signature:**

```console
   exp_smoothing(
       seasonal_period: Optional[int] = None,
       error: Optional[Literal['additive', 'multiplicative']] = 'additive',
       trend: Optional[Literal['additive', 'multiplicative']] = None,
       season: Optional[Literal['additive', 'multiplicative']] = None,
       damping: Optional[bool] = None,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `seasonal_period` (default `None`): Length of the seasonal cycle. Required when `season` is set.
* `error` (default `"additive"`): `"additive"` or `"multiplicative"`.
* `trend` (default `None`): `"additive"`, `"multiplicative"`, or `None`. The string `"none"` is stored as `None`.
* `season` (default `None`): `"additive"`, `"multiplicative"`, or `None`. The string `"none"` is stored as `None`.
* `damping` (default `None`): Damped trend. Requires `trend` to be set. `None` is resolved at fit time.
* `engine` (default `"statsmodels"`).


**ETS Models:**

* ETS(A,A,A): Additive error, trend, season
* ETS(M,A,M): Multiplicative error/season, additive trend
* etc.

**Usage Example:**

```text
spec = exp_smoothing(
    seasonal_period=12,
    error="additive",
    trend="additive",
    season="additive",
    damping=True
)
```

---

## seasonal_reg()

**Purpose:** STL (Seasonal-Trend decomposition using Loess) models

**Function Signature:**

```console
   seasonal_reg(
       seasonal_period_1: Optional[int] = None,
       seasonal_period_2: Optional[int] = None,
       seasonal_period_3: Optional[int] = None,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `seasonal_period_1` (Optional[int], default=None):

  - Primary seasonal period
  - Example: `seasonal_period_1=7` for weekly pattern in daily data

* `seasonal_period_2` (Optional[int], default=None):

  - Secondary seasonal period (for multiple seasonality)
  - Example: `seasonal_period_2=365` for yearly pattern

* `seasonal_period_3` (Optional[int], default=None):

  - Tertiary seasonal period

* `engine` (str, default="statsmodels"):

  - Available engines:

    * `"statsmodels"`: statsmodels STL/MSTL

**Multiple Seasonality:**

When multiple periods specified, uses MSTL (Multiple STL):

```text
spec = seasonal_reg(
    seasonal_period_1=7,     # Weekly
    seasonal_period_2=365    # Yearly
)
```

**Usage Example:**

```text
# Single seasonality
spec = seasonal_reg(seasonal_period_1=12)

# Multiple seasonality (daily data)
spec = seasonal_reg(
    seasonal_period_1=7,     # Weekly
    seasonal_period_2=365    # Yearly
)
```

---

## stl_reg()

**Purpose:** Seasonal-Trend decomposition using LOESS (STL) with ARIMA residual model

**Engine:** statsmodels (`statsmodels.tsa.forecasting.stl.STLForecast`)

**Function Signature:**

```console
   stl_reg(
       seasonal_period: Optional[int] = None,
       trend_deg: int = 1,
       seasonal_deg: int = 1,
       low_pass_deg: int = 1,
       robust: bool = False,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `seasonal_period` (int, default=12): Seasonal period — 12 for monthly data, 4 for quarterly, 7 for daily-with-weekly-pattern.
* `trend_deg` (int, default=1): Degree of local polynomial for trend extraction (0 or 1).
* `seasonal_deg` (int, default=1): Degree of local polynomial for seasonal extraction.
* `low_pass_deg` (int, default=1): Degree of polynomial for the low-pass filter.
* `robust` (bool, default=False): Use robust fitting to reduce the influence of outliers.

**How It Works:**

1. STL decomposes the series into trend, seasonal, and residual components.
2. An `ARIMA(1,1,0)` model is fitted to the de-seasonalized (trend-adjusted) series.
3. Forecasts recombine the ARIMA prediction with the seasonal component.

**Best For:**

* Strongly seasonal time series with outliers (use `robust=True`).
* When you need a transparent seasonal decomposition alongside the forecast.
* As a more interpretable alternative to `seasonal_reg` when only one seasonal period is needed.

**Usage Example:**

```text
from py_parsnip import stl_reg

model = stl_reg(seasonal_period=12, robust=True).set_engine("statsmodels")
fit = model.fit(train_data, formula="y ~ date")
outputs, coefs, stats = fit.extract_outputs(test_data)
```

---

## recursive_reg()

**Purpose:** Recursive multi-step forecasting with any sklearn-compatible model

**Function Signature:**

```console
   recursive_reg(
       base_model: py_parsnip.model_spec.ModelSpec,
       lags: Union[int, List[int], NoneType] = None,
       differentiation: Optional[int] = None,
       steps: Optional[int] = None,
       series_col: Optional[str] = None,
       engine: str = 'skforecast',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `lags` (Union[int, List[int]], default=3):

  - Lag configuration for autoregressive features
  - Options:

    * int: Use lags 1 through N (e.g., `lags=7` → lags [1,2,3,4,5,6,7])
    * List[int]: Specific lags (e.g., `lags=[1,7,14]` for weekly patterns)

  - Example: `lags=[1, 7, 14, 28]` for 1-day, 1-week, 2-week, 4-week lags

* `differentiation` (Optional[int], default=None):

  - Order of differencing for non-stationary series
  - Range: [0, 2]
  - None = no differencing
  - 1 = first-order differencing (most common)
  - Example: `differentiation=1` to remove trend

* `base_model` (Optional[ModelSpec], default=None):

  - Underlying model for forecasting
  - None = linear regression
  - Can use any sklearn-compatible model
  - Examples:

    * `base_model=linear_reg()`
    * `base_model=rand_forest(trees=100).set_mode("regression")`
    * `base_model=boost_tree(trees=50).set_mode("regression")`

* `engine` (str, default="skforecast"):

  - Available engines:

    * `"skforecast"`: skforecast library

**How Recursive Forecasting Works:**

1. Creates lagged features from target variable
2. Trains model: y(t) ~ y(t-1), y(t-2), ..., y(t-k)
3. For multi-step ahead forecasting:

   - Step 1: Predict y(t+1) using actual lags
   - Step 2: Use predicted y(t+1) to predict y(t+2)
   - Step 3: Continue recursively

**Usage Examples:**

```text
# Simple AR(7) with linear regression
spec = recursive_reg(lags=7)

# Custom lags with Random Forest
spec = recursive_reg(
    lags=[1, 7, 14, 28],
    base_model=rand_forest(trees=100).set_mode("regression")
)

# With differencing for non-stationary series
spec = recursive_reg(
    lags=14,
    differentiation=1,
    base_model=boost_tree(trees=50).set_mode("regression")
)
```

---

## varmax_reg()

**Purpose:** Vector Autoregression with Moving Average (multivariate time series)

**Function Signature:**

```console
   varmax_reg(
       non_seasonal_ar: Optional[int] = None,
       non_seasonal_ma: Optional[int] = None,
       trend: Literal['n', 'c', 't', 'ct'] = 'c',
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `non_seasonal_ar` (int, default=1):

  - VAR order (p)
  - Number of lagged observations
  - Applies to ALL outcome variables

* `non_seasonal_ma` (int, default=0):

  - VMA order (q)
  - Number of lagged errors

* `trend` (str, default="c"):

  - Trend specification
  - Options:

    * `"n"`: No trend
    * `"c"`: Constant (intercept)
    * `"ct"`: Constant + time trend
    * `"ctt"`: Constant + time trend + quadratic trend

* `engine` (str, default="statsmodels"):

  - Available engines:

    * `"statsmodels"`: statsmodels VARMAX

**Critical Requirement:**

VARMAX requires **at least 2 outcome variables** in the formula:

```text
# CORRECT - Multiple outcomes
fit = spec.fit(data, "y1 + y2 ~ date")           # Bivariate
fit = spec.fit(data, "y1 + y2 + y3 ~ date")      # Trivariate

# ERROR - Single outcome
fit = spec.fit(data, "y ~ date")  # Raises ValueError
```

**Multi-Outcome Predictions:**

Predictions include separate columns for each outcome:

```text
predictions = fit.predict(forecast_data)
# Returns: .pred_y1, .pred_y2 columns

predictions = fit.predict(forecast_data, type="conf_int")
# Returns: .pred_y1, .pred_y1_lower, .pred_y1_upper
#          .pred_y2, .pred_y2_lower, .pred_y2_upper
```

**Usage Example:**

```text
spec = varmax_reg(non_seasonal_ar=2, non_seasonal_ma=1)
fit = spec.fit(data, "sales + revenue ~ date + promo")
```

---

## neural_prophet_reg()

**Purpose:** Deep learning time series forecasting with AR-Net (NeuralProphet)

**Engine**: neuralprophet

**Key Parameters:**

* `n_changepoints`: Number of trend changepoints
* `n_lags`: Number of autoregressive lags
* `learning_rate`: Learning rate for training
* `epochs`: Number of training epochs

**Usage Example:**

```text
from py_parsnip import neural_prophet_reg

spec = neural_prophet_reg(
    n_changepoints=10,
    n_lags=14,
    learning_rate=0.01,
    epochs=100
)
fit = spec.fit(train, "sales ~ date")
```

---

## tbats_reg()

**Purpose:** TBATS models for complex and multiple seasonality (via statsforecast)

**Engine**: statsforecast

**Key Parameters:**

* `seasonal_period`: Seasonal period length

**Usage Example:**

```text
from py_parsnip import tbats_reg

spec = tbats_reg(seasonal_period=7)
fit = spec.fit(train, "sales ~ date")
```

---

## theta_reg()

**Purpose:** Theta method for simple robust univariate forecasting (via statsforecast)

**Engine**: statsforecast

**Key Parameters:**

* `seasonal_period`: Seasonal period length

**Usage Example:**

```text
from py_parsnip import theta_reg

spec = theta_reg(seasonal_period=12)
fit = spec.fit(train, "sales ~ date")
```

---

## croston_reg()

**Purpose:** Croston's method for intermittent/sparse demand forecasting (via statsforecast)

**Engine**: statsforecast

**Usage Example:**

```text
from py_parsnip import croston_reg

spec = croston_reg()
fit = spec.fit(train, "demand ~ date")
```

---

## dynamic_reg()

**Purpose:** Bayesian Dynamic Linear Model — intercept and each coefficient
follow an independent Gaussian random walk (West & Harrison DLM). Unlike
`linear_reg`, the *relationship* can drift over time.

**Engine:** `pymc` only (raw-path time series; requires a date column)

**Function Signature:**

```console
   dynamic_reg(
       prior_coef_drift: Optional[str] = None,
       prior_sigma: Optional[str] = None,
       trend: bool = False,
       damped_trend: bool = False,
       seasonal: bool = False,
       seasonal_period: Optional[int] = None,
       prior_level_drift: Optional[str] = None,
       prior_trend_drift: Optional[str] = None,
       prior_seasonal_drift: Optional[str] = None,
       engine: str = 'pymc',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `prior_coef_drift` (Optional[str], default=None): Prior DSL for the
  per-step random-walk innovation SD (default `"half_cauchy(0.1)"` if omitted).
  Smaller values → smoother, slower coefficient drift.
* `prior_sigma` (Optional[str], default=None): Prior DSL for observation
  noise (default `"half_cauchy(2.5)"` if omitted).
* `engine` (str, default="pymc"): Currently the only supported engine.

**Notes:**

* `fit.fit_data["coef_trace"]` holds each parameter's per-timestep
  posterior-mean trajectory. `extract_outputs()` coefficients are the
  **last** (most recent) timestep snapshot.
* Forecasting beyond the training window holds the last estimated state
  constant; interval width grows with accumulated random-walk variance.
* MCMC knobs (`draws`, `chains`, `tune`, `target_accept`) are
  engine args via `.set_engine("pymc", ...)` / `set_args()`, not
  factory kwargs.
* `ModelFit.update()` is **not** implemented for `dynamic_reg`
  (raises `NotImplementedError`). Sequential update exists only on the
  four PyMC engines for `linear_reg`, hierarchical, `poisson_bayes`,
  and `logistic_bayes`.
* Install Bayesian extras: `pip install -e ".[bayes]"`.

**Usage Example:**

```text
from py_parsnip import dynamic_reg

spec = dynamic_reg().set_engine(
    "pymc", chains=2, draws=1000, tune=1000, progressbar=False
)
fit = spec.fit(train_data, "sales ~ price + advertising")
# train_data must include a date column
preds = fit.predict(future_data)
```

---

## auto_ces()

**Purpose:** Automatic Complex Exponential Smoothing (statsforecast AutoCES)

**Function Signature:**

```console
   auto_ces(season_length: Optional[int] = None, model: str = 'Z', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `season_length` (Optional[int], default=None): Seasonal period (e.g. 12 monthly).
* `model` (str, default="Z"): `"Z"` auto-select, `"N"` simple, `"S"` seasonal,
  `"P"` polynomial trend, `"F"` full. Other values raise `ValueError`.
* `engine` (str, default="statsforecast"): statsforecast `AutoCES`.

**Usage Example:**

```text
from py_parsnip import auto_ces

spec = auto_ces(season_length=12)
fit = spec.fit(train, "sales ~ date")
```

---

## auto_theta()

**Purpose:** Automatic Theta method (statsforecast AutoTheta)

**Function Signature:**

```console
   auto_theta(
       season_length: Optional[int] = None,
       decomposition_type: str = 'multiplicative',
       engine: str = 'statsforecast',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `season_length` (Optional[int], default=None): Seasonal period.
* `decomposition_type` (str, default="multiplicative"): `"multiplicative"` or `"additive"`.
* `engine` (str, default="statsforecast"): statsforecast `AutoTheta`.

**Usage Example:**

```text
from py_parsnip import auto_theta

spec = auto_theta(season_length=7, decomposition_type="additive")
fit = spec.fit(train, "sales ~ date")
```

---

## panel_reg()

**Purpose:** Panel regression with fixed effects, random effects, or random slopes

**Engine**: statsmodels

**Key Parameters:**

* `random_effects`: `"intercept"` (default), `"slope"`, `"both"`, or None

**Usage Example:**

```text
from py_parsnip import panel_reg
from py_workflows import workflow

# Random intercepts, the default
spec = panel_reg(random_effects="intercept")
fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit_global(data, group_col="store_id")

# Random slopes
spec = panel_reg(random_effects="slope")

# Random intercepts and slopes
spec = panel_reg(random_effects="both")
```

---

## window_reg()

**Purpose:** Window-based regression for time series features

**Usage Example:**

```text
from py_parsnip import window_reg

spec = window_reg(window_size=7)
fit = spec.fit(train, "sales ~ .")
```

---

# Bayesian Models

## poisson_bayes()

**Purpose:** Bayesian Poisson regression for count data with uncertainty quantification

**Engine**: pymc

**Usage Example:**

```text
from py_parsnip import poisson_bayes

spec = poisson_bayes()
fit = spec.fit(count_data, "count ~ x1 + x2")
preds = fit.predict(test, type='predictive')
```

---

## logistic_bayes()

**Purpose:** Bayesian logistic regression for binary outcomes with uncertainty

**Engine**: pymc

**Prediction Types:**

* `type='prob'`: Probability predictions (returns `.pred_prob`)
* `type='class'`: Class predictions (returns `.pred_class`)

**Usage Example:**

```text
from py_parsnip import logistic_bayes

spec = logistic_bayes()
fit = spec.fit(binary_data, "outcome ~ x1 + x2")
preds = fit.predict(test, type='prob')
```

---

# Additional Models

## rule_fit()

**Purpose:** RuleFit models combining rules and linear terms

**Usage Example:**

```text
from py_parsnip import rule_fit

spec = rule_fit()
fit = spec.fit(train, "y ~ .")
```

---

## pls()

**Purpose:** Partial Least Squares regression

**Usage Example:**

```text
from py_parsnip import pls

spec = pls(num_comp=5)
fit = spec.fit(train, "y ~ .")
```

---

## bag_tree()

**Purpose:** Bagged decision trees

**Usage Example:**

```text
from py_parsnip import bag_tree

spec = bag_tree(trees=50)
fit = spec.fit(train, "y ~ .")
```

---

# Hybrid Time Series Models

## arima_boost()

**Purpose:** ARIMA + XGBoost hybrid for combining linear and non-linear patterns

**Function Signature:**

```console
   arima_boost(
       seasonal_period: Optional[int] = None,
       non_seasonal_ar: int = 0,
       non_seasonal_differences: int = 0,
       non_seasonal_ma: int = 0,
       seasonal_ar: int = 0,
       seasonal_differences: int = 0,
       seasonal_ma: int = 0,
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       engine: str = 'hybrid_arima_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

Combines all `arima_reg()` parameters with `boost_tree()` parameters:

* ARIMA parameters: Same as `arima_reg()`
* XGBoost parameters: Same as `boost_tree()`

**How It Works:**

1. Fits ARIMA to capture linear time series patterns
2. Fits XGBoost to ARIMA residuals to capture non-linear patterns
3. Final prediction = ARIMA prediction + XGBoost prediction

**Usage Example:**

```text
spec = arima_boost(
    # ARIMA component
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_period=12,
    # XGBoost component
    trees=100,
    tree_depth=4,
    learn_rate=0.1
)
```

---

## prophet_boost()

**Purpose:** Prophet + XGBoost hybrid for seasonality + non-linear patterns

**Function Signature:**

```console
   prophet_boost(
       growth: Literal['linear', 'logistic'] = 'linear',
       changepoint_prior_scale: Optional[float] = None,
       seasonality_prior_scale: Optional[float] = None,
       seasonality_mode: Literal['additive', 'multiplicative'] = 'additive',
       n_changepoints: Optional[int] = None,
       changepoint_range: Optional[float] = None,
       seasonality_yearly: Union[Literal['auto'], bool] = 'auto',
       seasonality_weekly: Union[Literal['auto'], bool] = 'auto',
       seasonality_daily: Union[Literal['auto'], bool] = 'auto',
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       engine: str = 'hybrid_prophet_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

Combines `prophet_reg()` and `boost_tree()` parameters.

**How It Works:**

1. Fits Prophet to capture trend and seasonality
2. Fits XGBoost to Prophet residuals
3. Final prediction = Prophet prediction + XGBoost prediction

**Usage Example:**

```text
spec = prophet_boost(
    # Prophet component
    n_changepoints=50,
    changepoint_prior_scale=0.5,
    # XGBoost component
    trees=100,
    tree_depth=6,
    learn_rate=0.1
)
```

---

## lm_boost()

**Purpose:** Linear regression + XGBoost on residuals (linear structure, then non-linear remainder)

**Function Signature:**

```console
   lm_boost(
       penalty: Optional[float] = None,
       mixture: Optional[float] = None,
       intercept: bool = True,
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       stop_iter: Optional[int] = None,
       engine: str = 'hybrid_lm_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Notes:** Stage-2 booster knobs default to `None` (auto-resolved at fit
time from series length/frequency). `penalty` / `mixture` select OLS,
Ridge, Lasso, or ElasticNet for the linear stage.

**Usage Example:**

```text
from py_parsnip import lm_boost

spec = lm_boost(penalty=0.1, mixture=0.0, trees=100)
```

---

## stl_boost()

**Purpose:** STL decomposition + XGBoost on the remainder

**Function Signature:**

```console
   stl_boost(
       season_period: int = 12,
       trend_deg: int = 1,
       seasonal_deg: int = 1,
       robust: Optional[bool] = None,
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       stop_iter: Optional[int] = None,
       engine: str = 'hybrid_stl_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

`season_period` must be >= 2. `trend_deg` / `seasonal_deg` must be
`0` or `1`. Booster knobs and `robust` default to `None` (auto).

---

## ets_boost()

**Purpose:** ETS + XGBoost on residuals

**Function Signature:**

```console
   ets_boost(
       error: str = 'add',
       trend: Optional[str] = None,
       seasonal: Optional[str] = None,
       seasonal_period: Optional[int] = None,
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       stop_iter: Optional[int] = None,
       engine: str = 'hybrid_ets_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

`trend` / `seasonal` must be `None`, `"additive"` / `"add"`, or
`"multiplicative"` / `"mul"` — never the string `"none"`.

---

## gam_boost()

**Purpose:** GAM + XGBoost on residuals

**Function Signature:**

```console
   gam_boost(
       select_features: Optional[bool] = None,
       n_splines: Optional[int] = None,
       trees: Optional[int] = None,
       tree_depth: Optional[int] = None,
       learn_rate: Optional[float] = None,
       min_n: Optional[int] = None,
       loss_reduction: Optional[float] = None,
       sample_size: Optional[float] = None,
       mtry: Optional[float] = None,
       stop_iter: Optional[int] = None,
       engine: str = 'hybrid_gam_xgboost',
   ) -> py_parsnip.model_spec.ModelSpec
```

Stage-1 GAM knobs and stage-2 booster knobs default to `None` (auto-resolved).

---

## lm_gam()

**Purpose:** Linear model + LinearGAM correction on residuals (complement of `gam_boost`)

**Function Signature:**

```console
   lm_gam(
       penalty: Optional[float] = None,
       mixture: Optional[float] = None,
       intercept: bool = True,
       n_splines: int = 10,
       select_splines: bool = False,
       engine: str = 'hybrid_lm_gam',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Usage Example:**

```text
from py_parsnip import lm_gam

spec = lm_gam(penalty=0.1, mixture=0.0, n_splines=15)
```

---

# Generic Hybrid Models

## hybrid_model()

**Purpose:** Combine any two arbitrary models with four strategies

**Function Signature:**

```console
   hybrid_model(
       model1: Optional[py_parsnip.model_spec.ModelSpec] = None,
       model2: Optional[py_parsnip.model_spec.ModelSpec] = None,
       strategy: Literal['residual', 'sequential', 'weighted', 'custom_data'] = 'residual',
       weight1: float = 0.5,
       weight2: float = 0.5,
       split_point: Union[int, float, str, NoneType] = None,
       blend_predictions: str = 'weighted',
       engine: str = 'generic_hybrid',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `model1` (Optional[ModelSpec], default=None):

  - First model specification
  - Required parameter
  - Can be any model type
  - Example: `model1=linear_reg()`

* `model2` (Optional[ModelSpec], default=None):

  - Second model specification
  - Required parameter
  - Can be any model type
  - Example: `model2=rand_forest(trees=100).set_mode("regression")`

* `strategy` (str, default="residual"):

  - How to combine the two models
  - Options:

    1. **"residual"** (default):

       - Train model1 on y
       - Train model2 on residuals from model1
       - Prediction = model1_pred + model2_pred
       - Use case: Capture what model1 misses

    2. **"sequential"**:

       - Train model1 on early period (before split_point)
       - Train model2 on later period (after split_point)
       - Use model1 before split, model2 after
       - Use case: Handle regime changes, structural breaks
       - **Requires `split_point` parameter**

    3. **"weighted"**:

       - Train both models on same data
       - Prediction = weight1 × model1_pred + weight2 × model2_pred
       - Use case: Simple ensemble, reduce variance

    4. **"custom_data"** (NEW):

       - Train model1 on data['model1']
       - Train model2 on data['model2']
       - Datasets can have different/overlapping date ranges
       - Prediction blends both models based on `blend_predictions`
       - Use case: Different training periods, adaptive learning
       - **Requires dict input to fit()**

* `weight1` (float, default=0.5):

  - Weight for model1 in weighted/custom_data strategies
  - Range: [0, 1]
  - Should sum to 1.0 with weight2 for interpretability
  - Example: `weight1=0.6` gives more weight to model1

* `weight2` (float, default=0.5):

  - Weight for model2
  - Same interpretation as weight1

* `split_point` (Optional[Union[int, float, str]], default=None):

  - For sequential strategy - where to split time periods
  - Options:

    * int: Row index (e.g., `split_point=100`)
    * float: Proportion (e.g., `split_point=0.7` for 70/30 split)
    * str: Date string (e.g., `split_point="2020-06-01"`)

  - Required for sequential strategy

* `blend_predictions` (str, default="weighted"):

  - For custom_data strategy - how to combine predictions
  - Options:

    * `"weighted"`: weight1 × pred1 + weight2 × pred2 (default)
    * `"avg"`: simple average (0.5 × pred1 + 0.5 × pred2)
    * `"model1"`: use only model1 predictions
    * `"model2"`: use only model2 predictions

* `engine` (str, default="generic_hybrid"):

  - Available engines:

    * `"generic_hybrid"`: Generic hybrid engine

**Strategy Details:**

**1. Residual Strategy (Default):**

```text
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest(trees=100).set_mode("regression"),
    strategy="residual"
)
fit = spec.fit(data, "y ~ x1 + x2")
```

Flow:
1. Fit linear_reg to predict y
2. Calculate residuals = y - linear_pred
3. Fit rand_forest to predict residuals
4. Final prediction = linear_pred + forest_pred

**2. Sequential Strategy:**

```text
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest(trees=100).set_mode("regression"),
    strategy="sequential",
    split_point="2020-06-01"  # Regime change date
)
fit = spec.fit(data, "y ~ x1 + x2")
```

Flow:
1. Split data at 2020-06-01
2. Fit linear_reg on data before 2020-06-01
3. Fit rand_forest on data after 2020-06-01
4. Use appropriate model based on prediction date

**3. Weighted Strategy:**

```text
spec = hybrid_model(
    model1=linear_reg(),
    model2=svm_rbf(cost=1.0).set_mode("regression"),
    strategy="weighted",
    weight1=0.6,
    weight2=0.4
)
fit = spec.fit(data, "y ~ x1 + x2")
```

Flow:
1. Fit both models on full data
2. Prediction = 0.6 × linear_pred + 0.4 × svm_pred

**4. Custom Data Strategy (NEW):**

```text
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest(trees=100).set_mode("regression"),
    strategy="custom_data",
    blend_predictions="weighted",
    weight1=0.4,  # Less weight on older model
    weight2=0.6   # More weight on recent model
)

# Fit with separate datasets (can overlap)
early_data = df[df['date'] < '2020-07-01']     # 100 obs
later_data = df[df['date'] >= '2020-04-01']    # 80 obs, 3-month overlap

fit = spec.fit({'model1': early_data, 'model2': later_data}, 'y ~ x1 + x2')
```

Flow:
1. Fit linear_reg on early_data (2020-01-01 to 2020-06-30)
2. Fit rand_forest on later_data (2020-04-01 to 2020-08-31)
3. For predictions: 0.4 × linear_pred + 0.6 × forest_pred

**Use Cases:**

* **Residual**: Combine complementary models (linear + non-linear)
* **Sequential**: Handle regime changes, structural breaks in data
* **Weighted**: Ensemble for variance reduction
* **Custom Data**: Adaptive learning, evolving data distributions

**Validation:**

```console
# Error: missing models
hybrid_model(model1=linear_reg(), model2=None)  # ValueError

# Error: sequential without split_point
hybrid_model(
    model1=linear_reg(),
    model2=linear_reg(),
    strategy="sequential"
)  # ValueError: split_point required

# Warning: weights don't sum to 1
hybrid_model(
    model1=linear_reg(),
    model2=linear_reg(),
    strategy="weighted",
    weight1=0.7,
    weight2=0.5
)  # Warning: weights sum to 1.2
```

**Output Structure:**

Three DataFrames from `extract_outputs()`:

1. **Coefficients**: Includes strategy, model1_type, model2_type, weights (if applicable)
2. **Stats**: Includes n_obs_model1, n_obs_model2 (for custom_data)
3. **Outputs**: Standard actuals, fitted, residuals, forecast

---

# Causal Models

## causal_forest()

**Purpose:** Heterogeneous treatment-effect estimation via econml CausalForestDML

**Function Signature:**

```console
   causal_forest(
       n_estimators: int = 200,
       max_depth: Optional[int] = None,
       min_samples_leaf: int = 5,
       engine: str = 'econml',
   ) -> py_parsnip.model_spec.ModelSpec
```

Uses standard `mode="regression"`; treatment/CATE semantics live in the
engine. Optional dependency: `econml`.

**Usage Example:**

```text
from py_parsnip import causal_forest

spec = causal_forest(n_estimators=500, max_depth=10)
```

---

## tlearner_reg() / slearner_reg() / xlearner_reg() / rlearner_reg()

**Purpose:** Meta-learners for CATE estimation (`py_causal` engine)

All four use `mode="regression"`. They require a binary `treatment`
column; CATE / ATE handling is in the engine. `base_model=None` defers
to a `GradientBoostingRegressor` at fit time.

**Function Signatures:**

```console
tlearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal")
slearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal")
xlearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal")
rlearner_reg(
    base_model: Optional[Any] = None,
    n_folds: int = 2,
    propensity_clip: float = 0.01,
    engine: str = "py_causal"
)
```

* **T-Learner:** separate outcome models for treated vs control; CATE = μ₁(x) − μ₀(x)
* **S-Learner:** one outcome model with treatment as a feature; CATE by toggling T
* **X-Learner:** two-stage cross-learner with propensity-weighted CATE models
* **R-Learner:** Robinson orthogonal learner; `n_folds` (min 2) and `propensity_clip`

**Usage Example:**

```text
from py_parsnip import tlearner_reg, rlearner_reg
from sklearn.ensemble import RandomForestRegressor

spec = tlearner_reg(base_model=RandomForestRegressor(n_estimators=50))
spec = rlearner_reg(n_folds=5, propensity_clip=0.05)
```

---

# Baseline Models

## null_model()

**Purpose:** Simple baseline models (mean, median)

**Function Signature:**

```console
   null_model(strategy: Literal['mean', 'median', 'last'] = 'mean', engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `strategy` (default `"mean"`): `"mean"`, `"median"`, or `"last"` on a regression outcome. Classification predicts the training mode.
* `engine` (default `"parsnip"`).


**Usage Example:**

```text
# Mean baseline
spec = null_model(strategy="mean")

# Median baseline
spec = null_model(strategy="median")
```

---

## naive_reg()

**Purpose:** Naive time series forecasting baselines

**Function Signature:**

```console
   naive_reg(
       strategy: Literal['naive', 'seasonal_naive', 'drift', 'window'] = 'naive',
       seasonal_period: Optional[int] = None,
       window_size: Optional[int] = None,
       engine: str = 'parsnip',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `strategy` (default `"naive"`): `"naive"` (last value), `"seasonal_naive"`, `"drift"`, or `"window"`.
* `seasonal_period` (default `None`): Season length for `"seasonal_naive"`.
* `window_size` (default `None`): Window length for `"window"`.
* `engine` (default `"parsnip"`).


**Usage Examples:**

```text
# Naive: y_hat(t) = y(t-1)
spec = naive_reg(strategy="naive")

# Seasonal naive: y_hat(t) = y(t-m)
spec = naive_reg(strategy="seasonal_naive", seasonal_period=12)

# Drift: y_hat(t) = y(t-1) + (y(T) - y(1)) / (T-1)
spec = naive_reg(strategy="drift")
```

---

# Manual Coefficient Models

## manual_reg()

**Purpose:** User-specified coefficients (no model fitting)

**Function Signature:**

```console
   manual_reg(
       coefficients: Optional[Dict[str, float]] = None,
       intercept: Optional[float] = None,
       engine: str = 'parsnip',
   ) -> py_parsnip.model_spec.ModelSpec
```

**Parameters:**

* `coefficients` (Dict[str, float]):

  - Dictionary mapping variable names to coefficient values
  - Keys must match predictor column names
  - Values are the coefficients to use
  - Example: `coefficients={"x1": 0.5, "x2": -0.3}`

* `intercept` (float, default=0.0):

  - Intercept term
  - Added to all predictions
  - Example: `intercept=10.0`

* `engine` (str, default="manual"):

  - Available engines:

    * `"manual"`: Manual coefficient implementation

**Use Cases:**

1. Compare with external models (Excel, R, SAS)
2. Incorporate domain knowledge
3. Reproduce published models
4. Benchmark against established baselines

**Usage Example:**

```text
# Manual coefficients from external source
spec = manual_reg(
    coefficients={
        "price": -0.5,
        "advertising": 2.3,
        "competitor_price": 0.8
    },
    intercept=100.0
)

fit = spec.fit(data, "sales ~ price + advertising + competitor_price")
predictions = fit.predict(new_data)
```

**Notes:**

* No actual fitting occurs - coefficients are fixed
* `fit()` validates coefficients match formula predictors
* Useful for comparing py-tidymodels predictions with external forecasts

---

# Deprecated Models

## sarimax_reg()

**Deprecated.** Use `arima_reg` instead — it already accepts the
full SARIMAX seasonal and exogenous parameterization.

**Function Signature:**

```console
   sarimax_reg(
       non_seasonal_ar: Optional[int] = None,
       non_seasonal_differences: Optional[int] = None,
       non_seasonal_ma: Optional[int] = None,
       seasonal_ar: Optional[int] = None,
       seasonal_differences: Optional[int] = None,
       seasonal_ma: Optional[int] = None,
       seasonal_period: Optional[int] = None,
       with_intercept: bool = True,
       engine: str = 'statsmodels',
   ) -> py_parsnip.model_spec.ModelSpec
```

Calling `sarimax_reg()` emits a deprecation warning and still returns a
`ModelSpec` for compatibility.

---

# Cross-Cutting Concepts

## Engine Selection

Most models support multiple engines. Set via `.set_engine()` method:

```text
spec = linear_reg().set_engine("statsmodels")
spec = boost_tree(trees=100).set_mode("regression").set_engine("lightgbm")
```

## Mode Setting

Some models require explicit mode setting:

```text
# Method 1: Constructor parameter (rand_forest, boost_tree)
spec = rand_forest(trees=100).set_mode("regression")

# Method 2: set_mode() method (decision_tree, svm_rbf, etc.)
spec = decision_tree(tree_depth=5).set_mode("regression")
```

## Tunable Parameters

Mark parameters for tuning with `tune()`:

```text
from py_tune import tune

spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
)
```

## Prediction Types

All models support `type` parameter in `predict()`:

```text
# Numeric predictions (default)
preds = fit.predict(new_data, type="numeric")

# Confidence intervals (time series models)
preds = fit.predict(new_data, type="conf_int")
# Returns: .pred, .pred_lower, .pred_upper

# Classification predictions
preds = fit.predict(new_data, type="class")     # Class labels
preds = fit.predict(new_data, type="prob")      # Probabilities
```

## Output Structure

All models return three DataFrames from `extract_outputs()`:

```text
outputs, coefficients, stats = fit.extract_outputs()
```

1. **Outputs DataFrame**: Observation-level results

   - `actuals`: True values
   - `fitted`: Model predictions
   - `forecast`: Combined actual/fitted series
   - `residuals`: actuals - fitted
   - `split`: "train", "test", or "forecast"
   - `model`, `model_group_name`, `group`: Metadata

2. **Coefficients DataFrame**: Model parameters

   - `variable`: Parameter name
   - `coefficient`: Parameter value
   - `std_error`, `t_stat`, `p_value`: Statistical inference (if available)
   - `ci_0.025`, `ci_0.975`: 95% confidence interval
   - `vif`: Variance Inflation Factor
   - Tree models: Feature importances instead
   - Time series: Hyperparameters as "coefficients"

3. **Stats DataFrame**: Model-level metrics

   - `metric`: Metric name (RMSE, MAE, R², etc.)
   - `value`: Metric value
   - `split`: "train", "test", ""
   - Additional: formula, model_type, n_obs_train, date ranges

## Formula Syntax

Uses formulaic formula syntax (R-style):

```text
# Simple formula
"y ~ x1 + x2"

# All predictors
"y ~ ."

# Interactions
"y ~ x1 + x2 + x1:x2"
"y ~ x1 * x2"  # Expands to x1 + x2 + x1:x2

# Transformations with I()
"y ~ x1 + I(x1**2)"           # Polynomial
"y ~ x1 + x2 + I(x1*x2)"      # Manual interaction
"y ~ I(x1 + x2)"              # Sum

# Categorical encoding
"y ~ C(category)"             # Dummy encoding

# Multiple outcomes (VARMAX only)
"y1 + y2 ~ date"              # Bivariate
"y1 + y2 + y3 ~ date + x1"    # Trivariate with exog
```

---

# Performance Considerations

## Model Selection Guide

**For Interpretability:**
1. `linear_reg(engine="statsmodels")` - Full statistical inference
2. `decision_tree()` - Visual decision paths
3. `gen_additive_mod()` - Smooth interpretable curves

**For Accuracy (Tabular Data):**
1. `boost_tree(engine="xgboost")` - Often best performance
2. `boost_tree(engine="lightgbm")` - Faster, large datasets
3. `rand_forest()` - Good default, robust
4. `extra_trees()` - Extra randomization, reduces overfitting on noisy data

**For Classification (Probabilistic):**
1. `naive_bayes()` - Fast, high-dimensional or sparse data
2. `rand_forest().set_mode("classification")` - General-purpose
3. `boost_tree(engine="xgboost").set_mode("classification")` - High accuracy

**For Time Series:**
1. `prophet_reg()` - Strong seasonality, holidays
2. `arima_reg()` - Linear temporal patterns
3. `dynamic_reg()` - Time-varying coefficients (Bayesian DLM; `pymc`)
4. `prophet_boost()`/`arima_boost()`/`lm_boost()`/`ets_boost()`/`stl_boost()`/`gam_boost()`/`lm_gam()` - Hybrid remainder models
5. `recursive_reg()` - Multi-step ML forecasting
6. `neural_prophet_reg()` - Deep learning time series
7. `tbats_reg()` - Complex/multiple seasonality
8. `theta_reg()` / `auto_theta()` - Theta method (manual vs automatic)
9. `auto_ces()` - Complex exponential smoothing
10. `croston_reg()` - Intermittent demand
11. `stl_reg()` - STL decomposition with ARIMA, robust to outliers

**For Forecasting:**

Use the `forecast()` method for h-step ahead predictions:

```text
# Generate 30-step ahead forecast
forecast_df = wf_fit.forecast(horizon=30)

# Per-group forecasts
nested_forecast = nested_fit.forecast(horizon=30)
```

**For Categorical Features:**
1. `boost_tree(engine="catboost")` - Native categorical support
2. `rand_forest()` - Handles categoricals well

**For Large Datasets:**
1. `boost_tree(engine="lightgbm")` - Memory efficient
2. `linear_reg()` - Fast, scalable
3. `svm_linear()` - Linear scaling

## Computational Complexity

**Fast (< 1 second for 10k rows):**
- `linear_reg()`
- `null_model()`, `naive_reg()`
- `decision_tree()`

**Moderate (1-10 seconds for 10k rows):**
- `rand_forest(trees=100)`
- `boost_tree(trees=100)`
- `svm_rbf()`

**Slow (10+ seconds for 10k rows):**
- `prophet_reg()` - Complex seasonal decomposition
- `arima_reg()` - MLE estimation
- `nearest_neighbor()` - Distance calculations
- `boost_tree(trees=1000)` - Many iterations

## Memory Usage

**Low Memory:**
- All linear models
- `decision_tree()`
- Time series models

**High Memory:**
- `rand_forest(trees=1000)` - Stores all trees
- `nearest_neighbor()` - Stores all training data
- `boost_tree(engine="xgboost")` - Tree storage

## Parallelization

**Multi-core Support:**
- `rand_forest()` - Parallel tree building
- `boost_tree()` - Some engines support parallel training
- Cross-validation in `tune_grid()` - Parallel fold evaluation

---

# Common Workflows

## Basic Regression

```text
from py_parsnip import linear_reg
from py_workflows import Workflow

# Create and fit workflow
spec = linear_reg()
wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
fit = wf.fit(train_data)

# Predict and evaluate
preds = fit.predict(test_data)
fit = fit.evaluate(test_data)

# Extract outputs
outputs, coefs, stats = fit.extract_outputs()
```

## Time Series Forecasting

```text
from py_parsnip import prophet_reg

# Create and fit model
spec = prophet_reg(
    n_changepoints=50,
    changepoint_prior_scale=0.5,
    seasonality_mode="multiplicative"
)
fit = spec.fit(train_data, "y ~ date + regressor1")

# Forecast future
future_data = pd.DataFrame({
    'date': pd.date_range('2024-01-01', periods=30),
    'regressor1': future_values
})
forecast = fit.predict(future_data, type="conf_int")
```

## Hyperparameter Tuning

```text
from py_parsnip import boost_tree
from py_tune import tune, tune_grid, grid_regular
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, r_squared

# Mark parameters for tuning
spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
).set_mode("regression")

# Create workflow
wf = Workflow().add_formula("y ~ .").add_model(spec)

# Create CV folds
folds = vfold_cv(train_data, v=5)

# Create grid
grid = grid_regular(
    {"trees": {"range": (50, 500), "levels": 5},
     "tree_depth": {"range": (3, 8), "levels": 3},
     "learn_rate": {"range": (0.01, 0.3), "trans": "log", "levels": 4}},
    levels=3
)

# Tune
results = tune_grid(wf, folds, grid=grid, metrics=metric_set(rmse, r_squared))

# Select best
best = results.select_best("rmse", maximize=False)
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train_data)
```

## Multi-Model Comparison

```console
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, boost_tree

# Define models
models = [
    linear_reg(),
    rand_forest(trees=300).set_mode("regression"),
    boost_tree(trees=100).set_mode("regression").set_engine("xgboost")
]

# Define formulas
formulas = [
    "y ~ x1 + x2",
    "y ~ x1 + x2 + I(x1**2)",
    "y ~ x1 * x2"  # With interaction
]

# Create all combinations (3 × 3 = 9 workflows)
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Evaluate all
folds = vfold_cv(train_data, v=5)
results = wf_set.fit_resamples(resamples=folds, metrics=metric_set(rmse, mae))

# Rank and visualize
top_models = results.rank_results("rmse", n=5)
results.autoplot("rmse")
```

## Checked example



```python
from py_parsnip import boost_tree, panel_reg, rand_forest

assert boost_tree(trees=10).set_mode("regression").mode == "regression"
assert rand_forest(trees=10).set_mode("regression").mode == "regression"
assert panel_reg(random_effects="both").args["random_effects"] == "both"
```

## Factory signatures

<!-- api-factory-signatures:start -->

```text
null_model(strategy: Literal['mean', 'median', 'last'] = 'mean', engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
    Create a null/baseline model specification. The null model predicts a constant value for all observations: - Regression: mean, median, or last value of training outcomes - Classification: mode (most frequent class) of...
naive_reg(strategy: Literal['naive', 'seasonal_naive', 'drift', 'window'] = 'naive', seasonal_period: Optional[int] = None, window_size: Optional[int] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
    Create a naive forecasting model specification. Naive methods are essential baselines for time series forecasting: - **naive**: Predicts last observed value (random walk) y_t = y_{t-1} - **seasonal_naive** (snaive): P...
linear_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a linear regression model specification. Args: penalty: Regularization penalty (0 = no penalty, higher = more penalty) - For sklearn Ridge: maps to 'alpha' - For sklearn ElasticNet: maps to 'alpha' mixture: Mix...
poisson_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a Poisson regression model specification. Poisson regression is a generalized linear model (GLM) for count data. It uses a log link function and assumes the response follows a Poisson distribution, making it id...
zero_inflated_reg(dist: Literal['poisson', 'negbin'] = 'poisson', inflation: Literal['logit', 'probit'] = 'logit', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a zero-inflated count model specification. ''dist="negbin"'' uses ''ZeroInflatedNegativeBinomialP''. The inflation equation uses the same predictors as the count equation.
hurdle_reg(dist: Literal['poisson', 'negbin'] = 'poisson', zerodist: Literal['poisson', 'negbin'] = 'poisson', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a hurdle count model specification. ''dist'' is the positive-count distribution. ''zerodist'' is the distribution used for the hurdle (zero vs positive) equation.
gen_additive_mod(select_features: Optional[bool] = None, adjust_deg_free: Union[int, float, NoneType] = None, engine: str = 'pygam') -> py_parsnip.model_spec.ModelSpec
    Create a Generalized Additive Model (GAM) specification. GAMs extend linear models by replacing linear terms with smooth functions, allowing automatic detection of non-linear relationships while maintaining interpreta...
bayesian_ridge(alpha_1: float = 1e-06, alpha_2: float = 1e-06, lambda_1: float = 1e-06, lambda_2: float = 1e-06, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Bayesian Ridge regression model specification. Bayesian Ridge regression estimates a probabilistic model of the regression problem using priors on the precision of noise and coefficients. It automatically det...
huber_reg(epsilon: float = 1.35, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Huber regression model specification. Huber regression uses a loss function that is quadratic for small residuals and linear for large residuals, making it robust to outliers while still being efficient for n...
quantile_reg(quantile: float = 0.5, penalty: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a quantile regression model specification. Quantile regression estimates conditional quantiles of the response, making it useful for: - Robust estimation (median regression is less sensitive to outliers) - Pred...
robust_reg(m_estimator: str = 'huber', engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a Robust Regression model specification. Robust regression uses M-estimators to downweight observations with large residuals, making the regression resistant to outliers. Args: m_estimator: Type of M-estimator...
glm(family: str = 'gaussian', link: Optional[str] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a Generalized Linear Model specification. GLMs model the relationship between predictors and response through: - A random component (distribution family) - A systematic component (linear predictor) - A link fun...
decision_tree(tree_depth: Optional[int] = None, min_n: Optional[int] = None, cost_complexity: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a decision tree model specification. Args: tree_depth: Maximum depth of the tree - For sklearn: maps to 'max_depth' - Default: None -> resolved at fit time by the frequency-adaptive resolver to a conservative,...
rand_forest(mtry: Optional[int] = None, trees: Optional[int] = None, min_n: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a random forest model specification. Args: mtry: Number of variables to sample at each split - For sklearn: maps to 'max_features' - Default: None -> resolved at fit time to ~p/3 (the R randomForest/ ranger con...
bag_tree(trees: Optional[int] = None, min_n: Optional[int] = None, cost_complexity: Optional[float] = None, tree_depth: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a bagged tree model specification. Bagging (Bootstrap Aggregating) creates an ensemble of decision trees by training each tree on a bootstrap sample of the data. Reduces variance and overfitting compared to a s...
extra_trees(trees: Optional[int] = None, min_n: Optional[int] = None, mtry: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create an Extra Trees regression model specification. Extra Trees (Extremely Randomized Trees) is an ensemble method that builds multiple decision trees with random splits. Parameters ---------- trees : int, optional...
boost_tree(trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, mtry: Union[int, float, NoneType] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, stop_iter: Optional[int] = None, reg_alpha: Optional[float] = None, reg_lambda: Optional[float] = None, quantile: Optional[float] = None, quantiles: Optional[List[float]] = None, seed: Optional[int] = None, engine: str = 'xgboost') -> py_parsnip.model_spec.ModelSpec
    Create a boosted tree model specification. Args: trees: Number of boosting iterations (default depends on engine) - Maps to 'n_estimators' in all engines tree_depth: Maximum tree depth (default depends on engine) - Ma...
svm_rbf(cost: Optional[float] = None, rbf_sigma: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a support vector machine model specification with RBF kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying training p...
svm_linear(cost: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a support vector machine model specification with linear kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying trainin...
svm_poly(cost: Optional[float] = None, degree: Optional[int] = None, scale_factor: Optional[float] = None, margin: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a support vector machine model specification with polynomial kernel. Args: cost: Regularization parameter (C) - For sklearn: maps to 'C' - Controls trade-off between smooth decision boundary and classifying tra...
nearest_neighbor(neighbors: Optional[int] = None, weight_func: Optional[str] = None, dist_power: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a k-nearest neighbors model specification. Args: neighbors: Number of neighbors to use for predictions - For sklearn: maps to 'n_neighbors' - Default: 5 weight_func: Weight function used in prediction - For skl...
mars(num_terms: Optional[int] = None, prod_degree: Optional[int] = None, prune_method: Optional[str] = None, engine: str = 'pyearth') -> py_parsnip.model_spec.ModelSpec
    Create a MARS (Multivariate Adaptive Regression Splines) model specification. MARS is an adaptive procedure for regression that uses piecewise linear basis functions (hinge functions) to model non-linear relationships...
mlp(hidden_units: Union[int, Tuple[int, ...], NoneType] = None, penalty: Optional[float] = None, epochs: Optional[int] = None, learn_rate: Optional[float] = None, activation: Optional[str] = None, early_stopping: Optional[bool] = None, validation_fraction: Optional[float] = None, n_iter_no_change: Optional[int] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a multi-layer perceptron (neural network) model specification. Args: hidden_units: Number of hidden units in each layer - For sklearn: maps to 'hidden_layer_sizes' - Can be int (single hidden layer) or tuple (m...
arima_reg(seasonal_period: Optional[int] = None, non_seasonal_ar: Optional[int] = None, non_seasonal_differences: int = 0, non_seasonal_ma: Optional[int] = None, seasonal_ar: int = 0, seasonal_differences: int = 0, seasonal_ma: int = 0, with_intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create an ARIMA model specification. ARIMA models time series by combining: - AR (AutoRegressive): Value depends on past values - I (Integrated): Differencing to make series stationary - MA (Moving Average): Value dep...
dynamic_reg(prior_coef_drift: Optional[str] = None, prior_sigma: Optional[str] = None, trend: bool = False, damped_trend: bool = False, seasonal: bool = False, seasonal_period: Optional[int] = None, prior_level_drift: Optional[str] = None, prior_trend_drift: Optional[str] = None, prior_seasonal_drift: Optional[str] = None, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
    Create a dynamic (time-varying-coefficient) Bayesian regression specification. Args: prior_coef_drift: Prior DSL string (see py_bayes.priors.parse_prior) for the standard deviation of EACH coefficient's per-step Gauss...
adam_reg(error: Optional[str] = None, trend: Optional[str] = None, season: Optional[str] = None, distribution: Optional[str] = None, orders: Optional[Any] = None, engine: str = 'smooth') -> py_parsnip.model_spec.ModelSpec
    Create an ADAM (Augmented Dynamic Adaptive Model) specification. ADAM estimates ETS states, ARIMA structure and exogenous regression coefficients jointly in one state-space model, under a selectable error distribution...
neural_forecast_reg(horizon: int = 12, input_size: Optional[int] = None, max_steps: int = 200, learn_rate: float = 0.001, n_pool_kernel_size: Optional[Sequence[int]] = None, n_freq_downsample: Optional[Sequence[int]] = None, scaler_type: str = 'standard', levels: Optional[Sequence[int]] = None, random_seed: int = 1, engine: str = 'nhits') -> py_parsnip.model_spec.ModelSpec
    Create a neural forecasting specification (Nixtla ''neuralforecast''). This is a **raw-path time series model** (like ''arima_reg'' / ''prophet_reg''): it requires a date column and is fitted through ''fit_raw''/''pre...
prophet_reg(growth: Literal['linear', 'logistic'] = 'linear', changepoint_prior_scale: Optional[float] = None, seasonality_prior_scale: Optional[float] = None, seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', n_changepoints: Optional[int] = None, changepoint_range: Optional[float] = None, seasonality_yearly: Union[Literal['auto'], bool] = 'auto', seasonality_weekly: Union[Literal['auto'], bool] = 'auto', seasonality_daily: Union[Literal['auto'], bool] = 'auto', cap: Optional[float] = None, floor: Optional[float] = None, engine: str = 'prophet') -> py_parsnip.model_spec.ModelSpec
    Create a Prophet regression model specification. Prophet is designed for forecasting time series data with strong seasonal patterns and several seasons of historical data. Args: growth: Trend model ('linear' or 'logis...
neural_prophet_reg(growth: Literal['linear', 'discontinuous', 'off'] = 'linear', n_changepoints: Optional[int] = None, changepoints_range: float = 0.8, trend_reg: Optional[float] = None, yearly_seasonality: Union[Literal['auto'], bool, int] = 'auto', weekly_seasonality: Union[Literal['auto'], bool, int] = 'auto', daily_seasonality: Union[Literal['auto'], bool, int] = 'auto', seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', seasonality_reg: Optional[float] = None, n_lags: int = 0, ar_reg: Optional[float] = None, num_hidden_layers: int = 0, d_hidden: Optional[int] = None, epochs: Optional[int] = None, learning_rate: Optional[float] = None, batch_size: Optional[int] = None, loss_func: Literal['Huber', 'MSE', 'MAE'] = 'Huber', quantiles: Optional[List[float]] = None, device: Literal['auto', 'cpu', 'cuda', 'mps'] = 'auto', random_seed: Optional[int] = None, engine: str = 'neuralprophet') -> py_parsnip.model_spec.ModelSpec
    Create a NeuralProphet regression model specification. NeuralProphet combines Prophet's decomposable model with neural network autoregression (AR-Net) for improved forecasting accuracy. Args: growth: Trend type - 'lin...
exp_smoothing(seasonal_period: Optional[int] = None, error: Optional[Literal['additive', 'multiplicative']] = 'additive', trend: Optional[Literal['additive', 'multiplicative']] = None, season: Optional[Literal['additive', 'multiplicative']] = None, damping: Optional[bool] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create an Exponential Smoothing model specification. Exponential Smoothing models forecast by weighted averaging of past observations with exponentially decaying weights. Different variants handle trend and seasonalit...
seasonal_reg(seasonal_period_1: Optional[int] = None, seasonal_period_2: Optional[int] = None, seasonal_period_3: Optional[int] = None, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a Seasonal Decomposition model specification. Uses STL (Seasonal-Trend decomposition using LOESS) to decompose the time series, then fits a forecasting model to the seasonally adjusted series. The final forecas...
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
tbats_reg(seasonal_period: Optional[List[int]] = None, use_arma_errors: bool = True, use_box_cox: Optional[bool] = None, use_trend: Optional[bool] = None, use_damped_trend: Optional[bool] = None, engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
    Create a TBATS regression model specification. TBATS (Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend and Seasonal components) handles complex seasonal patterns including multiple seasonalities....
theta_reg(seasonal_period: Optional[int] = None, decomposition_type: str = 'multiplicative', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
    Create a Theta method regression model specification. The Theta method decomposes a time series using two theta lines and combines them for forecasting. Parameters ---------- seasonal_period : int, optional Period of...
croston_reg(method: str = 'classic', alpha: Optional[float] = None, engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
    Create a Croston's method regression model specification. Croston's method is designed for intermittent demand forecasting where many time periods have zero demand. Parameters ---------- method : str, default="classic...
stl_reg(seasonal_period: Optional[int] = None, trend_deg: int = 1, seasonal_deg: int = 1, low_pass_deg: int = 1, robust: bool = False, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create an STL decomposition regression model specification. STL (Seasonal and Trend decomposition using Loess) decomposes a time series into trend, seasonal, and remainder components, then fits an ARIMA model to the s...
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
auto_ces(season_length: Optional[int] = None, model: str = 'Z', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
    Create an Auto CES (Complex Exponential Smoothing) model specification. CES uses complex-valued smoothing parameters to capture both level and growth rate dynamics. AutoCES automatically selects the best model specifi...
auto_theta(season_length: Optional[int] = None, decomposition_type: str = 'multiplicative', engine: str = 'statsforecast') -> py_parsnip.model_spec.ModelSpec
    Create an Auto Theta model specification. The Theta method decomposes a time series using the theta coefficient, applies linear regression to modified series, then combines forecasts. AutoTheta automatically selects t...
arima_boost(seasonal_period: Optional[int] = None, non_seasonal_ar: int = 0, non_seasonal_differences: int = 0, non_seasonal_ma: int = 0, seasonal_ar: int = 0, seasonal_differences: int = 0, seasonal_ma: int = 0, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, engine: str = 'hybrid_arima_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create an ARIMA + XGBoost hybrid model specification. This hybrid model combines the strengths of both methods: - ARIMA captures linear temporal patterns and autocorrelation - XGBoost captures non-linear patterns in t...
prophet_boost(growth: Literal['linear', 'logistic'] = 'linear', changepoint_prior_scale: Optional[float] = None, seasonality_prior_scale: Optional[float] = None, seasonality_mode: Literal['additive', 'multiplicative'] = 'additive', n_changepoints: Optional[int] = None, changepoint_range: Optional[float] = None, seasonality_yearly: Union[Literal['auto'], bool] = 'auto', seasonality_weekly: Union[Literal['auto'], bool] = 'auto', seasonality_daily: Union[Literal['auto'], bool] = 'auto', trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, engine: str = 'hybrid_prophet_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create a Prophet + XGBoost hybrid model specification. This hybrid model combines the strengths of both methods: - Prophet captures trend, seasonality, and holiday effects - XGBoost captures non-linear patterns in the...
hybrid_model(model1: Optional[py_parsnip.model_spec.ModelSpec] = None, model2: Optional[py_parsnip.model_spec.ModelSpec] = None, strategy: Literal['residual', 'sequential', 'weighted', 'custom_data'] = 'residual', weight1: float = 0.5, weight2: float = 0.5, split_point: Union[int, float, str, NoneType] = None, blend_predictions: str = 'weighted', engine: str = 'generic_hybrid') -> py_parsnip.model_spec.ModelSpec
    Create a generic hybrid model combining two arbitrary models. This provides flexibility to combine any two models with different strategies for how they interact. Strategies: ----------- 1. **residual** (default): - T...
lm_boost(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_lm_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create a Linear Regression + Gradient Boosting hybrid model specification. This hybrid model combines the strengths of both methods: - Linear regression captures linear relationships - Gradient boosting captures non-l...
stl_boost(season_period: int = 12, trend_deg: int = 1, seasonal_deg: int = 1, robust: Optional[bool] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_stl_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create an STL + XGBoost hybrid model specification. Decomposes the time series using STL, then fits XGBoost on the remainder. Parameters ---------- season_period : int, default=12 Period of the seasonal component (mus...
ets_boost(error: str = 'add', trend: Optional[str] = None, seasonal: Optional[str] = None, seasonal_period: Optional[int] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_ets_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create an ETS + XGBoost hybrid model specification. Fits an ETS model first, then boosts the residuals with XGBoost. Parameters ---------- error : str, default="add" Error type ("add" or "mul"). trend : str or None, d...
gam_boost(select_features: Optional[bool] = None, n_splines: Optional[int] = None, trees: Optional[int] = None, tree_depth: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[float] = None, stop_iter: Optional[int] = None, engine: str = 'hybrid_gam_xgboost') -> py_parsnip.model_spec.ModelSpec
    Create a GAM + XGBoost hybrid model specification. Fits a GAM model first, then boosts the residuals with XGBoost. Fitting requires the optional ''gam'' extra (''pip install "py-tidymodels[gam]"''). Importing this fun...
lm_gam(penalty: Optional[float] = None, mixture: Optional[float] = None, intercept: bool = True, n_splines: int = 10, select_splines: bool = False, engine: str = 'hybrid_lm_gam') -> py_parsnip.model_spec.ModelSpec
    Create an LM + GAM residuals model specification. Fits a two-stage hybrid model: 1. Linear model (OLS/Ridge/Lasso/ElasticNet) on X → y 2. LinearGAM (pygam) on X → (y - linear_pred) Combined prediction: linear_pred + g...
panel_reg(random_effects: Optional[str] = 'intercept', penalty: Optional[float] = None, intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Create a panel regression model specification with random effects. Panel regression (mixed linear effects models) are used for data with grouped/hierarchical structure where observations within groups are correlated....
recursive_reg(base_model: py_parsnip.model_spec.ModelSpec, lags: Union[int, List[int], NoneType] = None, differentiation: Optional[int] = None, steps: Optional[int] = None, series_col: Optional[str] = None, engine: str = 'skforecast') -> py_parsnip.model_spec.ModelSpec
    Create recursive forecasting model specification. Wraps any sklearn-compatible model for multi-step time series forecasting using lagged features and recursive prediction. Args: base_model: Base regression model (rand...
window_reg(window_size: Optional[int] = None, method: Literal['mean', 'median', 'weighted_mean'] = 'mean', weights: Optional[List[float]] = None, min_periods: Optional[int] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
    Create a sliding window forecasting model specification. Uses rolling window aggregates for forecasting. Unlike recursive_reg (which uses lagged features + ML models), window_reg applies simple aggregation functions (...
manual_reg(coefficients: Optional[Dict[str, float]] = None, intercept: Optional[float] = None, engine: str = 'parsnip') -> py_parsnip.model_spec.ModelSpec
    Create a manual regression model with user-specified coefficients. This model type allows you to manually specify coefficients instead of fitting them from data. Useful for: - Comparing with external/pre-existing mode...
rule_fit(max_rules: Optional[int] = None, tree_depth: Optional[int] = None, penalty: Optional[float] = None, tree_generator: Optional[str] = None, engine: str = 'imodels', trees: Optional[int] = None, learn_rate: Optional[float] = None, min_n: Optional[int] = None, loss_reduction: Optional[float] = None, sample_size: Optional[float] = None, mtry: Optional[int] = None) -> py_parsnip.model_spec.ModelSpec
    Create a RuleFit model specification. RuleFit is an interpretable rule-based model that combines: 1. Linear model on original features 2. Rules extracted from decision trees 3. L1 regularization for sparsity Args: max...
cubist_rules(committees: int = 1, neighbors: int = 0, max_rules: Optional[int] = None, engine: str = 'cubist') -> py_parsnip.model_spec.ModelSpec
    Create a Cubist rule-based regression model specification. Args: committees: Number of committee members (1-100). Each committee after the first is fit to outcomes adjusted by the errors of the previous one; predictio...
C5_rules(trees: int = 1, min_n: int = 2, engine: str = 'c5') -> py_parsnip.model_spec.ModelSpec
    Create a C5-style rule-based classification model specification. Args: trees: Number of boosted rule sets (1-100). ''1'' fits a single rule set; larger values run SAMME boosting and combine the rule sets with a weight...
pls(num_comp: Optional[int] = None, predictor_prop: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Partial Least Squares regression model specification. PLS regression finds latent components that maximize covariance between predictors and outcomes, providing dimension reduction while maintaining predictiv...
poisson_bayes(prior_intercept: str = 'normal(0, 10)', prior_coefs: str = 'normal(0, 5)', draws: int = 2000, tune: int = 1000, chains: int = 4, target_accept: float = 0.95, random_seed: Optional[int] = None, progressbar: bool = True, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
    Bayesian Poisson regression for count data. Uses log link: log(λ) = α + βX where λ is the expected count (Poisson rate parameter). Args: prior_intercept: Prior specification for intercept (string DSL) prior_coefs: Pri...
logistic_bayes(prior_intercept: str = 'normal(0, 10)', prior_coefs: str = 'normal(0, 5)', draws: int = 2000, tune: int = 1000, chains: int = 4, target_accept: float = 0.95, random_seed: Optional[int] = None, progressbar: bool = True, engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
    Bayesian logistic regression for binary classification. Uses logit link: logit(p) = α + βX where p is the probability of the positive class. Args: prior_intercept: Prior specification for intercept (string DSL) prior_...
causal_forest(n_estimators: int = 200, max_depth: Optional[int] = None, min_samples_leaf: int = 5, engine: str = 'econml') -> py_parsnip.model_spec.ModelSpec
    Create a causal forest model specification for treatment effect estimation. Uses econml's CausalForestDML (Double Machine Learning) to estimate heterogeneous treatment effects via a causal forest. Note: This model use...
tlearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
    Create a T-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. Th...
slearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
    Create an S-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
xlearner_reg(base_model: Optional[Any] = None, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
    Create an X-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
rlearner_reg(base_model: Optional[Any] = None, n_folds: int = 2, propensity_clip: float = 0.01, engine: str = 'py_causal') -> py_parsnip.model_spec.ModelSpec
    Create an R-Learner model specification for treatment effect estimation. Note: This model uses ''mode="regression"'' (the standard ModelSpec mode) rather than a custom ''"causal"'' mode, mirroring ''causal_forest''. T...
naive_bayes(smoothness: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Naive Bayes classification model specification. Naive Bayes classifiers are probabilistic classifiers based on Bayes' theorem with strong independence assumptions. Parameters ---------- smoothness : float, op...
logistic_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a logistic regression specification. Args: penalty: Regularization amount. ''None'' uses sklearn's default ''C=1''. ''0'' is unpenalized (a very large ''C''). Positive values map to ''C = 1 / penalty''. mixture...
discrim_linear(penalty: Optional[float] = None, regularization_method: Optional[str] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Linear Discriminant Analysis (LDA) model specification. LDA fits a Gaussian density to each class assuming all classes share one covariance matrix, which yields linear decision boundaries. It mirrors R's ''di...
discrim_quad(regularization: Optional[float] = None, engine: str = 'sklearn') -> py_parsnip.model_spec.ModelSpec
    Create a Quadratic Discriminant Analysis (QDA) model specification. QDA fits a Gaussian density to each class with its own covariance matrix, which yields quadratic decision boundaries. It mirrors R's ''discrim::discr...
survival_reg(dist: Optional[str] = None, penalty: Optional[float] = None, engine: str = 'lifelines') -> py_parsnip.model_spec.ModelSpec
    Create a censored (survival) regression model specification. Port of R ''censored::survival_reg()''. The outcome is a ''(time, event)'' pair rather than a single scalar, so this model uses py-parsnip's **raw path** ('...
sarimax_reg(non_seasonal_ar: Optional[int] = None, non_seasonal_differences: Optional[int] = None, non_seasonal_ma: Optional[int] = None, seasonal_ar: Optional[int] = None, seasonal_differences: Optional[int] = None, seasonal_ma: Optional[int] = None, seasonal_period: Optional[int] = None, with_intercept: bool = True, engine: str = 'statsmodels') -> py_parsnip.model_spec.ModelSpec
    Specify a SARIMAX (Seasonal ARIMA with eXogenous variables) model. .. deprecated:: sarimax_reg() is deprecated and will be removed in a future version. Use arima_reg() instead, which supports all SARIMAX parameters. S...
rule_fit_penalty_path(fit)
    Lasso path of a fitted ''engine="xrf"'' rule_fit. Returns a DataFrame ''penalty'' (decreasing; first value is lambda_max, where every coefficient is zero) and ''n_nonzero'' (non-zero linear + rule terms at that penalty).
rule_fit_multi_predict(fit, new_data, penalty=None)
    Predictions at several penalties from one fitted ''engine="xrf"'' rule_fit. Mirrors ''parsnip::multi_predict'': the rules are generated once and only the lasso coefficients change. Returns a long DataFrame with ''pena...
proportional_hazards(penalty: Optional[float] = None, engine: str = 'lifelines') -> py_parsnip.model_spec.ModelSpec
    Cox proportional hazards model. Thin wrapper around :func:'survival_reg' with ''dist="cox"''. Coefficients are log-hazard-ratios. Prediction intervals use ''type="pred_int"''. Parameters ---------- penalty : float, op...
chronos_reg(prediction_length: Optional[int] = None, quantile_levels: Optional[Sequence[float]] = None, model_id: str = 'amazon/chronos-2', revision: Optional[str] = None, device: Optional[str] = None, cache_dir: Optional[str] = None, id_column: Optional[str] = None, allow_download: bool = False, engine: str = 'brulee_chronos') -> py_parsnip.model_spec.ModelSpec
    Create a Chronos-2 forecasting specification. This is a raw-path time series model (like ''arima_reg''). ''fit'' requires a datetime column or a ''DatetimeIndex''; that column orders each series and is not a covariate...
```

<!-- api-factory-signatures:end -->
