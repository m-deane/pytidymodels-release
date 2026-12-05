# Supervised Feature Selection

**See also:** textbook Chapters 69 to 76 list and run every feature selection step.

py-tidymodels provides a comprehensive suite of supervised feature selection methods that use the relationship between predictors and an outcome variable to identify the most important features. This guide covers all available supervised selection steps.

## Overview

Supervised feature selection methods evaluate features based on their relationship with the outcome variable. These methods fall into several categories:

* **Statistical tests**: VIF, p-value (with BY-FDR correction), ANOVA
* **Model-based importance**: SHAP, purged-background SHAP, SAGE, permutation, block permutation, RF importance, VIP
* **Wrapper methods**: Boruta, RFE, stepwise, LOFO (with embargo + feature groups)
* **Regularization-based**: Lasso, Ridge, Elastic Net, knockoff (FDR-controlled)
* **Robustness methods**: Stability selection, probe features, block permutation stability index
* **Correlated-feature methods**: HSIC Lasso, grouped selection, auto-clustered block permutation
* **Constraint-based**: Domain constraints (must-keep, forbidden, monotonicity)
* **Ensemble**: Combine multiple methods for robust selection

All supervised selection steps follow the prep/bake pattern: `prep()` learns which features to keep from training data, and `bake()` applies the selection to any dataset.

## VIF-Based Selection (step_vif)

Remove features with high Variance Inflation Factor (VIF) to address multicollinearity. Features with VIF > threshold are iteratively removed.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_vif(threshold=10.0, outcome="y")
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_vif(threshold=5.0, outcome="y")
print(rec.steps[-1].threshold)
```

**Key Parameters:**

* `threshold` (float, default=10.0): VIF threshold. Features with VIF > threshold are removed. VIF < 5 is stringent, VIF < 10 is moderate.
* `columns` (optional): Which columns to check. If None, uses all numeric columns.
* `outcome` (str, optional): Outcome variable name (excluded from VIF calculation).

**How it works:** VIF for feature i is `1 / (1 - R_i^2)` where `R_i^2` is from regressing feature i on all other features. VIF = 1 means no correlation, VIF = 10 means `R^2 = 0.9`.

## P-Value Based Selection (step_pvalue)

Select features with statistically significant coefficients from a linear or logistic regression model, with FDR correction for multiple comparisons.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_pvalue(outcome="y", threshold=0.05)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_pvalue(outcome="y", threshold=0.05, fdr_method=None)
print(rec.steps[-1].fdr_method)
rec = recipe().step_pvalue(outcome="species", model_type="logistic", threshold=0.01)
print(rec.steps[-1].model_type)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `threshold` (float, default=0.05): P-value threshold. Features with adjusted p-value < threshold are selected.
* `model_type` (str, default='auto'): Model type -- `'auto'`, `'linear'`, or `'logistic'`. Auto-detects from outcome.
* `fdr_method` (str or None, default=`'by'`): FDR correction method applied to raw p-values.

  * `'by'` (**default**): Benjamini-Yekutieli — valid under **arbitrary** test-statistic dependence. Recommended for time series and datasets with correlated predictors.
  * `'bh'`: Benjamini-Hochberg — less conservative, valid only under independence or positive dependence. Deprecated; emits `DeprecationWarning`.
  * `None`: No correction — `threshold` applied directly to raw p-values.

* `columns` (optional): Which columns to test. If None, uses all numeric columns.

!!! note

    The default changed from `fdr_method=None` (no correction) to `fdr_method='by'` (BY-FDR). If you rely on raw p-value thresholds, pass `fdr_method=None` explicitly. BY-FDR is the safer default because OLS/Logit p-values for correlated predictors are positively dependent — BH's independence assumption is violated.
## SHAP-Based Selection (step_select_shap)

Select features using SHAP (SHapley Additive exPlanations) values. Uses cross-validated SHAP importance with time series awareness by default.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=20, random_state=42)
rec = recipe().step_select_shap(outcome="y", model=model, top_n=3)
try:
    print(rec.prep(train_data).bake(train_data).shape)
except ImportError as exc:
    print(exc)
rec = recipe().step_select_shap(
    outcome="y", model=model, top_p=0.2, cv_folds=2, cv_type="kfold"
)
print(rec.steps[-1].top_p)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `model`: sklearn-compatible model with `fit()` and `predict()` methods.
* `top_n` (int, optional): Keep top N features by SHAP value.
* `top_p` (float, optional): Keep top proportion of features.
* `threshold` (float, optional): Minimum SHAP value to keep.
* `cv_folds` (int, default=5): Number of cross-validation folds.
* `cv_type` (str, default='timeseries'): CV type -- `'timeseries'`, `'blocked'`, or `'kfold'`.
* `cv_gap` (int, default=0): Gap between train/test for blocked CV.
* `shap_samples` (int, optional): Number of samples for KernelExplainer (speeds up non-tree models).

!!! note

    SHAP selection uses time series CV by default (`cv_type='timeseries'`) to prevent temporal data leakage. Only use `'kfold'` for non-time-series data.
## Permutation Importance (step_select_permutation)

Select features using permutation importance -- measures the decrease in model performance when feature values are randomly shuffled. Model-agnostic.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from sklearn.ensemble import GradientBoostingRegressor

model = GradientBoostingRegressor(n_estimators=20, random_state=42)
rec = recipe().step_select_permutation(
    outcome="y",
    model=model,
    top_n=3,
    n_repeats=2,
    cv_folds=2,
    cv_type="kfold",
    n_jobs=1,
)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_permutation(
    outcome="y",
    model=model,
    top_n=3,
    scoring="neg_mean_squared_error",
    cv_type="kfold",
    cv_folds=2,
)
print(rec.steps[-1].scoring)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `model`: sklearn-compatible model with `fit()` and `predict()` methods.
* `top_n` (int, optional): Keep top N features by importance.
* `top_p` (float, optional): Keep top proportion of features.
* `threshold` (float, optional): Minimum importance to keep.
* `n_repeats` (int, default=10): Number of times to permute each feature per fold.
* `scoring` (str or callable, optional): Scoring metric (e.g., `'r2'`, `'neg_mean_squared_error'`).
* `cv_folds` (int, default=5): Number of CV folds.
* `cv_type` (str, default='timeseries'): CV type -- `'timeseries'`, `'blocked'`, or `'kfold'`.
* `n_jobs` (int, optional): Number of parallel jobs.

## Boruta (step_boruta)

All-relevant feature selection using the Boruta algorithm. Identifies features that are statistically more important than random shadow features.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_boruta(outcome="y", max_iter=5, random_state=42)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_boruta(outcome="y", max_iter=8, alpha=0.01, perc=95)
print(rec.steps[-1].alpha)
```

**Key Parameters:**

* `outcome` (str): Name of outcome column (required).
* `max_iter` (int, default=100): Maximum number of iterations.
* `random_state` (int, optional): Random seed for reproducibility.
* `perc` (int, default=100): Percentile of shadow feature importance to compare against.
* `alpha` (float, default=0.05): P-value threshold for feature importance test.

!!! note

    If the `boruta` package is installed (`pip install boruta`), it uses BorutaPy for the full algorithm. Otherwise, falls back to a Random Forest importance-based approximation.
## RFE -- Recursive Feature Elimination (step_rfe)

Recursively removes features and builds models to find the optimal subset. Uses model coefficients or feature importances to rank features.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from sklearn.ensemble import RandomForestRegressor

rec = recipe().step_rfe(outcome="y", n_features=3, step=1)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_rfe(
    outcome="y",
    n_features=3,
    estimator=RandomForestRegressor(n_estimators=10, random_state=42),
)
print(rec.steps[-1].n_features)
```

**Key Parameters:**

* `outcome` (str): Name of outcome column (required).
* `n_features` (int, optional): Number of features to select. Default selects half.
* `step` (int, default=1): Number of features to remove at each iteration.
* `estimator` (optional): sklearn estimator. If None, auto-selects LinearRegression or LogisticRegression.

## VIP -- Variable Importance in Projection (step_vip)

Select features based on Variable Importance in Projection scores from a PLS (Partial Least Squares) model. Features with VIP > threshold are kept.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_vip(outcome="y", threshold=0.5, num_comp=2)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_vip(outcome="y", threshold=1.2, num_comp=2)
print(rec.steps[-1].threshold)
```

**Key Parameters:**

* `outcome` (str): Name of outcome column (required).
* `threshold` (float, default=1.0): VIP threshold. Variables with VIP > threshold are kept.
* `num_comp` (int, default=2): Number of PLS components to use.

## ANOVA Filter (step_filter_anova)

Filter features using ANOVA F-test. Tests whether feature-outcome relationships are statistically significant.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_filter_anova(outcome="y", top_n=3)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_filter_anova(outcome="y", top_p=0.5, use_pvalue=True)
print(rec.steps[-1].top_p)
rec = recipe().step_filter_anova(outcome="y", threshold=1.3, use_pvalue=True)
print(rec.steps[-1].threshold)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `top_n` (int, optional): Keep top N features by score.
* `top_p` (float, optional): Keep top proportion (e.g., 0.2 for top 20%).
* `threshold` (float, optional): Minimum score to keep.
* `use_pvalue` (bool, default=True): Use `-log10(p-value)` as score. If False, uses F-statistic.

!!! note

    Exactly one of `threshold`, `top_n`, or `top_p` must be specified.
## RF Importance Filter (step_filter_rf_importance)

Filter features using Random Forest feature importance. Handles non-linear relationships and feature interactions.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_filter_rf_importance(outcome="y", top_n=3, trees=20)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_filter_rf_importance(
    outcome="y", top_p=0.5, trees=20, min_n=5, random_state=42
)
print(rec.steps[-1].trees)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `top_n` (int, optional): Keep top N features.
* `top_p` (float, optional): Keep top proportion.
* `threshold` (float, optional): Minimum importance score.
* `trees` (int, default=100): Number of trees in random forest.
* `mtry` (int, optional): Features to sample per split. Default: `sqrt(n_features)`.
* `min_n` (int, default=2): Minimum samples per leaf.
* `random_state` (int, optional): Random seed.

## Mutual Information Filter (step_filter_mutual_info)

Filter features using mutual information (information gain). Captures non-linear dependencies between features and outcome.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_filter_mutual_info(outcome="y", top_n=3, random_state=0)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_filter_mutual_info(
    outcome="y", top_n=3, n_neighbors=3, random_state=42
)
print(rec.steps[-1].n_neighbors)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `top_n` (int, optional): Keep top N features.
* `top_p` (float, optional): Keep top proportion.
* `threshold` (float, optional): Minimum MI score.
* `n_neighbors` (int, default=3): Number of neighbors for MI estimation.
* `random_state` (int, optional): Random seed.

## Regularization-Based Selection

### Lasso Selection (step_select_lasso)

Use L1 regularization to select features. Lasso shrinks coefficients to exactly zero, performing automatic feature selection.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_lasso(outcome="y", alpha=0.5, cv=3, top_n=3)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_lasso(outcome="y", alpha=0.5, top_n=3)
print(rec.steps[-1].alpha)
```

**Key Parameters:**

* `outcome` (str): Outcome variable name.
* `alpha` (float, default=1.0): Regularization strength. Larger = more regularization.
* `threshold` (float, optional): Keep features with `|coefficient| >= threshold`.
* `top_n` (int, optional): Keep top N features by `|coefficient|`.
* `max_iter` (int, default=1000): Maximum solver iterations.

### Ridge Selection (step_select_ridge)

Use L2 regularization to rank features. Ridge does not zero out coefficients but provides stable importance estimates.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_ridge(outcome="y", alpha=1.0, top_n=3)
print(rec.prep(train_data).bake(train_data).shape)
```

**Key Parameters:**

* `outcome` (str): Outcome variable name.
* `alpha` (float, default=1.0): Regularization strength.
* `threshold` (float, optional): Keep features with `|coefficient| >= threshold`.
* `top_n` (int, optional): Keep top N features by `|coefficient|`.

### Elastic Net Selection (step_select_elastic_net)

Combines L1 and L2 regularization. Can zero out coefficients (like Lasso) while maintaining stability (like Ridge).

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_elastic_net(outcome="y", alpha=1.0, l1_ratio=0.5, top_n=3)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_elastic_net(outcome="y", alpha=0.5, l1_ratio=0.7, top_n=3)
print(rec.steps[-1].l1_ratio)
```

**Key Parameters:**

* `outcome` (str): Outcome variable name.
* `alpha` (float, default=1.0): Overall regularization strength.
* `l1_ratio` (float, default=0.5): L1 vs L2 balance. 1.0 = pure Lasso, 0.0 = pure Ridge.
* `threshold` (float, optional): Keep features with `|coefficient| >= threshold`.
* `top_n` (int, optional): Keep top N features by `|coefficient|`.
* `max_iter` (int, default=1000): Maximum solver iterations.

## Stability Selection (step_select_stability)

Performs feature selection on multiple bootstrap samples and selects features that appear frequently across samples. Provides more robust selection than single-sample methods.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_stability(
    outcome="y", threshold=0.5, n_bootstrap=4, sample_fraction=0.6, random_state=0
)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_stability(
    outcome="y", threshold=0.7, n_bootstrap=4, cv_type="timeseries", random_state=42
)
print(rec.steps[-1].cv_type)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `threshold` (float, default=0.8): Selection frequency threshold (0-1). Features selected in at least this fraction of samples are kept.
* `n_bootstrap` (int, default=100): Number of bootstrap samples.
* `sample_fraction` (float, default=0.5): Fraction of data per bootstrap sample.
* `estimator` (optional): sklearn estimator with `feature_importances_` or `coef_`. Default: RandomForest.
* `cv_type` (str, default='timeseries'): Bootstrap type -- `'timeseries'` (block bootstrap), `'blocked'`, or `'kfold'`.
* `block_size` (int, optional): Block size for block bootstrap. Default: `n_samples^(1/3)`.

## LOFO -- Leave-One-Feature-Out (step_select_lofo)

Measures each feature's importance by comparing model performance with and without that feature. Captures interactions and dependencies between features. Supports embargo (gap rows at fold boundaries) to prevent autocorrelation leakage, and feature groups for evaluating correlated feature clusters jointly.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_lofo(outcome="y", top_n=3, cv_folds=2, cv_type="kfold")
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_lofo(
    outcome="y", top_n=3, cv_type="timeseries", embargo=1, cv_folds=2
)
print(rec.steps[-1].embargo)
rec = recipe().step_select_lofo(
    outcome="y",
    top_n=2,
    feature_groups={
        "price_cluster": ["price", "discount", "margin"],
        "weather": ["temp", "rain"],
    },
    embargo=1,
)
print(sorted(rec.steps[-1].feature_groups))
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `top_n` (int, optional): Keep top N features.
* `top_p` (float, optional): Keep top proportion.
* `threshold` (float, optional): Minimum importance to keep.
* `estimator` (optional): sklearn estimator. Default: RandomForest.
* `cv_folds` (int, default=5): Number of CV folds.
* `cv_type` (str, default='timeseries'): CV type -- `'timeseries'`, `'blocked'`, or `'kfold'`.
* `cv_gap` (int, default=0): Gap for blocked CV.
* `embargo` (int, default=0): Number of rows to drop at each train/test fold boundary to prevent autocorrelation leakage. Set to the autocorrelation horizon of your data (e.g., 5 for weekly seasonality in daily data).
* `feature_groups` (dict or None): Group correlated features for joint LOFO evaluation. Format: `{'group_name': ['col_a', 'col_b']}`. Ungrouped features are evaluated per-feature. Group importance is split equally among members.

!!! note

    **When to use embargo**: Without an embargo, observations at the fold boundary are temporally adjacent, leaking autocorrelation signal across the train/test split. This inflates LOFO importance for features correlated with the target's past values. `embargo=k` removes k rows at each boundary.

    **When to use feature_groups**: Correlated predictors can "mask" each other under LOFO — removing one feature from a cluster leaves the others intact, making each individual feature appear unimportant. Evaluating the cluster jointly reveals its true importance.
## Stepwise Selection (step_select_stepwise)

Forward, backward, or bidirectional stepwise selection based on AIC/BIC information criteria.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_stepwise(outcome="y", direction="both", criterion="aic")
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_stepwise(
    outcome="y", direction="forward", criterion="bic", max_steps=4
)
print(rec.steps[-1].criterion)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `direction` (str, default='both'): Selection direction -- `'forward'`, `'backward'`, or `'both'`.
* `criterion` (str, default='aic'): Information criterion -- `'aic'` or `'bic'`.
* `max_steps` (int, optional): Maximum number of steps. If None, continues until no improvement.
* `model_type` (str, default='auto'): Model type -- `'auto'`, `'linear'`, or `'logistic'`.

## Probe Feature Selection (step_select_probe)

Creates random probe features and keeps only real features that are more important than probes. Ensures selected features are genuinely predictive.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_probe(outcome="y", n_probes=4, random_state=42)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_probe(outcome="y", n_probes=6, threshold_percentile=95)
print(rec.steps[-1].n_probes)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `n_probes` (int, default=10): Number of random probe features to create.
* `estimator` (optional): sklearn estimator with `feature_importances_` or `coef_`. Default: RandomForest.
* `threshold_percentile` (float, default=100): Percentile of probe importances to use as threshold (0-100). 100 = max probe, 95 = 95th percentile.
* `random_state` (int, optional): Random seed.

## Monotonic Selection (step_select_monotonic)

Select features with monotonic (consistently increasing or decreasing) relationships with the outcome. Preferred for interpretable models and stakeholder communication.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_monotonic(outcome="y", threshold=0.2)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_monotonic(outcome="sales", top_n=3, direction="positive")
print(rec.steps[-1].direction)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `threshold` (float, default=0.5): Minimum absolute Spearman correlation.
* `direction` (str, default='any'): Required direction -- `'any'`, `'positive'`, or `'negative'`.
* `top_n` (int, optional): Keep top N features by monotonicity strength (overrides threshold).
* `test_significance` (bool, default=True): Also test for statistical significance.
* `alpha` (float, default=0.05): Significance level for correlation test.

## Ensemble Feature Selection (step_select_ensemble)

Combine multiple selection methods via voting, rank aggregation, or intersection for more robust feature selection.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_ensemble(
    outcome="y",
    methods=["lasso", "correlation", "anova"],
    aggregation="voting",
    min_votes=1,
    top_n=3,
    random_state=0,
)
print(rec.prep(train_data).bake(train_data).shape)
rec = recipe().step_select_ensemble(
    outcome="y",
    methods=["lasso", "anova"],
    aggregation="borda",
    top_n=3,
)
print(rec.steps[-1].aggregation)
rec = recipe().step_select_ensemble(
    outcome="y",
    methods=["lasso", "ridge", "elastic_net"],
    aggregation="intersection",
)
print(rec.steps[-1].aggregation)
```

**Key Parameters:**

* `outcome` (str): Name of outcome variable.
* `methods` (List[str], default=['lasso', 'rf_importance', 'mutual_info']): Methods to combine. Options: `'lasso'`, `'ridge'`, `'elastic_net'`, `'rf_importance'`, `'mutual_info'`, `'correlation'`, `'anova'`, `'variance'`.
* `aggregation` (str, default='voting'): Aggregation strategy -- `'voting'`, `'rank_sum'`, `'borda'`, `'intersection'`, `'union'`.
* `min_votes` (int, optional): For `'voting'` aggregation, minimum methods that must select a feature. Default: majority.
* `top_n` (int, optional): Keep top N features after aggregation.
* `features_per_method` (int or float, optional): Features per method. Float in (0,1) treated as proportion.
* `random_state` (int, optional): Random seed.

## Consensus Boruta (step_select_consensus_boruta)

Multi-run Boruta with bootstrap aggregation for more stable all-relevant feature selection.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_consensus_boruta(
    outcome="y", n_runs=2, max_iter=3, consensus_threshold=0.5, random_state=42, n_jobs=1
)
print(rec.prep(train_data).bake(train_data).shape)
```

## Meta-Aggregator (step_select_aggregator)

Meta-step that aggregates already-prepared selection steps. Pass those objects as `steps`. The argument is not a list of method names.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from py_recipes.steps.advanced_selection import StepPvalue
from py_recipes.steps.feature_selection import StepSelectCorr

s1 = StepSelectCorr(outcome="y", threshold=0.1, method="outcome").prep(train_data)
s2 = StepPvalue(outcome="y", threshold=0.5, fdr_method=None).prep(train_data)
rec = recipe().step_select_aggregator(
    outcome="y", steps=[s1, s2], aggregation="voting", min_votes=1, top_n=3
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

## Two-Stage Screening (step_select_screening)

Fast screening followed by refined selection. Useful for high-dimensional datasets where running expensive methods on all features is impractical.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_screening(
    outcome="y",
    screening_method="correlation",
    screening_top_n=4,
    refined_method="lasso",
    refined_top_n=2,
    random_state=0,
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

## Regime-Aware Selection (step_select_regime_aware)

Feature selection that accounts for different data regimes (e.g., bull/bear markets). Selects features that are important across regimes or within specific regimes.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe().step_select_regime_aware(
    outcome="y",
    n_regimes=2,
    regime_method="volatility",
    selection_method="correlation",
    top_n_per_regime=2,
    min_regime_samples=10,
    random_state=0,
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

## Autocorrelation Filter (step_select_autocorr_filter)

Removes features whose autocorrelation structure conflicts with the target's autocorrelation. Keeps features where the autocorrelation profile (ACF at specified lags) is correlated with the target's ACF.

**File**: `py_recipes/steps/autocorr_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("sales ~ .", train_data).step_select_autocorr_filter(
    outcome="sales", threshold=0.1, max_lag_ccf=3
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `threshold` (float, default=0.1): Minimum cross-correlation used to keep a feature.
* `max_lag_ccf` (int, default=5): Longest lag included in the cross-correlation.
* `p` (int, optional): AR order. When omitted, the step chooses one.

**When to use**: Time series data where you want predictors that share the same temporal dependence structure as the outcome. Helps remove features with unrelated temporal dynamics.

## Time Series Stability Selection (step_select_ts_stability)

Wraps any other base selection step and requires features to be selected consistently across multiple TimeSeriesSplit folds. A feature must be chosen in at least `frequency_threshold` fraction of folds to survive. Automatically tightens the threshold for early (data-scarce) folds when used inside `fit_resamples` or `tune_grid`.

**File**: `py_recipes/steps/ts_stability_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from py_recipes.steps.feature_selection import StepSelectCorr

rec = recipe("sales ~ .", train_data).step_select_ts_stability(
    outcome="sales",
    base_step=StepSelectCorr(outcome="sales", threshold=0.1, method="outcome"),
    cv_folds=3,
    initial=16,
    assess=4,
    frequency_threshold=0.5,
)
prepared = rec.prep(train_data)
print(prepared.steps[-1].selection_frequencies)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `base_step`: A selection step instance, prepared or not. `StepSelectCorr` is a fast base.
* `frequency_threshold` (float, default=0.6): Fraction of folds in which a feature must be selected.
* `cv_folds` (int, default=5): Number of time-series folds.
* `initial`, `assess`, `skip`: Window sizes for those folds. On a short series, pass row counts the series can cover.

**Attributes after prep():**

* `selection_frequencies`: dict mapping feature name to fraction of folds it was selected.
* `_effective_threshold`: threshold used (may be tighter than `frequency_threshold` for early folds via FoldContext).

**FoldContext integration**: When used with `fit_resamples`/`tune_grid`, the threshold is automatically tightened for early folds (less training data) by up to +0.15. This prevents selecting unstable features when history is short.

## Fold-Aware Importance (step_select_fold_aware_importance)

Random forest feature importance selection with two guard modes to prevent leakage in time series: `'inner_cv'` (default — TimeSeriesSplit inner loop) and `'holdout'` (fixed fraction, vintage-aligned when FoldContext is available).

**File**: `py_recipes/steps/fold_aware_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_fold_aware_importance(
    outcome="y",
    method="f_regression",
    n_features_to_select=3,
    guard="inner_cv",
    n_splits=3,
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `method` (str, default='permutation'): `'permutation'` or `'f_regression'`. `f_regression` is the fast univariate screen.
* `n_features_to_select` (int, optional): Keep this many features. There is no `top_n` argument.
* `threshold` (float, default=0.0): Importance cutoff used when `n_features_to_select` is omitted.
* `guard` (str, default='inner_cv'): `'inner_cv'` or `'holdout'`.
* `n_splits` (int, default=3): Inner splits when `guard='inner_cv'`.
* `holdout_frac` (float, default=0.2): Holdout fraction when `guard='holdout'`.

**Attributes after prep():**

* `_importances`: dict of feature to importance score.
* `_selected_features`: list of selected feature names.

**FoldContext integration**: When `as_of_date` is available (vintage backtest), the holdout boundary aligns to the vintage date instead of a fixed fraction — preventing look-ahead leakage where future vintages contaminate importance estimates.

## Block Permutation Importance (step_select_block_permutation)

Block permutation importance for time series — preserves autocorrelation structure during permutation by shuffling contiguous blocks of rows rather than individual rows. Supports grouped permutation (for correlated feature clusters), FDR-controlled selection via BY-FDR, and stability assessment across CV folds.

**File**: `py_recipes/steps/block_permutation.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_block_permutation(
    outcome="y",
    n_features_to_select=3,
    block_size=4,
    n_repeats=2,
    fdr_method=None,
    random_state=0,
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
rec = recipe("y ~ .", train_data).step_select_block_permutation(
    outcome="y", fdr_method="by", alpha=0.10, block_size=4, n_repeats=2
)
print(rec.steps[-1].fdr_method)
rec = recipe("y ~ .", train_data).step_select_block_permutation(
    outcome="y",
    feature_groups={"price_cluster": ["price", "discount"], "weather": ["temp", "rain"]},
    n_features_to_select=2,
    block_size=4,
    n_repeats=2,
    fdr_method=None,
)
print(rec.steps[-1].feature_groups)
```

**Key Parameters:**

* `outcome` (str, **required**): Name of outcome variable — extracted internally from the full DataFrame passed to `prep()`.
* `n_features_to_select` (int, optional): Keep exactly this many features (or feature groups).
* `top_p` (float, optional): Keep top fraction of features.
* `threshold` (float, optional): Importance threshold; fallback always keeps at least 1 feature.
* `block_size` (int or `'auto'`, default=20): Size of contiguous blocks shuffled during permutation. `'auto'` estimates optimal size via the `arch` package.
* `n_repeats` (int, default=5): Number of permutation repeats per feature or group.
* `fdr_method` (str or None, default=`'by'`): FDR correction applied to block-PIMP permutation p-values.

  * `'by'` (**default**): Benjamini-Yekutieli — recommended for correlated/dependent features.
  * `'bh'`: Benjamini-Hochberg.
  * `None`: No FDR — apply `threshold` directly to raw importance scores.

* `alpha` (float, default=0.10): FDR significance level (0, 1]. Used when `fdr_method` is not None.
* `feature_groups` (dict, `'auto'`, or None):

  * `dict`: `{'group_name': ['col_a', 'col_b']}` — permute and score group columns jointly.
  * `'auto'`: Auto-detect clusters via Spearman rank correlation + agglomerative clustering (|ρ| ≥ 0.7 within cluster). Requires `scipy`.
  * `None` (default): Per-feature permutation (backward-compatible singleton groups).

* `cv_splitter` (sklearn CV splitter, optional): If provided, computes per-fold importances for stability analysis.
* `random_state` (int, optional): Random seed.

**Attributes after prep():**

* `_importances`: dict of feature/group to mean importance score.
* `_effective_block_size`: block size actually used (may differ from `block_size` when FoldContext scales it).
* `_resolved_groups`: final group → column mapping (populated for `'auto'` and explicit groups).
* `_pvalues`: dict of BY/BH-adjusted p-values per group (None when `fdr_method=None`).
* `_selected_features`: list of retained feature column names.
* `stability_`: dict `{'phi_hat', 'ci_lo', 'ci_hi', 'passes_gate'}` when `cv_splitter` provided.
* `fold_importances_`: DataFrame of shape `(n_groups, n_folds)` when `cv_splitter` provided.

!!! note

    **Grouped permutation** prevents masking: permuting a single feature from a correlated cluster leaves the cluster's signal intact (other members compensate). Permuting the whole cluster jointly reveals its true importance.

    **BY-FDR default**: Block-PIMP p-values for correlated features are positively dependent. BY (Benjamini-Yekutieli) controls the false discovery rate under arbitrary dependence — safer than BH for typical predictor correlation structures.
**FoldContext integration**: When `train_indices` is available from the fold context, `block_size` is scaled proportionally to the fold's training length — preventing over-permutation when early vintage folds have shorter series.

## Purged Background SHAP (step_select_purged_background_shap)

Computes SHAP feature importance using a time-purged background dataset to prevent look-ahead contamination. Supports TreeExplainer (fast, tree models) and PartitionExplainer (Owen values, any model).

!!! note

    Requires the `shap` package: `pip install shap`
**File**: `py_recipes/steps/purged_background_shap.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_purged_background_shap(
    outcome="y",
    n_background=16,
    embargo_rows=1,
    n_features_to_select=3,
    feature_perturbation="interventional",
    random_state=0,
)
try:
    print(rec.prep(train_data).bake(train_data).columns.tolist())
except ImportError as exc:
    print(exc)
rec = recipe("y ~ .", train_data).step_select_purged_background_shap(
    outcome="y", n_background=16, embargo_rows=1, n_features_to_select=3
)
print(rec.steps[-1].embargo_rows)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `n_background` (int, default=256): Background rows drawn from the purged set.
* `embargo_rows` (int, default=0): Rows dropped at the train/background boundary.
* `n_features_to_select` (int, optional): Keep this many features. There is no `top_n` argument.
* `feature_perturbation` (str, default='interventional'): `'interventional'` or `'tree_path_dependent'`.
* `estimator` (optional): sklearn estimator. The default is a random forest.
* `random_state` (int, optional): Random seed.

**Attributes after prep():**

* `_importances`: dict of feature to mean |SHAP|.
* `_shap_values`: raw SHAP value matrix (shape: n_test × n_features).
* `_selected_features`: list of retained feature names.

!!! note

    **Purged background**: Standard SHAP uses background samples from the full training set, including observations adjacent to the test window. For time series, this leaks temporal signal. `embargo_rows` drops that many rows at the train/background boundary.

    **Why ban `feature_perturbation='auto'`**: SHAP's `'auto'` silently falls back to `'tree_path_dependent'` for some tree structures, changing the SHAP semantics without warning. Use explicit `'interventional'` or `'tree_path_dependent'`.
## SAGE Selection (step_select_sage)

SAGE (Shapley Additive Global importancE) feature selection using a model-agnostic marginal imputer. Unlike TreeSHAP, SAGE correctly handles correlated features by sampling from marginal (not conditional) distributions — avoiding spurious importance inflation for correlated predictors.

!!! note

    Requires the `sage-importance` package: `pip install sage-importance`
**File**: `py_recipes/steps/sage_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from sklearn.ensemble import GradientBoostingRegressor

rec = recipe("y ~ .", train_data).step_select_sage(
    outcome="y",
    estimator=GradientBoostingRegressor(n_estimators=10, random_state=42),
    top_n=3,
    n_background=16,
    n_permutations=4,
    random_state=42,
)
try:
    print(rec.prep(train_data).bake(train_data).columns.tolist())
except ImportError as exc:
    print(exc)

rec = recipe("y ~ .", train_data).step_select_sage(
    outcome="y",
    estimator=GradientBoostingRegressor(n_estimators=10),
    top_n=3,
    embargo_rows=1,
    n_permutations=4,
    random_state=42,
)
print(rec.steps[-1].embargo_rows)
```

**Key Parameters:**

* `outcome` (str, **required**): Name of outcome variable.
* `estimator`: sklearn estimator. Required. Prep raises `ValueError` when it is omitted. SAGE calls `estimator.predict()`.
* `loss` (str, default=`'mse'`): Loss function — `'mse'` (regression) or `'cross_entropy'` (classification).
* `n_background` (int, default=256): Background dataset size for `MarginalImputer`.
* `n_permutations` (int, default=512): Permutations for estimating SAGE values.
* `top_n` (int, optional): Keep top N features by SAGE value.
* `threshold` (float, default=0.0): Minimum SAGE value to retain a feature.
* `embargo_rows` (int, default=0): Rows removed at train/background boundary to prevent temporal leakage.
* `feature_groups` (dict or None): Group features for joint SAGE evaluation. Format: `{'group_name': ['col_a', 'col_b']}`. Group SAGE value split equally among members.
* `random_state` (int, optional): Random seed.

**Attributes after prep():**

* `_importances`: dict of feature to SAGE value.
* `_selected_features`: list of retained feature names.

!!! note

    **SAGE vs SHAP**: TreeSHAP computes conditional expectations over observed data, which inflates importance for features correlated with genuinely important ones. SAGE uses a model-agnostic marginal imputer — features are masked by sampling from their marginal (unconditional) distribution, correctly attributing importance to the feature that actually drives predictions.
## HSIC Lasso Selection (step_select_hsic_lasso)

Nonlinear feature selection using Hilbert-Schmidt Independence Criterion (HSIC) Lasso. Selects features that have the strongest nonlinear dependence with the target while being mutually independent. Particularly effective for detecting nonlinear relationships that correlation-based methods miss.

!!! note

    Requires the `[hsic]` extra: `pip install -e ".[hsic]"`
**File**: `py_recipes/steps/hsic_lasso_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_hsic_lasso(
    outcome="y", n_features=3, B=5, M=1, kernel="Gaussian"
)
try:
    print(rec.prep(train_data).bake(train_data).columns.tolist())
except ImportError as exc:
    print(exc)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `n_features` (int, default=10): Number of features to select.
* `B` (int, default=20): Block size for the HSIC estimator.
* `M` (int, default=3): Number of permutations for block HSIC.
* `kernel` (str, default='Gaussian'): Kernel name. The argument is `kernel`, not `kernel_type`.

**Attributes after prep():**

* `_hsic_scores`: dict of feature to HSIC importance score.

**When to use**: When you suspect nonlinear relationships between predictors and the outcome, or when standard linear methods like LASSO miss important features.

## Domain Constraints (step_select_domain_constraints)

Enforces domain knowledge constraints on feature selection. Guarantees certain features are always kept (`must_keep`), certain features are always removed (`forbidden`), and optionally validates monotonicity constraints. Can be combined with any other selection step.

!!! note

    `y` is optional — this step is intentionally **not** in
    `_SUPERVISED_STEP_TYPE_NAMES` (`py_workflows/supervised_steps.py`)
    and works in unsupervised recipes.
**File**: `py_recipes/steps/domain_constraints.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = (
    recipe("sales ~ .", train_data)
    .step_select_fold_aware_importance(
        outcome="sales", method="f_regression", n_features_to_select=4, n_splits=3
    )
    .step_select_domain_constraints(
        must_keep=["price", "promo"],
        forbidden=["rain"],
        monotonic_decreasing=["price"],
        monotonic_increasing=["quality"],
        on_violation="warn",
    )
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

**Key Parameters:**

* `must_keep` (List[str], optional): Features always retained.
* `forbidden` (List[str], optional): Features always removed.
* `monotonic_increasing` (List[str], optional): Columns that must rise with the outcome.
* `monotonic_decreasing` (List[str], optional): Columns that must fall as the outcome rises.
* `on_violation` (str, default='remove'): `'remove'`, `'warn'`, or `'error'`.

## Model-Type-Aware Selection (step_select_for_model)

Model-type-aware feature selection that routes to an appropriate selection strategy based on the model family. Avoids applying a selection method that conflicts with the downstream model's assumptions.

**Routing logic:**

The router matches a concrete model name such as `linear_reg`, `rand_forest`, `arima_reg`, or `mlp`. A family label such as `linear` or `tree` is not a known model type and is passed through with a warning.

**File**: `py_recipes/steps/model_coupling.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_for_model(
    outcome="y", model_type="linear_reg", vif_threshold=5.0, top_n=4
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
rec = recipe("y ~ .", train_data).step_select_for_model(
    outcome="y", model_type="rand_forest", top_n=3
)
print(rec.steps[-1].model_type)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `model_type` (str): A model name the router knows, for example `linear_reg` or `rand_forest`.
* `top_n` (int, default=20): Keep this many features.
* `vif_threshold` (float, default=5.0): VIF cutoff used on the linear route.
* `adf_p_threshold` (float, default=0.05): ADF cutoff used on the time-series route.

**Attributes after prep():**

* `_strategy`: selection strategy used.
* `_selection_info`: dict with details about the selection performed.

## Knockoff Selection (step_select_knockoff)

Knockoff-based FDR-controlled feature selection. Generates synthetic "knockoff" copies of each feature and uses them as negative controls to control the false discovery rate at a specified level. Provides statistical guarantees on the proportion of false positives.

!!! note

    Requires the `[knockoff]` extra: `pip install -e ".[knockoff]"`
**File**: `py_recipes/steps/knockoff_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

rec = recipe("y ~ .", train_data).step_select_knockoff(
    outcome="y", fdr_level=0.1, ko_type="gaussian", statistic="lasso", seed=42
)
try:
    prepared = rec.prep(train_data)
    print(prepared.steps[-1].get_knockoff_stats())
except ImportError as exc:
    print(exc)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `fdr_level` (float, default=0.1): Target false discovery rate (e.g., 0.1 = allow 10% false positives).
* `ko_type` (str, default='gaussian'): Knockoff type — `'gaussian'` or `'sdp'`.
* `statistic` (str, default='lasso'): Test statistic — `'lasso'`, `'ridge'`, or `'dlasso'`.
* `seed` (int, optional): Random seed.

**Attributes after prep():**

* `_knockoff_stats`: dict of feature to W-statistic (positive = selected).

**When to use**: When you need statistical guarantees on the false discovery rate — regulatory or publication contexts where you must bound the proportion of spurious features.

## Grouped Selection (step_select_grouped)

Two-phase panel data feature selection. Phase 1 pools all groups together and selects features using a model-based method. Phase 2 optionally prunes features that are uninformative for individual groups. Ensures the selected feature set is globally relevant while respecting group-level heterogeneity.

The `group_col` column is always preserved in `bake()` output, even if it would not otherwise survive selection.

**File**: `py_recipes/steps/grouped_selection.py`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from py_recipes.steps.feature_selection import StepSelectCorr

panel = train_data.copy()
panel["store_id"] = ["A"] * 18 + ["B"] * 18
rec = recipe("sales ~ .", panel).step_select_grouped(
    outcome="sales",
    group_col="store_id",
    global_step=StepSelectCorr(outcome="sales", threshold=0.1, method="outcome"),
    pool_mode="pooled_only",
    min_global_features=2,
)
prepared = rec.prep(panel)
print(prepared.bake(panel).columns.tolist())
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `group_col` (str): Grouping column, for example `store_id`.
* `global_step`: A selection step instance used on the pooled panel. `StepSelectCorr` is a fast choice.
* `local_step` (optional): Step used to prune inside each group.
* `pool_mode` (str, default='pooled_then_prune'): `'pooled_then_prune'` or `'pooled_only'`.
* `min_global_features` (int, default=3): Floor on the pooled selection.

**Attributes after prep():**

* `_group_selections`: dict of group to list of features retained after local pruning.
* `_n_groups_processed`: number of groups processed during local pruning.

!!! note

    Groups with fewer than 10 rows skip the local pruning phase (insufficient data).
## Combining Selection Steps

Selection steps can be chained in a recipe for multi-stage feature selection:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
train_data["species"] = np.tile(["setosa", "versicolor"], n // 2)
train_data["price"] = train_data["x0"]
train_data["discount"] = train_data["x1"]
train_data["margin"] = train_data["x2"]
train_data["temp"] = train_data["x3"]
train_data["rain"] = train_data["x4"]
train_data["sales"] = train_data["y"]
train_data["promo"] = rng.normal(size=n)
train_data["quality"] = rng.normal(size=n)

from sklearn.ensemble import RandomForestRegressor

rec = (
    recipe()
    .step_vif(threshold=5.0, outcome="y")
    .step_pvalue(outcome="y", threshold=0.5, fdr_method=None)
    .step_select_lasso(outcome="y", alpha=0.5, top_n=3)
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
shap_rec = recipe().step_select_shap(
    outcome="y",
    model=RandomForestRegressor(n_estimators=10, random_state=42),
    top_n=3,
)
try:
    print(shap_rec.prep(train_data).bake(train_data).shape)
except ImportError as exc:
    print(exc)
```

## Best Practices

1. **Always prep on training data only** to prevent data leakage.
2. **Use time series CV** (`cv_type='timeseries'`) for temporal data.
3. **Combine methods** via `step_select_ensemble` for robust selection.
4. **Start broad, then refine**: Use VIF or ANOVA first, then SHAP or Boruta.
5. **Check selected features** make domain sense -- statistical selection alone is insufficient.

## Next Steps

* [causal feature selection](causal_feature_selection.md) -- Causal feature selection methods
* [genetic algorithm selection](genetic_algorithm_selection.md) -- Genetic algorithm-based feature selection
* [recipes](recipes.md) -- Complete recipe guide
* [workflows](workflows.md) -- Integrate recipes with workflows
