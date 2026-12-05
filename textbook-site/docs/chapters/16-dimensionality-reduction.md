# Chapter 12: Dimensionality Reduction

## Learning Objectives

- Understand when and why dimensionality reduction is necessary
- Apply PCA with `step_pca()` to reduce correlated features to orthogonal components
- Apply PLS with `step_pls()` for supervised dimensionality reduction
- Apply ICA with `step_ica()` for independent component extraction
- Apply Kernel PCA with `step_kpca()` for nonlinear dimensionality reduction
- Integrate dimensionality reduction into recipes and workflows

## When Dimensions Become a Problem

High-dimensional data presents several challenges:

- **Collinearity**: Correlated predictors inflate variance in linear models and make coefficients unstable
- **Curse of dimensionality**: As features grow, the data becomes sparse in the feature space, making distance-based methods (k-NN, SVM) unreliable
- **Overfitting**: More features means more opportunities to fit noise
- **Computation**: Larger feature matrices take longer to process

Dimensionality reduction addresses these by projecting the original features into a lower-dimensional space while preserving the important structure.

## PCA with `step_pca()`

Principal Component Analysis finds orthogonal linear combinations of features that capture the most variance. The first component explains the most variance, the second explains the most remaining variance (orthogonal to the first), and so on.

The examples use one synthetic frame (seed 42): eight correlated predictors `x1`-`x8` built from three hidden drivers plus noise, and an outcome `y` that depends on two of the drivers. The first 300 rows are the training set and the last 100 the test set.

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rng = np.random.default_rng(42)
n = 400
latent = rng.normal(size=(n, 3))                 # three hidden drivers
load = rng.normal(size=(3, 8))                   # each feature mixes the drivers
X = latent @ load + rng.normal(scale=0.5, size=(n, 8))
data = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 9)])
data["y"] = 3 * latent[:, 0] - 2 * latent[:, 1] + rng.normal(scale=1.0, size=n)
train_data, test_data = data.iloc[:300], data.iloc[300:]

rec = (
    recipe(data, "y ~ x1 + x2 + x3 + x4 + x5")
    .step_normalize(all_numeric_predictors())  # PCA requires centered/scaled data
    .step_pca(all_numeric_predictors(), num_comp=3)
)

prepped = rec.prep(data)
baked = prepped.bake(data)
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['y', 'PC1', 'PC2', 'PC3']</div>

Key parameters:

- `num_comp`: Number of components to retain. If not specified, retains all components
- `threshold`: Alternative to `num_comp` --- retain components explaining this fraction of total variance (e.g., `threshold=0.95` keeps enough components for 95% variance explained)

### Choosing the Number of Components

![PCA Scree Plot: Individual variance explained per component (bars) with cumulative variance (line). PC1 captures ~40%, with an elbow at ~5 components where marginal gains diminish. The 90% threshold line shows 5 components are sufficient.](../images/ch16_pca_scree.png)

The choice of `num_comp` is a modeling decision. Too few components and you lose signal. Too many and you retain noise.

```python
# Retain enough components for 95% of variance
rec_threshold = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), threshold=0.95)
)

# Or tune it
from py_tune.tune import tune

rec_tune = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=tune())
)
```

A tuned `num_comp` is cast to an integer before it reaches sklearn, so grid values such as `1.0` are accepted (Chapter 21).

**Outcome exclusion without a formula.** `all_numeric_predictors()` leaves the outcome out of the columns PCA projects. A recipe built from a formula knows its outcome. A recipe built without one and containing a PCA step receives the outcome from the workflow. `py_workflows/workflow.py` stamps it (`_recipe_replaces_numeric_columns` at line 343; the stamp at lines 608-634) and passes it to `Recipe.prep(data, outcome=...)` (`py_recipes/recipe.py`, `prep` at line 8991), which writes it onto the working frame before the first step. The workflow takes that outcome from `y`, `target` or `outcome`, and otherwise from the first numeric column (`_detect_outcome`, `py_workflows/workflow.py` line 399). Recipes without a PCA step get no stamp and keep the historical behaviour. Prefer the formula form when you can, because it removes the question.

### PCA in a Workflow

```python
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

rec = (
    recipe(data, "y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=3)
)

wf = workflow().add_recipe(rec).add_model(linear_reg())
wf_fit = wf.fit(train_data)

predictions = wf_fit.predict(test_data)
```

The recipe preprocesses test data identically: the PCA rotation matrix learned during `prep()` is applied during `bake()` on new data.

![PCA biplot: 2D scatter of PC1 vs PC2 with feature loadings shown as arrows indicating direction and magnitude of each original feature's contribution](../images/ch16_biplot.png)

> **Important:** Always normalize before PCA. PCA is sensitive to the scale of features --- a feature measured in thousands will dominate one measured in decimals, regardless of their importance.

## PLS with `step_pls()`

Partial Least Squares (PLS) is a supervised dimensionality reduction method. Unlike PCA, which only considers predictor variance, PLS finds components that maximize the covariance between predictors and the outcome. This means PLS components are directly oriented toward prediction.

```python
rec = (
    recipe(data, "y ~ x1 + x2 + x3 + x4 + x5")
    .step_normalize(all_numeric_predictors())
    .step_pls(all_numeric_predictors(), outcome="y", num_comp=3)
)
```

Key parameters:

- `outcome`: The name of the outcome variable (required --- PLS needs to know what to predict)
- `num_comp`: Number of PLS components to extract

### PCA vs. PLS

```mermaid
graph TD
    subgraph "PCA (Unsupervised)"
        direction TB
        P1[Maximize<br/>Total Variance] --> P2[Components ignore<br/>outcome Y]
    end
    subgraph "PLS (Supervised)"
        direction TB
        S1[Maximize<br/>Covariance with Y] --> S2[Components oriented<br/>toward prediction]
    end
    style P1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style S1 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

The key difference: PCA finds directions of maximum predictor variance, PLS finds directions of maximum predictor-outcome covariance.

When the highest-variance features are also the best predictors of the outcome (common when signal is strong), PCA and PLS give similar results. When high-variance features are noise (e.g., a highly variable but irrelevant feature), PLS outperforms PCA because it ignores that variance.

```python
from py_workflowsets.workflowset import WorkflowSet

rec_pca = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=5)
)

rec_pls = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pls(all_numeric_predictors(), outcome="y", num_comp=5)
)

wf_set = WorkflowSet.from_cross(
    recipes={"pca": rec_pca, "pls": rec_pls},
    models={"lr": linear_reg()}
)
```

## ICA with `step_ica()`

Independent Component Analysis (ICA) finds components that are statistically independent (not just uncorrelated). It is useful when the underlying signals are non-Gaussian and mixed in the observed data.

```python
rec = (
    recipe(data, "y ~ x1 + x2 + x3 + x4 + x5")
    .step_normalize(all_numeric_predictors())
    .step_ica(all_numeric_predictors(), num_comp=3)
)
```

ICA is less commonly used for prediction than PCA, but it excels in specific domains:
- Signal separation (e.g., separating mixed audio signals)
- Financial data where independent factors drive returns
- Sensor data with independent physical sources

## Kernel PCA with `step_kpca()`

When the relationships between features are nonlinear, standard PCA (which finds linear combinations) may miss important structure. Kernel PCA applies a kernel trick to perform PCA in a higher-dimensional space implicitly:

```python
rec = (
    recipe(data, "y ~ x1 + x2 + x3 + x4")
    .step_normalize(all_numeric_predictors())
    .step_kpca(all_numeric_predictors(), num_comp=3)
)
```

Kernel PCA is more computationally expensive than standard PCA but can capture nonlinear structure that PCA misses.

## Comparing Reduction Methods

A systematic comparison across methods:

```python
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_workflowsets.workflowset import WorkflowSet
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse

# Define recipes
rec_none = recipe(data, "y ~ .")
rec_pca = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=5)
)
rec_pls = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_pls(all_numeric_predictors(), outcome="y", num_comp=5)
)

# Compare across models
wf_set = WorkflowSet.from_cross(
    recipes={"raw": rec_none, "pca": rec_pca, "pls": rec_pls},
    models={"lr": linear_reg(), "rf": rand_forest()}
)

folds = vfold_cv(data, v=5, seed=42)
results = wf_set.fit_resamples(folds, metrics=metric_set(rmse))
ranked = results.rank_results("rmse")
print(ranked)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank wflow_id preprocessor        model  rmse_mean  rmse_n  rmse_std
4     1   raw_lr       recipe   linear_reg   1.399958     5.0  0.124558
2     2   pls_lr       recipe   linear_reg   1.406781     5.0  0.121922
0     3   pca_lr       recipe   linear_reg   1.430877     5.0  0.105464
3     4   pls_rf       recipe  rand_forest   1.747070     5.0  0.155094
1     5   pca_rf       recipe  rand_forest   1.755335     5.0  0.169382
5     6   raw_rf       recipe  rand_forest   1.884011     5.0  0.164137</div>

![Grouped bars of 5-fold RMSE for raw, PCA, PLS and ICA preprocessing, each crossed with linear_reg and rand_forest, with error bars for the fold standard deviation. The linear model is best everywhere and the forest improves after PCA, PLS or ICA.](../images/ch16_real_method_rmse.png)

*Five-fold RMSE (mean, error bar = fold standard deviation) on the synthetic 8-predictor frame, seed 42. ICA is added to the three recipes in the table above.*

On this frame the linear model on raw predictors is already about as good as it gets, because `y` is a linear function of the hidden drivers and a linear model can recover them from eight predictors. Dimensionality reduction does not help it (1.40 raw, 1.41 PLS, 1.43 PCA). The forest gains from reduction (1.88 raw, 1.75 for PLS and PCA), because the components hand it the two or three directions that carry the signal instead of eight noisy axes to split on. The fold-to-fold standard deviation (about 0.1 to 0.17) is as large as most of the gaps between reduction methods, so read PCA against PLS as a tie.

> **Note:** UMAP is available as `step_umap()` (it needs the optional `umap` extra), and sparse PCA as `step_pca_sparse()`. See Chapter 11.

## Gram-Schmidt

Gram-Schmidt is not a recipe step. `step_pca()` is the coverage for orthogonal features: the components it writes are orthogonal, ordered by variance rather than by a chosen column order. Column-order residualization is not provided.

## Summary

Dimensionality reduction transforms high-dimensional feature spaces into lower-dimensional representations:

| Method | Type | Supervised? | Finds |
|--------|------|-------------|-------|
| `step_pca()` | Linear | No | Maximum variance directions |
| `step_pls()` | Linear | Yes | Maximum covariance with outcome |
| `step_ica()` | Linear | No | Statistically independent components |
| `step_kpca()` | Nonlinear | No | Nonlinear structure via kernel trick |

All methods work inside recipes and workflows. The recipe handles the transformation on new data automatically, ensuring consistency between training and prediction.

## Exercises

1. **PCA Component Selection**: Fit PCA with 1, 3, 5, and 10 components on a dataset with 20 features. For each, record the fraction of variance explained and the downstream RMSE. Where is the diminishing returns threshold?

2. **PCA vs. PLS**: On a dataset with 10 features where only 3 are related to the outcome, compare PCA and PLS with 3 components. Which method achieves lower RMSE? Why?

3. **Normalization Impact**: Run `step_pca(num_comp=3)` with and without preceding `step_normalize()`. Compare the resulting components and downstream RMSE. What happens when features have very different scales?

4. **Method Screening**: Create a `WorkflowSet` comparing no reduction, PCA (3 components), PLS (3 components), and ICA (3 components), each crossed with `linear_reg()` and `rand_forest()`. Which reduction method helps linear regression the most? Does random forest benefit from reduction?

5. **Kernel PCA**: Compare `step_pca(num_comp=3)` and `step_kpca(num_comp=3)` on a dataset with nonlinear relationships. Does Kernel PCA improve performance when paired with a linear model?
