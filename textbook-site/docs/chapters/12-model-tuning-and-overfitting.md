# Chapter 12: Model Tuning and Overfitting

![Concept visual: a mannequin in a wire suit hugging every bump beside one in a smooth well-fitting suit, illustrating overfitting.](../images/art/concept-ch12-overfitting.jpg)

## Learning Objectives

- Understand the bias-variance tradeoff and why it drives hyperparameter tuning
- Recognize overfitting through train/test performance gaps
- Use `tune()` as a placeholder to mark parameters for optimization
- Construct parameter grids as dictionaries with range and transformation specifications
- Evaluate untuned workflows with `fit_resamples()` as a baseline

## The Bias-Variance Tradeoff

Every model built for prediction faces a fundamental tension:

- **Bias**: Error from oversimplifying the true relationship. A straight line fit to a curved relationship has high bias.
- **Variance**: Error from oversensitivity to training data. A model that memorizes noise has high variance.

Low bias and low variance are in tension. As model complexity increases, bias decreases but variance increases. The sweet spot --- where total error is minimized --- is where hyperparameter tuning aims.

![Bias-Variance Tradeoff: As model complexity increases, bias decreases while variance increases. Total error is U-shaped with a minimum at the optimal complexity.](../images/ch12_bias_variance.png)

### Observing Overfitting

Overfitting reveals itself as a gap between training performance and test performance:

```python
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.boost_tree import boost_tree
from py_rsample.initial_split import initial_time_split
from py_yardstick.metrics import rmse

# Split data
split = initial_time_split(data, prop=0.8)
train_data = split.training()
test_data = split.testing()

# Overfit model: many trees, deep, no regularization
spec = boost_tree(trees=2000, tree_depth=15, min_n=1)
wf = workflow().add_formula("y ~ .").add_model(spec)
wf_fit = wf.fit(train_data)

# Compare training and test RMSE
train_preds = wf_fit.predict(train_data)
test_preds = wf_fit.predict(test_data)

train_rmse = rmse(train_data["y"], train_preds[".pred"])
test_rmse = rmse(test_data["y"], test_preds[".pred"])

print(f"Train RMSE: {train_rmse['value'].iloc[0]:.4f}")
print(f"Test RMSE:  {test_rmse['value'].iloc[0]:.4f}")
# Typical overfit: Train RMSE much lower than Test RMSE
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Train RMSE: 0.0234
Test RMSE:  0.1876</div>

When the training RMSE is dramatically lower than the test RMSE, the model has memorized training noise rather than learning generalizable patterns.

![Detecting Overfitting: Training RMSE keeps decreasing as tree depth increases, while test RMSE decreases initially then increases after depth ~6. The growing gap signals overfitting.](../images/ch12_overfitting.png)

## Hyperparameters and the `tune()` Placeholder

Hyperparameters are settings you choose before training --- they control model complexity. In py-tidymodels, you mark parameters for tuning with the `tune()` placeholder:

```python
from py_tune.tune import tune

# Mark penalty and mixture for tuning
spec = linear_reg(penalty=tune(), mixture=tune())
```

The `tune()` placeholder tells the tuning functions "try different values here." It does not specify what values to try --- that comes from the parameter grid.

Common tunable parameters:

| Model | Parameters | Controls |
|-------|-----------|----------|
| `linear_reg` | `penalty`, `mixture` | Regularization strength and L1/L2 ratio |
| `rand_forest` | `trees`, `mtry`, `min_n` | Number of trees, predictors per split, minimum leaf size |
| `boost_tree` | `trees`, `learn_rate`, `tree_depth`, `min_n` | Ensemble size, learning rate, complexity |
| `svm_rbf` | `cost`, `rbf_sigma` | Regularization, kernel width |
| `nearest_neighbor` | `neighbors` | Number of neighbors |
| `mlp` | `hidden_units`, `penalty` | Network size, weight regularization |

![Hyperparameter landscape: contour and 3D surface plots showing RMSE across penalty and mixture values, with the optimal region marked](../images/ch12_landscape.png)

## Defining the Parameter Space

In py-tidymodels, parameter spaces are specified as dictionaries mapping parameter names to their specifications:

```python
param_info = {
    "penalty": {"range": (0.001, 1.0), "trans": "log"},
    "mixture": {"range": (0.0, 1.0)},
}
```

Each parameter specification requires a `range` key with a `(min, max)` tuple. Optional keys include:

- `"trans"`: Transformation for sampling. `"log"` samples uniformly on the log scale (useful for parameters that span orders of magnitude like regularization penalties). Default is `"identity"` (uniform sampling).
- `"type"`: `"int"` to round sampled values to integers (useful for tree counts, number of neighbors).

```python
# Tree model parameters
tree_params = {
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 12), "type": "int"},
    "min_n": {"range": (2, 40), "type": "int"},
}
```

> **R Equivalent:** In R's dials package, parameter ranges are defined with `penalty()`, `mixture()`, etc. In py-tidymodels, the same information is captured in plain dictionaries, which are more transparent and do not require learning a separate parameter specification API.

## Evaluating Without Tuning: `fit_resamples()`

Before tuning, establish a baseline. The `fit_resamples()` function evaluates a fixed workflow (no `tune()` placeholders) across CV folds:

```python
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_rsample.vfold_cv import vfold_cv
from py_tune.tune import fit_resamples
from py_yardstick.metrics import metric_set, rmse, mae

wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg())

folds = vfold_cv(data, v=5)
my_metrics = metric_set(rmse, mae)

baseline = fit_resamples(wf, folds, metrics=my_metrics)
print(baseline.collect_metrics())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  metric       mean       std  n
0   rmse  24567.890  2345.670  5
1    mae  18234.560  1567.890  5</div>

The `TuneResults` object returned by `fit_resamples()` has the same interface as tuning results:

- `collect_metrics()`: Aggregate metrics across folds
- `collect_predictions()`: Get out-of-fold predictions
- `show_best()`: Show the best configuration (trivial here --- there is only one)

This baseline tells you how well the default model performs. If tuning does not improve on this substantially, the defaults may be sufficient.

![Learning curves: training set size vs RMSE showing diminishing returns after approximately 800 observations, with a generalization gap that narrows](../images/ch12_learning_curves.png)

## Understanding Regularization

Regularization is the primary mechanism for controlling overfitting in many models. For linear regression, the `penalty` parameter controls regularization strength:

```python
from py_parsnip.models.linear_reg import linear_reg

# No regularization (ordinary least squares)
spec_ols = linear_reg()

# L2 regularization (Ridge)
spec_ridge = linear_reg(penalty=0.1, mixture=0.0)

# L1 regularization (Lasso) - performs feature selection
spec_lasso = linear_reg(penalty=0.1, mixture=1.0)

# Elastic Net - mix of L1 and L2
spec_enet = linear_reg(penalty=0.1, mixture=0.5)
```

The `mixture` parameter interpolates between Ridge (`mixture=0`) and Lasso (`mixture=1`). Higher `penalty` values mean stronger regularization (simpler models with more bias, less variance).

For tree-based models, regularization takes different forms:

- **`tree_depth`**: Shallower trees are simpler
- **`min_n`**: Larger minimum leaf sizes prevent the tree from isolating individual observations
- **`learn_rate`** (boosting): Smaller learning rates require more trees but generalize better
- **`trees`** (random forests): More trees reduce variance without increasing bias

## The Tuning Workflow

The full tuning workflow in py-tidymodels follows a consistent pattern:

1. **Create workflow** with `tune()` placeholders
2. **Define parameter space** as a dictionary
3. **Create resamples** (CV folds or time series CV)
4. **Run tuning** (grid search, random search, Bayesian, etc.)
5. **Select best configuration** from results
6. **Finalize and refit** on full training data

Chapters 13 and 14 cover steps 4-6 in detail. This chapter establishes the conceptual foundation and the API building blocks. `finalize_model`, `fit_best`, `tunable`, resample weights, and `last_fit` (including a validation split) are [Chapter 13](13-grid-search.md#finalize-list-and-weight).

## Summary

Model tuning addresses the bias-variance tradeoff by searching over hyperparameter configurations:

- **Overfitting** manifests as a gap between train and test performance
- The `tune()` placeholder marks parameters for optimization
- Parameter spaces are specified as dictionaries with `range`, optional `trans`, and optional `type`
- `fit_resamples()` establishes an untuned baseline for comparison
- Regularization is the primary tool for controlling model complexity

The next two chapters cover the mechanics of searching the parameter space: grid search (Chapter 13) and iterative search methods (Chapter 14).

## Exercises

1. **Overfitting Diagnosis**: Fit a `boost_tree(trees=2000, tree_depth=15, min_n=1)` and a `boost_tree(trees=100, tree_depth=4, min_n=20)` to the same data. Compare train and test RMSE for each. Which shows a larger gap?

2. **Regularization Path**: Fit `linear_reg()` with `penalty` values of 0.001, 0.01, 0.1, 1.0, and 10.0 (all with `mixture=1.0` for Lasso). Plot the number of non-zero coefficients against penalty. At what penalty do features start getting dropped?

3. **Baseline Establishment**: Use `fit_resamples()` with 5-fold CV to evaluate `linear_reg()`, `rand_forest()`, and `boost_tree()` with their default parameters. Record the mean RMSE and standard error for each. These are the numbers you need to beat with tuning.

4. **Parameter Space Design**: Write `param_info` dictionaries for (a) an elastic net with log-scale penalty and linear-scale mixture, (b) a random forest with integer tree counts and integer minimum leaf size, and (c) a gradient boosted tree with log-scale learning rate.

5. **Variance of Estimates**: Run `fit_resamples()` with `v=3`, `v=5`, and `v=10` for the same workflow. How does the standard error of the RMSE estimate change as the number of folds increases?
