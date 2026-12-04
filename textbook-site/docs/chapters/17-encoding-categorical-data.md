# Chapter 17: Encoding Categorical Data

## Learning Objectives

- Understand why categorical variables require encoding for most models
- Apply one-hot encoding with `step_dummy()` and control reference levels
- Collapse rare categories with `step_other()` to reduce dimensionality
- Handle unseen categories at prediction time with `step_novel()`
- Encode ordinal variables with `step_integer()`
- Combine encoding steps in a practical recipe pipeline

## Why Encoding Matters

Most machine learning models operate on numeric matrices. A column like `color = ["red", "blue", "green"]` cannot be fed directly to a linear regression or neural network. Categorical encoding converts these variables into numeric representations that models can consume.

The choice of encoding affects both model performance and interpretability. py-tidymodels provides four recipe steps for categorical encoding, each suited to different situations.

## One-Hot Encoding with `step_dummy()`

The most common encoding. Each category becomes a binary (0/1) column:

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_nominal_predictors

rec = (
    recipe(data, "y ~ color + size + temperature")
    .step_dummy(all_nominal_predictors())
)

prepped = rec.prep(data)
baked = prepped.bake(data)
print(baked.columns.tolist())
# ['temperature', 'color_blue', 'color_green', 'size_medium', 'size_large', 'y']
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['temperature', 'color_blue', 'color_green', 'size_medium', 'size_large', 'y']</div>

![One-Hot Encoding: A raw DataFrame with categorical columns (Color, Size) is transformed into binary indicator columns. Each category becomes its own 0/1 column, with green-highlighted cells showing where the category is present.](../images/ch17_onehot.png)

By default, `step_dummy()` drops one category per variable (the reference level) to avoid perfect collinearity. For `color` with values `["red", "blue", "green"]`, you get `color_blue` and `color_green`; when both are 0, the observation is red.

### Controlling Reference Levels

The first alphabetical category is dropped by default. To keep all levels (useful for tree-based models that handle multicollinearity naturally):

```python
rec = (
    recipe(data, "y ~ color + size")
    .step_dummy(all_nominal_predictors(), one_hot=True)
)
# Creates: color_red, color_blue, color_green (all three)
```

### When to Use Dummy Encoding

Dummy encoding works well when:
- The number of categories is moderate (under ~50)
- Categories are unordered (nominal)
- The model requires numeric input (linear models, SVM, neural networks)

Tree-based models (random forests, XGBoost) can handle categorical features natively in many implementations, but dummy encoding still works and is sometimes preferred for consistency.

## Collapsing Rare Categories with `step_other()`

When a categorical variable has many rare levels (e.g., hundreds of ZIP codes, most appearing only once or twice), dummy encoding creates many sparse columns that add noise.

`step_other()` collapses infrequent categories into an "other" bucket:

```python
rec = (
    recipe(data, "y ~ city + product_type")
    .step_other(["city"], threshold=0.05)  # Categories under 5% frequency
    .step_dummy(all_nominal_predictors())
)
```

Key parameters:

- `threshold`: Categories with frequency below this fraction of total observations are collapsed. Default is typically 0.05 (5%).

```python
# Collapse cities appearing in fewer than 1% of rows
rec = (
    recipe(data, "y ~ city + region")
    .step_other(["city"], threshold=0.01)
    .step_dummy(all_nominal_predictors())
)
```

Always apply `step_other()` before `step_dummy()`. This ensures the dummy encoding operates on the reduced category set.

## Handling Novel Categories with `step_novel()`

A common production failure: the training data contains `color = ["red", "blue", "green"]`, but new data contains `color = "purple"`. Without handling, this crashes the dummy encoding step.

`step_novel()` adds a catch-all level for previously unseen categories:

```python
rec = (
    recipe(data, "y ~ color + size")
    .step_novel(all_nominal_predictors())  # Must come BEFORE step_dummy
    .step_dummy(all_nominal_predictors())
)
```

When applied to new data with `color = "purple"`, `step_novel()` maps it to the "new" level. After `step_dummy()`, this produces a row where all color dummies are 0 (including the reference level), plus a `color_new` column set to 1.

> **Important:** `step_novel()` must be placed before `step_dummy()` in the recipe. It modifies the factor levels of the column, which `step_dummy()` then uses.

## Ordinal Encoding with `step_integer()`

When categories have a natural order (e.g., `size = ["small", "medium", "large"]`), encoding them as 1, 2, 3 preserves the ordering information:

```python
rec = (
    recipe(data, "y ~ size + color")
    .step_integer(["size"])        # Ordinal: size -> 1, 2, 3
    .step_dummy(["color"])         # Nominal: color -> dummy columns
)
```

`step_integer()` maps categories to integers based on their sorted order. For this to be meaningful, the categories must have a genuine ordering.

## A Complete Encoding Pipeline

Here is a practical pipeline that handles all common categorical encoding challenges:

```python
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_nominal_predictors, all_numeric_predictors
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

data = pd.DataFrame({
    "y": [10, 20, 15, 25, 30, 12, 22, 18, 28, 35],
    "city": ["NYC", "LA", "NYC", "LA", "Chicago", "NYC", "LA", "Other1", "Other2", "Other3"],
    "size": ["small", "medium", "large", "small", "medium", "large", "small", "medium", "large", "small"],
    "temperature": [65, 80, 70, 82, 55, 68, 78, 62, 50, 45],
})

rec = (
    recipe(data, "y ~ city + size + temperature")
    .step_other(["city"], threshold=0.1)      # Collapse rare cities
    .step_novel(all_nominal_predictors())       # Handle future unseen levels
    .step_integer(["size"])                     # Ordinal encoding for size
    .step_dummy(["city"])                       # Dummy encoding for city
    .step_normalize(all_numeric_predictors())   # Scale everything
)

wf = workflow().add_recipe(rec).add_model(linear_reg())
wf_fit = wf.fit(data)
```

The order of steps matters:
1. `step_other()` first --- collapse rare categories before encoding
2. `step_novel()` next --- add novel level handling
3. `step_integer()` for ordinal variables
4. `step_dummy()` for remaining nominal variables
5. `step_normalize()` last --- scale the numeric result

## Encoding and Tree-Based Models

Tree-based models (random forests, gradient boosting) split on individual features, so they can technically handle integer-encoded categoricals directly. However, there are subtleties:

- **High-cardinality categoricals**: Integer encoding implies an ordering that does not exist. A tree can still find the right splits, but it may be less efficient than one-hot encoding.
- **CatBoost**: Has native categorical support --- it handles string columns internally
- **XGBoost and LightGBM**: Work best with numeric inputs; dummy or integer encoding is recommended

For consistent pipelines that work across model types, dummy encoding is the safest default.

![Target Encoding: Each product category is replaced by the mean of the target variable (Sales) for that category. Electronics ($320) encodes highest, Food ($95) lowest. The dashed red line shows the global mean across all categories.](../images/ch17_target_encoding.png)

> **Note:** Target encoding is available as `step_target_encode()` (Chapter 35), and the likelihood encodings `step_lencode_bayes()`, `step_lencode_glm()` and `step_lencode_mixed()` are taught in Chapter 98.

## Summary

Categorical encoding converts non-numeric variables into numeric representations:

| Step | Purpose | When to Use |
|------|---------|-------------|
| `step_dummy()` | One-hot encoding | Nominal variables with moderate cardinality |
| `step_other()` | Collapse rare categories | High-cardinality variables with many rare levels |
| `step_novel()` | Handle unseen categories | Production systems where new categories may appear |
| `step_integer()` | Ordinal encoding | Variables with natural ordering |

The canonical pipeline order is: `step_other()` then `step_novel()` then `step_integer()` then `step_dummy()` then `step_normalize()`.

## Exercises

1. **Cardinality Impact**: Create a dataset with a 50-level categorical variable. Apply `step_dummy()` and examine the resulting number of columns. Then apply `step_other(threshold=0.05)` before `step_dummy()`. How many columns does the reduced encoding produce?

2. **Novel Categories**: Fit a workflow with `step_novel()` and `step_dummy()` on training data. Predict on test data that includes a category not seen in training. Verify that predictions are generated without error.

3. **Ordinal vs. Nominal**: Encode a truly ordinal variable (e.g., education level: "high_school", "bachelors", "masters", "phd") with both `step_integer()` and `step_dummy()`. Compare RMSE when predicting income. Which encoding gives the linear model more information?

4. **Encoding and Model Type**: Compare `linear_reg()` and `rand_forest()` on the same data with dummy encoding vs. integer encoding for a 10-level nominal variable. Does the choice of encoding affect the tree model as much as the linear model?

5. **Pipeline Ordering**: What happens if you place `step_dummy()` before `step_other()`? Try it and examine the resulting columns. Why does order matter?
