# Chapter 10: Encoding Categorical Data

## Learning Objectives

- Understand why categorical variables require encoding for most models
- Apply one-hot encoding with `step_dummy()` and choose between full indicator and sum coding
- Collapse rare categories with `step_other()` to reduce dimensionality
- Handle unseen categories at prediction time with `step_novel()`
- Encode ordinal variables with `step_integer()` and know when its sorted-order codes are wrong
- Combine encoding steps in a practical recipe pipeline

## Why Encoding Matters

Most machine learning models operate on numeric matrices. A column like `color = ["red", "blue", "green"]` cannot be fed directly to a linear regression or neural network. Categorical encoding converts these variables into numeric representations that models can consume.

The choice of encoding affects both model performance and interpretability. py-tidymodels provides four recipe steps for categorical encoding, each suited to different situations.

## One-Hot Encoding with `step_dummy()`

The most common encoding. Each category becomes a binary (0/1) column. The examples below use a small synthetic frame (seed 42) with two nominal predictors, one numeric predictor and an outcome:

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_nominal_predictors

rng = np.random.default_rng(42)
n = 200
data = pd.DataFrame({
    "color": rng.choice(["red", "blue", "green"], n),
    "size": rng.choice(["small", "medium", "large"], n),
    "temperature": rng.normal(65, 12, n).round(1),
})
data["y"] = 10 + 0.3 * data["temperature"] + rng.normal(0, 3, n)

rec = (
    recipe(data, "y ~ color + size + temperature")
    .step_dummy(all_nominal_predictors())
)

prepped = rec.prep(data)
baked = prepped.bake(data)
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['temperature', 'y', 'color_blue', 'color_green', 'color_red', 'size_large', 'size_medium', 'size_small']</div>

![One-Hot Encoding: A raw DataFrame with categorical columns (Color, Size) is transformed into binary indicator columns. Each category becomes its own 0/1 column, with green-highlighted cells showing where the category is present.](../images/ch17_onehot.png)

By default `step_dummy()` keeps **every** level (`contrasts="treatment"`, `one_hot=True`): `color` gives `color_blue`, `color_green` and `color_red`, and the three columns add up to 1 on every row. That is the right shape for trees, SVMs and penalised models. An unpenalised linear model with an intercept needs one level fewer, otherwise the columns are perfectly collinear.

### Controlling the Coding

Ask for the reduced coding with `contrasts="sum"`. It emits one fewer column per variable, and the left-out level (the alphabetically last, here `red` and `small`) is coded `-1` on every column instead of 0, so the coefficients are deviations from the average level rather than from a reference level:

```python
rec = (
    recipe(data, "y ~ color + size")
    .step_dummy(all_nominal_predictors(), contrasts="sum")
)
baked = rec.prep(data).bake(data)
print(baked.columns.tolist())
print(baked.head(3).round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['temperature', 'y', 'color_blue', 'color_green', 'size_large', 'size_medium']
   temperature      y  color_blue  color_green  size_large  size_medium
0         72.7  34.09        -1.0        -1.0         0.0         1.0
1         60.3  28.78         0.0         1.0         1.0         0.0
2         64.9  31.06         1.0         0.0         0.0         1.0</div>

`temperature` is carried through because the formula only declares roles: any column of `data` that no step touches stays in the baked frame. `contrasts="helmert"` and `"poly"` are the other codings, and `one_hot=False` is not a reference-level switch: it replaces each level by an integer code instead of building indicator columns.

### When to Use Dummy Encoding

Dummy encoding works well when:
- The number of categories is moderate (under ~50)
- Categories are unordered (nominal)
- The model requires numeric input (linear models, SVM, neural networks)

Tree-based models (random forests, XGBoost) can handle categorical features natively in many implementations, but dummy encoding still works and is sometimes preferred for consistency.

## Collapsing Rare Categories with `step_other()`

When a categorical variable has many rare levels (e.g., hundreds of ZIP codes, most appearing only once or twice), dummy encoding creates many sparse columns that add noise.

`step_other()` collapses infrequent categories into an "other" bucket. The frame below has 17 cities, five of them common and twelve that appear a handful of times:

```python
cities = ["NYC", "LA", "Chicago", "Boston", "Austin"] + [f"Town{i:02d}" for i in range(15)]
p = np.array([0.30, 0.25, 0.20, 0.10, 0.04] + [0.11 / 15] * 15)
p /= p.sum()
shops = pd.DataFrame({
    "city": rng.choice(cities, n, p=p),
    "product_type": rng.choice(["A", "B", "C"], n),
    "region": rng.choice(["north", "south", "east", "west"], n),
})
shops["y"] = 20 + rng.normal(0, 5, n)

rec = (
    recipe(shops, "y ~ city + product_type")
    .step_other(["city"], threshold=0.05)  # Categories under 5% frequency
)
baked = rec.prep(shops).bake(shops)
print(baked["city"].value_counts().to_string())
print("levels:", shops["city"].nunique(), "->", baked["city"].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">city
NYC        67
LA         48
Chicago    36
other      22
Boston     17
Austin     10
levels: 17 -> 6</div>

![Bar chart of the 17 city frequencies in the synthetic shops frame, with a dashed line at the 5% threshold. The five common cities sit above it and the twelve small towns sit below it, and are pooled into "other" by step_other.](../images/ch17_step_other_collapse.png)

*City frequencies in the synthetic `shops` frame (200 rows, seed 42); bars below the 5% line are the levels `step_other(threshold=0.05)` pools into `other`.*

Key parameters:

- `threshold`: Categories with frequency below this fraction of total observations are collapsed. The default is 0.05 (5%).
- `other_label`: Name of the pooled level (default `"other"`).

Follow it with `step_dummy()` and the encoding works on the reduced level set:

```python
rec = (
    recipe(shops, "y ~ city + product_type")
    .step_other(["city"], threshold=0.05)
    .step_dummy(["city", "product_type"])
)
baked = rec.prep(shops).bake(shops)
print(baked.shape, [c for c in baked.columns if c.startswith("city_")])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(200, 11) ['city_Austin', 'city_Boston', 'city_Chicago', 'city_LA', 'city_NYC', 'city_other']</div>

Always apply `step_other()` before `step_dummy()`. Re-running it with `threshold=0.01` keeps five of the small towns as their own levels and gives 16 columns instead of 11, so the threshold decides how many sparse columns reach the model.

## Handling Novel Categories with `step_novel()`

A common production failure: the training data contains `color = ["red", "blue", "green"]`, but new data contains `color = "purple"`. `step_novel()` relabels any level the training data did not contain as `"new"`:

```python
train, new = data.iloc[:150].copy(), data.iloc[150:].copy()
new.loc[new.index[:3], "color"] = "purple"

rec = recipe(train, "y ~ color + size").step_novel(["color"])
print(rec.prep(train).bake(new)["color"].head(4).tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['new', 'new', 'new', 'red']</div>

The dummy columns are fixed when the recipe is prepped, so the `"new"` level gets no column of its own. Putting `step_dummy()` after `step_novel()` therefore yields a row with every `color_*` column equal to 0, and the baked frame has no `color_new`:

```python
rec = (
    recipe(train, "y ~ color + size")
    .step_novel(["color"])
    .step_dummy(["color", "size"])
)
baked_new = rec.prep(train).bake(new)
print(baked_new.head(3)[["color_blue", "color_green", "color_red", "size_large"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     color_blue  color_green  color_red  size_large
150         0.0          0.0        0.0         0.0
151         0.0          0.0        0.0         0.0
152         0.0          0.0        0.0         0.0</div>

Dropping `step_novel()` gives the same all-zero rows here (this version of `step_dummy()` does not raise on an unseen level), so the step's value is in the recipes that read the raw column, such as a tree split or a target encoder, where a labelled `"new"` bucket is better than an unseen string.

> **Important:** put `step_novel()` before `step_dummy()` in the recipe. It relabels the column that `step_dummy()` then reads.

## Ordinal Encoding with `step_integer()`

When categories have a natural order (e.g., `size = ["small", "medium", "large"]`), an integer code preserves the ordering information. `step_integer()` numbers the levels in **sorted (alphabetical) order**, starting at 0 by default (`zero_based=False` starts at 1). It does not read the order of a pandas ordered `Categorical`, so for a size scale the codes come out reversed:

```python
rec = (
    recipe(data, "y ~ size + color")
    .step_integer(["size"])        # alphabetical: large=0, medium=1, small=2
    .step_dummy(["color"])         # Nominal: color -> dummy columns
)
baked = rec.prep(data).bake(data)
print(baked[["size"]].assign(raw=data["size"]).drop_duplicates().sort_values("size").to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;"> size    raw
    0  large
    1 medium
    2  small</div>

When the alphabetical order is not the real order, map the levels yourself before the recipe sees the column, then leave the numeric column alone:

```python
rank = {"small": 1, "medium": 2, "large": 3}
ordinal = data.assign(size=data["size"].map(rank))
print(ordinal["size"].value_counts().sort_index().to_string())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">size
1    77
2    61
3    62</div>

Use `step_integer()` only when alphabetical order happens to be the meaningful one (grades `A`, `B`, `C`; `2021`, `2022`) or when the code is only an identifier for a tree model.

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
    .step_integer(["size"])                     # Integer codes for size (sorted order)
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

> **Note:** Target encoding is available as `step_target_encode()` (Chapter 181), and the likelihood encodings `step_lencode_bayes()`, `step_lencode_glm()` and `step_lencode_mixed()` are taught in Chapter 11.

## Summary

Categorical encoding converts non-numeric variables into numeric representations:

| Step | Purpose | When to Use |
|------|---------|-------------|
| `step_dummy()` | One-hot encoding | Nominal variables with moderate cardinality |
| `step_other()` | Collapse rare categories | High-cardinality variables with many rare levels |
| `step_novel()` | Handle unseen categories | Production systems where new categories may appear |
| `step_integer()` | Integer codes in sorted order | Variables whose alphabetical order is the real order; otherwise map by hand |

The canonical pipeline order is: `step_other()` then `step_novel()` then `step_integer()` then `step_dummy()` then `step_normalize()`.

```mermaid
flowchart LR
    A["raw nominal columns"] --> B["step_other()<br/>pool rare levels"]
    B --> C["step_novel()<br/>label unseen levels"]
    C --> D["step_integer()<br/>ordinal columns"]
    D --> E["step_dummy()<br/>nominal columns"]
    E --> F["step_normalize()<br/>numeric columns"]
    F --> G["model"]
```

## Exercises

1. **Cardinality Impact**: Create a dataset with a 50-level categorical variable. Apply `step_dummy()` and examine the resulting number of columns. Then apply `step_other(threshold=0.05)` before `step_dummy()`. How many columns does the reduced encoding produce?

2. **Novel Categories**: Fit a workflow with `step_novel()` and `step_dummy()` on training data. Predict on test data that includes a category not seen in training. Verify that predictions are generated without error.

3. **Ordinal vs. Nominal**: Encode a truly ordinal variable (e.g., education level: "high_school", "bachelors", "masters", "phd") with both `step_integer()` and `step_dummy()`. Compare RMSE when predicting income. Which encoding gives the linear model more information?

4. **Encoding and Model Type**: Compare `linear_reg()` and `rand_forest()` on the same data with dummy encoding vs. integer encoding for a 10-level nominal variable. Does the choice of encoding affect the tree model as much as the linear model?

5. **Pipeline Ordering**: What happens if you place `step_dummy()` before `step_other()`? Try it and examine the resulting columns. Why does order matter?
