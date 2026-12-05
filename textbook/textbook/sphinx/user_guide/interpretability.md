# Model Interpretability

py-tidymodels integrates with SHAP for model explanations, helping you understand feature importance and individual predictions.

## Overview

The py-interpret package provides:

* Auto-explainer selection (TreeExplainer, LinearExplainer, KernelExplainer)
* 5 visualization types
* SHAP interaction values
* Per-group SHAP for nested models
* Integration with ModelFit and WorkflowFit

## Quick Start

`explain()` and `explain_plot()` are methods on `ModelFit`, `WorkflowFit`, and `NestedWorkflowFit`. They need the `shap` extra.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame(
    {
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "x3": rng.normal(size=n),
    }
)
data["y"] = data["x1"] + 0.4 * data["x2"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2 + x3")
try:
    shap_values = fit.explain(data)
    print(shap_values.head())
    fig = fit.explain_plot(data, plot_type="summary", max_display=5)
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

## Visualization Types

### Summary Plot (Beeswarm)

Global feature importance with value distributions:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = data["x1"] - 0.3 * data["x3"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2 + x3")
try:
    fig = fit.explain_plot(data, plot_type="summary", max_display=10)
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

### Waterfall Plot

Explain a single prediction. `observation_id` selects the row:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2")
try:
    fig = fit.explain_plot(data, plot_type="waterfall", observation_id=0)
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

### Force Plot

Interactive visualization of one prediction. `observation_id` is required:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + 0.2 * data["x2"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2")
try:
    fig = fit.explain_plot(data, plot_type="force", observation_id=0)
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

### Dependence Plot

Feature effect with interaction detection. The interaction argument is `interaction_feature`:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame(
    {
        "price": rng.normal(size=n),
        "quantity": rng.normal(size=n),
    }
)
data["y"] = data["price"] + 0.5 * data["quantity"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ price + quantity")
try:
    fig = fit.explain_plot(
        data,
        plot_type="dependence",
        feature="price",
        interaction_feature="quantity",
    )
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

### Temporal Plot

SHAP values over time. The frame must contain a column named `date`. Pass `show=False` so the plot is returned instead of opened:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame(
    {
        "price": rng.normal(size=n),
        "promotion": rng.normal(size=n),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    }
)
data["y"] = data["price"] + 0.3 * data["promotion"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ price + promotion")
try:
    fig = fit.explain_plot(
        data,
        plot_type="temporal",
        features=["price", "promotion"],
        show=False,
    )
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

## SHAP Interaction Values

Interaction values are implemented for tree models. A linear fit raises `NotImplementedError` from `explain_interactions`, which this snippet reports:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = data["x1"] + data["x2"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2 + x3")
try:
    interactions = fit.explain_interactions(data)
    print(interactions.shape)
except (ImportError, NotImplementedError) as exc:
    print(type(exc).__name__, exc)
```

## Per-Group SHAP for Nested Models

`NestedWorkflowFit.explain()` returns per-group SHAP values. Groups shorter than `min_group_size` are skipped:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 32
data = pd.DataFrame(
    {
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "store_id": ["A"] * 16 + ["B"] * 16,
    }
)
data["y"] = data["x1"] + rng.normal(scale=0.1, size=n)
nested_fit = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg())
    .fit_nested(data, group_col="store_id", min_group_size=12)
)
try:
    group_shap = nested_fit.explain(data)
    print(group_shap.head())
    fig = nested_fit.explain_plot(data[data["store_id"] == "A"], plot_type="summary")
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

## Workflow Integration

SHAP works with workflows:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 30
train = pd.DataFrame(
    {
        "price": rng.normal(size=n),
        "promotion": rng.normal(size=n),
        "temperature": rng.normal(size=n),
    }
)
train["sales"] = train["price"] + 0.2 * train["promotion"] + rng.normal(scale=0.1, size=n)
test = train.copy()
fit = (
    workflow()
    .add_formula("sales ~ price + promotion + temperature")
    .add_model(linear_reg())
    .fit(train)
)
try:
    shap_values = fit.explain(test)
    fig = fit.explain_plot(test, plot_type="summary", max_display=5)
    print(shap_values.shape, type(fig).__name__)
except ImportError as exc:
    print(exc)
```

## Explainer Selection

SHAP automatically selects the appropriate explainer:

* **TreeExplainer**: Random forests, gradient boosting (fast, exact)
* **LinearExplainer**: Linear models (fast, exact)
* **KernelExplainer**: Any model (slower, approximate)

Force a specific explainer with `method`:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 24
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2")
try:
    shap_values = fit.explain(data, method="linear")
    print(shap_values.head())
except ImportError as exc:
    print(exc)
```

## Best Practices

1. **Use representative data**: SHAP values depend on the data distribution
2. **Limit features for visualization**: Use max_display parameter
3. **Check interaction effects**: Use dependence plots to detect interactions
4. **Consider model type**: Tree-based models get exact SHAP values
5. **Background data**: For kernel explainer, use a representative sample

## Beyond SHAP: permutation importance, curves and stories

SHAP is one of several ways to ask which inputs matter. `fit.sensitivity(data, method="pfi", target="y")` scores each predictor by how much held-out R-squared falls when it is shuffled, and `method="pdp"`, `"ice"` and `"ale"` return effect curves (a long `curves` frame with `feature`, `feature_value`, `effect`). `method="h_statistic"` scores pairs of predictors for interaction. `py_story.ModelStory` turns importance, relationships and interactions into plain-language text; evaluate the fit on a test set first, because without test statistics the executive summary falls back to the training split (with a `UserWarning`).

The textbook chapters 59, 60, 61, 64, 65 and 66 work these through on a simulated dataset with a known answer: importance four ways (144), the shape of a relationship (145), interactions and signs (146), checking generated story text (147), the dashboard Explain tab (148) and explaining to stakeholders (149).

## See Also

* [interpret](../api/interpret.md) - Complete API reference
* [shap interpretability](../examples/shap_interpretability.md) - Detailed examples
