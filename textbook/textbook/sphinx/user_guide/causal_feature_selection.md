# Causal Feature Selection

**See also:** textbook Chapter 74 runs all fourteen time-series and causal selectors on one series.

py-tidymodels provides causal discovery-based feature selection methods specifically designed for time series data. Unlike supervised methods that measure predictive association, causal methods identify features that have genuine causal influence on the outcome.

## Overview

Causal feature selection goes beyond correlation to identify features that actually *cause* changes in the outcome. This is important because:

* **Predictive features may not be causal** -- a feature correlated with the outcome through a confounder provides no genuine signal.
* **Causal features are robust** -- they remain predictive under distribution shift.
* **Causal selection enables intervention planning** -- knowing which features to change to affect the outcome.

py-tidymodels provides three causal selection methods:

1. **PCMCI** (`step_select_pcmci`) -- Causal discovery via conditional independence testing
2. **VARLiNGAM** (`step_select_varlingam`) -- Causal discovery via non-Gaussianity
3. **Granger Causality** (`step_select_granger`) -- Temporal precedence-based selection

## PCMCI (step_select_pcmci)

PCMCI is a causal discovery algorithm specifically designed for multivariate time series. It identifies causal parents by testing conditional independence while accounting for temporal structure and confounders.

**How it works:**

1. **PC algorithm**: Removes spurious links via conditional independence tests
2. **MCI (Momentary Conditional Independence)**: Tests remaining links more rigorously

**Best for:** Multivariate time series with potential confounding variables.

**Assumptions:** Stationarity, causal sufficiency, faithfulness.

### Basic Usage

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = np.cumsum(rng.normal(size=n))
sales = np.zeros(n)
sales[1:] = 0.6 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame(
    {"sales": sales, "price": x1, "promo": rng.normal(size=n)}
)
rec = recipe().step_select_pcmci(
    outcome="sales",
    tau_max=1,
    pc_alpha=0.05,
    top_n=2,
    method="parcorr",
)
rec_prepped = rec.prep(train_data)
print(rec_prepped.bake(train_data).columns.tolist())
```

### Return All Significant Parents

`StepSelectPCMCI` can return every significant parent (`return_all_significant=True`) and drop weak effects (`min_effect_size`). The recipe method `step_select_pcmci` does not forward those two arguments, so pass them on the step class and `add_step`:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.causal_selection import StepSelectPCMCI

rng = np.random.default_rng(0)
n = 36
x1 = np.cumsum(rng.normal(size=n))
sales = np.zeros(n)
sales[1:] = 0.7 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame({"sales": sales, "price": x1, "noise": rng.normal(size=n)})
rec = recipe().add_step(
    StepSelectPCMCI(
        outcome="sales",
        tau_max=1,
        pc_alpha=0.05,
        return_all_significant=True,
        min_effect_size=0.05,
    )
)
rec_prepped = rec.prep(train_data)
print(rec_prepped.steps[-1].selected_features)
```

### Non-Linear Independence Tests

PCMCI supports different conditional independence test methods. Constructing the step does not run the test. `gpdc` and `cmi_knn` need the matching tigramite extras at prep time:

```python
from py_recipes import recipe

rec = recipe().step_select_pcmci(outcome="y", method="parcorr", tau_max=1, top_n=3)
rec = recipe().step_select_pcmci(outcome="y", method="gpdc", tau_max=1, top_n=3)
rec = recipe().step_select_pcmci(outcome="y", method="cmi_knn", tau_max=1, top_n=3)
print(rec.steps[-1].method)
```

### Excluding Contemporaneous Effects

`include_contemporaneous` lives on `StepSelectPCMCI`. The recipe method does not forward it. `False` keeps lagged links only:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.causal_selection import StepSelectPCMCI

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = np.zeros(n)
y[1:] = 0.5 * x1[:-1] + rng.normal(scale=0.2, size=n - 1)
data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
rec = recipe().add_step(
    StepSelectPCMCI(
        outcome="y",
        tau_max=1,
        top_n=2,
        include_contemporaneous=False,
    )
)
print(rec.prep(data).bake(data).columns.tolist())
```

### Stationarity Checking

`check_stationarity()` in `py_recipes.steps.causal_selection` is the helper the PCMCI step calls. The recipe method does not accept `check_stationarity` or `stationarity_alpha`. The class still defaults `check_stationarity=True`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.causal_selection import StepSelectPCMCI, check_stationarity

rng = np.random.default_rng(0)
n = 36
x1 = np.cumsum(rng.normal(size=n))
y = np.cumsum(rng.normal(size=n))
data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
print(check_stationarity(data, ["y", "x1", "x2"], alpha=0.05))

rec = recipe().step_diff(["y", "x1", "x2"], lag=1).step_naomit()
rec = rec.add_step(
    StepSelectPCMCI(outcome="y", tau_max=1, top_n=2, check_stationarity=False)
)
print(rec.prep(data).bake(data).columns.tolist())
```

### Explaining Causal Results

The prepared step's `explain()` returns `selected`, `rationale`, `effect_sizes`, and `causal_links`. Prepared steps live on `recipe.steps`:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
price = np.cumsum(rng.normal(size=n))
sales = np.zeros(n)
sales[1:] = 0.6 * price[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame(
    {"sales": sales, "price": price, "promo": rng.normal(size=n)}
)
rec_prepped = recipe().step_select_pcmci(
    outcome="sales", tau_max=1, top_n=2, method="parcorr"
).prep(train_data)
explanation = rec_prepped.steps[-1].explain()
print(sorted(explanation))
print(explanation["selected"])
```

**Recipe-method parameters:**

* `outcome` (str): Target variable name.
* `tau_max` (int, default=3): Maximum time lag to consider.
* `pc_alpha` (float, default=0.05): Significance level for conditional independence tests.
* `top_n` (int, default=10): Number of top causal parents to select.
* `method` (str, default='parcorr'): Independence test -- `'parcorr'`, `'gpdc'`, or `'cmi_knn'`.
* `algorithm` (str, default='pcmci'): `'pcmci'` or `'pcmci+'`.
* `verbosity` (int, default=0): Output verbosity.

`return_all_significant`, `min_effect_size`, `include_contemporaneous`, `check_stationarity`, and `stationarity_alpha` are fields on `StepSelectPCMCI`. `step_select_pcmci` does not forward them.

**Effect Size Interpretation:**

* `|effect| > 0.5`: Strong causal effect
* `|effect| > 0.3`: Moderate causal effect
* `|effect| > 0.1`: Weak causal effect

!!! note

    PCMCI requires the `tigramite` package. Install with: `pip install tigramite`

## VARLiNGAM (step_select_varlingam)

VARLiNGAM discovers causal relationships in multivariate time series by leveraging non-Gaussianity to identify causal ordering. Unlike Granger causality, it can discover contemporaneous (instantaneous) causal relationships.

**How it works:**

1. **ICA decomposition**: Uses FastICA to find independent components
2. **Causal ordering**: Finds permutation that makes the unmixing matrix lower triangular
3. **Lagged effects**: Estimates lagged causal coefficients via VAR model
4. **Edge pruning**: Removes weak causal links below threshold

**Best for:** Non-Gaussian time series with instantaneous effects.

**Assumptions:** Non-Gaussianity, linearity, acyclicity, no hidden confounders.

### Basic Usage

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = np.zeros(n)
y[1:] = 0.5 * x1[:-1] + rng.normal(scale=0.4, size=n - 1)
train_data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
rec = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

### With Edge Pruning

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = np.zeros(n)
y[1:] = 0.8 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
rec = recipe().step_select_varlingam(
    outcome="y", lags=1, prune=True, threshold=0.1, top_n=2
)
print(rec.prep(train_data).bake(train_data).columns.tolist())
rec = recipe().step_select_varlingam(outcome="y", lags=1, prune=False, top_n=2)
print(rec.steps[-1].prune)
```

### Accessing Causal Structure

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = np.zeros(n)
y[1:] = 0.6 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
rec_prepped = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2).prep(train_data)
varlingam_step = rec_prepped.steps[-1]
print("Selected features:", varlingam_step.selected_features)
print("Causal ordering:", varlingam_step.causal_order)
```

**Key Parameters:**

* `outcome` (str): Target variable name.
* `lags` (int, default=1): Number of time lags to consider.
* `top_n` (int, default=10): Number of top causal parents to select.
* `prune` (bool, default=True): Prune insignificant edges.
* `threshold` (float, default=0.1): Threshold for pruning edges.

## Granger Causality (step_select_granger)

Tests whether past values of each feature help predict the outcome beyond what the outcome's own history provides.

**How it works:** Compares two models:

1. Restricted: outcome predicted from its own lags only
2. Unrestricted: outcome predicted from its own lags + feature lags

If the unrestricted model is significantly better, the feature Granger-causes the outcome.

**Best for:** Time series data where temporal precedence is a reasonable proxy for causality.

### Basic Usage

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = np.cumsum(rng.normal(size=n))
sales = np.zeros(n)
sales[1:] = 0.5 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame({"sales": sales, "price": x1, "noise": rng.normal(size=n)})
rec = recipe().step_select_granger(outcome="sales", max_lag=2, alpha=0.05)
print(rec.prep(train_data).bake(train_data).columns.tolist())
```

### Bidirectional Testing

`bidirectional=True` is a recipe-method argument. `require_unidirectional` is only a field on `StepSelectGranger`:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.advanced_selection import StepSelectGranger

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
price = np.zeros(n)
price[1:] = 0.4 * x1[:-1] + 0.3 * price[:-1] + rng.normal(scale=0.2, size=n - 1)
train_data = pd.DataFrame({"price": price, "x1": x1, "noise": rng.normal(size=n)})
rec = recipe().step_select_granger(outcome="price", max_lag=2, bidirectional=True)
print(rec.prep(train_data).bake(train_data).columns.tolist())
strict = recipe().add_step(
    StepSelectGranger(
        outcome="price",
        max_lag=2,
        bidirectional=True,
        require_unidirectional=True,
    )
)
print(strict.prep(train_data).bake(train_data).columns.tolist())
```

### Instantaneous Causality

`test_instantaneous` is a `StepSelectGranger` field. The recipe method does not forward it:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.advanced_selection import StepSelectGranger

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
returns = 0.4 * x1 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"returns": returns, "x1": x1, "noise": rng.normal(size=n)})
rec = recipe().add_step(
    StepSelectGranger(outcome="returns", max_lag=2, test_instantaneous=True)
)
print(rec.prep(data).bake(data).columns.tolist())
```

### Optimal Lag Selection

`optimal_lag` and `lag_criterion` are `StepSelectGranger` fields. The recipe method takes `max_lag` instead:

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.advanced_selection import StepSelectGranger

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = np.zeros(n)
y[1:] = 0.5 * x1[:-1] + rng.normal(scale=0.3, size=n - 1)
data = pd.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n)})
for criterion in ("aic", "bic"):
    rec = recipe().add_step(
        StepSelectGranger(outcome="y", max_lag=2, optimal_lag=True, lag_criterion=criterion)
    )
    baked = rec.prep(data).bake(data)
    print(criterion, baked.columns.tolist())
```

### Accessing Detailed Results

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
price = np.cumsum(rng.normal(size=n))
sales = np.zeros(n)
sales[1:] = 0.5 * price[:-1] + rng.normal(scale=0.3, size=n - 1)
train_data = pd.DataFrame({"sales": sales, "price": price, "noise": rng.normal(size=n)})
rec_prepped = recipe().step_select_granger(
    outcome="sales", max_lag=2, bidirectional=True
).prep(train_data)
granger_step = rec_prepped.steps[-1]
print("Selected:", granger_step._selected_features)
print("Forward p-values:", granger_step._pvalues)
print("Reverse p-values:", granger_step._reverse_pvalues)
print("F-statistics:", sorted(granger_step._f_statistics))
print("Causality types:", granger_step._causality_type)
```

**Recipe-method parameters:**

* `outcome` (str): Name of the outcome.
* `max_lag` (int, default=5): Maximum number of lags to test.
* `test` (str, default='ssr_ftest'): `'ssr_ftest'`, `'ssr_chi2test'`, `'lrtest'`, or `'params_ftest'`.
* `alpha` (float, default=0.05): Significance level.
* `bidirectional` (bool, default=False): Also test outcome to feature.

`require_unidirectional`, `test_instantaneous`, `optimal_lag`, `lag_criterion`, and `min_effect_size` are fields on `StepSelectGranger`. `step_select_granger` does not forward them.

## Comparing Causal Methods

| Feature | PCMCI | VARLiNGAM | Granger |
| --- | --- | --- | --- |
| **Handles confounders** | Yes | No | No |
| **Contemporaneous** | Class field | Yes | Class field |
| **Non-linear** | Optional (gpdc) | No | No |
| **Assumptions** | Stationarity, faithfulness | Non-Gaussianity, linearity | Stationarity |
| **Complexity** | O(N * tau^2 * p^2) | O(N * p^3) | O(N * p * L) |
| **Dependencies** | tigramite | sklearn, scipy | statsmodels |

## Complete Example

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
x1 = np.cumsum(rng.normal(size=n))
x2 = rng.normal(size=n)
confounder = np.cumsum(rng.normal(size=n))
x3 = confounder + rng.normal(size=n) * 0.5
y = np.zeros(n)
y[1:] = 0.7 * x1[:-1] + 0.3 * confounder[:-1] + rng.normal(scale=0.5, size=n - 1)
data = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

rec = (
    recipe()
    .step_diff(["y", "x1", "x2", "x3"], lag=1)
    .step_naomit()
    .step_select_granger(outcome="y", max_lag=2, alpha=0.05, bidirectional=True)
)
print(rec.prep(data).bake(data).columns.tolist())
```

## Best Practices

1. **Ensure stationarity** before applying causal methods. Use `step_diff()` or `step_stationary()` first.
2. **Use PCMCI when confounders are suspected** -- it handles spurious correlations from confounders.
3. **Use VARLiNGAM for non-Gaussian data** -- it leverages non-Gaussianity for identification.
4. **Use Granger for quick screening** -- it is fastest and has fewest dependencies.
5. **Combine with supervised methods** -- use causal selection to narrow candidates, then supervised methods for final ranking.

## Next Steps

* [supervised feature selection](supervised_feature_selection.md) -- Supervised feature selection methods
* [genetic algorithm selection](genetic_algorithm_selection.md) -- Genetic algorithm-based feature selection
* [recipes](recipes.md) -- Complete recipe guide
* [time series](time_series.md) -- Time series modeling guide
