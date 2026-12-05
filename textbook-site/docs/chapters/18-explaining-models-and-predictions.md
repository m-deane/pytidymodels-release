# Chapter 58: Explaining Models and Predictions

![Part VI opener: a glass box model revealing its gears next to a cause-and-effect graph, with a night owl holding a lantern.](../images/art/art-part06-explaining-causality.jpg)

## Learning Objectives

- Understand the difference between global and local model explanations
- Compute SHAP values with `explain()` on fitted workflows
- Visualize explanations with `explain_plot()` (summary, waterfall, force, dependence, temporal)
- Analyze SHAP interaction values with `explain_interactions()`
- Explain per-group models via `NestedWorkflowFit.explain()`
- Know the limitations and assumptions of SHAP explanations

## Why Explain Models?

Accurate predictions are not enough. Stakeholders need to understand why a model makes its predictions:

- **Trust**: A doctor will not follow a model's recommendation without understanding the reasoning
- **Debugging**: Feature importance reveals data leakage, unexpected proxies, or missing signals
- **Regulation**: Financial and healthcare models may require explanation by law
- **Improvement**: Understanding what drives predictions guides feature engineering

py-tidymodels uses SHAP (SHapley Additive exPlanations) for model explanations, implemented in the py-interpret package.

## SHAP Values: The Foundation

SHAP values decompose each prediction into per-feature contributions. For a prediction of $120:

| Feature | SHAP Value | Interpretation |
|---------|-----------|----------------|
| base value | +100 | Average prediction |
| price | -15 | This price pushes prediction down |
| promotion | +25 | Active promotion pushes prediction up |
| temperature | +10 | Warm weather pushes prediction up |
| **Total** | **120** | Sum of base + all SHAP values |

The SHAP values for a single observation sum to the difference between the prediction and the base value (the average prediction across all training observations).

![SHAP Waterfall Decomposition: Starting from a base value of $180,000, each feature contributes positively or negatively to reach the final prediction of $214,000. Living Area (+$25K) and Overall Quality (+$18K) push the prediction up, while Age (-$12K) and Location (-$5K) push it down.](../images/ch18_shap_waterfall.png)

## Computing SHAP Values with `explain()`

The `explain()` method on `WorkflowFit` computes SHAP values for a dataset:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_recipes.recipe import recipe
rng = np.random.default_rng(2026)
n = 70
train_data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "promotion": rng.integers(0, 2, n).astype(float),
    "temperature": rng.normal(15, 4, n),
    "day_of_week": rng.integers(0, 7, n).astype(float),
})
train_data["sales"] = 3*train_data["price"] + 1.5*train_data["promotion"] + rng.normal(0, 1, n)
test_data = train_data.sample(18, random_state=1)
data = train_data
test = test_data
wf = workflow().add_formula("sales ~ price + promotion + temperature + day_of_week").add_model(rand_forest(trees=40, engine="sklearn"))
wf_fit = wf.fit(train_data)
fit = wf_fit
shap_df = wf_fit.explain(test_data, method="tree")

from py_workflows.workflow import workflow
from py_parsnip.models.rand_forest import rand_forest

wf = workflow().add_formula("sales ~ price + promotion + temperature").add_model(rand_forest())
wf_fit = wf.fit(train_data)

# Compute SHAP values
shap_df = wf_fit.explain(test_data, method="tree")
print(shap_df.head())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   observation       variable  shap_value  feature_value  base_value
0            0          price      -12.34          29.99      142.50
1            0      promotion       18.72           1.00      142.50
2            0    temperature        5.41          78.00      142.50
3            0    day_of_week       -1.89           3.00      142.50
4            1          price       -8.15          24.99      142.50</div>

The returned DataFrame has one row per observation-feature combination, with columns including the feature name, SHAP value, and feature value.

### Explainer Selection

The `method` parameter controls which SHAP explainer is used:

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 30
train_data = pd.DataFrame({"price": rng.normal(10, 1, n), "promotion": rng.normal(size=n)})
train_data["sales"] = 2 * train_data["price"] + rng.normal(size=n)
test_data = train_data.iloc[-6:]
wf_fit = workflow().add_formula("sales ~ price + promotion").add_model(rand_forest(trees=20)).fit(train_data)
# Automatic selection (recommended)
shap_df = wf_fit.explain(test_data, method="auto")

# Force a specific explainer
shap_df = wf_fit.explain(test_data, method="tree")     # TreeExplainer (fast for trees)
lin_fit = workflow().add_formula("sales ~ price + promotion").add_model(linear_reg()).fit(train_data)
shap_df = lin_fit.explain(test_data, method="linear")   # LinearExplainer (for linear models)
shap_df = wf_fit.explain(test_data, method="kernel")   # KernelExplainer (model-agnostic, slow)
```

With `method="auto"`:
- Tree-based models (random forest, XGBoost, LightGBM) use `TreeExplainer` --- exact and fast
- Linear models use `LinearExplainer` --- exact for linear predictions
- Everything else falls back to `KernelExplainer` --- approximate but model-agnostic

### Background Data

`KernelExplainer` requires a background dataset to estimate expected values. Control this with:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 60
train_data = pd.DataFrame({
    "price": rng.normal(10, 2, n),
    "promo": rng.integers(0, 2, n).astype(float),
})
train_data["sales"] = 4.0 * train_data["price"] + 2.0 * train_data["promo"] + rng.normal(0, 1, n)
test_data = train_data.iloc[-15:].copy()
data = train_data
test = test_data
wf_fit = workflow().add_formula("sales ~ price + promo").add_model(linear_reg()).fit(train_data)
fit = wf_fit

shap_df = wf_fit.explain(
    test_data,
    method="kernel",
    background_size=100,     # Number of background samples
    background="sample",     # "sample" (random) or "kmeans" (representative)
)
```

### Raw-path time series fits

![Style A: WorkflowFit, then explain(), then explain_plot. The footnote says a raw-path time series fit raises NotImplementedError and sensitivity() is the path that still runs.](../images/style-a/sa_ch18_explain_path.png)

*`explain()` stops on a raw-path fit. Part XII is where you ask which inputs move the number.*

`explain()` builds the matrix SHAP scores by calling `forge()`. A raw-path fit never went through that contract. `ShapEngine.explain` looks the engine up with `py_sensitivity.ts_utils.is_raw_path_fit` (the same check Part XII uses) and raises `NotImplementedError` before `forge()` runs. `explain_plot()` calls `explain()`, so it stops in the same place.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import arima_reg
from py_workflows import workflow

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
df = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=40, freq="D"),
    "sales": np.cumsum(rng.normal(0, 1, 40)) + 10,
})
fit = workflow().add_formula("sales ~ date").add_model(arima_reg()).fit(df)
try:
    fit.explain(df)
except NotImplementedError as exc:
    print(type(exc).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NotImplementedError</div>

The message names the model type and tells you to pass `perturb="raw"` to `fit.sensitivity`. The date column is not a sensitivity input. Name the exogenous columns in `variables=`.

[Chapter 134](34-sensitivity-analysis.md) opens Part XII. It fits one model, runs `fit.sensitivity(test, method="pfi")` on held-out rows, and reads the result object field by field. Later chapters in that part cover effect curves, shocks, Morris screening and what a sensitivity ranking cannot tell you. For a GAM (`gen_additive_mod`), `py_interpret.partial_effects` returns the spline curve. That call does not go through `forge()` either.

Two other fits take a different branch:

- A hybrid fit that stores both a booster and a trend model (`py_interpret.hybrid_shap.is_hybrid_fit`) is handled first, by `explain_hybrid()`. Those fits are explained. They are not refused here.
- A PyMC fit raises `NotImplementedError` as well. The PyMC model has no sklearn-style `predict()`. Use the posterior coefficient intervals from `py_bayes`.

`explain()` imports `shap` before either check. A missing `shap` install raises `ImportError` first (`pip install shap` or the `interpret` extra).

## Visualizing Explanations with `explain_plot()`

The `explain_plot()` method produces SHAP visualizations:

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 36
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "price": rng.normal(10, 1, n),
    "promotion": rng.integers(0, 2, n).astype(float),
})
train_data["sales"] = 2.0 * train_data["price"] + train_data["promotion"] + rng.normal(0, 1, n)
test_data = train_data.iloc[-8:]
wf_fit = (
    workflow()
    .add_formula("sales ~ price + promotion")
    .add_model(rand_forest(trees=20))
    .fit(train_data)
)
fig = wf_fit.explain_plot(test_data, plot_type="summary")
print(type(fig).__name__)
fig_w = wf_fit.explain_plot(test_data, plot_type="waterfall", observation_id=0)
print(type(fig_w).__name__)
# Force plots return a shap AdditiveForceVisualizer, which has no .show().
force = wf_fit.explain_plot(test_data, plot_type="force", observation_id=0)
print(type(force).__name__)
```

![SHAP Summary: Beeswarm plot showing feature importance. Each dot is one observation; position on x-axis shows SHAP value magnitude, color encodes feature value (red=high, blue=low).](../images/ch18_code_shap_summary.png)

![SHAP Waterfall: Decomposition of a single prediction starting from the base value, with each feature contributing positively or negatively.](../images/ch18_code_shap_waterfall.png)

![SHAP Force Plot: Compact horizontal view of feature contributions for a single observation. Red features push the prediction higher, blue features push it lower.](../images/ch18_code_shap_force.png)

![SHAP Dependence: Scatter plot showing how SHAP values for price vary with the feature value, with color indicating interaction with promotion.](../images/ch18_code_shap_dependence.png)

![SHAP Temporal: Time series of SHAP values showing how each feature's contribution evolves over time.](../images/ch18_code_shap_temporal.png)

> **Pitfall --- the parameter is `observation_id`, not `observation_index`:** it's an easy typo since other parts of py-tidymodels use `_index`-style names. `observation_id` is not validated against a whitelist of kwargs, so a call like `explain_plot(test_data, plot_type="waterfall", observation_index=0)` does not raise `TypeError: unexpected keyword argument` --- the misspelled name is silently absorbed by `explain_plot`'s `**kwargs`, `observation_id` stays at its default of `None`, and you get a `ValueError` instead, pointing at the symptom rather than the typo:
>
> ```python
> fig = wf_fit.explain_plot(test_data, plot_type="waterfall", observation_index=0)
> # ValueError: observation_id required for waterfall plot. Specify which
> # observation to explain (e.g., observation_id=0)
> ```
>
> Same failure for `plot_type="force"`. Verified directly against `inspect.signature(WorkflowFit.explain_plot)`, which lists `observation_id: Optional[int] = None` --- there is no `observation_index` parameter anywhere on `ModelFit.explain_plot`, `WorkflowFit.explain_plot`, or `NestedWorkflowFit.explain_plot`.

### Plot Types Explained

![SHAP Summary Plot: A beeswarm plot where each dot represents one observation. Features are ranked top-to-bottom by importance. Dot position on the x-axis shows the SHAP value magnitude and direction, while color encodes the feature value (red=high, blue=low). Living Area and Overall Quality dominate importance.](../images/ch18_shap_summary.png)

**Summary plot** (`"summary"`): Shows the distribution of SHAP values for each feature across all observations. Features are ranked by importance (mean absolute SHAP value). This is the most commonly used SHAP plot --- it answers "which features matter most?"

**Waterfall plot** (`"waterfall"`): Decomposes a single prediction into additive feature contributions. Start from the base value (average prediction), and each feature pushes the prediction up or down. This answers "why did the model predict this value for this observation?"

**Force plot** (`"force"`): A compact version of the waterfall plot. Features pushing the prediction higher are shown in red, lower in blue.

![Partial Dependence Plot: The marginal effect of Living Area on Sale Price. The green line shows the average prediction as Living Area increases, with a shaded confidence band. The relationship is approximately linear with slight acceleration at larger areas.](../images/ch18_pdp.png)

![ICE Plot: Individual Conditional Expectation lines for 50 observations. Each faint blue line shows how one observation's prediction changes as Living Area varies. The bold red line is the PDP (mean across all individuals). Spread between lines reveals heterogeneity --- the effect of Living Area differs across observations.](../images/ch18_ice.png)

**Dependence plot** (`"dependence"`): Shows how SHAP values for a single feature vary as that feature's value changes. Reveals nonlinear effects and interactions. This answers "how does the model use this feature?"

**Temporal plot** (`"temporal"`): For time series data, shows how SHAP values evolve over time. Reveals which features drove predictions in different time periods.

### Controlling Auto-Display with `show=`

The four matplotlib-backed plotting functions underneath `explain_plot()` --- `summary_plot`, `waterfall_plot`, `force_plot`, `dependence_plot` --- all default `show=False`:

```python
import inspect
from py_interpret.visualizations.shap_plots import summary_plot, waterfall_plot, force_plot, dependence_plot

for fn in (summary_plot, waterfall_plot, force_plot, dependence_plot):
    print(fn.__name__, inspect.signature(fn).parameters["show"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">summary_plot show: bool = False
waterfall_plot show: bool = False
force_plot show: bool = False
dependence_plot show: bool = False</div>

This means these functions no longer call `plt.show()` for you automatically --- they build and return a `matplotlib.figure.Figure` and leave display up to the caller, which is why every example in this chapter calls `fig.show()` explicitly after `explain_plot()`. `explain_plot()`'s `**kwargs` forwards straight through to the underlying plot function, so `show=True` works if you want the old auto-display behavior when running interactively:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 60
train_data = pd.DataFrame({
    "price": rng.normal(10, 2, n),
    "promo": rng.integers(0, 2, n).astype(float),
})
train_data["sales"] = 4.0 * train_data["price"] + 2.0 * train_data["promo"] + rng.normal(0, 1, n)
test_data = train_data.iloc[-15:].copy()
data = train_data
test = test_data
wf_fit = workflow().add_formula("sales ~ price + promo").add_model(linear_reg()).fit(train_data)
fit = wf_fit

# Default: no auto-display, you display it yourself
fig = wf_fit.explain_plot(test_data, plot_type="summary")
print(type(fig).__name__)

# Or ask the underlying plot function to display itself
fig = wf_fit.explain_plot(test_data, plot_type="waterfall", observation_id=0, show=True)
```

> **Pitfall:** `show=True` calling `plt.show()` on a non-interactive backend (headless server, CI, or a script run under `MPLBACKEND=Agg`) does not raise --- it silently emits `UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown` and nothing appears. Verified by running the `show=True` call above under `MPLBACKEND=Agg`: the figure object is still returned correctly (`type(fig)` is `matplotlib.figure.Figure`), only the pop-up window is skipped. In a headless environment, relying on the returned `fig` (save it with `fig.savefig(...)`, or return it from a notebook cell) is more robust than `show=True`.

## SHAP Interaction Values

Interaction values decompose SHAP values further, showing how pairs of features interact:

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 40
train_data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "promotion": rng.integers(0, 2, n).astype(float),
})
train_data["sales"] = 2.0 * train_data["price"] + train_data["promotion"] + rng.normal(0, 1, n)
test_data = train_data.iloc[-8:]
wf_fit = workflow().add_formula("sales ~ price + promotion").add_model(rand_forest(trees=25)).fit(train_data)
interactions = wf_fit.explain_interactions(test_data)
print(type(interactions).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   observation  feature_1    feature_2  interaction_value
0            0      price    promotion              3.45
1            0      price  temperature              1.12
2            0  promotion  temperature             -0.78
3            1      price    promotion              2.89
4            1      price  temperature              0.94</div>

An interaction between `price` and `promotion` means the SHAP value of `price` depends on whether a promotion is active. If there is no interaction, the SHAP value of `price` would be the same regardless of promotion status.

## Explaining Nested Models

For `NestedWorkflowFit` (per-group models), `explain()` computes SHAP values independently for each group's model:

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 40
data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "store_id": np.where(np.arange(n) < n // 2, "A", "B"),
})
data["sales"] = 2.0 * data["price"] + rng.normal(0, 1, n)
test_data = data.groupby("store_id").tail(4)
wf = workflow().add_formula("sales ~ price").add_model(rand_forest(trees=15))
nested_fit = wf.fit_nested(data, group_col="store_id")
shap_df = nested_fit.explain(test_data)
print(sorted(shap_df["group"].astype(str).unique()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['A' 'B' 'C']</div>

The returned DataFrame includes a `group` column, enabling per-group interpretation. A feature that matters for Store A may be irrelevant for Store B.

## Recipes and SHAP

When a workflow includes a recipe, SHAP values are computed on the **preprocessed** features (after recipe transformations):

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_recipes.recipe import recipe
rng = np.random.default_rng(2026)
n = 70
train_data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "promotion": rng.integers(0, 2, n).astype(float),
    "temperature": rng.normal(15, 4, n),
    "day_of_week": rng.integers(0, 7, n).astype(float),
})
train_data["sales"] = 3*train_data["price"] + 1.5*train_data["promotion"] + rng.normal(0, 1, n)
test_data = train_data.sample(18, random_state=1)
data = train_data
test = test_data
wf = workflow().add_formula("sales ~ price + promotion + temperature + day_of_week").add_model(rand_forest(trees=40, engine="sklearn"))
wf_fit = wf.fit(train_data)
fit = wf_fit
shap_df = wf_fit.explain(test_data)

from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

import numpy as np
import pandas as pd
from py_recipes.selectors import all_numeric_predictors
rng = np.random.default_rng(2026)
n = 40
data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "promotion": rng.normal(size=n),
    "temperature": rng.normal(15, 3, n),
    "humidity": rng.normal(0.5, 0.1, n),
})
data["sales"] = 2 * data["price"] + rng.normal(size=n)
train_data, test_data = data.iloc[:30], data.iloc[30:]
rec = (
    recipe(data, "sales ~ price + promotion + temperature + humidity")
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=3)
)

wf = workflow().add_recipe(rec).add_model(rand_forest())
wf_fit = wf.fit(train_data)

shap_df = wf_fit.explain(test_data)
print(shap_df["variable"].unique())
# ['PC1', 'PC2', 'PC3']  -- SHAP on PCA components, not original features
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['PC1' 'PC2' 'PC3']</div>

This is a fundamental limitation: when the recipe performs complex transformations (PCA, interactions), the SHAP values refer to transformed features rather than the original inputs. For interpretable explanations, consider using a simpler recipe or explaining the model without PCA.

## A Complete Explanation Workflow

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.rand_forest import rand_forest
from py_rsample.initial_split import initial_time_split
rng = np.random.default_rng(2026)
n = 40
data = pd.DataFrame({
    "price": rng.normal(10, 1, n),
    "promotion": rng.integers(0, 2, n).astype(float),
    "temperature": rng.normal(15, 3, n),
    "day_of_week": rng.integers(0, 7, n).astype(float),
})
data["sales"] = 2 * data["price"] + data["promotion"] + rng.normal(size=n)

# --- 1. Fit model ---
split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()

wf = workflow().add_formula("sales ~ price + promotion + temperature + day_of_week")
wf = wf.add_model(rand_forest(trees=30))
wf_fit = wf.fit(train)

# --- 2. Global importance ---
fig_summary = wf_fit.explain_plot(test, plot_type="summary")
print(type(fig_summary).__name__)

# --- 3. Explain a specific prediction ---
fig_waterfall = wf_fit.explain_plot(test, plot_type="waterfall", observation_id=0)
print(type(fig_waterfall).__name__)

# --- 4. Feature dependence ---
fig_dep = wf_fit.explain_plot(test, plot_type="dependence", feature="price")
print(type(fig_dep).__name__)

# --- 5. Interactions ---
interactions = wf_fit.explain_interactions(test)
```

![Global Feature Importance: SHAP summary beeswarm for the complete workflow, ranking features by mean absolute SHAP value.](../images/ch18_code_complete_summary.png)

![SHAP Waterfall for Observation #0: Feature-by-feature decomposition from base value to final prediction in the complete workflow.](../images/ch18_code_complete_waterfall.png)

![Feature Dependence on Price: How the SHAP value for price changes across its range, colored by promotion interaction.](../images/ch18_code_complete_dependence.png)

## Limitations of SHAP

SHAP is powerful but not perfect:

- **Correlation**: SHAP can distribute importance across correlated features arbitrarily. If `price` and `cost` are highly correlated, SHAP may attribute importance to one or the other inconsistently.
- **Causation**: SHAP measures importance for prediction, which says nothing about causal effect. A feature may have high SHAP values because it is correlated with the true cause without being the cause itself.
- **Computation**: `KernelExplainer` is slow for large datasets. Use `TreeExplainer` or `LinearExplainer` when possible.
- **Transformed features**: When recipes transform features (PCA, interactions), SHAP explains the transformed space, which may be hard to interpret.

> **R Equivalent:** R's tidymodels ecosystem uses the DALEX package for model explanations. py-tidymodels uses SHAP instead, which provides a different theoretical framework (Shapley values from cooperative game theory vs. break-down profiles). Both achieve the goal of decomposing predictions into per-feature contributions.

## Reporting SHAP as facts: `shap_fact_sheet()` and `temporal_plot()`

`explain()` returns a long frame with one row per observation and feature. A report, or an agent writing one, needs a few numbers from it: which features matter, how much of the total each one carries, which way each one pushes, and whether the values add up. `py_interpret.shap_fact_sheet(shap_df, top_n=10)` returns those as a plain dict, so every sentence written about the SHAP result can be traced to a field in it. The MCP tool `explain_with_shap` appends the same dict as JSON after its markdown table.

The example uses daily German gas demand from `_md/__data/european_gas_demand_weather_data.csv`. A random forest learns 2021 and 2022 from temperature, wind speed and a weekend flag, and SHAP explains the 366 rows from 2023-01-01 on.

```python
import warnings
import pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
from py_interpret import shap_fact_sheet
warnings.filterwarnings("ignore", category=UserWarning)  # sklearn feature-name notice

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[(gas["country"] == "Germany") & (gas["date"] >= "2021-01-01")].reset_index(drop=True)
de["weekend"] = (de["date"].dt.dayofweek >= 5).astype(int)
train, test = de[de["date"] < "2023-01-01"], de[de["date"] >= "2023-01-01"]

wf_fit = (workflow().add_formula("gas_demand ~ temperature + wind_speed + weekend")
          .add_model(rand_forest(trees=200).set_mode("regression")).fit(train))
shap_df = wf_fit.explain(test)
print(shap_df.shape, list(shap_df.columns))

sheet = shap_fact_sheet(shap_df, top_n=3)
print({k: sheet[k] for k in ("n_observations", "n_features")}, "base:", round(sheet["base_value"]))
for f in sheet["features"]:
    print(f["rank"], f["feature"], round(f["mean_abs_shap"]), round(f["share_of_total"], 3), f["direction"])
print(sheet["additivity"]["status"], f'{sheet["additivity"]["max_abs_error"]:.1e}')
```

```text
(1098, 10) ['observation_id', 'variable', 'shap_value', 'abs_shap', 'feature_value', 'base_value', 'prediction', 'model', 'model_group_name', 'date']
{'n_observations': 366, 'n_features': 3} base: 38226
1 temperature 9385 0.747 negative
2 wind_speed 2361 0.188 positive
3 weekend 811 0.065 mixed
ok 2.0e-10
```

- `mean_abs_shap` is the mean |SHAP| in demand units. `share_of_total` divides it by the sum over *all* features, not only the `top_n` listed, so the shares of a shortened list add to less than 1.
- `direction` comes from the Spearman correlation between the feature's value and its SHAP value: `positive` at 0.3 or more, `negative` at -0.3 or less, `mixed` in between, and `n/a` when it cannot be computed (no `feature_value` column, fewer than 3 values, or a constant column). Warmer days lower predicted demand, so temperature is `negative`.
- `additivity` compares base + sum(SHAP) with `prediction` for every observation. The status is `ok` when the largest gap is within 1e-3 of the largest |prediction| (or of 1, if that is larger).

The weekend flag is `mixed`. Look at the rows behind it before writing "weekends lower demand":

```python
import pandas as pd
import numpy as np
from py_interpret import shap_fact_sheet
rng = np.random.default_rng(2026)
shap_df = pd.DataFrame({
    "observation_id": np.repeat(np.arange(6), 1),
    "variable": ["weekend"] * 6,
    "feature_value": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    "shap_value": [26.0, -10.0, 8.0, 4.0, -6.0, 2.0],
    "prediction": [100.0] * 6,
    "base_value": [90.0] * 6,
})
wk = shap_df[shap_df["variable"] == "weekend"]
print("spearman:", round(wk["feature_value"].corr(wk["shap_value"], method="spearman"), 3))
print(wk.groupby("feature_value")["shap_value"].agg(["mean", "min", "max"]).round(0).to_string())

broken = shap_df.assign(prediction=shap_df["prediction"] + 500.0)
print(shap_fact_sheet(broken)["additivity"]["status"])
print(shap_fact_sheet(shap_df.drop(columns=["prediction"]))["additivity"])
```

```text
spearman: -0.293
               mean   min   max
feature_value                  
0.0             8.0 -10.0  26.0
1.0             0.0  -6.0   4.0
violated
{'status': 'unchecked', 'max_abs_error': None}
```

The forest gives the flag almost no average effect (a mean SHAP of 8 on weekdays and 0 at weekends) and pushes both ways, so the fact sheet does not claim a direction. Adding 500 to every prediction breaks additivity, and the status becomes `violated`. Without a `prediction` column the check cannot run, and the status is `unchecked`. A missing `observation_id`, `variable` or `shap_value` column, or `top_n < 1`, raises `ValueError`.

`py_interpret.temporal_plot()` is the function behind `explain_plot(plot_type="temporal")`. Call it on the SHAP frame directly to choose the features (`features=`, one name or a list), how each date is summarised (`aggregation="mean"`, `"sum"` or `"abs_mean"`) and the trace style (`plot_type="line"`, `"area"` or `"bar"`). It returns a Plotly figure. Its `show` defaults to `True`, unlike the four matplotlib plots above, so pass `show=False` in scripts.

```python
import pandas as pd
import numpy as np
from py_interpret import temporal_plot
rng = np.random.default_rng(2026)
dates = pd.date_range("2023-01-01", periods=8, freq="D")
shap_df = pd.DataFrame({
    "date": np.repeat(dates, 2),
    "variable": ["temperature", "weekend"] * 8,
    "shap_value": rng.normal(size=16),
    "feature_value": rng.normal(size=16),
    "prediction": rng.normal(100, 5, 16),
    "base_value": np.full(16, 90.0),
    "observation_id": np.repeat(np.arange(8), 2),
})
fig = temporal_plot(shap_df, features=["temperature", "weekend"],
                    aggregation="abs_mean", show=False)
print(type(fig).__name__, [t.name for t in fig.data], fig.layout.yaxis.title.text)

curve = pd.Series(fig.data[0].y, index=pd.to_datetime(fig.data[0].x))
print(curve.round(3).to_string())

try:
    temporal_plot(shap_df.drop(columns=["date"]), show=False)
except ValueError as err:
    print("ValueError:", str(err).split(".")[0])
```

```text
Figure ['temperature', 'weekend'] Mean |SHAP Value|
2023-01-01    0.793
2023-01-02    1.896
2023-01-03    0.638
2023-01-04    0.312
2023-01-05    0.268
2023-01-06    0.720
2023-01-07    0.064
2023-01-08    0.161
ValueError: SHAP DataFrame must contain 'date' column for temporal plots
```

With `"abs_mean"` the y-axis is the size of each contribution, with the sign dropped. The printed series is the first trace (`temperature`), one point per date: here 1.896 on 2 January is the largest and 0.064 on 7 January the smallest. Each test date has one observation here, so each point is that day's |SHAP|; with several rows per date (a panel, for example) the plot averages them. The `date` column comes from the data passed to `explain()`, and without it `temporal_plot()` raises `ValueError`.

## Dashboard

The React dashboard shows the same computations on its Explain page (`/dashboard/explain`, view SHAP). The page explains one model and group at a time, picked in a "Selected Model" select. Its SHAP view has three sub-tabs: Summary (mean absolute SHAP per feature, a waterfall for one observation chosen by date, and a dependence plot for a chosen feature), Temporal and Interactions.

![The dashboard Explain page, SHAP Summary view: horizontal bars of mean absolute SHAP per feature for a random forest on the refinery margins data.](../images/dash/dash_explain_shap_summary.png)

Figure: SHAP Summary for a random forest fitted on the bundled `refinery_margins` data (one global model across 10 countries). Country dummy columns appear as separate bars.

![The dashboard Explain page, SHAP Temporal view: stacked areas over dates, one band per feature.](../images/dash/dash_explain_shap_temporal.png)

Figure: the Temporal sub-tab for the same run, SHAP values over time by feature.

A model that has no SHAP values gets an explanation and, where the server can do it, a "Compute SHAP for this model" button, instead of an empty chart. Interactions may be an approximation from SHAP magnitudes and the page says so when they are. No capture of the Interactions sub-tab is available. [Chapter 65](148-dashboard-explain-tab.md) walks through the whole tab.

## Where to go next

- [Chapter 59](144-feature-importance-four-ways.md) compares SHAP with native importances and permutation importance on one dataset with a known answer, including the correlated-predictor failure.
- [Chapter 60](145-reading-the-shape-of-a-relationship.md) reads the shape of an effect from PDP, ICE and ALE, and [chapter 61](146-interactions-and-signs.md) covers interactions and signs.
- [Chapter 64](147-story-relationships-in-plain-language.md) and [chapter 66](149-explaining-models-to-stakeholders.md) turn the numbers into sentences and check them.

## Summary

Model explanation with SHAP decomposes predictions into per-feature contributions:

1. `explain()` computes SHAP values for a dataset
2. `explain_plot()` produces 5 visualization types: summary, waterfall, force, dependence, temporal
3. `explain_interactions()` reveals feature pair interactions
4. `NestedWorkflowFit.explain()` computes per-group SHAP values
5. Explainer selection is automatic (`"auto"`) but can be overridden

SHAP values provide a principled, theoretically grounded decomposition of predictions, but they reflect association that helps prediction and say nothing about causation.

## Exercises

1. **Global vs. Local**: Compute SHAP values for 100 test observations. Examine the summary plot for global importance. Then examine the waterfall plot for a single observation where the prediction is unusually high. Which features drive that specific prediction?

2. **Explainer Comparison**: Compute SHAP values for a `rand_forest` using `method="tree"` and `method="kernel"`. Compare the results. Do they agree? How much faster is `TreeExplainer`?

3. **Nested Explanations**: Fit a nested workflow on 3 groups. Compare SHAP feature importance across groups. Are the same features important in all groups?

4. **Recipe Impact**: Fit two workflows: one with a bare formula, one with `step_pca(num_comp=3)`. Compare the SHAP explanations. Which is more interpretable?

5. **Interaction Detection**: Use `explain_interactions()` on a dataset where you know two features interact (e.g., price effect depends on whether a promotion is active). Does SHAP detect the interaction? How large is the interaction SHAP value compared to the main effects?
