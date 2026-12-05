# Chapter 8: A Model Workflow

## Learning Objectives

- Compose preprocessing and modeling into a unified `Workflow`
- Use `add_formula()` for simple formula-based preprocessing
- Use `add_recipe()` for advanced feature engineering pipelines
- Fit, predict, and evaluate using the workflow interface
- Extract intermediate results from a fitted workflow

## Why Workflows?

In Chapter 6, we fitted models directly with `spec.fit(data, formula)`. This works for simple cases, but in practice, modeling involves preprocessing steps that must be applied consistently between training and prediction:

- Normalizing numeric features
- Creating dummy variables from categoricals
- Imputing missing values
- Engineering lag features or polynomial terms

If you handle preprocessing outside the model, you risk applying it inconsistently between training and prediction. A `Workflow` binds preprocessing and modeling into a single object, ensuring that:

1. Preprocessing is fitted only on training data
2. The same transformation is applied to test data during prediction
3. The entire pipeline is a single, composable unit

```mermaid
graph LR
    subgraph "Workflow"
        direction LR
        P[Preprocessor<br/>Formula or Recipe] --> M[Model<br/>ModelSpec + Engine]
    end
    D[Training Data] --> P
    M --> F[Fitted Workflow]
    F --> PR[Predictions]
    style P fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style M fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style F fill:#3D3018,stroke:#FFB454,color:#E6EDF7
```

![Style A: a recipe well and a hexagonal model_spec well curve into a mint workflow card, then an amber fit() card. Ingredients combine, so never fit the estimator alone.](../images/style-a/sa_ch07_workflow_bundle.png)

![Workflow lifecycle: workflow() then add_formula() or add_recipe(), then add_model(), then fit(train), predict(test), and evaluate() -- configuration phase followed by execution phase](../images/ch07_workflow_lifecycle.png)

The same lifecycle reads as a 7-beat teaching sequence (one idea per slide): leak hook → train-only prep → bind a workflow → recipe + model → resample to tune → forecast with intervals → prove it with yardstick. Layout inspired by vault entry `2026-09-12-09` (carousel outline-then-copy), rewritten for this API.

![The modeling story as a 7-beat teaching sequence: Hook, Problem, Shift, System, Tune, Forecast, Proof: Recipe then Workflow then Tune then Forecast](../images/visual_pipeline_carousel.png)

## Creating a Workflow

A workflow is built through method chaining, adding a preprocessor and a model:

```python
import numpy as np
import pandas as pd
from py_rsample.initial_split import initial_time_split
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de = de.drop(columns="country")
de["quarter"] = "Q" + de["date"].dt.quarter.astype(str)   # a categorical predictor

split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()

wf = (
    workflow()
    .add_formula("gas_demand ~ temperature + wind_speed + quarter")
    .add_model(linear_reg())
)
```

This creates an unfitted workflow. No data has been touched. The workflow is a *specification* of what will happen when `fit()` is called.

### Two Preprocessor Paths

A workflow accepts either a formula or a recipe as its preprocessor:

**Formula path** (simple preprocessing):

```python
wf = (
    workflow()
    .add_formula("gas_demand ~ temperature + wind_speed + quarter")
    .add_model(linear_reg())
)
print(wf.spec.model_type)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear_reg</div>

The formula handles basic column selection and automatic dummy encoding of categoricals. This is sufficient when you do not need feature engineering.

**Recipe path** (advanced preprocessing):

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed + quarter")
    .step_normalize(all_numeric_predictors())
    .step_dummy(["quarter"])
)

wf = (
    workflow()
    .add_recipe(rec)
    .add_model(linear_reg())
)
print(type(wf).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Workflow</div>

The recipe path gives you access to the full library of preprocessing steps. Recipes are covered in detail in Chapter 9.

You must choose one or the other --- a workflow cannot have both a formula and a recipe.

![Formula path vs recipe path: formula path offers simple automatic dummy encoding best for tree-based models, recipe path supports multi-step feature engineering with imputation, interaction, and normalization steps best for linear models and SVMs](../images/ch07_recipe_vs_formula.png)

**When to use which:**
- Use a **formula** when your predictors need no transformation beyond automatic dummy encoding. This is common for tree-based models that handle raw numeric and categorical inputs well.
- Use a **recipe** when you need normalization, imputation, feature engineering, dimensionality reduction, or any other data-dependent transformation. This is necessary for linear models, SVMs, and k-NN, which are sensitive to scale differences.

In practice, recipes are more common because most serious modeling projects involve some feature engineering. But formulas keep the code minimal when simplicity is appropriate.

```mermaid
graph TD
    W[workflow] --> |Option A| AF[add_formula<br/>'y ~ x1 + x2']
    W --> |Option B| AR[add_recipe<br/>recipe with steps]
    AF --> AM[add_model]
    AR --> AM
    AM --> FIT[fit]
    style AF fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style AR fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
```

## Fitting a Workflow

Call `.fit()` with the training data:

```python
fit = wf.fit(train)
print(type(fit).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">WorkflowFit</div>

Under the hood, this:
1. Applies the preprocessor (mold or recipe prep/bake) to the training data
2. Passes the processed data to the model engine
3. Returns a `WorkflowFit` object

The `WorkflowFit` stores everything needed for prediction: the fitted engine, the fitted preprocessor (blueprint or prepped recipe), and the original specification.

This is the key advantage of workflows over manual pipelines. The `WorkflowFit` is self-contained --- you can pass it to any function, serialize it, or use it hours later, and it carries all the information needed to produce predictions on new data. No external state is required.

## Making Predictions

```python
predictions = fit.predict(test)
print(predictions.head())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          .pred
0  23553.394226
1  27872.680395
2  30513.288459
3  29924.639516
4  30726.862394</div>


The `predict()` method:
1. Applies the same preprocessor to the test data (forge or recipe bake)
2. Passes the processed test data through the fitted model
3. Returns a DataFrame with the `.pred` column

Column alignment, dummy encoding, and normalization are all handled automatically --- you pass raw test data and get predictions back.

## Evaluating a Workflow

The `evaluate()` method computes metrics on test data in one step:

```python
from py_yardstick.metrics import rmse, mae, r_squared, metric_set

fit = fit.evaluate(test)   # scores the held-out days
outputs, coefficients, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]].round(3))

# The same numbers from a metric set applied to predictions directly
metrics = metric_set(rmse, mae, r_squared)
print(metrics(test["gas_demand"], fit.predict(test)[".pred"]).round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    split     metric         value
1   train       rmse   8938.981791
2   train        mae   6944.094564
5   train  r_squared      0.682088
8    test       rmse  10982.615585
9    test        mae   8430.266036
12   test  r_squared      0.581956
      metric      value
0       rmse  10982.616
1        mae   8430.266
2  r_squared      0.582</div>


This is equivalent to calling `predict()` and then computing metrics manually, but more concise.

## Extracting Outputs

The three-DataFrame pattern works on workflow fits:

```python
outputs, coefficients, stats = fit.extract_outputs()
print(outputs.shape, coefficients.shape, stats.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4018, 12) (7, 11) (31, 6)</div>

The output is identical in structure to what you get from a bare `ModelFit` (Chapter 3). The workflow adds no extra columns; it passes the model's outputs through unchanged.

### Extracting Intermediate Components

You can also extract specific parts of the fitted workflow:

```python
# The formula that was used
formula = fit.extract_formula()
print(formula)

# The preprocessed training data
preprocessed = fit.extract_preprocessed_data(train)
print(preprocessed.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">gas_demand ~ temperature + wind_speed + quarter_Q1 + quarter_Q2 + quarter_Q3 + quarter_Q4
(3214, 8)</div>

## Conformal Predictions

Workflow fits support distribution-free prediction intervals through conformal prediction:

```python
# Conformal prediction intervals at 95% confidence
conformal_preds = fit.conformal_predict(test, alpha=0.05, method="auto", n_jobs=1)
print(conformal_preds[[".pred", ".pred_lower", ".pred_upper"]].head().round(0))
inside = ((test["gas_demand"].to_numpy() >= conformal_preds[".pred_lower"].to_numpy()) &
          (test["gas_demand"].to_numpy() <= conformal_preds[".pred_upper"].to_numpy())).mean()
print(f"share of test days inside the 95% interval: {inside:.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     .pred  .pred_lower  .pred_upper
0  23560.0       5462.0      41753.0
1  27886.0       9710.0      46083.0
2  30521.0      12418.0      48603.0
3  29922.0      11870.0      48083.0
4  30721.0      12618.0      48908.0
share of test days inside the 95% interval: 0.896</div>


![Conformal prediction intervals: distribution-free 95% intervals around point predictions with actual values scattered, most falling within the band](../images/ch07_conformal_intervals.png)

The interval is meant to hold 95 percent of days, yet roughly 90 percent of the test days fall inside it. The intervals are calibrated on the training years, and the test years run at a higher level, so the exchangeability that conformal methods assume is only approximately true for a drifting series. Measure the coverage on held-out days before you trust a nominal level.

Five methods are available: `"split"`, `"cv+"`, `"jackknife+"`, `"enbpi"` (for time series), and `"auto"` (automatic selection).

> **py-tidymodels Extra:** Conformal prediction intervals are not part of R's tidymodels. py-tidymodels provides them natively via the `mapie` library, integrated directly into the workflow interface.

## Model Swapping

![Workflow branching: one shared recipe feeds into three model branches (linear_reg, rand_forest, boost_tree) each producing different RMSE results](../images/ch07_model_branching.png)

The composability of workflows makes model comparison trivial. Change only the model, keep everything else:

```python
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed + quarter")
    .step_normalize(all_numeric_predictors())
    .step_dummy(["quarter"])
)

models = [
    ("Linear", linear_reg()),
    ("Forest", rand_forest(trees=200)),
    ("Boost", boost_tree(trees=200)),
]

for name, model in models:
    wf = workflow().add_recipe(rec).add_model(model)
    fit = wf.fit(train).evaluate(test)
    stats = fit.extract_outputs()[2]
    rmse_val = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]["value"].iloc[0]
    print(f"{name}: test RMSE = {rmse_val:.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Linear: test RMSE = 10983
Forest: test RMSE = 11098
Boost: test RMSE = 12068</div>


All three models receive identically preprocessed data. The only difference is the model engine. The simplest model is not beaten by the flexible ones here: the test window sits at a higher demand level than the training years (Chapter 4), and tree models cannot extrapolate beyond the target values they have seen.

## Nested Fitting

For panel data, workflows support grouped modeling:

```python
# Fit one model per group (the 24-country panel, restricted to three countries here)
three = gas[gas["country"].isin(["Germany", "France", "Italy"])].copy()
three["quarter"] = "Q" + three["date"].dt.quarter.astype(str)
wf_nested = workflow().add_formula("gas_demand ~ temperature + wind_speed + quarter").add_model(linear_reg())
nested_fit = wf_nested.fit_nested(three, group_col="country")
print(type(nested_fit).__name__, sorted(nested_fit.group_fits.keys()))

# Fit one model across all groups
global_fit = wf_nested.fit_global(three, group_col="country")
print(type(global_fit).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NestedWorkflowFit ['France', 'Germany', 'Italy']
WorkflowFit</div>

These are covered in depth in Chapter 44 (Panel Data and Nested Modeling).

## Forecasting

For time series workflows, the `forecast()` method generates future predictions:

```python
from py_parsnip.models.arima_reg import arima_reg

ts_train = train[["date", "gas_demand", "temperature"]]
wf_ts = (
    workflow()
    .add_formula("gas_demand ~ temperature")
    .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=1))
)

fit_ts = wf_ts.fit(ts_train)
future_preds = fit_ts.forecast(horizon=12, new_data=test[["date", "temperature"]].head(12))
print(future_preds.head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date         .pred
date                               
2021-10-20 2021-10-20  32291.150179
2021-10-21 2021-10-21  25680.573969
2021-10-22 2021-10-22  19407.598581</div>

The `forecast()` method automatically generates future dates and handles the time series machinery.

## When to Use Workflows vs. Raw ModelSpec

You might wonder: if `ModelSpec.fit()` already handles formulas, why bother with workflows?

The key differences:
1. **Recipes**: Only workflows support recipe-based preprocessing. If you need normalization, imputation, or feature engineering, you need a workflow.
2. **Composability**: Workflows provide a single object that encapsulates the entire pipeline. This is essential for `fit_resamples()`, `tune_grid()`, and `WorkflowSet`.
3. **Conformal prediction**: The `conformal_predict()` method is available only on `WorkflowFit`; a raw `ModelFit` does not have it.
4. **Nested/global fitting**: `fit_nested()` and `fit_global()` are workflow methods.

For quick exploratory analysis, using `ModelSpec.fit()` directly is fine. For any production workflow or systematic model comparison, always use `Workflow`.

## Workflow Immutability

Like model specifications, unfitted workflows are immutable. Each `.add_*()` call returns a new workflow:

```python
base_wf = workflow().add_formula("gas_demand ~ temperature + wind_speed")

# These create two different workflows; base_wf is unchanged
wf_linear = base_wf.add_model(linear_reg())
wf_forest = base_wf.add_model(rand_forest())
print(base_wf.spec is None, wf_linear.spec.model_type, wf_forest.spec.model_type)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True linear_reg rand_forest</div>

This enables branching: define a base preprocessor once, then create multiple workflows with different models.

> **Coming from R?** The workflow pattern is identical to R's `workflows` package. `add_formula()`, `add_recipe()`, `add_model()`, `fit()`, and `predict()` all behave the same way. The key difference is that py-tidymodels uses method chaining instead of piping.

## Debugging Workflows

When a workflow produces unexpected results, use the extraction methods to inspect intermediate state:

```python
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)

# What formula was resolved?
print(fit.extract_formula())

# What does the preprocessed data look like?
preprocessed = fit.extract_preprocessed_data(train)
print(preprocessed.shape)
print(preprocessed.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">gas_demand ~ temperature + wind_speed + quarter_Q1 + quarter_Q2 + quarter_Q3 + quarter_Q4
(3214, 8)
['date', 'temperature', 'wind_speed', 'gas_demand', 'quarter_Q1', 'quarter_Q2', 'quarter_Q3', 'quarter_Q4']</div>


Common debugging scenarios:
- **Unexpected column count**: Check if dummy encoding created more columns than expected (high-cardinality categoricals)
- **NaN in predictions**: Check if the preprocessed data has NaN values that the model cannot handle
- **Poor performance**: Inspect the preprocessed data to verify that normalization, imputation, and encoding are correct

## Practical Example: Complete Germany Pipeline

```python
# 1. Load and prepare features (de, quarter and month are built above)
de["month"] = de["date"].dt.month

# 2. Split
split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()

# 3. Define recipe
rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed + month + quarter")
    .step_normalize(all_numeric_predictors())
    .step_dummy(["quarter"])
)

# 4. Build and fit workflow
wf = workflow().add_recipe(rec).add_model(boost_tree(trees=300, tree_depth=6))
fit = wf.fit(train).evaluate(test)

# 5. Evaluate
outputs, coefficients, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]].round(3))

# 6. Feature importances (the training fit is far better than the test fit: this boosted model overfits the training years)
print(coefficients.head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    split     metric         value
0   train       rmse   2118.429677
1   train        mae   1469.408866
4   train  r_squared      0.982145
6    test       rmse  11326.724786
7    test        mae   8603.073163
10   test  r_squared      0.555349
      variable  coefficient  std_error  ...   group  ci_0.025  ci_0.975
0   quarter_Q3     0.770183        NaN  ...  global       NaN       NaN
1        month     0.196672        NaN  ...  global       NaN       NaN
2  temperature     0.012403        NaN  ...  global       NaN       NaN
3   quarter_Q2     0.011538        NaN  ...  global       NaN       NaN
4   wind_speed     0.009205        NaN  ...  global       NaN       NaN
5    Intercept     0.000000        NaN  ...  global       NaN       NaN

[6 rows x 11 columns]</div>


## Where sensitivity fits in the workflow

Score the test split before you ask which inputs the predictions depend on. The order is split, fit on the training rows, `evaluate()` on the test split, `sensitivity()` on that same test split, then the story (`ModelStory` and `generate_executive_summary(split="test")`). Raw-path time-series engines raise `NotImplementedError` from `explain_plot`; use `fit.sensitivity(method="pfi")` or `method="pdp"` on those fits. The method picker and a runnable example are in [Where sensitivity fits in the workflow](../quickstart/COMPLETE_WORKFLOW_REFERENCE.md#where-sensitivity-fits-in-the-workflow).

## Summary

Workflows bind preprocessing and modeling into a single, composable unit. Use `add_formula()` for simple column selection and automatic encoding, or `add_recipe()` for advanced feature engineering. The `fit()` / `predict()` / `evaluate()` / `extract_outputs()` interface works identically regardless of the preprocessor or model type. Workflow immutability enables safe branching and model swapping. Conformal prediction intervals, nested fitting, and forecasting extend the workflow for specialized use cases.

## Curated setups

Two in-memory templates build a whole comparison set in one call. They do not serialise the recipe.

```python
from py_workflowsets import core_tabular_workflowset, hybrid_ts_workflowset, list_templates

list_templates()
tabular = core_tabular_workflowset("y ~ .")
hybrid = hybrid_ts_workflowset("y ~ .", date_column="date")
```

Core tabular pairs a predictors-only `step_normalize()` with linear regression, XGBoost, LightGBM, CatBoost, and RuleFit. Hybrid TS lags every numeric column (including the outcome) and then normalises predictors, and fits `lm_boost`, `arima_boost`, `lm_gam`, and `gam_boost`. A missing optional package drops that engine with a warning. The dashboard gallery has the same two setups under **Core tabular** and **Hybrid TS**.

## Expected signs

`add_expected_signs({"price": -1, "income": 1})` stores one sign map on the workflow. After `fit()`, `fit.expected_signs` returns the same map (an empty dict when you never set one). XGBoost, LightGBM, and CatBoost receive those signs as monotone constraints in the column order the recipe produces. A log, square-root, Box-Cox, or Yeo-Johnson of a signed column keeps the sign; an inverse flips it; dummy and interaction columns are left unconstrained and warned. Linear coefficients are not forced: `check_sign_consistency(fit)` reports each variable, the expected sign, the estimate, and whether they agree. The executive summary includes that check when signs were set.

## Forecast arguments

`fit.forecast(horizon=12)` still builds the future window. `h` is the same argument. Pass `new_data` with one row per step (and the same predictors the model was trained on) for both ordinary regression and raw-path series models such as ARIMA. `conf_level=0.95` and `conf_interval=0.95` request the same coverage; `alpha=0.05` is that coverage written as a tail. If you pass more than one and they disagree, `forecast` raises. `actual_data` is stacked in front of the forecast and labeled `.key`: `actual` for the reference rows and `prediction` for the forecast. Leave it out and the result has no `.key` column. A nested fit splits `new_data` and `actual_data` on the group column and forecasts each group.

## Bounding a point prediction

`bound_prediction` truncates numeric `.pred` to `[lower_limit, upper_limit]` and leaves every other column alone. `None` leaves that side open. `Workflow.add_postprocessor(bound_prediction=(lower, upper))` applies the same truncation after `predict`, `conformal_predict`, and `forecast`. `clip` still bounds every numeric prediction column; when both are set, `bound_prediction` owns `.pred`. Round and threshold run after the range adjustment. A second `add_postprocessor` raises `ValueError`. See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import bound_prediction, workflow

raw = pd.DataFrame({".pred": [-1.0, 0.5, 3.0], ".pred_lower": [-2.0, 0.0, 1.0]})
print(bound_prediction(raw, lower_limit=0, upper_limit=2)[".pred"].tolist())
frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [-1.0, 0.0, 4.0, 6.0]})
fit = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg())
    .add_postprocessor(bound_prediction=(0, 2))
    .fit(frame)
)
print(fit.predict(frame)[".pred"].tolist())
```

The frame call returns `[0.0, 0.5, 2.0]`. `.pred_lower` is unchanged. The workflow call returns `[0.0, 1.0, 2.0, 2.0]`.

## Exercises

1. **Formula vs. Recipe**: Create two workflows for the same model: one using `add_formula()` and one using `add_recipe()` (with only `step_dummy()` to match the formula's encoding). Verify that predictions are similar.

2. **Model Branching**: Create a base workflow with a recipe but no model. Then add three different models to create three separate workflows. Fit and evaluate each. Which model performs best?

3. **Extract Components**: Fit a workflow and call `extract_formula()`, `extract_preprocessed_data()`, and `extract_outputs()`. What does each return? How would you use `extract_preprocessed_data()` to debug a preprocessing issue?

4. **Conformal Intervals**: Fit a workflow and generate conformal prediction intervals with `alpha=0.05` and `alpha=0.10`. How do the interval widths compare? What fraction of test observations fall within each interval?

5. **Workflow Reuse**: Define a workflow, fit it on training data, and predict on test data. Then create new test data with the same columns but different values. Does prediction still work? What happens if you add an extra column? Remove a required column?
