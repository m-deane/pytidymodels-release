# Chapter 84: Experiment Tracking with MLflow

![Concept visual: a shelf of tagged experiment flasks, one promoted onto a pedestal, with an archive drawer and a lab-coat owl.](../images/art/concept-ch29-experiment-tracking.jpg)

## Learning Objectives

- Track experiments and model runs systematically with MLflow
- Save and load py-tidymodels models using a custom MLflow flavor
- Register models and manage version lifecycles (dev, staging, production)
- Compare model versions with automatic metric computation
- Generate model cards for documentation and governance
- Monitor production predictions and detect data drift

## 29.1 Why Experiment Tracking Matters

Machine learning development is iterative. You try different features, model types, hyperparameters, and preprocessing strategies. Without systematic tracking, it becomes impossible to answer basic questions: Which configuration produced the best result? What hyperparameters did that model use? Can we reproduce the result from three weeks ago?

> **py-tidymodels Extra:** The `py_mlflow` package integrates py-tidymodels with MLflow, providing a custom serialization flavor, model registry utilities, deployment helpers, and production monitoring. Install with `pip install mlflow`.

Without MLflow or a similar system, teams often resort to spreadsheets, naming conventions like `model_v3_final_FINAL2.pkl`, or ad-hoc notes. This breaks down quickly as the number of experiments grows, team members change, and production models need auditing.

MLflow provides four core capabilities that `py_mlflow` uses:

1. **Tracking**: Log parameters, metrics, and artifacts for each experiment run
2. **Models**: Save and load models in a standardized format
3. **Registry**: Version models and manage their lifecycle
4. **Serving**: Deploy models for inference

You can view tracked experiments through the MLflow UI by running `mlflow ui` in a terminal and opening `http://localhost:5000`.

![Experiment Tracking: Hyperparameter-Metric Relationships](../images/ch29_experiment_tracking.png)

The three-panel scatter plot shows how each hyperparameter (number of trees, tree depth, learning rate) relates to the target metric (RMSE) across 20 experiment runs. Color encodes RMSE --- green points are low-error configurations. These plots help identify which hyperparameters have the strongest influence on model performance and where the optimal region lies.

## 29.2 The Custom py-tidymodels Flavor

MLflow uses "flavors" to support different ML frameworks. The `py_mlflow` package registers a custom `py_tidymodels` flavor that handles `ModelFit`, `WorkflowFit`, and `NestedWorkflowFit` objects, including their blueprints.

The examples in this chapter share one small synthetic sales table. Run this block first. It points MLflow at a local SQLite store, so the registry calls below have somewhere to write.

```python
import numpy as np
import pandas as pd
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # local tracking store and model registry
rng = np.random.default_rng(42)


def make_sales(n, start, temp_mean=68, promo_rate=0.3):
    date = pd.date_range(start, periods=n, freq="D")
    temperature = rng.normal(temp_mean, 10, n)
    promotion = (rng.random(n) < promo_rate).astype(int)
    sales = 40 + 1.2 * temperature + 25 * promotion + rng.normal(0, 6, n)
    return pd.DataFrame({
        "date": date, "sales": sales.round(2), "temperature": temperature.round(1),
        "promotion": promotion, "day_of_week": date.day_name(),
        "store": rng.choice(["A", "B"], n),
    })


data = make_sales(500, "2022-01-01")
data.to_csv("sales_data.csv", index=False)
train_data, test_data = data.iloc[:400].copy(), data.iloc[400:].copy()
test_df, training_data = test_data, train_data
# a later batch whose temperature and promotion mix have moved
new_data = make_sales(60, "2024-01-15", temp_mean=78, promo_rate=0.55)
production_data = new_data
```

### Saving Models

```python
from py_mlflow import save_model
from py_parsnip.models.linear_reg import linear_reg
from py_workflows.workflow import workflow

fit = (
    workflow()
    .add_formula("sales ~ temperature + promotion + day_of_week")
    .add_model(linear_reg())
    .fit(train_data)
)

# Basic save
save_model(fit, "models/sales_model")

# Save with signature inference and registry
save_model(
    fit,
    path="models/sales_model",
    signature="auto",                        # Infer input/output schema
    input_example=train_data.head(5),        # Example for documentation
    registered_model_name="SalesForecaster",  # Register in Model Registry
    metadata={"team": "forecasting", "version": "v1.2"}
)
```

The `save_model()` function signature:

```python
save_model(
    model,                    # ModelFit, WorkflowFit, or NestedWorkflowFit
    path,                     # Directory path for artifacts
    conda_env=None,           # Conda environment spec (None = auto-generate)
    signature=None,           # "auto" to infer, or explicit ModelSignature
    input_example=None,       # Example DataFrame for signature inference
    registered_model_name=None,  # Register in MLflow Model Registry
    metadata=None             # Custom metadata dict
)
```

Under the hood, `save_model()` performs several steps:

1. Extracts the blueprint (formulaic `ModelSpec`) and saves it both as JSON (human-readable metadata) and as pickle (preserving the full `ModelSpec` for `forge()`)
2. Serializes the model with `cloudpickle`
3. Records flavor metadata (model type, engine, mode, version)
4. Generates a conda environment specification
5. Saves the MLmodel manifest file

### Loading Models

```python
from py_mlflow import load_model

# Load from local path
model = load_model("models/sales_model")
predictions = model.predict(test_data)

# Load from MLflow run
model = load_model("runs:/abc123def456/model")

# Load from Model Registry
model = load_model("models:/SalesForecaster/Production")
model = load_model("models:/SalesForecaster/3")  # Specific version
```

The loader reconstructs blueprints from the saved pickle (preferred) or JSON (legacy fallback), restoring full `forge()` capability for predictions.

### Saving WorkflowFit and NestedWorkflowFit

The same `save_model()` function handles all three model types:

```python
from py_workflows.workflow import workflow
from py_recipes.recipe import recipe as Recipe

# WorkflowFit
rec = Recipe("sales ~ temperature + promotion + day_of_week").step_normalize(["temperature"])
wf = workflow().add_recipe(rec).add_model(linear_reg())
wf_fit = wf.fit(train_data)
save_model(wf_fit, "models/workflow_model")

# NestedWorkflowFit (per-group models)
nested_fit = wf.fit_nested(data, group_col="store")
save_model(nested_fit, "models/nested_model")
```

For `NestedWorkflowFit`, the flavor stores per-group blueprints and metadata about the group column and group names. When loaded, each group's model is fully reconstructed.

### Blueprint Serialization

A key technical detail: py-tidymodels uses `formulaic` for formula parsing, and its `ModelSpec` objects are fully picklable. This means blueprints round-trip cleanly through MLflow without any special workarounds. The JSON export provides human-readable metadata (column names, factor levels, outcome name), while the pickle preserves the complete `ModelSpec` needed for `forge()` to transform new data.

During save, the blueprint is temporarily detached from the model (to avoid double-pickling), saved separately as both JSON and pickle, and then restored to the original model object. This ensure the save operation does not mutate the in-memory model.

## 29.3 Model Registry and Versioning

The model registry provides a central catalog of production-ready models with version history and stage management.

### Registering a Model

```python
from py_mlflow import register_model

version = register_model(
    model_fit=fit,
    name="SalesForecaster",
    tags={"team": "data-science", "dataset": "retail_v3"},
    description="XGBoost model for daily sales forecasting"
)

print(f"Registered version: {version.version}")
print(f"Stage: {version.current_stage}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Registered version: 2
Stage: None</div>

The `register_model()` function handles run management automatically --- if no active MLflow run exists, it creates one in a `model_registry` experiment.

### Stage Transitions

Models progress through stages: `None` (development) to `Staging` to `Production` to `Archived`.

```python
from py_mlflow import transition_model_stage

# Promote to staging for validation
transition_model_stage(
    name="SalesForecaster",
    version=3,
    stage="Staging"
)

# Promote to production (archives existing production model)
transition_model_stage(
    name="SalesForecaster",
    version=3,
    stage="Production",
    archive_existing=True  # Automatically archive current production version
)

# Archive an old version
transition_model_stage(
    name="SalesForecaster",
    version=1,
    stage="Archived"
)
```

The `archive_existing=True` parameter (default) automatically moves any model currently in the target stage to `Archived`, preventing conflicting production deployments.

Valid stages form a lifecycle:

```
None (development) --> Staging --> Production --> Archived
```

A typical workflow: train a model and register it (enters `None` stage), promote to `Staging` for A/B testing or shadow scoring, then promote to `Production` when validated. When a better model replaces it, the old version is automatically archived.

```mermaid
graph LR
    DEV[Development<br/>None] --> STG[Staging<br/>Testing]
    STG --> PROD[Production<br/>Serving]
    PROD --> ARCH[Archived<br/>Retired]
    STG --> ARCH
    style DEV fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style STG fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style PROD fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style ARCH fill:#43222E,stroke:#F07178,color:#E6EDF7
```

### Retrieving Models

```python
from py_mlflow import get_latest_model

# Get latest production model (loaded and ready to use)
model = get_latest_model("SalesForecaster", stage="Production")
predictions = model.predict(new_data)

# Get metadata only (fast, no model loading)
version_info = get_latest_model("SalesForecaster", stage="Production", load=False)
print(f"Version: {version_info.version}")
print(f"Created (epoch ms): {version_info.creation_timestamp}")

# Get latest version regardless of stage
latest = get_latest_model("SalesForecaster", stage=None)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Version: 3
Created (epoch ms): 1796477021969</div>

### Listing and Cleaning Up

```python
from py_mlflow import list_registered_models, delete_model_version, delete_registered_model

# List all registered models (returns a DataFrame)
models = list_registered_models()
print(models[["name", "latest_version", "latest_stage"]])

# Delete a specific version
delete_model_version("SalesForecaster", version=1)

# Delete entire model (all versions)
delete_registered_model("SalesForecaster")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">              name  latest_version latest_stage
0  SalesForecaster               3   Production</div>

## 29.4 Comparing Model Versions

When multiple versions exist, `compare_model_versions()` evaluates them side by side.

```python
from py_mlflow import compare_model_versions
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

comparison = compare_model_versions(
    name="SalesForecaster",
    versions=[1, 2, 3],           # Specific versions (None = all)
    test_data=test_df,            # Evaluate on test data
    metrics=metric_set(rmse, mae, r_squared),
    stages=["Production", "Staging"]  # Filter by stage
)

print(comparison[["version", "stage", "created", "rmse", "mae", "r_squared"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   version       stage                 created      rmse       mae  r_squared
0        3  Production 2026-12-05 13:23:41.969  6.732215  5.363438   0.860078</div>

In this registry versions 1 and 2 have no stage that matches the filter (version 1 is archived, version 2 never left `None`), so only version 3 comes back. Drop `stages` to compare all three. `get_latest_model(..., load=False)` reports `creation_timestamp` as epoch milliseconds, while this table shows it as a datetime.

The result is a DataFrame with one row per version, including:

- Version number and current stage
- Creation timestamp
- Tags (prefixed with `tag_`)
- All requested metrics (if `test_data` provided)

This makes it easy to answer "Is the new model actually better than the current production model?" with concrete numbers.

![Model Version Comparison Dashboard](../images/ch29_model_comparison.png)

The multi-panel comparison dashboard shows three model versions side by side. **Left**: RMSE bar chart with annotated values. **Center**: predicted vs actual scatter for the best version (v3), with the red diagonal representing perfect prediction. **Right**: summary table with metrics and lifecycle stage for each version. The green-highlighted row marks the current production model.

## 29.5 Model Cards

Model cards provide standardized documentation for model governance, auditing, and deployment review.

```python
import mlflow
from py_mlflow import ModelCard

# Create from a fitted model
card = ModelCard.from_model_fit(
    model_fit=fit,
    data=train_data,
    title="Sales Forecaster v3"
)

# Or from a WorkflowFit
card = ModelCard.from_workflow_fit(
    workflow_fit=wf_fit,
    data=train_data,
    title="Sales Pipeline v3"
)

# Add custom sections
card.add_section("Intended Use", "Daily sales forecasting for retail stores.")
card.add_section("Limitations", "Not validated for holiday periods.")
card.add_section("Ethical Considerations", "No PII used in features.")

# Export
markdown_text = card.to_markdown()
html_text = card.to_html()
card.save("model_card.md")

# Log to MLflow (log_to_mlflow writes to the active run, so open one)
with mlflow.start_run(run_name="model_card"):
    card.log_to_mlflow()
```

The `from_model_fit()` class method auto-populates:

- Model type, engine, and mode
- Training data summary (row count, column types)
- Evaluation metrics (RMSE, MAE, R-squared)
- Automatically detected limitations
- Inferred use case from the model mode

## 29.6 Production Monitoring

Once a model is deployed, `py_mlflow` provides tools to monitor predictions and detect drift.

### Logging Prediction Batches

```python
from py_mlflow import log_prediction_batch

pred_df = fit.predict(new_data)                 # DataFrame with a '.pred' column
actual_df = new_data[["sales"]]
feature_df = new_data[["temperature", "promotion"]]

run_id = log_prediction_batch(
    model_name="SalesForecaster",
    predictions=pred_df,          # Must have '.pred' column
    actuals=actual_df,            # Optional: for metric computation
    features=feature_df,          # Optional: for drift detection
    metadata={"batch_id": "2024-01-15", "source": "production"}
)
```

This logs to a `{model_name}_monitoring` experiment:

- Prediction statistics (mean, std, min, max, NaN count)
- Performance metrics (RMSE, MAE, R-squared) if actuals are provided
- Feature statistics (per-column mean and std) for drift tracking
- Artifacts: predictions, actuals, and features as CSV files

### Detecting Data Drift

```python
from py_mlflow import detect_data_drift

drift_results = detect_data_drift(
    reference_data=train_data,        # Training distribution
    current_data=production_data,     # Current production data
    threshold=0.05,                   # P-value threshold
    method="ks"                       # "ks" (Kolmogorov-Smirnov) or "simple"
)

if drift_results["drifted_features"]:
    print(f"Drift detected in: {drift_results['drifted_features']}")
    for feat, scores in drift_results["drift_scores"].items():
        if scores["drifted"]:
            print(f"  {feat}: ref_mean={scores['ref_mean']:.3f}, "
                  f"curr_mean={scores['curr_mean']:.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Drift detected in: ['temperature', 'promotion', 'sales']
  temperature: ref_mean=67.949, curr_mean=77.182
  promotion: ref_mean=0.307, curr_mean=0.550
  sales: ref_mean=129.226, curr_mean=145.441</div>

The result dictionary contains:

- `drifted_features`: List of features with detected drift
- `drift_scores`: Per-feature dict with score, drifted flag, and distribution statistics
- `summary`: Counts of features checked and drifted

Two methods are available:

| Method | Test | Best For |
|--------|------|----------|
| `"ks"` | Kolmogorov-Smirnov | Detecting any distributional shift |
| `"simple"` | Normalized mean/std comparison | Fast heuristic for large feature sets |

The KS test is more powerful --- it detects changes in distribution shape, not just location --- but requires `scipy`. The simple method compares normalized mean and standard deviation differences, suitable for quick monitoring checks.

Drift detection should be run regularly (daily or per-batch) in production. When drift is detected, it does not necessarily mean the model is wrong --- but it signals that the model's training distribution no longer matches production data, and performance should be monitored closely.

### Performance Monitoring

```python
from py_mlflow import monitor_model_performance

# Track performance over time
monitor_model_performance(
    model_name="SalesForecaster",
    window="7d",
    metrics=["rmse", "mae"],
)
```

### Building a Monitoring Loop

```python
from py_mlflow import (
    get_latest_model,
    log_prediction_batch,
    detect_data_drift,
)

# Load production model
model = get_latest_model("SalesForecaster", stage="Production")

# Score new data
predictions = model.predict(new_data)

# Log predictions
log_prediction_batch(
    model_name="SalesForecaster",
    predictions=predictions,
    actuals=new_data[["sales"]],  # When available
    features=new_data
)

# Check for drift
drift = detect_data_drift(
    reference_data=train_data,
    current_data=new_data,
    threshold=0.05
)

n_drifted = drift["summary"]["n_features_drifted"]
print(f"{n_drifted} of {drift['summary']['n_features_checked']} features drifted")
if n_drifted >= 2:
    print("Significant drift detected - consider retraining")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">3 of 3 features drifted
Significant drift detected - consider retraining</div>

## 29.7 Deployment Utilities

The `py_mlflow` package includes helpers for preparing models for deployment.

```python
from py_mlflow import (
    create_deployment_artifact,
    validate_deployment,
    export_for_serving
)

# Create a deployment bundle with all artifacts
create_deployment_artifact(
    fit,
    {"environment": "production"},
    output_path="deploy/sales_model",
)

# Validate that a model is deployment-ready
validation = validate_deployment("deploy/sales_model", test_data)

# Export for model serving
export_for_serving(fit, path="serving/sales_model")
```

## 29.8 Practical Example: Model Lifecycle

This example walks through the complete lifecycle: experiment, register, compare, promote, monitor.

```python
import mlflow
import pandas as pd
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.boost_tree import boost_tree
from py_rsample.initial_split import initial_time_split
from py_yardstick.metrics import metric_set, rmse, mae, r_squared
from py_mlflow import (
    save_model, load_model,
    register_model, get_latest_model,
    transition_model_stage, compare_model_versions,
    log_prediction_batch, detect_data_drift,
    ModelCard
)

# --- Phase 1: Experiment Tracking ---
data = pd.read_csv("sales_data.csv", parse_dates=["date"])
split = initial_time_split(data, prop=0.8, date_column="date")
train, test = split.training(), split.testing()
formula = "sales ~ temperature + promotion + day_of_week"
metrics = metric_set(rmse, mae, r_squared)

mlflow.set_experiment("sales_forecasting")

# Try linear model
with mlflow.start_run(run_name="linear_baseline"):
    from py_workflows.workflow import workflow
    fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
    preds = fit.predict(test)

    # Log parameters
    mlflow.log_param("model_type", "linear_reg")
    mlflow.log_param("formula", formula)

    # Evaluate and log metrics
    results = metrics(test["sales"], preds[".pred"])
    for _, row in results.iterrows():
        mlflow.log_metric(row["metric"], row["value"])

    # Save model artifact
    save_model(fit, "model", signature="auto", input_example=train.head(5))

# Try boosted model
with mlflow.start_run(run_name="boosted_v1"):
    fit = workflow().add_formula(formula).add_model(boost_tree(trees=200, tree_depth=4)).fit(train)
    preds = fit.predict(test)

    mlflow.log_param("model_type", "boost_tree")
    mlflow.log_param("trees", 200)
    mlflow.log_param("tree_depth", 4)

    results = metrics(test["sales"], preds[".pred"])
    for _, row in results.iterrows():
        mlflow.log_metric(row["metric"], row["value"])

    save_model(fit, "model", signature="auto", input_example=train.head(5))

# --- Phase 2: Register Best Model ---
best_fit = fit  # Assume boosted was better

version = register_model(
    model_fit=best_fit,
    name="SalesForecaster",
    tags={"model_type": "boost_tree", "dataset": "sales_v2"},
    description="XGBoost sales model with 200 trees"
)
print(f"Registered as version {version.version}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Registered as version 4</div>

```python
# --- Phase 3: Generate Model Card ---
card = ModelCard.from_model_fit(best_fit, data=train, title="SalesForecaster v1")
card.add_section("Intended Use", "Daily sales forecasting for 50 retail stores")
card.add_section("Limitations", "Trained on 2 years of data; not validated for holidays")
card.save("model_card.md")
with mlflow.start_run(run_name="model_card"):
    card.log_to_mlflow()

# --- Phase 4: Staging and Promotion ---
transition_model_stage("SalesForecaster", version=version.version, stage="Staging")

# Validate on held-out data before promotion
staging_model = get_latest_model("SalesForecaster", stage="Staging")
staging_preds = staging_model.predict(test)
print(f"Staging RMSE: {rmse(test['sales'], staging_preds['.pred']).iloc[0]['value']:.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Staging RMSE: 7.73</div>

```python
# Promote to production
transition_model_stage(
    "SalesForecaster",
    version=version.version,
    stage="Production",
    archive_existing=True
)

# --- Phase 5: Production Monitoring ---
production_model = get_latest_model("SalesForecaster", stage="Production")
new_predictions = production_model.predict(new_data)

# Log predictions
log_prediction_batch(
    model_name="SalesForecaster",
    predictions=new_predictions,
    features=new_data,
    metadata={"date": "2024-02-01"}
)

# Check for drift
drift = detect_data_drift(
    reference_data=train,
    current_data=new_data,
    threshold=0.05,
    method="ks"
)

print(f"\nDrift check: {drift['summary']['n_features_drifted']} features drifted "
      f"out of {drift['summary']['n_features_checked']}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Drift check: 3 features drifted out of 3</div>

```python
# --- Phase 6: Version Comparison ---
# After training v2, compare versions
comparison = compare_model_versions(
    "SalesForecaster",
    test_data=test,
    metrics=metrics,
    stages=["Production", "Staging"]
)
print("\nVersion Comparison:")
print(comparison[["version", "stage", "rmse", "mae", "r_squared"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Version Comparison:
   version       stage      rmse       mae  r_squared
0        4  Production  7.733108  6.207713   0.815381</div>

## Summary

The `py_mlflow` package provides end-to-end experiment tracking for py-tidymodels models. The custom MLflow flavor serializes `ModelFit`, `WorkflowFit`, and `NestedWorkflowFit` objects with full blueprint preservation. The model registry manages version lifecycles from development through staging to production, with automatic archival of replaced versions. Model cards provide standardized documentation for governance. Production monitoring tracks prediction distributions and detects data drift with Kolmogorov-Smirnov tests.

The key principle is reproducibility: every model version is tracked with its parameters, metrics, artifacts, and lineage, making it possible to answer "what changed?" at any point in the model's lifecycle.

## Exercises

1. **Basic Tracking**: Train three different model types on the same dataset. Use `mlflow.start_run()` to track each experiment. Log parameters, metrics, and save models. Use the MLflow UI (`mlflow ui`) to compare the runs visually.

2. **Registry Lifecycle**: Register a model, transition it through all stages (None, Staging, Production, Archived), and verify with `get_latest_model()` at each stage. What happens when you promote a new version to Production with `archive_existing=True`?

3. **Version Comparison**: Register 3 versions of a model with different hyperparameters. Use `compare_model_versions()` with a held-out test set to create a comparison DataFrame. Which metrics show the most improvement across versions?

4. **Drift Detection**: Split a dataset into three temporal segments. Train on segment 1, use segment 2 as "normal production data", and segment 3 as "drifted data" (apply some transformation). Run `detect_data_drift()` on both segments against the training reference. Does the KS test correctly identify drift only in segment 3?

5. **Full Pipeline**: Combine MLflow tracking with vintage backtesting from Chapter 52. Run `fit_backtests()` inside an MLflow experiment, logging per-vintage metrics. Register the best model and create a model card. Set up a monitoring loop that logs predictions and checks for drift.
