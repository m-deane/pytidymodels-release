# MLflow Integration

py-tidymodels integrates with MLflow for experiment tracking, model registry, and deployment, enabling reproducible ML workflows.

## Overview

The py-mlflow package provides:

* Custom MLflow flavor for py-tidymodels models
* Logging for `tune_grid()` and `fit_resamples()` results
* Model registry with lifecycle management
* Deployment utilities and validation
* Production monitoring and drift detection
* Native Blueprint serialization (formulaic's ModelSpec is picklable)

The snippets below use a local file or sqlite store. They do not start an MLflow tracking server. When the `mlflow` extra is not installed they print that and return.

## Quick Start

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 30
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + 0.3 * train["x2"] + rng.normal(scale=0.1, size=n)
test = train.copy()

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import load_model, save_model

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment("my-experiment")
    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    model_dir = root / "my-model"
    with mlflow.start_run():
        mlflow.log_metrics({"rmse": 0.5, "mae": 0.3})
        save_model(fit, str(model_dir))
    loaded = load_model(str(model_dir))
    print(loaded.predict(test).shape)
```

## Logging Tune Results

py_mlflow has no `autolog()`. Wrap tuning in an MLflow run and log the selected parameters. This grid is two penalty values on three folds:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 30
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + 0.3 * train["x2"] + rng.normal(scale=0.1, size=n)

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment("tune-linear")
    spec = linear_reg(penalty=tune())
    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    with mlflow.start_run(run_name="tune-linear"):
        results = tune_grid(
            wf,
            resamples=vfold_cv(train, v=3),
            grid=pd.DataFrame({"penalty": [0.01, 0.1]}),
            metrics=metric_set(rmse),
        )
        best = results.select_best(metric="rmse")
        mlflow.log_params({key: float(value) for key, value in best.items()})
        print(best)
```

## Custom MLflow Flavor

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + rng.normal(scale=0.1, size=n)

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import load_model, save_model

    fit = linear_reg().fit(train, "y ~ x1 + x2")
    signature = mlflow.models.infer_signature(train[["x1", "x2"]], fit.predict(train))
    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    model_dir = root / "sales-model"
    save_model(
        fit,
        path=str(model_dir),
        signature=signature,
        input_example=train[["x1", "x2"]].head(),
    )
    loaded = load_model(str(model_dir))
    pyfunc_model = mlflow.pyfunc.load_model(str(model_dir))
    print(loaded.predict(train).shape, pyfunc_model.predict(train[["x1", "x2"]]).shape)
```

## Model Registry

Register and manage model versions against a local sqlite store:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + 0.2 * train["x2"] + rng.normal(scale=0.1, size=n)

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import load_model, register_model, transition_model_stage

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    mv = register_model(fit, "sales-forecast")
    print(f"Registered version: {mv.version}")
    transition_model_stage("sales-forecast", mv.version, "Staging")
    transition_model_stage("sales-forecast", mv.version, "Production")
    prod_model = load_model("models:/sales-forecast/Production")
    print(prod_model.predict(train).shape)
```

## Model Comparison

Compare registered versions on held-out data. This snippet registers two versions, then compares them:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + rng.normal(scale=0.1, size=n)
test = train.copy()

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import compare_model_versions, register_model

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    register_model(linear_reg().fit(train, "y ~ x1 + x2"), "sales-forecast")
    register_model(linear_reg(penalty=0.1).fit(train, "y ~ x1 + x2"), "sales-forecast")
    comparison = compare_model_versions(
        name="sales-forecast",
        versions=[1, 2],
        test_data=test,
        metrics=metric_set(rmse, mae),
    )
    print(comparison)
```

## Deployment

Build a local deployment bundle and validate it. This does not call `mlflow.models.serve`:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + rng.normal(scale=0.1, size=n)
test = train.copy()

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    from py_mlflow import create_deployment_artifact, validate_deployment

    fit = linear_reg().fit(train, "y ~ x1 + x2")
    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    bundle_path = create_deployment_artifact(
        fit,
        config={"serve_port": 5000, "environment": "production"},
        output_path=str(root / "bundle"),
        include_tests=False,
    )
    validation = validate_deployment(str(bundle_path), test_data=test)
    print(validation["passed"])
```

## Production Monitoring

Log a prediction batch to the local store, then check drift and the monitoring window. `detect_data_drift` compares two frames and does not need a server. `monitor_model_performance` returns an empty frame when the model has no monitoring experiment yet:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
recent = train.copy()
recent["x1"] = recent["x1"] + 0.5
preds = pd.DataFrame({".pred": rng.normal(size=n)})
actuals = pd.DataFrame({"y": rng.normal(size=n)})

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import detect_data_drift, log_prediction_batch, monitor_model_performance

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    log_prediction_batch(
        model_name="sales-forecast",
        predictions=preds,
        actuals=actuals,
        features=recent,
    )
    drift_report = detect_data_drift(reference_data=train, current_data=recent)
    print(drift_report["drifted_features"])
    perf = monitor_model_performance("sales-forecast", window="7d")
    print(perf.shape)
```

## Blueprint Serialization

```python
# Blueprints are automatically serialized
# No special handling needed (formulaic ModelSpec is natively picklable)

# The custom flavor handles:
# - Formula preservation
# - Factor level encoding
# - Column order
# - Preprocessing state
```

## Experiment Organization

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 20
train = pd.DataFrame({"x1": rng.normal(size=n)})
train["y"] = train["x1"] + rng.normal(scale=0.1, size=n)

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow
    from py_mlflow import save_model

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment("project/sales-forecasting/v2")
    fit = linear_reg().fit(train, "y ~ x1")
    with mlflow.start_run(
        tags={"team": "forecasting", "dataset": "sales-2023", "model_type": "time_series"}
    ):
        save_model(fit, str(root / "sales-ts"))
    runs = mlflow.search_runs(
        experiment_names=["project/sales-forecasting/v2"],
        filter_string="tags.model_type = 'time_series'",
    )
    print(len(runs))
```

## Workflow Integration

Log one summary per workflow from `WorkflowSet.fit_resamples`. `collect_metrics` returns every workflow; it does not take a workflow id:

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 30
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + 0.4 * train["x2"] + rng.normal(scale=0.1, size=n)
folds = vfold_cv(train, v=3)

if importlib.util.find_spec("mlflow") is None:
    print("mlflow extra is not installed")
else:
    import mlflow

    root = Path(tempfile.mkdtemp(prefix="ptm-mlflow-"))
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment("workflow-comparison")
    wf_set = WorkflowSet.from_cross(
        preproc=["y ~ x1 + x2"],
        models=[linear_reg()],
    )
    with mlflow.start_run(run_name="workflow-comparison"):
        results = wf_set.fit_resamples(folds, metrics=metric_set(rmse))
        metrics = results.collect_metrics()
        value_col = "mean" if "mean" in metrics.columns else "value"
        for wflow_id, group in metrics.groupby("wflow_id"):
            with mlflow.start_run(run_name=str(wflow_id), nested=True):
                summary = group.groupby("metric")[value_col].mean()
                mlflow.log_metrics({str(key): float(val) for key, val in summary.items()})
        print(metrics.head())
```

## Best Practices

1. **Use consistent experiment naming**: Establish naming conventions early
2. **Log input examples**: Include sample inputs for signature inference
3. **Version data alongside models**: Track which data version was used
4. **Set up lifecycle policies**: Define when models move between stages
5. **Monitor drift continuously**: Set up automated drift detection
6. **Document model cards**: Include model documentation in artifacts

## See Also

* [mlflow](../api/mlflow.md) - Complete API reference
* **mlflow tracking** - Detailed examples
* [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
