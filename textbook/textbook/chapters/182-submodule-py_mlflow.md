# Chapter 170: py_mlflow

## Learning Objectives

- Place `py_mlflow` in the stack and say what it adds to MLflow (a py-tidymodels flavor, a registry wrapper, monitoring helpers)
- Enumerate the public surface with `inspect`, grouped by role
- Save, inspect, load and register a fitted workflow against a local MLflow store
- Log a whole `WorkflowSet` in one call and load a run back with `load_bundle`
- Log prediction batches, read monitoring tables and run a data-drift test
- Choose a store that works with the MLflow version installed here, and know what `tune_grid(mlflow_tracking=True)` writes

`py_mlflow` connects fitted py-tidymodels objects to MLflow: model saving and loading, a model registry wrapper, deployment bundles, model cards and prediction monitoring. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_mlflow` is an advanced package that sits above the model layers and needs the optional `mlflow` extra (`pyproject.toml` asks for `mlflow>=2.10.0`). It saves `ModelFit`, `WorkflowFit` and `NestedWorkflowFit` objects as an MLflow model whose flavor is py-tidymodels, so a model logged by one process loads as the same class in another. Nothing in the fit path imports it: you opt in by calling it afterwards.

```mermaid
flowchart LR
    A["fit() and evaluate()"] --> B["save_model / load_model"]
    A --> C["register_model"]
    C --> D["transition_model_stage"]
    D --> E["compare_model_versions"]
    A --> F["log_prediction_batch"]
    F --> G["monitor_model_performance"]
    H["detect_data_drift"] -.-> G
    A --> I["create_model_card / create_deployment_artifact"]
```

*The calls this page covers, in the order a model usually meets them: persist, register and compare versions, then watch it after deployment.*

## Which store: read this first

Every example below uses a **local SQLite file** (`sqlite:///.../mlflow.db`) as both tracking and registry store, with artifacts beside it. That is not a choice of taste. This environment has MLflow 3.18.0, and a plain `file://.../mlruns` store raises on the first run:

```text
MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode ...
If the filesystem backend is required for your workflow, set `MLFLOW_ALLOW_FILE_STORE=true` to opt out of this exception.
```

I hit that message while preparing this page (tracking and registry both); I did not test the `MLFLOW_ALLOW_FILE_STORE` opt-out. A local SQLite database needs no server. Because the store is a file in a temporary directory, every example here leaves nothing behind.

## Public API tour

```python
import inspect
import py_mlflow as m

print("names in __all__:", len(m.__all__))
roles = {
    "save and load": ["save_model", "load_model", "get_model_info", "validate_model_exists"],
    "registry": ["register_model", "get_latest_model", "transition_model_stage", "compare_model_versions",
                 "list_registered_models", "delete_model_version", "delete_registered_model"],
    "deployment": ["create_deployment_artifact", "validate_deployment", "export_for_serving",
                   "create_model_card", "ModelCard"],
    "monitoring": ["log_prediction_batch", "detect_data_drift", "monitor_model_performance",
                   "create_monitoring_dashboard_data"],
    "multi-model": ["log_workflowset_results", "load_bundle"],
}
for role, fns in roles.items():
    print(f"\n{role}")
    for fn in fns:
        obj = getattr(m, fn)
        sig = str(inspect.signature(obj)) if inspect.isfunction(obj) else str(inspect.signature(obj.__init__))
        print(f"  {fn}{sig[:110]}")
grouped = {fn for fns in roles.values() for fn in fns}
print("\nin __all__ but not grouped:", sorted(set(m.__all__) - grouped))
```

```text
names in __all__: 22

save and load
  save_model(model: Any, path: str, conda_env: Union[str, Dict, NoneType] = None, signature: Optional[Any] = None, input_e
  load_model(model_uri: str, validate: bool = True) -> Any
  get_model_info(model_uri: str) -> Dict[str, Any]
  validate_model_exists(path: str) -> bool

registry
  register_model(model_fit: Any, name: str, tags: Optional[Dict[str, Any]] = None, description: Optional[str] = None, await_re
  get_latest_model(name: str, stage: Optional[str] = None, load: bool = True) -> Union[Any, mlflow.entities.model_registry.model
  transition_model_stage(name: str, version: Union[int, str], stage: str, archive_existing: bool = True) -> mlflow.entities.model_regi
  compare_model_versions(name: str, versions: Optional[List[Union[int, str]]] = None, test_data: Optional[pandas.core.frame.DataFrame]
  list_registered_models(filter_string: Optional[str] = None, max_results: int = 100) -> pandas.core.frame.DataFrame
  delete_model_version(name: str, version: Union[int, str]) -> None
  delete_registered_model(name: str) -> None

deployment
  create_deployment_artifact(model_fit: Any, config: Dict[str, Any], output_path: Optional[str] = None, include_tests: bool = True) -> pat
  validate_deployment(model_path: str, test_data: pandas.core.frame.DataFrame, expected_metrics: Optional[Dict[str, float]] = None,
  export_for_serving(model_fit: Any, path: str, format: str = 'mlflow', include_example: bool = True, sample_data: Optional[pandas
  create_model_card(model_fit: Any, metrics: Optional[Dict[str, float]] = None, data_info: Optional[Dict[str, Any]] = None, outpu
  ModelCard(self, title: str = 'Model Card')

monitoring
  log_prediction_batch(model_name: str, predictions: pandas.core.frame.DataFrame, actuals: Optional[pandas.core.frame.DataFrame] = N
  detect_data_drift(reference_data: pandas.core.frame.DataFrame, current_data: pandas.core.frame.DataFrame, threshold: float = 0.
  monitor_model_performance(model_name: str, window: str = '7d', metrics: Optional[List[str]] = None) -> pandas.core.frame.DataFrame
  create_monitoring_dashboard_data(model_name: str, reference_data: pandas.core.frame.DataFrame, current_data: pandas.core.frame.DataFrame, pred

multi-model
  log_workflowset_results(wf_set: Any, results: Any, train_data: pandas.core.frame.DataFrame, experiment_name: Optional[str] = None, re
  load_bundle(model_uri_or_run_id: str) -> Dict[str, Any]

in __all__ but not grouped: []
```

## Example 1: save, load, register, compare

Synthetic data (seeded), one linear and one forest model on the same 150 training rows. `register_model` logs the model to a run and registers it under a name; each call under the same name makes a new version. `compare_model_versions` scores the versions on a test frame.

```python
import warnings; warnings.filterwarnings("ignore")
import os, tempfile
import numpy as np, pandas as pd
import mlflow
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
import py_mlflow as pm

with tempfile.TemporaryDirectory() as d:
    uri = f"sqlite:///{d}/mlflow.db"
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri)

    rng = np.random.default_rng(182)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.5, n)
    train, test = df.iloc[:150], df.iloc[150:]

    lin = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn")).fit(train).evaluate(test, inplace=True)
    rf = workflow().add_formula("y ~ x1 + x2").add_model(
        rand_forest(trees=30, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train).evaluate(test, inplace=True)

    path = os.path.join(d, "saved_model")
    pm.save_model(lin, path)
    info = pm.get_model_info(path)
    print({k: info[k] for k in ("model_type", "engine", "mode", "is_workflow", "is_grouped")})
    back = pm.load_model(path)
    same = np.allclose(back.predict(test).iloc[:, 0], lin.predict(test).iloc[:, 0])
    print("loaded:", type(back).__name__, "| predictions identical to the original:", same)

    v1 = pm.register_model(lin, "demand_model", tags={"team": "planning"}, description="baseline")
    v2 = pm.register_model(rf, "demand_model")
    print("versions:", v1.version, v2.version)
    print(pm.list_registered_models()[["name", "latest_version"]].to_string(index=False))
    pm.transition_model_stage("demand_model", 1, "Staging")
    print("latest in Staging:", type(pm.get_latest_model("demand_model", stage="Staging")).__name__)
    cmp = pm.compare_model_versions("demand_model", versions=[1, 2], test_data=test)
    print(cmp[["version", "stage", "rmse", "mae", "r_squared"]].round(4).to_string(index=False))
```

```text
{'model_type': 'linear_reg', 'engine': 'sklearn', 'mode': 'regression', 'is_workflow': True, 'is_grouped': False}
loaded: WorkflowFit | predictions identical to the original: True
versions: 1 2
        name  latest_version
demand_model               2
latest in Staging: WorkflowFit
 version   stage   rmse    mae  r_squared
       2    None 0.6803 0.5215     0.8921
       1 Staging 0.4697 0.3634     0.9486
```

`compare_model_versions` re-scores each version on the frame you pass, so the comparison does not depend on what was logged at registration time. The linear model wins here because the data are linear.

## Example 2: log a whole WorkflowSet and read it back

`WorkflowSet.fit_resamples` keeps no final fit, so `log_workflowset_results` fits each workflow's final model on `train_data`, logs it with its cross-validation metrics to its own run, and returns a table of run ids. `load_bundle` takes a run id and returns the model, the run's metrics and any prediction batches logged against that run in one dict. A monitoring run made by `log_prediction_batch` holds predictions, not a model, so `load_bundle` refuses it (the last lines of the block). `log_prediction_batch` and `monitor_model_performance` cover the monitoring side.

```python
import warnings; warnings.filterwarnings("ignore")
import tempfile
import numpy as np, pandas as pd
import mlflow
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, r_squared
import py_mlflow as pm

with tempfile.TemporaryDirectory() as d:
    uri = f"sqlite:///{d}/mlflow.db"
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri)

    rng = np.random.default_rng(182)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.5, n)
    train, test = df.iloc[:150], df.iloc[150:]

    ws = WorkflowSet.from_cross(["y ~ x1", "y ~ x1 + x2"], [linear_reg().set_engine("sklearn")])
    res = ws.fit_resamples(vfold_cv(train, v=3, seed=1), metrics=metric_set(rmse, r_squared))
    table = pm.log_workflowset_results(ws, res, train, experiment_name="wfs_demo")
    print(table[["wflow_id", "model_uri"]].assign(model_uri=lambda t: t["model_uri"].str.replace(r"[0-9a-f]{32}", "<run>", regex=True)).to_string(index=False))

    for _, row in table.iterrows():
        bundle = pm.load_bundle(row["run_id"])
        print(row["wflow_id"], "| cv rmse:", round(bundle["metrics"]["rmse"], 4),
              "| r_squared:", round(bundle["metrics"]["r_squared"], 4), "|", type(bundle["model"]).__name__)
    print("bundle keys:", list(bundle))

    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn")).fit(train)
    run_id = pm.log_prediction_batch("demand_model", fit.predict(test), actuals=test[["y"]], features=test[["x1", "x2"]])
    perf = pm.monitor_model_performance("demand_model", window="7d")
    print("monitoring columns:", list(perf.columns))
    print(perf[["rmse", "mae", "r_squared"]].round(4).to_string(index=False))
    print("actualization of the model run:", bundle["actualization"])
    try:
        pm.load_bundle(run_id)
    except Exception as err:
        print("load_bundle on the monitoring run ->", type(err).__name__)
```

```text
         wflow_id         model_uri
prep_1_linear_reg runs:/<run>/model
prep_2_linear_reg runs:/<run>/model
prep_1_linear_reg | cv rmse: 1.0455 | r_squared: 0.7933 | WorkflowFit
prep_2_linear_reg | cv rmse: 0.4864 | r_squared: 0.9552 | WorkflowFit
bundle keys: ['model', 'run_id', 'metrics', 'actualization']
monitoring columns: ['timestamp', 'run_id', 'rmse', 'mae', 'r_squared']
  rmse    mae  r_squared
0.4697 0.3634     0.9486
actualization of the model run: None
load_bundle on the monitoring run -> MlflowException
```

The experiment name defaults to `"workflowset_results"` when you pass none, and `register=True` also registers each fitted model. The `y ~ x1` workflow leaves out a real driver, and its logged cross-validation RMSE shows it (the first line of output against the second).

## Example 3: drift, model cards and a deployment bundle

`detect_data_drift` compares a reference frame with a current one per column (Kolmogorov-Smirnov by default). `create_model_card` returns Markdown. `create_deployment_artifact` writes a folder with the model, a config, metadata and generated validation tests.

```python
import warnings; warnings.filterwarnings("ignore")
import os, tempfile
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
import py_mlflow as pm

rng = np.random.default_rng(182)
n = 200
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.5, n)
train, test = df.iloc[:150], df.iloc[150:]

same = pm.detect_data_drift(train[["x1", "x2"]], test[["x1", "x2"]])
shifted = pm.detect_data_drift(train[["x1", "x2"]], test[["x1", "x2"]].assign(x1=lambda t: t["x1"] + 1.5))
for label, r in (("same distribution", same), ("x1 shifted by +1.5", shifted)):
    print(f"{label:20} drifted: {r['drifted_features']}  p-values: "
          f"{ {k: round(v['score'], 4) for k, v in r['drift_scores'].items()} }  method={r['summary']['method']}")

fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn")).fit(train).evaluate(test, inplace=True)
card = pm.create_model_card(fit, metrics={"rmse": 0.47})
print("model card sections:", [line for line in card.splitlines() if line.startswith("## ")])
print("placeholders left to fill:", sum(1 for line in card.splitlines() if "[Describe" in line or "[Provide" in line))

with tempfile.TemporaryDirectory() as d:
    out = pm.create_deployment_artifact(fit, {"name": "demand", "version": "1"}, output_path=os.path.join(d, "bundle"))
    print("bundle files:", sorted(os.listdir(out)))
```

```text
same distribution    drifted: []  p-values: {'x2': 0.5647, 'x1': 0.1986}  method=ks
x1 shifted by +1.5   drifted: ['x1']  p-values: {'x2': 0.5647, 'x1': 0.0}  method=ks
model card sections: ['## Model Details', '## Intended Use', '## Training Data', '## Performance Metrics', '## Model Parameters', '## Ethical Considerations', '## Limitations', '## Trade-offs', '## Usage Example', '## Contact']
placeholders left to fill: 7
bundle files: ['README.md', 'deployment_config.json', 'deployment_metadata.json', 'model', 'validation_tests.json']
```

![Histograms of x1 and x2 for training data and new data in which x1 is shifted by 1.5, with Kolmogorov-Smirnov p-values](../images/ch182_drift_histograms.png)

*`detect_data_drift` on the data of Example 3 (synthetic, seed 182): x1 is shifted by +1.5 in the new data and is flagged; x2 is untouched and is not.*

## Tracking from the tuner

`py_tune.tune_grid` takes `mlflow_tracking=True` and `mlflow_experiment_name=`. I ran a 3-candidate grid against the same kind of SQLite store and searched the experiment: it held 4 runs, one per candidate (parameters `penalty`, metrics `rmse_mean` and `rmse_std`) and one summary run with `n_configs=3`, `n_fits=9`, `n_folds=3`, `best_penalty` and `best_rmse`. I did not keep that run in this page's blocks, to avoid a second store set-up; the signature is `tune_grid(..., mlflow_tracking: bool = False, mlflow_experiment_name: Optional[str] = None, ...)`.

## Gotchas (verified here)

- **MLflow 3.18 refuses the plain file store.** Use a SQLite or server URI, or set `MLFLOW_ALLOW_FILE_STORE=true` (untested here).
- **Set the registry URI as well as the tracking URI** when you use a SQLite file, as in Example 1; `register_model` needs both to point at the database.
- **`create_model_card` returns a template.** The card has bracketed placeholders ("[Describe the primary use case]" and others, 7 lines in Example 3) that you must fill in. Do not publish it as is.
- **`transition_model_stage` uses MLflow stages**, which newer MLflow versions deprecate in favour of aliases; it worked here with `"Staging"`.
- **`load_bundle` needs a run that holds a model.** `log_prediction_batch` opens its own run, which holds predictions only, so `load_bundle` on that run id raises (Example 2). `load_bundle` accepts a bare run id, a `runs:/` URI, a `models:/` URI or a local path; a local path returns no metrics.
- **`evaluate()` mutates and warns**; pass `inplace=True` as the examples do.

## Dashboard

The dashboard has a single MLflow route: `POST /api/mlflow/log-job` (`api/routes/mlflow_tracking.py`). It takes a finished `job_id` and an experiment name (default `py-tidymodels-dashboard`), logs each row of the job's stats as a metric named `<metric>_<split>`, and returns the run id; it returns a 501 when `mlflow` is not installed. I found no frontend caller of that route under `react-dashboard/frontend/src`, so there is no button for it. The run history on the Experiments tab does not use MLflow: it reads the dashboard's own stored results.

![Experiments tab: the dashboard's own run history, not MLflow](../images/dash/dash_experiments_history.png)

No capture of an MLflow UI or of the log-job route is available.

## When to use it, pros and cons

Use it when a model must outlive the Python process that fitted it: a registry entry, a deployment folder, or a monitored service. For a notebook experiment a pickle or `joblib` may be enough.

| Pros | Cons |
|---|---|
| Round-trips workflows, plain fits and nested fits as the same class | Needs the optional `mlflow` extra and a working MLflow store |
| Registry, deployment bundle and monitoring in one package | File store is refused by MLflow 3.18; use SQLite or a server |
| `log_workflowset_results` logs a whole comparison in one call | Model card output is a template with placeholders |
| `load_bundle` returns model, metrics and logged batches together | Stage transitions rely on a feature MLflow is moving away from |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 84: Experiment tracking with MLflow](29-experiment-tracking-with-mlflow.md)
- [Chapter 83: Model cards, monitoring data and overlap](104-model-cards-monitoring-data-and-overlap.md)
- [Chapter 164: py_workflowsets](176-submodule-py_workflowsets.md), the sets that `log_workflowset_results` logs
- [Chapter 166: py_tune](178-submodule-py_tune.md), which can log its own runs
