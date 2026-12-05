# Chapter 83: Model cards, monitoring data and the overlap plot

Four small functions sit at the end of a modelling job, where a model is handed over or a causal estimate is about to be reported. Three are in `py_mlflow`: `create_model_card` writes a Markdown hand-over document, `create_monitoring_dashboard_data` bundles drift, prediction and accuracy checks for one batch into a dict, and `validate_model_exists` checks that a saved model directory is complete. The fourth is `py_causal.overlap_plot`, the propensity-score histogram you should look at before you trust a treatment effect.

Chapter 84 teaches the MLflow flavor (`save_model`, `load_model`), the registry, the `ModelCard` class and `detect_data_drift`. Chapter 67 teaches the causal estimators, `balance_check` and `overlap_check`, and Chapter 157 teaches `aipw_ate`. This chapter links to those and does not repeat them.

None of the four functions needs an MLflow server or a network. Everything below runs against a SQLite tracking store and an `mlruns` folder created in the working directory. Every code block was run, and its output is printed underneath.

## Learning Objectives

- Write a model card with `create_model_card` and say which parts it fills in and which it leaves to you
- Build the card for a workflow that was logged to a local tracking store, and attach the card to the run
- Use `validate_model_exists` as a guard, and know that it takes a directory and not an MLflow URI
- Read the dict that `create_monitoring_dashboard_data` returns, and avoid the three ways it reports wrong accuracy without an error
- Explain overlap (positivity) and read the figure that `overlap_plot` returns for a good and a poor case
- Choose what to do when overlap is poor

## A fitted workflow in a local tracking store

The example is a daily demand model with three predictors. The first block also quietens MLflow: its messages go to the log and to a progress bar, and neither belongs in a script's output.

```python
import logging
import os
import warnings

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
warnings.filterwarnings("ignore")

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from py_mlflow import load_model, save_model
from py_parsnip import linear_reg
from py_workflows import workflow
from py_yardstick import mae, r_squared, rmse

for name in ("mlflow", "alembic"):
    logging.getLogger(name).setLevel(logging.ERROR)


def make_demand(seed, n, price_low, price_high, price_slope=-12.0):
    rng = np.random.default_rng(seed)
    price = rng.uniform(price_low, price_high, n)
    promo = rng.binomial(1, 0.3, n)
    temp = rng.normal(15, 5, n)
    demand = 200 + price_slope * price + 25 * promo + 1.5 * temp + rng.normal(0, 6, n)
    return pd.DataFrame({"price": price, "promo": promo, "temp": temp, "demand": demand})


features = ["price", "promo", "temp"]
history = make_demand(104, 400, 8, 12)
train, test = history.iloc[:300], history.iloc[300:]

spec = linear_reg(penalty=0.01, mixture=0.0)
fit = workflow().add_formula("demand ~ price + promo + temp").add_model(spec).fit(train)

test_pred = fit.predict(test)[".pred"].to_numpy()
test_metrics = {
    "rmse": float(rmse(test["demand"].to_numpy(), test_pred)["value"].iloc[0]),
    "mae": float(mae(test["demand"].to_numpy(), test_pred)["value"].iloc[0]),
    "r_squared": float(r_squared(test["demand"].to_numpy(), test_pred)["value"].iloc[0]),
}
print({k: round(v, 4) for k, v in test_metrics.items()})
```

```text
{'rmse': 6.1984, 'mae': 4.9941, 'r_squared': 0.9097}
```

Now log it. `save_model` writes the model directory, and `mlflow.log_artifacts` copies that directory into the run. This is the same pair of calls that `register_model` makes internally (Chapter 84). Both the tracking URI and the artifact folder are relative, so everything lands in the working directory.

```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("demand")

with mlflow.start_run(run_name="ridge_baseline") as run:
    save_model(fit, "model")
    mlflow.log_artifacts("model", artifact_path="model")
    mlflow.log_metrics(test_metrics)
    run_id = run.info.run_id

client = MlflowClient()
print(sorted(os.listdir(".")))
print(sorted(a.path for a in client.list_artifacts(run_id)))
print(sorted(a.path for a in client.list_artifacts(run_id, "model")))
```

```text
['mlflow.db', 'mlruns', 'model']
['model']
['model/MLmodel', 'model/conda.yaml', 'model/model']
```

## Checking that a saved model is there

`validate_model_exists` answers one question: does this directory hold a complete py-tidymodels model? It returns `True` when the directory has an `MLmodel` file and a `model.pkl` (either directly inside or under `model/`). It returns `False` otherwise and never raises. The argument is a file-system path: a `runs:/` or `models:/` URI is not resolved, so the function says `False` for a model that is in the store.

```python
import inspect

from py_mlflow import validate_model_exists

print(inspect.signature(validate_model_exists))
print("model            ->", validate_model_exists("model"))
print("no_such_model    ->", validate_model_exists("no_such_model"))

os.makedirs("half_model", exist_ok=True)
open(os.path.join("half_model", "MLmodel"), "w").close()
print("half_model       ->", validate_model_exists("half_model"))

print("runs:/ URI       ->", validate_model_exists(f"runs:/{run_id}/model"))
print("models:/ URI     ->", validate_model_exists("models:/DemandModel/1"))
local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model", dst_path="downloaded")
print("downloaded copy  ->", validate_model_exists(local), "| folder:", os.path.relpath(local))
```

```text
(path: str) -> bool
model            -> True
no_such_model    -> False
half_model       -> False
runs:/ URI       -> False
models:/ URI     -> False
downloaded copy  -> True | folder: downloaded/model
```

> **Warning:** `validate_model_exists` is not a registry lookup. To ask whether a registered model exists, use `list_registered_models()` (Chapter 84). To check a model that lives in a run, download it first, as above, or just try `load_model(uri)`.

## What a model card is

A model card is a short document that travels with a model: what it is, what it was trained on, how well it did, what it should not be used for, and who to ask. Reviewers and later maintainers read it instead of the training script.

`create_model_card` produces that document as Markdown. It reads three things from the fitted object (model type, engine, mode, plus the model arguments), takes the metrics and data description you pass, and writes placeholders for everything that needs human judgement.

The signature is `create_model_card(model_fit, metrics=None, data_info=None, output_path=None)` and it returns a `str`.

- `model_fit`: a `ModelFit`, `WorkflowFit` or `NestedWorkflowFit`.
- `metrics`: dict of metric name to value. Floats are printed to four decimals, other values as they are.
- `data_info`: dict describing the training data. `dataset_name`, `n_samples`, `n_features` and `date_range` get fixed labels. Any other key is printed with its name title-cased.
- `output_path`: file to write. With `None` nothing is written and you only get the string back.

The function does not read MLflow. To make a card for a logged workflow, load the model and the metrics from the run and pass them in. The card is written where `output_path` says (relative to the working directory here), and you attach it to the run yourself.

```python
from py_mlflow import create_model_card

logged_fit = load_model(f"runs:/{run_id}/model")
logged_metrics = client.get_run(run_id).data.metrics

card = create_model_card(
    logged_fit,
    metrics={k: logged_metrics[k] for k in ("rmse", "mae", "r_squared")} | {"n_test": len(test)},
    data_info={
        "dataset_name": "daily_demand",
        "n_samples": len(train),
        "n_features": len(features),
        "date_range": "synthetic, 300 days",
        "refresh_cadence": "weekly",
    },
    output_path="MODEL_CARD.md",
)
client.log_artifact(run_id, "MODEL_CARD.md")

print(type(card).__name__, "| file written:", os.path.exists("MODEL_CARD.md"))
print(sorted(a.path for a in client.list_artifacts(run_id)))
print([line for line in card.splitlines() if line.startswith("## ")])
```

```text
str | file written: True
['MODEL_CARD.md', 'model']
['## Model Details', '## Intended Use', '## Training Data', '## Performance Metrics', '## Model Parameters', '## Ethical Considerations', '## Limitations', '## Trade-offs', '## Usage Example', '## Contact']
```

Those ten sections are always there, except `## Model Parameters`, which appears only when the model spec has arguments. Here is the part the function fills in. The `**Generated:**` line holds the wall-clock time of the call, so it is left out of the print, as are the blank lines.

```python
body = "## Model Details" + card.split("## Model Details")[1].split("## Ethical Considerations")[0]
print("\n".join(line for line in body.splitlines() if line.strip() and not line.startswith("**Generated:**")))
```

```text
## Model Details
**Model Type:** linear_reg
**Engine:** sklearn
**Mode:** regression
**Pipeline:** Workflow with preprocessing
## Intended Use
**Primary Use Case:** [Describe the primary use case]
**Users:** [Describe intended users]
**Out-of-Scope Uses:** [Describe inappropriate uses]
## Training Data
**Dataset:** daily_demand
**Training Samples:** 300
**Features:** 3
**Date Range:** synthetic, 300 days
**Refresh Cadence:** weekly
## Performance Metrics
| Metric | Value |
|--------|-------|
| RMSE | 6.1984 |
| MAE | 4.9941 |
| R_SQUARED | 0.9097 |
| N_TEST | 100 |
## Model Parameters
- **intercept:** True
- **penalty:** 0.01
- **mixture:** 0.0
```

Three things to read off that output. Metric names are upper-cased. The float metrics are rounded to four decimals while the integer `n_test` is printed as given. `Refresh Cadence` is the custom `refresh_cadence` key.

Everything else in the card is a placeholder in square brackets. The remaining sections are Ethical Considerations, Limitations, Trade-offs, a fixed Usage Example (a `load_model("path/to/model")` snippet with a literal placeholder path) and Contact.

```python
import re

print(re.findall(r"\[[A-Z][^\]]*\]", card))

bare = create_model_card(fit)
print([line for line in bare.splitlines() if line.startswith("[Provide")])
```

```text
['[Describe the primary use case]', '[Describe intended users]', '[Describe inappropriate uses]', '[Describe any ethical considerations, biases, or fairness concerns]', '[Describe model limitations and known failure modes]', '[Describe trade-offs made during model development]', '[Name/Team]', '[Contact email]']
['[Provide training data information]', '[Provide performance metrics]']
```

> **Warning:** A card with the placeholders still in it is a template. The function cannot know the intended use or the limitations. Edit the file before you attach it to a run or a pull request.

For a `NestedWorkflowFit` the Model Details section gains two lines, `**Grouped Model:** Yes (group column: ...)` and `**Number of Groups:** ...`, and the model type is read from the first group's fit.

> **Note:** `py_mlflow` has two card builders. `create_model_card` is a function that returns a string in one call. The `ModelCard` class (Chapter 84) is an object you add sections to; it profiles the training data, exports HTML and has its own `log_to_mlflow()`. Use the function for a quick template and the class when the card is built up in code.

Two calls fail, both with errors from Python and not from the library:

```python
try:
    create_model_card(fit, data_info={"n_samples": "300"})
except Exception as e:
    print(type(e).__name__, "|", e)

try:
    create_model_card(fit, output_path=os.path.join("reports", "MODEL_CARD.md"))
except Exception as e:
    print(type(e).__name__, "|", e.strerror)
```

```text
ValueError | Cannot specify ',' with 's'.
FileNotFoundError | No such file or directory
```

`n_samples` is formatted with a thousands separator, so it must be a number. The output folder must already exist.

## Monitoring data for one batch

`create_monitoring_dashboard_data` takes the training-time reference data, one batch of production data, the predictions for that batch and, when you have them, the actuals. It returns a plain dict you can hand to a dashboard or an alerting job. It does not plot, does not log and does not contact MLflow; `model_name` is only a label copied into the result.

The signature is `create_monitoring_dashboard_data(model_name, reference_data, current_data, predictions, actuals=None)`.

The production batch below has higher prices than the training data (10 to 14 against 8 to 12). The relationship between price and demand is unchanged.

```python
from py_mlflow import create_monitoring_dashboard_data

batch = make_demand(105, 120, 10, 14)
batch_pred = fit.predict(batch)

dash = create_monitoring_dashboard_data(
    model_name="DemandModel",
    reference_data=train[features],
    current_data=batch[features],
    predictions=batch_pred,
    actuals=batch[["demand"]],
)
print(list(dash))
print(sorted(dash["model_info"]))
print({k: round(v, 4) for k, v in dash["prediction_stats"].items()})
print({k: round(v, 4) for k, v in dash["performance"].items()})
```

```text
['model_info', 'drift_status', 'performance', 'prediction_stats', 'alerts']
['name', 'timestamp']
{'count': 120, 'mean': 86.8131, 'std': 16.8697, 'min': 51.7541, 'max': 140.2745, 'nan_count': 0}
{'rmse': 6.0216, 'mae': 4.9212, 'r_squared': 0.8886}
```

The five keys are:

- `model_info`: the name you passed and an ISO timestamp of the call.
- `drift_status`: the full result of `detect_data_drift(reference_data, current_data)` with its defaults, a Kolmogorov-Smirnov test per shared numeric column at a p-value threshold of 0.05 (Chapter 84). There is no argument to change the test or the threshold here.
- `prediction_stats`: count, mean, standard deviation, min, max and NaN count of the `.pred` column.
- `performance`: RMSE, MAE and R-squared of `.pred` against the actuals. Empty when `actuals` is `None`.
- `alerts`: a list of dicts with `type`, `severity` and `message`.

```python
drift = dash["drift_status"]
print(drift["summary"])
print(drift["drifted_features"])
for col in features:
    s = drift["drift_scores"][col]
    print(col, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
print(dash["alerts"])
```

```text
{'n_features_checked': 3, 'n_features_drifted': 1, 'method': 'ks', 'threshold': 0.05}
['price']
price {'score': 0.0, 'drifted': True, 'ref_mean': 10.0537, 'curr_mean': 12.0161, 'ref_std': 1.1284, 'curr_std': 1.1197}
promo {'score': 0.9999, 'drifted': False, 'ref_mean': 0.3, 'curr_mean': 0.2667, 'ref_std': 0.4583, 'curr_std': 0.4422}
temp {'score': 0.4238, 'drifted': False, 'ref_mean': 15.0744, 'curr_mean': 15.4725, 'ref_std': 4.9439, 'curr_std': 4.3787}
[{'type': 'drift', 'severity': 'warning', 'message': 'Data drift detected in 1 features', 'features': ['price']}]
```

`score` is the p-value, so a small score means drift. The columns are collected through a Python set, so the order of `drifted_features` and `drift_scores` is not fixed between sessions; sort them before you print or compare. Price is flagged and the other two are not. Accuracy held up (R-squared 0.89) because the model is linear and the relationship did not change: drift in an input is a reason to watch accuracy and does not prove that it has fallen.

![Three histograms comparing the training reference with the production batch. Price has shifted right with a Kolmogorov-Smirnov p-value below 0.0001, while promo and temp overlap closely with p-values of 0.9999 and 0.4238.](../images/ch104_drift_batch.png)

*Training reference against the production batch for each feature, synthetic demand data from this chapter (price 10 to 14 in the batch against 8 to 12 in training).*

```mermaid
flowchart TD
    A["create_monitoring_dashboard_data"] --> B["drift_status: KS test per numeric column"]
    A --> C["prediction_stats: the .pred column"]
    A --> D["performance: .pred against actuals"]
    B -->|"any column flagged"| E["alert: drift, warning"]
    C -->|"any NaN prediction"| F["alert: prediction_quality, error"]
    D -->|"R-squared below 0.5"| G["alert: performance, warning"]
```

Three kinds of alert exist. A `drift` alert fires when any column is flagged. A `prediction_quality` alert fires when any prediction is NaN. A `performance` alert fires when R-squared is below 0.5, a fixed rule. The next batch has a changed price response, and one NaN is put into its predictions:

```python
changed = make_demand(106, 120, 8, 12, price_slope=-30.0)
changed_pred = fit.predict(changed)
changed_pred.loc[changed_pred.index[0], ".pred"] = np.nan

dash2 = create_monitoring_dashboard_data(
    "DemandModel", train[features], changed[features], changed_pred, changed[["demand"]]
)
for alert in dash2["alerts"]:
    print(alert)
print({k: round(v, 4) for k, v in dash2["performance"].items()})
```

```text
{'type': 'prediction_quality', 'severity': 'error', 'message': '0.8% of predictions are NaN'}
{'type': 'performance', 'severity': 'warning', 'message': 'Low R² value: -25.911'}
{'rmse': 182.7122, 'mae': 181.3211, 'r_squared': -25.9108}
```

Both problems were reported. Note what the function did with the NaN: it raised a `prediction_quality` alert and still returned RMSE, MAE and R-squared as numbers. Check `prediction_stats["nan_count"]` yourself, and decide whether a batch with missing predictions should be scored at all.

### Three ways to get wrong accuracy without an error

The function is forgiving about `actuals`, and each kind of forgiveness can hide a mistake.

```python
def perf(**kwargs):
    out = create_monitoring_dashboard_data("DemandModel", train[features], batch[features], **kwargs)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["performance"].items()}


print("1 whole frame   ", perf(predictions=batch_pred, actuals=batch))
print("2 short actuals ", perf(predictions=batch_pred, actuals=batch[["demand"]].iloc[:40]))
print("3 shuffled rows ", perf(predictions=batch_pred, actuals=batch[["demand"]].sample(frac=1, random_state=0)))
print("4 no .pred      ", perf(predictions=batch_pred.rename(columns={".pred": "prediction"}), actuals=batch[["demand"]]))
```

```text
1 whole frame    {'rmse': 76.8443, 'mae': 74.797, 'r_squared': -4709.3269}
2 short actuals  {'rmse': 6.1167, 'mae': 4.92, 'r_squared': 0.8429}
3 shuffled rows  {'rmse': 26.4895, 'mae': 20.6735, 'r_squared': -1.1566}
4 no .pred       {'error': "create_monitoring_dashboard_data requires a '.pred' column in `predictions` to compute performance metrics; got columns ['prediction']."}
```

1. A DataFrame of actuals is read by position: its first column is used (or a column named `.pred` if there is one). Passing the whole batch scored the predictions against `price`.
2. Predictions and actuals of different lengths are both cut to the shorter length. Forty actuals gave a metric on the first forty rows, with no warning.
3. Rows are matched by position and the index is ignored. Shuffled actuals are scored against the wrong predictions.
4. A predictions frame without a `.pred` column does not raise. The message is stored under `performance["error"]`, `prediction_stats` is empty, and no alert is added.

> **Tip:** Pass `actuals=batch[["demand"]]`, one column, in the same row order as the predictions, and check `"error" not in dash["performance"]` before you read the numbers.

Leave the outcome out of `reference_data` and `current_data` unless you want it tested for drift too: every shared numeric column is tested.

## Overlap: can the two groups be compared at all?

A causal effect compares what happened to treated units with what would have happened to them untreated. With observational data the second half is estimated from control units that look like the treated ones. Overlap, also called positivity or common support, is the condition that makes this possible: for every covariate profile in the data, the probability of treatment is strictly between 0 and 1. That probability is the propensity score, `e(x) = P(T=1 | X)`.

When overlap fails there are regions where only treated units, or only controls, exist. An estimate there is not a comparison. An outcome model extrapolates into a region where it saw no data, and a weighting estimator divides by propensities near 0 or 1, so a few units get very large weights. The estimate may still print with a tidy confidence interval. The overlap plot is how you find out.

`overlap_plot` draws the propensity scores of the two groups as overlaid histograms, with dashed lines at the trimming bounds.

```python
from py_causal import aipw_ate, overlap_plot

print(inspect.signature(overlap_plot))
```

```text
(source: Union[pandas.core.frame.DataFrame, Any], data: Optional[pandas.core.frame.DataFrame] = None, treatment: Optional[str] = None, covariates: Optional[List[str]] = None, propensity_C: float = 1.0, nbins: int = 40, title: str = 'Propensity Score Overlap (Common Support)', trim_lower: Optional[float] = 0.01, trim_upper: Optional[float] = 0.99) -> 'plotly.graph_objects.Figure'
```

`source` decides how the scores are obtained:

| `source` | Scores come from |
|---|---|
| A data frame, with `treatment=` and `covariates=` | A logistic regression on standardised covariates, fitted inside the call. `propensity_C` is its inverse regularisation strength |
| The frame returned by `overlap_check()` (columns `propensity_score`, `treatment`) | That frame, as is |
| An `AIPWEstimate` from `aipw_ate()` | The estimate's stored scores for the rows it kept after trimming |

`nbins` and `title` style the histogram. `trim_lower` and `trim_upper` only place the two dashed lines (pass `None` to drop one); they do not remove any rows from the plot. The `data` parameter is accepted and not used by any of the three styles.

> **Note:** Chapter 67 shows `plot_propensity_overlap(propensity_df)`. That function takes only the `overlap_check()` frame and draws no trimming lines. `overlap_plot` accepts all three inputs.

### Good overlap and poor overlap

Both data sets below have a true effect of 2.0 and treatment that depends on the covariates. `strength` sets how strongly.

```python
def make_causal(strength, seed=104, n=2000):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-strength * (x1 + 0.5 * x2)))
    treated = rng.binomial(1, p)
    y = 1 + 2.0 * treated + 1.5 * x1 + x2 + rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "treated": treated, "y": y})


covs = ["x1", "x2"]
good, poor = make_causal(0.5), make_causal(4.0)

fig_good = overlap_plot(good, treatment="treated", covariates=covs)
fig_poor = overlap_plot(poor, treatment="treated", covariates=covs)

print(type(fig_good).__module__.split(".")[0], type(fig_good).__name__)
print([(t.type, t.name, len(t.x), t.nbinsx, t.opacity) for t in fig_good.data])
print(fig_good.layout.title.text, "|", fig_good.layout.barmode, "|", fig_good.layout.xaxis.range)
print(fig_good.layout.xaxis.title.text, "|", fig_good.layout.yaxis.title.text)
print([(s.type, s.x0, s.line.dash) for s in fig_good.layout.shapes], [a.text for a in fig_good.layout.annotations])
```

```text
plotly Figure
[('histogram', 'Control', 984, 40, 0.6), ('histogram', 'Treated', 1016, 40, 0.6)]
Propensity Score Overlap (Common Support) | overlay | (0, 1)
Propensity Score  e(x) = P(T=1 | X) | Count
[('line', 0.01, 'dash'), ('line', 0.99, 'dash')] ['trim low', 'trim high']
```

The return value is a Plotly `Figure` and nothing else: two histogram traces named `Control` and `Treated`, an x-axis fixed to 0 to 1, and two dashed lines. Call `fig.show()` or `fig.write_html(...)` to see it. There are no summary numbers, but each trace's `x` holds the raw scores, so you can compute your own:

```python
def support(fig, lower=0.01, upper=0.99):
    rows = []
    for t in fig.data:
        x = np.asarray(t.x)
        rows.append({"group": t.name, "n": len(x), "min": x.min(), "max": x.max(),
                     "share_outside": np.mean((x < lower) | (x > upper))})
    return pd.DataFrame(rows).round(4)


print(support(fig_good).to_string(index=False))
print()
print(support(fig_poor).to_string(index=False))
```

```text
  group    n    min    max  share_outside
Control  984 0.1131 0.8175            0.0
Treated 1016 0.1243 0.9102            0.0

  group    n   min    max  share_outside
Control 1023 0.000 0.9844         0.3392
Treated  977 0.018 1.0000         0.3306
```

In the good case every score is between 0.11 and 0.91, so both histograms cover the same range. In the poor case a third of each group sits outside the 0.01 to 0.99 lines: controls pile up at 0 and treated units at 1. On screen that is two spikes at the edges with little in between.

![Two histograms of propensity scores for control and treated units with dashed trim lines at 0.01 and 0.99. At strength 0.5 both groups spread between about 0.1 and 0.9 and overlap. At strength 4.0 the controls pile up near 0 and the treated near 1, with 0.34 and 0.33 of each group outside the trim lines.](../images/ch104_overlap_good_vs_poor.png)

Figure: the propensity scores held in the two `overlap_plot` figures, redrawn with matplotlib from the plotly traces. The left panel has common support and the right panel has two spikes at the edges.

Overlap is not balance. `balance_check` (Chapter 67) reports imbalance in both data sets. Imbalance can be adjusted for when there is overlap. Without overlap it cannot.

### What poor overlap does to the estimate

`aipw_ate` (Chapter 157) drops rows whose propensity is outside `[trim_lower, trim_upper]` and reports how many.

```python
for name, d in (("good", good), ("poor", poor)):
    naive = d.loc[d.treated == 1, "y"].mean() - d.loc[d.treated == 0, "y"].mean()
    est = aipw_ate(d, "y", "treated", covs)
    print(name, "| naive", round(naive, 4), "| aipw", round(est.ate, 4), "| se", round(est.std_error, 4),
          "| trimmed", est.n_trimmed, "| used", est.n_used)

est_poor = aipw_ate(poor, "y", "treated", covs)
print(support(overlap_plot(est_poor)).to_string(index=False))
```

```text
good | naive 2.9314 | aipw 1.9353 | se 0.0485 | trimmed 0 | used 2000
poor | naive 4.7711 | aipw 1.8619 | se 0.1332 | trimmed 665 | used 1335
  group   n    min    max  share_outside
Control 676 0.0104 0.9864            0.0
Treated 659 0.0196 0.9900            0.0
```

With good overlap the estimate is 1.94 on all 2000 rows. With poor overlap 665 rows are dropped, the standard error is nearly three times larger, and the number describes the 1335 units that remain and not the population you started with.

> **Warning:** `overlap_plot(aipw_estimate)` shows the rows that survived trimming, so it always looks tidy at the edges: the table above has `share_outside` of 0 for the same data that failed a moment ago. To judge overlap, plot the raw data (or the `overlap_check()` frame) and read `n_trimmed` from the estimate.

### What to do when overlap is poor

- **Say what population the estimate covers.** After trimming it is the effect for units that could plausibly have gone either way. Report `n_trimmed` and `n_used` next to the estimate.
- **Check sensitivity to the bounds.** If the estimate moves a lot as the bounds tighten, it rests on the trimmed region.
- **Restrict the question.** Find the covariate range where both groups exist and estimate the effect there, stating the restriction.
- **Look at the propensity model.** A covariate that almost determines treatment (an eligibility rule, for example) cannot be adjusted for. It defines who the study is about.
- **Do not report an effect for the region with no support.** No estimator in Chapter 67 can produce one from data that is not there.

### Errors and one silent drop

```python
for label, call in (
    ("no treatment/covariates", lambda: overlap_plot(poor)),
    ("not a frame", lambda: overlap_plot([0.2, 0.8])),
    ("unknown column", lambda: overlap_plot(poor, treatment="treatment", covariates=covs)),
):
    try:
        call()
    except Exception as e:
        print(label, "->", type(e).__name__, "|", e)

three_arm = poor.copy()
three_arm.loc[three_arm.x1 > 2, "treated"] = 2
fig3 = overlap_plot(three_arm, treatment="treated", covariates=covs)
print(three_arm.treated.value_counts().sort_index().to_dict(), [(t.name, len(t.x)) for t in fig3.data])
try:
    aipw_ate(three_arm, "y", "treated", covs)
except ValueError as e:
    print("aipw_ate ->", e)
```

```text
no treatment/covariates -> ValueError | When passing a raw data DataFrame, both 'treatment' and 'covariates' must be provided so a propensity model can be fit.
not a frame -> TypeError | overlap_plot() expects a data DataFrame, a propensity-score DataFrame, or an AIPWEstimate; got list.
unknown column -> KeyError | 'treatment'
{0: 1023, 1: 927, 2: 50} [('Control', 1023), ('Treated', 927)]
aipw_ate -> Treatment column 'treated' must be binary 0/1; found values [0, 1, 2].
```

`overlap_plot` does not check that the treatment is 0/1. Rows with any other value are left out of both histograms without a message (50 rows here), where `aipw_ate` refuses the same data.

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| `validate_model_exists("runs:/<id>/model")` or a `models:/` URI | Returns `False` for a model that exists; URIs are not resolved | Pass a directory; download run artifacts first, or use `list_registered_models()` |
| Shipping the card as generated | Eight `[...]` placeholders remain (intended use, limitations, contact, ...) | Edit the Markdown file, then log it |
| Expecting `create_model_card` to pull metrics from the run | It reads only the fit object; without `metrics=` the section says `[Provide performance metrics]` | Pass `client.get_run(run_id).data.metrics` |
| `data_info={"n_samples": "300"}` | `ValueError: Cannot specify ',' with 's'.` | Pass an int |
| `output_path` in a folder that does not exist | `FileNotFoundError` | Create the folder first |
| `actuals=batch` (whole frame) | First column is scored as the actual; here R-squared was -4709 with no error | `actuals=batch[["demand"]]` |
| Actuals shorter than, or ordered differently from, predictions | Truncated to the shorter length and matched by position, silently | Align and check lengths yourself |
| Predictions without a `.pred` column | No exception and no alert; `performance == {"error": ...}`, `prediction_stats == {}` | Pass the frame from `fit.predict()` and check for the `error` key |
| Reading `performance` without looking at `alerts` | A batch with NaN predictions still returns RMSE, MAE and R-squared as numbers; only the `prediction_quality` alert says so | Check `prediction_stats["nan_count"]` and `alerts` first |
| Judging overlap from `overlap_plot(aipw_estimate)` | Only post-trimming rows are drawn, so the edges always look clean | Plot the raw data and read `n_trimmed` |
| Passing `trim_lower=0.05` to `overlap_plot` to trim | Only the dashed line moves; all rows stay in the histogram | Trim in `aipw_ate`, or filter the scores yourself |
| A treatment column with values other than 0/1 | Those rows vanish from the plot with no message | Recode to 0/1 first |

## Summary

- `create_model_card(model_fit, metrics=None, data_info=None, output_path=None)` returns a Markdown string and optionally writes it. It fills in model type, engine, mode, model arguments, your metrics and your data description. The rest is placeholders for you to complete. It does not read from or write to MLflow; load the fit and metrics from the run, then `log_artifact` the file.
- `validate_model_exists(path)` is a `True`/`False` check on a local model directory. It never raises and does not understand MLflow URIs.
- `create_monitoring_dashboard_data(model_name, reference_data, current_data, predictions, actuals=None)` returns a dict with `model_info`, `drift_status`, `performance`, `prediction_stats` and `alerts`. Drift uses the KS test at 0.05 and the performance alert uses R-squared below 0.5; neither can be changed through this function. Actuals are matched by position.
- `overlap_plot(source, ...)` returns a Plotly figure of treated and control propensity histograms. It returns no numbers, but the scores are in `fig.data[i].x`.
- Poor overlap means the data cannot answer the question for part of the population. Trim, say what was trimmed, and narrow the claim.

## Exercises

1. Fit a `rand_forest` workflow on `make_demand(104, 400, 8, 12)` and write its model card. Which lines of the card differ from the ridge card, and which placeholders would you fill in differently for a tree model?
2. Write a function `card_is_complete(text)` that returns `False` while any `[...]` placeholder from `create_model_card` remains. Test it on a generated card and on an edited one.
3. Score the shifted-price batch with the random forest from exercise 1 and build the dashboard dict. Compare `performance` and `alerts` with the ridge result in this chapter and explain the difference.
4. Call `detect_data_drift` directly on the same frames with `threshold=0.01` and with `method="simple"`. Which columns are flagged in each case, and how does that differ from `dash["drift_status"]`?
5. Generate `make_causal(strength)` for strengths 0.5, 1, 2 and 4. For each, record the share of scores outside 0.01 to 0.99 from the raw-data `overlap_plot`, and `n_trimmed` and `std_error` from `aipw_ate`. At what strength would you stop reporting a population-wide effect?
