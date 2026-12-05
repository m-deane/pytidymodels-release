# Chapter 29: When Should You Trust Predictions

![Part IV opener: several forecast lines merging into one that fans out into a soft prediction band, with a night owl at its edge.](../images/art/art-part04-uncertainty.jpg)

![Concept visual: a tightrope walker made of light above a safety net that catches falling points, illustrating a coverage guarantee.](../images/art/concept-ch19-conformal-safety-net.jpg)

## Learning Objectives

- Understand why point predictions alone are insufficient for decision-making
- Apply conformal prediction to generate distribution-free prediction intervals
- Choose among 5 conformal methods: split, cv+, jackknife+, enbpi, and auto
- Use `conformal_predict()` on fitted workflows for single and multiple confidence levels
- Compare conformal methods across models with `WorkflowSet.compare_conformal()`
- Understand the finite-sample coverage guarantee that makes conformal prediction unique
- Decide when to wrap a point model (this chapter) vs fit a quantile model (`boost_tree(quantiles=)`, `quantile_reg`), covered in Chapter 30

## The Problem with Point Predictions

A model predicts tomorrow's sales will be 142 units. Should you stock 142 units? If you do, you will be wrong --- no model predicts perfectly. The question is: how wrong might you be?

Prediction intervals quantify this uncertainty. Instead of a single number, you get a range: "tomorrow's sales will be between 125 and 159 units with 95% confidence." Now you can make an informed stocking decision.

Traditional prediction intervals (from linear regression or bootstrapping) rely on distributional assumptions --- normality of residuals, homoscedasticity, or large-sample asymptotics. These assumptions often fail in practice. Conformal prediction provides intervals that are valid without any distributional assumptions.

An interval says how far the point might miss. Part XII asks which inputs the point is leaning on. [Chapter 134](34-sensitivity-analysis.md) perturbs those inputs on held-out rows with `fit.sensitivity(data, method="pfi")`. Pass `perturb="raw"` when the model is a raw-path time series fit, and name the exogenous columns. The date column is not one of them.

## Conformal Prediction: Distribution-Free Intervals

Conformal prediction is a framework for constructing prediction intervals with a finite-sample coverage guarantee:

> If the data are exchangeable (roughly: identically distributed and order does not matter), conformal prediction intervals at level 1-alpha will contain the true value at least (1-alpha) fraction of the time, regardless of the model or data distribution.

This is a remarkable property: no matter how complex your model, how skewed your data, or how small your sample, the coverage guarantee holds.

### How It Works

The core idea is simple:

1. Fit a model on calibration data
2. Compute residuals (nonconformity scores) on held-out calibration data
3. Use the distribution of these residuals to construct intervals for new predictions

The interval width adapts to the model's actual errors and needs no theoretical assumptions.

![Style A: predict() is a single ŷ with no width; conformal_predict scores residuals and takes a quantile, giving a coverage band instead of a parametric CI.](../images/style-a/sa_ch19_point_vs_conformal.png)

![Five conformal methods on one API: split (fast, needs n > 1/α), cv+ (OOF, better on short series), jackknife+ (leave-one-out), enbpi (serial dependence), auto (picks from data size). Coverage is the contract; width is the cost.](../images/ch19_conformal_methods.png)

```mermaid
graph LR
    subgraph "Step 1: Calibrate"
        CAL[Calibration Set] --> RES[Compute Residuals]
        RES --> DIST[Residual Distribution]
    end
    subgraph "Step 2: Predict"
        NEW[New Observation] --> PRED[Point Prediction]
        DIST --> INT[± Quantile]
        PRED --> INT
        INT --> CI[Prediction Interval<br/>95% coverage]
    end
    style DIST fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style CI fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

![Conformal Prediction Intervals: The blue shaded region shows the 95% prediction interval around the red prediction line. Green dots are actual observations. Coverage measures the fraction of actuals falling within the interval.](../images/ch19_conformal_intervals.png)

## The 5 Conformal Methods

py-tidymodels implements 5 conformal methods, each with different trade-offs:

| Method | Complexity | Data Efficiency | Interval Tightness |
|--------|-----------|----------------|---------------------|
| `split` | O(1) | Low (wastes half the data) | Widest |
| `cv+` | O(K) | Good (uses all data) | Moderate |
| `jackknife+` | O(n) | Best (leave-one-out) | Tightest |
| `enbpi` | O(1) | Good | For time series |
| `auto` | Varies | Varies | Automatic selection |

![Conformal Method Comparison: Average prediction interval width across 5 conformal methods. Split produces the widest intervals (28.3), Jackknife+ the tightest (18.9). CV+ balances efficiency and width (21.7). Tighter intervals provide more useful uncertainty estimates for decision-making.](../images/ch19_method_comparison.png)

### Split Conformal

The simplest method. Split the data in half: fit the model on one half, compute residuals on the other. Fast but wastes half the data for calibration:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.workflowset import WorkflowSet
rng = np.random.default_rng(2026)
n = 80
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "x": rng.normal(0, 1, n),
})
frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.4, n)
train_data, test_data = frame.iloc[:60], frame.iloc[60:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)
panel_data = pd.concat([
    frame.assign(store_id="a"),
    frame.assign(store_id="b", y=frame["y"] + 0.5),
], ignore_index=True)

preds = wf_fit.conformal_predict(test_data, alpha=0.05, method="split")
print(preds.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', '.pred', '.conf_method', '.pred_lower', '.pred_upper', '.conf_alpha', '.conf_coverage']</div>

### CV+ Conformal

Uses cross-validation residuals. More data-efficient than split:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.workflowset import WorkflowSet
rng = np.random.default_rng(2026)
n = 80
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "x": rng.normal(0, 1, n),
})
frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.4, n)
train_data, test_data = frame.iloc[:60], frame.iloc[60:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)
panel_data = pd.concat([
    frame.assign(store_id="a"),
    frame.assign(store_id="b", y=frame["y"] + 0.5),
], ignore_index=True)

preds = wf_fit.conformal_predict(
    test_data,
    alpha=0.05,
    method="cv+",
    cv=5,        # 5-fold cross-validation
)
```

### Jackknife+ Conformal

Leave-one-out residuals. Most data-efficient and typically produces the tightest intervals, but requires refitting the model n times:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.workflowset import WorkflowSet
rng = np.random.default_rng(2026)
n = 80
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "x": rng.normal(0, 1, n),
})
frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.4, n)
train_data, test_data = frame.iloc[:60], frame.iloc[60:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)
panel_data = pd.concat([
    frame.assign(store_id="a"),
    frame.assign(store_id="b", y=frame["y"] + 0.5),
], ignore_index=True)

preds = wf_fit.conformal_predict(test_data, alpha=0.05, method="jackknife+")
```

### EnbPI (Ensemble Batch Prediction Intervals)

Designed specifically for time series data, where the exchangeability assumption is violated. EnbPI uses an ensemble approach that accounts for temporal dependence:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.workflowset import WorkflowSet
rng = np.random.default_rng(2026)
n = 80
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "x": rng.normal(0, 1, n),
})
frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.4, n)
train_data, test_data = frame.iloc[:60], frame.iloc[60:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)
panel_data = pd.concat([
    frame.assign(store_id="a"),
    frame.assign(store_id="b", y=frame["y"] + 0.5),
], ignore_index=True)

preds = wf_fit.conformal_predict(test_data, alpha=0.05, method="enbpi")
```

### Automatic Selection

The `auto` method selects the most appropriate method based on the model type and data:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.workflowset import WorkflowSet
rng = np.random.default_rng(2026)
n = 80
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "x": rng.normal(0, 1, n),
})
frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.4, n)
train_data, test_data = frame.iloc[:60], frame.iloc[60:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)
panel_data = pd.concat([
    frame.assign(store_id="a"),
    frame.assign(store_id="b", y=frame["y"] + 0.5),
], ignore_index=True)

preds = wf_fit.conformal_predict(test_data, alpha=0.05, method="auto")
print(preds[".conf_method"].iloc[0])  # See which method was selected
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">jackknife+</div>

## Using `conformal_predict()`

### Basic Usage

```python title="95% conformal intervals on a fitted workflow"
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.rand_forest import rand_forest
from py_rsample.initial_split import initial_time_split

# synthetic data, 200 rows, seed 2026
rng = np.random.default_rng(2026)
n = 200
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 140 + 12 * data["x1"] - 6 * data["x2"] + rng.normal(scale=8, size=n)

split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()

wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(rand_forest())
wf_fit = wf.fit(train)

# 95% prediction intervals
preds = wf_fit.conformal_predict(test, alpha=0.05)
print(preds[[".pred", ".pred_lower", ".pred_upper"]].head())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        .pred  .pred_lower  .pred_upper
0  135.360154   114.275946   155.945943
1  162.507569   141.705442   183.567094
2  156.065864   134.959935   177.431494
3  129.690578   109.021691   151.307731
4  144.866843   123.716766   165.557820</div>

### Multiple Confidence Levels

Generate intervals at multiple levels simultaneously:

```python
preds = wf_fit.conformal_predict(
    test,
    alpha=[0.05, 0.10, 0.20],  # 95%, 90%, 80% intervals
)
print(preds.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['.pred', '.conf_method', '.pred_lower_95', '.pred_upper_95', '.pred_lower_90', '.pred_upper_90', '.pred_lower_80', '.pred_upper_80']</div>

With several levels the bounds come back as one suffixed pair per level (`.pred_lower_95`, `.pred_upper_95`, and so on) next to a single `.pred`.

### Separate Calibration Data

By default, `conformal_predict()` uses the training data for calibration. You can provide separate calibration data:

```python
# standalone setup so this block runs alone
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_rsample.initial_split import initial_time_split
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 60
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.2 * data["x1"] + rng.normal(scale=0.3, size=n)
split = initial_time_split(data, prop=0.75)
train, test = split.training(), split.testing()
validation_data = train.iloc[:12]
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg())
wf_fit = wf.fit(train)
test_data = test
panel_data = pd.concat([data.assign(store_id="a"), data.assign(store_id="b")], ignore_index=True)
folds = vfold_cv(train, v=3)
wf_set = WorkflowSet.from_cross({"f": "y ~ x1"}, {"lm": linear_reg()})

preds = wf_fit.conformal_predict(
    test,
    alpha=0.05,
    calibration_data=validation_data,
)
```

## Via `extract_outputs()`

`extract_outputs()` does not take a conformal argument. It returns the three frames. Intervals are attached afterwards with `add_conformal_intervals()`, which this chapter uses in the gas example below.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
frame = pd.DataFrame({"x": rng.normal(size=40)})
frame["y"] = frame["x"] + rng.normal(scale=0.2, size=40)
train, test = frame.iloc[:30], frame.iloc[30:]
wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train).evaluate(test)
outputs, coefficients, stats = wf_fit.extract_outputs()
print("pred_lower" in "".join(map(str, outputs.columns)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">False</div>

### Conformal Prediction for Panel Data

When you have grouped data modeled with `fit_nested()`, each group's model produces its own conformal intervals. `NestedWorkflowFit.conformal_predict()` routes the call to each group's fit (its `per_group_calibration` argument defaults to `True`):

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
rng = np.random.default_rng(2026)
n = 80
panel_data = pd.DataFrame({
    "x": rng.normal(size=n),
    "store_id": np.where(np.arange(n) < n // 2, "a", "b"),
})
panel_data["y"] = panel_data["x"] + rng.normal(scale=0.3, size=n)
test_data = panel_data.groupby("store_id").tail(4)
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
nested_fit = wf.fit_nested(panel_data, group_col="store_id")
intervals = nested_fit.conformal_predict(test_data, alpha=0.05, method="split")
print(sorted(intervals.columns))
```

Each group's intervals are calibrated on that group's own residuals, so a group with noisier data gets wider intervals. That is appropriate: a high-volume store may be easier to forecast than a low-volume one.

## Comparing Methods with `compare_conformal()`

To systematically compare conformal methods across multiple models:

```python
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree

formulas = ["y ~ x1 + x2 + x3"]
models = [linear_reg(), rand_forest(), boost_tree()]

import numpy as np
import pandas as pd
from py_yardstick.metrics import rmse, metric_set
rng = np.random.default_rng(2026)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = data["x1"] + rng.normal(scale=0.3, size=n)
train, test = data.iloc[:30], data.iloc[30:]
my_metrics = metric_set(rmse)
wf_set = WorkflowSet.from_cross(formulas=formulas, models=[linear_reg()])
comparison = wf_set.compare_conformal(test, alpha=0.05)
print(list(comparison.columns)[:4])
```

## Interpreting Conformal Intervals

Good conformal intervals have two properties:

1. **Coverage**: The true value falls within the interval at least (1-alpha) of the time. This is guaranteed by the conformal framework.
2. **Sharpness**: The intervals are as narrow as possible while maintaining coverage. Narrower intervals are more useful for decision-making.

![Coverage Calibration: Nominal coverage (x-axis) vs actual coverage (y-axis) for three conformal methods. Points on the diagonal line indicate perfect calibration. CV+ and Jackknife+ track the diagonal closely, while Split tends to slightly undercover at high confidence levels.](../images/ch19_coverage.png)

A model with wide conformal intervals is not necessarily bad --- it may simply be reporting high uncertainty. A model with narrow intervals is more useful, provided coverage holds.

### Practical Example

```python
# standalone setup so this block runs alone
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_rsample.initial_split import initial_time_split
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 300
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.2 * data["x1"] + rng.normal(scale=0.3, size=n)
split = initial_time_split(data, prop=0.75)
train, test = split.training(), split.testing()
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg())
wf_fit = wf.fit(train)

preds = wf_fit.conformal_predict(test, alpha=0.05, method="cv+")

# Check empirical coverage
actual = test["y"]
coverage = np.mean(
    (actual >= preds[".pred_lower"]) & (actual <= preds[".pred_upper"])
)
print(f"Empirical coverage: {coverage:.1%}")  # close to 95%, up to sampling noise

# Check average interval width
avg_width = (preds[".pred_upper"] - preds[".pred_lower"]).mean()
print(f"Average interval width: {avg_width:.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Empirical coverage: 94.7%
Average interval width: 1.10</div>

The test set has 75 rows, so one row moves the coverage figure by about 1.3 points. The guarantee is on average over calibration draws, not a floor on every test set; on a small test set the observed figure can sit a point or two either side of 95%.

## When to Use Conformal Prediction

Conformal prediction is appropriate whenever you need prediction intervals:

- **Risk management**: Financial forecasts, inventory planning
- **Safety-critical applications**: Medical predictions, structural engineering
- **Model comparison**: Tighter intervals (with coverage) indicate a more informative model
- **Anomaly detection**: Observations outside the conformal interval are potential anomalies

The coverage guarantee holds under exchangeability. For time series data, use `method="enbpi"` which relaxes this assumption.

Conformal is the wrap-*any*-model path. If the decision is a *named percentile* (90th percentile of demand) rather than a coverage SLA, fit `quantile_reg(quantile=)` or `boost_tree(quantiles=[0.05, 0.5, 0.95])` instead, and score with `pinball_loss` / `quantile_score` rather than Winkler. Chapter 13 defines pinball; Chapter 81 shows two `set_args(quantile=)` workflows; Chapter 182 catalogs `.pred_q*`. **Chapter 30** is the decision lesson that consolidates those pieces.

> **R Equivalent:** R's tidymodels ecosystem addresses prediction intervals through the `probably` package, which takes a different approach (calibration curves and probability thresholds). py-tidymodels uses conformal prediction via the `mapie` library, providing a more formal coverage guarantee.

## Merging intervals into the outputs table with `add_conformal_intervals()`

`conformal_predict()` returns a frame of its own: `.pred`, the bounds and the `.conf_*` columns. `extract_outputs()` returns the observation table with `actuals`, `fitted`, `split`, `model` and `group`. Reports usually want one table. `py_parsnip.add_conformal_intervals(outputs_df, conformal_preds, on=None, how="left")` merges the interval columns into the outputs table. With `on=None` it aligns by index. Pass `on="date"` (or `["date", "group"]` for nested fits) to align by key.

The example uses daily German gas demand from `_md/__data/european_gas_demand_weather_data.csv`: 2021 and 2022 train a linear model on temperature and wind speed, and 2023 is held out.

```python
import warnings
import pandas as pd
from py_parsnip import linear_reg, add_conformal_intervals
from py_workflows import workflow
warnings.filterwarnings("ignore", category=UserWarning)  # sklearn feature-name notice

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[(gas["country"] == "Germany") & (gas["date"] >= "2021-01-01")].reset_index(drop=True)
train, test = de[de["date"] < "2023-01-01"], de[de["date"] >= "2023-01-01"]
wf_fit = (workflow().add_formula("gas_demand ~ temperature + wind_speed")
          .add_model(linear_reg()).fit(train).evaluate(test, inplace=False))
outputs, coefs, stats = wf_fit.extract_outputs()
conf = wf_fit.conformal_predict(test, alpha=0.1, method="split")
print(len(train), len(test), outputs.shape, conf.shape)
print(list(conf.columns))

combined = add_conformal_intervals(outputs, conf, on="date")
print(combined.shape)
print(combined.groupby("split")[".pred_lower"].apply(lambda s: s.notna().sum()).to_string())
```

```text
730 366 (1096, 12) (366, 7)
['date', '.pred', '.conf_method', '.pred_lower', '.pred_upper', '.conf_alpha', '.conf_coverage']
(1096, 18)
split
test     366
train      0
```

The merge kept all rows of `outputs` (the default `how="left"`). The 730 training rows have no interval, because `conformal_predict()` was only asked about the test rows. Six columns were added: the two bounds, `.conf_method`, `.conf_alpha`, `.conf_coverage`, and `.pred`, which is copied only because `outputs` has no `.pred` column of its own.

That `.pred` is not the same number as `fitted`. Check coverage on the test rows at the same time:

```python
import warnings
import pandas as pd
from py_parsnip import linear_reg, add_conformal_intervals
from py_workflows import workflow
warnings.filterwarnings("ignore", category=UserWarning)
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[(gas["country"] == "Germany") & (gas["date"] >= "2021-01-01")].reset_index(drop=True)
train, test = de[de["date"] < "2023-01-01"], de[de["date"] >= "2023-01-01"]
wf_fit = (workflow().add_formula("gas_demand ~ temperature + wind_speed")
          .add_model(linear_reg()).fit(train).evaluate(test, inplace=False))
outputs, _, _ = wf_fit.extract_outputs()
conf = wf_fit.conformal_predict(test, alpha=0.1, method="split")
combined = add_conformal_intervals(outputs, conf, on="date")
t = combined[combined["split"] == "test"]
print(t[["date", "actuals", "fitted", ".pred", ".pred_lower", ".pred_upper"]].head(3).round(0).to_string(index=False))
print("max |.pred - fitted|:", round(float((t[".pred"] - t["fitted"]).abs().max()), 1))
inside = t["actuals"].between(t[".pred_lower"], t[".pred_upper"])
print("test coverage:", round(inside.mean(), 3), "nominal:", t[".conf_coverage"].iloc[0])
print("mean width:", round(float((t[".pred_upper"] - t[".pred_lower"]).mean()), 0))
print(t.assign(inside=inside).groupby(t["date"].dt.quarter)["inside"].mean().round(3).to_string())
```

```text
      date  actuals  fitted   .pred  .pred_lower  .pred_upper
2023-01-01  34542.0 37268.0 38205.0      14900.0      61509.0
2023-01-02  51934.0 38985.0 40122.0      16818.0      63426.0
2023-01-03  60515.0 44573.0 46481.0      23177.0      69785.0
max |.pred - fitted|: 3190.5
test coverage: 0.934 nominal: 0.9
mean width: 46609.0
date
1    0.890
2    0.934
3    1.000
4    0.913
```

`method="split"` maps to MAPIE's `cv="split"`, which fits a fresh copy of the model on part of the training rows and calibrates on the rest. The model behind `.pred` is therefore not the one behind `fitted` (here the gap reaches about 3,200 on a day). Centre the band on `.pred`, not on `fitted`, when you plot it.

Coverage on 2023 is 0.934 against a nominal 0.90, but it is uneven: 0.890 in the first quarter, when demand is high and swings with the cold, and 1.000 in the third. A single coverage number hides that, so check it by season or by regime before you quote it.

> **Note:** `add_conformal_intervals()` raises `ValueError` if either frame is empty or the conformal frame has no `.pred_lower`/`.pred_upper` pair. With several alphas it carries the suffixed columns (`.pred_lower_95` and so on) instead.

## Summary

Conformal prediction provides distribution-free prediction intervals with finite-sample coverage guarantees:

1. `conformal_predict()` on `WorkflowFit` generates intervals with point predictions
2. Five methods trade off between speed, data efficiency, and interval tightness
3. `method="auto"` selects the best method automatically
4. Multiple confidence levels via `alpha=[0.05, 0.10, 0.20]`
5. `compare_conformal()` on `WorkflowSet` enables systematic method comparison
6. The coverage guarantee holds without distributional assumptions

## Exercises

1. **Coverage Verification**: Generate conformal intervals at alpha=0.05 on a test set of at least 200 observations. Compute the empirical coverage. Is it at or above 95%?

2. **Method Comparison**: For the same model, compare `"split"`, `"cv+"`, and `"jackknife+"` methods. Which produces the narrowest intervals? How do their coverages compare?

3. **Model and Interval Quality**: Generate conformal intervals for `linear_reg()`, `rand_forest()`, and `boost_tree()` on the same test data. Which model has the tightest intervals? Does the model with lowest RMSE also have the tightest conformal intervals?

4. **Multiple Alpha Levels**: Generate intervals at alpha = 0.01, 0.05, 0.10, and 0.20 (99%, 95%, 90%, 80%). Plot the interval width against alpha. Is the relationship linear?

5. **Time Series Intervals**: On a time series dataset, compare `method="cv+"` and `method="enbpi"`. Which produces better coverage? Is `enbpi` more appropriate given the temporal structure?
