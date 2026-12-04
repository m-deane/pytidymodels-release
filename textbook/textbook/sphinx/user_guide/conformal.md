# Conformal Prediction

py-tidymodels provides distribution-free prediction intervals with finite-sample coverage guarantees through conformal prediction methods.

## Overview

Conformal prediction provides:

* **Distribution-free**: no assumption about the residual distribution
* **Finite-sample guarantees**: coverage holds at the sample size you have, under exchangeability
* **Model-agnostic**: the same call works for any model that `conformal_predict` can refit
* **Adjustable coverage**: `alpha` is the miscoverage rate. `0.05` asks for 95% intervals.

## Methods

* **split**: one calibration holdout. Fast after the model is fit. On a small training set the calibration fold is capped at half the rows, so a very small `alpha` can be refused (see below).
* **cv+**: cross-validated scores. Pass `cv=` for the number of folds.
* **jackknife+**: leave-one-out scores. One refit per training row.
* **enbpi**: block-bootstrap intervals for a standard-path model that opts in with ensemble support. `method="auto"` does not select it for an ordinary linear regression.
* **auto**: picks from the methods the fitted estimator can support.

`extract_outputs()` does not take `conformal_alpha`. Intervals come from `conformal_predict`. A single `alpha` produces `.pred_lower` and `.pred_upper`. A list of alphas suffixes those columns with the coverage percent (`.pred_lower_90`, `.pred_upper_90`).

## Quick Start

`method="cv+"` with `cv=3` builds 95% intervals on a 32-row training set. Split conformal at `alpha=0.05` does not: MAPIE asks for more calibration rows than the half-sample cap can give.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
print(preds[[".pred", ".pred_lower", ".pred_upper"]].head().to_string(index=False))
```

## Basic Usage

### Direct Conformal Predict

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)

auto_preds = fit.conformal_predict(test, alpha=0.05, method="auto")
cv_preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
wide_preds = fit.conformal_predict(test, alpha=0.10, method="cv+", cv=3)
print(auto_preds[".conf_method"].iloc[0], cv_preds.shape[0], wide_preds[".pred_lower"].mean())
```

### Alongside extract_outputs()

Point predictions and residuals live on `extract_outputs()`. Conformal bounds live on the frame from `conformal_predict`. Align them by row order.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
outputs, _, _ = fit.extract_outputs()
preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
held_out = outputs.loc[outputs["split"] == "test", ["actuals", "fitted"]].reset_index(drop=True)
held_out[".pred_lower"] = preds[".pred_lower"].to_numpy()
held_out[".pred_upper"] = preds[".pred_upper"].to_numpy()
print(held_out.head().to_string(index=False))
```

## Method Details

### Split Conformal

Split conformal holds out a calibration slice of the training rows. For `alpha=0.05`, MAPIE needs at least 21 calibration scores, and this library will not spend more than half of the training rows on calibration. On 32 training rows that cap is 16, so `method="split", alpha=0.05` raises `ValueError`. `alpha=0.10` (90% intervals) fits in the same sample.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.10, method="split")
print(preds[".conf_method"].iloc[0], float(preds[".pred_upper"].mean() - preds[".pred_lower"].mean()))
```

**Pros**: One fit, then a cheap interval
**Cons**: The calibration rows are not used to estimate the point model, and a small `alpha` needs a longer series than this 40-row example

### CV+ (Cross-Validation+)

Cross-validated scores use every training row. `cv=3` is enough here for `alpha=0.05`.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
print(preds[[".pred", ".pred_lower", ".pred_upper"]].head(3).to_string(index=False))
```

**Pros**: Tighter use of a short series than split
**Cons**: One fit per fold

### Jackknife+

Jackknife+ refits once per training row. On 32 rows of `linear_reg` that is still a small job, and `alpha=0.05` is accepted.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="jackknife+")
print(preds[".conf_method"].iloc[0], preds.shape)
```

**Pros**: Uses a leave-one-out score
**Cons**: One refit per training row

### EnbPI (Ensemble Batch Prediction Intervals)

EnbPI is for a standard-path model that declares ensemble support. `method="auto"` on `linear_reg` does not select it. The call below shows the method `auto` actually chooses for this linear fit.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "y": y}
)
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="auto")
print(preds[".conf_method"].unique().tolist())
```

**Pros**: Designed for dependent forecast errors when the model supports it
**Cons**: Not selected for an ordinary linear regression

### Auto Selection

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="auto")
print(preds[".conf_method"].iloc[0])
```

On this linear fit, `auto` resolves to a cross-validated or split method the estimator supports. It does not resolve to `enbpi`.

## WorkflowSet Comparison

`compare_conformal` is a method of `WorkflowSet`, not of a fitted result. It fits each workflow on `data` and calibrates on that same frame, and it warns that the coverage is in-sample. The width column is `avg_interval_width`.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train = data.iloc[:32]
wf_set = WorkflowSet.from_cross(
    ["y ~ x1 + x2"],
    [linear_reg(), linear_reg(penalty=0.2)],
)
comparison = wf_set.compare_conformal(train, alpha=0.05, method="cv+")
print(comparison[["wflow_id", "avg_interval_width", "coverage"]].to_string(index=False))
```

## Visualization

`plot_forecast` draws the fit. Its first argument is the fit. It has no `date_column` argument and does not read a conformal prediction frame. Conformal bounds stay on the `conformal_predict` result; the forecast figure shows actuals and fitted values.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "y": y}
)
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
print(preds[[".pred_lower", ".pred_upper"]].mean().to_string())
fig = plot_forecast(fit, prediction_intervals=True, title="Linear fit")
print(type(fig).__name__)
```

## Coverage Verification

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
alpha = 0.05
preds = fit.conformal_predict(test, alpha=alpha, method="cv+", cv=3)
in_interval = (test["y"].to_numpy() >= preds[".pred_lower"].to_numpy()) & (
    test["y"].to_numpy() <= preds[".pred_upper"].to_numpy()
)
print(f"Target coverage: {1 - alpha:.0%}")
print(f"Empirical coverage: {in_interval.mean():.0%}")
```

A handful of test rows will not land on the nominal rate. The guarantee is about the procedure, not about one eight-row slice.

## A Dated Series

The same call works when the frame has a date column. `linear_reg` is not an EnbPI model; `method="cv+"` is the 95% interval used above.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 1.0 + 0.8 * x1 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)
outputs, _, _ = fit.extract_outputs()
print(preds[".conf_method"].iloc[0], outputs["fitted"].notna().sum())
```

## Multiple Coverage Levels

Passing a list of alphas changes the column names. `alpha=[0.20, 0.10]` writes `.pred_lower_80` / `.pred_upper_80` and `.pred_lower_90` / `.pred_upper_90`. There is no unsuffixed `.pred_lower` in that frame.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 + 1.2 * x1 - 0.6 * x2 + rng.normal(scale=0.35, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:32], data.iloc[32:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
preds = fit.conformal_predict(test, alpha=[0.20, 0.10], method="split")
combined = test.copy()
combined["lower_80"] = preds[".pred_lower_80"].to_numpy()
combined["upper_80"] = preds[".pred_upper_80"].to_numpy()
combined["lower_90"] = preds[".pred_lower_90"].to_numpy()
combined["upper_90"] = preds[".pred_upper_90"].to_numpy()
print(combined[["y", "lower_80", "upper_80", "lower_90", "upper_90"]].head(3).to_string(index=False))
```

## Nested Model Integration

Each group is calibrated on its own rows. With about nine training rows per store, split conformal at `alpha=0.25` fits; `alpha=0.05` does not, for the same calibration-size reason as the single-series split.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
rows = []
for store in ("A", "B"):
    x1 = rng.normal(size=16)
    y = 1.0 + 0.9 * x1 + rng.normal(scale=0.2, size=16)
    for i in range(16):
        rows.append({"store_id": store, "x1": float(x1[i]), "y": float(y[i])})
data = pd.DataFrame(rows)
test = data.groupby("store_id", group_keys=False).tail(4)
train = data.drop(test.index)
wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
nested_fit = wf.fit_nested(train, group_col="store_id", min_group_size=8)
preds = nested_fit.conformal_predict(test, alpha=0.25, method="split")
for store, group_preds in preds.groupby("store_id"):
    width = (group_preds[".pred_upper"] - group_preds[".pred_lower"]).mean()
    print(f"{store}: mean width = {width:.2f}")
```

## Best Practices

1. **Match the method to the sample.** `cv+` or `jackknife+` can make a 95% interval on a few dozen rows. Split conformal at 95% needs a calibration fold larger than 20, and the calibration share is capped at half the training rows.
2. **Use `enbpi` only when the model supports it.** `method="auto"` leaves it alone for `linear_reg`.
3. **Check empirical coverage** on a holdout that is long enough for the rate to mean something.
4. **Count the refits.** Jackknife+ is one fit per training row. Split is one fit.
5. **Report the width** next to the coverage. A wide interval can be valid and still be useless.
6. **Keep the point prediction.** `.pred` is the centre of the interval frame.

## Comparison with Bayesian Intervals

| Aspect | Conformal | Bayesian |
| --- | --- | --- |
| Assumptions | Exchangeability | Prior and likelihood |
| Coverage guarantee | Finite-sample | Depends on the prior and the sampler |
| Interpretation | Frequentist interval | Posterior interval |
| Computational cost | Extra refits for cv+ and jackknife+ | MCMC |
| Model changes | Same predict call | New model and new inference |

## See Also

* [parsnip](../api/parsnip.md) - Model API reference
* [workflows](../api/workflows.md) - Workflow API reference
* [bayesian](bayesian.md) - Bayesian prediction intervals
