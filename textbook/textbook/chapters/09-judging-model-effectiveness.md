# Chapter 13: Judging Model Effectiveness

![Part III opener: a ring of cross-validation folds orbiting a tuning console, with a night owl peering through a magnifying lens.](../images/art/art-part03-judging-resampling-tuning.jpg)

## Learning Objectives

- Compute standard regression metrics: RMSE, MAE, MAPE, R-squared
- Use `metric_set()` to evaluate multiple metrics simultaneously
- Understand classification metrics: accuracy, precision, recall, `f_meas`, `roc_auc` (and `bal_accuracy`)
- Interpret diagnostic tests for model residuals
- Avoid common pitfalls in model evaluation
- Test whether the gap between two models is real with `dm_test()` and the spread across resamples

## Why Metrics Matter

A model is only as good as the metric you use to evaluate it. Choose the wrong metric, and you tune for the wrong thing. A model with the lowest RMSE may have the worst MAPE. A model with high R-squared may still produce unreliable forecasts.

py-tidymodels provides 25 prediction metrics and 4 diagnostic tests in the `py_yardstick` package. The most important ones come up below, with notes on when to use each.

## Regression Metrics

### RMSE (Root Mean Squared Error)

The most widely used regression metric. RMSE penalizes large errors more heavily than small ones due to the squaring:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import rmse

error = rmse(actuals, predictions)
```

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

**Units:** Same as the target variable (dollars, if predicting house prices). An RMSE of 25,000 on the Ames dataset means predictions are typically off by about $25,000.

**When to use:** General-purpose regression evaluation. Penalizes outlier predictions.

![Residual distribution histogram with normal curve overlay showing the spread and skew of model errors](../images/ch09_residual_histogram.png)

### MAE (Mean Absolute Error)

Less sensitive to outliers than RMSE because it uses absolute differences instead of squares:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import mae

error = mae(actuals, predictions)
```

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

**When to use:** When all errors should be weighted equally regardless of magnitude. More interpretable than RMSE.

### MAPE (Mean Absolute Percentage Error)

Scale-free metric that expresses errors as percentages:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import mape

error = mape(actuals, predictions)
```

$$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

**When to use:** Comparing models across datasets with different scales. Be cautious when actuals are near zero (MAPE explodes).

### SMAPE (Symmetric Mean Absolute Percentage Error)

An improved version of MAPE that handles near-zero actuals more gracefully:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import smape

error = smape(actuals, predictions)
```

**When to use:** Forecasting competitions and situations where MAPE is unstable.

### R-squared

The proportion of variance explained by the model:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import r_squared

r2 = r_squared(actuals, predictions)
```

$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

**Interpretation:** 0.82 means the model explains 82% of the variance in the target. Higher is better. Can be negative if the model is worse than predicting the mean.

**When to use:** Understanding how much of the variability the model captures. Not suitable as the sole metric because it does not reveal the magnitude of errors.

### MASE (Mean Absolute Scaled Error)

Scales errors relative to a naive baseline (the in-sample one-step naive forecast):

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import mase

error = mase(actuals, predictions, train=train_y, m=1)
```

The scaling series goes in `train=` and the naive period in `m=` (use `m=7` for daily data with a weekly pattern, `m=12` for monthly data with a yearly one). `mase` also accepts `**kwargs` so it can sit inside `metric_set()`, which means a misspelled or invented keyword is silently ignored and then fails with "MASE requires training data". If you see that message, check the keyword name first.

To test whether one model's errors are significantly smaller than another's, see `py_yardstick.dm_test`; for systematic over- or under-forecasting see `py_yardstick.bias` and `py_yardstick.tracking_signal`.

**When to use:** Time series evaluation. A MASE of 1.0 means the model is as good as the naive forecast. Below 1.0 is better than naive.

## Using `metric_set()`

Computing metrics one at a time is tedious. `metric_set()` bundles multiple metrics into a single callable:

![Style A: actuals + ŷ enter metric_set(); the result is a DataFrame with metric and value columns instead of .metric / .estimate.](../images/style-a/sa_ch09_metric_set.png)

![metric_set() is one callable: pass actuals and .pred, get a DataFrame with metric and value columns (rmse, mae, mape, r_squared). Interval helpers take Series, not a prediction DataFrame.](../images/ch09_metric_set.png)

```python title="Bundle yardstick metrics into one callable"
from py_yardstick.metrics import rmse, mae, mape, r_squared, metric_set

metrics = metric_set(rmse, mae, mape, r_squared)
results = metrics(actuals, predictions)
print(results)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      metric        value
0       rmse  9316.648971
1        mae  7533.091870
2       mape     4.202349
3  r_squared     0.709434</div>

The result is always a DataFrame with `metric` and `value` columns.

![Metric comparison bar chart: RMSE, MAE, MAPE, and R-squared for Linear Regression, Random Forest, and XGBoost side by side](../images/ch09_metric_comparison.png)

This integrates directly with `evaluate()`:

```python
fit = wf.fit(train)
results = fit.evaluate(test, metrics=metrics)
```

### Information Criteria

For models fitted with maximum likelihood (linear regression, ARIMA, etc.), information criteria measure model quality while penalizing complexity:

```python
from py_yardstick.metrics import aic, bic, hqic, metric_set

ic_metrics = metric_set(aic, bic, hqic)
```

- **AIC** (Akaike Information Criterion): Lower is better. Balances fit and complexity.
- **BIC** (Bayesian Information Criterion): Penalizes complexity more heavily than AIC.
- **HQIC** (Hannan-Quinn Information Criterion): Between AIC and BIC in penalty strength.

These are compatible with `metric_set()` and can be mixed with the other prediction metrics.

> **py-tidymodels Extra:** AIC, BIC, and HQIC are not part of R's yardstick package. py-tidymodels includes them as first-class metrics, compatible with `metric_set()` and all evaluation functions.

## Classification Metrics

For classification models, `py_yardstick.metrics` exposes the functions below. The public names match R yardstick (`f_meas`, `roc_auc`, `bal_accuracy`). scikit-learn's `f1_score` / `roc_auc_score` / `balanced_accuracy_score` are different names, and they are not importable from `py_yardstick`.

The end-to-end classification path (which specs classify, `type="class"` / `type="prob"`, tuning) is **Chapter 7**. This section is the metric list only.

```python title="Live classification metric names — f_meas, roc_auc, bal_accuracy"
from py_yardstick.metrics import (
    accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc,
    roc_auc, log_loss, brier_score,
)
```

### Core Classification Metrics

**Accuracy**: Fraction of correct predictions:

```python
acc = accuracy(actuals, predictions)
```

**Precision**: Of predicted positives, how many are truly positive:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

prec = precision(actuals, predictions)
```

**Recall (Sensitivity)**: Of actual positives, how many were predicted positive:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

rec_val = recall(actuals, predictions)
```

**F-measure (`f_meas`)**: Harmonic mean of precision and recall (F1 when `beta=1.0`, the default). The returned `metric` column is `f_meas`, not `f1`:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

f1 = f_meas(actuals, predictions)          # beta=1.0
# f_meas(actuals, predictions, beta=2.0)  # recall-weighted
```

**Balanced accuracy (`bal_accuracy`)**: Mean of sensitivity and specificity. Prefer this over raw accuracy when classes are imbalanced:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

bal = bal_accuracy(actuals, predictions)
```

String labels need `positive_class=` (default is `1`). `accuracy` and `mcc` do not take a positive class.

### Probabilistic Classification Metrics

**ROC AUC (`roc_auc`)**: Area under the ROC curve. Requires a **probability** series for the positive class, not `.pred_class`:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

auc = roc_auc(actuals, predicted_probabilities)
# roc_auc(actuals, pred_prob[".pred_churn"], positive_class="churn")
```

![ROC curve and precision-recall curve for a classifier scored on 600 seeded synthetic cases with 22% positives; the ROC curve rises well above the diagonal and the precision-recall curve falls from 1.0 toward the 0.22 prevalence line](../images/ch09_roc_pr_curves.png)

*Synthetic classification scores, seed 42: 600 cases, about 22% positive. The curves come from `roc_curve()` and `pr_curve()`, and the titles show `roc_auc()` and `pr_auc()`. With rare positives the precision-recall curve is the more demanding picture, because its floor is the prevalence, not 0.5.*

**Log Loss**: Penalizes confident wrong predictions heavily:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

ll = log_loss(actuals, predicted_probabilities)
```

**Brier score**: Mean squared error of predicted probabilities (lower is better):

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

br = brier_score(actuals, predicted_probabilities)
```

### Classification Metric Set

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

clf_metrics = metric_set(accuracy, precision, recall, f_meas)
results = clf_metrics(actuals, predictions)
```

`roc_auc` / `log_loss` / `brier_score` do not belong in the same `metric_set` call as label metrics unless you pass probabilities as the estimate. Chapter 7 shows the split: class metrics on `.pred_class`, `roc_auc` on `.pred_<level>`.

> **Coming from R?** Function names match R yardstick (`f_meas`, `roc_auc`, `bal_accuracy`, `sens`/`spec` in R vs `recall`/`specificity` here). The output columns are `metric` and `value` (not `.metric` and `.estimate`).
>
> **Not yardstick:** `step_select_genetic_algorithm(metric=)` accepts the strings `'f1'` and `'auc_roc'` (Chapter 78). Those are keys of that step. `py_yardstick` has no functions by those names.

## Diagnostic Tests

Beyond prediction metrics, statistical diagnostic tests help assess model assumptions:

```python
from py_yardstick.metrics import durbin_watson, ljung_box, shapiro_wilk, adf_test
```

**Durbin-Watson**: Tests for autocorrelation in residuals. Values near 2 indicate no autocorrelation:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

dw = durbin_watson(residuals)
```

**Ljung-Box**: Tests whether any of the first k autocorrelations of residuals are nonzero:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

lb = ljung_box(residuals, lags=10)
```

**Shapiro-Wilk**: Tests whether residuals are normally distributed:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

sw = shapiro_wilk(residuals)
```

**ADF (Augmented Dickey-Fuller)**: Tests whether a time series is stationary:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

adf = adf_test(series)
```

## Probabilistic Metrics

For models that produce prediction intervals or quantile forecasts:

**CRPS (Continuous Ranked Probability Score)**: Measures the quality of probabilistic forecasts:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import crps

score = crps(actuals, predicted_means, predicted_stds)
```

**Pinball Loss**: Evaluates quantile predictions:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import pinball_loss

loss = pinball_loss(actuals, quantile_predictions, quantile=0.9)
```

> **py-tidymodels Extra:** CRPS and pinball loss are not in R's yardstick. They are essential for evaluating probabilistic forecasts and quantile regression models. Chapter 30 decides when to score pinball (`boost_tree(quantiles=)`, `quantile_reg`) versus coverage / Winkler (conformal wrap).

### Interval Calibration Metrics

CRPS and pinball loss evaluate a *distribution* or a single quantile. When your model instead emits a prediction interval --- a `.pred_lower`/`.pred_upper` pair, as produced by `conformal_predict()` (see Chapter 29) or any quantile-regression model's two outer quantiles --- the question changes: **did the interval actually contain the truth, and how wide did it have to be to do so?** Three metrics answer this, and none of them exist in R's yardstick:

```python
from py_yardstick.metrics import interval_coverage, interval_width, winkler_score
```

**Interval Coverage**: The fraction of observations whose truth value falls inside `[lower, upper]`. Compare this against your interval's nominal confidence level (e.g. a 95% interval should cover close to 95% of the time) --- systematic under-coverage means the interval is too narrow to be trusted; over-coverage means it is wasting width it doesn't need:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

coverage = interval_coverage(actual, lower, upper)
```

**Interval Width**: The mean of `upper - lower`. Narrower is better, but only in the context of adequate coverage --- an interval can trivially achieve 100% coverage by being infinitely wide, so width and coverage must always be read together, never one without the other:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

width = interval_width(lower, upper)
```

**Winkler Score**: A single number that combines both. It equals the interval's width, plus a penalty of `(2/alpha) * (miss distance)` for every observation that falls outside the interval. A perfectly-covering interval scores its own width; a miss is penalized in proportion to how far outside it landed, scaled up by `2/alpha` --- so at `alpha=0.05` (a 95% interval), a miss costs 40x its distance outside the bound. Lower is always better, and because it folds coverage and sharpness into one scalar, it's the metric to minimize when comparing conformal methods or tuning interval width:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

score = winkler_score(actual, lower, upper, alpha=0.05)
```

Run all three together on ten Ames sale-price predictions with a nominal 95% interval:

```python
import pandas as pd
from py_yardstick.metrics import interval_coverage, interval_width, winkler_score

actual = pd.Series([215000, 178500, 302000, 245900, 189000, 267500, 224000, 198750, 311200, 256000])
lower  = pd.Series([198000, 172000, 289000, 230000, 195000, 250000, 210000, 190000, 295000, 240000])
upper  = pd.Series([232000, 190000, 315000, 260000, 210000, 280000, 235000, 205000, 320000, 270000])

print(interval_coverage(actual, lower, upper))
print(interval_width(lower, upper))
print(winkler_score(actual, lower, upper, alpha=0.05))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">              metric  value
0  interval_coverage    0.9
           metric    value
0  interval_width  24800.0
          metric    value
0  winkler_score  48800.0</div>

Nine of the ten houses fall inside their interval (the $189,000 sale sits $6,000 below its $195,000 lower bound), so empirical coverage is 90% --- below the 95% these intervals were supposed to guarantee. That gap is exactly the signal these metrics exist to expose: a model can look excellent on RMSE while its intervals silently under-cover, and only `interval_coverage()` catches it.

![Ten sale-price intervals drawn as vertical bars with the actual sale price as a dot; nine dots sit inside their bar and one marked X sits just below its bar](../images/ch09_interval_coverage.png)

*The ten-house example above (hand-entered prices and intervals from the chapter's code). Coverage, width and Winkler score in the title come from `interval_coverage()`, `interval_width()` and `winkler_score()`. House 5, the $189,000 sale, is the one miss.*

All three are also `metric_set()`-aware: tag them with `requires_interval = True`, and `metric_set()` will route `lower=`/`upper=`/`alpha=` to them automatically while still calling point metrics like `rmse` the normal `(truth, estimate)` way:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

from py_yardstick.metrics import metric_set, rmse

interval_metrics = metric_set(interval_coverage, interval_width, winkler_score)
interval_metrics(actual, (lower + upper) / 2, lower=lower, upper=upper, alpha=0.05)
```

> **Pitfall --- reporting width without coverage:** It is tempting to report only `interval_width()` when comparing two conformal methods, since narrower intervals look more impressive in a table. But an interval that's narrow *and* under-covering is worse than useless --- it's confidently wrong. Always report `interval_coverage()` alongside `interval_width()` (or just report `winkler_score()`, which penalizes exactly this trade-off), and confirm coverage is at or above the nominal level before comparing widths across methods.

## Predicted vs. Actual Analysis

Beyond aggregate metrics, examine the relationship between predictions and actuals:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

import pandas as pd

# Get predictions and actuals together
predictions = fit.predict(test)
comparison = pd.DataFrame({
    "actual": test["sale_price"].values,
    "predicted": predictions[".pred"].values,
})
comparison["residual"] = comparison["actual"] - comparison["predicted"]
comparison["pct_error"] = (comparison["residual"] / comparison["actual"]) * 100

# Summary statistics of errors
print(comparison["residual"].describe())
print(f"Mean absolute percentage error: {comparison['pct_error'].abs().mean():.1f}%")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">count       12.000000
mean     10375.595544
std      18189.088034
min     -17966.023736
25%      -1848.788917
50%      11971.782663
75%      20145.449541
max      47254.681646
Name: residual, dtype: float64
Mean absolute percentage error: 8.1%</div>

Look for patterns in residuals:
- **Fan shape**: Errors grow with predicted values (heteroscedasticity) --- consider log-transforming the target
- **Curved pattern**: The model misses a nonlinear relationship --- add polynomial or interaction terms
- **Clusters of large errors**: Specific subgroups are poorly modeled --- consider stratified modeling

![Predicted vs Actual: Points cluster along the 45-degree line with some scatter; deviations reveal heteroscedasticity and potential outliers](../images/ch09_predicted_vs_actual.png)

## Common Evaluation Pitfalls

### Evaluating on Training Data

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

# WRONG: training metrics are optimistic
train_rmse = rmse(train["sale_price"], fit.predict(train)[".pred"])

# CORRECT: always evaluate on test data
test_rmse = rmse(test["sale_price"], fit.predict(test)[".pred"])
```

### Ignoring Scale

An RMSE of 25,000 means nothing without context. Is the target measured in dollars, kilograms, or milliseconds? Always report metrics alongside the target's scale:

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

print(f"RMSE: ${test_rmse:,.0f}")
print(f"Mean sale price: ${test['sale_price'].mean():,.0f}")
print(f"RMSE as % of mean: {test_rmse / test['sale_price'].mean() * 100:.1f}%")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">RMSE: $20,271
Mean sale price: $185,472
RMSE as % of mean: 10.9%</div>

### Using R-squared Alone

R-squared measures variance explained but not error magnitude. A model with R-squared = 0.95 can still have large absolute errors. Always pair R-squared with RMSE or MAE.

### Comparing Metrics on Different Scales

![Scale sensitivity: the same predictions at different scales show that RMSE changes with scale while MAPE stays constant](../images/ch09_scale_sensitivity.png)

The words "scale sensitivity" here mean the metric. RMSE moves when you change units. MAPE does not. Which inputs move a fitted prediction is a different question, and Part XII answers it. [Chapter 134](34-sensitivity-analysis.md) runs `fit.sensitivity(test, method="pfi")` on held-out rows and reads the drop in score. A raw-path time series model needs `perturb="raw"`.

If you log-transform the target, RMSE computed on log-scale predictions is not directly comparable to RMSE on the original scale. Be consistent: either always evaluate on the log scale (which penalizes proportional errors equally) or always exponentiate predictions back to the original scale before computing metrics.

```python
# standalone setup so this block runs alone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from py_yardstick.metrics import (
    rmse, mae, mape, smape, r_squared, mase, metric_set,
    aic, bic, hqic, accuracy, precision, recall, f_meas,
    specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score,
    durbin_watson, ljung_box, shapiro_wilk, adf_test,
    crps, pinball_loss, interval_coverage, interval_width, winkler_score,
)
from py_yardstick import dm_test, weighted_interval_score
from py_rsample import time_series_cv
from py_rsample.initial_split import initial_time_split
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg, boost_tree, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
rng = np.random.default_rng(2026)
n = 48
actuals = rng.normal(180000, 20000, n)
predictions = actuals + rng.normal(0, 8000, n)
predicted_probabilities = np.clip(rng.random(n), 0.05, 0.95)
residuals = actuals - predictions
series = np.cumsum(rng.normal(0, 1, n)) + 50
lower = predictions - 15000
upper = predictions + 15000
actual = actuals
log_predictions = np.log(np.clip(predictions, 1, None))
train_y = actuals[:30]
predicted_means = predictions
predicted_stds = np.full(n, 8000.0)
quantile_predictions = predictions + 5000
sale = pd.DataFrame({
    "sale_price": actuals,
    "gr_liv_area": rng.normal(1600, 200, n),
})
train, test = sale.iloc[:36], sale.iloc[36:]
fit = linear_reg().fit(train, "sale_price ~ gr_liv_area")
test_rmse = float(rmse(test["sale_price"], fit.predict(test)[".pred"])["value"].iloc[0])
errors = {
    "lm_full": rng.normal(0, 1, 40),
    "lm_wti": rng.normal(0.2, 1.1, 40),
}

import numpy as np

# Log-scale RMSE
log_rmse = rmse(np.log(actuals), np.log(predictions))

# Original-scale RMSE (after exponentiating log-scale predictions)
orig_rmse = rmse(actuals, np.exp(log_predictions))
```

These are measuring different things. The log-scale RMSE treats a 10% error on a $100,000 home the same as a 10% error on a $500,000 home. The original-scale RMSE treats the $500,000 error as five times larger.

## Choosing the Right Metric

Different metrics favor different models. Here is a decision framework:

**Forecasting for business decisions (cost-sensitive):** Use MAE or a custom loss function that reflects actual business costs. If over-prediction costs $X and under-prediction costs $Y, weight errors accordingly.

**Forecasting for general accuracy:** Use RMSE if large errors are disproportionately costly (e.g., capacity planning). Use MAE if all errors matter equally (e.g., inventory ordering).

**Comparing across datasets or scales:** Use MAPE or SMAPE for scale-free comparison. Use MASE for time series (relative to naive baseline).

**Model selection via cross-validation:** Use RMSE as the primary metric for selecting the best model, then report MAE and R-squared alongside for a complete picture.

**Classification with balanced classes:** Use `accuracy` or `f_meas`. **With imbalanced classes:** Use `roc_auc`, precision/recall, or `bal_accuracy`.

```mermaid
flowchart TD
    A["What are you judging?"] --> B{"Numbers, classes or intervals?"}
    B -->|"numbers"| C{"Do big misses cost more?"}
    C -->|"yes"| D["RMSE"]
    C -->|"no"| E["MAE"]
    B -->|"numbers across scales"| F["MAPE, SMAPE or MASE"]
    B -->|"classes"| G{"Balanced classes?"}
    G -->|"yes"| H["accuracy or f_meas"]
    G -->|"no"| I["roc_auc, precision and recall, or bal_accuracy"]
    B -->|"intervals"| J["interval_coverage with winkler_score"]
```

No single metric tells the full story. Always report at least two complementary metrics.

## Practical Example: Multi-Metric Evaluation

```python
import pandas as pd
from py_rsample.initial_split import initial_time_split
from py_workflows.workflow import workflow
from py_parsnip.models.boost_tree import boost_tree
from py_yardstick.metrics import rmse, mae, mape, r_squared, metric_set

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()

wf = (
    workflow()
    .add_formula("gas_demand ~ temperature + wind_speed")
    .add_model(boost_tree(trees=50))
)

fit = wf.fit(train).evaluate(test)
outputs, _, _ = fit.extract_outputs()
held = outputs[outputs["split"] == "test"]
print(metric_set(rmse, mae, mape, r_squared)(held["actuals"], held["fitted"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      metric         value
0       rmse  14658.415856
1        mae  11499.005843
2       mape     31.737214
3  r_squared      0.255294</div>

## Judging a Comparison, Not Just a Number

Every metric in this chapter maps `(truth, estimate)` to one number. A model
choice compares two of those numbers, and the gap between them has its own
uncertainty. Two tools in the library answer *is the difference real?* without
leaving `py_yardstick` and `py_workflowsets`.

The fits below use the refinery-margin panel (Germany, Brent cracking margin in
NW Europe as the outcome), with the first 140 months for training and the last
52 for testing:

```python
import pandas as pd

from py_parsnip import decision_tree, linear_reg, rand_forest
from py_workflows import workflow
from py_yardstick import rmse

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
df = (
    df[df["country"] == "Germany"]
    .rename(columns={"brent_cracking_nw_europe": "y"})[["date", "y", "brent", "dubai", "wti"]]
    .dropna()
    .reset_index(drop=True)
)
train, test = df.iloc[:140], df.iloc[140:]

specs = {
    "lm_full": ("y ~ brent + dubai + wti", linear_reg()),
    "lm_wti": ("y ~ wti", linear_reg()),
    "dt": ("y ~ brent + dubai + wti", decision_tree(tree_depth=4)),
    "rf": ("y ~ brent + dubai + wti", rand_forest(trees=200)),
}
fits = {
    name: workflow().add_formula(f).add_model(m).fit(train).evaluate(test)
    for name, (f, m) in specs.items()
}

errors = {}
for name, fit in fits.items():
    outputs, _, _ = fit.extract_outputs()
    held_out = outputs[outputs["split"] == "test"]
    errors[name] = (held_out["actuals"] - held_out["fitted"]).to_numpy()
    print(name, round(float(rmse(held_out["actuals"], held_out["fitted"])["value"].iloc[0]), 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">lm_full 2.849
lm_wti 2.909
dt 3.09
rf 3.283</div>

(The random forest is refitted per run, so its row moves slightly.)

### Paired errors: the Diebold-Mariano test

`lm_full` beats `lm_wti` by 0.06 RMSE. Whether that is a real edge depends on
how consistently it wins observation by observation. `dm_test()` takes the two
error vectors, forms the loss differential `d = L(e1) - L(e2)`, and tests
`mean(d) = 0` with a Newey-West variance (the Harvey-Leybourne-Newbold small-sample
correction is on by default). A negative statistic means the first model is more
accurate:

```python
import pandas as pd
from py_parsnip import linear_reg
from py_yardstick import dm_test

ref = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
ref = (
    ref[ref["country"] == "Germany"]
    .rename(columns={"brent_cracking_nw_europe": "y"})[["date", "y", "brent", "dubai", "wti"]]
    .dropna()
    .reset_index(drop=True)
)
train, test = ref.iloc[:140], ref.iloc[140:]

errors = {}
for name, formula in {"lm_full": "y ~ brent + dubai + wti", "lm_wti": "y ~ wti"}.items():
    fit = linear_reg().fit(train, formula)
    errors[name] = test["y"].to_numpy() - fit.predict(test)[".pred"].to_numpy()

dm_test(errors["lm_full"], errors["lm_wti"], h=1, loss="squared")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">           metric      value
0    dm_statistic  -3.069644
1         p_value   0.003430
2               n  52.000000
3               h   1.000000
4  mean_loss_diff  -0.345291</div>

Here is the loss differential behind that test, one bar per test month. Bars below zero are months where `lm_full` had the smaller squared error.

![Monthly squared-error difference between lm_full and lm_wti over the 52 test months, with a mean of -0.345 and 31 months below zero](../images/ch09_loss_differential.png)

The gap is small but systematic: on the same 52 months, the full model's squared
error is lower often enough that `p = 0.003`. Set `h` to the forecast horizon
when the errors come from multi-step forecasts, because overlapping horizons
make neighbouring errors correlated.

### Spread across resamples

A single test window is one draw. Resampling gives several, and the spread
across folds shows how much a ranking could move on new data:

```python
import pandas as pd
from py_parsnip import linear_reg, decision_tree
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, rmse, metric_set

ref = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
ref = (
    ref[ref["country"] == "Germany"]
    .rename(columns={"brent_cracking_nw_europe": "y"})[["date", "y", "brent", "dubai", "wti"]]
    .dropna()
    .reset_index(drop=True)
)
train, test = ref.iloc[:140], ref.iloc[140:]
folds = time_series_cv(train, date_column="date", initial=60, assess=12, skip=12, cumulative=True)
wf_set = WorkflowSet.from_cross(
    preproc={"full": "y ~ brent + dubai + wti", "wti": "y ~ wti"},
    models={"lm": linear_reg(), "dt": decision_tree(tree_depth=4)},
)
results = wf_set.fit_resamples(folds, metrics=metric_set(rmse, mae))
results.rank_results("rmse")[["rank", "wflow_id", "rmse_mean", "rmse_std", "mae_mean"]]
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank wflow_id  rmse_mean  rmse_std  mae_mean
1     1  full_lm   2.843638  0.580929  2.466812
3     2   wti_lm   2.980235  0.524018  2.650295
2     3   wti_dt   3.198258  1.227147  2.550962
0     4  full_dt   3.234099  0.708791  2.694055</div>

The same table as a picture. Each dot is the mean rmse and each bar spans one standard deviation across the 3 folds.

![Mean rmse with one standard deviation across 3 time-series folds for the four refinery-margin workflows, with overlapping bars](../images/ch09_resample_spread.png)

The fold-to-fold standard deviation (about 0.5 for the linear models) is several
times the 0.14 gap between rank 1 and rank 2. The two views do not contradict
each other. The Diebold-Mariano test says `full_lm` was better on *this* test
window. The resample spread says how far the RMSE level itself moves between
windows. Report both, and state the gap together with the spread rather than
the rank on its own.

!!! tip "Ranking on more than one metric"
    When no single metric decides, `results.desirability(targets=...)` scores
    each workflow against absolute targets and `results.pareto(...)` returns the
    non-dominated set. Chapter 24 covers both.

## Weighted interval score

`weighted_interval_score` scores a point forecast plus one or more central intervals. Lower is better (`direction` is `"minimize"`). Pass the point forecast as `estimate` and one interval as `lower` / `upper`. `quantile_levels` defaults to `(0.1, 0.9)`, so those bounds are the 0.1 and 0.9 quantiles unless you say otherwise. The result is a one-row frame with columns `metric` and `value`. Coverage, width, and the Winkler score stay in [Chapter 31](39-panel-guards-and-interval-metrics.md). See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_yardstick import weighted_interval_score

truth = pd.Series([5.0, 0.0, 6.0])
point = pd.Series([4.0, 4.0, 4.0])
lower = pd.Series([2.0, 2.0, 2.0])
upper = pd.Series([8.0, 8.0, 8.0])
print(weighted_interval_score(truth, point, lower=lower, upper=upper).to_string(index=False))
print(weighted_interval_score.direction)
```

The value is 1.622222. The direction is `minimize`.

## Summary

py-yardstick provides 25 prediction metrics and 4 diagnostic tests. Regression metrics (RMSE, MAE, MAPE, R-squared) measure prediction accuracy at different scales and sensitivities. Classification metrics (`accuracy`, `precision`, `recall`, `f_meas`, `roc_auc`, `bal_accuracy`) cover the confusion-matrix and probability spectrum. Those are the import names; `f1_score` / `auc_roc` / `balanced_accuracy` are not. Chapter 7 walks the classification workflow. `metric_set()` bundles multiple metrics into a single callable that integrates with `evaluate()`. Always evaluate on test data, report metrics with context, and look for patterns in residuals beyond aggregate numbers.

## Exercises

1. **Metric Sensitivity**: Fit a model on the Ames dataset. Compute RMSE, MAE, and MAPE. Now artificially add one extreme outlier to the test set (e.g., a prediction that is off by $500,000). How much does each metric change? Which is most sensitive to outliers?

2. **Log-Scale Evaluation**: When predicting `log(sale_price)`, you can compute RMSE on the log scale or exponentiate predictions and compute RMSE on the original scale. Do both. Which is more interpretable?

3. **Metric Set Composition**: Create a `metric_set` that includes both prediction metrics (RMSE, MAE) and information criteria (AIC, BIC). Does it work with `evaluate()`?

4. **Residual Diagnostics**: Fit a linear regression on the Ames data. Compute residuals and run the Durbin-Watson and Shapiro-Wilk tests. What do the results tell you about the model's assumptions?

5. **Classification Metrics**: Create a binary target (e.g., `sale_price > median`) and fit a classification model (Chapter 7). Compute `accuracy`, `precision`, `recall`, and `f_meas`. Score `roc_auc` on the probability column (`.pred_<level>` or `logistic_bayes`'s `.pred_prob`), and leave `.pred_class` out of it. If you change the classification threshold from 0.5 to 0.3, how do the label metrics change?
