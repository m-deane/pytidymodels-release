# Signal assessment

`signals_from_workflow` refits one workflow at each vintage on rows that
were already published, predicts the forward months, and scores those fair
values against the forward curve and the settlements. A `WorkflowSet` is
refused; use `signals_from_workflow_set` for that. Trade simulation is
Chapter 103:
[Simulating trades from signals](../../chapters/100-simulating-trades-from-signals.md).

```python
import datetime as dt

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_signals.tidymodels import signals_from_workflow
from py_workflows import workflow

rng = np.random.default_rng(11)
vintages = [
    d + dt.timedelta(days=14)
    for d in pd.date_range("2024-01-31", periods=8, freq="MS")
]
hist_dates = pd.date_range("2022-01-01", periods=36, freq="MS")
x_hist = rng.normal(size=len(hist_dates))
hist = pd.DataFrame(
    {
        "date": hist_dates,
        "x": x_hist,
        "y": 2.0 * x_hist + rng.normal(0, 0.1, len(hist_dates)),
    }
)
hist["publication_date"] = hist["date"] + dt.timedelta(days=20)


def frames_for(vintage):
    fit = hist[hist.publication_date <= vintage].copy()
    month = vintage.replace(day=1)
    pred = pd.DataFrame(
        {
            "date": [month, month + pd.DateOffset(months=1)],
            "x": [1.0, 1.0],
            "publication_date": [vintage, vintage],
        }
    )
    return fit, pred


rows = []
periods = set()
for vintage in vintages:
    for offset in (0, 1):
        period = vintage.replace(day=1) + pd.DateOffset(months=offset)
        rows.append(
            {
                "observation_date": vintage,
                "target_period": f"{period:%Y-%m}",
                "forward_value": 2.0 + rng.normal(0, 0.05),
            }
        )
        periods.add(f"{period:%Y-%m}")
forwards = pd.DataFrame(rows)
settlements = pd.DataFrame(
    {"settlement_period": sorted(periods), "settlement_value": 2.0}
)
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
result = signals_from_workflow(
    wf,
    vintages,
    frames_for,
    forwards,
    settlements,
    predictors=["x"],
    outcome="y",
)
print(sorted(result.metrics["metric"].unique()))
print(int(result.metrics["n"].min()))
```

The dashboard Signals tab calls the same `signals_from_workflow` on three uploaded tables; Chapter 105 runs it on the bundled sample tables and Chapter 108 compares the two. For scoring with inference, see Chapter 106.
