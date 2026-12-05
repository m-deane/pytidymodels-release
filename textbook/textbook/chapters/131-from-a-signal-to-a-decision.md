# Chapter 148: From a signal to a decision

A half-life, a vintage fold, a horizon search and a decision note answer different questions. This page runs a small version of each, with the call that the December 2026 packages actually take. Each block stands alone, so you can run one of them without the others.

## Learning objectives

- Score a stacked panel inside each series, and see a one-number test refuse the stack
- Audit one vintage fold before you read an RMSE
- Hand a backtest prediction frame to `optimize_path`
- Read `decision_stability` and `decision_note` beside a story of the fit

## Two hubs, one target month

`half_life_by_target` on a panel with no `group` column fits one AR(1) per target month. With two or more labels it fits one AR(1) per `(group, target_period)`, and the frame gains a `group` column. The hub you already measured on its own is unchanged. `convergence_by_quantile` can only return one table, so a stacked panel raises `ConfigurationError` and names the groups.

Twenty-four business days, AR(1) coefficient 0.3, `ci=False`. Brent alone and Brent inside the stack both come out at 0.459834. WTI, shocked harder, comes out at 0.201509.

```python
import numpy as np
import pandas as pd
from py_signals import DivergencePanel
from py_signals.analysis import convergence_by_quantile, half_life_by_target
from py_signals.exceptions import ConfigurationError


def _series(group, scale, seed):
    rng = np.random.default_rng(seed)
    x = 0.0
    rows = []
    for i in range(24):
        x = 0.3 * x + scale * float(rng.normal())
        obs = pd.Timestamp("2024-01-02") + pd.offsets.BDay(i)
        rows.append({
            "observation_date": obs,
            "target_period": "2024-06",
            "relative_horizon": 3,
            "fundamental_value": 50.0 + x,
            "forward_value": 50.0,
            "divergence": x,
            "data_vintage": obs,
            "settlement_value": np.nan,
            "group": group,
        })
    return pd.DataFrame(rows)


brent = _series("brent", 0.5, 1)
wti = _series("wti", 2.0, 2)
alone = half_life_by_target(DivergencePanel(brent.drop(columns="group")), ci=False, min_obs=5)
stacked = half_life_by_target(
    DivergencePanel(pd.concat([brent, wti], ignore_index=True)), ci=False, min_obs=5
)
print(alone[["target_period", "n", "half_life"]].round(6).to_string(index=False))
print(stacked[["group", "target_period", "n", "half_life"]].round(6).to_string(index=False))
try:
    convergence_by_quantile(DivergencePanel(pd.concat([brent, wti], ignore_index=True)))
except ConfigurationError as err:
    print(str(err).split(" (parameter")[0])
```

```text
target_period  n  half_life
      2024-06 24   0.459834
group target_period  n  half_life
brent       2024-06 24   0.459834
  wti       2024-06 24   0.201509
Panel has 2 groups ['brent', 'wti']; filter to one series before convergence_by_quantile(). Stacked groups would mix series.
```

Chapter 101's single-series call is unchanged. The stacked fit is this one.

## Check the fold before the RMSE

`audit_point_in_time(cv[0])` returns `check`, `ok`, `n`, `n_bad`, `detail`. With `outcome_col` set, the five checks on this two-group fold are `ok`. Leave `outcome_col` unset and `outcome_col_set` is False: `testing()` will not overlay the realized value.

A misspelled group column fails as `group_col column(s) ['regoin'] not found in data`. Chapter 56 used to print `group_by column(s)`.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, audit_point_in_time, create_vintage_data

rng = np.random.default_rng(0)
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=12, freq="MS"),
    "x": rng.normal(size=12),
    "y": rng.normal(size=12),
    "g": ["a", "b"] * 6,
})
vintage = create_vintage_data(base, "date", n_revisions=1, seed=0)
cv = VintageCV(
    vintage, "as_of_date", "date", initial=3, assess=1, outcome_col="y", group_col="g"
)
print(audit_point_in_time(cv[0])[["check", "ok"]].to_string(index=False))
bare = create_vintage_data(base.drop(columns="g"), "date", n_revisions=1, seed=0)
cv_bare = VintageCV(bare, "as_of_date", "date", initial=4, assess=1)
row = audit_point_in_time(cv_bare[0])
print(row.loc[row["check"] == "outcome_col_set", ["check", "ok", "detail"]].to_string(index=False))
```

```text
                           check   ok
train_as_of_on_or_before_vintage True
           train_dates_in_window True
            test_dates_in_window True
                 outcome_col_set True
    unpublished_predictors_blank True
          check    ok                                                                 detail
outcome_col_set False outcome_col is unset, so testing() does not overlay a realized outcome
```

`compute_horizon_metrics(by_vintage=False)` still pools vintages and skips a horizon with fewer than 2 predictions. One prediction, actual 1.0 and `.pred` 1.5, warns and returns an empty frame. `by_vintage=True` keeps the row: workflow `wf`, vintage `2020-02-01`, `1M ahead`, RMSE 0.5.

```python
import warnings
import pandas as pd
from py_backtest import BacktestResults
from py_yardstick import rmse

results = BacktestResults({"wf": {"folds": [{
    "metrics": pd.DataFrame({"metric": ["rmse"], "value": [0.5]}),
    "predictions": pd.DataFrame({
        "date": [pd.Timestamp("2020-03-01")],
        "actual": [1.0],
        ".pred": [1.5],
    }),
    "vintage_info": {
        "vintage_date": pd.Timestamp("2020-02-01"),
        "n_test_obs": 1,
        "forecast_horizon": pd.Timedelta(days=28),
    },
}]}})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pooled = results.compute_horizon_metrics(metrics_list=[rmse])
print(pooled.empty, "fewer than 2" in str(caught[0].message))
by_vintage = results.compute_horizon_metrics(metrics_list=[rmse], by_vintage=True)
print(by_vintage.to_string(index=False))
```

```text
True True
wflow_id vintage_date relative_horizon metric  value
      wf   2020-02-01         1M ahead   rmse    0.5
```

## A backtest frame is legal new data

`collect_predictions()` has no decision column. `optimize_path` writes the lever. On a 36-row monthly series the first vintage has three rows, and `method="linprog"` with objective `minimize` sets `x[t=0]`, `x[t=1]` and `x[t=2]` to 0. A horizon call rejects `method="milp"`. The message says the horizon solver is continuous and names `linprog`.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_optimize import optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(0)
n = 36
x = rng.normal(2.0, 1.0, n)
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x": x,
    "y": 2.0 * x + rng.normal(0.0, 0.1, n),
})
vintage = create_vintage_data(base, "date", n_revisions=1, seed=0)
cv = VintageCV(
    vintage, "as_of_date", "date",
    initial="18 months", assess="3 months", skip="6 months",
    future_predictors="first_release", outcome_col="y",
)
fitted = WorkflowSet.from_workflows(
    [workflow().add_formula("y ~ x").add_model(linear_reg())],
    ids=["lm"],
).fit_backtests(cv)
predictions = fitted.collect_predictions()
one = predictions[predictions["vintage_date"] == predictions["vintage_date"].iloc[0]]
fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(base)
path = optimize_path(
    fit, one, {"x": {"low": 0.0, "high": 5.0}},
    objective="minimize", method="linprog", max_evals=20, seed=1,
)
print(list(predictions.columns))
print(path.method, path.best_inputs)
try:
    optimize_path(
        fit, one, {"x": {"low": 0.0, "high": 5.0}},
        objective="minimize", method="milp",
    )
except ValueError as err:
    print(str(err).split(". ")[0])
```

```text
['.pred', 'actual', 'residual', 'date', 'wflow_id', 'vintage_date']
linprog {'x[t=0]': 0.0, 'x[t=1]': 0.0, 'x[t=2]': 0.0}
method='milp' does not apply to optimize_path
```

## When the chosen x moves

Fit `y ~ x + z` with `y = x + z` on 40 draws. Search `x` in `[0, 10]` to hit a prediction of 5, baseline `x=1`, `z=2`, `method="slsqp"`. The unshocked choice is `x = 3`. `decision_stability` then shocks `z` by -0.2 and +0.2. A proportional shock of +0.2 moves `z` from 2 to 2.4 and the choice from 3 to 2.6. Shock -0.2 moves the choice to 3.4. OAT importance of `x` at the chosen row is 0.600.

`to_frame(result)` is `tidy()` plus `delta`. `decision_note(result)` is the paragraph. `ModelStory` on an `OptimizeResult` raises `AttributeError` because that object has no `extract_outputs`. Build the story on the fit, and put the note beside it.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_optimize import optimize_inputs
from py_optimize.decision_stability import decision_stability
from py_optimize.result_access import decision_note, to_frame
from py_story import ModelStory
from py_story.export import story_to_dict

rng = np.random.default_rng(0)
x = rng.normal(size=40)
z = rng.normal(size=40)
frame = pd.DataFrame({"y": x + z, "x": x, "z": z})
fit = linear_reg().fit(frame, "y ~ x + z")
result = optimize_inputs(
    fit, {"x": 1.0, "z": 2.0}, {"x": (0.0, 10.0)},
    objective="target", target=5.0, method="slsqp",
)
print(to_frame(result).round(4).to_string(index=False))
print(decision_note(result))
stable = decision_stability(
    fit, {"x": 1.0, "z": 2.0}, {"x": (0.0, 10.0)}, frame,
    context=["z"], shock_grid=(-0.2, 0.0, 0.2),
    objective="target", target=5.0, method="slsqp",
)
print(stable.to_frame().round(4).to_string(index=False))
print(round(float(stable.at_choice.scores["importance"].iloc[0]), 3))
payload = story_to_dict(
    ModelStory(fit, frame, "y"),
    include_summary=False,
    include_feature_stories=False,
)
print(payload["target"], payload["n_rows"], payload["model_type"], payload["importance"][0]["coefficient"])
```

```text
variable  baseline  recommended  delta
       x       1.0          3.0    2.0
The search used slsqp and scored 4.999987576068747. x moves from 1.0 to 2.9999875760687464 (delta 1.9999875760687464).
context  shock variable  chosen  shocked  delta
      z   -0.2        x     3.0      3.4    0.4
      z    0.2        x     3.0      2.6   -0.4
0.6
y 40 linear_reg 1.0000000000000002
```

`to_frame(...).round(4)` shows recommended `x` as 3.0 and delta as 2.0. The note keeps the unrounded score, 4.999987576068747.

![Four steps: signal (half-life), backtest (audit the fold), optimise (hold the target), story (decision note).](../images/sw11_signal_to_decision.png)

Figure: the four questions on this page. Sensitivity sits inside `decision_stability`, which scores the chosen row before it re-solves.

Chapter 110 reads `tidy` and `glance`. Chapter 56 is the fill policy. Chapter 156 is the HTML report and the number guard.
