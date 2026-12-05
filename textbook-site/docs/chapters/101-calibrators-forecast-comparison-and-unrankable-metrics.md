# Chapter 17: Calibrators, the Diebold-Mariano test and metrics you cannot rank by

Three jobs sit between fitting a model and reporting on it. A calibrator repairs predicted probabilities (or a shrunken regression) using rows the model did not train on. `BacktestResults.diebold_mariano_test()` says whether the gap between two backtested workflows is larger than the noise in their paired errors. The direction registry in `py_yardstick` decides which metrics may order a leaderboard, and refuses the ones that cannot.

It builds on Chapter 8 (`add_postprocessor`), Chapter 18 (`internal_calibration_split`), Chapters 13 and 34 (`dm_test`), Chapters 52 and 56 (`VintageCV` backtests) and Chapter 16 (`expected_calibration_error`, and the refusal to rank by a runs test). Every code block was run against the library and its output is printed underneath.

## Learning Objectives

- Fit a `Calibrator` on held-out rows through `Workflow.add_postprocessor(calibrate=...)` and apply it to new predictions with `cal_apply`
- Read the before and after numbers, and say which of them a calibrator can and cannot move
- Draw a ROC curve with `roc_curve` and explain why calibration leaves it alone
- Run `BacktestResults.diebold_mariano_test()` on a `VintageCV` backtest, read every field of its result, and tell it apart from `test_model_significance` and `py_yardstick.dm_test`
- Print `TARGET_VALUED_METRICS`, `DIAGNOSTIC_METRICS` and `BUILTIN_METRIC_DIRECTIONS`, and opt in with `register_metric_direction` only when it is right to

## A model that is too sure of itself

The data is 1,500 seeded rows with a binary outcome. The first 800 train the model, the next 300 are held out for the calibrator, and the last 400 are the test set. The model is a boosted tree with a high learning rate, which fits the training rows closely and pushes its probabilities towards 0 and 1.

```python
import textwrap, warnings
import numpy as np
import pandas as pd
from py_parsnip import boost_tree, linear_reg
from py_workflows import Calibrator, cal_apply, workflow
from py_yardstick import brier_score, expected_calibration_error, log_loss, rmse, roc_auc, roc_curve
rng = np.random.default_rng(101)
n = 1500
X = rng.normal(size=(n, 4))
p_true = 1 / (1 + np.exp(-(1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3])))
clf = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
clf["y"] = (rng.uniform(size=n) < p_true).astype(int)
train, held, test = clf.iloc[:800], clf.iloc[800:1100], clf.iloc[1100:]
wf = workflow().add_formula("y ~ x1 + x2 + x3 + x4").add_model(
    boost_tree(trees=100, tree_depth=4, learn_rate=0.5).set_mode("classification").set_engine("xgboost", n_jobs=1))
raw_fit = wf.fit(train)
raw = raw_fit.predict(test, type="prob")
def score(prob):
    fns = (brier_score, log_loss, expected_calibration_error, roc_auc)
    return {f.__name__: round(float(f(test["y"], prob)["value"].iloc[0]), 4) for f in fns}
extreme = (raw[".pred_1"] < 0.05) | (raw[".pred_1"] > 0.95)
print("columns:", list(raw.columns))
print("share of test probabilities below 0.05 or above 0.95:", round(float(extreme.mean()), 3))
print("raw", score(raw[".pred_1"]))
```

```text
columns: ['.pred_0', '.pred_1']
share of test probabilities below 0.05 or above 0.95: 0.39
raw {'brier_score': 0.2411, 'log_loss': 0.8568, 'expected_calibration_error': 0.1856, 'roc_auc': 0.734}
```

Four numbers describe the probabilities. `brier_score` is the mean squared gap between probability and outcome, `log_loss` punishes confident misses hardest, and `expected_calibration_error` (Chapter 16) is the average gap between stated probability and observed frequency across ten bins. All three are better when smaller. `roc_auc` only asks whether positives are ranked above negatives. Here 39% of the test probabilities sit within 0.05 of 0 or 1, and the calibration error of 0.19 says they have not earned that confidence.

## Fitting a calibrator and applying it

A calibrator is a small second model that maps the first model's score to a better one. It must be trained on rows the first model never saw, because on its own training rows the model looks more accurate than it is. In this library you do not construct one directly. You ask for it on the workflow, and `fit()` builds it:

- `Workflow.add_postprocessor(calibrate=...)` names the method: `"logistic"`, `"isotonic"`, `"beta"` or `"linear"`.
- The held-out rows come from exactly one of two places: `Workflow.fit(data, data_calibration=frame)`, or `add_postprocessor(..., calibration_prop=0.25)`, which holds out the last quarter of `data`.

`WorkflowFit.predict` then applies the calibrator for you. `cal_apply(calibrator, frame)` is the same step as a function, for predictions you already hold: a frame scored earlier, or the output of a fit that has no postprocessor. It returns a copy and never changes its input.

```python
cal_fit = wf.add_postprocessor(calibrate="logistic").fit(train, data_calibration=held)
cal = cal_fit.calibrator
print(isinstance(cal, Calibrator), cal.method, cal.source_column, cal.calibration_rows)
print(type(cal.model).__name__, cal.training_inputs.shape, cal.calibration_index)
print(cal_fit.extract_postprocessor())
calibrated = cal_fit.predict(test, type="prob")
print("raw       ", score(raw[".pred_1"]))
print("calibrated", score(calibrated[".pred_1"]))
by_hand = cal_apply(cal, raw)
print("same as the workflow's own predict:", bool(np.allclose(by_hand.to_numpy(), calibrated.to_numpy())))
print("rows still sum to 1:", bool(np.allclose(by_hand[[".pred_0", ".pred_1"]].sum(axis=1), 1.0)))
grid = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
print("scores", grid, "->", cal.apply_values(grid).round(4))
renamed = raw.rename(columns={".pred_1": "p1"})
print("frame without .pred_1 comes back unchanged:", cal_apply(cal, renamed).equals(renamed))
```

```text
True logistic .pred_1 300
LogisticRegression (300,) RangeIndex(start=800, stop=1100, step=1)
{'calibrate': 'logistic', 'calibration_rows': 300}
raw        {'brier_score': 0.2411, 'log_loss': 0.8568, 'expected_calibration_error': 0.1856, 'roc_auc': 0.734}
calibrated {'brier_score': 0.2097, 'log_loss': 0.6095, 'expected_calibration_error': 0.0365, 'roc_auc': 0.734}
same as the workflow's own predict: True
rows still sum to 1: True
scores [0.01 0.2  0.5  0.8  0.99] -> [0.2247 0.3204 0.5039 0.6865 0.7807]
frame without .pred_1 comes back unchanged: True
```

`cal_fit.calibrator` is a `py_workflows.Calibrator`, a dataclass with six fields. `method` is the name you asked for. `model` is the fitted scikit-learn object. `source_column` is the prediction column it reads and overwrites, here the positive-class probability `.pred_1`. `calibration_rows` counts the held-out rows, `training_inputs` holds the model's scores on them, and `calibration_index` is their index. `extract_postprocessor()` reports the same in a dictionary.

Brier score falls from 0.2411 to 0.2097, log loss from 0.8568 to 0.6095 and calibration error from 0.1856 to 0.0365. `roc_auc` stays at 0.734. A logistic calibrator is an increasing function of the score, so it changes what the probabilities say and leaves their order alone. Calibration will not rescue a model that ranks badly. The `scores` line is the fitted map: a raw 0.99 becomes 0.78 and a raw 0.01 becomes 0.22. The calibrator has learned from the held-out rows that this model's extremes are not to be believed. For the probability methods, a single complementary `.pred_<class>` column is reset to one minus the adjusted value, so rows still sum to 1.

> **Warning:** `cal_apply` looks for `cal.source_column` by name. If the frame does not have it, the frame comes back unchanged and nothing is raised. That is also why `predict(type="class")` is not calibrated: the class frame has no probability column, so the labels are the model's own (the next block counts them). For labels from calibrated probabilities, take `type="prob"` and cut it yourself.

## Choosing a method

`"logistic"` fits a logistic regression of the outcome on the score (Platt scaling). `"beta"` fits one on `log(p)` and `log(1 - p)`, so it can bend the two ends differently. `"isotonic"` fits a step function that only has to be non-decreasing. All three clip their output to `[0, 1]`.

```python
rows, fits = {"raw": score(raw[".pred_1"])}, {}
for method in ["logistic", "isotonic", "beta"]:
    fits[method] = wf.add_postprocessor(calibrate=method).fit(train, data_calibration=held)
    rows[method] = score(fits[method].predict(test, type="prob")[".pred_1"])
print(pd.DataFrame(rows).T.to_string())
iso = fits["isotonic"].predict(test, type="prob")[".pred_1"]
print("isotonic: distinct values", iso.nunique(), "| exactly 0 or 1:", int(((iso == 0) | (iso == 1)).sum()))
cls = fits["isotonic"].predict(test, type="class")[".pred_class"].astype(int)
same = cls.equals(raw_fit.predict(test, type="class")[".pred_class"].astype(int))
print("class labels identical to the uncalibrated fit:", same)
print("labels that disagree with calibrated p >= 0.5:", int((cls.to_numpy() != (iso >= 0.5).to_numpy().astype(int)).sum()))
prop_fit = wf.add_postprocessor(calibrate="logistic", calibration_prop=0.25).fit(pd.concat([train, held]))
idx = prop_fit.calibrator.calibration_index
print("calibration_prop=0.25:", prop_fit.extract_postprocessor(), "| index", idx.min(), "to", idx.max())
```

```text
          brier_score  log_loss  expected_calibration_error  roc_auc
raw            0.2411    0.8568                      0.1856   0.7340
logistic       0.2097    0.6095                      0.0365   0.7340
isotonic       0.2173    1.2033                      0.0675   0.7256
beta           0.2123    0.6196                      0.0606   0.7340
isotonic: distinct values 23 | exactly 0 or 1: 49
class labels identical to the uncalibrated fit: True
labels that disagree with calibrated p >= 0.5: 35
calibration_prop=0.25: {'calibration_prop': 0.25, 'calibrate': 'logistic', 'calibration_rows': 275} | index 825 to 1099
```

On these 300 held-out rows the two-parameter logistic map does best. Isotonic regression lowers the Brier score but makes log loss worse than the raw model (1.2033 against 0.8568). Its step function has 23 levels, 49 test rows land on a step of exactly 0 or 1, and log loss charges heavily for each of those that is wrong. Isotonic also ties scores together, which is why its `roc_auc` moves a little. Prefer `"logistic"` or `"beta"` with a few hundred calibration rows, and keep `"isotonic"` for thousands. The last line uses `calibration_prop` instead of a second frame: of 1,100 rows the last 275 train the calibrator. The docstring says the model then fits on the head only. If the data has a datetime column the rows are sorted on the first one before the cut; otherwise row order is taken as time order.

> **Note:** This is not `py_rsample.internal_calibration_split` (Chapter 18). No file in `py_workflows` or `py_tune` imports that function. The workflow calibrator takes a plain time-ordered tail, or the frame you hand it. Use `internal_calibration_split` when you want to build `data_calibration` yourself from one split of a resample.

`"linear"` is the regression method. It regresses the outcome on `.pred` and replaces `.pred` with the fitted line. A heavily penalised ridge shrinks its predictions towards the mean, and a line is enough to undo that:

```python
r = np.random.default_rng(7)
reg = pd.DataFrame(r.normal(size=(600, 3)), columns=["a", "b", "c"])
reg["y"] = 5 + 3 * reg["a"] - 2 * reg["b"] + reg["c"] + r.normal(0, 1, 600)
r_train, r_held, r_test = reg.iloc[:300], reg.iloc[300:450], reg.iloc[450:]
ridge = workflow().add_formula("y ~ a + b + c").add_model(linear_reg(penalty=300.0, mixture=0.0).set_engine("sklearn"))
lin_fit = ridge.add_postprocessor(calibrate="linear").fit(r_train, data_calibration=r_held)
m = lin_fit.calibrator.model
print("calibrator:", round(float(m.intercept_), 4), "+", round(float(m.coef_[0]), 4), "* .pred")
for name, f in [("ridge", ridge.fit(r_train)), ("ridge + linear", lin_fit)]:
    p = f.predict(r_test)[".pred"]
    print(f"{name:15s} rmse {float(rmse(r_test['y'], p)['value'].iloc[0]):.4f}  slope of truth on prediction {np.polyfit(p, r_test['y'], 1)[0]:.3f}")
```

```text
calibrator: -5.2041 + 2.0863 * .pred
ridge           rmse 2.1628  slope of truth on prediction 1.998
ridge + linear  rmse 1.0090  slope of truth on prediction 0.958
```

Before calibration, a one-unit rise in the prediction went with a two-unit rise in the truth. The fitted line `-5.2041 + 2.0863 * .pred` stretches the predictions back out, the slope returns to about 1 and RMSE falls from 2.16 to 1.01. A linear calibrator cannot fix a model whose errors are not a straight-line function of its prediction.

## What the calibrator refuses

```python
def show(label, call):
    try:
        call()
        print(f"{label}: no error")
    except (ValueError, TypeError) as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")
post = wf.add_postprocessor(calibrate="logistic")
show("unknown method", lambda: wf.add_postprocessor(calibrate="platt"))
show("no held-out rows", lambda: post.fit(train))
show("training rows again", lambda: post.fit(train, data_calibration=train.iloc[:200]))
show("frame without calibrate", lambda: wf.fit(train, data_calibration=held))
show("one class held out", lambda: post.fit(train, data_calibration=held[held["y"] == 1]))
show("not a Calibrator", lambda: cal_apply({"method": "logistic"}, raw))
show("half the frame is training rows", lambda: post.fit(train, data_calibration=clf.iloc[600:1100]))
```

```text
unknown method: ValueError: calibrate must be one of logistic, isotonic, beta, linear; got 'platt'
no held-out rows: ValueError: calibrate requires data_calibration= or calibration_prop= so the calibrator is fit on rows the model did not train on
training rows again: ValueError: data_calibration overlaps the training rows; a calibrator must be fit on rows the model did not train on
frame without calibrate: ValueError: data_calibration requires add_postprocessor(calibrate=...)
one class held out: ValueError: calibration split needs both outcome classes
not a Calibrator: TypeError: calibrator must be a Calibrator, got <class 'dict'>
half the frame is training rows: no error
```

The first six lines are the guards. Passing both `data_calibration` and `calibration_prop` raises too; I read that one in `resolve_calibration_frames`. The last line of the output is a gap in them. The overlap check only fires when every calibration row carries a training index label and the same values; I read that in `_reject_identical_overlap`. A frame in which 200 of 500 rows were training rows is accepted, and so is a copy of the training rows with a fresh index. Keeping the two sets apart is your job.

## roc_curve: what calibration does not change

`roc_curve(truth, prob, positive_class=1)` returns one row per distinct predicted probability, from highest to lowest, with columns `threshold`, `fpr` and `tpr`. The first row is the `(0, 0)` corner with `threshold = inf`. Tied scores collapse into one point.

```python
curve = roc_curve(test["y"], raw[".pred_1"])
after = roc_curve(test["y"], calibrated[".pred_1"])
print(curve.head(2).round(4).to_string(index=False))
same_shape = bool(np.allclose(curve[["fpr", "tpr"]], after[["fpr", "tpr"]]))
print("points:", len(curve), "and", len(after), "| same fpr and tpr:", same_shape)
tpr, fpr = curve["tpr"].to_numpy(), curve["fpr"].to_numpy()
print("trapezoid area", round(float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)), 4),
      "| roc_auc", score(raw[".pred_1"])["roc_auc"])
k = int(np.argmax(tpr - fpr))
print("largest tpr - fpr at raw threshold", round(float(curve["threshold"].iloc[k]), 4),
      "= calibrated threshold", round(float(after["threshold"].iloc[k]), 4),
      "| tpr", round(float(tpr[k]), 3), "fpr", round(float(fpr[k]), 3))
show("string labels, default positive_class", lambda: roc_curve(["a", "b", "b"], [0.1, 0.9, 0.4]))
```

```text
 threshold  fpr   tpr
       inf  0.0 0.000
    0.9999  0.0 0.005
points: 401 and 401 | same fpr and tpr: True
trapezoid area 0.734 | roc_auc 0.734
largest tpr - fpr at raw threshold 0.4108 = calibrated threshold 0.4471 | tpr 0.729 fpr 0.338
string labels, default positive_class: ValueError: roc_curve needs both positive and negative observations (positive_class=1, got 0 of 3 positive)
```

The raw and calibrated curves are the same 401 points; only the `threshold` column differs. The point furthest above the diagonal is a cutoff of 0.4108 on the raw scale and 0.4471 on the calibrated one, and it catches 72.9% of positives at a 33.8% false-positive rate either way. So use `roc_curve` to pick an operating point and the scores above to judge the probabilities. Summing trapezoids under the curve gives `roc_auc`. Labels that are not 0 and 1 need `positive_class`; without it the function finds no positives and raises.

## A backtest of two workflows

The second half of the chapter needs forecast errors. The series is eight years of seeded monthly data in which `y` depends on two persistent drivers, `x` and `z`. One workflow uses both and the other uses `x` alone. The backtest follows Chapter 56: two revisions per month from `create_vintage_data`, an expanding `VintageCV` that forecasts three months at a time, and `future_predictors="persistence"` so the test window only uses driver values that were published at the forecast date.

```python
from py_backtest import VintageCV, create_vintage_data
from py_workflowsets import WorkflowSet
from py_yardstick import bias, dm_test, mae, metric_set, residual_lag1
g = np.random.default_rng(101)
months = 96
x, z = np.zeros(months), np.zeros(months)
for t in range(1, months):
    x[t] = 0.7 * x[t - 1] + g.normal()
    z[t] = 0.8 * z[t - 1] + g.normal()
final = pd.DataFrame({"date": pd.date_range("2017-01-01", periods=months, freq="MS"),
                      "y": 20 + 2.0 * x + 1.2 * z + g.normal(0, 1.5, months), "x": x + 10, "z": z + 10})
vint = create_vintage_data(final, date_column="date", n_revisions=2, revision_std=0.01,
                           revision_lag="1 month", seed=101)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=48, assess=3,
               expanding=True, outcome_col="y", future_predictors="persistence")
ws = WorkflowSet.from_cross(preproc={"full": "y ~ x + z", "x_only": "y ~ x"}, models={"lm": linear_reg()})
bt = ws.fit_backtests(cv, metrics=metric_set(rmse, mae, bias))
print(cv)
print(bt.rank_results("rmse").round(4).to_string(index=False))
```

```text
VintageCV(16 splits, initial=48 dates, assess=3 dates, lag=0 dates, step=3 dates, window=expanding, vintage_selection='latest')
 rank  wflow_id  mean_rmse  std_rmse  n_vintages
    1   full_lm     3.0391    1.2708          16
    2 x_only_lm     3.8008    1.4476          16
```

Sixteen vintages forecast three months each, so each workflow has 48 predictions. `full_lm` has the lower mean RMSE, 3.04 against 3.80, but the standard deviation across vintages is 1.3 to 1.4. The question for the rest of this part is whether a gap of 0.76 means anything next to that spread.

## The Diebold-Mariano test on a backtest

`diebold_mariano_test(model_a, model_b, h=None, loss="squared", alternative="two-sided", alpha=0.05, hln=True, by=None)` pairs the two workflows' predictions on `vintage_date` and the date column, orders the pairs by date, and forms one loss differential per prediction: `d = L(e_a) - L(e_b)` with `e = actual - .pred`. It then tests whether the mean of `d` is zero. The result is a dictionary. The block prints it, then varies one argument at a time, and ends with `test_model_significance`, the older method on the same object.

```python
dm = bt.diebold_mariano_test("full_lm", "x_only_lm")
items = [f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in dm.items() if k != "interpretation"]
print(dm["interpretation"])
print(textwrap.fill(" | ".join(items), 100))
calls = [("default", {}), ("h=1", {"h": 1}), ("hln=False", {"hln": False}),
         ("loss='absolute'", {"loss": "absolute"}), ("alternative='less'", {"alternative": "less"})]
table = []
for label, kw in calls:
    res = bt.diebold_mariano_test("full_lm", "x_only_lm", **kw)
    table.append({"call": label, "statistic": round(res["statistic"], 4), "p_value": round(res["p_value"], 4),
                  "nw_lags": res["nw_lags"], "winner": res["winner"]})
print(pd.DataFrame(table).to_string(index=False))
fold = bt.test_model_significance("full_lm", "x_only_lm", metric="rmse")
print("test_model_significance:", {k: fold[k] for k in ["dm_statistic", "p_value", "winner", "n_folds"]})
```

```text
Model full_lm is significantly more accurate (p=0.0342)
statistic=-2.1806 | dm_statistic=-2.3006 | p_value=0.0342 | is_significant=True | winner=full_lm |
mean_loss_diff=-5.6606 | model_a_mean_loss=10.75 | model_b_mean_loss=16.4106 | n_obs=48 | h=3 |
nw_lags=2 | loss=squared | hln=True | alpha=0.05 | alternative=two-sided
              call  statistic  p_value  nw_lags  winner
           default    -2.1806   0.0342        2 full_lm
               h=1    -2.9101   0.0055        0 full_lm
         hln=False    -2.3006   0.0214        2 full_lm
   loss='absolute'    -2.2056   0.0323        2 full_lm
alternative='less'    -2.1806   0.0171        2 full_lm
test_model_significance: {'dm_statistic': -2.0974, 'p_value': 0.0533, 'winner': 'tie', 'n_folds': 16}
```

`statistic` is the test statistic after the Harvey-Leybourne-Newbold small-sample correction, and `dm_statistic` is the uncorrected one. Negative means `model_a` has the lower loss. `p_value` comes from a t distribution on `n_obs - 1` degrees of freedom. `winner` is a workflow id only when `p_value < alpha`; otherwise it is the string `"tie"`. `mean_loss_diff` is the mean of `d`, here the difference of the two mean squared errors, 10.75 minus 16.41. `n_obs` is the number of paired predictions. `h` was not passed, so it was set to the largest number of predictions one vintage made, 3, and `nw_lags = h - 1` autocovariances entered the variance. On this backtest the full model is more accurate, with p = 0.034. The arguments change the answer, so set them on purpose:

- `h=1` treats the 48 predictions as independent one-step forecasts. They are not: each vintage makes three with the same stale driver values, so their errors move together. The p-value of 0.0055 overstates the evidence. Pass `h=1` only when each vintage makes one forecast.
- `hln=False` drops the small-sample correction and compares with the normal distribution. With 48 pairs that is slightly too generous.
- `loss="absolute"` tests the mean absolute error gap. Any other value raises `ValueError`; I read that in the source.
- `alternative="less"` is the one-sided test that `model_a` is more accurate, and `"greater"` that `model_b` is. Choose the side before you look at the result.
- `by=["region"]` adds key columns for panel results, where one vintage and date holds several rows. Without it the method raises and names `by=` (taken from the source; this chapter does not run it).

`test_model_significance` reaches the other verdict: p = 0.0533 and `"tie"`. It squares each vintage's RMSE, takes one difference per vintage and runs a paired t-test on those 16 numbers. Its `dm_statistic` key is that t statistic. Its docstring says it is not a full Diebold-Mariano test and that its p-values may be anti-conservative, because nothing in it allows for autocorrelation. Use `diebold_mariano_test` for a claim about forecasts, and keep the fold-level test as a quick look.

### How it differs from the other Diebold-Mariano calls

| Call | Taught in | Unit of comparison | Variance | Returns |
|---|---|---|---|---|
| `BacktestResults.diebold_mariano_test` | this chapter | one loss differential per paired prediction | Newey-West, Bartlett weights, `h - 1` lags | dict; `statistic` is HLN-corrected, `dm_statistic` is not |
| `BacktestResults.test_model_significance` | Chapter 52 | one differential per vintage, built from the fold metric | plain sample variance, t on `n_folds - 1` | dict; its `dm_statistic` is a paired t statistic |
| `py_yardstick.dm_test(e1, e2, h, loss)` | Chapters 13, 157 and 34 (named in 21 and 32) | two error vectors you supply | Newey-West, rectangular kernel, `h - 1` lags | `metric`/`value` frame; `dm_statistic` is HLN-corrected |

The method and the function agree exactly at `h=1`, where no autocovariance term enters. At `h=3` they weight the autocovariances differently and the statistics part:

```python
pred = bt.collect_predictions().sort_values(["date", "vintage_date"])
e_full = pred.loc[pred["wflow_id"] == "full_lm", "residual"].to_numpy()
e_x = pred.loc[pred["wflow_id"] == "x_only_lm", "residual"].to_numpy()
for h in (1, 3):
    fn = dm_test(e_full, e_x, h=h).set_index("metric")["value"]
    me = bt.diebold_mariano_test("full_lm", "x_only_lm", h=h)
    print(f"h={h}: dm_test {fn['dm_statistic']:.4f} (p {fn['p_value']:.4f}) | method {me['statistic']:.4f} (p {me['p_value']:.4f})")
show("a model against itself", lambda: bt.diebold_mariano_test("full_lm", "full_lm"))
show("h too large", lambda: bt.diebold_mariano_test("full_lm", "x_only_lm", h=48))
```

```text
h=1: dm_test -2.9101 (p 0.0055) | method -2.9101 (p 0.0055)
h=3: dm_test -1.8563 (p 0.0697) | method -2.1806 (p 0.0342)
a model against itself: ValueError: Loss differential has zero variance; DM statistic undefined
h too large: ValueError: h (48) must be smaller than the number of paired predictions (48)
```

At `h=3` the function gives p = 0.070 and the method p = 0.034 on the same errors. Neither is wrong; they are two estimators of the same long-run variance. State which one you used. The method only compares workflows inside one `BacktestResults`, and it has no callable loss: for the decision-cost test in Chapter 34, take the errors from `collect_predictions()` as above and call `dm_test`.

## residual_lag1: seeing the autocorrelation

`residual_lag1(residuals)` turns a vector into lag-1 pairs: `t` (row position of the later value), `resid` and `resid_lag1`. It is the data behind `plot_residual_lag1` in Chapter 15. A pair is dropped when either neighbour is NaN. Here it is applied to the loss differential, which is the series the Diebold-Mariano variance is about.

```python
d = e_full**2 - e_x**2
pairs = residual_lag1(d)
print(pairs.head(3).round(3).to_string(index=False))
print("pairs:", len(pairs), "from", len(d), "values | lag-1 correlation of the loss differential:",
      round(float(pairs["resid"].corr(pairs["resid_lag1"])), 3))
print("with a NaN:", residual_lag1([1.0, np.nan, 2.0, 3.0]).to_dict("records"))
```

```text
 t   resid  resid_lag1
 1 -28.584     -43.209
 2  -7.885     -28.584
 3 -43.412      -7.885
pairs: 47 from 48 values | lag-1 correlation of the loss differential: 0.384
with a NaN: [{'t': 3, 'resid': 3.0, 'resid_lag1': 2.0}]
```

The loss differential has a lag-1 correlation of 0.384. A test that assumes independence, which is what `h=1` and the fold-level t-test both do within a vintage, counts each of those neighbouring values as fresh evidence. The Newey-West lags exist for this. The last line shows the NaN rule: of three possible pairs in `[1, NaN, 2, 3]`, only the pair at `t=3` has two real values.

![Left: calibrated probability against raw probability for the logistic, isotonic and beta calibrators, with a dotted diagonal. The logistic curve runs from about 0.22 to 0.78, the isotonic curve is a staircase and the beta curve is steep at both ends. Right: bar chart of the 48 loss differentials in date order, squared error of full_lm minus x_only_lm, mostly negative with a dashed mean at -5.66.](../images/ch101_calibration_maps_and_loss_differential.png)

Figure: left, `Calibrator.apply_values` on a grid of scores for the three fits in the calibrator section; right, the loss differential `d` behind the Diebold-Mariano test. Each map moves a score of 0.05 up and a score of 0.95 down, and the bars come in runs of one sign, which is the lag-1 correlation of 0.384.

![Left: RMSE of the 3-month forecast for each of 16 backtest vintages for the full and x-only workflows, with the lines crossing several times. Right: scatter of the loss differential against its value one step earlier, with a positive slope](../images/ch101_vintage_rmse_and_loss_lag1.png)

*The backtest from this section (seeded monthly series, 16 vintages, seed 101). Left: the per-vintage RMSE behind the two means in the ranking table; `full_lm` wins most vintages but not all. Right: `residual_lag1()` applied to the squared-error difference `d`; the lag-1 correlation is the 0.384 printed above.*

## Metrics you cannot rank by

Ranking code in `py_backtest`, `py_tune` and `py_workflowsets` asks `py_yardstick.resolve_metric_direction(name)` whether larger or smaller is better. Chapter 16 showed it refusing a runs test. The three constants behind that decision are public and read-only:

```python
from py_yardstick import (BUILTIN_METRIC_DIRECTIONS, DIAGNOSTIC_METRICS, TARGET_VALUED_METRICS,
                          register_metric_direction, resolve_metric_direction)
print("TARGET_VALUED_METRICS", dict(TARGET_VALUED_METRICS))
print("DIAGNOSTIC_METRICS", sorted(DIAGNOSTIC_METRICS))
for direction in ("minimize", "maximize"):
    names = [k for k, v in BUILTIN_METRIC_DIRECTIONS.items() if v == direction]
    print(direction, len(names), names)
try:
    TARGET_VALUED_METRICS["me"] = 1.0
except TypeError as exc:
    print("TypeError:", exc)
for name in ["R_Squared", "me", "interval_coverage", "ljung_box_p", "hit_rate"]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            print(f"{name}: {resolve_metric_direction(name)}", "".join(f" [UserWarning: {w.message}]" for w in caught))
        except ValueError as exc:
            print(f"{name}: ValueError: {exc}")
```

```text
TARGET_VALUED_METRICS {'me': 0.0, 'bias': 0.0, 'tracking_signal': 0.0, 'durbin_watson': 2.0, 'interval_coverage': None}
DIAGNOSTIC_METRICS ['adf_p', 'adf_stat', 'adf_test', 'ljung_box', 'ljung_box_p', 'ljung_box_stat', 'runs_test', 'runs_test_p', 'runs_test_stat', 'shapiro_wilk', 'shapiro_wilk_p', 'shapiro_wilk_stat']
minimize 28 ['rmse', 'mae', 'mape', 'smape', 'mse', 'log_loss', 'brier_score', 'crps', 'pinball_loss', 'rse', 'mase', 'rmsse', 'mdae', 'rmsle', 'pinball', 'quantile_loss', 'deviance', 'aic', 'bic', 'hqic', 'wape', 'interval_width', 'winkler_score', 'quantile_score', 'expected_calibration_error', 'newsvendor_cost', 'rec_aoc', 'rroc_aoc']
maximize 22 ['r_squared', 'rsq', 'rsq_trad', 'r2', 'adj_r_squared', 'adjusted_r_squared', 'accuracy', 'precision', 'recall', 'f1', 'f_meas', 'specificity', 'balanced_accuracy', 'bal_accuracy', 'mcc', 'auc_roc', 'roc_auc', 'directional_accuracy', 'mda', 'gini', 'pr_auc', 'auprc']
TypeError: 'mappingproxy' object does not support item assignment
R_Squared: maximize
me: ValueError: 'me' is best when closest to 0.0, not when largest or smallest, so it cannot rank candidates. Rank by a loss (e.g. winkler_score for intervals, mae for bias) or call register_metric_direction() to opt in.
interval_coverage: ValueError: 'interval_coverage' is best when closest to the nominal coverage level, not when largest or smallest, so it cannot rank candidates. Rank by a loss (e.g. winkler_score for intervals, mae for bias) or call register_metric_direction() to opt in.
ljung_box_p: ValueError: 'ljung_box_p' is a diagnostic test (a test statistic and a p-value), not a score, so it cannot rank candidates. Report it alongside a loss such as rmse, or call register_metric_direction() to opt in.
hit_rate: minimize  [UserWarning: Unknown metric direction for 'hit_rate'; defaulting to 'minimize'. Call register_metric_direction(name, direction) to declare it.]
```

`TARGET_VALUED_METRICS` maps each name to its best value; `None` means the target depends on the call, as nominal coverage does. `DIAGNOSTIC_METRICS` is a frozenset of test names and their output rows. `BUILTIN_METRIC_DIRECTIONS` holds 50 names. `me` is a name in the table only: `py_yardstick` has no `me` function, and the mean-error metric is `bias` (prediction minus truth, positive when over-forecasting). Names are lower-cased before the lookup. The order is: the registry, then a `.direction` attribute on the same-named function in `py_yardstick.metrics` or `py_yardstick.strategy_metrics`, then the built-in table. A target-valued or diagnostic name with no registered direction raises `ValueError`. Any other unknown name is minimised with a `UserWarning` on every call, which is wrong for a hit rate.

The backtest above scored `bias`, so the refusal reaches `rank_results`. `register_metric_direction(name, direction)` is the opt-in. It is the right call for a custom metric the library has never heard of, and a risky one for a target-valued metric:

```python
show("rank by bias", lambda: bt.rank_results("bias"))
register_metric_direction("Hit_Rate", "maximize")
print("hit_rate:", resolve_metric_direction("hit_rate"))
register_metric_direction("bias", "minimize")
print(bt.rank_results("bias").round(4).to_string(index=False))
err = bt.collect_predictions().assign(err=lambda f: f[".pred"] - f["actual"])
print(err.groupby("wflow_id")["err"].mean().abs().sort_values().round(4).to_string())
```

```text
rank by bias: ValueError: 'bias' is best when closest to 0.0, not when largest or smallest, so it cannot rank candidates. Rank by a loss (e.g. winkler_score for intervals, mae for bias) or call register_metric_direction() to opt in.
hit_rate: maximize
 rank  wflow_id  mean_bias  std_bias  n_vintages
    1   full_lm    -0.0851    2.6264          16
    2 x_only_lm     1.2466    3.3595          16
wflow_id
full_lm      0.0851
x_only_lm    1.2466
```

Registering `hit_rate` as `"maximize"` removes the warning and gives the right order. Registering `bias` as `"minimize"` makes `rank_results("bias")` run, and here it happens to put the right workflow first. It is still the wrong rule: minimising prefers a bias of -3 to a bias of 0.1. The last two lines rank by distance from zero instead, which is what the metric means. A registration lasts for the whole Python process, overrides the built-in table, and the module has no function to remove one. Chapter 16's advice stands: rank by a loss and report the target-valued metric next to it.

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| `add_postprocessor(calibrate=...)` then `fit(train)` | `ValueError: calibrate requires data_calibration= or calibration_prop=` | Pass a held-out frame, or set `calibration_prop` |
| Reusing training rows as `data_calibration` | A pure slice of the training frame raises; a frame that only partly overlaps is accepted silently | Keep the calibration rows disjoint yourself |
| `cal_apply` on a frame without `source_column` | The frame comes back unchanged, no error | Check `cal.source_column` is in the frame |
| Expecting `predict(type="class")` to be calibrated | Labels equal the uncalibrated fit's; 35 of 400 disagree with calibrated `p >= 0.5` | Cut `type="prob"` yourself |
| Judging a calibrator by `roc_auc` | 0.734 before and after | Compare `brier_score`, `log_loss`, `expected_calibration_error` |
| `diebold_mariano_test(..., h=1)` on a 3-step backtest | p = 0.0055 instead of 0.0342 | Leave `h=None`, or pass the real horizon |
| Reading `dm_statistic` as the corrected statistic | In the method it is uncorrected (-2.3006); `statistic` is corrected (-2.1806) | Report `statistic` and `p_value` |
| Quoting `test_model_significance` as Diebold-Mariano | A paired t-test on 16 fold metrics; p = 0.0533, `"tie"` | Use `diebold_mariano_test` |
| `rank_results("bias")` | `ValueError: 'bias' is best when closest to 0.0 ...` | Rank by a loss; sort bias by absolute value yourself |

## Summary

- A `Calibrator` is fitted by `Workflow.fit` when the workflow has `add_postprocessor(calibrate=...)`, on `data_calibration` or on the `calibration_prop` tail. It lives on `fit.calibrator`, and `cal_apply(calibrator, frame)` applies it to any prediction frame.
- `"logistic"`, `"beta"` and `"isotonic"` adjust the positive-class probability; `"linear"` adjusts `.pred`. On the boosted tree the logistic calibrator cut calibration error from 0.19 to 0.04 and left `roc_auc` unchanged.
- `predict(type="class")` is not calibrated, a missing source column is skipped silently, and the overlap guard catches only a pure slice of the training rows. `roc_curve` returns `threshold`, `fpr`, `tpr`. An increasing calibrator changes the thresholds and nothing else.
- `BacktestResults.diebold_mariano_test` tests per-prediction loss differentials with a Bartlett Newey-West variance and the HLN correction. `h` defaults to the predictions per vintage. `test_model_significance` is a fold-level paired t-test, and `py_yardstick.dm_test` uses a rectangular kernel, so the three agree only in simple cases.
- `residual_lag1` gives the lag-1 pairs of any series; the loss differential's correlation was 0.38. `TARGET_VALUED_METRICS` and `DIAGNOSTIC_METRICS` list the names `resolve_metric_direction` refuses. `register_metric_direction` is for custom metrics; using it on `bias` makes the ranking run without making it right.

## Exercises

1. Refit the boosted tree with `learn_rate=0.05` and score the raw probabilities. How much is left for a calibrator to fix? Fit all three probability methods and compare.
2. Shrink the held-out set to 60 rows and refit the logistic and isotonic calibrators. Which one degrades more on the test set, and what does `iso.nunique()` tell you about why?
3. Rebuild the backtest with `assess=1`. What `h` does `diebold_mariano_test` choose, and do the method and `py_yardstick.dm_test` now agree at the default?
4. Write a function that takes `bt.collect_predictions()` and returns one row per workflow with `bias`, absolute bias and RMSE, sorted by RMSE. Explain to a colleague why you did not register a direction for `bias`.
