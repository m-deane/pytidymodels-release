# Chapter 39: Panel Forecasting: Nested, Global and Per-Group Workflows

Chapter 44 introduced panel data and nested modeling for regression. This chapter applies the same machinery to forecasting: one model per series (`fit_nested`), one model for all series (`fit_global`), and what happens when a series is too short. All blocks use the refinery file (`_md/__data/refinery_margins.csv`: 10 countries, 192 monthly rows each, 2006 to 2021) and forecast `refinery_kbd`, the throughput of each country's refineries, which differs by country.

## Learning Objectives

- Fit one time series model per group with `fit_nested` and forecast each group
- Read the group-level metrics from `extract_outputs()`
- Compare a model against a per-group seasonal-naive baseline
- Recognise when `min_group_size` skips a short series (recipe workflows only)
- Know where `fit_global` works for time series and where it does not

```mermaid
flowchart TD
    A["Panel: many series<br/>in one frame"] --> B{"Raw-path model<br/>(arima_reg, exp_smoothing)?"}
    B -->|"yes"| C["fit_nested(group_col=)<br/>one model per series"]
    B -->|"no: tabular learner"| D{"Lags and calendar<br/>features in a recipe?"}
    D -->|"yes"| E["fit_global(group_col=)<br/>one model, shared strength"]
    D -->|"no"| F["recursive_reg multi-series engine<br/>(series_col=)"]
    C --> G["Recipe workflow, series under<br/>min_group_size: skipped, not pooled"]
```

## One model per series

`Workflow.fit_nested(data, group_col=...)` fits the workflow once per level of the group column and returns a `NestedWorkflowFit`. `evaluate(test)` adds test rows; `forecast(horizon=)` projects every group.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train, test = d[d["date"] <= "2020-12-01"], d[d["date"] > "2020-12-01"]
print("train rows:", len(train), "| test rows:", len(test), "| groups:", d["country"].nunique())

spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
wf = workflow().add_formula("refinery_kbd ~ date").add_model(spec)
nested = wf.fit_nested(train, group_col="country").evaluate(test)
print(type(nested).__name__, "| groups:", len(nested.group_names))

outputs, coefs, stats = nested.extract_outputs()
print("outputs", outputs.shape, "| coefficients", coefs.shape, "| stats", stats.shape)
rm = stats[stats["metric"] == "rmse"].pivot(index="group", columns="split", values="value")
print(rm.round(1))

fc = nested.forecast(horizon=3)
print(fc.columns.tolist(), fc.shape)
print(fc[fc["country"] == "Norway"].round(1).to_string(index=False))
```

```text
train rows: 1800 | test rows: 120 | groups: 10
NestedWorkflowFit | groups: 10
outputs (1920, 10) | coefficients (50, 12) | stats (300, 7)
split                     test       train
group                                     
Algeria              56.767856   117.92519
Denmark               6.135236   23.996449
Germany             122.618433  232.393085
Italy               261.300829  191.105216
Netherlands          75.165989  111.592587
Norway               59.903217   43.831546
Romania              47.172146   43.038664
Russian Federation  440.293087  426.149406
Turkey               61.100332   66.396442
United Kingdom      111.157933  173.601261
['date', '.pred', 'country'] (30, 3)
      date  .pred country
2021-01-01  328.8  Norway
2021-02-01  330.2  Norway
2021-03-01  321.2  Norway
```

`outputs` stacks the observation rows of all groups; `coefficients` and `stats` carry a `group` column. A pooled RMSE would be dominated by Russia (mean about 5,400 kbd); read the per-group table, or scale-free metrics.

![Three refinery countries: the last 36 training months, the 2021 actuals, and the per-country SARIMA forecast from fit_nested.](../images/ch135_nested_forecasts_by_country.png)

*Refinery throughput (`refinery_kbd`) from `refinery_margins.csv`, trained through December 2020 and scored on 2021. One SARIMA per country; Norway's level shift in 2021 is not something an ARIMA fitted on 2020 and earlier can anticipate.*

## Always keep a baseline per group

The same nested call with a seasonal-naive spec gives every group a benchmark. MASE is scale-free, so it is comparable across countries.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
from py_yardstick import mase

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train, test = d[d["date"] <= "2020-12-01"], d[d["date"] > "2020-12-01"]

specs = {
    "seasonal naive": pp.naive_reg(strategy="seasonal_naive", seasonal_period=12),
    "SARIMA": pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                           seasonal_differences=1, seasonal_ma=1, seasonal_period=12),
}
rows = {}
for name, spec in specs.items():
    wf = workflow().add_formula("refinery_kbd ~ date").add_model(spec)
    nested = wf.fit_nested(train, group_col="country")
    pred = nested.predict(test)               # '.pred' and 'country'
    pred = pred.reset_index(drop=True)
    for g, gtest in test.groupby("country"):
        gp = pred[pred["country"] == g][".pred"].reset_index(drop=True)
        gt = gtest["refinery_kbd"].reset_index(drop=True)
        gtr = train[train["country"] == g]["refinery_kbd"]
        rows.setdefault(g, {})[name] = mase(gt, gp, train=gtr, m=12).iloc[0]["value"]
tab = pd.DataFrame(rows).T
tab["SARIMA better"] = tab["SARIMA"] < tab["seasonal naive"]
print(tab.round(2))
print("groups where SARIMA beats the naive benchmark:", int(tab["SARIMA better"].sum()), "of", len(tab))
```

```text
                    seasonal naive  SARIMA  SARIMA better
Algeria                       0.47    0.56          False
Denmark                       0.88    0.35           True
Germany                       1.53    0.91           True
Italy                         1.73    1.93          False
Netherlands                   1.47    0.76           True
Norway                        1.63    1.43           True
Romania                       1.24    1.14           True
Russian Federation            1.94    1.97          False
Turkey                        1.40    0.64           True
United Kingdom                1.95    1.10           True
groups where SARIMA beats the naive benchmark: 7 of 10
```

A pooled average hides the groups where the complicated model loses. This table is the deliverable that tells you whether `fit_nested` was worth it.

## Short series are skipped, not pooled, but only with a recipe

`min_group_size` defaults to 30. With a recipe, a group with fewer rows is skipped with a warning, and `allow_pooled_fallback=False` (the default) means its preprocessing is never taken from the pooled panel. The first block shows what happens with a formula-only workflow, the second with a recipe. Both add a short group made of the first 10 rows of Norway's series, relabelled `short_group_demo`; it is an artefact of this example, not a real series.

```python
import warnings
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train = d[d["date"] <= "2020-12-01"]
short = train[train["country"] == "Norway"].head(10).copy()
short["country"] = "short_group_demo"
panel = pd.concat([train[train["country"].isin(["Norway", "Denmark"])], short])

wf = workflow().add_formula("refinery_kbd ~ date").add_model(pp.naive_reg(strategy="naive"))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    nested = wf.fit_nested(panel, group_col="country")
print("formula-only fitted groups:", sorted(nested.group_names))
for w in caught:
    print("warning:", str(w.message)[:160])
```

```text
formula-only fitted groups: ['Denmark', 'Norway', 'short_group_demo']
warning: per_group_prep=True requires a recipe preprocessor. Workflow uses formula-only preprocessing. Falling back to per_group_prep=False.
warning: The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future. This includes implicit conversion of bare integers (e.g. `+ 1`). Pl
warning: The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future. This includes implicit conversion of bare integers (e.g. `+ 1`). Pl
warning: The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future. This includes implicit conversion of bare integers (e.g. `+ 1`). Pl
```

A formula-only workflow cannot do per-group preprocessing, so `fit_nested` falls back to `per_group_prep=False`, and then `min_group_size` has no effect: the 10-row series is fitted. Give the workflow a recipe and the guard applies:

```python
import warnings
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
from py_recipes import recipe

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train = d[d["date"] <= "2020-12-01"]
short = train[train["country"] == "Norway"].head(10).copy()
short["country"] = "short_group_demo"
panel = pd.concat([train[train["country"].isin(["Norway", "Denmark"])], short])

wf = workflow().add_recipe(recipe(panel, "refinery_kbd ~ date")).add_model(pp.naive_reg(strategy="naive"))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    nested = wf.fit_nested(panel, group_col="country")
print("recipe workflow fitted groups:", sorted(nested.group_names))
for w in caught:
    print("warning:", str(w.message)[:200])
```

```text
recipe workflow fitted groups: ['Denmark', 'Norway']
warning: Group 'short_group_demo' has only 10 samples (minimum: 30). The fallback recipe was (or would be) prepped on ALL groups pooled together — other groups' rows and, for supervised selection, their target
```

Lower `min_group_size` or drop the long tail of short series if you need every series fitted. With `allow_pooled_fallback=True` the short group would be prepared on the pooled panel, and the warning then states that other groups' rows enter its preprocessing.

## Global models: where they work

`Workflow.fit_global(data, group_col=...)` fits one model on the stacked panel with the group column available as a feature. That suits tabular models. A raw-path model such as `arima_reg` expects one series per date and treats the group column as an exogenous regressor, which fails on text:

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train = d[d["date"] <= "2020-12-01"]
wf = workflow().add_formula("refinery_kbd ~ date").add_model(pp.arima_reg(non_seasonal_ar=1))
try:
    wf.fit_global(train, group_col="country")
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc)[:120])
```

```text
TypeError: unsupported operand type(s) for -: 'str' and 'str'
```

For a single model across many series use the multi-series recursive engine, which takes the panel id as `series_col` (Chapter 42 walks through it with errors and forecasts), or put lag and calendar features into a recipe and use a tabular learner with `fit_global`.

## Residual stage-two models and reconciliation

`NestedWorkflowFit.get_group_residuals()` returns `{group: Series}` of training residuals, `fit_residuals(spec)` fits a second-stage model on them, and `reconcile(hierarchy, method)` makes group forecasts coherent with an aggregate (Chapter 45). The block lists what the object exposes.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

r = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r[["date", "country", "refinery_kbd"]]
train = d[d["date"] <= "2020-12-01"]
wf = workflow().add_formula("refinery_kbd ~ date").add_model(pp.naive_reg(strategy="naive"))
nested = wf.fit_nested(train, group_col="country")
res = nested.get_group_residuals()
print({g: len(s) for g, s in list(res.items())[:3]})
print([m for m in dir(nested) if not m.startswith("_")])
```

```text
{'Algeria': 180, 'Denmark': 180, 'Germany': 180}
['conformal_predict', 'evaluate', 'explain', 'explain_interactions', 'explain_plot', 'extract_fit_parsnip', 'extract_formula', 'extract_outputs', 'extract_preprocessed_data', 'extract_preprocessor', 'extract_spec_parsnip', 'fit_residuals', 'forecast', 'get_feature_comparison', 'get_group_fit', 'get_group_residuals', 'group_col', 'group_fits', 'group_names', 'group_recipes', 'group_train_data', 'predict', 'reconcile', 'save_mlflow', 'selected_features', 'sensitivity', 'workflow']
```

## Pros and cons

| Approach | Pro | Con |
|---|---|---|
| `fit_nested` | Each series gets its own parameters and diagnostics | N fits; short series are skipped; no information shared |
| `fit_global` (tabular) | One model, shares strength across series | Needs features that carry the time structure |
| Multi-series `recursive_reg` | One recursive model across the panel | Lags only; see Chapter 42 for the contract |
| Per-group baseline | Shows where the model adds value | One more fit per group |

## Dashboard

On Build & Execute, the Execute section chooses the fit mode: global (one model for all groups) or nested (per-group models), with a group-by column. Nested runs default to per-group preprocessing, skip groups under 30 usable rows unless pooled fallback is allowed, and show the skip as a run warning (the project notes say the dashboard captures these `UserWarning`s; I did not run a short-group case in the dashboard). The Forecast tab then lets you pick a group.

![Build & Execute, Execute section: fit mode Nested (per-group models), group by country, budget and safeguards.](../images/dash/dash_build_execute.png)

The Leaderboard on Model Comparison reports per-group and overall results for such a run.

![Model leaderboard ranked on test RMSE, per group and overall.](../images/dash/dash_comparison_model_leaderboard.png)

Both captures are from the refinery regression runs in the screenshot catalog (nested and global linear and tree models), not from a time series model; no capture of a nested time series run exists.

## Exercises

1. Add `exp_smoothing(trend="additive", season="additive", seasonal_period=12)` to the MASE table. Which groups does it win?
2. Set `min_group_size=5` in the recipe block and compare the fitted groups.
3. Use `get_group_residuals()` to plot Norway's residuals and check for autocorrelation.
