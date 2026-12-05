# Chapter 176: py_sensitivity

`py_sensitivity` asks a fitted model which inputs it leans on and how its prediction moves when an input moves: permutation importance, partial dependence, ICE, accumulated local effects, one-at-a-time and tornado shocks, elasticity, Morris screening and Friedman's H interaction statistic. It works on a fitted `ModelFit` or `WorkflowFit` and is a model-explanation tool, not a causal one. This page tours the API, runs it, and notes the caveats the package itself raises.

## Learning Objectives

- Place `py_sensitivity` in the stack and list its API from the code
- Run PFI, PDP, ALE, tornado and the H statistic on a fitted workflow
- Read the result containers and the caveats the package attaches
- Compare models, measure importance stability across resamples, and plot
- Know which parts need optional packages and where the dashboard uses them

## Purpose and layer

`py_sensitivity` is an advanced package that reads the fits `py_workflows` produces. `WorkflowFit.sensitivity(data, method=...)` is a thin wrapper over `py_sensitivity.sensitivity(fit, data, method=...)`. Perturbation can happen on the baked (post-recipe) columns or on the raw columns, with the package re-running the recipe; a `PreprocessBridge` owns that translation.

## Public API tour

```python
import inspect
import py_sensitivity as ps

print("SUPPORTED_METHODS:", sorted(ps.SUPPORTED_METHODS))
print("time-series model types known to the package:", len(ps.TIME_SERIES_MODEL_TYPES))
for name in ps.__all__:
    obj = getattr(ps, name)
    if inspect.isclass(obj):
        kind = "class"
    elif callable(obj):
        kind = "function"
    else:
        continue
    params = ", ".join(inspect.signature(obj).parameters) if kind == "function" else ""
    print(f"{kind:8s} {name}({params})"[:140])
```

```text
SUPPORTED_METHODS: ['ale', 'ale_2d', 'elasticity', 'h_statistic', 'ice', 'morris', 'oat', 'pdp', 'pdp_2d', 'pfi', 'tornado']
time-series model types known to the package: 37
function sensitivity(fit, data, method, variables, target, perturb, n_repeats, sample_size, history_buffer, exclude_deterministic, exclude_f
function compare_sensitivity(fits, data, method, label, aggregate, include_aggregate, allow_partial_aggregate, data_selector, kwargs)
class    SensitivityResult()
class    PreprocessBridge()
class    VariableBinding()
class    SensitivityError()
class    MissingHistoryBufferError()
class    UnresolvedVariableError()
class    IncompatibleMethodError()
function is_time_series_fit(fit)
function is_raw_path_fit(fit)
function required_history_buffer(prepared_steps)
function sensitivity_caveats(method, data, features, target, n_bins, corr_threshold, min_rows, min_rows_per_bin)
function h_statistic(fit, data, pairs, target, bridge, grid_resolution, sample_size, random_state)
class    ImportanceStability()
function importance_over_resamples(resample_results_or_workflow, resamples, method, groups, n_repeats, metric, random_state)
function build_importance_resamples(data, max_splits)
function plot_importance_stability(result, title, height)
function plot_sensitivity(result, plot_type, kwargs)
function importance_bar(result, top_n, title, color_by_category, height)
function curve_line(result, feature, title, height, max_ice_curves)
function heatmap_2d(result, feature, title, height)
function tornado_chart(result, title, height)
function morris_ee_scatter(result, title, height)
```

| Group | Names |
|---|---|
| Entry points | `sensitivity`, `compare_sensitivity`, `h_statistic`, `importance_over_resamples`, `build_importance_resamples` |
| Results | `SensitivityResult` (`scores`, `curves`, `metadata`; methods `top_n`, `filter_variables`, `plot`, `to_frames`, `to_pickle`/`from_pickle`, `confidence_intervals`), `ImportanceStability` |
| Preprocessing | `PreprocessBridge`, `VariableBinding`, `required_history_buffer`, `is_time_series_fit`, `is_raw_path_fit` |
| Caveats | `sensitivity_caveats` |
| Errors | `SensitivityError`, `MissingHistoryBufferError`, `UnresolvedVariableError`, `IncompatibleMethodError` |
| Plots (Plotly) | `plot_sensitivity`, `importance_bar`, `curve_line`, `heatmap_2d`, `tornado_chart`, `morris_ee_scatter`, `plot_importance_stability` |

## Setup used below

A random forest on the bundled `refinery_margins` file predicts `brent_cracking_nw_europe` from five prices. The rows of the ten countries are pooled and split by date, 80 percent train, last 20 percent test. Pooling is a simplification for the demonstration, not a recommended design for this panel.

## Permutation importance

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)
print("train rows:", len(train), "| test rows:", len(test))

res = ps.sensitivity(fit, test, method="pfi", n_repeats=5, random_state=0)
print(type(res).__name__, "| method:", res.method, "| perturb:", res.perturb)
print(res.scores[["feature", "importance", "importance_std", "rank", "importance_category"]].round(4).to_string(index=False))
print("metadata keys:", sorted(res.metadata))
```

```text
train rows: 1536 | test rows: 384
SensitivityResult | method: pfi | perturb: baked
                 feature  importance  importance_std  rank importance_category
   es_sider_cracking_med      0.4776          0.0329     1            critical
urals_cracking_nw_europe      0.3464          0.0332     2            moderate
                     wti      0.0117          0.0022     3            moderate
                   brent      0.0022          0.0008     4               minor
                   dubai     -0.0005          0.0010     5               minor
metadata keys: ['caveats', 'caveats_scanned', 'duration_ms', 'exclude_deterministic', 'excluded_features', 'feature_level', 'metric', 'n_jobs', 'n_observations', 'n_repeats', 'random_state', 'sample_size', 'target']
```

`importance` is the drop in the model's score when that column is shuffled. A value near zero or slightly negative (here `dubai`) means shuffling changed nothing the model noticed. The next section shows why that is not the same as "dubai does not matter".

## Read the caveats

By default `sensitivity()` runs `sensitivity_caveats` and stores the findings in `metadata["caveats"]`.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)

res = ps.sensitivity(fit, test, method="pfi", n_repeats=5, random_state=0)
for c in res.metadata["caveats"]:
    print(c["code"], "|", c["n_pairs"], "pairs")
    print("  ", c["message"])
print("scanned:", res.metadata["caveats_scanned"])
```

```text
correlated_features | 4 pairs
   Highly correlated features: brent~dubai (1.00), brent~wti (0.98), dubai~wti (0.98), es_sider_cracking_med~urals_cracking_nw_europe (0.84). permutation importance is split or understated across correlated features, so individual ranks are unreliable.
scanned: True
```

Brent, Dubai and WTI are almost perfectly correlated, so permutation importance spreads or hides their individual effects. The package says so itself. Do not rank those three against each other from this table.

## PDP, ALE, tornado and H statistic

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)

pdp = fit.sensitivity(test, method="pdp", variables=["brent"], grid_resolution=5)
print("PDP curve for brent:")
print(pdp.curves[["feature", "feature_value", "effect"]].round(3).to_string(index=False))

ale = ps.sensitivity(fit, test, method="ale", variables=["brent"], grid_resolution=4)
print("\nALE curve for brent (n_samples per bin):")
print(ale.curves[["feature_value", "effect", "n_samples"]].round(3).to_string(index=False))

tor = fit.sensitivity(test, method="tornado", shock_pct=0.1)
print("\nTornado, 10 percent shock:")
print(tor.scores[["feature", "importance", "direction", "sign_elasticity"]].round(3).to_string(index=False))

h = ps.h_statistic(fit, test, pairs=[("es_sider_cracking_med", "urals_cracking_nw_europe"), ("brent", "wti")])
print("\nFriedman H:")
print(h.round(3).to_string(index=False))
```

```text
PDP curve for brent:
feature  feature_value  effect
  brent          23.34  -0.043
  brent          49.87  -0.032
  brent          63.30   0.006
  brent          68.04   0.020
  brent          83.65   0.049

ALE curve for brent (n_samples per bin):
 feature_value  effect  n_samples
        27.327  -0.049         20
        35.622  -0.033         10
        40.510  -0.017         20
        42.160  -0.008         20
        46.550   0.036         20
        52.435   0.071         20
        57.125   0.044         20
        59.310   0.015         20
        60.850   0.016         20
        62.815  -0.006         20
        63.650  -0.024         20
        64.321  -0.026         20
        64.906  -0.018         10
        65.510  -0.005         20
        66.945  -0.021         20
        69.285  -0.016         20
        71.800   0.017         20
        73.730   0.032         20
        77.557  -0.006         24
        82.188  -0.026         20

Tornado, 10 percent shock:
                 feature  importance direction  sign_elasticity
   es_sider_cracking_med       0.353         +            1.764
urals_cracking_nw_europe       0.190         +            0.951
                   dubai       0.016         -           -0.081
                     wti       0.013         -           -0.063
                   brent       0.001         -           -0.003

Friedman H:
            feature_1                feature_2  h_squared  h_stat  interaction_variance  n_samples
es_sider_cracking_med urals_cracking_nw_europe      0.028   0.166                 0.035        384
                brent                      wti      0.026   0.162                 0.000        384
```

`h_statistic` returns a plain DataFrame (`h_squared`, `h_stat`, `interaction_variance`), not a `SensitivityResult`. The tornado `direction` and `sign_elasticity` columns give the sign of the response to an upward shock: the model moves up with the two cracking-margin inputs and slightly down with the crude prices.

## Compare models and test importance stability

`compare_sensitivity({label: fit, ...}, data, method=...)` stacks per-model scores and adds an aggregate. `importance_over_resamples(workflow, resamples, ...)` refits the workflow on each resample and reports how steady each importance and rank is.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
rf = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)

cmp = ps.compare_sensitivity({"rf": rf, "linear": lin}, test, method="pfi", n_repeats=3, random_state=0)
print(cmp.scores[["model_id", "feature", "importance", "rank"]].round(3).head(10).to_string(index=False))

stab = ps.importance_over_resamples(rf.workflow, ps.build_importance_resamples(df, max_splits=3), n_repeats=3)
print("\nImportance stability over 3 resamples:")
print(stab.summary.round(3).to_string(index=False))
```

```text
model_id                  feature  importance  rank
      rf    es_sider_cracking_med       0.476     1
      rf urals_cracking_nw_europe       0.329     2
      rf                      wti       0.010     3
      rf                    brent       0.002     4
      rf                    dubai      -0.001     5
  linear                    dubai       0.724     1
  linear    es_sider_cracking_med       0.461     2
  linear                    brent       0.444     3
  linear urals_cracking_nw_europe       0.381     4
  linear                      wti       0.002     5

Importance stability over 3 resamples:
                variable   mean    sd     cv  mean_rank  rank_sd
   es_sider_cracking_med  0.557 0.062  0.112      1.000    0.000
urals_cracking_nw_europe  0.381 0.071  0.186      2.000    0.000
                   dubai -0.000 0.007 16.406      3.667    1.155
                     wti -0.000 0.014 36.971      3.667    0.577
                   brent -0.007 0.015  2.237      4.667    0.577
```

The random forest and the linear model disagree: the forest ranks `es_sider_cracking_med` first, the linear model ranks `dubai` first. With collinear inputs the linear model can load on any of the three crudes, so its ranking among them is arbitrary. The stability table shows the forest's top two ranks held in every resample (`rank_sd` 0) while the tail ranks moved.

## Plots

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)

res = ps.sensitivity(fit, test, method="pfi", n_repeats=3, random_state=0)
fig = ps.plot_sensitivity(res)
print(type(fig).__name__, "with", len(fig.data), "trace(s)")
print(ps.importance_bar(res, top_n=3).layout.title.text)
print("is_time_series_fit:", ps.is_time_series_fit(fit), "| is_raw_path_fit:", ps.is_raw_path_fit(fit))
```

```text
Figure with 1 trace(s)
Feature importance (pfi)
is_time_series_fit: False | is_raw_path_fit: False
```

![Left: permutation importance bars with standard deviations for five oil price predictors. Right: partial dependence and ALE curves of the prediction against brent](../images/ch188_sensitivity_pfi_pdp.png)

*Random forest on the bundled `refinery_margins.csv` (as in this chapter's setup), scored on the last 20 percent of rows. Two inputs carry nearly all the importance; the brent curve is small in scale, in line with its near-zero importance.*

## Optional dependencies

Morris screening needs SALib, which is not installed in the environment this chapter ran in:

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_sensitivity as ps

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)
try:
    ps.sensitivity(fit, test, method="morris", variables=["brent", "wti"])
except ps.SensitivityError as exc:
    print("SensitivityError:", exc)
```

```text
SensitivityError: Morris elementary effects requires SALib. Install via `pip install py-tidymodels2[sensitivity]`.
```

I did not run a Morris analysis, so its output and `morris_ee_scatter` are not shown. The ALE method above ran without PyALE installed, so in this version ALE did not need it; the `[sensitivity]` extra lists SALib and PyALE per the project notes, and I have not checked what PyALE is used for.

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| Ranking collinear inputs by PFI | Read `metadata["caveats"]`; permuting one of three near-copies hides its effect |
| Expecting `h_statistic` to return a `SensitivityResult` | It returns a DataFrame with `feature_1`, `feature_2`, `h_stat` |
| Comparing importances across models as if on one scale | PFI is in score units of each model; compare ranks and direction, and check both models fit well |
| `method="morris"` without SALib | `SensitivityError`; install the `sensitivity` extra |
| Skipping the caveat scan to save time | It is quadratic in the number of features; pass `caveats=False` only for wide inputs, as the docstring says |
| Reading importance as causal | It describes the fitted model on the supplied rows only |

## Dashboard

The dashboard calls this package in two places. `POST /api/whatif/sensitivity` runs `wf_fit.sensitivity(...)` with the `method` the request names; the frontend's `ModelDiagnosticsPanel` component sends `method: 'pfi'` with a feature level (original or derived) for its importance view; `POST /api/whatif/importance-stability` calls `importance_over_resamples` (`react-dashboard/backend/api/routes/whatif.py`, `frontend/src/api/whatif.ts`). On Explain > Relationships the partial-dependence view is computed from the fitted model, with a rug of observed values and caveats from `sensitivity_caveats`:

![Explain, Relationships: partial dependence of brent_cracking_nw_europe on brent](../images/dash/dash_explain_pdp_brent.png)

The capture shows a PDP on `brent` with two caveat notes (38 rows; correlation with `dubai` and `wti`), the same collinearity warning this chapter produced in code. No capture is available for the importance-stability view.

## When to use it

| Pros | Cons |
|---|---|
| One interface across eleven methods and any fitted model | Importance describes the model, not the world |
| Works through recipes by perturbing raw or baked columns | Raw-path perturbation with lag steps needs a history buffer |
| Built-in caveat scan | Collinearity can still mislead; the scan warns but does not fix it |
| Stability across resamples | Refits per resample, so cost scales with model fit time |

## Related chapters

Chapter 134 (sensitivity analysis), Chapters 136 to 142 (effect curves, shocks, Morris, interactions, stability, comparing models, recipes and time series), Chapters 135, 143, 144, 145, 146 and 147 (which method, caveats, backtest fits, survival, story/dashboard/MCP).
