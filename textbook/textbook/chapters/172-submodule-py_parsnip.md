# Chapter 160: py_parsnip

## Learning Objectives

- Explain the spec, fit, predict cycle and why `ModelSpec` is a frozen dataclass
- Enumerate the public surface of `py_parsnip` and its engine registry with `inspect`
- Tell the standard path (mold/forge) from the raw path (`fit_raw`/`predict_raw`) and find out which one an engine uses
- Read the three-DataFrame output (`outputs`, `coefficients`, `stats`) and the broom-style verbs `tidy`, `glance`, `augment`
- Fit one model per group (`fit_nested`) and one model over all groups (`fit_global`)
- Use `multi_predict` and know what it refuses

`py_parsnip` is the model interface: one spec/fit/predict contract over many model types and engines. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_parsnip` is **Layer 2**. It depends on `py_hardhat` (mold and forge) and `py_core` (the freeze helper and the catalog) and on nothing above them. Everything above it, workflows, tuning and workflow sets, calls into it to fit models.

Two design decisions carry the package:

1. **A spec is not a fit.** `linear_reg()`, `rand_forest()`, `arima_reg()` and the other factories return a frozen `ModelSpec` describing *what* to fit. `.set_engine()`, `.set_mode()` and `.set_args()` each return a **new** spec.
2. **Dual path.** Standard tabular engines fit through `mold()` / `forge()`. Time-series engines that need the literal ordered date column implement `fit_raw` / `predict_raw` and bypass them. The engine class signals the path simply by having a `fit_raw` attribute.

## Public API tour

```python
import inspect, py_parsnip as p
from py_parsnip import ModelSpec, ModelFit, NestedModelFit
from py_core import list_models

names = p.__all__
classes = [n for n in names if inspect.isclass(getattr(p, n))]
factories = {m["name"] for m in list_models()}
fac = [n for n in names if n in factories]
verbs = [n for n in names if n not in classes and n not in factories]
print("names in __all__:", len(names))
print("classes:", classes)
print("model factories (names that appear in py_core.list_models()):", len(fac))
print("other functions:", verbs)

for cls in (ModelSpec, ModelFit, NestedModelFit):
    methods = [n for n, o in inspect.getmembers(cls) if not n.startswith("_") and callable(o)]
    print(f"\n{cls.__name__} public methods:\n ", methods)

print("\nModelSpec.fit        ", inspect.signature(ModelSpec.fit))
print("ModelSpec.fit_nested ", inspect.signature(ModelSpec.fit_nested))
print("ModelFit.predict     ", inspect.signature(ModelFit.predict))
print("multi_predict        ", inspect.signature(p.multi_predict))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 93
classes: ['ModelSpec', 'ModelFit', 'NestedModelFit']
model factories (names that appear in py_core.list_models()): 77
other functions: ['tidy', 'multi_predict', 'glance', 'augment', 'rule_fit_penalty_path', 'rule_fit_multi_predict', 'add_conformal_intervals', 'save_result_bundle', 'load_result_bundle', 'proportional_hazards', 'chronos_reg', 'influence_outliers', 'heteroscedasticity_tests']

ModelSpec public methods:
  ['fit', 'fit_global', 'fit_nested', 'set_args', 'set_engine', 'set_inner_n_jobs', 'set_mode']

ModelFit public methods:
  ['augment', 'conformal_predict', 'evaluate', 'explain', 'explain_interactions', 'explain_plot', 'extract_fit_engine', 'extract_outputs', 'glance', 'multi_predict', 'predict', 'save_mlflow', 'sensitivity', 'summary', 'tidy', 'update']

NestedModelFit public methods:
  ['augment', 'conformal_predict', 'evaluate', 'explain', 'extract_outputs', 'glance', 'predict', 'save_mlflow']

ModelSpec.fit         (self, data: pandas.core.frame.DataFrame, formula: Optional[str] = None, original_training_data: Optional[pandas.core.frame.DataFrame] = None, date_col: Optional[str] = None) -&gt; 'ModelFit'
ModelSpec.fit_nested  (self, data: pandas.core.frame.DataFrame, formula: str, group_col: str, original_training_data: Optional[pandas.core.frame.DataFrame] = None, date_col: Optional[str] = None) -&gt; 'NestedModelFit'
ModelFit.predict      (self, new_data: pandas.core.frame.DataFrame, type: str = 'numeric', prediction_data: Optional[pandas.core.frame.DataFrame] = None, **kwargs) -&gt; pandas.core.frame.DataFrame
multi_predict         (fit: 'Any', new_data: 'pd.DataFrame', type: 'str' = 'numeric', **grid: 'Sequence[float]')</div>

The model factories are the bulk of the surface. Their grouping by category comes from the `py_core` catalog ([Chapter 158](170-submodule-py_core.md)):

```python
from collections import defaultdict
from py_core import list_models

by_cat = defaultdict(list)
for m in list_models():
    by_cat[m["category"]].append(m["name"])
for cat, ns in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
    shown = ", ".join(ns[:6]) + (", ..." if len(ns) > 6 else "")
    print(f"{cat:15s}{len(ns):3d}  {shown}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">timeseries      25  arima_reg, dynamic_reg, adam_reg, neural_forecast_reg, prophet_reg, neural_prophet_reg, ...
linear          10  linear_reg, poisson_reg, zero_inflated_reg, hurdle_reg, gen_additive_mod, bayesian_ridge, ...
hybrid           8  arima_boost, prophet_boost, hybrid_model, lm_boost, stl_boost, ets_boost, ...
causal           5  causal_forest, tlearner_reg, slearner_reg, xlearner_reg, rlearner_reg
tree             4  decision_tree, rand_forest, bag_tree, extra_trees
special          4  manual_reg, rule_fit, cubist_rules, pls
svm              3  svm_rbf, svm_linear, svm_poly
instance         3  nearest_neighbor, mars, mlp
classification   3  C5_rules, naive_bayes, logistic_reg
baseline         2  null_model, naive_reg
recursive        2  recursive_reg, window_reg
bayesian         2  poisson_bayes, logistic_bayes
discriminant     2  discrim_linear, discrim_quad
boosting         1  boost_tree
panel            1  panel_reg
survival         1  survival_reg
deprecated       1  sarimax_reg</div>

## The engine registry

`@register_engine("model_type", "engine_name")` wires an engine class into `ENGINE_REGISTRY`. `list_engines()` reports what is registered **now**, which depends on what has been imported. `py_bayes` registers four more engines when imported.

```python
from py_parsnip.engine_registry import list_engines, ENGINE_REGISTRY

df = list_engines()
print("registered (model_type, engine) pairs after `import py_parsnip`:", len(df),
      "| distinct model types:", df["model_type"].nunique())
print(df[df["model_type"].isin(["linear_reg", "boost_tree"])].to_string(index=False))

raw = sorted(k for k, cls in ENGINE_REGISTRY.items() if hasattr(cls, "fit_raw"))
print("\nengines on the raw path (have fit_raw):", len(raw), "of", len(ENGINE_REGISTRY))
print("first few:", raw[:5])

import py_bayes.engines   # registers the PyMC engines
print("\nafter importing py_bayes.engines:", len(list_engines()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">registered (model_type, engine) pairs after `import py_parsnip`: 99 | distinct model types: 76
model_type        engine
linear_reg       sklearn
linear_reg   statsmodels
boost_tree       xgboost
boost_tree      lightgbm
boost_tree      catboost
boost_tree hist_gradient

engines on the raw path (have fit_raw): 48 of 99
first few: [('adam_reg', 'smooth'), ('arfima_reg', 'mle'), ('arima_boost', 'hybrid_arima_catboost'), ('arima_boost', 'hybrid_arima_lightgbm'), ('arima_boost', 'hybrid_arima_xgboost')]

after importing py_bayes.engines: 103</div>

The registry stores classes, so checking `hasattr(cls, "fit_raw")` costs nothing and does not import optional packages. (Instantiating an engine through `get_engine()` can raise `ImportError` when its package, for example `neuralprophet`, is not installed.)


```mermaid
flowchart TD
    S["ModelSpec.fit(data, formula)"] --> E{"engine has fit_raw?"}
    E -- "no: standard path" --> H["mold() / forge() from py_hardhat"]
    H --> EF["engine.fit / engine.predict"]
    E -- "yes: raw path" --> RW["fit_raw / predict_raw on the ordered date index"]
    EF --> O["extract_outputs(): outputs, coefficients, stats"]
    RW --> O
```

## Example 1: spec, fit, predict and the three DataFrames

The data is the refinery margins file shipped in the repository (monthly, ten countries). One country, Germany, is trained on 2006 to 2017 and tested on 2018 to 2021.

```python
import pandas as pd
from py_parsnip import linear_reg

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
ger = df[df["country"] == "Germany"].reset_index(drop=True)
train, test = ger[ger["date"] < "2018-01-01"], ger[ger["date"] >= "2018-01-01"]
formula = ("brent_cracking_nw_europe ~ brent + dubai + wti"
           " + urals_cracking_nw_europe + es_sider_cracking_med")

spec = linear_reg()
print("bare spec:", spec)
try:
    spec.mode = "classification"
except Exception as e:
    print("mutation blocked:", type(e).__name__, "-", e)
spec2 = spec.set_engine("statsmodels")
print("set_engine returns a new object:", spec2 is not spec, "| original engine:", spec.engine, "| new:", spec2.engine)

fit = spec2.fit(train, formula)            # data FIRST, formula SECOND
fit = fit.evaluate(test)                   # adds the test split to the outputs
outputs, coefficients, stats = fit.extract_outputs()
print("\nsplits in outputs:", outputs["split"].value_counts().to_dict())
print("outputs columns:", list(outputs.columns)[:8], "...")
print("\ncoefficients (statsmodels engine):")
print(coefficients[["variable", "coefficient", "std_error", "p_value"]].round(4).to_string(index=False))
print("\nheadline stats:")
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]].round(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">bare spec: ModelSpec(model_type='linear_reg', engine='sklearn', mode='regression', args=mappingproxy({'intercept': True}), date_col=None, inner_n_jobs=None)
mutation blocked: FrozenInstanceError - cannot assign to field 'mode'
set_engine returns a new object: True | original engine: sklearn | new: statsmodels

splits in outputs: {'train': 144, 'test': 48}
outputs columns: ['date', 'actuals', 'fitted', 'forecast', 'residuals', 'split', 'model', 'model_group_name'] ...

coefficients (statsmodels engine):
                variable  coefficient  std_error  p_value
               Intercept      -0.7190     0.2460   0.0041
                   brent      -0.0845     0.0323   0.0098
                   dubai       0.1011     0.0335   0.0030
                     wti      -0.0154     0.0104   0.1393
urals_cracking_nw_europe       0.4488     0.0541   0.0000
   es_sider_cracking_med       0.5089     0.0523   0.0000

headline stats:
split    metric     value
train      rmse  0.633335
train r_squared   0.92864
 test      rmse  0.937127
 test r_squared  0.829682</div>

The argument order is the reverse of `py_hardhat.mold(formula, data)`. Getting it wrong raises a `TypeError` that names the mistake:

```python
try:
    linear_reg().fit(formula, train)
except TypeError as e:
    print(type(e).__name__, "->", str(e)[:170])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">TypeError -&gt; ModelSpec.fit() expected data as a pandas DataFrame (got str). Signature is fit(data, formula=None, ...). Did you pass the formula first? Use spec.fit(data, 'y ~ x') not </div>

### Predictions, intervals and broom-style verbs

`predict` returns a frame with `.pred` (and `.pred_lower` / `.pred_upper` for interval types). `tidy`, `glance` and `augment` map the output frames onto broom column names.

```python
print(fit.predict(test.head(3)).round(3))
print(fit.predict(test.head(3), type="conf_int").round(3))

print("\ntidy():")
print(fit.tidy().round(4).to_string(index=False))
print("\nglance() (first rows):")
print(fit.glance().T.head(6).round(4))
aug = fit.augment(test.head(3))
print("\naugment() adds:", [c for c in aug.columns if c.startswith(".")])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     .pred
144  3.235
145  4.303
146  4.074
     .pred  .pred_lower  .pred_upper
144  3.235        3.023        3.447
145  4.303        4.171        4.436
146  4.074        3.893        4.256

tidy():
                    term  estimate  std_error  statistic  p_value
               Intercept   -0.7190     0.2460    -2.9221   0.0041
                   brent   -0.0845     0.0323    -2.6183   0.0098
                   dubai    0.1011     0.0335     3.0191   0.0030
                     wti   -0.0154     0.0104    -1.4870   0.1393
urals_cracking_nw_europe    0.4488     0.0541     8.2886   0.0000
   es_sider_cracking_med    0.5089     0.0523     9.7281   0.0000

glance() (first rows):
                      0
r.squared        0.9286
adj.r.squared    0.9261
sigma            0.6470
statistic      359.1689
p.value          0.0000
df               5.0000

augment() adds: ['.pred', '.pred_lower', '.pred_upper', '.resid']</div>

## Example 2: one model per group, or one model for all

`fit_nested` fits one model per group and returns a `NestedModelFit`; `fit_global` fits a single model (with the group as a predictor) and returns a `ModelFit`. The target is `refinery_kbd` (crude throughput), which differs by country. The group identity sits in the group column of every output frame.

```python
all_train, all_test = df[df["date"] < "2018-01-01"], df[df["date"] >= "2018-01-01"]
nested = linear_reg().set_engine("sklearn").fit_nested(
    all_train, "refinery_kbd ~ brent + urals_cracking_nw_europe", group_col="country").evaluate(all_test)
print(type(nested).__name__, "with", len(nested.group_fits), "group fits")
_, _, nstats = nested.extract_outputs()
t = nstats[(nstats["metric"] == "rmse") & (nstats["split"] == "test")][["country", "value"]]
print(t.round(1).to_string(index=False))

glob = linear_reg().set_engine("sklearn").fit_global(
    all_train, "refinery_kbd ~ brent + urals_cracking_nw_europe", group_col="country").evaluate(all_test)
gstats = glob.extract_outputs()[2]
print("\nglobal model:", type(glob).__name__)
print(gstats[gstats["metric"] == "rmse"][["split", "value"]].round(1).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NestedModelFit with 10 group fits
           country       value
           Algeria  147.185209
           Denmark   14.263428
           Germany  235.266562
             Italy  226.431604
       Netherlands  105.322362
            Norway   45.045838
           Romania   37.795948
Russian Federation  506.532699
            Turkey  211.751631
    United Kingdom  272.896711

global model: ModelFit
split       value
train  206.171252
 test  264.512583</div>

RMSE is in the units of each series, so the per-country values are not comparable with one another (Russian throughput is on a much larger scale than Denmark's); compare a per-country model with the global model on the same country's rows, not across countries.

## Example 3: the raw path for a time-series model

`exp_smoothing` is a raw-path engine. The formula names the outcome and the date column, and the engine uses the ordered date index.

```python
import pandas as pd
from py_parsnip import exp_smoothing
from py_parsnip.engine_registry import ENGINE_REGISTRY

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
ap_train, ap_test = ap.iloc[:132], ap.iloc[132:]

spec = exp_smoothing(seasonal_period=12, trend="additive", season="multiplicative")
print("raw path engine:", hasattr(ENGINE_REGISTRY[("exp_smoothing", spec.engine)], "fit_raw"),
      "| linear_reg/sklearn raw path:", hasattr(ENGINE_REGISTRY[("linear_reg", "sklearn")], "fit_raw"))

ets = spec.fit(ap_train, "passengers ~ date").evaluate(ap_test)
print(ets.predict(ap_test.head(3), type="conf_int").round(1))
print(ets.extract_outputs()[2].query("metric == 'rmse'")[["split", "value"]].round(2).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw path engine: True | linear_reg/sklearn raw path: False
            .pred  .pred_lower  .pred_upper
date                                       
1960-01-01  471.8        436.5        508.3
1960-02-01  494.5        456.9        532.4
1960-03-01  525.5        489.5        560.7
split      value
train  17.553826
 test  24.090989</div>

![Airline passengers: training series, the 12 held-out months, the exp_smoothing forecast and its interval band](../images/ch172_exp_smoothing_interval.png)

*Monthly airline passengers (airpassengers.csv, 1949 to 1960), last 12 months held out. The band is .pred_lower to .pred_upper from predict(type="conf_int") on the raw-path fit; it comes from simulation, so the bounds move by a few units from run to run.*

## multi_predict: several sub-models from one fit

`multi_predict(fit, new_data, **grid)` predicts several settings of one fit in a long frame, with the parameter column first. Supported: `nearest_neighbor`/sklearn `neighbors=[...]`, `boost_tree` xgboost and lightgbm `trees=[...]`, and sklearn `linear_reg` `penalty=[...]` on a penalised fit. Anything else raises `NotImplementedError`. (Chapter 27 covers it in depth.)

```python
from py_parsnip import nearest_neighbor

knn = nearest_neighbor(neighbors=5).set_engine("sklearn").set_mode("regression").fit(train, formula)
print(knn.multi_predict(test.head(2), neighbors=[3, 5, 9]).round(3).to_string())

plain = linear_reg().fit(train, "refinery_kbd ~ brent + wti")
try:
    plain.multi_predict(test.head(2), penalty=[0.1, 1.0])
except NotImplementedError as e:
    print("\nrefused:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     neighbors  .pred
144          3  4.533
145          3  3.810
144          5  5.136
145          5  3.448
144          9  5.186
145          9  4.548

refused: multi_predict penalty= needs a penalised linear_reg fit (Ridge/Lasso/ElasticNet); this fit is unpenalised.</div>

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `spec.fit(formula, data)` | `spec.fit(data, formula)`; the `TypeError` shown above names the mistake |
| `spec.mode = "..."` or `spec.args[k] = v` | `spec.set_mode(...)`, `spec.set_args(...)`; they return new specs |
| `y ~ .` on a file with only a date and the outcome, with an sklearn-style engine such as `svm_rbf` | `ValueError`: zero predictors, add predictors or use a time-series model or `step_lag`. Statsmodels `linear_reg` fits intercept-only |
| `sarimax_reg()` | Deprecated: it warns and points to `arima_reg()` |
| Expecting `list_engines()` to be a static catalogue | It reflects what has been imported; use `py_core.list_models()` for a fixed list |
| `multi_predict(penalty=...)` on an unpenalised fit | `NotImplementedError`; fit a Ridge, Lasso or ElasticNet first |

The intercept-only case, run on the airline file where the only non-outcome column is the date:

```python
from py_parsnip import svm_rbf
try:
    svm_rbf().set_mode("regression").fit(ap, "passengers ~ .")
except ValueError as e:
    print("svm_rbf:", str(e)[:150], "...")
print("statsmodels linear_reg intercept-only:",
      linear_reg().set_engine("statsmodels").fit(ap, "passengers ~ .").extract_outputs()[1][["variable", "coefficient"]].values.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">svm_rbf: svm_rbf requires at least one predictor column, but the formula resolved to zero predictors (only an Intercept term, e.g. 'y ~ 1'). SVM engines do not ...
statsmodels linear_reg intercept-only: [['Intercept', 298.27777777777766]]</div>

## Dashboard

The Build & Execute page's model picker is fed by `GET /api/models/` (`react-dashboard/backend/api/routes/models.py`), which combines `py_core.list_models()` with hand-written parameter definitions; the front end mirrors them in `frontend/src/data/modelDefinitions.ts`. When a run starts, `services/workflow_executor.py` resolves each model type through `MODEL_FACTORIES` (built from the catalog's `factory` paths), applies the parameters with `set_args`, and applies engine-only parameters through an `ENGINE_EXTRA_ARGS` table. Model Details then renders the three DataFrames: `outputs` become the Forecast vs Actuals plot, `coefficients` the coefficient table and plot, `stats` the metric tiles.

Build overview with the model summary and the "Start Workflow" bar:

![Build & Execute overview on refinery_margins: dataset, recipe, model, split and cross-validation summary and the Start Workflow bar.](../images/dash/dash_build_overview.png)

Model Details, Forecast vs Actuals, drawn from the `outputs` frame (a global run over ten countries, so it is a different model from Example 1):

![Model Details, Forecast vs Actuals with performance metric tiles, residual diagnostics and the train/test split line.](../images/dash/dash_details_forecast_vs_actuals.png)

Model Details, Coefficients, drawn from the `coefficients` frame:

![Model Details, Coefficients: coefficient plot with 95% confidence intervals for linear_reg.](../images/dash/dash_details_coefficients.png)

## When to use it, pros and cons

Use `py_parsnip` directly when you want a single model and its three output frames without a recipe or resampling. Move to a `Workflow` ([Chapter 163](175-submodule-py_workflows.md)) once preprocessing or tuning enters.

| Pros | Cons |
|---|---|
| One interface across many engines; switching engines is one call | Engine behaviour still differs (defaults, categorical handling, optional packages) |
| Frozen, picklable specs | `list_engines()` depends on import state |
| Uniform `outputs` / `coefficients` / `stats` for every engine | The three frames are wide; know which columns you need |
| Raw and standard paths behind one `fit` | Raw-path models are not explainable with SHAP `explain_plot` (use sensitivity methods) |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 159: py_hardhat](171-submodule-py_hardhat.md), the mold/forge layer beneath
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), which adds a preprocessor
- [Chapter 27: Predicting sub-models with multi_predict](83-predicting-sub-models-with-multi-predict.md)
