# Chapter 167: py_interpret

## Learning Objectives

- Place `py_interpret` in the stack and say which models it can and cannot explain
- Enumerate the public surface of `py_interpret` with `inspect`, grouped by role
- Compute SHAP values with `fit.explain()`, check the additivity identity, and read the long SHAP frame
- Draw the five SHAP plots and summarise a SHAP frame with `shap_fact_sheet`
- Read a tree model as rules with `extract_rules`, `active_predictors` and `num_trees`
- Get partial effects for a GAM or any other fit with `partial_effects`
- Predict when SHAP will refuse (raw-path time-series engines, interactions on non-tree models)

`py_interpret` explains fitted models: SHAP attributions, GAM partial effects and tree rules. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_interpret` is an advanced package above the model layers. It reads a fitted `ModelFit` or `WorkflowFit` and never refits it. Most users meet it through methods on the fit rather than imports: `ModelFit.explain(data)` returns a SHAP frame and `ModelFit.explain_plot(data, plot_type=...)` draws one. `ShapEngine`, the plot functions and the rule readers are what those methods call.

SHAP method choice is automatic: `TreeExplainer` for tree models, `LinearExplainer` for linear ones, `KernelExplainer` as the model-agnostic fallback. SHAP needs the optional `shap` package.

## Public API tour

```python
import inspect, py_interpret as p

names = p.__all__
print("names in __all__:", len(names))
for n in names:
    obj = getattr(p, n)
    kind = "class" if inspect.isclass(obj) else "function"
    first = (inspect.getdoc(obj) or "").splitlines()[0][:78]
    print(f"{kind:8} {n:24} {first}")
print()
print("ShapEngine methods:", [m for m in dir(p.ShapEngine) if not m.startswith("_")])
print("temporal_plot signature:", inspect.signature(p.temporal_plot))
print("partial_effects signature:", inspect.signature(p.partial_effects))
```

```text
names in __all__: 18
class    ShapEngine               Core SHAP computation engine.
function explain_hybrid           Compute genuine per-component attribution for a hybrid TS model.
function is_hybrid_fit            Check if a fit is from a hybrid engine with decomposable components.
function summary_plot             Create SHAP summary plot showing global feature importance.
function waterfall_plot           Create waterfall plot showing how features contribute to a single prediction.
function force_plot               Create interactive force plot for a single prediction.
function dependence_plot          Create SHAP dependence plot for a single feature.
function temporal_plot            Create interactive Plotly temporal plot showing how SHAP values evolve over ti
function partial_effects          Extract partial / smooth effects for each feature in a fitted model.
function shap_fact_sheet          Summarise a long-format SHAP frame.
function _check_ale_bin_sizes     Emit a UserWarning when an ALE grid would produce bins that are too sparse.
function extract_rules            Extract one readable rule per terminal node of a fitted tree model.
function active_predictors        Predictors actually used in at least one split.
function num_trees                Number of trees (ensemble members) in a supported tree fit.
function rect_split_to_expr       Write one rectangular split as an expression string.
function combine_rule_elements    AND rule element strings into one path expression.
function rule_expression          Format ``(name, op, value)`` conditions as the text ``extract_rules`` prints.
function num_ensemble_members     Uniform ensemble-size accessor (``lorax::num_ensemble_members`` analogue).

ShapEngine methods: ['explain', 'explain_interactions']
temporal_plot signature: (shap_df: pandas.core.frame.DataFrame, features: Union[str, list, NoneType] = None, aggregation: Literal['mean', 'sum', 'abs_mean'] = 'mean', show: bool = True, figsize: tuple = (12, 6), plot_type: Literal['line', 'area', 'bar'] = 'line', height: int = 500, **kwargs) -> 'go.Figure'
partial_effects signature: (fit, feature: 'Optional[Union[str, List[str]]]' = None, grid_resolution: 'int' = 50, *, engine: 'str' = 'native') -> 'pd.DataFrame'
```

By role:

| Role | Names |
|---|---|
| Compute SHAP | `ShapEngine` (`explain`, `explain_interactions`), `explain_hybrid`, `is_hybrid_fit` |
| Plot SHAP | `summary_plot`, `waterfall_plot`, `force_plot`, `dependence_plot`, `temporal_plot` |
| Summarise | `shap_fact_sheet` |
| Partial effects | `partial_effects` |
| Tree rules | `extract_rules`, `active_predictors`, `num_trees`, `num_ensemble_members`, `rule_expression`, `rect_split_to_expr`, `combine_rule_elements` |
| Internal (exported, underscore) | `_check_ale_bin_sizes`, the ALE sparse-bin warning |


```mermaid
flowchart TD
    Q{"What do you have?"} --> T["tree or other standard-path fit"]
    Q --> H["hybrid time-series fit"]
    Q --> RP["raw-path time-series fit, e.g. arima_reg"]
    T --> E["explain() / explain_plot(): SHAP"]
    T --> RU["extract_rules(): readable terminal-node rules"]
    T --> PE["partial_effects(): GAM smooth or PDP curve"]
    H --> EH["explain_hybrid(): per-component attribution"]
    RP --> NI["explain_plot raises NotImplementedError"]
    NI --> SE["use fit.sensitivity(method='pfi' or 'pdp')"]
```

## Example 1: SHAP values, the additivity identity and the plots

The data are **synthetic** (seeded): `load` depends linearly on `temp`, non-linearly on `wind`, and not at all on `noise`. A random forest is fit, then `fit.explain(data)` returns one row per observation and feature. For a tree explainer, `base_value + sum of shap_value` over a row's features equals that row's `prediction`; the block checks that on every row.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import rand_forest
from py_interpret import (shap_fact_sheet, summary_plot, waterfall_plot, dependence_plot,
                          temporal_plot, force_plot)

rng = np.random.default_rng(179)
n = 300
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                   "temp": rng.normal(size=n), "wind": rng.normal(size=n), "noise": rng.normal(size=n)})
df["load"] = 3 * df["temp"] + 2 * np.sin(2 * df["wind"]) + rng.normal(0, 0.5, n)

fit = rand_forest(trees=50, min_n=5).set_engine("sklearn").set_mode("regression").fit(
    df, "load ~ temp + wind + noise")
sh = fit.explain(df.head(100))
print("columns:", sh.columns.tolist())
print("rows:", len(sh), "= 100 observations x 3 features")

per_obs = sh.groupby("observation_id").agg(base=("base_value", "first"), total=("shap_value", "sum"),
                                           pred=("prediction", "first"))
gap = (per_obs["base"] + per_obs["total"] - per_obs["pred"]).abs().max()
print("max |base + sum(shap) - prediction| over 100 rows:", f"{gap:.2e}")

fs = shap_fact_sheet(sh, top_n=3)
print("fact sheet keys:", list(fs))
for row in fs["features"]:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

figs = {"summary_plot": summary_plot(sh, plot_type="bar"),
        "waterfall_plot": waterfall_plot(sh, observation_id=0),
        "dependence_plot": dependence_plot(sh, feature="wind", interaction_feature=None),
        "temporal_plot": temporal_plot(sh, features=["temp", "wind"], show=False)}
for name, fig in figs.items():
    print(f"{name:16} -> {type(fig).__module__.split('.')[0]}.{type(fig).__name__}")
print("force_plot (default)  ->", type(force_plot(sh, observation_id=0)).__name__)
```

```text
columns: ['observation_id', 'variable', 'shap_value', 'abs_shap', 'feature_value', 'base_value', 'prediction', 'model', 'model_group_name', 'date']
rows: 300 = 100 observations x 3 features
max |base + sum(shap) - prediction| over 100 rows: 1.11e-14
fact sheet keys: ['n_observations', 'n_features', 'base_value', 'features', 'additivity']
{'rank': 1, 'feature': 'temp', 'mean_abs_shap': 1.832, 'share_of_total': 0.605, 'direction': 'positive'}
{'rank': 2, 'feature': 'wind', 'mean_abs_shap': 0.977, 'share_of_total': 0.322, 'direction': 'positive'}
{'rank': 3, 'feature': 'noise', 'mean_abs_shap': 0.222, 'share_of_total': 0.073, 'direction': 'mixed'}
summary_plot     -> matplotlib.Figure
waterfall_plot   -> matplotlib.Figure
dependence_plot  -> matplotlib.Figure
temporal_plot    -> plotly.Figure
force_plot (default)  -> AdditiveForceVisualizer
```

`summary_plot`, `waterfall_plot` and `dependence_plot` return a matplotlib figure; `force_plot` returns a `shap` `AdditiveForceVisualizer` (the signature allows a string) unless you pass `matplotlib=True`; `temporal_plot` returns a Plotly figure and needs the `date` column that `explain` adds when the data have one. `show=False` is the default for the matplotlib plots. The fact sheet ranks features by mean absolute SHAP and gives each a share of the total, which is the number to quote: here `temp` carries 60% of the total, `wind` 32% and `noise` 7%, which matches how the data were generated.

## Example 2: rules instead of values

A shallow tree is its own explanation. `extract_rules` returns one row per terminal node with the path as an expression, the node's prediction (`value`), `n` and `support`. `active_predictors` lists the predictors used in at least one split, and `num_trees` counts ensemble members.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import decision_tree, rand_forest
from py_interpret import extract_rules, active_predictors, num_trees, num_ensemble_members, rule_expression

rng = np.random.default_rng(179)
n = 300
df = pd.DataFrame({"temp": rng.normal(size=n), "wind": rng.normal(size=n), "noise": rng.normal(size=n)})
df["load"] = 3 * df["temp"] + 2 * np.sin(2 * df["wind"]) + rng.normal(0, 0.5, n)

dt = decision_tree(tree_depth=2, min_n=20).set_engine("sklearn").set_mode("regression").fit(
    df, "load ~ temp + wind + noise")
rf = rand_forest(trees=25, min_n=5).set_engine("sklearn").set_mode("regression").fit(
    df, "load ~ temp + wind + noise")

rules = extract_rules(dt)
rules["rule"] = rules["rule"].str.replace(r"(\d+\.\d{3})\d+", r"\1", regex=True)
print(rules.round(3).to_string(index=False))
print("active predictors, tree:", active_predictors(dt))
print("active predictors, forest:", active_predictors(rf))
print("num_trees:", num_trees(dt), num_trees(rf), "| num_ensemble_members:", num_ensemble_members(rf))
print(rule_expression([("temp", "<=", 0.5), ("wind", ">", -1.0)]))
```

```text
 tree  rule_id                           rule  value   n  support
    0        2                 temp <= -0.878 -4.264  66    0.220
    0        3 temp > -0.878 & temp <= -0.035 -0.745  83    0.277
    0        5  temp > -0.035 & temp <= 0.989  1.436 105    0.350
    0        6                   temp > 0.989  4.803  46    0.153
active predictors, tree: ['temp']
active predictors, forest: ['noise', 'temp', 'wind']
num_trees: 1 25 | num_ensemble_members: 25
temp <= 0.5 & wind > -1.0
```

A depth-2 tree splits on `temp` only here, and the four leaf values (about -4.3, -0.7, 1.4 and 4.8) bracket the linear effect. The forest uses all three predictors somewhere across its 25 trees, including `noise`; presence in a split is not importance, which is why `active_predictors` is a pruning aid and `shap_fact_sheet` is the ranking.

## Example 3: partial effects, GAM versus PDP

`partial_effects` returns a long frame (`feature`, `x_grid`, `y_effect`, `method`). For a `gen_additive_mod` with the `pygam` engine the curve is the fitted smooth term itself; for any other fit it is sklearn partial dependence on a 5th to 95th percentile grid. `engine="sensitivity"` routes to the `py_sensitivity` PDP instead.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import gen_additive_mod, rand_forest
from py_interpret import partial_effects

rng = np.random.default_rng(179)
n = 300
df = pd.DataFrame({"temp": rng.normal(size=n), "wind": rng.normal(size=n), "noise": rng.normal(size=n)})
df["load"] = 3 * df["temp"] + 2 * np.sin(2 * df["wind"]) + rng.normal(0, 0.5, n)

gam = gen_additive_mod().set_engine("pygam").set_mode("regression").fit(df, "load ~ temp + wind + noise")
rf = rand_forest(trees=50, min_n=5).set_engine("sklearn").set_mode("regression").fit(
    df, "load ~ temp + wind + noise")

g = partial_effects(gam, feature="wind", grid_resolution=5)
r = partial_effects(rf, feature="wind", grid_resolution=5)
print(g.round(3).to_string(index=False))
print(r.round(3).to_string(index=False))
all_feats = partial_effects(gam, grid_resolution=4)
print("all features:", all_feats["feature"].unique().tolist(), "| rows:", len(all_feats))
missing = partial_effects(gam, feature="not_a_column")
print("unknown feature name ->", missing.shape, list(missing.columns))
```

```text
feature  x_grid  y_effect     method
   wind  -2.745     2.411 gam_smooth
   wind  -1.190    -1.986 gam_smooth
   wind   0.365     0.497 gam_smooth
   wind   1.920    -1.371 gam_smooth
   wind   3.475    -1.297 gam_smooth
feature  x_grid  y_effect method
   wind  -1.546    -0.122    pdp
   wind  -0.696    -1.407    pdp
   wind   0.153     0.496    pdp
   wind   1.002     1.527    pdp
   wind   1.852    -0.312    pdp
all features: ['temp', 'wind', 'noise'] | rows: 12
unknown feature name -> (0, 4) ['feature', 'x_grid', 'y_effect', 'method']
```

`wind` was generated as `2 * sin(2 * wind)`, so a good curve oscillates with amplitude near 2. The GAM smooth ranges from -1.99 to 2.41 over its 5 grid points and the forest PDP from -1.41 to 1.53; the two grids differ (the GAM one spans the feature's range, the PDP one its 5th to 95th percentile), so compare shapes, not points. The last two lines show the all-feature form and a silent failure: an unknown feature name does not raise, it returns an empty frame.

![Partial effect of wind from a GAM smooth and a random-forest partial-dependence curve against the true sine effect](../images/ch179_partial_effects.png)

*Synthetic data, seed 179: load = 3 temp + 2 sin(2 wind) + noise, 300 rows. Both curves come from partial_effects(feature="wind", grid_resolution=50) and are centred on their means; the dotted line is the true effect. The rug marks the observed wind values.*

## Example 4: what SHAP refuses

Interactions need a tree explainer, and the raw-path time-series engines cannot be explained because `forge()` cannot rebuild their inputs. Both refusals are errors you can catch.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import rand_forest, linear_reg, arima_reg
from py_interpret import ShapEngine

rng = np.random.default_rng(179)
n = 200
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="MS"),
                   "temp": rng.normal(size=n), "wind": rng.normal(size=n)})
df["load"] = 3 * df["temp"] + rng.normal(0, 0.5, n)

rf = rand_forest(trees=30, min_n=5).set_engine("sklearn").set_mode("regression").fit(df, "load ~ temp + wind")
lin = linear_reg().set_engine("sklearn").fit(df, "load ~ temp + wind")

inter = ShapEngine.explain_interactions(rf, df.head(40))
print("tree interactions:", inter.shape, "(observations, features, features)")
for label, call in [("linear interactions", lambda: ShapEngine.explain_interactions(lin, df.head(40))),
                    ("arima explain_plot", lambda: arima_reg(non_seasonal_ar=1, non_seasonal_differences=0,
                        non_seasonal_ma=0).set_engine("statsmodels").fit(df[["date", "load"]], "load ~ date")
                        .explain_plot(df[["date", "load"]].head(20)))]:
    try:
        call()
        print(label, "-> no error")
    except Exception as err:
        print(label, "->", type(err).__name__, ":", str(err)[:100])
```

```text
tree interactions: (40, 2, 2) (observations, features, features)
linear interactions -> NotImplementedError : Interaction values only supported for tree-based models. Model type 'linear_reg' is not supported. S
arima explain_plot -> NotImplementedError : SHAP explanation is not supported for raw-path time-series engines (model_type='arima_reg'). The for
```

For time-series fits use `fit.sensitivity(method="pfi")` or `"pdp"` (see [Chapter 135](112-sensitivity-which-method.md)) and, for GAMs, `partial_effects`.

## Gotchas (verified here)

- **`temporal_plot` needs a `date` column in the SHAP frame**, which appears only when the data passed to `explain` had one (Example 1). Without it the function raises `ValueError`.
- **Matplotlib plots default to `show=False`**, so they return a figure and display nothing; pass `show=True` interactively.
- **`explain_interactions` is tree-only** and raises `NotImplementedError` on a linear fit (Example 4).
- **Raw-path time-series engines cannot be SHAP-explained**; use sensitivity or `partial_effects`.
- **Presence in a split is not importance.** Rank with `shap_fact_sheet`, not `active_predictors`.
- **`partial_effects` with an unknown feature name returns an empty frame** (0 rows, the four columns), not an error (Example 3). Check `len(result)`.
- **`partial_effects` names are the baked columns** when the fit came from a recipe workflow, so the grid is on the preprocessed scale.

## Dashboard

SHAP lives on the **Explain** tab (`/dashboard/explain`, files under `react-dashboard/frontend/src/features/explain/`). The backend routes in `api/routes/interpret.py` are `/shap/status`, `/shap/compute`, `/shap/summary`, `/shap/observations`, `/shap/force`, `/shap/waterfall`, `/shap/interactions`, `/shap/temporal` and `/shap/dependence`. The tab asks `status` first and never computes silently: a model with no SHAP rows gets a "Compute SHAP for this model" action, which explains the run's saved fit on its own 100-row sample. Partial dependence and the other relationship views are on the same tab under Relationships.

![Explain tab, SHAP summary: mean absolute SHAP per feature for the refinery_margins global run](../images/dash/dash_explain_shap_summary.png)

![Explain tab, SHAP temporal view: SHAP values over time stacked by feature](../images/dash/dash_explain_shap_temporal.png)

![Explain tab, Relationships: partial-dependence curve for brent with a rug of observed values and caveat notes](../images/dash/dash_explain_pdp_brent.png)

No capture is available for the waterfall, force, dependence or interaction views.

## When to use it, pros and cons

Use SHAP when you need per-row attributions that add up to the prediction, and rules when a shallow tree is accurate enough to be its own explanation. Use `partial_effects` for the shape of one feature's effect.

| Pros | Cons |
|---|---|
| Exact, fast attributions for tree and linear models | Needs the optional `shap` package |
| Additivity is checkable (Example 1) | Kernel fallback is slow on large data |
| GAM curves are read from the model, not approximated | Raw-path time-series engines are refused |
| Rules are readable without any plot | A forest has many rules; `active_predictors` is not importance |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 62: Partial effects and signed SHAP](130-partial-effects-and-signed-shap.md)
- [Chapter 59: Feature importance four ways](144-feature-importance-four-ways.md)
- [Chapter 60: Reading the shape of a relationship](145-reading-the-shape-of-a-relationship.md)
- [Chapter 65: The dashboard Explain tab](148-dashboard-explain-tab.md)
- [Chapter 169: py_story](181-submodule-py_story.md), plain-language narratives built on these tools
