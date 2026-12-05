# Chapter 172: py_stacks

## Learning Objectives

- Place `py_stacks` in the stack and say what separates a `BlendedStack` from a `SimpleEnsemble`
- Enumerate the public surface with `inspect`
- Build a stack from out-of-fold predictions, read its weights and predict
- Score a stack against its members on held-out rows
- Add a conformal interval with `predict(type="pred_int")` and check its coverage
- Build a `SimpleEnsemble` (mean, median, custom weights) and know why it needs no out-of-fold step

`py_stacks` combines models: either a learned weighted blend (stacking) or a fixed average. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_stacks` is an advanced package above the workflow and tuning layers. A **stack** fits a small regression (the meta-learner) whose inputs are several models' predictions and whose target is the real outcome, so the data choose the weights. A **simple ensemble** skips the learning: it averages (or takes the median of) the members' predictions with weights you give.

The one rule that matters: the predictions a stack learns from must be **out-of-fold**, made by copies of each model that never saw those rows. In-sample predictions would hand most of the weight to whichever model memorised the training set.

## Public API tour

```python
import inspect, py_stacks as s

print("names in __all__:", s.__all__)
for cls in (s.Stacks, s.BlendedStack, s.SimpleEnsemble, s.NestedEnsemble):
    print(f"\n{cls.__name__}")
    print("  public:", [m for m in dir(cls) if not m.startswith("_")])
print("\nstacks()                :", inspect.signature(s.stacks))
print("Stacks.add_candidates   :", inspect.signature(s.Stacks.add_candidates))
print("Stacks.blend_predictions:", inspect.signature(s.Stacks.blend_predictions))
print("BlendedStack.predict    :", inspect.signature(s.BlendedStack.predict))
```

```text
names in __all__: ['stacks', 'Stacks', 'BlendedStack', 'SimpleEnsemble', 'NestedEnsemble']

Stacks
  public: ['add_candidates', 'blend_fit', 'blend_predictions', 'fit_members', 'meta_learner', 'train_data']

BlendedStack
  public: ['best_params', 'calibrate', 'compare_to_candidates', 'fit_members', 'forecast', 'get_calibration_residuals', 'get_metrics', 'get_model_weights', 'members_fitted', 'meta_columns', 'needs_fit_members', 'predict', 'refit', 'tuning_results']

SimpleEnsemble
  public: ['calibrate', 'fit', 'forecast', 'get_calibration_residuals', 'get_model_weights', 'predict', 'refit', 'scale_loadings', 'type', 'weights']

NestedEnsemble
  public: ['accuracy', 'average', 'calibrate', 'forecast', 'get_calibration_residuals', 'get_model_weights', 'group_names', 'group_weights', 'loadings', 'metric', 'model_id_sel', 'outcome', 'predict', 'refit', 'scale_loadings', 'select_models', 'test_data', 'type']

stacks()                : () -> 'Stacks'
Stacks.add_candidates   : (self, results, name: Optional[str] = None, fitted_models: Optional[Dict[str, Any]] = None, model_defs: Optional[Dict[str, Any]] = None, train: Optional[pandas.core.frame.DataFrame] = None) -> 'Stacks'
Stacks.blend_predictions: (self, penalty: float = 0.01, mixture: float = 1.0, non_negative: bool = True, metric: Optional[Any] = None, meta_learner: Optional[Any] = None, grid: Union[pandas.core.frame.DataFrame, Dict[str, List[Any]], NoneType] = None, resamples: Union[str, List[Tuple[Any, Any]]] = 'blocked', v: int = 5, seed: int = 42) -> 'BlendedStack'
BlendedStack.predict    : (self, new_data: pandas.core.frame.DataFrame, type: str = 'numeric', alpha: float = 0.05) -> pandas.core.frame.DataFrame
```

| Role | Names |
|---|---|
| Collect candidates | `stacks()`, `Stacks.add_candidates` |
| Fit the blend | `Stacks.blend_predictions` (elastic-net meta-learner, non-negative by default), `BlendedStack.fit_members`, `refit` |
| Use it | `BlendedStack.predict`, `forecast`, `get_model_weights`, `get_metrics`, `compare_to_candidates`, `calibrate`, `get_calibration_residuals` |
| Fixed averages | `SimpleEnsemble` (`type="mean"` or `"median"`, `weights=`, `calibrate`, `forecast`, `refit`) |
| Per group | `NestedEnsemble` (an ensemble of several `NestedWorkflowFit` members, `select_models`, `group_weights`) |

## Example 1: a stack from out-of-fold predictions

The data are **synthetic** (seeded): `y` is linear in `x1` and a sine in `x2`, so a linear model gets one part and a forest the other. Each member runs through `fit_resamples(..., control={"save_pred": True})` on the same 5 folds of the training rows; `collect_predictions()` returns the out-of-fold `.pred` with the outcome and the parent row. `add_candidates` takes one frame per member (`.pred`, `actual`, `.fold`) and the member's fit on all training rows, and `blend_predictions()` learns the weights.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_rsample import vfold_cv
from py_workflows import workflow
from py_tune import fit_resamples
from py_stacks import stacks

rng = np.random.default_rng(184)
n = 240
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
df["y"] = 2 * df["x1"] + 2 * np.sin(3 * df["x2"]) + rng.normal(0, 0.7, n)
train, test = df.iloc[:180], df.iloc[180:]
formula = "y ~ x1 + x2 + x3"
specs = {"linear": linear_reg().set_engine("sklearn"),
         "forest": rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")}

fits = {k: workflow().add_formula(formula).add_model(s).fit(train) for k, s in specs.items()}
folds = vfold_cv(train, v=5, seed=184)
oof = {k: fit_resamples(workflow().add_formula(formula).add_model(s), resamples=folds,
                        control={"save_pred": True}).collect_predictions() for k, s in specs.items()}
print("oof columns:", list(oof["linear"].columns), "| rows:", len(oof["linear"]), "= training rows")

st = stacks()
for k, d in oof.items():
    cand = pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["y"].to_numpy(), ".fold": d[".resample"].to_numpy()})
    st = st.add_candidates(cand, name=k, fitted_models={k: fits[k]})
blend = st.blend_predictions()
print(type(blend).__name__, blend.feature_names)
print(blend.get_model_weights().round(3).to_string(index=False))

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
rows = {k: rmse(test["y"], f.predict(test)[".pred"]) for k, f in fits.items()}
rows["stack"] = rmse(test["y"], blend.predict(test)[".pred"])
print("held-out RMSE:", {k: round(v, 3) for k, v in rows.items()})
```

```text
oof columns: ['.pred', '.resample', '.config', 'y', '.row'] | rows: 180 = training rows
BlendedStack ['linear', 'forest']
      model  weight  contribution_pct
     forest   1.302            99.843
     linear   0.002             0.157
(Intercept)  -0.014               NaN
held-out RMSE: {'linear': 1.569, 'forest': 1.127, 'stack': 1.001}
```

The data chose almost all forest: weight 1.302 on the forest, 0.002 on the linear model, intercept -0.014. A weight above 1 means the stack scales the forest's predictions up, which is plausible because forest predictions are pulled toward the mean, though I did not test that explanation. On the 60 held-out rows the RMSEs are linear 1.569, forest 1.127 and stack 1.001, so the stack beat its best member here by about 0.13. One split of 60 rows is a small sample; do not read that gap as a general result.

## Example 2: an interval from the stack

`predict(type="pred_int")` adds `.pred_lower` and `.pred_upper`: a constant half-width from conformal residuals. With no `calibrate()` call it uses meta-learner residuals cross-fitted on contiguous blocks of the out-of-fold rows. Calling `calibrate(holdout)` switches to split conformal on a hold-out window you supply. The block checks the coverage on the test rows.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_rsample import vfold_cv
from py_workflows import workflow
from py_tune import fit_resamples
from py_stacks import stacks

rng = np.random.default_rng(184)
n = 240
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
df["y"] = 2 * df["x1"] + 2 * np.sin(3 * df["x2"]) + rng.normal(0, 0.7, n)
train, test = df.iloc[:180], df.iloc[180:]
formula = "y ~ x1 + x2 + x3"
specs = {"linear": linear_reg().set_engine("sklearn"),
         "forest": rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")}
fits = {k: workflow().add_formula(formula).add_model(s).fit(train) for k, s in specs.items()}
folds = vfold_cv(train, v=5, seed=184)
st = stacks()
for k, s in specs.items():
    d = fit_resamples(workflow().add_formula(formula).add_model(s), resamples=folds,
                      control={"save_pred": True}).collect_predictions()
    st = st.add_candidates(pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["y"].to_numpy(),
                                         ".fold": d[".resample"].to_numpy()}), name=k, fitted_models={k: fits[k]})
blend = st.blend_predictions()

pi = blend.predict(test, type="pred_int", alpha=0.10)
print(list(pi.columns))
half = (pi[".pred_upper"] - pi[".pred_lower"]) / 2
print("half-width is constant:", bool(np.allclose(half, half.iloc[0])), "| value:", round(float(half.iloc[0]), 3))
covered = ((test["y"].to_numpy() >= pi[".pred_lower"].to_numpy()) & (test["y"].to_numpy() <= pi[".pred_upper"].to_numpy())).mean()
print("nominal 90% interval, observed coverage on", len(test), "test rows:", round(float(covered), 3))

blend.calibrate(test.iloc[:30], outcome="y")
print("calibrated residuals:", len(blend.get_calibration_residuals()))
```

```text
['.pred', '.pred_lower', '.pred_upper']
half-width is constant: True | value: 2.099
nominal 90% interval, observed coverage on 60 test rows: 0.967
calibrated residuals: 30
```

Coverage is 0.967 against a nominal 0.90: 58 of 60 rows fell inside. The standard error of a coverage figure at 0.90 on 60 rows is about 4 points, so this is 1.7 standard errors high: the band looks conservative on this sample, but 60 rows cannot say how conservative.

![Left: bar chart of held-out RMSE for linear, forest and stack. Right: the stack's predictions with a constant-width 90 percent band and the actual values](../images/ch184_stack_rmse_interval.png)

*Held-out comparison for the data of Examples 1 and 2 (synthetic, seed 184; 180 training rows, 60 test rows). The band comes from `predict(type="pred_int", alpha=0.1)` and has the same width on every row.*

## Example 3: a simple ensemble needs no out-of-fold step

`SimpleEnsemble` takes already-fitted models. There is nothing to learn, so the in-sample caveat does not apply. `type="median"` takes the per-row median and refuses `weights`. The block scores each member and each combination on the same 60 held-out rows.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest, decision_tree
from py_workflows import workflow
from py_stacks import SimpleEnsemble

rng = np.random.default_rng(184)
n = 240
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
df["y"] = 2 * df["x1"] + 2 * np.sin(3 * df["x2"]) + rng.normal(0, 0.7, n)
train, test = df.iloc[:180], df.iloc[180:]
formula = "y ~ x1 + x2 + x3"
specs = {"linear": linear_reg().set_engine("sklearn"),
         "forest": rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression"),
         "tree": decision_tree(tree_depth=4, min_n=10).set_engine("sklearn").set_mode("regression")}
fits = {k: workflow().add_formula(formula).add_model(s).fit(train) for k, s in specs.items()}

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
out = {k: rmse(test["y"], f.predict(test)[".pred"]) for k, f in fits.items()}
mean_e = SimpleEnsemble(models=fits, type="mean")
med_e = SimpleEnsemble(models=fits, type="median")
w_e = SimpleEnsemble(models=fits, weights={"linear": 1, "forest": 2, "tree": 1})
out["mean"] = rmse(test["y"], mean_e.predict(test)[".pred"])
out["median"] = rmse(test["y"], med_e.predict(test)[".pred"])
out["weighted 1:2:1"] = rmse(test["y"], w_e.predict(test)[".pred"])
print({k: round(v, 3) for k, v in out.items()})
print(w_e.get_model_weights().round(3).to_string(index=False))
try:
    SimpleEnsemble(models=fits, type="median", weights={"linear": 1, "forest": 1, "tree": 1})
except ValueError as err:
    print("median + weights ->", type(err).__name__, ":", str(err)[:90])
print("SimpleEnsemble predict(type='pred_int') columns, no calibrate() call:", end=" ")
try:
    print(list(mean_e.predict(test, type="pred_int").columns))
except Exception as err:
    print(type(err).__name__, ":", str(err)[:90])
```

```text
{'linear': 1.569, 'forest': 1.127, 'tree': 1.507, 'mean': 1.286, 'median': 1.361, 'weighted 1:2:1': 1.216}
 model  weight
linear    0.25
forest    0.50
  tree    0.25
median + weights -> ValueError : type='median' is an unweighted combination; weights must be None. Use type='mean' for a we
SimpleEnsemble predict(type='pred_int') columns, no calibrate() call: ['.pred', '.pred_lower', '.pred_upper']
```

With these members the mean (1.286) beats the linear model (1.569) and the tree (1.507) but not the forest (1.127), and the weighted 1:2:1 average (1.216) is better than the plain mean because it leans on the forest. An average of a good model and weaker ones is not guaranteed to beat the best member; the weights are where your judgement, or a stack, comes in. `predict(type="pred_int")` returned bounds without a `calibrate()` call; I did not check which residuals it used for them.

## Gotchas (verified here)

- **Out-of-fold predictions only.** A stack built from in-sample predictions overweights the model that memorised the training rows. `add_candidates` warns when a candidate lacks a `.fold` column.
- **Member names must match.** `add_candidates(cand, name=k, fitted_models={k: fit})` keeps the member's name equal to the candidate's name; the meta-learner binds to members by name at predict time.
- **Weights need not sum to 1.** In Example 1 the member weights sum to 1.304 and the intercept is -0.014.
- **`blend_predictions` defaults** are `penalty=0.01`, `mixture=1.0`, `non_negative=True` and `resamples="blocked"` (contiguous k-fold; `"vfold"` shuffles). Use `"blocked"` for ordered data.
- **Intervals are constant-width.** `pred_int` gives the same half-width on every row (Example 2), so it says nothing about rows that are harder to predict.
- **`BlendedStack` and `SimpleEnsemble` have no `sensitivity` method.** Score the members before blending (see [Chapter 146](116-sensitivity-story-dashboard-mcp.md)).
- **`SimpleEnsemble.fit` needs an `outcome` argument** (`fit(data, outcome)`), unlike a `ModelFit`; for already-fitted members you do not call it.

## Dashboard

Stacking is on **Model Comparison** (`/dashboard/comparison`), in the Stacking sub-tab (`features/stacks/StackingPanel.tsx` and `EnsembleBuilder.tsx`). The backend routes in `api/routes/stacks.py` are `POST /api/stacks/create`, `/fit`, `/predict`, `GET /weights/{stack_id}`, `/list`, `DELETE /delete/{stack_id}`, and `POST /api/stacks/ensemble` with `GET /ensemble/run-mode/{workflow_id}`. The `/ensemble` route has two kinds: `kind=simple` builds a `SimpleEnsemble` whose intervals are split-conformal on out-of-fold residuals, and `kind=stack` learns its weights on out-of-fold member predictions (`vfold_cv(v, seed=42)` refits, or expanding-window blocks when any member is a time-series model). Member Weights draws negative weights left of a centre line; only a zero weight counts as inactive.

![Model Comparison, Stacking sub-tab: stacking configuration and the Ensemble fitted models panel before a stack is built](../images/dash/dash_comparison_stacking.png)

The capture shows the configuration form with the result area still empty; no capture of a built stack or its weights is available.

## When to use it, pros and cons

Use a stack when several models are good in different regions and you have out-of-fold predictions to learn from. Use a simple ensemble when you have few rows, or want a robust average with no learning step.

| Pros | Cons |
|---|---|
| Weights chosen by data, non-negative by default | Needs out-of-fold predictions for every member (one resampling run each) |
| Conformal intervals with a stated calibration source | Interval width is constant across rows |
| `SimpleEnsemble` needs no learning and handles forecasting and refit | A stack can lose to its best member on held-out rows |
| Per-group ensembles through `NestedEnsemble` | No `sensitivity` method on the blend |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 149: Ensembles of models](20-ensembles-of-models.md)
- [Chapter 150: Stacking with out-of-fold predictions](70-stacking-out-of-fold.md)
- [Chapter 151: Stack uncertainty and limits](71-stack-uncertainty-and-limits.md)
- [Chapter 166: py_tune](178-submodule-py_tune.md), the resampling that produces the predictions
