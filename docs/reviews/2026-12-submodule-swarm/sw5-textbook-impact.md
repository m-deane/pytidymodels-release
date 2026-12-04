# SW5 textbook impact: py_interpret

Written for the later textbook pass. The examples below were run on 3 Dec 2026 against this branch, with shap 0.50.0, scikit-learn 1.9.1, and the Agg matplotlib backend.

## What changed

`partial_effects` grew a keyword-only argument. The live signature is:

```python
def partial_effects(fit, feature=None, grid_resolution=50, *, engine="native") -> pd.DataFrame
```

`engine="native"` is the previous behaviour. A GAM still returns `method="gam_smooth"`. Everything else returns `method="pdp"`, the average prediction on sklearn's 5th-to-95th percentile grid. The frame's `attrs["pdp_scale"]` is `"average_prediction"`, and `attrs["caveats"]` is the list from `py_sensitivity.sensitivity_caveats` for method `"pdp"` (correlation pairs, small samples, sparse ALE bins when those apply).

`engine="sensitivity"` calls `py_sensitivity.sensitivity(..., method="pdp")` and returns the same four columns. `method` is `"pdp_sensitivity"`. `y_effect` is the centred curve (its mean is 0) on a quantile grid from the minimum to the maximum. `attrs["pdp_scale"]` is `"centred"`.

`ShapEngine.explain_interactions` and native `partial_effects` now raise the same `NotImplementedError` as `ShapEngine.explain` when the fit is a raw-path engine (`fit_raw` / `predict_raw`). The message names `model_type` and shows `fit.sensitivity(..., method='pfi', perturb='raw')`. The `partial_effects` message also names `engine='sensitivity'`.

`extract_rules`, `active_predictors`, `num_trees`, and `num_ensemble_members` still raise `ValueError` for a non-tree, and the message names `model_type`. They walk trees, so they do not use the SHAP refusal.

`explain_hybrid(fit, data=None, background_size=100)` still attributes the booster training matrix. `data=None` is unchanged. A DataFrame is accepted when the row count matches and every shared column matches that matrix. Any other frame raises `ValueError`. The result's `attrs["row_source"]` is `"training_matrix"`.

Binary classification SHAP is signed again.

- A tree with two classes keeps class 1. `prediction` is `predict_proba` for that class, in `[0, 1]`. The values add up to it.
- `logistic_reg` with one coefficient row reaches `LinearExplainer`. `prediction` is `decision_function` (the log-odds the coefficients explain). A model with three or more coefficient rows raises `NotImplementedError` and names `method='kernel'`.
- A tree with three or more classes is still mean absolute SHAP across classes. That path warns once and does not emit an additivity warning per row.

`shap_fact_sheet` is unchanged. On the binary tree below it reports `additivity.status == "ok"`.

Nothing in `__all__` was removed or renamed.

## Chapters, quickstarts and API pages

24 chapter files under `textbook/textbook/chapters/` mention SHAP or `py_interpret`. These are the ones this change leaves incomplete.

`textbook/textbook/chapters/37-submodule-deep-dives.md`, the `partial_effects` bullet around line 2162, prints:

`partial_effects(fit, feature=None, grid_resolution=50) -> pd.DataFrame`

The live call has `engine="native"` as well. The same bullet's description of `method="pdp"` is still right for the default. It does not mention `method="pdp_sensitivity"` or the centred curve.

The same chapter, around line 2186:

`explain_hybrid()`'s `data=` argument is accepted but not used; attribution is always on the training rows rebuilt from `fit_data`.

Attribution is still the training rows. A frame that is not that matrix now raises `ValueError` instead of returning those rows under the caller's index.

`textbook/textbook/chapters/18-explaining-models-and-predictions.md` prints a SHAP frame whose first column is `observation`. A live `ShapEngine.explain` frame uses `observation_id`. That was already the column name. The chapter also does not say what `prediction` is for a classifier: class probability for a binary tree, log-odds for `logistic_reg`.

`textbook/textbook/quickstart/COMPLETE_WORKFLOW_REFERENCE.md`, around line 1227, is still right that `explain_plot` on a raw-path engine raises `NotImplementedError` and points at `fit.sensitivity`. It does not say that `partial_effects()` on that same fit now raises too, with a pointer at `engine='sensitivity'`.

`docs/api/interpret.rst` still shows `from py_interpret import explain, explain_plot` and calls them as functions. Those names are not exported. The methods are `fit.explain` and `fit.explain_plot`. The generated page `textbook/textbook/sphinx/api/interpret.md` already uses the methods. The Sphinx file is the one that is wrong, and it is outside this change.

`textbook/textbook/chapters/69-sensitivity-recipes-time-series-limits.md` quotes the `explain()` refusal. That text is unchanged.

Chapter 81's rule readers behave as written. The constant-column, single-feature, and 3-row cases already return rules.

## New sections worth writing

**Two partial dependence curves, one slope.**

`partial_effects` and `py_sensitivity` PDP answer the same linear question and hand you different tables. The default curve is the average prediction on a trimmed grid. `engine="sensitivity"` is the centred quantile curve. On a straight line the slopes match, so you can read either one once you know which scale you are holding.

This is the run, seed 0, no noise, `y = 2*x1 - 0.5*x2`, 80 rows, `grid_resolution=8`:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, decision_tree, logistic_reg
from py_interpret import partial_effects, shap_fact_sheet
from py_interpret.shap_engine import ShapEngine

rng = np.random.default_rng(0)
x1 = rng.normal(size=80)
x2 = rng.normal(size=80)
df = pd.DataFrame({"y": 2.0 * x1 - 0.5 * x2, "x1": x1, "x2": x2})
fit = linear_reg().fit(df, "y ~ x1 + x2")

native = partial_effects(fit, feature="x1", grid_resolution=8)
sens = partial_effects(fit, feature="x1", grid_resolution=8, engine="sensitivity")
print(native["method"].iloc[0], round(float(native["y_effect"].mean()), 4))
print(sens["method"].iloc[0], round(float(sens["y_effect"].mean()), 4))
```

Printed output:

```text
pdp 0.5386
pdp_sensitivity -0.0
```

Both slopes were 2.0. The native grid ran from -1.279 to 1.776. The sensitivity grid ran from -2.325 to 2.002. `native.attrs["caveats"]` was `[{"code": "small_sample", ...}]` because 80 rows is under the 100-row note in `sensitivity_caveats`.

**A yes/no tree, with the sign kept.**

Seed 1, 60 rows, `y = 1` when `x1 + 0.2*x2 > 0`, `decision_tree(tree_depth=3)` in classification mode. `ShapEngine.explain` returned 120 rows (60 observations, 2 features). 62 of the SHAP values were negative. `prediction` sat in `[0, 1]`. `shap_fact_sheet(sdf, top_n=2)` reported additivity `ok` with max error 0. `x1` had mean absolute SHAP 0.454 and share 0.847, direction `positive`. `x2` had 0.082 and share 0.153, also `positive`.

The same frame through `logistic_reg().fit` had an additivity error of 1.8e-15 against `decision_function`, and the smallest SHAP value was -8.475.

## Figures that would help

One overlay of the two `x1` curves from the linear example: the native average-prediction curve on its short grid, and the centred sensitivity curve on the longer grid, with a caption that both slopes are 2. A second panel can shift the centred curve up by the native mean (0.5386) so a reader can see they are the same line on different axes.

A small waterfall for one row of the binary tree, with `prediction` labelled as a probability, would stop the chapter 18 figure from being read as a regression residual.
