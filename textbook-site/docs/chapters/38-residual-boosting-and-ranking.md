# Chapter 33: Residual Boosting and Multi-Objective Ranking

Chapters 19 and 24 rank workflows by a *relative* min-max of the observed metric range (`rank_results()`). Chapter 44 fits one model per group. Three APIs sat in the library (and Chapter 157's catalog) without a teaching walkthrough, and this chapter teaches them:

1. Per-group residual inspection and stage-2 residual boosting
2. The current undersized-group *skip* policy (not the old pooled-recipe leak)
3. Absolute-target desirability and Pareto ranking of a `WorkflowSet`

Companion notebook: `_md/45-nested-residuals-and-ranking.ipynb`.

## Learning Objectives

- Extract per-group training residuals with `NestedWorkflowFit.get_group_residuals()`
- Fit a stage-2 residual model with `fit_residuals()` without mutating the original fit
- Skip undersized groups (`min_group_size=30`, `allow_pooled_fallback=False`) instead of leaking a pooled recipe
- Build shared-calendar folds with `time_series_global_cv()`
- Rank workflows with `desirability()` (absolute bounds) and `pareto()` (non-dominated front)

## Residual boosting on a nested fit

`get_group_residuals()` returns `{group: pd.Series}` of *training* residuals (`actuals - fitted`). Use it when you only need the error series.

`fit_residuals(residual_model_spec, n_iterations=1)` fits a second model on those residuals, per group, using the same predictor columns. It returns a **new** `NestedWorkflowFit` with `.residual_fits` (and `.residual_stage_fits` when `n_iterations>1`). The original is unchanged.

![Residual boosting and two ranking APIs: a nested fit yields per-group residuals, fit_residuals() adds a stage-2 model, then desirability() scores absolute targets and pareto() returns the non-dominated front. Undersized groups are skipped unless allow_pooled_fallback=True.](../images/ch38_residual_boosting.png)

```python title="Nested fit, residuals, then two residual iterations"
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(0)
rows = []
for i, g in enumerate(["A", "B", "C"]):
    n = 8 if g == "C" else 40
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 * x1 - 0.5 * x2 + (i + 1) + rng.normal(0, 0.25, n)
    rows.append(pd.DataFrame({
        "date": pd.date_range("2022-01-01", periods=n, freq="D"),
        "group": g, "x1": x1, "x2": x2, "y": y,
    }))
panel = pd.concat(rows, ignore_index=True)

rec = recipe("y ~ x1 + x2", panel)
wf = workflow().add_recipe(rec).add_model(linear_reg())
nested = wf.fit_nested(panel, group_col="group", min_group_size=5)

resids = nested.get_group_residuals()
for g, s in resids.items():
    print(g, len(s), round(float(s.mean()), 4))

boosted = nested.fit_residuals(linear_reg().set_engine("sklearn"), n_iterations=2)
print(boosted is not nested)          # True
print(sorted(boosted.residual_fits))  # ['A', 'B', 'C']
```

> **When to reach for `fit_residuals()`:** the stage-1 model is interpretable (or already in production) and the leftover is structured. If stage 1 is the wrong model class, change the model. `n_iterations>1` is per-group gradient boosting on residuals; watch for overfitting on short series. Model-level hybrids that bake the two stages into one spec (`lm_boost`, `ets_boost`, `stl_boost`, `gam_boost`, `lm_gam`) are Chapter 32 and are a separate API.

## Undersized groups are skipped (unless you opt into the leak)

Default `min_group_size=30` and `allow_pooled_fallback=False`. A group with 8 rows is **skipped** (warning names the leak you avoided), not baked through a recipe prepped on every other group.

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    skipped = wf.fit_nested(panel, group_col="group")  # C has 8 rows
print(sorted(skipped.group_fits))  # ['A', 'B']
print(str(caught[0].message)[:160])
```

> **Observed pitfall: formula-only nested fits do not skip.** `per_group_prep=True` requires a *recipe*. A formula-only workflow falls back to `per_group_prep=False`, so `min_group_size` never fires and group C is fitted. Use `add_recipe()` if you want the skip. Pass `allow_pooled_fallback=True` only if you accept other groups' rows (and supervised-selection targets) entering the small group's preprocessing. Chapter 44's older "fallback recipe" text describes that leaky path; it is no longer the default. See also Chapter 157.

## Shared-calendar folds: `time_series_global_cv`

`time_series_cv` slices one series. `time_series_nested_cv` slices *per group*. `time_series_global_cv` builds **one** calendar on the stacked panel and hands each group an equivalent fold set. That is the right object for a global model that still reports per-group scores.

Params are `initial=`, `assess=`, `slice_limit=`, and there is no `v=`.

```python
from py_rsample import time_series_global_cv

ab = panel[panel["group"].isin(["A", "B"])]
cv_by_group = time_series_global_cv(
    ab, group_col="group", date_column="date",
    initial=24, assess=8, slice_limit=2,
)
fold0 = next(iter(cv_by_group["A"]))
print(fold0.describe())
```

`RSplit.describe()` is a single row: `n_train`, `n_test`, `prop_train`, and date ranges when a datetime column exists.

## Desirability vs Pareto

`rank_results()` min-max scales each metric *relative to the workflows you happened to run*, so the worst row is always 0. That is the wrong tool when you have **absolute** domain gates ("RMSE above 2.0 is unacceptable").

`WorkflowSetResults.desirability(targets, weights=None)` maps each metric onto a 0–1 Derringer-Suich ramp. The composite is a **weighted geometric mean**: any metric at 0 zeroes the overall score.

`pareto(metrics, return_all=True)` keeps the non-dominated set (`pareto_rank=0`) instead of collapsing objectives.

![Style A: desirability is one weighted score (zero kills all); pareto keeps the non-dominated front.](../images/style-a/sa_ch38_desire_vs_pareto.png)

![Relative rank never fails a domain gate: rank_results min-maxes the observed range so the worst row is always 0. desirability() applies an absolute ramp (here RMSE high=1.2) and zeroes C and D. The composite is a weighted geometric mean.](../images/ch38_desirability_ramp.png)

```python title="Absolute desirability gates vs Pareto front"
from py_parsnip import decision_tree
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae, r_squared

xs = panel[panel["group"] != "C"][["x1", "x2", "y"]]
ws = WorkflowSet.from_cross(
    formulas=["y ~ x1", "y ~ x1 + x2"],
    models=[linear_reg(), decision_tree(tree_depth=3)],
)
results = ws.fit_resamples(vfold_cv(xs, v=3, seed=0), metrics=metric_set(rmse, mae, r_squared))

des = results.desirability(
    targets={
        "rmse": {"goal": "minimize", "low": 0.1, "high": 2.0},
        "r_squared": {"goal": "maximize", "low": 0.0, "high": 0.95},
    },
    weights={"rmse": 0.7, "r_squared": 0.3},
)
front = results.pareto(
    metrics={"rmse": "minimize", "r_squared": "maximize"},
    return_all=True,
)
```

`targets` keys must appear in `collect_metrics()`. Missing names warn and are skipped; if *none* match, `ValueError`.

![Left, a scatter of RMSE against R squared for four workflows, coloured by Pareto rank, with the linear model on y ~ x1 + x2 at rank 0. Right, grouped bars of the two desirability components for each workflow with the overall score, from 0.81 down to 0.51.](../images/ch38_pareto_desirability.png)

*Real output of the block above. The Pareto rank and the desirability score order the four workflows the same way here. The linear model on both predictors has RMSE 0.57 and R squared 0.90.*

## What this chapter does not add

Studio `/api/iteration/search` was removed. Multi-round formula search is library `iterative_search` + `IterationState` (Chapter 22) and Studio `/api/formula-search` only.

## Exercises

1. Fit the panel with `min_group_size=30` and a recipe. Confirm `C` is absent from `group_fits` and present after `min_group_size=5`.
2. Call `fit_residuals` twice on the same nested fit. Assert the original `.residual_fits` is still empty.
3. Build a 2×2 `WorkflowSet`, then compare `rank_results("rmse")` to `desirability()` with an RMSE `high` tighter than the worst model's RMSE. Which workflow is zeroed?
