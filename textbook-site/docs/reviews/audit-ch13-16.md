# Audit Report: Chapters 13-16 (Tuning & Screening)

**Auditor:** Claude Opus 4.6 agent (audit-tuning)
**Date:** 2026-03-05
**Status:** Complete

---

## Chapter 13: Grid Search

### Accuracy Issues

| # | Severity | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| 13-1 | LOW | Line 24 | Import `from py_tune.tune import tune` -- works but `tune` is also importable from `py_tune` directly. Consistent with other chapters, no change needed. | No fix required |
| 13-2 | CORRECT | Lines 41-49 | `grid_regular(param_info, levels=5)` -- matches source: `grid_regular(param_info: Dict, levels: int = 3)`. Signature correct. | -- |
| 13-3 | CORRECT | Lines 63-66 | `grid_random(param_info, size=20, seed=42)` -- matches source: `grid_random(param_info: Dict, size: int = 10, seed: int | None = None)`. Signature correct. | -- |
| 13-4 | CORRECT | Lines 83-91 | `tune_grid()` call with `wf, resamples=folds, param_info=param_info, grid=5, metrics=my_metrics, verbose=True` -- all parameters exist in source. Correct. | -- |
| 13-5 | CORRECT | Lines 100-108 | `tune_grid()` with `n_jobs=-1` -- parameter exists in source. Correct. | -- |
| 13-6 | CORRECT | Lines 118-127 | `tune_random()` call with `wf, resamples=folds, param_info=param_info, size=20, metrics=my_metrics, seed=42, n_jobs=-1` -- matches source signature exactly. Correct. | -- |
| 13-7 | CORRECT | Line 140 | `results.show_best("rmse", n=5, maximize=False)` -- matches source: `show_best(self, metric: str, n: int = 5, maximize: bool = True)`. Correct. | -- |
| 13-8 | CORRECT | Line 169 | `results.select_best("rmse", maximize=False)` -- matches source: `select_best(self, metric: str, maximize: bool = True)`. Returns `Dict[str, Any]`. Correct. | -- |
| 13-9 | CORRECT | Line 181 | `results.select_by_one_std_err("rmse", maximize=False)` -- matches source. Returns `Dict[str, Any]`. Correct. | -- |
| 13-10 | INFO | Lines 192-208 | The "Finalizing the Workflow" section shows manual finalization (create new spec, build new workflow, fit). There is also a `finalize_workflow(workflow, best_params)` utility function in `py_tune/tune.py` (line 1180) that is not mentioned. | **Consider adding** a note about `finalize_workflow()` as a convenience alternative |
| 13-11 | CORRECT | Lines 83-91 | `tune_grid()` missing `suppress_warnings` and `mlflow_tracking` params -- these are optional advanced params not needed in an introductory chapter. Acceptable omission. | -- |

### Diagram Opportunities

| # | Type | Description | Location |
|---|------|-------------|----------|
| D13-1 | EXISTS | Grid search heatmap (concept) | Line 13 |
| D13-2 | EXISTS | Regular vs random grid | Line 34 |
| D13-3 | EXISTS | Grid heatmap (example) | Line 54 |
| D13-4 | EXISTS | Tune results chart | Line 160 |
| D13-5 | EXISTS | Tune-finalize flow | Line 189 |
| D13-6 | NEW | **Grid search lattice with evaluation overlay** -- a 3D lattice showing parameter combinations with color-coded RMSE values, illustrating exponential growth with dimensions. Would complement the existing 2D heatmap. | After line 15 |

### Summary
Chapter 13 is **accurate**. All function signatures, parameter names, defaults, and return types match the source code. One minor enhancement opportunity: mention `finalize_workflow()` utility.

---

## Chapter 14: Iterative Search

### Accuracy Issues

| # | Severity | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| 14-1 | MEDIUM | Line 69 | `BayesControl(n_initial=10, ...)` -- source default is `n_initial=5`, not 10. The example uses 10 which is fine (non-default), but this should be noted for clarity. | No fix needed (valid non-default value) |
| 14-2 | MEDIUM | Line 72 | `kappa=1.96` -- source default is `kappa=2.576` (99% confidence). The textbook uses 1.96 (95% confidence). Valid but different from default. The text says "Exploration-exploitation balance for UCB" which is fine. | No fix needed (valid non-default value), but consider noting the default (2.576) |
| 14-3 | LOW | Line 68-74 | `BayesControl` shown with `n_initial`, `n_iter`, `acquisition`, `kappa`, `verbose`. Missing from display: `xi` (exploration param for EI/PI, default=0.01), `no_improve` (early stopping, default=10), `save_pred`, `save_workflow`. These are optional params fine to omit in tutorial. | No fix needed |
| 14-4 | CORRECT | Lines 77-83 | `tune_bayes()` call with `wf, resamples=folds, param_info=param_info, control=ctrl, metrics=metric_set(rmse)` -- matches source signature. Correct. | -- |
| 14-5 | CORRECT | Lines 127-133 | `SimAnnealControl(initial_temp=2.0, max_iter=100, cooling_schedule="exponential", restart_after=5, verbose=True)` -- all params exist in source. Source defaults: `initial_temp=1.0`, `max_iter=50`, `cooling_schedule='exponential'`, `restart_after=None`. All valid non-default values. | -- |
| 14-6 | LOW | Lines 127-133 | `SimAnnealControl` missing display of `cooling_rate` (default=0.95), `no_improve` (default=20), `save_pred`, `save_workflow`. Fine to omit in tutorial context. | No fix needed |
| 14-7 | CORRECT | Lines 135-143 | `tune_sim_anneal()` call matches source signature. Correct. | -- |
| 14-8 | CORRECT | Lines 149-156 | `tune_sim_anneal()` with `initial={"trees": 200, ...}` -- source has `initial: Dict[str, Any] | None = None`. Correct. | -- |
| 14-9 | CORRECT | Lines 179-183 | `RaceControl(burn_in=3, alpha=0.05, verbose_elim=True)` -- all params exist in source. Correct. | -- |
| 14-10 | CORRECT | Lines 185-193 | `tune_race_anova()` call with `wf, resamples=folds, param_info=param_info, grid=20, metrics=metric_set(rmse), control=ctrl, n_jobs=-1` -- matches source signature. Correct. | -- |
| 14-11 | CORRECT | Lines 205-214 | `tune_race_win_loss()` call matches source signature. Correct. | -- |
| 14-12 | MEDIUM | Line 279 | `best['mean'].iloc[0]` -- this accesses the `mean` column from `show_best()` output. The actual `show_best()` returns a DataFrame with `.config` and `mean` columns (confirmed from source). **Correct** but fragile -- if the column name ever changes this would break. | No fix needed (matches current implementation) |
| 14-13 | CORRECT | Lines 258-273 | Comparison code block -- all four methods called with valid signatures. Correct. | -- |

### Diagram Opportunities

| # | Type | Description | Location |
|---|------|-------------|----------|
| D14-1 | EXISTS | Bayesian optimization concept | Line 26 |
| D14-2 | EXISTS | Exploration vs exploitation | Line 28 |
| D14-3 | EXISTS | Bayesian optimization example | Line 89 |
| D14-4 | EXISTS | Simulated annealing example | Line 118 |
| D14-5 | EXISTS | Convergence comparison | Line 282 |
| D14-6 | NEW | **Racing elimination funnel** -- a Sankey-style diagram showing how 20 configurations narrow down across folds as poor performers are eliminated. Would illustrate the racing concept more concretely than text alone. | After line 169 (Racing Methods section) |
| D14-7 | NEW | **Tune method decision flowchart** -- how to choose between grid, Bayes, SA, and racing based on: number of params, evaluation cost, landscape smoothness, number of folds. | After line 286 (Summary section) |

### Summary
Chapter 14 is **accurate**. All function signatures match source code. BayesControl examples use valid non-default values. No errors found.

---

## Chapter 15: Screening Many Models

### Accuracy Issues

| # | Severity | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| 15-1 | CORRECT | Lines 32-46 | `generate_formula_combinations(outcome="sales", predictors=[...], min_predictors=1, max_predictors=2)` -- matches source signature. Correct. | -- |
| 15-2 | CORRECT | Lines 67-75 | Positional mode with `predictor_positions` dict -- matches source. Correct. | -- |
| 15-3 | CORRECT | Lines 77 | `position_mode="sequential"` described as default -- matches source: `position_mode: str = 'sequential'`. Correct. | -- |
| 15-4 | CORRECT | Lines 89-96 | `include_interactions=True, include_polynomials=True, polynomial_degree=2` -- all params exist in source. Correct. | -- |
| 15-5 | **HIGH** | Lines 108-116 | `generate_recipe_grid(data=data, formula="y ~ x1 + x2 + x3 + x4", step_options={...})` -- **`data` is NOT a parameter** of `generate_recipe_grid()`. Source signature: `generate_recipe_grid(formula, step_options, recipe_prefix="recipe")`. The `data` parameter does not exist. | **Remove `data=data,`** from the call |
| 15-6 | **HIGH** | Lines 108-116 | `step_options={"normalize": [True, False], "pca": [None, 3, 5]}` -- the values should be **step instances or None**, not `True`/`False`/integers. Source expects `Dict[str, List[StepOption]]` where StepOption is a step class instance or None. Correct usage: `{"normalize": [StepNormalize(), None], "pca": [StepPCA(num_comp=3), StepPCA(num_comp=5), None]}` | **Rewrite example** to use actual step instances |
| 15-7 | CORRECT | Line 149 | `WorkflowSet.from_cross(formulas=formulas, models=models)` where `formulas` is a list from `generate_formula_combinations()` -- matches source: `formulas: Optional[List[str]] = None`. Correct. | -- |
| 15-8 | CORRECT | Lines 157 | `wf_set.fit_resamples(folds, metrics=metric_set(rmse, mae), n_jobs=-1)` -- matches source signature. Correct. | -- |
| 15-9 | CORRECT | Line 161 | `results.rank_results("rmse")` -- source `rank_results` accepts `rank_metric` (deprecated) or `metric` keyword. Positional first arg maps to `rank_metric`. Correct (backward-compatible). | -- |
| 15-10 | CORRECT | Lines 191-195 | `WorkflowSet.from_cross(preproc=formulas, models=models)` where `formulas` is a dict -- `preproc` accepts `Dict[str, Union[str, Any]]`. Correct. | -- |
| 15-11 | LOW | Lines 232-239 | `wf_set.fit_resamples(folds, metrics=my_metrics, n_jobs=-1, show_progress=True, suppress_warnings=True)` -- `show_progress` and `suppress_warnings` both exist in source. Correct. | -- |

### Diagram Opportunities

| # | Type | Description | Location |
|---|------|-------------|----------|
| D15-1 | EXISTS | Screening pipeline concept | Line 13 |
| D15-2 | EXISTS | WorkflowSet cross-product | Line 121 |
| D15-3 | EXISTS | Rank results bar chart | Line 164 |
| D15-4 | EXISTS | Autoplot | Line 215 |
| D15-5 | NEW | **Cross-product matrix** -- a visual matrix with formulas on rows, models on columns, and cells showing the workflow ID and its rank/RMSE. Makes the combinatorial nature concrete. | After line 149 |
| D15-6 | NEW | **Formula combination tree** -- showing how `min_predictors=1, max_predictors=2` from 3 predictors generates 6 formulas. Illustrates the combinatorial explosion concept. | After line 46 |

### Summary
Chapter 15 has **2 HIGH severity issues** in the `generate_recipe_grid()` example (lines 108-116): a non-existent `data` parameter and incorrect `step_options` value types (should be step instances, not booleans/integers).

---

## Chapter 16: Dimensionality Reduction

### Accuracy Issues

| # | Severity | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| 16-1 | CORRECT | Lines 37-41 | `recipe(data, "y ~ x1 + x2 + x3 + x4 + x5").step_normalize(all_numeric_predictors()).step_pca(all_numeric_predictors(), num_comp=3)` -- `step_pca` source signature: `step_pca(self, columns=None, num_comp=None, threshold=None)`. Passing `all_numeric_predictors()` as `columns` and `num_comp=3` is correct. | -- |
| 16-2 | CORRECT | Lines 51-52 | Description of `num_comp` and `threshold` parameters matches source. Correct. | -- |
| 16-3 | CORRECT | Lines 93-98 | `step_pca(all_numeric_predictors(), threshold=0.95)` -- `threshold` parameter exists in source. Correct. | -- |
| 16-4 | CORRECT | Lines 112-116 | `step_pca(all_numeric_predictors(), num_comp=tune())` -- using `tune()` as a parameter value for recipe tuning. This is a valid pattern. | -- |
| 16-5 | CORRECT | Lines 172-176 | `step_pls(all_numeric_predictors(), outcome="y", num_comp=3)` -- source signature: `step_pls(self, columns=None, outcome=None, num_comp=None)`. Correct. | -- |
| 16-6 | CORRECT | Lines 179-180 | Description of PLS `outcome` parameter as required -- source has `outcome: str = None` (default None but conceptually required for PLS to work). Correct description. | -- |
| 16-7 | CORRECT | Lines 216-219 | `step_ica(all_numeric_predictors(), num_comp=3)` -- source signature: `step_ica(self, columns=None, num_comp=None, algorithm="parallel", max_iter=200)`. Correct (omitting optional params). | -- |
| 16-8 | CORRECT | Lines 233-237 | `step_kpca(all_numeric_predictors(), num_comp=3)` -- source signature: `step_kpca(self, columns=None, num_comp=None, kernel="rbf", gamma=None)`. Correct. | -- |
| 16-9 | CORRECT | Lines 205-208 | `WorkflowSet.from_cross(recipes={"pca": rec_pca, "pls": rec_pls}, models={"lr": linear_reg()})` -- `recipes` accepts `Dict[str, Any]`. Correct. | -- |
| 16-10 | CORRECT | Lines 268-276 | Comparison example using `WorkflowSet.from_cross(recipes={"raw": rec_none, ...}, models={...})` and `fit_resamples()` + `rank_results()`. All correct. | -- |
| 16-11 | LOW | Lines 63-81 | The scree plot section uses raw sklearn `PCA` and `StandardScaler` rather than showing how to extract variance info from a prepped recipe. This is practical but worth noting it steps outside the py-tidymodels abstraction. | No fix required (pedagogically sound) |
| 16-12 | INFO | Lines 285-291 | Summary table of methods is accurate and well-organized. | -- |

### Diagram Opportunities

| # | Type | Description | Location |
|---|------|-------------|----------|
| D16-1 | EXISTS | Curse of dimensionality | Line 16 |
| D16-2 | EXISTS | PCA overview concept | Line 29 |
| D16-3 | EXISTS | PCA scree plot | Line 86 |
| D16-4 | EXISTS | PCA scatter plot | Line 161 |
| D16-5 | NEW | **PCA variance decomposition bar chart** -- showing how original features map to components with loading weights. Makes the "orthogonal linear combinations" concept concrete. | After line 31 |
| D16-6 | NEW | **PLS supervised vs PCA unsupervised comparison** -- side-by-side showing how PCA maximizes variance while PLS maximizes covariance with outcome. Could show the same dataset where high-variance noise feature misleads PCA but not PLS. | After line 186 |

### Summary
Chapter 16 is **accurate**. All recipe step signatures, parameters, and WorkflowSet usage match source code exactly. No errors found.

---

## Cross-Chapter Issues

| # | Severity | Chapters | Issue | Fix |
|---|----------|----------|-------|-----|
| X-1 | INFO | 13, 14 | `finalize_workflow()` utility from `py_tune.tune` is never mentioned. Chapters show manual finalization (create new spec + rebuild workflow). The utility exists and simplifies this pattern. | Consider adding to Ch13 "Finalizing the Workflow" section |
| X-2 | INFO | 13, 14 | `suppress_warnings` parameter available on `tune_grid()` and `tune_race_anova()`/`tune_race_win_loss()` but not shown. Fine for introductory chapters. | No fix needed |
| X-3 | INFO | 13, 14 | MLflow tracking integration (`mlflow_tracking=True`, `mlflow_experiment_name`) available on `tune_grid()` and `fit_resamples()` but not mentioned. Could cross-reference Ch29 (MLflow). | Consider a brief note in Ch13 pointing to Ch29 |

---

## Severity Summary

| Severity | Count | Chapters |
|----------|-------|----------|
| HIGH | 2 | Ch15 (generate_recipe_grid issues) |
| MEDIUM | 2 | Ch14 (BayesControl default notes -- informational only) |
| LOW | 3 | Ch13-16 |
| INFO | 5 | Cross-chapter |
| CORRECT | 25 | All chapters |

## New Diagram Opportunities

| # | Chapter | Description |
|---|---------|-------------|
| D13-6 | 13 | Grid search lattice with evaluation overlay (3D) |
| D14-6 | 14 | Racing elimination funnel (Sankey) |
| D14-7 | 14 | Tune method decision flowchart |
| D15-5 | 15 | Cross-product matrix visualization |
| D15-6 | 15 | Formula combination tree |
| D16-5 | 16 | PCA variance decomposition with loadings |
| D16-6 | 16 | PLS supervised vs PCA unsupervised comparison |

**Current diagram counts:** Ch13: 3+2, Ch14: 2+3, Ch15: 2+2, Ch16: 2+2 (total: 9 concept + 9 example = 18)
**Proposed additions:** 7 new diagrams (total would be 25)

---

## Required Fixes (HIGH Priority)

### Fix 15-5: Remove non-existent `data` parameter from `generate_recipe_grid()`

**File:** `textbook-site/docs/chapters/15-screening-many-models.md`
**Lines:** 108-116

**Current (incorrect):**
```python
recipes = generate_recipe_grid(
    data=data,
    formula="y ~ x1 + x2 + x3 + x4",
    step_options={
        "normalize": [True, False],
        "pca": [None, 3, 5],
    },
)
```

**Corrected:**
```python
from py_recipes.steps.normalization import StepNormalize
from py_recipes.steps.reduction import StepPCA

recipes = generate_recipe_grid(
    formula="y ~ x1 + x2 + x3 + x4",
    step_options={
        "normalize": [StepNormalize(), None],
        "pca": [StepPCA(num_comp=3), StepPCA(num_comp=5), None],
    },
)
```

This fixes both issues: removes the non-existent `data` parameter and replaces `True/False/int` values with proper step instances (or `None` to skip).
