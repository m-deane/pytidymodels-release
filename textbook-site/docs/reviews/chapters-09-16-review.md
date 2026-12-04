# Review: Chapters 9-16 (Evaluation, Tuning, Advanced Part 1)

**Reviewer:** reviewer-2
**Date:** 2026-03-04
**Scope:** Chapters 9-16 — judging model effectiveness through dimensionality reduction

---

## Executive Summary

Chapters 9-16 cover the core evaluation and tuning infrastructure of py-tidymodels. The chapters are generally well-written with clear prose, working code examples, and good "Coming from R?" callouts. Several chapters are strong as-is; a few have meaningful gaps or API inaccuracies that need correction before publication.

**Overall assessment:** Solid foundation, 4 targeted fixes required, several enrichments recommended.

---

## Chapter-by-Chapter Review

---

### Chapter 9: Judging Model Effectiveness

**Rating: Good — minor gaps**

**Strengths:**
- Covers all major regression metrics (RMSE, MAE, MAPE, SMAPE, R-squared, MASE) with formulas and good interpretive prose
- `metric_set()` is well explained with the correct column names (`metric`, `value`)
- Information criteria (AIC, BIC, HQIC) covered and correctly flagged as a py-tidymodels extra
- CRPS and pinball_loss both present and correctly flagged as extras
- All 4 diagnostic tests present (Durbin-Watson, Ljung-Box, Shapiro-Wilk, ADF)
- "Choosing the Right Metric" decision framework is excellent for students

**Issues:**

**CRITICAL — API Signature Error (AIC/BIC/HQIC):**
The chapter shows:
```python
ic_metrics = metric_set(aic, bic, hqic)
```
But the actual signatures in `py_yardstick/metrics.py` (lines 1399, 1464, 1528) are:
```python
def aic(truth, estimate, n_params: int, **kwargs)
def bic(truth, estimate, n_params: int, **kwargs)
def hqic(truth, estimate, n_params: int, **kwargs)
```
These require a mandatory `n_params` argument. The chapter does not mention this parameter at all. The claim that they are "compatible with `metric_set()`" needs qualification — they require passing `n_params` as a kwarg. This needs a corrected example.

**Missing Metrics:**
The chapter mentions "25 predictive metrics" in the opening but only demonstrates ~10. Missing from the chapter:
- `adjusted_r_squared` (requires `n_predictors` parameter — same qualification issue as IC metrics)
- `rse` (Relative Squared Error)
- `mda` (Mean Directional Accuracy)
- `brier_score` (mentioned in list but not demonstrated)
- `mcc` (Matthews Correlation Coefficient — mentioned in list but not demonstrated)
- `balanced_accuracy`, `specificity` — mentioned in list but no example
- `log_loss` — mentioned in list but not fully demonstrated

**Missing: Classification `metric_set()` with `evaluate()`:**
The chapter shows `clf_metrics(actuals, predictions)` but does not show `fit.evaluate(test, metrics=clf_metrics)` for a classification workflow. Students will wonder whether `evaluate()` works for classification.

**Thin Section: `metric_set()` with `evaluate()`:**
The integration example uses `fit.evaluate(test, metrics=metrics)` but `extract_outputs()` is not shown. The three-DataFrame output pattern (outputs, coefficients, stats) is mentioned later in Chapter 9 but would benefit from a brief forward pointer to how `stats` relates to these metrics.

**Exercises:**
Good set of 5. Exercise 3 asks students to mix predictive metrics and IC metrics in `metric_set()` but does not warn about the `n_params` requirement — this will confuse students.

**Recommendations:**
1. Fix AIC/BIC/HQIC usage to show `n_params` kwarg (CRITICAL — will cause runtime errors)
2. Add brief examples for `mda`, `rse`, `balanced_accuracy`, `mcc`, `brier_score`
3. Add a classification workflow `evaluate()` example
4. Fix Exercise 3 to note `n_params` requirement

---

### Chapter 10: Resampling for Evaluating Performance

**Rating: Strong — one minor gap**

**Strengths:**
- Conceptually clear explanation of why single splits are unreliable
- `vfold_cv()` thoroughly covered including `repeats` parameter
- Time series CV clearly explained with ASCII visualization and all key parameters
- Both expanding and sliding windows covered (`cumulative` parameter)
- Nested CV and Global CV both shown
- Parallel processing section is good with correct `loky` backend explanation
- Row-aligned CV section is excellent — covers a subtle but important issue
- "Resampling as a Foundation" closing section provides excellent chapter-to-chapter continuity

**Issues:**

**Minor — `collect_metrics()` Output Format:**
The chapter shows:
```python
#   metric       mean       std       n
# 0   rmse   24123.45    1876.32   10
```
But the actual `TuneResults.collect_metrics()` (py_tune/tune.py:212) returns all raw per-fold metrics without aggregation — it is `show_best()` that computes means. The chapter conflates `collect_metrics()` (returns raw data) with the aggregated summary shown. This should be corrected or clarified.

**Missing: `show_best()` default `maximize`:**
The chapter calls `results.show_best("rmse")` without `maximize=False`. The actual default is `maximize=True` (py_tune/tune.py:230). For RMSE this will sort in the wrong direction. Should be `results.show_best("rmse", maximize=False)` — a subtle bug that will produce confusing output for students.

**Missing: `time_series_cv` `target` / `drop_na_target` parameters:**
The chapter has a brief callout about v0.9.1 NaN handling, but does not demonstrate the actual API:
```python
cv = time_series_cv(data, date_column="date", initial="365 days",
                    assess="30 days", target="demand_actual", drop_na_target=True)
```
Given that the NaN handling was a major v0.9.1 feature and gas demand data is a key use case, a worked example here would be valuable.

**Exercises:**
All 5 are practical and well-scoped. No issues.

**Recommendations:**
1. Fix `collect_metrics()` vs `show_best()` description (CRITICAL — inaccurate API behavior)
2. Fix `show_best("rmse")` to `show_best("rmse", maximize=False)` throughout
3. Add NaN target handling example for time series CV

---

### Chapter 11: Comparing Models with Resampling

**Rating: Good — medium gap**

**Strengths:**
- `WorkflowSet.from_cross()` thoroughly covered including dict format, mixed format
- Parallel execution with `n_jobs` and `verbose` covered
- `collect_metrics()`, `rank_results()`, `autoplot()` all present
- "Overlapping Confidence Intervals" section is excellent model selection guidance
- `preproc` legacy parameter documented

**Issues:**

**Missing: `compare_conformal()`:**
The review checklist specifically asked about `compare_conformal()`. This is a production-ready feature of WorkflowSet (py_workflowsets/workflowset.py:2157) with 50 tests passing, but it gets no mention in Chapter 11. It belongs here alongside other WorkflowSet comparison methods. Should add at minimum:
```python
comparison = wf_set.compare_conformal(test_data, alpha=0.05)
```

**Missing: Grouped Fitting Methods:**
The chapter covers `fit_resamples()` but does not mention `fit_nested()`, `fit_global()`, `fit_nested_resamples()`, or `fit_global_resamples()`. While these are more advanced, a forward pointer to Chapter 24 (Panel Data) would help students understand the full WorkflowSet surface.

**`collect_metrics()` Column Names:**
The chapter states: "The returned DataFrame has columns including `wflow_id`, `metric`, `mean`, and `std_err`." This should be verified against the actual `WorkflowSetResults.collect_metrics()` implementation (py_workflowsets/workflowset.py:2362) to confirm column names are accurate.

**`autoplot()` Description is Thin:**
"The `autoplot()` method produces a Plotly figure" — but no example output is described and no parameters are mentioned. Students won't know whether they need to call `.show()`, whether it returns a figure, or what controls the appearance.

**Exercises:**
Good set of 5. Exercise 5 ("Metric Sensitivity") is particularly good for building intuition.

**Recommendations:**
1. Add `compare_conformal()` example (medium priority — named feature of the package)
2. Add brief description of `autoplot()` parameters and what the figure shows
3. Add forward pointer to grouped fitting methods (Chapter 24)

---

### Chapter 12: Model Tuning and Overfitting

**Rating: Good — conceptually strong**

**Strengths:**
- Bias-variance tradeoff explained clearly with concrete examples
- Overfitting detection via train/test RMSE gap is well demonstrated
- `tune()` placeholder concept clearly explained
- Parameter table with common tunable params per model type is very useful
- Parameter space dictionary format thoroughly covered (range, trans, type)
- Regularization section is excellent — covers OLS/Ridge/Lasso/ElasticNet with correct parameters
- `mixture` interpretation (0=Ridge, 1=Lasso) is correct

**Issues:**

**Missing: Visual Illustration of Bias-Variance Tradeoff:**
The chapter explains the tradeoff in prose but has no visualization. A simple code example plotting training vs. test RMSE across a range of `tree_depth` values would make this concrete:
```python
# Show the U-shaped test error curve
depths = [1, 3, 5, 8, 12, 15]
for depth in depths:
    spec = boost_tree(tree_depth=depth, trees=100)
    # fit and collect train/test RMSE
```
This is the single most important concept in Chapter 12 and deserves a runnable example.

**Missing: `tune_random()` Pointer:**
Chapter 12 introduces `tune()` placeholders but does not mention `tune_random()` as the single-call convenience for random search. Since `tune_random()` is the most common entry point for students who don't want to manually build grids, it should be introduced here (even briefly) with a forward reference to Chapter 13.

**`TuneResults` description needs `collect_predictions()`:**
The chapter correctly describes `collect_metrics()`, `collect_predictions()`, and `show_best()` as the interface of the `TuneResults` object. But `collect_predictions()` is not demonstrated anywhere in chapters 12-13. Worth adding a brief example in Ch12 or Ch13.

**Exercises:**
All 5 are strong and directly reinforce the core concepts. Exercise 3 is excellent (baseline before tuning). Exercise 4 (parameter space design) is a good applied task.

**Recommendations:**
1. Add visualization of train vs. test RMSE across complexity levels (medium priority)
2. Forward-reference `tune_random()` (low priority)

---

### Chapter 13: Grid Search

**Rating: Strong — one critical API error**

**Strengths:**
- `tune_grid()` thoroughly covered with all parameter options
- `grid_regular()` and `grid_random()` both explained with correct parameters
- `tune_random()` convenience wrapper well explained
- `show_best()`, `select_best()`, `select_by_one_std_err()` all covered
- Finalization workflow (select best → create spec → refit) is correct and complete
- "When Grid Search Falls Short" section provides good transition to Chapter 14

**Issues:**

**CRITICAL — Incorrect `show_best()` Default `maximize`:**
Throughout the chapter, `show_best()` is called as:
```python
results.show_best("rmse", n=5, maximize=False)
```
This is correct, but the chapter also says: "The `maximize` parameter is critical: `maximize=False` for error metrics." Yet `TuneResults.show_best()` defaults `maximize=True` (py_tune/tune.py:230). Students who call `show_best("rmse")` without the `maximize` argument will get results sorted with the highest RMSE first, not the lowest. The default should be either fixed in code or prominently documented as a gotcha.

**`select_best()` return type:**
The chapter correctly notes that `select_best()` returns a dict. This is accurate (py_tune/tune.py:262). Good.

**`tune_random()` `method` tag:**
The chapter does not mention that `tune_random()` tags results with `method="random"` in the output. This is a minor omission but could be useful when comparing `tune_grid` vs `tune_random` results.

**Complete example uses `final_fit.extract_outputs()`:**
The final example calls:
```python
outputs, coefficients, stats = final_fit.extract_outputs()
```
This is correct and the first mention of the three-DataFrame pattern. A brief note here explaining what each DataFrame contains would be helpful (with a reference back to Chapter 6 or forward to Chapter 18).

**`grid_random()` `seed` Parameter:**
The chapter correctly shows `grid_random(param_info, size=20, seed=42)`. Verified accurate against source (py_tune/tune.py:135).

**Exercises:**
All 5 are well-designed. Exercise 4 (log scale impact) is particularly instructive. Exercise 2 (one-std-err rule) correctly demonstrates the conservatism concept.

**Recommendations:**
1. Add a warning callout about `maximize` default (CRITICAL for student experience)
2. Briefly explain `extract_outputs()` three-DataFrame pattern in the finalizing section

---

### Chapter 14: Iterative Search

**Rating: Good — two API errors**

**Strengths:**
- All 4 iterative methods covered (Bayesian, Simulated Annealing, ANOVA Racing, Win/Loss Racing)
- Good conceptual explanation of GP surrogate and acquisition functions
- Comparison table at the end is excellent
- Practical multi-method comparison code is the best example in all of chapters 9-16
- Racing methods explained clearly with burn-in concept

**Issues:**

**CRITICAL — Wrong Acquisition Function Name in Chapter:**
Chapter 14 describes acquisition functions as:
- Expected Improvement (EI)
- Probability of Improvement (PI)
- Lower Confidence Bound (LCB)

But the actual implementation in py_tune/bayes.py (line 66) uses:
```python
valid_acquisitions = ['ei', 'pi', 'ucb']
```
The third option is `ucb` (Upper Confidence Bound), not `lcb` (Lower Confidence Bound). LCB and UCB are related but different. The chapter description ("Conservative — favor points with low predicted mean plus uncertainty") is actually the UCB description with reversed terminology. This needs correction throughout:

```python
ctrl = BayesControl(acquisition="ucb", kappa=1.96)  # NOT "lcb"
```

Exercise 4 also asks to compare `"ei"`, `"pi"`, and `"lcb"` — this would raise a `ValueError` since `"lcb"` is not valid.

**API Inconsistency — `SimAnnealControl` `restart_threshold` vs `restart_after`:**
Chapter 14 uses:
```python
ctrl = SimAnnealControl(restart_threshold=5)
```
But the actual `SimAnnealControl` class (py_tune/sim_anneal.py:17) has the parameter named `restart_after`:
```python
restart_after: Optional[int] = None
```
There is no `restart_threshold` parameter. The correct usage is:
```python
ctrl = SimAnnealControl(restart_after=5)
```

**`BayesControl` default values differ from chapter:**
The chapter shows `BayesControl(n_initial=10, n_iter=40)` as an example, which is fine. But the actual defaults are `n_initial=5, n_iter=25`. This is not technically wrong (the chapter is showing custom values) but could confuse students comparing to documentation.

**Comparison table in Summary:**
The table lists `tune_random()` as "parallelizable" — verified correct against source. Good.

**Exercises:**
Exercise 4 is broken due to the LCB/UCB error described above. Exercise 1 is a good practical benchmark.

**Recommendations:**
1. Fix LCB → UCB everywhere in the chapter, including exercises (CRITICAL — code will error)
2. Fix `restart_threshold` → `restart_after` in SimAnnealControl example (CRITICAL — code will error)

---

### Chapter 15: Screening Many Models

**Rating: Good — missing key feature**

**Strengths:**
- `generate_formula_combinations()` thoroughly covered with both combination and positional modes
- `generate_recipe_grid()` demonstrated
- Screening workflow end-to-end example is complete and correct
- Interpreting screening results section (3 diagnostic questions) is excellent
- Scaling considerations section (`show_progress`, `suppress_warnings`) is practical

**Issues:**

**Missing: `leave_out_formula_vars()` alias:**
CLAUDE.md documents `leave_out_formula_vars()` as an alias for combination mode. The chapter covers `generate_formula_combinations()` but never mentions `leave_out_formula_vars()`. If students see this in code they inherit, they will be confused. Should add a brief note:
```python
# Equivalent to generate_formula_combinations() in combination mode
from py_workflowsets.formula_generator import leave_out_formula_vars
```

**Missing: `all_combinations()` helper:**
CLAUDE.md documents `all_combinations()` as a helper "to create all step combinations within a group" in recipe_generator.py. The chapter discusses `generate_recipe_grid()` but not `all_combinations()`. A brief example of how they compose would complete the picture.

**`generate_recipe_grid()` step_options interface:**
The chapter shows:
```python
step_options={"normalize": [True, False], "pca": [None, 3, 5]}
```
This interface is not immediately obvious — the keys are step names and the values are option lists, but the mapping to actual recipe step parameters is not explained. A more complete example showing what the generated recipes actually look like would help.

**Missing: Tuning within screening:**
The chapter focuses on screening fixed configurations, but does not discuss whether you can screen and tune simultaneously (e.g., use tunable parameters in the models within a WorkflowSet). This is an important practical question. A brief note that tuning within WorkflowSet is done via `tune_grid()` on individual workflows (not `fit_resamples()`) would prevent confusion.

**Exercises:**
Exercise 5 ("Feature Importance via Screening") is creative and excellent. Exercise 1 ("Formula Explosion") is a good mathematical intuition builder.

**Recommendations:**
1. Add `leave_out_formula_vars()` alias mention (low priority)
2. Explain what generated recipes look like from `generate_recipe_grid()` (medium priority)
3. Add note about tuning within WorkflowSet screening (medium priority)

---

### Chapter 16: Dimensionality Reduction

**Rating: Good — thin on depth**

**Strengths:**
- All four methods present (PCA, PLS, ICA, Kernel PCA)
- Correct API signatures verified against source (py_recipes/recipe.py:502, 2031, 2053, 2075)
- "Always normalize before PCA" callout is essential and well-placed
- PCA vs. PLS comparison section is excellent
- Comparison table at end is clean and informative
- UMAP gap note is honest and appreciated

**Issues:**

**Thin: No Variance Explained Visualization:**
The chapter mentions `threshold=0.95` for retaining 95% of variance but never shows how to examine the actual variance explained by each component. There is no example of a scree plot or cumulative variance plot. This is the most common question students have: "How many components should I use?" The chapter answers this conceptually but not operationally.

A useful addition:
```python
# After prepping, examine variance explained
prepped = rec.prep(data)
# Access PCA variance explained from prepped recipe
# Show how to create a scree plot
```

**Thin: `step_pca(num_comp=tune())`:**
The chapter shows tuning `num_comp` with `tune()` but does not show the full workflow:
```python
rec_tune = recipe(data, "y ~ .").step_pca(all_numeric_predictors(), num_comp=tune())
wf = workflow().add_recipe(rec_tune).add_model(linear_reg())
param_info = {"num_comp": {"range": (2, 20), "type": "int"}}
results = tune_grid(wf, folds, param_info=param_info, grid=5)
```
This is an important pattern (tuning recipe parameters) and deserves a complete example.

**Missing: `step_kpca` kernel parameter:**
The chapter shows `step_kpca(num_comp=3)` but does not mention the `kernel` parameter options (`'linear'`, `'poly'`, `'rbf'`, `'sigmoid'`). The default RBF kernel is appropriate but students should know other kernels exist.

**ICA section is thin:**
ICA gets 10 lines and no comparison example. The "useful in specific domains" list (audio separation, finance, sensors) is good but a brief code example showing ICA vs. PCA on a simple dataset would help.

**Missing: `step_pls` with context-aware selectors:**
The chapter shows:
```python
.step_pls(all_numeric_predictors(), outcome="y", num_comp=3)
```
This is correct. But the chapter should note that when using context-aware selectors like `all_numeric_predictors()`, the outcome is automatically excluded, making the `outcome` parameter primarily for labeling rather than exclusion logic.

**Exercises:**
Good set of 5. Exercise 3 (normalization impact) is essential. Exercise 5 (Kernel PCA on nonlinear data) is ambitious but achievable. Exercise 4 (method screening) is exactly the right way to do empirical comparison.

**Recommendations:**
1. Add scree plot / variance explained visualization example (medium priority)
2. Complete the `num_comp=tune()` example with full workflow (medium priority)
3. Mention `step_kpca` kernel options (low priority)
4. Expand ICA section with a minimal working example (low priority)

---

## Cross-Cutting Issues for Chapters 9-16

### Issue 1: `show_best()` `maximize` Default is a Foot-Gun (HIGH PRIORITY)

The default `maximize=True` in `TuneResults.show_best()` means that calling `results.show_best("rmse")` without `maximize=False` returns the worst results, not the best. This affects Chapter 10, 12, 13, and 14. A standardized callout box should appear early in Chapter 10 explaining this, and all examples should pass `maximize=False` explicitly.

**Suggestion:** Add a "py-tidymodels Gotcha" callout in Chapter 10 or 12:
> Always pass `maximize=False` for error metrics (RMSE, MAE) and `maximize=True` for performance metrics (R-squared). The default is `maximize=True`.

### Issue 2: Progression from Chapters 9 → 10 Needs Bridging

Chapter 9 shows how to compute metrics on a single test set. Chapter 10 introduces CV. But there is no explicit bridge saying "the metrics from Chapter 9 are unreliable because they come from one split — here is why." The motivation for moving from Chapter 9 to Chapter 10 could be stronger. Adding a 1-2 paragraph "Why One Test Set Is Not Enough" section at the start of Chapter 10 (before "The Problem with a Single Split") would help.

Chapter 10 already has "The Problem with a Single Split" which partly covers this — consider strengthening it with a concrete example showing RMSE variance across different random seeds.

### Issue 3: No Chapter Summary Table Across 9-16

After 8 chapters of evaluation and tuning content, a reader has seen a large number of functions. A summary reference table listing all functions across these chapters (grouped by purpose) would be valuable either as a standalone appendix or at the end of Chapter 16. This is a "chapter map" issue that several R textbooks handle with a reference card.

### Issue 4: The `per_group_prep` Default Difference

CLAUDE.md documents that `Workflow.fit_nested()` defaults `per_group_prep=True` while `WorkflowSet.fit_nested()` defaults `per_group_prep=False`. This is mentioned in CLAUDE.md but not in Chapter 11 or 15. This could lead to subtle result differences that confuse students. Should be documented in Chapter 11 as a callout.

---

## Priority Matrix

| Issue | Chapter | Priority | Type |
|-------|---------|----------|------|
| LCB → UCB acquisition function name | 14 | CRITICAL | Bug (code errors) |
| `restart_threshold` → `restart_after` | 14 | CRITICAL | Bug (code errors) |
| AIC/BIC/HQIC require `n_params` arg | 9 | CRITICAL | Bug (code errors) |
| `show_best()` `maximize` default throughout | 10, 12, 13, 14 | HIGH | Bug (wrong results) |
| `collect_metrics()` vs `show_best()` aggregation | 10 | HIGH | Inaccuracy |
| `compare_conformal()` missing | 11 | MEDIUM | Feature gap |
| Bias-variance visualization | 12 | MEDIUM | Enrichment |
| Scree plot for PCA component selection | 16 | MEDIUM | Enrichment |
| `num_comp=tune()` complete example | 16 | MEDIUM | Enrichment |
| `generate_recipe_grid()` output explanation | 15 | MEDIUM | Clarity |
| Tuning within WorkflowSet screening | 15 | MEDIUM | Clarity |
| `leave_out_formula_vars()` alias | 15 | LOW | Completeness |
| `step_kpca` kernel parameter options | 16 | LOW | Completeness |
| ICA expanded example | 16 | LOW | Enrichment |
| `per_group_prep` default difference | 11 | LOW | Gotcha warning |

---

## Positive Highlights Worth Preserving

1. **Chapter 9, "Choosing the Right Metric" section** — decision framework is excellent, should be preserved verbatim
2. **Chapter 10, "Row-Aligned CV Metrics" section** — rare documentation of an important subtle behavior
3. **Chapter 10, "Resampling as a Foundation" closing** — excellent continuity bridge
4. **Chapter 12, regularization table** — the model/parameter/controls table is highly useful
5. **Chapter 14, multi-method comparison example** — the practical comparison block is the best code in these 8 chapters
6. **Chapter 14, summary comparison table** — grid/random/bayes/sa/race comparison is excellent
7. **Chapter 11, overlapping CI interpretation** — parsimony principle well stated
8. **Chapter 15, three diagnostic questions for screening results** — practical and memorable
9. **Chapter 16, PCA vs. PLS comparison** — clear and accurate explanation of when each is preferred

---

## Completeness Checklist

| Feature | Coverage | Notes |
|---------|----------|-------|
| All 25 predictive metrics | Partial | ~10 demonstrated, others only listed |
| 4 diagnostic tests | Complete | All 4 present |
| CRPS, pinball_loss | Complete | Both present, flagged as extras |
| AIC, BIC, HQIC | Present but broken | Missing `n_params` arg |
| `metric_set()` | Complete | Correct column names |
| `vfold_cv()` + repeats | Complete | |
| Time series CV (all params) | Complete | |
| Nested CV + Global CV | Complete | |
| `fit_resamples()` + n_jobs | Complete | |
| Row-aligned CV | Complete | |
| `WorkflowSet.from_cross()` | Complete | |
| `collect_metrics()` + `rank_results()` | Present | Column names need verification |
| `autoplot()` | Present but thin | No parameters described |
| `compare_conformal()` | Missing | Should be in Ch11 |
| `tune()` placeholder | Complete | |
| Parameter space dict format | Complete | |
| `tune_grid()` + `grid_regular/random` | Complete | |
| `tune_random()` | Complete | |
| `show_best/select_best/select_by_1se` | Complete | But `maximize` default is wrong |
| Finalization workflow | Complete | |
| `tune_bayes()` + BayesControl | Present but has UCB/LCB error | |
| `tune_sim_anneal()` + SimAnnealControl | Present but has `restart_threshold` error | |
| `tune_race_anova()` + RaceControl | Complete | |
| `tune_race_win_loss()` | Complete | |
| `generate_formula_combinations()` (combination mode) | Complete | |
| `generate_formula_combinations()` (positional mode) | Complete | |
| `leave_out_formula_vars()` alias | Missing | |
| `generate_recipe_grid()` | Present but thin | |
| `all_combinations()` helper | Missing | |
| `step_pca()` + threshold | Complete | |
| `step_pls()` with outcome | Complete | |
| `step_ica()` | Present but thin | |
| `step_kpca()` | Present, kernel param missing | |
| Variance explained visualization | Missing | |
| `num_comp=tune()` full example | Partial | |
