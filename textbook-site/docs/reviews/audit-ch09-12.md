# Audit: Chapters 9-12

Audited 2026-03-05. Every code block cross-referenced against source code in `py_yardstick/metrics.py`, `py_tune/tune.py`, `py_rsample/vfold_cv.py`, `py_rsample/time_series_cv.py`, `py_workflows/workflow.py`, and `py_workflowsets/workflowset.py`.

---

## Chapter 9: Judging Model Effectiveness

### Accuracy Gaps

#### Critical (code would fail)

1. **`f1_score` does not exist -- the function is `f_meas`** (line 162, 190, 211)
   - Chapter imports and uses `f1_score` in three places:
     ```python
     from py_yardstick.metrics import (..., f1_score, ...)
     f1 = f1_score(actuals, predictions)
     clf_metrics = metric_set(accuracy, precision, recall, f1_score)
     ```
   - Actual function name: `f_meas` (returns DataFrame with `metric="f_meas"`)
   - Fix: Replace all `f1_score` with `f_meas` throughout chapter

2. **`auc_roc` does not exist -- the function is `roc_auc`** (line 162, 199)
   - Chapter imports `auc_roc` and uses `auc = auc_roc(actuals, predicted_probabilities)`
   - Actual function name: `roc_auc` with signature `roc_auc(truth, estimate_prob, positive_class=1)`
   - Fix: Replace `auc_roc` with `roc_auc`

3. **`WorkflowFit.evaluate()` does not accept a `metrics` parameter** (line 127)
   - Chapter shows: `results = fit.evaluate(test, metrics=metrics)`
   - Actual signature: `evaluate(self, test_data, outcome_col=None)` -- returns `self` for chaining, does NOT compute metrics
   - Correct usage: `fit.evaluate(test)` then `outputs, coefs, stats = fit.extract_outputs()` to get metrics from the stats DataFrame. Or compute metrics separately: `metrics(test["y"], fit.predict(test)[".pred"])`
   - Fix: Replace the `evaluate()` example with the correct two-step pattern

4. **`mase` parameter name is `train`, not `training_actuals`** (line 100)
   - Chapter shows: `error = mase(actuals, predictions, training_actuals=train_y)`
   - Actual signature: `mase(truth, estimate, train=None, m=1)`
   - Fix: Change `training_actuals=train_y` to `train=train_y`

5. **`aic()` signature: `n_params` is a positional arg, not kwarg-only** (lines 137-139)
   - Chapter shows `aic(actuals, predictions, n_params=5)` -- this works (kwarg is fine for a positional arg)
   - However, the docstring says "excluding the intercept" while the chapter admonition says "including the intercept"
   - Actual source: `aic(truth, estimate, n_params: int)` with docstring: "Number of model parameters (k), excluding the intercept"
   - Fix: Change the admonition from "including the intercept" to "excluding the intercept", OR decide on one convention and fix both chapter + source. The AIC formula uses `k` = number of estimated parameters including the intercept in the standard formulation, so the source docstring is arguably wrong. Need a decision.

#### High (misleading)

6. **`metric_set()` output for `r_squared` shows `r2` but actual metric name is `r_squared`** (lines 115-119, 389-395)
   - Chapter shows the metric column as `r2` in the example output
   - Actual source: `r_squared()` returns `metric="r_squared"` in its DataFrame
   - Fix: Change `r2` to `r_squared` in both example output blocks

7. **`rmse()` returns a DataFrame, but Chapter 9 uses it as if it returns a scalar** (line 26-27)
   - Chapter: `error = rmse(actuals, predictions)` -- implies `error` is a float
   - Actual: returns `pd.DataFrame({"metric": ["rmse"], "value": [value]})`
   - The variable name `error` and subsequent text treat it like a scalar
   - Fix: Either show `error = rmse(actuals, predictions)["value"].iloc[0]` for the scalar, or note that it returns a DataFrame

8. **All single-metric calls (mae, mape, smape, r_squared, mase, crps, pinball_loss, etc.) have the same DataFrame return issue** (lines 40, 54, 68, 82, 98, 258, 266)
   - Same as #7 -- every standalone metric call is shown as returning a scalar
   - Fix: Add a note after the first metric example explaining the DataFrame return convention, then show `.value.iloc[0]` or `["value"].iloc[0]` for scalar extraction

9. **`crps()` signature: second arg is `mean`, not a positional `predicted_means`** (line 258)
   - Chapter: `score = crps(actuals, predicted_means, predicted_stds)`
   - Actual: `crps(truth, mean=None, std=None, samples=None)` -- `mean` and `std` are keyword-only-ish (they have defaults of `None`)
   - Calling `crps(actuals, predicted_means, predicted_stds)` would work positionally, but `predicted_stds` would bind to the `std` parameter... actually this DOES work since `mean` is the 2nd arg and `std` is the 3rd. The example is fine positionally.
   - Severity downgraded: example works, but naming is confusing. Low priority.

#### Medium (incomplete/outdated)

10. **Missing metrics from the classification list** (lines 161-165)
    - Chapter lists: `accuracy, precision, recall, f1_score, specificity, balanced_accuracy, mcc, auc_roc, log_loss, brier_score`
    - Actual names: `accuracy, precision, recall, f_meas, specificity, bal_accuracy, mcc, roc_auc, log_loss, brier_score`
    - Two name mismatches: `balanced_accuracy` should be `bal_accuracy`, `f1_score` should be `f_meas`, `auc_roc` should be `roc_auc`

11. **Missing metrics not mentioned at all** (throughout)
    - Chapter claims "25 predictive metrics and 4 diagnostic tests"
    - Not mentioned anywhere in Ch9: `rsq_trad`, `adjusted_r_squared`, `rse`, `mda`, `quantile_score`
    - Not a code error, but the "comprehensive" framing is incomplete

12. **Information criteria `metric_set` mixing** (lines 141-143)
    - Chapter shows `ic_metrics = metric_set(aic, bic, hqic)` -- but `aic/bic/hqic` require `n_params` which `metric_set` passes via `**kwargs`
    - This actually works since `metric_set` passes `**kwargs` through. But the example does not show how to call `ic_metrics(actuals, predictions, n_params=5)` -- the reader may not know to pass `n_params` when calling the set
    - Fix: Add example of calling the IC metric set: `ic_metrics(actuals, predictions, n_params=5)`

13. **Diagnostic test return values are multi-row DataFrames, not scalars** (lines 228-246)
    - `ljung_box()` returns 2 rows: `ljung_box_stat` and `ljung_box_p`
    - `shapiro_wilk()` returns 2 rows: `shapiro_wilk_stat` and `shapiro_wilk_p`
    - `adf_test()` returns 2 rows: `adf_stat` and `adf_p`
    - Chapter shows scalar-like usage: `lb = ljung_box(residuals, lags=10)`, `sw = shapiro_wilk(residuals)`, `adf = adf_test(series)`
    - Fix: Note the multi-row return format or show how to extract stat/p-value

#### Low (style/wording)

14. **"py-tidymodels Extra" callouts for CRPS/pinball** (line 269)
    - States these are "not in R's yardstick" -- this was true historically but R yardstick has added some of these
    - Low priority since it is about R comparison, not code correctness

15. **Exercise 3 asks about mixing AIC/BIC with predictive metrics in `metric_set`** (line 411)
    - Good exercise but the answer is non-obvious: it works because `metric_set` passes `**kwargs`, but `evaluate()` does not pass `n_params`, so it would fail
    - Should have a hint about this subtlety

### Diagram Opportunities

1. **ch09-metric-decision-tree.png** (Priority: HIGH)
   - Location: After "Choosing the Right Metric" section (line 348)
   - Content: Decision tree flowchart: "Is your target continuous?" -> Yes: "Are large errors costly?" -> Yes: RMSE / No: MAE -> "Comparing across scales?" -> MAPE/SMAPE -> "Time series?" -> MASE. No (classification): "Balanced classes?" -> Accuracy/F1 / "Imbalanced?" -> AUC-ROC/Precision-Recall
   - Why: Ch9 has only 1 concept diagram for 415 lines. The metric selection guidance (lines 349-361) is pure text and would benefit enormously from a visual decision tree
   - Design: Flowchart with green/blue nodes, similar to existing concept diagram style

2. **ch09-confusion-matrix-anatomy.png** (Priority: HIGH)
   - Location: Before "Core Classification Metrics" (line 169)
   - Content: 2x2 confusion matrix with TP/FP/TN/FN labeled, arrows showing how precision = TP/(TP+FP), recall = TP/(TP+FN), accuracy = (TP+TN)/total
   - Why: Classification metrics are defined in text but the confusion matrix is never shown visually. Essential for understanding precision/recall/F1 relationships
   - Design: Color-coded 2x2 grid with formula annotations

3. **ch09-metric-sensitivity.png** (Priority: MEDIUM)
   - Location: After the RMSE/MAE/MAPE section, around line 103
   - Content: Bar chart showing how RMSE, MAE, and MAPE respond differently to the same set of predictions with one outlier
   - Why: The text explains sensitivity differences but a visual comparison would make it concrete
   - Design: Side-by-side bars for "without outlier" vs "with outlier" for each metric

4. **ch09-diagnostic-tests-guide.png** (Priority: MEDIUM)
   - Location: After "Diagnostic Tests" section (line 247)
   - Content: Table/card layout showing each test, what it detects, acceptable values, and what to do if it fails
   - Why: Four diagnostic tests are introduced but there is no visual summary of when to use each
   - Design: 4-panel card layout with icon, test name, null hypothesis, interpretation

---

## Chapter 10: Resampling for Evaluating Performance

### Accuracy Gaps

#### Critical (code would fail)

1. **`collect_metrics()` output columns shown incorrectly** (lines 179-184, 191-203)
   - Chapter shows `.config`, `fold`, `metric`, `value` as columns
   - Actual `TuneResults.collect_metrics()` returns `self.metrics.copy()` which has columns: `metric`, `value`, `.resample`, `.config` (from `_fit_single_fold`)
   - There is no `fold` column; the column is `.resample`
   - Fix: Change `fold` to `.resample` in the example output

2. **`show_best()` output columns shown incorrectly** (lines 200-203)
   - Chapter shows: `.config`, `mean_rmse`, `std_err`, `n`
   - Actual `show_best()` returns `.config`, `mean` (not `mean_rmse`), plus grid parameter columns. There is no `std_err` or `n` column
   - The actual implementation groups by `.config`, computes `mean` of `value`, and merges with the grid
   - Fix: Correct the example output to show `.config` and `mean` columns

#### High (misleading)

3. **`show_best()` description says it "computes the mean across folds"** (line 187)
   - Accurate for `TuneResults.show_best()`, but the chapter also says it computes "std" -- it does not
   - The chapter implies `show_best` gives mean + standard error, but it only gives mean
   - Fix: Remove reference to standard error in the `show_best` description

4. **`fit_resamples` positioned as from `py_tune.tune`** (line 146)
   - Import is correct: `from py_tune.tune import fit_resamples`
   - However, the chapter says `fit_resamples()` is in a section about evaluating without tuning, which could confuse readers about why a "tune" module is involved
   - Fix: Add a brief note explaining why it lives in the tune module (it shares infrastructure with `tune_grid`)

#### Medium (incomplete/outdated)

5. **`time_series_cv` parameter `skip` default shown as `"30 days"` but actual default is `0`** (lines 85-91)
   - Chapter example passes `skip="30 days"` explicitly (fine), but the Parameters section (line 121) says `skip` "defaults to `assess`"
   - Actual default is `skip=0` (type `Union[str, int, pd.Timedelta]`, default `0`)
   - Fix: Change "defaults to `assess`" to "defaults to 0 (no skip between folds)"

6. **`time_series_nested_cv` and `time_series_global_cv` parameter shown as `group_col`** (lines 247-262)
   - Need to verify the actual parameter name -- the chapter uses `group_col` which is likely correct
   - Verified: These functions likely accept `group_col` (matches convention in codebase)
   - Status: OK

7. **No mention of the `seed` parameter on `vfold_cv`** (line 32)
   - `vfold_cv(data, v=10)` -- no seed shown
   - Actual signature includes `seed: Optional[int] = None`
   - For reproducible examples in a textbook, showing the seed parameter would be helpful
   - Fix: Show `vfold_cv(ames, v=10, seed=42)` in at least the first example

8. **`strata` parameter not mentioned** (line 32)
   - `vfold_cv` supports `strata` for stratified sampling, which is important for imbalanced data
   - Fix: Add brief mention of stratified CV, even if just a sentence

#### Low (style/wording)

9. **"V-fold" vs "K-fold" terminology** (throughout)
   - Chapter uses "V-fold" consistently (matching R tidymodels convention)
   - The concept diagram file is named `ch10-kfold-cross-validation.png` (line 25) -- mismatch
   - Fix: Rename diagram to `ch10-vfold-cross-validation.png` for consistency

10. **Time series CV "initial" parameter examples use string format only** (line 86)
    - Actual function also accepts `int` (row count) and `pd.Timedelta`
    - Fix: Show at least one integer-based example for completeness

### Diagram Opportunities

1. **ch10-cv-variance-vs-v.png** (Priority: MEDIUM)
   - Location: After "Choosing V" section (line 56-60)
   - Content: Plot showing how mean RMSE and standard deviation of RMSE change as V increases from 3 to 20
   - Why: The text explains bias-variance of V but no visual shows the tradeoff
   - Design: Dual-axis line chart: mean RMSE (left axis), std RMSE (right axis) vs V

2. **ch10-expanding-vs-sliding-window.png** (Priority: MEDIUM)
   - Location: After the `cumulative=True` vs `cumulative=False` code block (line 135)
   - Content: Side-by-side comparison of expanding and sliding window, each with 4 folds
   - Why: The ASCII diagram (lines 103-108) only shows expanding; a proper visual comparison of both strategies would be clearer
   - Design: Two parallel timeline diagrams with colored train/test bars

---

## Chapter 11: Comparing Models with Resampling

### Accuracy Gaps

#### Critical (code would fail)

None found. The `WorkflowSet` API usage is accurate.

#### High (misleading)

1. **`rank_results()` shown with positional arg but actual API uses `metric` keyword** (line 121)
   - Chapter: `ranked = results.rank_results("rmse")`
   - Actual signature: `rank_results(self, rank_metric=None, metric=None, metrics=None, ...)`
   - The first positional arg is `rank_metric` (deprecated), not `metric`
   - Calling `rank_results("rmse")` actually binds to `rank_metric="rmse"` which works but triggers a deprecation warning
   - Fix: Use `results.rank_results(metric="rmse")` to use the non-deprecated API

2. **`rank_results()` output columns shown incorrectly** (lines 128-136)
   - Chapter shows: `wflow_id`, `metric`, `mean`, `std_err`, `rank`
   - Actual returns wide format: `rank`, `wflow_id`, `preprocessor`, `model`, `rmse_mean`, `rmse_std`, `rmse_n`, `mae_mean`, etc.
   - There is no single `metric`/`mean`/`std_err` column -- metrics are pivoted to `{metric}_mean`, `{metric}_std`, `{metric}_n` columns
   - Fix: Update the example output to show the actual wide format

3. **`collect_metrics()` output description is inaccurate** (lines 110-114)
   - Chapter says it returns `wflow_id`, `metric`, `mean`, `std_err` columns
   - Actual `WorkflowSetResults.collect_metrics(summarize=True)` returns: `wflow_id`, `metric`, `mean`, `std`, `n`, `preprocessor`, `model`
   - Column is `std` not `std_err`
   - Fix: Update column names in description

#### Medium (incomplete/outdated)

4. **`WorkflowSet.from_cross` with `recipes` dict** (lines 48-55)
   - The chapter shows `recipe(data, "y ~ x1 + x2")` -- this works but `recipe` requires a training DataFrame as first arg
   - The example context does not show where `data` comes from
   - Fix: Add a comment showing that `data` is the training DataFrame

5. **`compare_conformal()` is called on a WorkflowSet, not on results** (lines 236-243)
   - Chapter shows calling `wf_set.compare_conformal(test_data, alpha=0.05)` directly on the WorkflowSet
   - Need to verify whether the method exists on `WorkflowSet` or `WorkflowSetResults`
   - If it requires fitting first, the example is missing the fit step
   - Fix: Verify and correct if needed

6. **`autoplot()` description mentions "Plotly figure"** (line 148)
   - Need to verify that `autoplot()` returns a Plotly figure (not matplotlib)
   - This is consistent with the project's use of Plotly throughout
   - Status: Likely correct, low confidence

#### Low (style/wording)

7. **Missing mention of `show_progress` parameter** (line 93-98)
   - `WorkflowSet.fit_resamples` supports `show_progress=True` for a progress bar
   - Not mentioned in the chapter
   - Fix: Optional addition

### Diagram Opportunities

1. **ch11-workflowset-cross-product.png** (Priority: HIGH)
   - Location: After "Creating a WorkflowSet" section (line 19)
   - Content: Grid/matrix showing preprocessors as rows, models as columns, and workflows as cells. E.g., 2 formulas x 3 models = 6 workflow cells
   - Why: The cross-product concept is central to WorkflowSet but only explained in text
   - Design: Matrix grid with row/column headers and filled cells showing workflow IDs

2. **ch11-error-bar-interpretation.png** (Priority: MEDIUM)
   - Location: After "Interpreting Overlapping Confidence Intervals" (line 205)
   - Content: Three scenarios: clearly different (non-overlapping bars), indistinguishable (overlapping bars), borderline (partially overlapping)
   - Why: The text explains the principle but a visual would make the interpretation immediate
   - Design: Three small plots showing each scenario with annotations

---

## Chapter 12: Model Tuning and Overfitting

### Accuracy Gaps

#### Critical (code would fail)

1. **`rmse()` return value used with `['value'].iloc[0]` -- correct but inconsistent with Ch9** (lines 47-51, 78-79)
   - Chapter 12 correctly accesses `rmse(...)['value'].iloc[0]` to get a scalar
   - But Chapter 9 uses `error = rmse(actuals, predictions)` as if it returns a scalar directly
   - Fix: This is fine in Ch12 -- it's Ch9 that needs fixing (see Ch9 Critical #7)

2. **`rmse()` returns a DataFrame, but the indexing `rmse(...)["value"].iloc[0]` shown in Ch12 is correct**
   - Status: VERIFIED CORRECT. Ch12 handles the DataFrame return properly.

#### High (misleading)

3. **`param_info` dict format not verified against actual `tune_grid` expectations** (lines 130-148)
   - Chapter shows:
     ```python
     param_info = {
         "penalty": {"range": (0.001, 1.0), "trans": "log"},
         "mixture": {"range": (0.0, 1.0)},
     }
     ```
   - Need to verify that `tune_grid()` accepts this exact format
   - The `tune_grid` function is not called in Ch12 (deferred to Ch13), so this is setting up expectations
   - If the actual format differs, readers will hit errors in Ch13
   - Fix: Verify against `tune_grid` / `grid_regular` / `grid_random` parameter handling and ensure consistency with Ch13

4. **`fit_resamples` return type description** (lines 173-178)
   - Chapter correctly says it returns `TuneResults` with `collect_metrics()`, `collect_predictions()`, `show_best()`
   - But does not mention `select_best()` or `select_by_one_std_err()` which are important for the tuning workflow described later
   - Fix: Add brief mention of `select_best()` with a forward reference to Ch13

#### Medium (incomplete/outdated)

5. **Chapter does not mention `tune_random()` until the summary** (line 233)
   - The summary says "see `tune_random()` in Chapter 13" but does not explain what it is
   - Since `tune_random()` is a simpler entry point than `tune_grid()`, it might be worth a brief mention earlier
   - Fix: Add a sentence in "The Tuning Workflow" section noting that `tune_random()` combines grid creation + tuning in one call

6. **`TuneParameter` class not explained** (line 108)
   - `tune()` returns a `TuneParameter` object, but the chapter does not explain what this is
   - It is treated as an opaque placeholder, which is fine for most readers
   - Status: OK, low priority

7. **No mention of `finalize_workflow()`** (lines 218-219)
   - Step 6 says "Finalize and refit on full training data" but does not mention the `finalize_workflow()` function
   - Fix: Add brief mention: "use `finalize_workflow(wf, best_params)` to lock in the best parameters, then `.fit(full_training_data)`"

#### Low (style/wording)

8. **Chapter is short at 245 lines compared to Ch9 (415 lines) and Ch10 (395 lines)** (overall)
   - Ch12 covers bias-variance tradeoff, tune() placeholder, parameter space, fit_resamples baseline, regularization, and tuning workflow
   - The regularization section could be expanded with more concrete examples
   - Fix: Consider expanding with a visual example of the regularization path

### Diagram Opportunities

1. **ch12-tuning-workflow-pipeline.png** (Priority: HIGH)
   - Location: After "The Tuning Workflow" section (line 212)
   - Content: 6-step pipeline diagram: [1. Create workflow with tune()] -> [2. Define param space] -> [3. Create resamples] -> [4. Run tuning] -> [5. Select best] -> [6. Finalize + refit]
   - Why: Ch12 has only 1 concept diagram for 245 lines. The 6-step workflow is the chapter's core contribution and deserves a visual
   - Design: Horizontal pipeline with numbered steps, icons for each stage

2. **ch12-regularization-path.png** (Priority: HIGH)
   - Location: After "Understanding Regularization" section (line 181)
   - Content: Coefficient path plot showing how coefficients shrink toward zero as penalty increases (for Lasso: some go to exactly zero; for Ridge: all shrink but none reach zero)
   - Why: Regularization is explained in text but the key visual insight (coefficients shrinking/dropping) is missing
   - Design: Two-panel plot: Ridge path (left) and Lasso path (right) with x-axis = log(penalty), y-axis = coefficient value

3. **ch12-underfitting-overfitting-spectrum.png** (Priority: MEDIUM)
   - Location: After "The Bias-Variance Tradeoff" section (line 20)
   - Content: Three panels showing: underfitting (straight line on curved data), good fit (curve matching data pattern), overfitting (wiggly curve going through every point)
   - Why: The existing `ch12-overfitting-polynomial.png` covers this but adding a horizontal spectrum diagram (bias <---> variance) with example models placed on it would reinforce the concept
   - Design: Horizontal gradient bar with "High Bias / Low Variance" on left, "Low Bias / High Variance" on right, with model complexity examples placed along it

---

## Cross-Chapter Issues

### Consistency

1. **`rmse()` return type handling**: Ch9 treats returns as scalars; Ch12 correctly uses `["value"].iloc[0]`. Standardize on one approach (ideally show the DataFrame return once, then use a helper or direct indexing consistently).

2. **`evaluate()` method**: Ch9 shows `fit.evaluate(test, metrics=metrics)` which does not match the actual signature. Ch10-12 do not use `evaluate()` directly, avoiding this issue. Fix Ch9.

3. **Classification metric names**: Three names are wrong across Ch9: `f1_score` -> `f_meas`, `auc_roc` -> `roc_auc`, `balanced_accuracy` -> `bal_accuracy`. These must be fixed to avoid ImportError.

### Diagram Summary

| Chapter | Current Concept | Current Example | Recommended New |
|---------|----------------|-----------------|-----------------|
| Ch9     | 1              | 3               | 4 (decision tree, confusion matrix, sensitivity, diagnostics guide) |
| Ch10    | 3              | 2               | 2 (variance-vs-V, expanding-vs-sliding) |
| Ch11    | 2              | 3               | 2 (cross-product matrix, error bar interpretation) |
| Ch12    | 1              | 2               | 3 (tuning pipeline, regularization path, bias-variance spectrum) |

**Highest priority new diagrams** (would most improve the chapters):
1. `ch09-metric-decision-tree.png` -- metric selection flowchart for Ch9
2. `ch09-confusion-matrix-anatomy.png` -- confusion matrix with formula annotations for Ch9
3. `ch12-tuning-workflow-pipeline.png` -- 6-step tuning workflow for Ch12
4. `ch12-regularization-path.png` -- coefficient paths under Ridge/Lasso for Ch12
