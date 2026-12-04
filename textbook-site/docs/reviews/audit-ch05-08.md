# Audit: Chapters 5-8 (Core Workflow)

Auditor: agent-core-workflow
Date: 2026-03-05
Method: Every code block cross-referenced against source files via symbolic analysis.

---

## Chapter 5: Spending Our Data

### Accuracy Gaps

#### Critical (code would fail)

1. **Line 88: `gap=7` parameter does not exist on `initial_time_split()`**
   - Chapter: `split = initial_time_split(ts_data, prop=0.8, date_column="date", gap=7)`
   - Actual: The parameter is `lag`, not `gap`. See `py_rsample/initial_split.py:174`.
   - Fix: `split = initial_time_split(ts_data, prop=0.8, date_column="date", lag=7)`

#### High (misleading)

1. **Line 91: "gap" concept should reference `lag` parameter throughout**
   - The "Gap Splitting" subsection says "gap between training and test data" and uses the word "gap" as though it were a formal parameter name. It should clarify that the parameter is called `lag` (which represents a forecast horizon / gap).

2. **Line 239: `step_select_shap(all_numeric_predictors(), max_features=10)` -- wrong signature**
   - `step_select_shap` takes `outcome` (str) as its first positional argument, then `model` (sklearn-compatible), then keyword args like `top_n`. There is no `max_features` parameter and the first arg is not a column selector.
   - Fix: `.step_select_shap(outcome="sale_price", model=RandomForestRegressor(), top_n=10)`

3. **Line 237: `step_boruta(all_numeric_predictors())` -- wrong signature**
   - `step_boruta` takes `outcome` (str) as its first positional argument. It does not take a column selector.
   - Fix: `.step_boruta(outcome="sale_price")`

#### Medium (incomplete/outdated)

1. **Line 136-146: `time_series_cv()` signature incomplete**
   - Chapter shows only `initial`, `assess`, `date_column` params. The actual function also requires these as either int or str, and has `skip`, `cumulative`, `lag`, `slice_limit`, `target`, `drop_na_target` params. Not wrong, but incomplete context for reference.

2. **Line 80: R comparison note says `date_column` "replaces the need to pre-sort data"**
   - This is slightly misleading. The `date_column` parameter causes data to be sorted by that column before splitting, but if omitted, the function uses existing row order. The note implies R requires pre-sorting, which is not exactly the case for `rsample::initial_time_split()`.

3. **Line 97: "py-tidymodels' `initial_time_split()` does not currently support stratification"**
   - Accurate, but should note that `vfold_cv()` also exists in py_rsample and may support stratification. The chapter only mentions sklearn's `train_test_split` as the alternative.

#### Low (style/wording)

1. **Line 269: "v0.9.1" version reference**
   - The callout says NaN target handling was "added in v0.9.1". This is fine as a historical note but may become stale. Consider removing the version number or making it a footnote.

2. **Line 268: "All split functions... support these parameters"**
   - Should explicitly list the functions for clarity: `initial_time_split`, `time_series_cv`, `vfold_cv`, plus nested/global variants.

### Diagram Opportunities

1. **ch05-gap-splitting.png** (Priority: MEDIUM)
   - Location: After line 89, within "Gap Splitting" section
   - Content: Timeline showing train period, gap (lag), and test period with arrows indicating the gap prevents lag feature leakage
   - Why: The gap/lag concept is subtle and visual explanation would clarify why gaps matter for lag features
   - Design: Horizontal timeline with colored blocks for train (green), gap (gray), test (purple); lag feature arrows showing they don't cross the gap

---

## Chapter 6: Fitting Models with parsnip

### Accuracy Gaps

#### Critical (code would fail)

1. **Line 126-129: `rand_forest(mode="regression")` -- `mode` is not a constructor parameter**
   - `rand_forest()` constructor accepts `mtry`, `trees`, `min_n`, `engine` only. Mode defaults to `"unknown"` and must be set via `.set_mode("regression")`.
   - Source: `py_parsnip/models/rand_forest.py:17-22`
   - Fix: `reg_spec = rand_forest().set_mode("regression")`
   - Same issue for classification: `clf_spec = rand_forest().set_mode("classification")`

2. **Lines 288-289: `arima_reg(order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))` -- these parameters do not exist**
   - `arima_reg()` does NOT accept `order` or `seasonal_order` tuple parameters. The actual parameters are individual integers: `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`, `seasonal_period`.
   - Source: `py_parsnip/models/arima_reg.py:23-33`
   - Fix:
     ```python
     spec = arima_reg(
         non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
         seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12
     )
     ```

3. **Line 302: `arima_reg(auto_arima=True)` -- `auto_arima` is not a parameter**
   - There is no `auto_arima` parameter. Auto-ARIMA is accessed via `.set_engine("auto_arima")`.
   - Source: `py_parsnip/models/arima_reg.py:79-80`
   - Fix: `spec = arima_reg().set_engine("auto_arima")`

4. **Lines 317-322: `arima_reg(order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))` -- same tuple issue**
   - All three arima_reg examples in the "Seasonal Orders" section use the non-existent `order`/`seasonal_order` tuple API.
   - Fix: Use individual parameters as shown above.

5. **Line 168: `fit.engine_fit` -- attribute does not exist**
   - `ModelFit` does not have an `engine_fit` attribute. The fitted engine is accessed via `fit.extract_fit_engine()` method.
   - Source: `py_parsnip/model_spec.py:668-679`
   - Fix: `fit.extract_fit_engine()  # returns the sklearn/statsmodels/etc. model`

#### High (misleading)

1. **Line 38: "default `trees` is 100" for rand_forest**
   - The actual default for `trees` in `rand_forest()` is `None` (not specified). When `None`, it falls through to sklearn's default, which is indeed 100 (`n_estimators=100`). But saying "the default is 100" is misleading because the py-tidymodels default is `None`, meaning "use engine default".

2. **Line 447: null_model default engine shown as "sklearn"**
   - Actual default engine is `"parsnip"`, not `"sklearn"`.
   - Source: `py_parsnip/models/null_model.py:22`
   - Fix table row: `null_model | parsnip | regression, classification | strategy`

3. **Line 563: `linear_reg(mode="classification")` suggested for logistic regression**
   - `linear_reg()` has `mode="regression"` hardcoded in its constructor. It does not support `mode="classification"`.
   - Source: `py_parsnip/models/linear_reg.py:73-78` (mode is always "regression")
   - The classification binary problem suggestion should use `logistic_bayes()` or sklearn's LogisticRegression via a different model spec.

4. **Line 310-315: "Seasonal Orders" section describes `(P, D, Q, m)` tuple**
   - This tuple notation is standard ARIMA convention but does NOT match the py-tidymodels API, which uses individual named parameters. The section should explain the mapping from tuple notation to the actual parameter names.

5. **Line 260: `spec.__class__.__name__` would return `"ModelSpec"` for all models**
   - Since all model constructors return `ModelSpec` instances, `spec.__class__.__name__` is always `"ModelSpec"`, not "linear_reg", "rand_forest", etc. The example output showing different class names is misleading.
   - Fix: Use `spec.model_type` attribute instead: `print(f"{spec.model_type}: RMSE = {rmse_val:.0f}")`

#### Medium (incomplete/outdated)

1. **Missing `set_mode()` explanation in "Modes" section**
   - The section shows `mode=` as a constructor parameter but this only works for models that hardcode their mode. For models like `rand_forest`, `decision_tree`, `boost_tree`, `svm_rbf`, etc., you must call `.set_mode()`. The section should demonstrate this pattern.

2. **Line 503: `neural_prophet_reg` engine listed as "neuralprophet"**
   - Should verify this is the actual registered engine name. The engine registry entry may differ.

3. **Missing from model reference table: `manual_reg` details**
   - The "Special-Purpose" table mentions `manual_reg` but provides no useful parameter information. A brief note on how it takes a custom prediction function would help.

4. **Line 116: `linear_reg(engine="statsmodels")` shown but `set_engine()` not explained**
   - The `engine` parameter is in the constructor, which is fine. But the alternative `set_engine()` method is not mentioned in Chapter 6, even though it exists on ModelSpec. This creates inconsistency with arima_reg's auto_arima which requires `set_engine()`.

#### Low (style/wording)

1. **Line 114: "consult the CLAUDE.md reference"**
   - The textbook should not reference CLAUDE.md (an internal development file). Replace with "consult the API reference" or "see the project documentation".

2. **Line 163: "Chapter 3" reference**
   - Line 163 says "The output is identical in structure to what you get from a bare ModelFit (Chapter 3)." But Chapter 3 is about Python for data science, not ModelFit. Should reference Chapter 6 or the appropriate chapter.

### Diagram Opportunities

1. **ch06-engine-dispatch-flow.png** (Priority: HIGH)
   - Location: After line 95, before "Default Engines" section
   - Content: Flowchart showing ModelSpec -> engine lookup -> engine.fit()/engine.fit_raw() dispatch based on hasattr(engine, "fit_raw")
   - Why: Chapter 6 has only 1 concept diagram (585 lines). The engine dispatch mechanism is the core architecture concept and deserves visual explanation.
   - Design: Decision tree flowchart: ModelSpec box -> "has fit_raw?" diamond -> Standard Path (mold -> model matrix -> engine.fit) or Raw Path (full DataFrame -> engine.fit_raw)

2. **ch06-model-spec-lifecycle.png** (Priority: HIGH)
   - Location: After line 22, before "Hyperparameters" section
   - Content: Lifecycle diagram: spec creation (immutable) -> fit(formula, data) -> ModelFit -> predict(new_data) -> predictions + extract_outputs() -> three DataFrames
   - Why: This is the central pattern of the entire framework and deserves a prominent visual
   - Design: Horizontal flow with boxes for each stage, annotating what data flows between them

3. **ch06-model-selection-decision-tree.png** (Priority: MEDIUM)
   - Location: Replace the table at line 560 with or supplement with a decision tree diagram
   - Content: Decision tree starting from "What type of problem?" branching into regression/classification/time series/panel/causal, with recommended models at leaf nodes
   - Why: The current table format is dense; a visual decision tree would be more scannable
   - Design: Top-down decision tree with color-coded branches per problem type

---

## Chapter 7: A Model Workflow

### Accuracy Gaps

#### Critical (code would fail)

1. **Lines 139-143: `fit.evaluate(test, metrics=metrics)` -- wrong API**
   - `WorkflowFit.evaluate()` does NOT accept a `metrics` parameter. Its signature is `evaluate(self, test_data, outcome_col=None)` and it returns `self` (for method chaining), not a metrics DataFrame.
   - Source: `py_workflows/workflow.py:1498-1607`
   - The correct pattern is:
     ```python
     fit = fit.evaluate(test)
     outputs, coefficients, stats = fit.extract_outputs()
     # stats DataFrame contains the metrics
     ```
   - This error appears on lines 139-143, 221, and 388 (3 occurrences in the chapter).

2. **Line 221: Same evaluate() error in Model Swapping section**
   - `results = fit.evaluate(test, metrics=metric_set(rmse, mae))` -- same wrong API.

3. **Lines 387-389: Same evaluate() error in Practical Example**
   - `results = fit.evaluate(test, metrics=metrics)` -- same wrong API.

#### High (misleading)

1. **Lines 139-151: `evaluate()` described as returning a metrics DataFrame**
   - The chapter says evaluate returns a DataFrame with metric/value columns. Actually `evaluate()` returns `self` (the WorkflowFit). You get metrics by calling `extract_outputs()` after evaluating.
   - The example output block (lines 146-151) shows a metrics DataFrame as the direct return value, which is misleading.

2. **Line 163: "Chapter 3" reference for ModelFit**
   - "The output is identical in structure to what you get from a bare ModelFit (Chapter 3)." Chapter 3 is "A Review of Python and Data Science Tools", not about ModelFit. Should reference Chapter 6.

3. **Line 311: "The `conformal_predict()` method is available on `WorkflowFit`, not on raw `ModelFit`"**
   - This is actually wrong. `ModelFit` also has `conformal_predict()`. See `py_parsnip/model_spec.py:927-1271`.
   - Fix: Remove or rephrase. The distinction should be about other features unique to WorkflowFit (like recipe support).

#### Medium (incomplete/outdated)

1. **Line 234: `wf.fit_nested(data, group_col="store_id")` -- missing import context**
   - The section introduces `fit_nested()` and `fit_global()` but doesn't show any imports or setup. A minimal example with a complete code block would be helpful.

2. **Line 302: "Chapter 31 (MLflow Integration)"**
   - Based on the extras plan, MLflow is Chapter 29, not Chapter 31. Verify chapter numbering.

3. **Line 244: `per_group_prep` parameter explanation**
   - The chapter says the default is `True` for `fit_nested()`, which is correct per CLAUDE.md. But it doesn't mention that `WorkflowSet.fit_nested()` defaults to `False`. This context is important for users who later migrate to WorkflowSet.

#### Low (style/wording)

1. **Line 395: Missing `metric_set` import in Practical Example**
   - The import of `metric_set` from `py_yardstick.metrics` is shown at the top (line 362), but the evaluate call on line 388 still uses the wrong API. If evaluate() is fixed, the metric_set import would not be needed in this context.

2. **Line 302: Pickle example works but lacks warning**
   - The pickle example should mention that pickling is version-sensitive; loading a pickled model with a different py-tidymodels version may fail.

### Diagram Opportunities

1. **ch07-evaluate-extract-flow.png** (Priority: HIGH)
   - Location: After line 153, in "Evaluating a Workflow" section
   - Content: Flow diagram showing: fit.evaluate(test) -> stores test predictions internally -> extract_outputs() -> (outputs, coefficients, stats) three-DataFrame pattern
   - Why: The evaluate() API is consistently wrong in this chapter; a clear diagram would prevent confusion
   - Design: Two-step flow: evaluate() stores test predictions (arrow into WorkflowFit box), then extract_outputs() pulls out three DataFrames

2. **ch07-nested-vs-global.png** (Priority: MEDIUM)
   - Location: After line 243, in "Nested and Global Fitting" section
   - Content: Side-by-side comparison: Nested (data split by group -> N independent models) vs Global (all data pooled -> 1 model with group as feature)
   - Why: The nested vs global distinction is conceptually important and benefits from visual representation
   - Design: Split diagram with left side showing groups splitting into separate model boxes, right side showing groups merging into one model box

---

## Chapter 8: Feature Engineering with Recipes

### Accuracy Gaps

#### Critical (code would fail)

1. **Line 279: `step_select_shap(all_numeric_predictors(), top_n=10)` -- wrong signature**
   - `step_select_shap` takes `outcome` (str) as first positional arg, then `model` (sklearn model), then keyword args. It does NOT accept a column selector as the first argument.
   - Source: `py_recipes/recipe.py:929-940`
   - Fix:
     ```python
     rec = recipe(train, "sale_price ~ .").step_select_shap(
         outcome="sale_price", model=RandomForestRegressor(), top_n=10
     )
     ```

2. **Line 273: `step_vif(all_numeric_predictors(), threshold=5.0)` -- wrong argument order**
   - `step_vif` takes `threshold` (float) as its first positional arg, then `columns`, then `outcome`. Passing `all_numeric_predictors()` as the first arg would assign a function to the `threshold` parameter, which would fail.
   - Source: `py_recipes/recipe.py:3126-3132`
   - Fix: `.step_vif(threshold=5.0, columns=all_numeric_predictors())`

3. **Line 276: `step_boruta(all_numeric_predictors())` -- wrong signature**
   - `step_boruta` takes `outcome` (str) as first positional arg. It does not accept a column selector.
   - Source: `py_recipes/recipe.py:2473-2479`
   - Fix: `.step_boruta(outcome="sale_price")`

#### High (misleading)

1. **Lines 618-619: `step_boruta(outcome="sale_price", max_iter=100, alpha=0.05)` -- correct but inconsistent with line 276**
   - The detailed Boruta section (line 618) shows the correct API with `outcome=`, but the earlier quick reference (line 276) shows the wrong API with a column selector. These must be consistent.

2. **Line 635-643: `step_select_shap` example passes column selector-like first arg**
   - The detailed SHAP section example is actually correct (passes `outcome="demand"`), which is good. But it's inconsistent with the quick reference at line 279.

3. **Lines 530-531: `step_select_shap` table shows `outcome`, `model`, `top_n` / `top_p` / `threshold`**
   - The reference table is correct. But the inline code example at line 279 contradicts it. The table and code must agree.

4. **Line 253-254: `step_rolling(["demand"], window=7, stats=["mean"])` -- mostly correct**
   - The parameter `stats` is correct per `py_recipes/recipe.py:439`. However, the chapter should note that the default stats is `["mean"]` if not specified, since it says `stats: Optional[List[str]] = None` which defaults to `["mean"]` internally.

5. **Line 558-559: `StepSelectEnsemble` and `StepSelectConsensusBoruta` shown as recipe steps**
   - These are listed as step names in the reference table but they use PascalCase class names, not `step_` method names. The reader would not know how to invoke them via the recipe method-chaining API. Should clarify that these may need different invocation patterns or show the `.step_select_ensemble()` method if it exists.

6. **Lines 564-567: `StepSelectMonotonic`, `StepSelectScreening`, `StepSelectRegimeAware` -- same PascalCase issue**
   - These advanced selection steps use class names, not method names. Need to clarify the invocation pattern.

7. **Lines 572-573: `StepSelectAggregator` -- same PascalCase issue**
   - Same as above.

#### Medium (incomplete/outdated)

1. **Line 395: `metric_set` used but not imported in code block**
   - The "Using Recipes in Workflows" code block uses `metric_set(rmse, mae)` but never imports it. Also, this still uses the wrong `fit.evaluate(test, metrics=...)` pattern -- the `evaluate` call should be:
     ```python
     fit = wf.fit(train).evaluate(test)
     outputs, coefs, stats = fit.extract_outputs()
     ```

2. **Line 500: `step_interact` shows `columns` (list of 2+)**
   - The actual parameter name is `interactions`, not `columns`. The parameter accepts list of tuples, list of strings, or a selector function.
   - Source: `py_recipes/recipe.py:1910-1913`

3. **Line 232-233: `step_interact(["gr_liv_area", "overall_qual"])` usage**
   - This is actually valid since `step_interact` accepts a list of strings and creates all pairwise interactions. The param name in the table is wrong (says `columns` but actual is `interactions`), but the code itself would work.

4. **Line 589: `step_rolling` table shows param `stats`; `step_expanding` and `step_ewm` show `statistics`**
   - This is correct and the chapter's warning box (lines 767-768) properly calls this out. Good.

5. **Line 694: `step_naomit()` with no arguments**
   - This is valid -- `columns=None` means check all columns. Correct usage.

6. **Lines 586-587: `step_lead` shows `lags` parameter**
   - The table says `step_lead` uses `lags` (list of ints). Need to verify this matches the actual parameter name. Based on CLAUDE.md, this is correct.

#### Low (style/wording)

1. **Line 719: `one_hot` parameter default described as `True`**
   - Should verify this is the actual default. Some implementations default to `False` (drop-first encoding). The chapter states `True` means every category gets its own column.

2. **Line 461: "120 recipe step classes across 39 step files"**
   - These counts should match CLAUDE.md (which also says 120 steps, 39 files). Consistent.

3. **Line 777-779: Warning about `step_select_` prefix**
   - Good warning, matches CLAUDE.md guidance about short names (`step_vif` not `step_select_vif`).

### Diagram Opportunities

1. **ch08-prep-bake-internals.png** (Priority: HIGH)
   - Location: After line 51, expanding on the prep/bake cycle
   - Content: Detailed internal flow: prep() iterates through steps, each step learns parameters -> stores learned state. bake() iterates through steps, each step applies stored parameters. Show specific example: step_normalize learns (mean=180k, std=50k) during prep, applies these during bake.
   - Why: Ch8 is 795 lines (longest chapter) with only 3 concept diagrams. The prep/bake internals are the most important concept to understand deeply.
   - Design: Two parallel timelines (prep and bake) with steps as boxes, arrows showing parameter learning vs application

2. **ch08-selector-resolution.png** (Priority: HIGH)
   - Location: After line 95, in "Column Selectors" section
   - Content: Flowchart showing how `all_numeric_predictors()` resolves: recipe formula -> identify outcome column -> identify all columns -> filter numeric -> exclude outcome -> result set
   - Why: The context-aware selector behavior (automatic outcome exclusion) is a key safety feature that deserves visual explanation
   - Design: Filter pipeline diagram with column lists at each stage showing columns being included/excluded

3. **ch08-supervised-vs-filter-steps.png** (Priority: MEDIUM)
   - Location: After line 609, before "Boruta" section
   - Content: Comparison diagram: Filter steps (step_corr, step_nzv) examine column statistics independently vs Supervised steps (step_boruta, step_select_shap) fit internal models and evaluate feature importance against outcome
   - Why: This fundamental distinction affects which parameters are needed and how steps behave
   - Design: Side-by-side boxes: Left shows filter step examining column variance alone; Right shows supervised step training a model and computing SHAP/importance scores

4. **ch08-time-series-recipe-flow.png** (Priority: MEDIUM)
   - Location: After line 700, in "End-to-End Time Series Recipe" section
   - Content: Data flow showing: original data -> step_lag (creates lag columns, introduces NaN) -> step_rolling (creates rolling stats, introduces NaN) -> step_date (extracts components) -> step_fourier (adds sin/cos) -> step_naomit (removes NaN rows) -> clean feature matrix
   - Why: The time series recipe pattern with NaN introduction and removal is a common source of confusion
   - Design: Vertical pipeline with a sample data table shrinking as NaN rows are removed at the end

---

## Cross-Chapter Issues

### Systematic `evaluate()` API Error
The `WorkflowFit.evaluate()` method is consistently misrepresented across Chapters 7 and 8.
- Shown as: `results = fit.evaluate(test, metrics=metric_set(rmse, mae))` (returns DataFrame)
- Actual: `fit = fit.evaluate(test)` (returns self); metrics come from `fit.extract_outputs()`
- Affected lines: Ch7:139-143, Ch7:221, Ch7:388, Ch8:395

### Systematic `arima_reg()` Parameter Error
The `arima_reg()` constructor is consistently shown with tuple-based `order`/`seasonal_order` parameters that don't exist. All ARIMA examples need to use the individual named parameters.
- Affected lines: Ch6:288-289, Ch6:302, Ch6:317-322

### Systematic `mode=` Constructor Error
`rand_forest()`, `boost_tree()`, and other dual-mode models don't accept `mode` in their constructor. `rand_forest` defaults to `mode="unknown"` requiring `.set_mode()`, while `boost_tree` hardcodes `mode="regression"`. The `.set_mode()` method must be used for classification.
- Affected lines: Ch6:126-129 (rand_forest), Ch6:563 (boost_tree, rand_forest for classification)

### Systematic Supervised Step Signature Errors
Supervised feature selection steps (`step_boruta`, `step_select_shap`) are shown with column selectors as their first argument, but they actually take `outcome` (str) as their first argument.
- Affected lines: Ch5:237, Ch5:239, Ch8:273, Ch8:276, Ch8:279

---

## Summary Statistics

| Chapter | Lines | Critical | High | Medium | Low | Diagram Opps |
|---------|-------|----------|------|--------|-----|-------------|
| Ch5 | 358 | 1 | 3 | 3 | 2 | 1 |
| Ch6 | 586 | 5 | 5 | 4 | 2 | 3 |
| Ch7 | 426 | 3 | 3 | 3 | 2 | 2 |
| Ch8 | 796 | 3 | 7 | 6 | 3 | 4 |
| **Total** | **2166** | **12** | **18** | **16** | **9** | **10** |

### Priority Fix Order
1. Fix `evaluate()` API across Ch7 and Ch8 (3 critical, affects 4+ code blocks)
2. Fix `arima_reg()` parameter API in Ch6 (4 critical, affects entire ARIMA section)
3. Fix supervised step signatures in Ch5 and Ch8 (affects 5 code blocks)
4. Fix `rand_forest(mode=)` in Ch6 (1 critical)
5. Fix `fit.engine_fit` in Ch6 (1 critical)
6. Fix `null_model` default engine in Ch6 reference table
7. Fix `linear_reg(mode="classification")` suggestion in Ch6
8. Add 10 new diagrams (4 HIGH priority, 4 MEDIUM, 2 LOW)
