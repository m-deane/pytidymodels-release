# Audit: Chapters 1-4 + Appendix

Audited 2026-03-05 against actual source code in `py_hardhat/`, `py_parsnip/`, `py_recipes/`, `py_workflows/`, `py_yardstick/`, `py_tune/`.

---

## Chapter 1: Software for Modeling

### Accuracy Gaps

#### Critical (code would fail)

- **Line 123**: `results = fit.evaluate(test, metrics=metrics)` -- `WorkflowFit.evaluate()` does NOT accept a `metrics` parameter. Its signature is `evaluate(self, test_data, outcome_col=None)`. It returns `self` (for chaining), not a results DataFrame. The correct pattern is:
  ```python
  fit = fit.evaluate(test)
  outputs, coefs, stats = fit.extract_outputs()
  ```

#### High (misleading)

- None found.

#### Medium (incomplete/outdated)

- **Line 59**: Claims "43 engines" -- actual count is 43-45 depending on whether `custom_engine.py` and `sklearn_wrapper.py` are counted. The claim is defensible but could be made more precise ("43+ engine implementations").
- **Line 98**: `from py_workflows.workflow import workflow` -- correct import, but the factory function returns a `Workflow` class instance. The text at line 363 (Ch3) correctly notes that "Factory functions are lowercase" but someone might try `from py_workflows.workflow import Workflow` instead. Minor confusion risk.

#### Low (style/wording)

- **Line 95**: `from py_recipes.recipe import recipe` -- the `recipe` function is the lowercase factory. This is correct. No issue.
- **Line 142**: `from py_yardstick.metrics import rmse, mae, r_squared` -- the metric name is `r_squared`, confirmed correct in source. However, the output row says `r2` (line 194), which is the metric column name in the stats DataFrame, not the function name. This inconsistency is technically accurate (function is `r_squared()`, output metric name is `r_squared`) but the example on line 350 (Ch3) uses `stats["metric"].isin(["rmse", "r2"])` which assumes the metric column value is `"r2"` -- this is the *actual* output name. Could confuse readers about whether the metric is called `r2` or `r_squared`.

### Diagram Opportunities

1. **ch01-workflow-data-flow.png** (Priority: MEDIUM)
   - Location: After line 89, before "In code, this looks like:"
   - Content: Animated/detailed data flow showing DataFrame transformations at each stage -- raw data shape, after split, after recipe, model matrix, predictions DataFrame, metrics DataFrame
   - Why: The text flow diagram on line 85-89 is plain text; a visual showing actual DataFrame shapes and column changes would make the pipeline more concrete
   - Design: Horizontal pipeline with DataFrame thumbnails at each stage, showing column counts and row counts

2. **ch01-engine-comparison-table.png** (Priority: LOW)
   - Location: After line 180, before "This matters practically"
   - Content: Visual comparison grid of engines vs. capabilities (p-values, feature importance, quantile regression, GPU support, etc.)
   - Why: The text lists engines verbally; a matrix visualization would be scannable
   - Design: Grid with engines as rows, capabilities as columns, checkmarks/X marks

---

## Chapter 2: A Python Data Science Primer

### Accuracy Gaps

#### Critical (code would fail)

- None found. Chapter 2 uses only standard pandas/numpy code with no py-tidymodels API calls except the recipe example.

#### High (misleading)

- None found.

#### Medium (incomplete/outdated)

- **Line 155**: `recipe(train, "sale_price ~ gr_liv_area + year_built + neighborhood")` -- passes data first, formula second. This works because the `recipe()` factory detects the argument types and swaps them. However, the canonical/documented order is `recipe(formula, data)`. While both orders work, mixing conventions across chapters may confuse readers. Ch1 line 108 uses `recipe(train, "sale_price ~ .")` (data first), Ch4 line 394-396 uses `recipe(ames, "log_price ~ ...")` (data first). These all work but differ from the docstring's primary example `recipe("y ~ x1 + x2", train_data)`.

#### Low (style/wording)

- **Line 67**: `from py_recipes.selectors import all_numeric_predictors` -- this import appears only for the recipe example on line 155, which doesn't actually use it. The import is unused in the example shown.
  - Actually, wait -- line 155 uses explicit column names `["gr_liv_area", "year_built"]`, not the selector. The import on this page's code block is never used. But this is fine as a demonstration of available imports.

### Diagram Opportunities

- No additional diagrams needed. The existing 3 concept diagrams cover method chaining, groupby, and reshaping well. The chapter is a pandas primer, not a py-tidymodels chapter.

---

## Chapter 3: Review of Python Modeling Fundamentals

### Accuracy Gaps

#### Critical (code would fail)

- **Line 127**: `fit = spec.fit("sale_price ~ gr_liv_area + year_built", data=train)` -- The actual `ModelSpec.fit()` signature is `fit(self, data, formula=None, ...)`. This call passes the formula string as the positional `data` parameter and the DataFrame as the keyword `formula` parameter, which would cause a type error or incorrect behavior. The correct call is:
  ```python
  fit = spec.fit(train, "sale_price ~ gr_liv_area + year_built")
  ```
  This same error appears on:
  - **Line 310**: `fit_lr = linear_reg().fit("sale_price ~ gr_liv_area + year_built", data=train)`
  - **Line 313**: `fit_arima = arima_reg().fit("demand ~ .", data=ts_train)`
  - **Line 343**: `lr_fit = linear_reg().fit(formula, data=train)`
  - **Line 344**: `rf_fit = rand_forest(trees=200).fit(formula, data=train)`
  All of these pass the formula as the first positional argument and data as a keyword argument. Every instance should be `spec.fit(data, formula)`.

- **Line 142**: `fit.engine_fit` -- The `ModelFit` class has no `engine_fit` attribute. The actual attribute is `fit_data` (a dict). To get the underlying fitted model object, use `fit.extract_fit_engine()` (which returns `fit_data.get("model")`). The code block at lines 141-148 should be:
  ```python
  # The underlying fitted model (e.g., sklearn LinearRegression)
  fit.extract_fit_engine()  # or fit.fit_data["model"]

  # The blueprint for preprocessing new data
  fit.blueprint

  # The model specification that created this fit
  fit.spec
  ```

- **Line 245-249**: The loop `for spec in [linear_reg(), rand_forest(), arima_reg()]:` calls `spec.fit("sale_price ~ ...", data=train)` with formula first -- same argument order bug as line 127. Also, `arima_reg()` is a time series model that uses the raw path and typically requires a date column -- fitting it on cross-sectional Ames housing data with `sale_price ~ gr_liv_area + year_built` would likely fail or produce incorrect results. The example conflates cross-sectional and time series models.

- **Line 278**: `eval_results = fit.evaluate(test, metrics=metric_set(rmse, mae))` -- `ModelFit.evaluate()` does NOT accept a `metrics` parameter. Its signature is `evaluate(self, test_data, outcome_col=None, original_test_data=None)`. It returns `self` (ModelFit), not a results DataFrame.

#### High (misleading)

- **Line 246**: Using `arima_reg()` in a generic model comparison loop alongside `linear_reg()` and `rand_forest()` is misleading. ARIMA models expect time series data with temporal ordering and typically a date column. They are not interchangeable with cross-sectional models on housing data. The example should use only cross-sectional models (e.g., `linear_reg()`, `rand_forest()`, `boost_tree()`) or note the limitation explicitly.

- **Line 378**: Parameter table shows `stats=["mean"]` for "step_rolling/step_ewm". However, `step_rolling` uses the parameter name `stats` while `step_ewm` and `step_expanding` use the parameter name `statistics`. These are different parameter names. The table should distinguish them:
  - `step_rolling`: `stats=["mean"]`
  - `step_ewm`, `step_expanding`: `statistics=["mean"]`

#### Medium (incomplete/outdated)

- **Line 267**: `rmse_val = rmse(test["sale_price"], predictions[".pred"])` -- `rmse()` returns a DataFrame with columns `metric` and `value`, not a scalar. So `rmse_val` is a DataFrame, not a number. To get the scalar: `rmse_val = rmse(test["sale_price"], predictions[".pred"])["value"].iloc[0]`. The variable name `rmse_val` suggests a scalar, which is misleading.

- **Line 271**: `results = metrics(test["sale_price"], predictions[".pred"])` -- This is correct. The comment "Returns DataFrame with columns: metric, value" is accurate.

#### Low (style/wording)

- **Line 362-363**: Import convention states `from py_workflows.workflow import workflow  # Not: from py_workflows import Workflow`. This is correct guidance, but the comment "Not: from py_workflows import Workflow" implies `Workflow` is a class you might try to import -- which it is (it's the class the factory returns). The wording could clarify that `workflow()` is the factory function that creates a `Workflow` instance.

### Diagram Opportunities

1. **ch03-modelspec-fit-predict-flow.png** (Priority: HIGH)
   - Location: After line 134, before "The ModelFit Object"
   - Content: Detailed flow diagram showing: ModelSpec.fit(data, formula) -> mold() creates Blueprint -> engine.fit() -> ModelFit object containing {fit_data, blueprint, spec}. Then ModelFit.predict(new_data) -> forge(new_data, blueprint) -> engine.predict() -> DataFrame with .pred column
   - Why: The dual internal calls (mold/forge) during fit/predict are described in prose but never shown with the actual objects and method calls
   - Design: Two-row diagram: top row shows fit path, bottom row shows predict path, with Blueprint connecting them

2. **ch03-argument-order-reference.png** (Priority: MEDIUM)
   - Location: After line 380, in the conventions section
   - Content: Quick-reference card showing the correct argument order for the 5 most common function calls: `spec.fit(data, formula)`, `recipe(formula, data)` or `recipe(data, formula)`, `workflow().add_formula(formula).add_model(spec)`, `mold(formula, data)`, `forge(new_data, blueprint)`
   - Why: Argument order varies across functions and is a major source of confusion (as evidenced by the bugs in this chapter)
   - Design: Compact table/card with function signatures and argument types color-coded

---

## Chapter 4: The Ames Housing Data

### Accuracy Gaps

#### Critical (code would fail)

- None found. Chapter 4 uses standard pandas operations and the recipe example is syntactically correct.

#### High (misleading)

- **Line 329**: References `step_corr()` -- this step does NOT exist. The actual step name is `step_select_corr()`. The code `step_corr(all_numeric_predictors(), threshold=0.9)` would fail with an `AttributeError`. Should be `step_select_corr(outcome="sale_price", threshold=0.9)` (note: `step_select_corr` also requires an `outcome` parameter).

#### Medium (incomplete/outdated)

- **Line 329**: Also references `step_vif()` for filtering based on VIF. This step exists (confirmed at `recipe.py:3126`), so it's correct. However, the text implies both `step_corr` and `step_vif` are equally simple to call -- but `step_select_corr` has a more complex signature requiring an `outcome` parameter and a `method` parameter ("multicollinearity" or "outcome").

- **Line 394-396**: `recipe(ames, "log_price ~ gr_liv_area + ...")` -- passes data as first arg, formula as second. This works due to the flexible `recipe()` factory, but is the non-canonical order. The canonical order is `recipe(formula, data)`. Consistent with Ch1 and Ch2, but inconsistent with the `recipe()` docstring's primary example.

#### Low (style/wording)

- **Line 377**: References `step_mutate()` for creating `age_of_home` inside a recipe. `step_mutate` exists (confirmed at `recipe.py:339`), so this is correct.
- **Line 337**: References `step_other()` for collapsing rare categories. Confirmed exists at `recipe.py:1628`. Correct.

### Diagram Opportunities

1. **ch04-missing-value-strategy.png** (Priority: HIGH)
   - Location: After line 191, before "For many variables, NaN means..."
   - Content: Decision tree for missing value handling: Is missingness informative? -> Yes: step_indicate_na() -> Then impute. Is it random? -> step_impute_median/mean/knn. Is it categorical? -> step_impute_mode. Is it high (>50%)? -> Consider dropping column.
   - Why: The text describes different missing value patterns but doesn't provide a decision framework for choosing a strategy
   - Design: Flowchart with decision diamonds and recipe step recommendations at each leaf

2. **ch04-predictor-categories.png** (Priority: MEDIUM)
   - Location: After line 100, before "Structural Features"
   - Content: Visual overview of the 4 predictor categories (structural, quality, lot, location) with representative variables and their data types, showing which require preprocessing (encoding, imputation, scaling)
   - Why: Tables list variables but don't show the big picture of which variables need which preprocessing
   - Design: Four colored panels, each listing key variables with icons for data type (numeric, ordinal, categorical) and preprocessing needed

---

## Appendix: Debugging py-tidymodels

### Accuracy Gaps

#### Critical (code would fail)

- **Lines 31-33, 39-40**: References `step_corr()` -- this step does NOT exist. The actual step name is `step_select_corr()`. The example code:
  ```python
  .step_corr(all_numeric_predictors(), threshold=0.9)
  ```
  would fail with `AttributeError: 'Recipe' object has no attribute 'step_corr'`. Replace with:
  ```python
  .step_select_corr(outcome="sales", threshold=0.9, method="multicollinearity")
  ```
  This affects both the "WRONG" and "CORRECT" examples in Section 1.

- **Lines 364-366**: `step_date`, `step_fourier`, and `step_holiday` are called with list arguments:
  ```python
  .step_date(["date"])
  .step_fourier(["date"], period=365.25, K=3)
  .step_holiday(["date"])
  ```
  All three steps take a single string parameter, not a list:
  - `step_date(column: str, ...)` -- not `columns: List[str]`
  - `step_fourier(date_column: str, ...)` -- not a list
  - `step_holiday(date_column: str, ...)` -- not a list

  Correct code:
  ```python
  .step_date("date")
  .step_fourier("date", period=365.25, K=3)
  .step_holiday("date")
  ```

#### High (misleading)

- **Line 266**: Claims `show_best()` defaults to `maximize=True`. Verified correct -- `TuneResults.show_best(metric, n=5, maximize=True)`. However, this is a design choice that catches many users. The text correctly warns about this, which is good.

- **Line 399**: Parameter conventions table says `stats=["mean", "std"]` applies to "step_rolling/step_ewm/step_expanding". This is only correct for `step_rolling` (which uses `stats`). `step_ewm` and `step_expanding` use `statistics` as the parameter name. The table should be:
  ```
  step_rolling: stats=["mean", "std"]
  step_ewm: statistics=["mean", "std"]
  step_expanding: statistics=["mean", "std"]
  ```

- **Line 334**: The Appendix section 9 mentions using short names `step_corr` and `step_nzv`. `step_nzv` exists and is correct. But `step_corr` does not exist (as noted above). The short-name convention applies to `step_vif`, `step_boruta`, `step_rfe`, `step_pvalue`, `step_vip` -- but correlation filtering uses the longer name `step_select_corr`.

#### Medium (incomplete/outdated)

- **Line 387**: Coefficients column reference table shows `variable, coefficient, std_error, p_value`. This is correct for statsmodels/linear models. For sklearn models, the columns are `variable, coefficient` (no std_error/p_value). For Bayesian models (PyMC), the columns are `term, estimate, std_error, lower_ci, upper_ci` (different column names). The table should note these variations or label them as "varies by engine".

- **Line 389**: CV results columns `.config, fold, metric, value` -- should verify this is the exact output format of `collect_metrics()`. The `.config` column name (with leading dot) is unusual for this codebase where predictions use leading dots but metrics typically don't.

#### Low (style/wording)

- **Line 342**: "Use short names: `step_vif`, `step_boruta`, `step_rfe`, `step_pvalue`, `step_vip` (not `step_select_vif`, etc.)" -- correct and helpful guidance. But should add a note that `step_select_corr` is an exception that uses the longer name.
- **Line 400**: `trend=None` not `trend="none"` for `exp_smoothing` -- correct per CLAUDE.md.
- **Line 401**: `step_vif()` not `step_select_vif()` -- correct per source code.

### Diagram Opportunities

1. **appendix-debugging-decision-tree.png** (Priority: HIGH)
   - Location: At the top of the appendix, before Section 1
   - Content: Master decision tree: "What error are you seeing?" -> branches to each of the 10 sections based on error type (KeyError, NaN predictions, wide intervals, etc.)
   - Why: Users in debugging mode need to quickly identify which section applies; a visual index is faster than scanning 10 headers
   - Design: Flowchart with error message snippets at decision nodes, section numbers at leaves

2. **appendix-recipe-step-parameter-cheatsheet.png** (Priority: MEDIUM)
   - Location: After line 401, as a final reference
   - Content: Comprehensive cheat sheet of all commonly confused parameter names across recipe steps, with correct vs. incorrect examples side by side
   - Why: The parameter convention table is text-only and covers only 7 items; a visual card format would be more scannable and could include more entries
   - Design: Two-column card format: "Correct" (green) vs "Will Fail" (red), organized by step category

---

## Cross-Cutting Issues

### Argument Order Inconsistency (affects Ch1, Ch3)

The `ModelSpec.fit()` signature is `fit(self, data, formula=None)` (data first), but multiple code examples across chapters pass formula first:
- Ch1 line 123 (via `fit.evaluate(test, metrics=metrics)`)
- Ch3 lines 127, 245-249, 310, 313, 343-344

The `recipe()` factory accepts both `recipe(formula, data)` and `recipe(data, formula)`, so recipe calls work either way. But `ModelSpec.fit()` does NOT have this flexibility -- data must come first.

**Recommendation:** Establish a consistent convention and fix all `spec.fit()` calls to use `spec.fit(data, formula)`.

### `evaluate()` Signature Misunderstanding (affects Ch1, Ch3)

Both Ch1 (line 123) and Ch3 (line 278) call `fit.evaluate(test, metrics=...)`. The actual `evaluate()` method does not accept a `metrics` parameter. It stores test data internally and metrics are extracted via `extract_outputs()`.

**Recommendation:** Replace all `evaluate(test, metrics=...)` calls with the two-step pattern:
```python
fit = fit.evaluate(test)
outputs, coefs, stats = fit.extract_outputs()
```

### `step_corr()` Does Not Exist (affects Ch4, Appendix)

Ch4 line 329 and Appendix lines 31-40 reference `step_corr()`. The actual name is `step_select_corr()` and it requires an `outcome` parameter.

**Recommendation:** Replace all `step_corr()` references with `step_select_corr()` and update the parameter lists.

### recipe() Argument Order Convention (affects Ch1, Ch2, Ch4)

All recipe calls use `recipe(data, formula)` (data first). While this works, the docstring's primary example and the R tidymodels convention is `recipe(formula, data)` (formula first). Consider standardizing on one order throughout the textbook and noting the alternative in a callout box.
