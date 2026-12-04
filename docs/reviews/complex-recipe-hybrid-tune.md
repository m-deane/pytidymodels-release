# Complex recipes with hybrids and non-linear tuning

Wave 3 agent M. A multi-step recipe inside `Workflow` now fits with raw-path and standard-path hybrids, and `tune_grid` can score a non-linear model on that recipe. `per_group_prep` stays `True`. `all_numeric_predictors()` stays the default selector. No dashboard host was started. Themis, TabPFN, textrecipes, agua, an sktime wrapper, Spark, and DeepAR stay out.

## What failed

1. **Outcome detection on recipe workflows.** `Workflow.fit` looked for the outcome only after `bake`. `step_pca` (and any selector that treats every numeric column as a predictor) had already dropped that column when the recipe had no formula. Every tune fold then raised "Could not auto-detect outcome column". `test_tune_with_normalization` was only skipped out of date: normalize leaves the outcome in place, and that test passes once the skip is removed. `test_tune_with_pca` and `test_tuning_with_complex_recipe` failed for the reason above. The gas-demand recipe still treats the first numeric column (`temperature`) as the outcome. That convention is unchanged.

2. **Integer recipe grids.** `grid_regular` casts a parameter to int when its name is in `INT_PARAMS`. `num_comp` is in that set. `recipe_1_num_comp` is not, so `np.linspace` produced `1.0` and sklearn PCA rejected `n_components`.

3. **Dates after interior row drops.** Raw hybrids copied the tail of `original_training_data` whenever the baked frame was shorter. That matches a leading lag drop. It assigns the wrong dates when `step_naomit` drops a hole in the middle and keeps the original index. `bake_with_history` also threw the index away with `ignore_index=True` and `reset_index`, so predict could not join those labels.

4. **`Q()` names.** The workflow rebuild wraps `price-diff` as `Q("price-diff")`. `_parse_ts_formula` split on every `+` and left the `Q()` wrapper in place, so `arima_boost` asked for a column that does not exist. `log(sales)` and `x1 * x2` stay one term.

5. **Standard-path hybrid on renamed columns.** `hybrid_model` refit `linear_reg` and `rand_forest` on the pre-recipe frame using the baked formula (`y ~ category + PC1 + PC2`). Those component columns are not in the pre-recipe frame. `lm_boost` already fits the design matrix and did not have this bug.

Supervised selection does not empty the exogenous set for `arima_boost` on a stationary-noise recipe. `step_select_for_model` keeps the columns when none pass the ADF screen. A combo test locks that.

## What changed

- `Recipe.prep(outcome=)` writes the workflow's detected outcome onto the frame before the first step and pins it across bakes. The workflow passes that name only when the recipe contains a PCA step, which is what drops the column. A normalize-only recipe still scales every numeric column except `y`, `target`, and `outcome`. The recipe does not guess the first numeric column itself. A formula still wins.
- `grid_regular` / `grid_random` treat `recipe_{i}_{field}` as an integer when `field` is an integer parameter. `_update_workflow_params` casts an integral float again. `StepPCA` does the same before calling sklearn.
- Tune fold scoring reads the formula `Workflow.fit` stored, and unwraps a single `Q()` outcome.
- Date recovery joins on labels when the baked index is a subset of the source index. A restarted `RangeIndex` still uses the tail.
- `bake_with_history` tags train and test on a three-level index (`__src__`, `__pos__`, `__label__`). A numeric marker column would be consumed by normalize or PCA. If a step strips the index, the old tail fallback remains.
- `_parse_ts_formula` splits on `+` outside quotes and parentheses and unwraps `Q()`.
- The five raw hybrid engines (`arima_boost` manual, auto-arima, ETS, Prophet, STL) use that date recovery. `arima_boost` forecast also passes the recovered dates as the statsmodels `index` when row drops left the training index with no frequency.
- `hybrid_model` uses the baked frame when the pre-recipe frame does not contain the formula columns, and predict uses that pre-forge frame rather than the design-matrix names.

`prophet_boost` is covered by the same date helper. Prophet itself is not installed in the local gate environment, so the executed hybrid is `arima_boost`.

## Tests

Unskipped in `tests/test_comprehensive_combinations/test_tuning_combinations.py`:

- `TestTuningWithRecipes.test_tune_with_normalization`
- `TestTuningWithRecipes.test_tune_with_pca`
- `TestTuningWorkflow.test_tuning_with_complex_recipe`

Added:

- `tests/test_workflows/test_recipe_hybrid_complex.py` — `arima_boost` dates and `Q()` names, `lm_boost` with PCA and dummy, `hybrid_model` with PCA, supervised selection keeping exogenous columns, a `linear_reg` control on the same recipe shape, and `tune_grid` on `rand_forest` with `mtry` and `recipe_1_num_comp`.
- `TestParseTsFormula.test_q_escaped_names_unwrap` and `test_q_escaped_outcome_unwraps`.

Out-of-sample predict keeps the first test row when training history supplies lag 1. An interior covariate hole is still dropped, and the prediction index is those surviving dates.

## Deferred

The React dashboard catalog and `MODEL_FACTORIES` did not need a change. Recipe tuning of this kind is a library `Workflow` path. Nested prep policy is unchanged: undersized groups are still skipped, and the outcome is still removed before an unsupervised nested prep.
