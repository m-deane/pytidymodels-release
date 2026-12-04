# Consolidated Textbook Audit Report

**Date:** 2026-03-05
**Scope:** All 32 chapters + appendix cross-referenced against source code
**Agents:** 6 parallel audit agents

---

## Executive Summary

| Severity | Count | Description |
|----------|-------|-------------|
| **Critical** | 24 | Code would fail (ImportError, TypeError, AttributeError) |
| **High** | 28 | Misleading but may not crash |
| **Medium** | 31 | Incomplete or outdated |
| **Low** | 18 | Style/wording |
| **Diagram Opportunities** | 36 | New concept diagrams recommended |

### Top Cross-Chapter Patterns

1. **`evaluate(test, metrics=...)` does not exist** — 9 occurrences across Ch1, 3, 7, 8, 9. Correct pattern: `fit.evaluate(test)` then `fit.extract_outputs()`
2. **`arima_reg(order=(...), seasonal_order=(...))` tuples don't exist** — 6 occurrences across Ch6, 21. Must use individual params: `non_seasonal_ar=1`, etc.
3. **Wrong metric names** — `f1_score`→`f_meas`, `auc_roc`→`roc_auc`, `balanced_accuracy`→`bal_accuracy` (Ch9)
4. **`fit.engine_fit` doesn't exist** — 2 occurrences (Ch3, Ch6). Use `fit.extract_fit_engine()`
5. **`spec.fit(formula, data=train)` wrong arg order** — 5 occurrences (Ch3). Correct: `spec.fit(data, formula)`
6. **Supervised step signatures wrong** — `step_boruta`, `step_select_shap` take `outcome` str, not column selector (Ch5, 8)
7. **`step_corr()` doesn't exist** — 3 occurrences (Ch4, Appendix). Actual: `step_select_corr()`
8. **`rand_forest(mode="regression")` wrong** — `mode` not a constructor param; use `.set_mode()` (Ch6)

---

## All Critical Findings (24)

### Ch1
| # | Line | Issue | Fix |
|---|------|-------|-----|
| 1 | 123 | `fit.evaluate(test, metrics=metrics)` — no `metrics` param | Use `fit.evaluate(test)` then `extract_outputs()` |

### Ch3
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 2 | 127,310,313,343,344 | `spec.fit("formula", data=train)` — args reversed | `spec.fit(train, "formula")` |
| 3 | 142 | `fit.engine_fit` doesn't exist | `fit.extract_fit_engine()` |
| 4 | 278 | `fit.evaluate(test, metrics=...)` — no `metrics` param | Same as #1 |

### Ch4
| # | Line | Issue | Fix |
|---|------|-------|-----|
| 5 | 329 | `step_corr()` doesn't exist | `step_select_corr()` |

### Ch5
| # | Line | Issue | Fix |
|---|------|-------|-----|
| 6 | 88 | `initial_time_split(..., gap=7)` — param is `lag` | Change `gap=7` to `lag=7` |

### Ch6
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 7 | 126-129 | `rand_forest(mode="regression")` — `mode` not constructor param | `rand_forest().set_mode("regression")` |
| 8 | 288-289,302,317-322 | `arima_reg(order=(1,1,1))` — tuple params don't exist | Use individual params |
| 9 | 168 | `fit.engine_fit` doesn't exist | `fit.extract_fit_engine()` |

### Ch7
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 10 | 139-143,221,387-389 | `fit.evaluate(test, metrics=...)` — 3 occurrences | Same as #1 |

### Ch8
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 11 | 279 | `step_select_shap(all_numeric_predictors(), ...)` — wrong signature | `step_select_shap(outcome="y", model=..., top_n=10)` |
| 12 | 273 | `step_vif(all_numeric_predictors(), threshold=5.0)` — wrong arg order | `step_vif(threshold=5.0, columns=...)` |
| 13 | 276 | `step_boruta(all_numeric_predictors())` — wrong signature | `step_boruta(outcome="y")` |

### Ch9
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 14 | 162,190,211 | `f1_score` doesn't exist | Use `f_meas` |
| 15 | 162,199 | `auc_roc` doesn't exist | Use `roc_auc` |
| 16 | 127 | `fit.evaluate(test, metrics=...)` | Same as #1 |
| 17 | 100 | `mase(..., training_actuals=train_y)` — wrong param | `train=train_y` |

### Ch10
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 18 | 179-184 | `collect_metrics()` column `fold` doesn't exist | Column is `.resample` |
| 19 | 200-203 | `show_best()` columns wrong (`mean_rmse`, `std_err`, `n`) | Actual: `.config`, `mean` |

### Ch17
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 20 | 43,47-55 | `step_dummy()` default behavior described backwards | Default `one_hot=True` keeps ALL categories |

### Ch18
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 21 | 99,103,235 | `observation_index` param doesn't exist | Use `observation_id` |

### Ch21
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 22 | 59-62 | `arima_reg(order=(...), seasonal_order=(...))` — same as Ch6 | Individual params |

### Ch22
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 23 | 287-314 | `compare_priors()` — wrong import, wrong param names x3 | Fix import path, `model_spec`, `priors` |

### Appendix
| # | Lines | Issue | Fix |
|---|-------|-------|-----|
| 24 | 31-40,364-366 | `step_corr()` doesn't exist + date steps take str not list | Fix step name + remove list wrapping |

---

## All High Findings (28)

| Ch | Line(s) | Issue |
|----|---------|-------|
| 3 | 246 | `arima_reg()` in cross-sectional model loop — inappropriate |
| 3 | 378 | `step_ewm`/`step_expanding` use `statistics`, not `stats` |
| 5 | 237,239 | `step_boruta`/`step_select_shap` wrong signatures |
| 6 | 38 | `rand_forest` default `trees` is `None` not 100 |
| 6 | 447 | `null_model` default engine is `"parsnip"` not `"sklearn"` |
| 6 | 563 | `linear_reg(mode="classification")` — doesn't support classification |
| 6 | 260 | `spec.__class__.__name__` returns `"ModelSpec"` for all models |
| 6 | 310-315 | Seasonal tuple notation doesn't match API |
| 7 | 139-151 | `evaluate()` described as returning DataFrame |
| 7 | 311 | Claims `conformal_predict()` only on WorkflowFit — wrong, also on ModelFit |
| 8 | 618-619 | `step_boruta` inconsistent between sections |
| 8 | 635-643 | `step_select_shap` inconsistent between sections |
| 8 | 530-531 | Reference table contradicts inline code |
| 8 | 253-254 | `step_rolling` default `stats` is `["mean"]` |
| 8 | 558-567 | PascalCase step names without method-chain examples |
| 9 | 115-119 | `r_squared` metric name shown as `r2` — actual is `r_squared` |
| 9 | 26-27+ | All standalone metrics return DataFrames, shown as scalars |
| 10 | 187 | `show_best()` described with `std_err` — doesn't compute it |
| 11 | 121 | `rank_results("rmse")` uses deprecated positional arg |
| 11 | 128-136 | `rank_results()` output is wide format, not long |
| 11 | 110-114 | `collect_metrics()` column is `std` not `std_err` |
| 15 | 108-116 | `generate_recipe_grid(data=data, ...)` — `data` param doesn't exist |
| 15 | 108-116 | `step_options` values should be step instances, not True/False/int |
| 17 | 132 | `step_unknown()` default label is `"_unknown_"` not `"unknown"` |
| 21 | 89 | Prophet param is `n_changepoints` not `changepoint_num` |
| 22 | 46-53 | Bayesian kwargs may not pass through `linear_reg()` constructor |
| 23 | 204+ | `result.reconciled` should be `result.forecasts` (5 occurrences) |
| 23 | 75-80 | `HierarchySpec.from_matrix()` missing required `levels` param |
| 26 | 129 | `mode="causal"` should be `mode="regression"` |

---

## Diagram Opportunities (36 new)

### HIGH Priority (16)

| Chapter | Filename | Description |
|---------|----------|-------------|
| Ch4 | ch04-missing-value-strategy.png | Decision tree for NaN handling strategies |
| Ch6 | ch06-engine-dispatch-flow.png | ModelSpec → engine lookup → fit_raw/fit dispatch |
| Ch6 | ch06-model-spec-lifecycle.png | Spec → fit → predict → extract_outputs lifecycle |
| Ch6 | ch06-model-selection-decision-tree.png | Problem type → recommended models |
| Ch7 | ch07-evaluate-extract-flow.png | evaluate() → extract_outputs() → 3 DataFrames |
| Ch8 | ch08-prep-bake-internals.png | Prep learns params, bake applies them |
| Ch8 | ch08-selector-resolution.png | How all_numeric_predictors() resolves with outcome exclusion |
| Ch9 | ch09-metric-decision-tree.png | Metric selection flowchart |
| Ch9 | ch09-confusion-matrix-anatomy.png | 2x2 matrix with precision/recall formulas |
| Ch12 | ch12-tuning-workflow-pipeline.png | 6-step tuning workflow |
| Ch12 | ch12-regularization-path.png | Ridge vs Lasso coefficient paths |
| Ch17 | ch17-encoding-decision-tree.png | Ordinal? → step_integer. Nominal? → step_dummy. etc. |
| Ch18 | ch18-shap-value-anatomy.png | base_value + SHAP values = prediction |
| Ch19 | ch19-conformal-mechanics.png | Calibration residuals → quantile → interval |
| Appendix | appendix-debugging-decision-tree.png | Error type → section lookup flowchart |
| Ch11 | ch11-workflowset-cross-product.png | Preprocessors × models matrix |

### MEDIUM Priority (16)

| Chapter | Filename | Description |
|---------|----------|-------------|
| Ch1 | ch01-workflow-data-flow.png | DataFrame shapes at each pipeline stage |
| Ch3 | ch03-argument-order-reference.png | Correct arg order for 5 common functions |
| Ch4 | ch04-predictor-categories.png | 4 predictor categories with preprocessing needs |
| Ch5 | ch05-gap-splitting.png | Timeline showing train, gap(lag), test |
| Ch7 | ch07-nested-vs-global.png | Side-by-side nested vs global fitting |
| Ch8 | ch08-supervised-vs-filter-steps.png | Filter vs supervised step comparison |
| Ch8 | ch08-time-series-recipe-flow.png | NaN introduction → step_naomit removal pipeline |
| Ch9 | ch09-metric-sensitivity.png | RMSE/MAE/MAPE response to outliers |
| Ch9 | ch09-diagnostic-tests-guide.png | 4-panel test summary cards |
| Ch10 | ch10-cv-variance-vs-v.png | Mean/std RMSE vs number of folds |
| Ch10 | ch10-expanding-vs-sliding-window.png | Expanding vs sliding window CV comparison |
| Ch11 | ch11-error-bar-interpretation.png | Overlapping vs non-overlapping CI scenarios |
| Ch12 | ch12-underfitting-overfitting-spectrum.png | Bias-variance spectrum with model examples |
| Ch14 | ch14-racing-elimination-funnel.png | Sankey: 20 configs narrowing across folds |
| Ch14 | ch14-tune-method-decision.png | Choose between grid/Bayes/SA/racing |
| Ch16 | ch16-pls-vs-pca-comparison.png | Supervised vs unsupervised dimension reduction |
| Appendix | appendix-parameter-cheatsheet.png | Correct vs incorrect param names side by side |

### LOW Priority (4)

| Chapter | Filename | Description |
|---------|----------|-------------|
| Ch1 | ch01-engine-comparison-table.png | Engine capabilities matrix |
| Ch13 | ch13-grid-search-3d-lattice.png | 3D parameter lattice with RMSE colors |
| Ch15 | ch15-formula-combination-tree.png | Combinatorial formula generation |
| Ch16 | ch16-pca-variance-decomposition.png | Feature loadings on components |

---

## Fix Priority Order

### Phase 1: Cross-chapter systematic fixes (fixes 50%+ of issues)
1. Fix `evaluate()` API across 5 chapters (9 occurrences)
2. Fix `arima_reg()` tuple params across 2 chapters (6 occurrences)
3. Fix `spec.fit()` arg order in Ch3 (5 occurrences)
4. Fix metric names in Ch9 (`f_meas`, `roc_auc`, `bal_accuracy`)
5. Fix `fit.engine_fit` → `fit.extract_fit_engine()` in Ch3, Ch6

### Phase 2: Chapter-specific critical fixes
6. Fix supervised step signatures in Ch5, Ch8
7. Fix `step_corr()` → `step_select_corr()` in Ch4, Appendix
8. Fix `rand_forest(mode=)` in Ch6
9. Fix `step_dummy()` default docs in Ch17
10. Fix `compare_priors()` API in Ch22
11. Fix `observation_index` → `observation_id` in Ch18

### Phase 3: High-priority fixes
12. Fix `show_best()`/`collect_metrics()`/`rank_results()` column descriptions in Ch10, Ch11
13. Fix `result.reconciled` → `result.forecasts` in Ch23
14. Fix `generate_recipe_grid()` example in Ch15
15. Fix `n_changepoints` in Ch21, `mode="regression"` in Ch26
16. Fix metrics-return-DataFrame documentation in Ch9

### Phase 4: Medium/Low fixes + diagram generation
17. All remaining medium findings
18. Generate 16 HIGH-priority diagrams
19. Generate 16 MEDIUM-priority diagrams

---

## Notable Positive Finding

**`stacks.predict()` IS implemented** — CLAUDE.md says "predict() is not yet implemented" but `BlendedStack.predict()` is fully functional in source. Ch20's handling is correct. CLAUDE.md should be updated.

---

## Individual Reports

- [Ch1-4 + Appendix](audit-ch01-04.md)
- [Ch5-8](audit-ch05-08.md)
- [Ch9-12](audit-ch09-12.md)
- [Ch13-16](audit-ch13-16.md)
- [Ch17-22](audit-ch17-22.md)
- [Ch23-32](audit-ch23-32.md)
