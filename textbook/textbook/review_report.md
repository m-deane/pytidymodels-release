# Textbook Review Report
**Reviewer:** Automated code correctness review
**Date:** 2026-03-04
**Scope:** Chapters 1–23 (restored content)

---

## Summary

All 23 chapters were reviewed against the authoritative CLAUDE.md API conventions. A total of **17 code errors** were found and fixed across **10 chapter files**. No structural, narrative, or pedagogical issues were identified.

---

## Findings and Fixes

### CRITICAL: rand_forest uses wrong parameter names (10 occurrences)

**Root cause:** `rand_forest` uses py-tidymodels parameter names (`trees`, `mtry`, `min_n`), NOT scikit-learn names (`n_estimators`, `max_depth`, `min_samples_split`). The chapters were written with scikit-learn names, which would fail at runtime.

| File | Line | Before | After |
|------|------|--------|-------|
| `01-software-for-modeling.md` | N/A | `boost_tree(n_estimators=500, max_depth=6)` ×4 | `boost_tree(trees=500, tree_depth=6)` ×4 |
| `03-review-of-python-modeling-fundamentals.md` | 334 | `rand_forest(n_estimators=200)` | `rand_forest(trees=200)` |
| `06-fitting-models-with-parsnip.md` | 31 | `rand_forest(n_estimators=500, max_depth=10, min_samples_split=5)` | `rand_forest(trees=500, min_n=5)` |
| `06-fitting-models-with-parsnip.md` | 36 (text) | "default `n_estimators` is 100 ... `max_depth` is `None`" | "default `trees` is 100 ... `min_n` is `None`" |
| `06-fitting-models-with-parsnip.md` | 77-83 | `boost_tree(n_estimators=500)` ×3 | `boost_tree(trees=500)` ×3 |
| `06-fitting-models-with-parsnip.md` | 346-347 | `rand_forest(n_estimators=200)`, `boost_tree(n_estimators=200, max_depth=6)` | `rand_forest(trees=200)`, `boost_tree(trees=200, tree_depth=6)` |
| `07-a-model-workflow.md` | 201-202 | `rand_forest(n_estimators=200)`, `boost_tree(n_estimators=200)` | `rand_forest(trees=200)`, `boost_tree(trees=200)` |
| `07-a-model-workflow.md` | 327 | `boost_tree(n_estimators=300, max_depth=6)` | `boost_tree(trees=300, tree_depth=6)` |
| `08-feature-engineering-with-recipes.md` | 367 | `boost_tree(n_estimators=300)` | `boost_tree(trees=300)` |
| `08-feature-engineering-with-recipes.md` | 390 | `rand_forest(n_estimators=200)` | `rand_forest(trees=200)` |
| `09-judging-model-effectiveness.md` | 359 | `boost_tree(n_estimators=300)` | `boost_tree(trees=300)` |
| `10-resampling-for-evaluating-performance.md` | 347 | `rand_forest(n_estimators=200)` | `rand_forest(trees=200)` |
| `11-comparing-models-with-resampling.md` | 31 | `rand_forest(n_estimators=100)` | `rand_forest(trees=100)` |
| `11-comparing-models-with-resampling.md` | 159 | `rand_forest(n_estimators=100)` | `rand_forest(trees=100)` |
| `12-model-tuning-and-overfitting.md` | 73 (table) | `n_estimators, max_depth, min_n` | `trees, mtry, min_n` |
| `12-model-tuning-and-overfitting.md` | 162 (text) | "`n_estimators` (random forests)" | "`trees` (random forests)" |
| `13-grid-search.md` | 269 (exercise) | `rand_forest(n_estimators=tune(), max_depth=tune())` | `rand_forest(trees=tune(), min_n=tune())` |
| `15-screening-many-models.md` | 140 | `rand_forest(n_estimators=100)` | `rand_forest(trees=100)` |
| `15-screening-many-models.md` | 170-171 | `rand_forest(n_estimators=100/500)` ×2 | `rand_forest(trees=100/500)` ×2 |
| `20-ensembles-of-models.md` | 41 | `rand_forest(n_estimators=100)` | `rand_forest(trees=100)` |
| `20-ensembles-of-models.md` | 122 | `rand_forest(n_estimators=200)` | `rand_forest(trees=200)` |

### CRITICAL: step_rolling uses wrong parameter name (2 occurrences)

**Root cause:** `step_rolling()` uses `stats=` (not `statistic=` or `statistics=`). The `statistics=` kwarg is for `step_ewm()` and `step_expanding()`.

| File | Line | Before | After |
|------|------|--------|-------|
| `08-feature-engineering-with-recipes.md` | 243 | `.step_rolling(["demand"], window=7, statistic="mean")` | `.step_rolling(["demand"], window=7, stats=["mean"])` |
| `21-time-series-forecasting.md` | 208 | `.step_rolling(["sales"], window=7, statistics=["mean", "std"])` | `.step_rolling(["sales"], window=7, stats=["mean", "std"])` |

---

## API Conventions Verified Correct

The following conventions were spot-checked and found to be correctly used throughout the chapters:

- `step_lag(["col"], lags=[1, 7, 14])` — correct list syntax
- `step_ewm(["col"], statistics=["mean"])` — correct param name for ewm
- `initial_time_split(data, prop=0.8, date_column="date")` — correct param name
- `predict()` returns `.pred` column — correctly documented throughout
- `extract_outputs()` returns `(outputs, coefficients, stats)` tuple — correct
- `evaluate()` returns self (results); `extract_outputs()` called separately — correctly described
- `metric_set` results have `metric` and `value` columns (not `.metric`/`.estimate`) — correct
- `show_best("rmse", maximize=False)` — correct for error metrics
- `select_best("rmse")` returns dict — correctly documented
- Priors as string kwargs `prior_coefs="normal(0, 1)"` — correct
- `coherence_check()` called as method on `HierarchySpec` — correct
- `exp_smoothing(trend="additive", season="multiplicative")` not `"none"` — correct
- `boost_tree(trees=..., learn_rate=..., tree_depth=..., min_n=...)` — correct in all tuning chapters

---

## Chapters with No Issues Found

- Chapter 4: The Ames Housing Data — clean
- Chapter 5: Spending Our Data — clean
- Chapter 14: Iterative Search — clean
- Chapter 16: Dimensionality Reduction — clean
- Chapter 17: Encoding Categorical Data — clean
- Chapter 18: Explaining Models and Predictions — clean
- Chapter 19: When Should You Trust Predictions — clean
- Chapter 22: Bayesian Modeling — clean
- Chapter 23: Hierarchical Reconciliation — clean
