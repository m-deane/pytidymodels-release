# Iteration 3: Library Gap Code Verification

**Date:** 2026-03-06
**Method:** Grep/Read searches across the full py-tidymodels codebase to verify each of the 16 HIGH-priority claimed gaps.

## Summary

Of the 16 features claimed to be MISSING, **5 are actually present** (LOO-CV, WAIC, posterior predictive, ALE plots, ICE plots), **1 is partially present** (group k-fold CV -- time-series variant exists but not standard group k-fold), and **10 are genuinely missing**.

## Verification Table

| # | Feature | Claimed Missing From | Actually Missing? | Partial? | Effort | Notes |
|---|---------|---------------------|-------------------|----------|--------|-------|
| 1 | **Target encoding** | py_recipes | **YES - Missing** | No | Low | Referenced in docs/quickstart/dashboard but no implementation exists in `py_recipes/steps/`. Dashboard executor falls back to `step_dummy` with a warning (`workflow_executor.py:741`). Sphinx docs reference `step_target_encode` but the function doesn't exist. Wrap `sklearn.preprocessing.TargetEncoder` (sklearn 1.3+). |
| 2 | **MICE imputation** | py_recipes | **YES - Missing** | No | Low | Only univariate imputation exists (mean, median, mode, KNN, bag, linear, roll). No `IterativeImputer` wrapper. Wrap `sklearn.impute.IterativeImputer` (experimental but stable). |
| 3 | **WoE encoding** | py_recipes | **YES - Missing** | No | Medium | No references found anywhere in `py_recipes/`. Would need `category_encoders.WOEEncoder` or custom implementation. Less common than target encoding. |
| 4 | **TPE (Tree-Parzen Estimators)** | py_tune | **YES - Missing** | No | Medium | No Optuna or TPE references anywhere in `py_tune/`. Would require adding Optuna as a dependency or custom TPE implementation. Current Bayesian optimization uses GP surrogate only. |
| 5 | **Hyperband / Successive Halving** | py_tune | **YES - Missing** | No | Medium | No Hyperband or HalvingGridSearch references in `py_tune/`. Could wrap `sklearn.model_selection.HalvingGridSearchCV` or Optuna's pruning. Racing methods (ANOVA, win/loss) provide a similar early-stopping concept but are not multi-fidelity. |
| 6 | **RMSSE metric** | py_yardstick | **YES - Missing** | No | Low | No `rmsse` function. `mase()` exists with the same scaling denominator concept. RMSSE = `sqrt(mean(e^2) / naive_scale)`. ~20 lines to add alongside `mase()`. |
| 7 | **WAPE metric** | py_yardstick | **YES - Missing** | No | Low | No `wape` function. Formula: `sum(|e_i|) / sum(|y_i|)`. ~15 lines to add. Widely used in retail/supply chain. |
| 8 | **LOO-CV (PSIS-LOO)** | py_bayes | **NO - Present** | N/A | N/A | **ALREADY IMPLEMENTED.** All 4 PyMC engines compute LOO via `az.loo(trace, scale="deviance")`. Results stored in stats DataFrame as `loo`, `loo_se`, `loo_p`. See `pymc_linear_reg.py:665`, `pymc_hierarchical.py:902`, `pymc_logistic.py:575`, `pymc_poisson.py:568`. |
| 9 | **WAIC** | py_bayes | **NO - Present** | N/A | N/A | **ALREADY IMPLEMENTED.** All 4 PyMC engines compute WAIC via `az.waic(trace, scale="deviance")`. Results stored as `waic`, `waic_se`. See `pymc_linear_reg.py:664`, `pymc_hierarchical.py:901`, `pymc_logistic.py:574`, `pymc_poisson.py:567`. |
| 10 | **Posterior predictive checks** | py_bayes | **NO - Present** | N/A | N/A | **ALREADY IMPLEMENTED.** All regression engines support `predict(type="predictive")` which generates posterior predictive samples (with observation-level noise). `pymc_linear_reg.py:456-479` samples intercept + beta + sigma and adds noise. `pymc_hierarchical.py:577`, `pymc_poisson.py:361` also support it. This IS posterior predictive checking via the predict interface. However, there is no standalone `ppc_check()` diagnostic function that generates visual PPC summaries -- that would be an enhancement. |
| 11 | **LIME** | py_interpret / py_story | **YES - Missing** | No | Medium | No LIME references anywhere in `py_interpret/` or `py_story/`. Only SHAP-based explanations exist. Would need `lime` package as dependency. |
| 12 | **ALE plots** | py_interpret / py_story | **NO - Present** | N/A | N/A | **ALREADY IMPLEMENTED** in `py_story/analysis/ale_curves.py`. Full implementation with `compute_ale()`, `compute_ale_all_features()`, and `plot_ale()` functions. Custom implementation (no external ALE dependency needed). The `relationships.py` fallback warning is misleading -- the actual implementation exists in `ale_curves.py`. |
| 13 | **ICE plots** | py_interpret / py_story | **NO - Present** | N/A | N/A | **ALREADY IMPLEMENTED** in `py_story/visualizations/relationship_plots.py:332` and `py_story/analysis/relationships.py:228`. The `RelationshipAnalyzer` class computes ICE curves and `relationship_plots.py` has `create_ice_plot()`. |
| 14 | **Temporal reconciliation** | py_reconcile | **YES - Missing** | No | High | `py_reconcile/` has only cross-sectional (hierarchical) reconciliation: BottomUp, TopDown, MinTrace, OptimalCombination. No temporal or cross-temporal reconciliation. Would need significant new infrastructure (temporal aggregation matrices, temporal hierarchy spec). |
| 15 | **Group k-fold CV** | py_rsample | **Partially** | Yes | Low | `time_series_nested_cv()` provides group-aware TIME SERIES CV (rolling window per group). Standard (non-temporal) `group_vfold_cv()` where entire groups are held out as test sets is NOT implemented. `vfold_cv()` has `strata` param but not `groups`. Wrapping `sklearn.model_selection.GroupKFold` would be ~30 lines. |
| 16 | **Out-of-fold enforcement in stacks** | py_stacks | **YES - Weakness** | Partial | Low | `_prepare_meta_features()` (`stacks.py:224`) accepts any DataFrame with `.pred` and `actual` columns. It does NOT validate that predictions are out-of-fold. The `add_candidates()` docstring says "Results from workflow_set.fit_resamples()" which would produce OOF predictions, but nothing prevents passing in-sample predictions. No `RSplit` or fold-ID validation. Adding a check for `.fold_id` or `.config` column would be a low-effort safeguard. |

## Corrected Counts

| Category | Claimed Missing | Actually Missing | Actually Present | Partial |
|----------|----------------|-----------------|-----------------|---------|
| py_recipes | 3 | 3 | 0 | 0 |
| py_tune | 2 | 2 | 0 | 0 |
| py_yardstick | 2 | 2 | 0 | 0 |
| py_bayes | 3 | 0 | 3 | 0 |
| py_interpret/py_story | 3 | 1 | 2 | 0 |
| py_reconcile | 1 | 1 | 0 | 0 |
| py_rsample | 1 | 0 | 0 | 1 |
| py_stacks | 1 | 0 | 0 | 1 |
| **TOTAL** | **16** | **9** | **5** | **2** |

## Key Corrections to Prior Audit

The original audit **overcounted gaps by 31%** (claimed 16, actually 9-11 depending on how you count partials). The most significant errors:

1. **py_bayes was fully wrong** (3/3): LOO-CV, WAIC, and posterior predictive are all implemented across all 4 engines. The audit likely searched for standalone diagnostic functions rather than looking inside the engine `predict()` and `_extract_outputs()` methods.

2. **py_story/py_interpret was mostly wrong** (2/3): ALE and ICE are both implemented in py_story. Only LIME is genuinely missing.

3. **py_stacks is a design choice, not a bug**: The stacks module relies on the user passing `fit_resamples()` output (which is inherently OOF). Enforcing it programmatically would be nice but calling it a "missing feature" overstates it.

## Implementation Priority (Genuinely Missing Only)

### Quick Wins (Low effort, high value)
1. `rmsse()` in py_yardstick (~20 lines)
2. `wape()` in py_yardstick (~15 lines)
3. `step_target_encode()` wrapping sklearn TargetEncoder (~50 lines)
4. `step_impute_mice()` wrapping sklearn IterativeImputer (~50 lines)
5. `group_vfold_cv()` wrapping sklearn GroupKFold (~30 lines)
6. OOF validation in `py_stacks._prepare_meta_features()` (~10 lines)

### Medium Effort
7. LIME integration in py_interpret (~200 lines)
8. TPE tuning via Optuna integration (~300 lines)
9. Hyperband via sklearn HalvingGridSearchCV (~200 lines)
10. WoE encoding step (~100 lines)

### High Effort
11. Temporal reconciliation in py_reconcile (~500+ lines, new hierarchy type)
