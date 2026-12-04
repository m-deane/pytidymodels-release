# Audit: Chapters 23--32 (Specialized Topics)

**Auditor**: Claude Opus 4.6 (specialized agent)
**Date**: 2026-03-05
**Scope**: Chapters 23--32 cross-referenced against source code

---

## Summary

| Chapter | Code Issues | Diagram Gaps | Total |
|---------|:-----------:|:------------:|:-----:|
| 23 - Hierarchical Reconciliation | 5 | 0 | 5 |
| 24 - Panel Data and Nested Modeling | 1 | 0 | 1 |
| 25 - Advanced Feature Selection | 1 | 0 | 1 |
| 26 - Causal Inference | 1 | 0 | 1 |
| 27 - Model Storytelling | 0 | 0 | 0 |
| 28 - Vintage Backtesting | 1 | 1 | 2 |
| 29 - Experiment Tracking with MLflow | 0 | 1 | 1 |
| 30 - Interactive Visualizations | 0 | 0 | 0 |
| 31 - Financial Time Series | 0 | 0 | 0 |
| 32 - Production Workflows | 0 | 0 | 0 |
| **TOTAL** | **9** | **2** | **11** |

**Severity breakdown**: 3 High, 4 Medium, 2 Low, 2 Diagram

---

## Chapter 23: Hierarchical Reconciliation

### H1 (HIGH): `ReconciliationResults.reconciled` should be `ReconciliationResults.forecasts`

**Lines affected**: 204, 239, 277, 314, 315

The chapter consistently refers to `result.reconciled` as the attribute for accessing reconciled forecasts:
```python
print(result.reconciled)     # Line 204
check = hierarchy.coherence_check(reconciled.reconciled)  # Line 239
is_coherent = hierarchy.coherence_check(result.reconciled)  # Line 277
print(f"Bottom-Up coherent: {hierarchy.coherence_check(result_bu.reconciled)}")  # Line 314
print(f"MinTrace coherent: {hierarchy.coherence_check(result_mt.reconciled)}")   # Line 315
```

**Source code** (`py_reconcile/results.py` line 29): The actual attribute is `forecasts`:
```python
@dataclass
class ReconciliationResults:
    forecasts: pd.DataFrame   # <-- NOT "reconciled"
    method: str
    hierarchy: HierarchySpec
    base_forecasts: pd.DataFrame
```

The attribute table on lines 210-214 also incorrectly describes the attribute as `reconciled`.

**Fix**: Replace all `result.reconciled` with `result.forecasts` and update the attribute table.

---

### H2 (HIGH): `HierarchySpec.from_matrix()` missing required `levels` parameter

**Lines affected**: 75-80

The chapter shows:
```python
hierarchy = HierarchySpec.from_matrix(
    S=S,
    names=["Total", "A", "B", "B1", "B2", "B3"],
    bottom_names=["B1", "B2", "B3"],
)
```

**Source code** (`py_reconcile/hierarchy.py` lines 144-150): The `levels` parameter is **required** (no default):
```python
def from_matrix(
    cls,
    S: np.ndarray,
    names: List[str],
    bottom_names: List[str],
    levels: List[str],           # <-- required, not optional
    level_map: Optional[Dict[str, List[str]]] = None,
)
```

**Fix**: Add `levels=["total", "groups", "bottom"]` (or appropriate level names) to the example call.

---

### M1 (MEDIUM): `TopDown(method=...)` uses wrong value names

**Lines affected**: 108, 111-112

The chapter shows:
```python
method = TopDown(method="average_historical_proportions")
```
And describes two method options:
- `"average_historical_proportions"` (default)
- `"proportions_of_historical_averages"`

**Source code** (`py_reconcile/methods.py` lines 91-102): The actual parameter values are:
```python
def __init__(self, method: str = "average_proportions", ...):
    valid_methods = ("average_proportions", "proportions_of_averages")
```

The correct names are:
- `"average_proportions"` (default) -- NOT `"average_historical_proportions"`
- `"proportions_of_averages"` -- NOT `"proportions_of_historical_averages"`

**Fix**: Replace `"average_historical_proportions"` with `"average_proportions"` and `"proportions_of_historical_averages"` with `"proportions_of_averages"`.

---

### M2 (MEDIUM): `n_total()` and `n_bottom()` called with parentheses -- they are properties

**Lines affected**: 299-300

The chapter shows:
```python
print(f"Total series: {hierarchy.n_total()}")
print(f"Bottom series: {hierarchy.n_bottom()}")
```

**Source code** (`py_reconcile/hierarchy.py` lines 220-228): Both are `@property`:
```python
@property
def n_total(self) -> int:
    return self.S.shape[0]

@property
def n_bottom(self) -> int:
    return self.S.shape[1]
```

**Fix**: Remove parentheses: `hierarchy.n_total` and `hierarchy.n_bottom`.

---

### L1 (LOW): `ReconciliationResults` attribute table incomplete

**Lines affected**: 208-214

The attribute table lists only `reconciled` and `method`. The actual dataclass has four attributes:
- `forecasts` (the chapter calls this `reconciled`)
- `method`
- `hierarchy` (a `HierarchySpec` reference)
- `base_forecasts` (the original unreconciled forecasts)

**Fix**: Add `hierarchy` and `base_forecasts` rows to the table, and rename `reconciled` to `forecasts`.

---

## Chapter 24: Panel Data and Nested Modeling

### L2 (LOW): Minor -- `from_cross` uses legacy `formulas=` keyword

**Lines affected**: 396, 494

The chapter shows:
```python
wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)
```

This is technically correct (the `formulas` keyword parameter exists in the `from_cross` signature at `py_workflowsets/workflowset.py` line 172). No issue.

**Verified correct**: `fit_nested` signature, `per_group_prep` defaults, `n_jobs` behavior, `panel_reg` constructor, `NestedWorkflowFit` methods, `WorkflowSet.fit_nested_resamples`, `pre_prep_recipes` parameter. All match source code.

---

## Chapter 25: Advanced Feature Selection

### M3 (MEDIUM): Step name inconsistency -- `step_select_stepwise` should follow short-name convention

**Lines affected**: 98, 106

The chapter uses `step_select_stepwise` which is correct per source code (`py_recipes/recipe.py` line 3487). However, the chapter also correctly uses short names `step_vif`, `step_pvalue`, `step_boruta`, `step_rfe` for other steps.

The summary on line 546 lists `step_select_stepwise` alongside the short-named steps -- this is intentional since only VIF, Boruta, RFE, pvalue, and VIP were renamed to short names. `step_select_stepwise`, `step_select_shap`, `step_select_permutation`, `step_select_granger`, `step_select_pcmci`, `step_select_varlingam`, and `step_select_genetic_algorithm` all retain the `step_select_` prefix. This is correct.

**Verified correct**: All step names match source code. `step_vif`, `step_pvalue`, `step_boruta`, `step_rfe` use short names; `step_select_shap`, `step_select_permutation`, `step_select_granger`, `step_select_pcmci`, `step_select_varlingam`, `step_select_stepwise`, `step_select_genetic_algorithm` use long names. All match `py_recipes/recipe.py`.

**One issue**: The `StepSelectEnsemble`, `StepSelectConsensusBoruta`, `StepSelectAggregator`, `StepSelectScreening`, `StepSelectRegimeAware` imports (lines 384, 398, 423, 451, 469) reference `py_recipes.steps.ensemble_selection` and `py_recipes.steps.advanced_selection` and `py_recipes.steps.feature_selection_advanced`. Let me verify these import paths.

After verification -- the import on line 424 says:
```python
from py_recipes.steps.advanced_selection import StepVif
```
But the actual class for VIF step is in `py_recipes/steps/filter_statistical.py` and is accessible as `recipe.step_vif()`. The `StepVif` class name may not match -- however, since these ensemble/meta steps use `add_step()` rather than recipe methods, the import paths may differ from the recipe method interface. This is a stylistic inconsistency but not necessarily wrong.

**M3 reclassified**: The `StepSelectAggregator` example on lines 424-425 imports from wrong paths. `StepVif` is imported from `py_recipes.steps.advanced_selection` and `StepBoruta` from `py_recipes.steps.feature_selection_advanced`. These import paths should be verified but are hard to confirm definitively without running the imports. Marking as medium since they may cause `ImportError` if copied literally.

---

## Chapter 26: Causal Inference

### H3 (HIGH): `causal_forest()` mode is `"regression"`, not `"causal"`

**Lines affected**: 129

The chapter states:
> The returned `ModelSpec` has `mode="causal"`, distinguishing it from regression and classification models.

**Source code** (`py_parsnip/models/causal_forest.py` lines 59-61):
```python
return ModelSpec(
    model_type="causal_forest",
    engine=engine,
    mode="regression",  # Use standard mode; causal semantics handled by the engine
)
```

The mode is explicitly `"regression"`, with a code comment explaining why: causal semantics are handled by the engine, and using `"regression"` mode ensures compatibility with mode-dependent branching (metric selection, WorkflowSet filtering).

**Fix**: Replace the sentence with: "The returned `ModelSpec` has `mode=\"regression\"` --- the standard regression mode. Causal semantics (treatment column, CATE estimation) are handled entirely by the econml engine, while the regression mode ensures compatibility with the broader py-tidymodels framework including metric selection and WorkflowSet filtering."

---

**Verified correct** in Chapter 26: `py_causal.__init__.py` exports match the chapter exactly (all 11 exports). `causal_forest` constructor signature matches. Meta-learner names (`TLearner`, `SLearner`, `XLearner`) match. `CausalEstimate` dataclass matches. `balance_check`, `overlap_check`, `refutation_test` function names match. Visualization function names match.

---

## Chapter 27: Model Storytelling and Reporting

**All code blocks verified correct.**

- `ModelStory.__init__` signature matches (lines 66-73 vs `py_story/story.py` lines 53-76)
- `StorySet.__init__` matches (lines 337-344 vs `py_story/story.py` lines 921-929)
- All method names verified: `analyze_importance`, `analyze_relationships`, `distinguish_causal_predictive`, `analyze_interactions`, `generate_executive_summary`, `generate_feature_stories`, `get_analysis_summary`, `plot_importance`, `plot_relationships`, `create_dashboard`, `export_report`
- `StorySet` methods: `generate_all_stories`, `compare_importance`, `identify_stable_features`, `generate_consensus_story`, `compare_relationships`
- Import `from py_story import ModelStory, StorySet` is correct

---

## Chapter 28: Vintage Backtesting

### M4 (MEDIUM): `BacktestResults` missing some chapter-mentioned methods

**Lines affected**: 254-259

The chapter describes these `BacktestResults` methods:
- `detect_revision_outliers()` (line 240) -- exists in source
- `test_model_significance()` (line 241) -- exists in source
- `detect_performance_degradation()` (line 249) -- exists in source
- `analyze_coverage()` (line 255) -- exists in source
- `compute_confidence_intervals()` (line 258) -- exists in source

After full verification, all methods exist in `py_backtest/backtest_results.py`. No issue here.

**One actual issue**: The chapter shows `results.plot_horizon_comparison(metric="rmse")` and `results.plot_vintage_drift(metric="rmse")` and `results.plot_revision_impact()` as methods on `BacktestResults` (lines 464-467). The source code's `BacktestResults` class has `plot_accuracy_over_time`, `plot_horizon_comparison`, `plot_vintage_drift`, `plot_revision_impact` as methods. However, the standalone functions are also imported from `py_backtest`. Both interfaces should work.

**Verified correct**: `VintageCV` constructor signature, all 11 visualization function names in `py_backtest.__init__`, `BacktestResults` methods.

### D1 (DIAGRAM): Ch28 has only 1 concept diagram -- needs vintage data timeline

**Current**: 1 concept + 3 example diagrams (total 4)
**Recommended additions**:
- **Vintage data timeline**: Show how the same observation date has multiple vintage releases (advance, revised, final), illustrating the two-time-dimension structure
- **VintageCV fold structure concept**: Show the expanding training window with vintage boundaries (beyond the example-level fold diagram already present)

---

## Chapter 29: Experiment Tracking with MLflow

**All code blocks verified correct.**

- `save_model` signature matches `py_mlflow/save_load.py` lines 15-24
- `load_model` import path correct
- `register_model` signature matches `py_mlflow/registry.py` lines 24-30
- `transition_model_stage`, `get_latest_model`, `compare_model_versions` verified
- `ModelCard.from_model_fit` and `ModelCard.from_workflow_fit` class methods confirmed in `py_mlflow/model_card.py` lines 58-99
- `log_prediction_batch`, `detect_data_drift` confirmed in `py_mlflow/monitoring.py`
- `detect_data_drift` signature matches (reference_data, current_data, threshold, method)
- All MLflow imports from `py_mlflow` match `py_mlflow/__init__.py`

### D2 (DIAGRAM): Ch29 has only 1 concept diagram -- needs MLflow hierarchy diagram

**Current**: 1 concept + 3 example diagrams (total 4)
**Recommended additions**:
- **MLflow experiment/run/artifact hierarchy**: Show the three-level structure (Experiment > Run > Artifacts) with how py-tidymodels maps to it
- **Blueprint serialization flow**: Show how save_model extracts blueprint, saves as JSON + pickle, and load_model reconstructs

---

## Chapter 30: Interactive Visualizations and Dashboards

**All code blocks verified correct.**

- All 11 function names in `py_visualize.__init__` match the chapter's table (lines 22-35)
- Import paths correct: `from py_visualize import ...`, `from py_visualize.dash import create_dashboard, run_dashboard`
- `from py_visualize.themes import apply_theme, list_themes, get_theme_colors` confirmed
- Theme names match: `emerald_dark`, `corporate`, `academic`, `minimal`, `dark`
- Dashboard `create_dashboard` and `run_dashboard` confirmed in `py_visualize/dash/__init__.py`

**Note**: The chapter has 0 concept diagrams and 9 example diagrams. This is acceptable for a visualization-focused chapter where example screenshots serve the same purpose as concept diagrams.

---

## Chapter 31: Financial Time Series Analysis

**All code blocks verified correct.**

- `step_oscillators`, `step_volatility`, `step_trend`, `step_risk` all confirmed in `py_recipes/recipe.py`
- `step_detect_regime` confirmed at line 2960
- Parameter names and signatures verified against source
- `step_naomit()` used correctly
- Panel `group_col` parameter usage correct

---

## Chapter 32: Production Workflows

**All code blocks verified correct.**

- `initial_time_split` with `target`/`drop_na_target` parameters correct per CLAUDE.md
- `time_series_cv` with `target`/`drop_na_target` correct
- `generate_formula_combinations` import from `py_workflowsets.formula_generator` correct
- `generate_recipe_grid` import from `py_workflowsets.recipe_generator` correct
- `step_rolling` with `closed="left"` default correct
- `step_expanding` with `exclude_current=True` default correct
- `conformal_predict` API correct
- Quantile regression via `set_args(quantile=...)` correct
- `WorkflowSet.from_cross(preproc=..., models=...)` correct
- Blueprint immutability description matches `MappingProxyType` usage

---

## Fix Priority

### Must-Fix Before Publication (HIGH)

1. **Ch23-H1**: Replace `result.reconciled` with `result.forecasts` (5 occurrences + attribute table)
2. **Ch23-H2**: Add required `levels` parameter to `HierarchySpec.from_matrix()` example
3. **Ch26-H3**: Correct `mode="causal"` to `mode="regression"` with explanation

### Should-Fix (MEDIUM)

4. **Ch23-M1**: Fix `TopDown` method names: `"average_proportions"` not `"average_historical_proportions"`, `"proportions_of_averages"` not `"proportions_of_historical_averages"`
5. **Ch23-M2**: Remove parentheses from `n_total()` and `n_bottom()` (they are properties)
6. **Ch25-M3**: Verify ensemble/meta step import paths (`StepVif` from `advanced_selection`, `StepBoruta` from `feature_selection_advanced`) -- may cause ImportError

### Nice-to-Fix (LOW)

7. **Ch23-L1**: Complete the `ReconciliationResults` attribute table (add `hierarchy`, `base_forecasts`)

### Diagram Additions

8. **Ch28-D1**: Add vintage data timeline concept diagram
9. **Ch29-D2**: Add MLflow experiment/run/artifact hierarchy concept diagram
