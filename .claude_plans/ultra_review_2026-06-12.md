# py-tidymodels Ultra-Review — Cross-Compatibility, API Design & Architecture

**Date:** 2026-06-12
**Scope:** all 20 packages (`py_core`, `py_hardhat`, `py_parsnip`, `py_rsample`, `py_workflows`, `py_recipes`, `py_yardstick`, `py_tune`, `py_workflowsets`, `py_bayes`, `py_interpret`, `py_backtest`, `py_mlflow`, `py_visualize`, `py_stacks`, `py_story`, `py_reconcile`, `py_causal`, `py_sensitivity`, `py_mcp`) plus `react-dashboard/backend` where it consumes the Python API. `reference/` and the venv excluded.
**Method:** 8 parallel read-only audit agents (architecture/import graph; foundation layers; parsnip+engines; recipes; workflows/tune/workflowsets; advanced packages; consumer packages; registration cross-check), every claim verified against source with `file:line` evidence, then synthesized. No code was modified. Findings that CLAUDE.md documents as intentional are classified Info.

---

## 1. Executive Summary

### Overall health by axis

| Axis | Grade | Assessment |
|---|---|---|
| **Architecture** | **B** | The bottom of the stack is verifiably clean (py_core, py_hardhat, py_rsample, py_yardstick, py_reconcile, py_stacks have zero upward imports). Six dependency cycles exist, five with py_parsnip as the hub — a structural consequence of putting convenience methods (`explain`, `sensitivity`, `save_mlflow`) and plugin engines inside Layer 2. One cycle (parsnip⇄bayes) is module-level and import-order-fragile. Two god files have grown ~30–48% past their documented sizes. Metrics and parallel utilities are genuinely centralized (verified: zero engines hand-roll RMSE). |
| **Cross-compatibility** | **C+** | The three-DataFrame contract holds for ~85% of engines, defended by a warn-only validator on every `extract_outputs()`. But the seams break in the less-traveled paths: PyMC stats violate the long format, the racing tuners corrupt their own statistical design, `flatten_folds=True` is broken end-to-end, nested conformal prediction skips recipe baking, and ~18 recipe steps violate the leak-safe default-selector policy in the *primary* fit path. The dashboard executor passes nonexistent kwargs to 14+ recipe steps. |
| **API design** | **B+** | Registration machinery is excellent: all 56 models present at all 6 touchpoints, zero stale entries, zero unreachable engines. Naming discipline is clean at package boundaries. Weaknesses: heavy parameter-name drift *within* py_recipes (`date_col`/`date_column`/`time_column`; `model`/`estimator`/`tree_model`; three meanings of `alpha`), inconsistent deprecation warning categories, and validation timing that varies by code generation (some specs validate at construction, most defer to library errors at fit). |

### Top 10 issues by blast radius

| # | Sev | Issue | Where | Blast radius |
|---|---|---|---|---|
| 1 | **Critical** | Dashboard executor passes nonexistent kwargs to 14+ recipe steps — `TypeError` at construction; in lenient mode the user's configured feature selection is **silently dropped** | `react-dashboard/backend/services/workflow_executor.py:2032-2167, 2616-2658` | Every dashboard run using ~16 catalog steps (all Phase 2+3 selection steps, `step_mutate`, `step_eix`, `step_safe`, …) |
| 2 | **High** | ~18 recipe steps default their columns to all-numeric **including the outcome**, violating the documented leak-safe selector policy — imputers fabricate target values, `StepStationary`/`StepDeseasonalize`/`StepDetrend` transform the target, `StepOutlierTrimmer` drops rows by target value | `py_recipes/steps/impute.py:40-43`, `timeseries_transformations.py:346-352,605-606,873-874`, `feature_engine_steps.py:266-267,424-425`, `vmd.py:217-221`, + more (§5.1 Group C) | Primary `Workflow.fit()` path (preps on full data); silent target leakage / corrupted OOS evaluation |
| 3 | **High** | Racing tuners are statistically invalid: post-burn-in folds all re-labeled `"Fold01"`, mis-specifying the ANOVA blocking factor and silently discarding win/loss observations | `py_tune/tune_race_anova.py:220`, `tune_race_win_loss.py:225`, `racing.py:280,396-398` | Every elimination decision in both racing methods after burn-in |
| 4 | **High** | `WorkflowSet.fit_nested_resamples(flatten_folds=True)` broken end-to-end: default `metric_set(...)` is not iterable → every fold fails (printed warnings only, empty results); even with a metric list, emits wide metrics that `collect_metrics()` cannot read (`KeyError: 'metric'`) | `py_workflowsets/workflowset.py:1905, 2208-2216, 3826` | Entire `flatten_folds=True` feature; suggests zero test coverage |
| 5 | **High** | `NestedWorkflowFit.conformal_predict` calls the inner **ModelFit** (not WorkflowFit) with raw un-baked data, despite docstring claiming recipes are applied — silently wrong intervals for shape-preserving recipes (e.g. `step_normalize`) | `py_workflows/workflow.py:~3160` | All nested + recipe conformal intervals |
| 6 | **High** | All 4 PyMC engines return `stats` in **wide** format (columns `rmse`, `mae`, …) instead of contractual long `metric`/`value` — undocumented drift; every Bayesian `extract_outputs()` warns; consumers filtering `stats['metric']` break | `py_bayes/engines/pymc_linear_reg.py:705-731` (+3 siblings) | All Bayesian fits; `py_visualize/dash/callbacks/model_comparison_cb.py:490` crashes |
| 7 | **High** | Module-level import cycle py_parsnip ⇄ py_bayes: works only because `import py_bayes` sits at the *bottom* of `py_parsnip/__init__.py`; eagerly loads PyMC whenever installed | `py_parsnip/__init__.py:93` ⇄ `py_bayes/engines/pymc_*.py:14-15` | Import-time fragility + startup cost for every consumer of py_parsnip |
| 8 | **High** | `import py_visualize` crashes on base installs: unconditional top-level import of `dash` + `dash_bootstrap_components`, which live only in the `[dashboard]` extra | `py_visualize/__init__.py:13`, `py_visualize/dash/app.py:7-8` | All of py_visualize (`plot_forecast`, `plot_residuals`, …) unimportable without the extra |
| 9 | **High** | `py_mlflow` registry outcome inference is dead code (`blueprint.outcome_name` doesn't exist; role lives in `blueprint.roles["outcome"]`) → always falls back to "first column = outcome", which for TS data is the **date** — `compare_model_versions` silently computes RMSE of predictions vs. dates | `py_mlflow/registry.py:437-447` | Model-version comparison produces garbage or swallowed exceptions |
| 10 | **High** | `StepPls` is supervised (fits `PLSRegression` on the outcome at prep) but absent from the supervised allowlist → in `fit_nested` it silently becomes a **no-op**; related: the univariate selector fallback cannot fire in `fit_nested` (predictors-only prep), so univariate nested TS fits silently emit no lag features | `py_recipes/steps/reduction.py:248,278-284,308`; `py_recipes/selectors.py:584-599` vs `py_workflows/workflow.py:847-849,1173-1176` | Nested fits using PLS or univariate TS recipes silently degrade |

**Near-misses (Medium but wide blast radius):** stratified `vfold_cv` confuses index labels with positions → silently wrong rows on non-RangeIndex data (`py_rsample/vfold_cv.py:286`); `forge()` requires categorical columns the model never uses → predict-time failures on auto-generated future frames (`py_hardhat/mold.py:398-409`, `forge.py:313`); `metric_set(interval_width)` silently returns a wrong number (`py_yardstick/metrics.py:1740,1871`); `NestedWorkflowFit.reconcile()` substring-matches group names — `"S1"` matches `"S11"` → coherent-but-wrong reconciliations (`py_workflows/workflow.py:3931-3937`); py_stacks meta-target falls back to "first unrecognized column" → silently wrong blend weights (`py_stacks/stacks.py:341-351`); FoldContext silently dropped in 3 orchestration paths (§6.1).

### What is verifiably healthy

- **Registration machinery (perfect score):** all 56 models (55 active + deprecated `sarimax_reg`) present at all 6 touchpoints; zero stale entries in MCP metadata or dashboard registries; all 66 `@register_engine` registrations reachable; every spec's default engine registered.
- **Centralization is real:** zero engines hand-roll RMSE outside `metrics_utils`; `py_tune`/`py_workflowsets` `parallel_utils` are pure re-export shims of the canonical `py_workflows/parallel_utils.py`.
- **prep/bake contract:** no step refits during `bake()` (15+ spot checks); `closed='left'` defaults prevent same-row leakage in rolling features.
- **Workflow builder:** genuinely immutable (frozen dataclass, all mutators return `replace(...)`), good double-add guards, good missing-model errors.
- **Blueprint immutability:** deep-freeze with pickle round-trip support; hardhat error messages are exemplary.
- **tune schema:** all 7(+1) tuning methods funnel to one long-format schema (`metric`/`value`/`.resample`/`.config`); yardstick conventions (`metric`/`value`, `.pred`, `r_squared`) hold everywhere — old names survive only as backward-compat fallbacks, never as requirements.
- **FoldContext / VintageContext threading** is correct through `Workflow.fit`, `fit_resamples`, `tune_grid` and both backtest paths.

---

## 2. Measured Dependency Graph (Axis 1)

Edge legend: solid = module-level import; dashed = lazy (function-level) import. Red edges are cycle participants / direction violations.

```mermaid
graph BT
    subgraph L0["Layer 0"]
        core[py_core]
    end
    subgraph L1_6["Core stack (Layers 1–6)"]
        hardhat[py_hardhat]
        parsnip[py_parsnip]
        rsample[py_rsample]
        workflows[py_workflows]
        recipes[py_recipes]
        yardstick[py_yardstick]
    end
    subgraph L7_8["Orchestration (Layers 7–8)"]
        tune[py_tune]
        wsets[py_workflowsets]
    end
    subgraph ADV["Advanced layer"]
        bayes[py_bayes]
        causal[py_causal]
        interpret[py_interpret]
        sensitivity[py_sensitivity]
        mlflow[py_mlflow]
        backtest[py_backtest]
        stacks[py_stacks]
        story[py_story]
        visualize[py_visualize]
        reconcile[py_reconcile]
        mcp[py_mcp]
    end

    hardhat --> core
    parsnip --> hardhat
    parsnip -.-> core
    workflows --> parsnip
    workflows --> recipes
    workflows -.-> hardhat
    recipes -.-> yardstick
    tune --> workflows
    tune -.-> rsample
    tune -.-> recipes
    tune -.-> yardstick
    wsets --> workflows
    wsets -.-> tune
    wsets -.-> backtest
    bayes --> parsnip
    bayes --> hardhat
    bayes --> yardstick
    causal --> parsnip
    causal -.-> visualize
    mlflow --> hardhat
    mlflow -.-> parsnip
    backtest --> rsample
    backtest -.-> story
    backtest -.-> yardstick
    story --> visualize
    story -.-> sensitivity
    mcp -.-> wsets

    parsnip ==>|TOP! cycle| bayes
    parsnip -.->|lazy, hosts engines| causal
    parsnip -.->|lazy cycle| interpret
    parsnip -.->|lazy cycle| sensitivity
    parsnip -.->|lazy cycle| mlflow
    workflows -.->|lazy| interpret
    workflows -.->|lazy| sensitivity
    workflows -.->|lazy| mlflow
    workflows -.->|lazy| reconcile
    visualize -.->|lazy cycle| story
    interpret -.-> parsnip
    sensitivity -.-> parsnip
    sensitivity -.-> recipes

    linkStyle 27,28,29,30,31,32,33,34,35,36 stroke:#cc0000,stroke-width:2px
```

Clean leaf packages (zero outgoing py_* imports): `py_core`, `py_rsample`, `py_yardstick`, `py_reconcile`, `py_stacks`. py_mcp imports everything lazily — correct for the topmost integration layer. The full edge list with per-edge `file:line` evidence is in §3.

### Architecture findings

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| A1 | **High** | **py_parsnip ⇄ py_bayes module-level cycle.** `import py_bayes` at the bottom of parsnip's `__init__` (try/except); bayes engines top-level-import parsnip back. Works only via import ordering; any reorder breaks with partially-initialized-module errors. Eagerly loads PyMC. | `py_parsnip/__init__.py:93`; `py_bayes/engines/pymc_linear_reg.py:14-15` | Invert registration: lazy-registry hook in `engine_registry` so `set_engine("pymc")` triggers `import py_bayes` on demand (mirror the py_causal engine pattern). |
| A2 | Medium | **py_parsnip hosts py_causal's 4 meta-learner engines** (lazy cycle) while py_bayes keeps engines on its own side — two opposite plugin conventions coexist. | `py_parsnip/engines/py_causal_{t,s,r,x}learner.py:23`; `py_causal/__init__.py:23` | Move meta-learner engines into `py_causal/engines/`, register the bayes way (after A1). |
| A3 | Medium | **Lazy-cycle hub:** parsnip⇄interpret, parsnip⇄sensitivity, parsnip⇄mlflow — Layer 2 hard-codes public API names of five higher packages to implement `explain()`/`sensitivity()`/`save_mlflow()`; renames break only at call time. Same pattern repeated in workflow.py. | `py_parsnip/model_spec.py:1658,1810,1861,1922,2434`; `py_workflows/workflow.py:2154-3864` | Short-term: one `_optional.py` accessor per package + a contract test importing each lazy target. Structural: extension registration (higher packages attach methods at their own import time). |
| A4 | Medium | **py_story ⇄ py_visualize cycle** (story→visualize TOP for themes; visualize's dash model-comparison callback lazily needs story). | `py_story/visualizations/themes.py:16`; `py_visualize/dash/callbacks/model_comparison_cb.py:16-17` | Move the comparison plotting functions into py_visualize, or inject via the dashboard composition root. |
| A5 | Medium | **`py_workflows/workflow.py` god file** — 3,983 lines / 169 KB (CLAUDE.md says ~117 KB; +48% doc drift). Three near-parallel implementations of the same 15-method family (WorkflowFit, NestedWorkflowFit, plus parsnip's ModelFit/NestedModelFit). | `py_workflows/workflow.py:152-3967` | Split: `workflow.py` (builder+fit), `workflow_fit.py`, `nested_workflow_fit.py`, `supervised_steps.py`, `forecast_utils.py`; extract shared `ExplainableMixin`/`SensitivityMixin`. |
| A6 | Medium | **`py_parsnip/model_spec.py` god file** — 2,529 lines / 106 KB; lines 904–1606 (~28%) are conformal/MAPIE machinery despite a dedicated `utils/conformal_utils.py` (718 lines) already existing. | `py_parsnip/model_spec.py:904-1606` | Move MAPIE orchestration into `conformal_utils.py`; `ModelFit.conformal_predict` becomes a delegator. |
| A7 | Medium | **`fit_nested` implemented at three layers with divergent semantics**: `ModelSpec.fit_nested` is sequential-only with no OOM guard, no `n_jobs`, no `min_group_size` — CLAUDE.md's "`n_jobs=-1` cannot OOM" is only true via Workflow/WorkflowSet. | `py_parsnip/model_spec.py:396`; `py_workflows/workflow.py:1066`; `py_workflowsets/workflowset.py:1467,2006` | Move the generic group-iteration kernel + `cap_workers_for_large_groups` down to py_core or `py_parsnip/utils/group_utils.py`. |
| A8 | Medium | **Layer leak: `ModelFit.conformal_predict` duck-types Layer-5 PreparedRecipe** (`.recipe`, `.prep()`) to re-prep on calibration splits; on contract drift it **silently falls back to the leaky path** instead of erroring. | `py_parsnip/model_spec.py:985,1255-1278` | Lift re-prep orchestration into `WorkflowFit.conformal_predict`, or define a `Preprocessor` protocol in py_core. |
| A9 | Low | py_recipes (L5) lazily imports py_yardstick (L6) — only core-stack upward edge below yardstick. | `py_recipes/utils/model_fitness.py:202` | Accept a metric callable as a parameter (sole caller is `py_tune/genetic.py:665`, which sits above yardstick). |
| A10 | Low | **Two independent metric implementations** (yardstick vs `metrics_utils`) — structurally forced (parsnip can't import yardstick) but drift-prone (mape ×100 conventions, zero-denominator masking). | `py_yardstick/metrics.py:65-136` vs `py_parsnip/utils/metrics_utils.py:64-103` | Move scalar metric kernels to py_core (Layer 0 exists for this); or pin both with a parity test. |
| A11 | Low | **Stray metric computations** bypassing both homes: inline RMSE in two MCP tools; sklearn.metrics in py_stacks. | `py_mcp/tools/workflowsets.py:799`, `composition.py:562`; `py_stacks/stacks.py:541,585` | Call `py_yardstick.rmse` (legal direction in all three). |
| A12 | Low | **Date/frequency handling scattered across 6 homes**; the tz-aware future-date fix protects only `WorkflowFit.forecast`, not engine-level date generation. | `py_workflows/workflow.py:1689-1696`; `py_parsnip/utils/time_series_utils.py`; `engines/base_ts_engine.py:160`; `engines/skforecast_recursive.py` | Consolidate into `py_parsnip/utils/time_series_utils.py`. |
| A13 | Low | py_backtest reaches theming through py_story (10 lazy imports) which itself just re-wraps py_visualize — 2-hop chain through an unrelated narrative package. | `py_backtest/visualizations/backtest_plots.py:176,304,451,…` | Import theming from py_visualize directly. |
| A14 | Info | **py_core is a live, deliberate Layer-0 foundation** (deep-freeze helpers shared by Blueprint and ModelSpec; zero outgoing imports; architecture tests enforce it) — but undocumented in CLAUDE.md ("19 packages", stack starts at Layer 1). Its absence from docs already broke a deploy once (see `tests/test_architecture/test_deploy_manifest.py:7`). | `py_core/immutable.py`; `py_hardhat/blueprint.py:16`; `py_parsnip/model_spec.py:69,79,89` | Document Layer 0; use it as the landing zone for A7/A10 and shared protocols. |

---

## 3. Full measured edge list

| From | To | Kind | Evidence |
|---|---|---|---|
| py_hardhat | py_core | TOP | `py_hardhat/blueprint.py:16` |
| py_parsnip | py_hardhat | TOP | `py_parsnip/engine_registry.py:19`, `model_spec.py:20`, ~60 engines |
| py_parsnip | **py_bayes** | **TOP (try/except)** | `py_parsnip/__init__.py:93` |
| py_parsnip | py_core | LAZY | `model_spec.py:69,79,89` |
| py_parsnip | py_interpret | LAZY | `model_spec.py:1658,1722,1810,2434` |
| py_parsnip | py_sensitivity | LAZY | `model_spec.py:1861` |
| py_parsnip | py_mlflow | LAZY | `model_spec.py:1922,2519` |
| py_parsnip | py_causal | LAZY | `engines/py_causal_{t,s,r,x}learner.py:23` |
| py_rsample | — | clean | |
| py_workflows | py_parsnip, py_recipes | TOP | `workflow.py:13-14` |
| py_workflows | py_hardhat | LAZY | `workflow.py:2101` |
| py_workflows | py_interpret / py_sensitivity / py_mlflow / py_reconcile | LAZY | `workflow.py:2154,2311,2387,2446,2801,3622,3815,3864` |
| py_recipes | py_yardstick | LAZY | `py_recipes/utils/model_fitness.py:202` |
| py_yardstick | — | clean | |
| py_tune | py_workflows | TOP (shim) | `py_tune/parallel_utils.py:9` |
| py_tune | py_rsample / py_recipes / py_yardstick / py_hardhat | LAZY | `tune.py:1270-1552`, `genetic.py:664-743` |
| py_workflowsets | py_workflows | TOP (shim) + LAZY | `py_workflowsets/parallel_utils.py:9`; `workflowset.py:287,899,1323` |
| py_workflowsets | py_tune / py_recipes / py_rsample / py_yardstick / py_parsnip / py_sensitivity / py_backtest | LAZY | `workflowset.py:625,777,1049,1169,1957`; `auto_ml.py:29-110` |
| py_bayes | py_parsnip, py_hardhat, py_yardstick | TOP | `engines/pymc_*.py:13-16`; `analysis/prior_sensitivity.py:12-13` |
| py_causal | py_parsnip | TOP | `py_causal/__init__.py:23` |
| py_causal | py_visualize | LAZY | `diagnostics.py:298`, `visualizations.py:19` |
| py_interpret | py_parsnip / py_hardhat | LAZY (+TYPE) | `shap_engine.py:15,457,486` |
| py_mlflow | py_hardhat | TOP | `utils/blueprint_utils.py:16` |
| py_mlflow | py_parsnip / py_yardstick | LAZY | `flavor.py:94,334,449`; `monitoring.py:99,481` |
| py_backtest | py_rsample | TOP | `vintage_split.py:10`, `vintage_cv.py:14` |
| py_backtest | py_story / py_yardstick | LAZY | `visualizations/backtest_plots.py:176` (+9); `backtest_results.py:428` |
| py_story | py_visualize | TOP | `py_story/visualizations/themes.py:16` |
| py_story | py_sensitivity | LAZY | `analysis/relationships.py:147,211,284`; `importance.py:154` |
| py_visualize | py_story | LAZY | `dash/callbacks/model_comparison_cb.py:16-17` |
| py_sensitivity | py_recipes / py_hardhat / py_parsnip | LAZY | `preprocess.py:138,285,295`; `ts_utils.py:84` |
| py_reconcile, py_stacks, py_core | — | clean | |
| py_mcp | 11 packages | all LAZY | `py_mcp/tools/*.py` |

---

## 4. Foundation layers (py_hardhat, py_rsample, py_yardstick, py_core)

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| F1 | Medium | **forge() over-requires unused categoricals.** `_extract_factor_levels()` captures levels for *every* object/category column (ignoring its `design_matrix` param); `forge._validate_columns()` then requires them all. `mold("y ~ x1", df)` with an unused categorical `region` → `forge(new_data_without_region, bp)` raises for a column the model never consumes. `_validate_factor_levels` (`forge.py:241-244`) guards against this same over-capture — known failure mode, half-fixed. | `py_hardhat/mold.py:398-409`; `forge.py:313` | Restrict `_extract_factor_levels` to columns in the model spec, or intersect at `forge.py:313`. |
| F2 | **Medium/High** | **Stratified `vfold_cv` confuses index labels with positions.** Collects `data[...].index.tolist()` (labels) but `RSplit.training()` consumes them positionally via `.iloc`. Correct only for default RangeIndex; otherwise `IndexError` or **silently wrong rows**. Non-stratified and `group_vfold_cv` paths are safe. | `py_rsample/vfold_cv.py:286` vs `py_rsample/split.py:87` | `np.where(strata.values == stratum_value)[0]`. |
| F3 | Medium | **Negative `lag` bypasses validation in `initial_time_split`** (only the `date_column` branch calls `parse_period`'s guard) → train/test overlap = leakage. `TimeSeriesCV` validates `lag >= 0`; `initial_time_split` doesn't. | `py_rsample/initial_split.py:354`; `period_parser.py:49-51`; cf. `time_series_cv.py:135-136` | Validate `lag_rows >= 0` after resolution. |
| F4 | Medium | **`time_series_global_cv` deep-copies the full dataset per group** (`copy.deepcopy(cv_global)` duplicates the entire concatenated DataFrame G times). | `py_rsample/time_series_cv.py:555` | Share data; copy only split index containers. |
| F5 | Medium | **`metric_set(interval_width)` silently returns a wrong number.** Signatures diverge — `interval_coverage(truth, lower, upper)`, `interval_width(lower, upper)` (no truth), `winkler_score(truth, lower, upper, alpha)` — and `metric_set`'s dispatcher always calls `fn(truth, estimate)`, so `interval_width` binds `lower=truth, upper=estimate` and returns `mean(estimate − truth)` labeled `interval_width` with no error. | `py_yardstick/metrics.py:1723,1740,1755,1871` | Add a `requires_interval` tag (mirroring `requires_train`) so `metric_set` routes interval kwargs; unify `interval_width` to `(truth, lower, upper)`. |
| F6 | Medium | **mold/forge NaN-categorical asymmetry**: mold hard-errors on NaN categoricals (C6 fix); forge doesn't — with `indicators="none"`, NaN silently maps to code 0. | `py_hardhat/mold.py:224-235,104-110`; no forge equivalent | Mirror the C6 check in forge (predictor categoricals only). |
| F7 | Low | `vfold_cv` permits `v > n` → silently empty assessment folds (`group_vfold_cv` *does* validate). | `py_rsample/vfold_cv.py:129,93` vs `:209-213` | Validate `v <= n`. |
| F8 | Low | `initial_time_split(**kwargs)` swallows typos (`props=0.8` silently ignored); `lag` silently ignored in explicit-date mode. | `py_rsample/initial_split.py:188,217,300-344` | Reject unknown kwargs. |
| F9 | Low | forge docstring promises dtype validation that doesn't exist; `forge(outcomes=True)` with missing `outcome_spec` silently returns `None` while missing `model_spec` raises; extras asymmetry (`dropped_nan_indices` recorded by mold, not forge). | `py_hardhat/forge.py:8-16,33-37,144-154,196` | Align docs/behavior. |
| F10 | Low | Yardstick: fail-silent `except Exception: value = np.nan` in classification metrics hides genuine errors (contrast `metric_set`'s principled re-raise policy); `mase`/`rmsse` param-name divergence (`train`/`m` vs `training_data`/`seasonal_period`); contradictory dead code around the train-less warning. | `py_yardstick/metrics.py:622-627,285-286,1671-1672,14-22,1848-1852` | Adopt the `metric_set` error taxonomy; clean dead code. |
| F11 | Low | TSBlueprint extension fields escape the deep-freeze (mutable list `order`); `Split` is frozen-in-name-only (generated `__eq__`/`__hash__` raise on use). | `py_hardhat/blueprint.py:73-80,158-163`; `py_rsample/split.py` | Freeze extension fields in subclass `__post_init__`. |
| F12 | Info | Old yardstick names (`.metric`/`.estimate`/`prediction`): **no consumer requires them** — they survive only as backward-compat fallbacks (`py_mlflow/registry.py:471-484` checks `.metric` *before* `metric`; `py_visualize/dash/utils/data_processing.py:687-692` checks `.estimate` first — invert priority). Zero `rsq(` call sites repo-wide. | — | Drop or de-prioritize legacy branches. |
| F13 | Info | py_core: clean Layer 0, but `__all__` consists solely of underscore-prefixed names; `initial_split = initial_time_split` alias gives R users a chronological split where R's is random; `describe()` picks the first datetime column found. | `py_core/__init__.py:14`; `py_rsample/__init__.py:48`; `split.py:139-142` | Export public aliases; doc notes. |

---

## 5. py_parsnip + engines (Layer 2)

No Critical/High findings here — the warn-only contract validator (`py_parsnip/engine_registry.py:128-241`) wired into every `extract_outputs()` (`model_spec.py:865-883`) plus centralized `metrics_utils`/`output_ordering` keep drift contained to column naming at the edges. 61/66 engines emit `.pred`; canonical output ordering enforced post-validation.

### Engine column-drift table (engines not listed are fully canonical)

| Engine | Divergence | Sev |
|---|---|---|
| `statsmodels_glm.py:212-213`, `statsmodels_robust_reg.py:182-183` | Coefficients use `conf_low`/`conf_high` instead of `ci_0.025`/`ci_0.975`; no `t_stat`/`vif` → blank CIs in py_visualize/py_story/dashboard | Medium |
| `statsmodels_varmax.py:429-456` | Stats contain **only** aic/bic/order/dates — no rmse/mae/r² rows → varmax silently dropped from `rank_results` and dashboard comparison | Medium |
| `sklearn_bayesian_ridge.py:131-138`, `sklearn_huber_reg.py:131-138` | Outputs lack `model_group_name`/`group` (KeyError for consumers); coefficients bare `variable, coefficient` (not even NaN-padded) | Medium |
| `sklearn_bag_tree.py:269-272` | Classification mode emits `predicted` instead of `fitted`; omits `forecast`/`residuals` | Medium |
| `pyearth_mars.py:276` | Coefficients have **no `variable` column** (`basis_id`/`description`/`coefficient`) — trips a UserWarning on every extraction | Medium |
| `statsmodels_poisson_reg.py:~169` | `z_stat` instead of `t_stat` (defensible for GLM; still a fork) | Low |
| `py_bayes/engines/pymc_*.py` | `term`/`estimate`/`lower_ci`/`upper_ci` + diagnostics columns | Info (documented) — **but see B1 for the undocumented stats violation** |
| Hybrid family, seasonal_reg, neuralprophet, panel, rule_fit, quantile_reg, naive_bayes, causal meta-learners | Additive extra columns or domain-appropriate semantics | Info |

True `metrics_utils` bypassers: only the causal meta-learners (accuracy metrics not meaningful) and varmax (computes none). Boost engines route through `gradient_boosting_utils` → `calculate_engine_metrics`.

### Other parsnip findings

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| P1 | Medium | **Raw-path predict skips schema validation.** Standard path runs `forge()` (column/type/level checks); raw path hands `new_data` to `predict_raw()` unvalidated — missing/renamed exogenous columns become engine-specific KeyErrors or are silently ignored. | `py_parsnip/model_spec.py:651,667,670` | Lightweight column check against the blueprint before dispatching to `predict_raw`. |
| P2 | Low | **NestedModelFit doesn't mirror ModelFit**: `predict` accepts no kwargs (no `type="quantile"`+`alpha`, no `prediction_data`); missing `extract_fit_engine`, `summary`, `explain_plot`, `explain_interactions`, `sensitivity`. | `model_spec.py:1969-1973,2034` vs `:601-607,700,1583,1670,1775,1820` | Mirror the surface or document the subset. |
| P3 | Low | `ModelSpec.set_engine()` doesn't check engine existence — typos surface only at fit. | `model_spec.py:97-110` | Validate against the registry at set time. |
| P4 | Low | `ModelFit.predict` smuggles kwargs via `self.fit_data["_predict_kwargs"]` with finally-cleanup — shared-state mutation, not re-entrant/thread-safe. | `model_spec.py:642-644,695-698` | Pass kwargs explicitly through the engine call. |
| P5 | Low | `custom_engine`/`sklearn_wrapper` factories not exported from `py_parsnip/__init__.py` — deep-import only. | `engines/custom_engine.py`, `engines/sklearn_wrapper.py` | Export. |
| P6 | Low | `sarimax_reg` FutureWarning lives in the convenience function only — direct `ModelSpec(model_type="sarimax_reg")` construction (e.g. deserialized dashboard configs) bypasses it. | `models/sarimax_reg.py:137-144` | Also warn in the engine or ModelSpec `__post_init__`. |
| P7 | Info | Dual-path branch points are exactly 3, all in model_spec.py (fit:205, predict:651, conformal guard:1151 with correct `NotImplementedError` for raw engines). Raw engines do receive baked data on both paths. Registry: zero duplicate registrations; all default engines registered. | — | — |

---

## 6. py_recipes (Layer 5)

### 6.1 Selector-policy compliance (the headline contract)

Of **152 step classes**: **30 compliant** (route omitted columns through `resolve_step_columns()` → `all_numeric_predictors()` + univariate fallback — includes StepLag/Lead/Diff/Rolling/Ewm/Expanding, the transformation family, Normalize/Center/Scale/Range, Zv/Nzv/LinComb, and more); **~60 leak-safe via own logic** (supervised steps excluding `self.outcome`); **~30 require explicit columns** (fine); and **~18 VIOLATIONS** that default to all-numeric/all-columns **including the outcome**:

| Sev | Steps | Evidence | Failure mode |
|---|---|---|---|
| **High** | StepImputeMean/Median/Mode/Knn/Linear/Bag/Roll | `py_recipes/steps/impute.py:40-43,112,185,268,370,462,647` | Imputes the target — forecast frames with NaN future targets get mean-filled |
| **High** | StepVMD | `vmd.py:217-221` | Decomposes the target into modes kept as predictors (`drop_original=False`) — direct leak |
| **High** | StepWinsorizer | `feature_engine_steps.py:266-267` | Caps the target |
| **High** | StepOutlierTrimmer | `feature_engine_steps.py:424-425,462-484` | **Drops rows by target value at bake** → evaluation selection bias |
| **High** | StepStationary | `timeseries_transformations.py:346-352` | Transforms target — directly contradicts CLAUDE.md's own description |
| **High** | StepDeseasonalize, StepDetrend | `timeseries_transformations.py:605-606,873-874` | Transform target in place |
| Medium | StepCleanAnomalies; StepBreakpointDummies; StepSelectPsi; StepSelectVarianceThreshold/Stationary/Seasonal; StepFilterMissing | `timeseries_transformations.py:132-135`; `breakpoint_dummies.py:397-402`; `feature_engine_steps.py:915-966`; `practical_selection.py:508-509,609-610,863-864`; `filters.py:311-312` | Outcome-derived dummies as predictors; trending/NaN-heavy target silently **dropped as a column** |
| Low | StepIndicateNa; StepOther/Novel/Unknown/Integer; StepDummy | `categorical_extended.py:282-284,43-44`; `dummy.py:44-48` | `na_ind_<outcome>` encodes train/test membership; nominal-outcome encoding (classification) |

**Blast radius:** `Workflow.fit()` preps on full data including the outcome (`py_workflows/workflow.py:578`) — these bite in the **primary path**. Masked only in `fit_nested`'s predictors-only prep. **Remediation:** route all Group C defaults through `resolve_step_columns()` like Group A; add a policy test that constructs every step with omitted columns and asserts the outcome is excluded.

### 6.2 Other recipes findings

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| R1 | **High** | **StepPls missing from supervised allowlist** — fits `PLSRegression` on the outcome at prep but isn't listed and declares no `is_supervised`; in `fit_nested`'s predictors-only prep it hits its guard and **silently returns a no-op transformer**. | `py_recipes/steps/reduction.py:248,278-284,308`; `py_workflows/workflow.py:31-125` | Add to the set / set `is_supervised = True`. Conditional omissions: StepLagAuto ccf-mode (`timeseries_auto.py:246-247`), StepTsfresh select_features (`tsfresh_integration.py:229`). No false entries in the set. |
| R2 | **High** | **Univariate fallback can't fire in `fit_nested`**: the fallback (`selectors.py:584-599`) needs the outcome present in prep data, but nested unsupervised prep is predictors-only → univariate nested fits resolve to zero columns and TS steps **silently emit no features** (`PreparedStepLag` with `columns=[]`). | `py_recipes/selectors.py:584-599` vs `py_workflows/workflow.py:847-849,1173-1176` | Thread the outcome name (not the column) into nested prep so the fallback can detect the univariate case; or warn loudly on zero-column resolution. |
| R3 | Medium | **Outcome propagation is fragile**: stamped as plain attribute `data._recipe_outcome` (not `attrs`), survives no pandas op. Recipe re-attaches around each step, but any step that copies/derives data before calling `resolve_selector` loses it → falls back to guessing `{'y','target','outcome'}` with only a UserWarning. | `py_recipes/recipe.py:243-245,6102,6114,6177`; `selectors.py:474-491` | Move to `attrs` (consistent with `_fold_context`) and/or `_metadata`. |
| R4 | Low | FoldContext: prep-side stamping robust (re-stamped per step); bake-side stamped **once** — a mid-pipeline `pd.concat` (e.g. `PreparedStepLag.bake`, `timeseries.py:144-146`) drops attrs for downstream steps. Latent (only 3 steps read it, all at prep). | `py_recipes/recipe.py:6106,6170` | Re-stamp per step in bake too. |
| R5 | Low | Parameter-name drift within recipes (beyond documented quirks): `date_col`/`date_column`/`time_column`; `group_by`/`group_col`; `num_comp`/`n_components`/`n_directions`; `model`/`estimator`/`tree_model`/`surrogate_model`; `random_state`/`seed`/`seed_val`; `top_n`/`n_features`/`n_features_to_select`; `cv` int vs CV-object under one name; three semantics of `alpha`; a third `statistic` (singular) variant on StepImputeRoll. | §Task 4 of recipes audit, e.g. `impute.py:608` | Pick canonical names; add deprecated aliases via the existing `_resolve_deprecated_alias` machinery (`recipe.py:40-93`), which is well-built. |
| R6 | Low | `StepInteract(interactions=None)` crashes with bare TypeError instead of a clean required-arg error. | `interactions.py:57-65` | Validate. |
| R7 | Info | prep/bake contract is sound: **no refit-during-bake found** (15+ spot checks); `closed='left'` rolling defaults prevent same-row leakage. CLAUDE.md names the set `supervised_step_types`; actual name is `_SUPERVISED_STEP_TYPE_NAMES` (doc drift). `StepSelectDomainConstraints` correctly absent. | — | — |

---

## 7. py_workflows / py_tune / py_workflowsets (orchestration)

### 7.1 FoldContext propagation chain

| Call path | Forwards context? |
|---|---|
| `Workflow.fit` (recipe path) | ✅ `workflow.py:578` |
| `Workflow.fit` with `_prepared_recipe=` | ❌ context silently dropped (`workflow.py:566-569`) — stale fold metadata possible |
| `Workflow.fit_nested` (both branches), `Workflow.fit_global` | ❌ no plumbing (`workflow.py:1066-1074,1331-1411`) |
| `fit_resamples`, `tune_grid`, `tune_random`, `tune_sim_anneal`, `tune_bayes`, `tune_genetic` (slow path) | ✅ |
| `tune_race_anova` / `tune_race_win_loss` | ⚠️ degraded — post-burn-in folds get `FoldContext(fold_index=0, n_folds=1)` (acknowledged in comment `tune.py:914-916`, undocumented for users) |
| `WorkflowSet.fit_backtests` / `fit_backtests_grouped` | ✅ FoldContext + VintageContext (`workflowset.py:860-891,1272-1316`) |
| `WorkflowSet.fit_nested_resamples` (standard) | ✅ |
| `fit_nested_resamples(flatten_folds=True)` | ❌ **`workflowset.py:1853`** — fold-aware steps silently see `None` |
| `fit_nested_resamples(pre_prep_recipes=True)` | ❌ prepped once on the **last fold's** training data, reused for every fold (`workflowset.py:1794,1811`) — temporal leakage for expanding windows, undocumented |
| `WorkflowSet.fit_global_resamples` | ❌ `fit_global` has no context param (`workflowset.py:2361`) |

### 7.2 Findings

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| W1 | **High** | **Racing fold-label collision corrupts the statistical test.** Single-element resample lists re-enumerate from 0 → every fold labeled `"Fold01"`; ANOVA uses `.resample` as the MixedLM blocking factor (mis-specified repeated-measures model); win/loss per-resample dict silently overwrites burn-in values. | `tune_race_anova.py:220`; `tune_race_win_loss.py:225`; `racing.py:280,396-398,545-551`; `tune.py:925,1557` | Thread a fold-label offset / use `split.id` through tune_grid. |
| W2 | **High** | **`fit_nested_resamples(flatten_folds=True)` broken end-to-end** (metric_set not iterable → all folds fail with printed warnings + empty results; wide-format fold metrics vs long-format `collect_metrics`). | `workflowset.py:1905,2085-2088,2208-2216,3826`; `py_yardstick/metrics.py:1787-1835` | Use `_compute_metrics_with_train` (already in module at `:45`); emit long rows; **add a test**. |
| W3 | **High** | **`NestedWorkflowFit.conformal_predict` bypasses recipe baking** — calls `group_fit.fit.conformal_predict(...)` (the ModelFit) with raw data; docstring claims recipes are applied. Silently wrong intervals for shape-preserving recipes. | `workflow.py:~3160` vs correct `:1539-1560` | Call `group_fit.conformal_predict(...)` (the WorkflowFit method). |
| W4 | **High** | **FoldContext gaps** (table above): `flatten_folds` fold loop, `fit_global`/`fit_global_resamples`, cached-recipe path. | `workflowset.py:1853,2361`; `workflow.py:566-569` | Add `_fold_context` plumbing; on cached-recipe path, overwrite `prepared_recipe.fold_context`. |
| W5 | Medium | **`fit_global_resamples` ignores the user's `metrics` argument** — hardcodes `[rmse, mae, r_squared]` despite threading `metrics` into the helper. | `workflowset.py:2367-2371,2316,2480` | Use the threaded argument. |
| W6 | Medium | **`WorkflowSet.tune_grid` worker has no try/except** — with `return_exceptions=True`, one failing workflow crashes the whole set with an opaque unpacking TypeError (sibling `_fit_single_workflow_resamples` does this right). | `workflowset.py:803-833` vs `:627-643` | Wrap like the sibling. |
| W7 | Medium | **Row-aligned CV gaps**: alignment only triggers when predictions < test rows AND pre is a PreparedRecipe; backtest paths have **no alignment at all** (raw `.values`); the `>` case (TS horizons) unguarded. | `tune.py:1349-1374,1513-1537`; `workflowset.py:950-951,1368-1369` | Extend `align_truth_to_baked` to backtest paths. |
| W8 | Medium | **Silent empty results in tune fold helpers** when outcome can't be resolved — "successful fits" reported, generic failure later at `select_best`. | `tune.py:1560-1561` | Return an explanatory error string. |
| W9 | Medium | `WorkflowSetNestedResamples.autoplot` ignores metric direction — plots the **worst** workflows as "Top N" for r²; sibling classes do this correctly. Related: its `rank_results` returns empty silently for unknown metrics while siblings raise. | `workflowset.py:3998,4015` vs `:3016-3018`; `:3916` vs `:2964-2970,3255-3256` | Use `_is_lower_better`; raise with available metrics. |
| W10 | Medium | **Silent no-op trap for unlisted supervised steps** (consumption side): predictors-only prep → step either errors (downgraded to warning + global-recipe fallback per group) or silently becomes a no-op selector. Masked in single fits, manifests only in nested paths. | `workflow.py:442-467,838-863,1167-1176`; `workflowset.py:1787-1811` | Typed `MissingOutcomeError` from steps → hard error in workflows; finish the `is_supervised` attribute migration (only 2 classes declare it) and delete the name allowlist. |
| W11 | Low | `n_jobs`: `get_n_workers` silently maps `n_jobs=0` → sequential (sklearn raises); `flatten_folds` fan-out materializes train+test copies per `workflows×groups×folds` item with **no OOM cap** (the exact memory shape the guard was built for); completion banner prints whenever `n_jobs != 1` — true for the default `None`. | `parallel_utils.py:126`; `workflowset.py:2114-2129,2299` | Validate 0; pass `group_count`; gate the banner on `verbose`. |
| W12 | Low | Error-surfacing inconsistency: py_workflows uses `warnings.warn(RuntimeWarning)`, py_workflowsets uses bare `print()` (invisible to filters/pytest); `_fit_single_group` reduces exceptions to `str(e)` (no traceback); 99-of-100-groups-failed "succeeds". | `workflow.py:1062-1064,1250,1260-1262`; `workflowset.py:741,1592,1701,2297` | Standardize on warnings; keep exception objects. |
| W13 | Low | `conformal_predict` signature asymmetry (`cv` missing from nested signature); `WorkflowFit.predict` bakes the outcome even when `recipe_prepped_without_outcome=True` while `conformal_predict` strips it (same hazard, two treatments); `tune_random` doesn't forward `control`/`save_pred`; method tag `'race_win_loss'` vs documented `'race_wl'`. | `workflow.py:1490-1498,3055-3063,1477-1479,1546-1553`; `tune.py:1196-1203,419` | Align. |
| W14 | Info | `per_group_prep` True/False asymmetry — documented. Undocumented 8th tune method `tune_genetic` (schema-compatible; raw fast path is formula-only). `from_cross` is solid (deep-copied recipes, duplicate disambiguation). Workflow builder immutability verified. | `genetic.py:795` | Document tune_genetic. |

---

## 8. Advanced packages (py_bayes, py_interpret, py_backtest, py_stacks, py_reconcile)

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| B1 | **High** | **PyMC stats violate the three-DataFrame contract** — wide single-row frames (`rmse`, `mae`, `r_squared`, `max_rhat` as columns) instead of long `metric`/`value`. CLAUDE.md documents only the *coefficient* divergence; this is undocumented drift. Every Bayesian `extract_outputs()` triggers the validator's UserWarning; `model_comparison_cb.py:490` crashes on `stats['metric']`. | `pymc_linear_reg.py:705-731`; `pymc_poisson.py:622-649`; `pymc_hierarchical.py:988-1015`; `pymc_logistic.py:610-636` | Melt to long format (pattern: `sklearn_linear_reg.py:492-597`). Single-pattern fix × 4 files. |
| B2 | Medium | **SHAP on Bayesian fits crashes with opaque AttributeErrors** (numpy `X_train` has no `.columns`; `pm.Model` has no `.predict`) — docstring promises `NotImplementedError`. | `py_interpret/shap_engine.py:325-339,929,435` vs `:112-115`; `pymc_linear_reg.py:172` | Guard on engine name → clean NotImplementedError (like the existing raw-path check at `:150-156`). |
| B3 | Medium | **`NestedWorkflowFit.reconcile()` substring-matches bottom-series names** — `"S1" in "East/S11"` binds the wrong group's forecasts → coherent-but-wrong reconciliations. | `py_workflows/workflow.py:3931-3937` | Exact last-path-segment match; raise on ambiguity. |
| B4 | Medium | **py_stacks meta-target fallback**: looks for `actual`/`actuals`, then takes the *first column* not in a 3-name exclusion list — `.fold`/`date`/`residual` columns silently become the meta-learner's target. Also: no cross-candidate row alignment (positional stacking). | `py_stacks/stacks.py:341-351,313-340` | Require explicit `outcome` or restrict the fallback. |
| B5 | Medium | **`fit_backtests` hardcodes `"date"`** for fold predictions despite `VintageCV.date_col` being in scope — with `date_column="ds"` per-fold predictions silently lack dates, degrading timeline plots. | `workflowset.py:967-968`; `vintage_cv.py:136` | Use `resamples.date_col`. |
| B6 | Low | Backtest outcome inference: when no candidate is found, emits an **empty metrics frame with no warning** (fails later as a generic rank_results error); `get_vintage_info()` materializes both splits just to count rows (2× vintage work per fold×workflow×group); `vintage_cv()` function still uses `date_col` as canonical while the class deprecates it. | `workflowset.py:917-941,969-971`; `vintage_split.py:282-283`; `vintage_cv.py:109-133,284` | Explicit `outcome_col` param; lazy counting; align naming. |
| B7 | Low | py_bayes: silent ImportError masking at registration (`py_parsnip/__init__.py:93-95` — broken pymc install becomes "No engine registered" much later); `pymc_logistic` posterior subsampling head-slices (early-chain bias the linear engine fixed); `logistic_bayes` cannot participate in stacks/backtests (no `type="numeric"`) — fail-fast but a capability gap. | `pymc_logistic.py:~364-377`; `pymc_linear_reg.py:432-448` | Warn once on import failure; reuse `posterior_sample_indices`. |
| B8 | Low | py_interpret tree-model list stale: includes nonexistent `cubist_rules`, omits `extra_trees` (silently falls to KernelExplainer — correct but orders of magnitude slower, excluded from interactions). | `shap_engine.py:321,1127` | Fix the list. |
| B9 | Low | SimpleEnsemble's fit guard is dead (`_is_fitted = True` unconditionally in `__post_init__`); extra weight keys silently accepted. py_reconcile: no time alignment in `reconcile()` (positional stacking, arbitrary `pred_col` fallback); dead code in `HierarchySpec.from_matrix`. | `stacks.py:662,677-678,652-655`; `workflow.py:3913-3956`; `hierarchy.py:211-216` | Fix guard; align by date. |
| B10 | Info | py_backtest FoldContext/VintageContext threading is **correct**; results schema yardstick-aligned. py_reconcile validation is strong (bottom-block identity, single-root, MinTrace residual checks). CLAUDE.md "5 methods" — actual: 4 classes (OptimalCombination is an alias of `MinTrace("ols")`). | `methods.py:430-431` | Doc fix. |

---

## 9. Consumer packages (py_visualize, py_story, py_mlflow, py_causal, py_sensitivity, py_mcp, dashboard backend)

| ID | Sev | Finding | Evidence | Remediation |
|---|---|---|---|---|
| X1 | **Critical** | **Dashboard executor: 14+ recipe-step branches pass kwargs that don't exist** — verified by AST cross-check against real signatures. Examples: `step_select_ts_stability(n_splits=)` (real: `cv_folds`, missing required `outcome`); `step_select_hsic_lasso(kernel_type=)` (real: `kernel`); `step_select_domain_constraints(monotonicity=)` (real: `monotonic_increasing/_decreasing` — passed unconditionally, **branch can never work**); `step_mutate(new_name=, expression=)` (real: `transformations` dict); `step_select_grouped` missing required `global_step`; `step_select_ts_cv` missing required `cv`; + `step_select_autocorr_filter`, `step_select_fold_aware_importance`, `step_select_for_model`, `step_select_knockoff`, `step_select_univariate(k=)`, `step_filter_chisq(k=)`, `step_eix`, `step_splitwise`, `step_safe`. Strict mode (default): whole run fails. Lenient mode: step **silently dropped** — configured feature selection never runs. The executor's own PM-01..PM-08 comments show this bug class was fixed in other branches; these blocks were missed. | `workflow_executor.py:2036-2163,2549,2610-2658,2837-2846` vs `py_recipes/recipe.py:402,1094,1379,1443,1661,4051,5178,5243,5756,5829,5896,5972,5996,6020,6044` | Map params to real names; thread `outcome=outcome_col`; construct required objects or raise `_RecipeStepConfigError`; **add a CI test that binds every executor call against real Recipe signatures**. |
| X2 | **High** | **`import py_visualize` crashes without the `[dashboard]` extra** (top-level `dash` import; dash is not a core dep). | `py_visualize/__init__.py:13`; `dash/app.py:7-8`; `pyproject.toml:100-103,153-154` | Lazy-import dash inside `create_dashboard`/`run_dashboard` with an actionable ImportError. |
| X3 | **High** | **py_mlflow registry evaluates against the wrong column**: probes nonexistent `blueprint.outcome_name` (role lives in `blueprint.roles["outcome"]`) → always falls back to first column = often the **date**. | `py_mlflow/registry.py:437-447,487-488`; cf. correct pattern `model_spec.py:742` | `blueprint.roles.get("outcome", [None])[0]`; fail loudly instead of guessing. |
| X4 | Medium | **py_story `StorySet` performance comparison never renders**: assumes wide stats (`stats['rsq']`, `stats['rmse']`) against the long-format contract — both lookups always False → section silently omitted for **every** model set (its own `model_narrator.py:863-865` consumes the long format correctly). | `py_story/story.py:1559-1584` | `stats.loc[stats['metric'].eq('rsq'), 'value']` with split filtering. |
| X5 | Medium | **py_visualize dash partial-residuals crashes on PyMC coefficients** — unguarded `coefficients['variable']`/`['coefficient']` (line 762 of the same file handles both conventions; py_story has rename shims to reuse). | `py_visualize/dash/utils/data_processing.py:483-487` vs `:762`; `py_story/visualizations/coefficient_plots.py:82-104` | Apply the shim. |
| X6 | Medium | **py_sensitivity "baked" engines bypass the public predict API** (`fit_data['model']` → `estimator.predict(X)`): for raw-path engines SARIMAX interprets the first arg as `start` — failure caught but **misdiagnosed** ("Verify the estimator was fitted on the same feature columns"). Raw-default methods route correctly except the history-buffer branch. | `py_sensitivity/engines/_common.py:16-32,140-167,199-242`; `pfi.py:200-206` | Detect raw-path fits up front → `IncompatibleMethodError` suggesting `perturb='raw'`. |
| X7 | Low | py_mlflow pyfunc wrapper hardcodes `type="numeric"` → classification fits fail at serving; `save_model(signature="auto")` without `input_example` calls `model.predict(None)`. | `flavor.py:506,104-106` | Branch on `spec.mode`; guard. |
| X8 | Low | PyMC coefficient degradation in consumers: py_mcp comparison tables filter to available columns → render with **no name/value columns**; py_story importance maps `term` but not `estimate` → silent NaNs with a false "non-linear model?" diagnosis. | `py_mcp/tools/workflowsets.py:960-962,1141,1229,2664`; `py_story/analysis/importance.py:197-270` | Apply the `term→variable`/`estimate→coefficient` shim before display. |
| X9 | Low | `_maybe_fallback_to_baked` silently overrides an explicit user `perturb='raw'` choice (warning only; documented decision). py_mcp error mapping is exact-type not isinstance. | `py_sensitivity/core.py:187-210`; `py_mcp/errors.py:104-107` | Honor explicit choices / use isinstance. |
| X10 | Info | **Healthy:** MCP metadata in perfect sync (zero mismatches both directions; note constants actually live in `py_mcp/tools/_model_constants.py`, re-exported via `metadata.py` — CLAUDE.md doc drift; 82 tools vs "~80"). MODEL_FACTORIES in sync incl. conditional blocks. py_causal fully contract-compliant. py_mlflow flavor round-trips both fit paths with mutation-safety and path-traversal guards. py_sensitivity public surface clean; **PyALE listed in the `[sensitivity]` extra but never imported** (ALE is vendored — dead extra weight, stale comment `pyproject.toml:124-127`). Executor's fail-fast posture is good *outside* the broken branches. | — | — |

---

## 10. API design summary (Axis 3)

- **Lifecycle consistency:** spec → fit → predict → extract_outputs holds across all categories; the deliberate exceptions (logistic_bayes prediction types, causal CATE semantics) are documented. The main gap is NestedModelFit/NestedWorkflowFit not mirroring their single-fit counterparts (P2, W13).
- **Naming discipline:** clean at package boundaries (snake_case functions, PascalCase classes, consistent `fit_/collect_/extract_/plot_` verbs). The drift is concentrated *inside* py_recipes step signatures (R5) and a handful of cross-package divergences (`mase` vs `rmsse` params, F10; backtest `date_col` vs `date_column`, B6).
- **Defaults audit:** the known `per_group_prep` asymmetry is documented (Info). Undocumented asymmetries found: nested `conformal_predict` lacking `cv`, `predict` vs `conformal_predict` outcome-stripping divergence (W13), `pre_prep_recipes` leakage semantics undocumented (§7.1).
- **Error handling:** hardhat is the gold standard (actionable messages with rename snippets). Validation timing varies by generation: newer specs (boost_tree, arima_reg, neural_prophet_reg, stl_reg) validate at construction; older ones defer to library errors. The one documented footgun with no guard: `exp_smoothing(trend="none")` fails deep in statsmodels (`exp_smoothing.py:29-31,99-103`; constructor call outside the engine's try/except at `statsmodels_exp_smoothing.py:106,127`) — **add the 3-line guard**.
- **Deprecation hygiene:** `sarimax_reg` → `FutureWarning` (visible); `tune_random(n=)` and recipe aliases → `DeprecationWarning` (suppressed by default outside pytest — end users never see them). Standardize on `FutureWarning` for user-facing deprecations (`sarimax_reg.py:137-144` vs `tune.py:1178-1185`, `recipe.py:72-78`).
- **R fidelity:** intentional divergences (mold/forge argument order matches R hardhat; `lags=` list vs R's single lag; metric/value vs .metric/.estimate) are coherent. One unflagged trap: `initial_split` aliased to the *chronological* `initial_time_split` where R's `initial_split` is random (F13).
- **Doc drift roll-up (all Info, fix in CLAUDE.md):** "19 packages" → 20 (py_core missing); "52 models/51 active" → 56/55 (meta-learners post-date the count); "60 engines/51 files" → 66 registrations/62 files; workflow.py "~117KB" → 169KB; model_spec.py "~81KB" → 106KB; `supervised_step_types` → `_SUPERVISED_STEP_TYPE_NAMES`; metadata location `metadata.py` → `_model_constants.py`; reconcile "5 methods" → 4 classes; frontend "All 44 models" comment → 56; undocumented `tune_genetic`.

---

## 11. Remediation roadmap

**P0 — correctness, silent-wrong-answer class (do first):**
1. Fix the 14 dashboard executor step branches + add a signature-binding CI test (X1).
2. Route the ~18 Group C recipe-step defaults through `resolve_step_columns()` + policy test (§6.1).
3. Fix racing fold labels (W1), `flatten_folds` (W2), nested conformal baking (W3).
4. Melt PyMC stats to long format (B1) — mechanical, 4 files.
5. Fix `vfold_cv` stratified label/position bug (F2) and `initial_time_split` negative-lag (F3).

**P1 — loud-failure & contract hygiene:**
6. py_visualize lazy dash import (X2); py_mlflow blueprint roles fix (X3); StorySet long-stats fix (X4).
7. `StepPls` supervised registration + univariate-fallback-in-nested conflict (R1, R2).
8. forge over-required categoricals (F1); `metric_set` interval routing (F5); reconcile exact matching (B3); stacks explicit outcome (B4).
9. Engine column-name normalization: `conf_low/conf_high` → `ci_0.025/ci_0.975`; varmax accuracy rows; pad bayesian_ridge/huber; mars `variable` column (§5).
10. FoldContext gaps (W4); `fit_global_resamples` metrics (W5); `WorkflowSet.tune_grid` error wrapping (W6).
11. exp_smoothing value-domain guard; standardize FutureWarning.

**P2 — structural (schedule, don't rush):**
12. Break the parsnip⇄bayes cycle via lazy engine registration (A1); move causal engines (A2); `_optional.py` accessors + contract tests for the lazy-cycle hub (A3).
13. Split the two god files (A5, A6); move conformal orchestration to `conformal_utils` (A6, A8).
14. Outcome propagation via `attrs` (R3); finish `is_supervised` attribute migration and delete the name allowlist (W10).
15. Consolidate date/frequency handling (A12); metric kernels to py_core (A10).
16. Update CLAUDE.md (doc-drift roll-up, §10).

**Testing gaps implied by findings:** `flatten_folds=True` (W2), racing statistics (W1), nested conformal with recipes (W3), dashboard executor step construction (X1), stratified vfold with non-RangeIndex (F2), PyMC consumer paths (B1/X5/X8) — none of these failure modes can survive a test that exercises the path once.

---

*Generated by an 8-agent parallel ultra-review on branch `claude/library-ultra-review-prompt-kh0t6w`. Read-only audit; no library code was modified.*
