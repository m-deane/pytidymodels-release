# Cross-Compatibility Ultra-Review — Consolidated Report

**Date:** 2026-06-26
**Scope:** Integration/cross-compatibility of the core `py_*` library (source of truth) against its consumers — the React dashboard (frontend catalogs + backend executor), the `_md/` example notebooks, the `quickstart/` guides, and `docs/*.rst` — consolidating the recent API changes.
**Method:** multi-agent Workflow — canonical API ledger built by introspecting the **installed** package → 6 parallel per-surface auditors diffed each consumer against the ledger → every candidate adversarially verified (reproduced a real `TypeError`/`AttributeError`/silent-drop under the venv, or refuted). 30 agents, ~2.3M tokens.

## Headline

- **Canonical ledger:** 56 model factories, 152 `Recipe.step_*` methods, 19 orchestration methods — **zero introspection failures**.
- **23 candidate drift patterns verified → 21 CONFIRMED, 2 refuted.**
- **The library is the source of truth and is overwhelmingly correct.** Every confirmed defect is **consumer-side drift** (docs/notebooks/quickstart/dashboard lagging the API), with two exceptions noted as *library-internal inconsistency* (granger wrapper under-exposes its dataclass; four step classes exist but are unwired to `Recipe`) — handled consumer-side here.
- **Dashboard catalog↔signature parity (fe-models, be-exec) came back CLEAN** — the existing parity tests (`test_catalog_parity.py`, `test_recipe_step_parity.py`, `test_tscv_catalog_parity_2026_06_24.py`) are holding. All confirmed dashboard issues were in the *recipe catalog* (3) only.

## Confirmed findings (21)

### Real code defects (highest value)
| # | id | sev | surface | fix |
|---|----|-----|---------|-----|
| 1 | `forecast-h-vs-horizon` (→ py_mcp/tools/metadata.py:503) | High | MCP codegen | `forecast(h=30, freq="D")` is emitted to MCP users as copy-paste code and raises `TypeError` → `forecast(horizon=30)` |
| 2 | `step-select-granger-phantom-bidirectional` | Medium | backend executor | executor `:3177` forwards only `outcome`+`max_lag`, silently dropping the real `alpha` (changes selected feature set) → forward `alpha` |

### Dashboard recipe catalog (recipeSteps.ts)
| # | id | sev | fix |
|---|----|-----|-----|
| 3 | `missing-new-steps-locf-cumcount-hampel` | Medium | `step_impute_locf` / `step_cumcount_sign` / `step_hampel` are real `Recipe` methods with **no palette entry** (2 exist only as dangling search keywords) → add 3 `StepDefinition`s (backend dispatches via generic `_generic_recipe_step`, no executor change) |
| 4 | `step-rolling-phantom-min-periods` | Low | catalog exposes `min_periods` on `step_rolling` (not a real param; silently dropped — dead control) → remove (keep it on `step_expanding`, where it is real) |
| — | (granger `bidirectional` phantom control) | — | part of #2 — remove the dead `bidirectional` control from the catalog |

### Notebook
| # | id | sev | fix |
|---|----|-----|-----|
| 5 | `ta-steps-date-column-vs-date-col` | Medium | `_md/34`: `step_oscillators/volatility/trend(date_column=…)` → `date_col=` (real `TypeError` masked by the notebook's `except` as a fake "needs pytimetk"; pytimetk 2.4.1 **is** installed) |

### QuickStart guides
| # | id | sev | fix |
|---|----|-----|-----|
| 6 | `exp-smoothing-tbats-seasonal-periods` | High | `seasonal_periods=` → `seasonal_period=` (singular) on `exp_smoothing`/`tbats_reg` (7 occurrences, 2 files) + correct the stale `tbats_reg` signature block |
| 7 | `forecast-h-arg` | High | `GETTING_STARTED_GUIDE.md`: `fit.forecast(h=30)` → `horizon=30` (the first example a new user runs) |
| 8 | `time-series-cv-n-splits` | High | `time_series_cv(data, n_splits=5)` → valid call with required `date_column/initial/assess` (+ `slice_limit`) |
| 9 | `from-groups-group-cols` | Medium | `HierarchySpec.from_groups(group_cols=…)` → `levels=` (2 files) |
| 10 | `value-transform-inplace-default-stale` | Low | `COMPLETE_RECIPE_REFERENCE.md`: 6 transform signature headers still show `inplace=True` default — real default is `inplace=False` (+ `suffix=`); also drop fictional `limits=` on boxcox/yeojohnson |

### docs/*.rst (+ CLAUDE.md self-consistency)
| # | id | sev | fix |
|---|----|-----|-----|
| 11 | `forecast-h-vs-horizon` (.rst) | High | `forecast(h=30)` → `horizon=30` across parsnip.rst / workflows.rst / user_guide / complete_api_reference |
| 12 | `dimreduction-n-components-vs-num-comp` | High | docs/api/recipes.rst: `step_ica/kpca/pls(n_components=)`→`num_comp=`, `step_vmd(n_modes=)`→`K=` (leave scaled_pca/fpca/sir — they're correct) |
| 13 | `step-outlier-action-vs-strategy` | High | `step_outlier(action='clip')` → `strategy='cap'` (param **and** value drift) |
| 14 | `step-winsorizer-quantile-params` | High | `lower_quantile/upper_quantile` → `capping_method/tail/fold/quantiles` |
| 15 | `from-groups-group-cols-vs-levels` (.rst) | Medium | reconcile.rst + user_guide/reconciliation.rst: `group_cols=`→`levels=` |
| 16 | `step-percentile-n-bins-vs-num-breaks` | Medium | `n_bins(default=4)` → `num_breaks(default=100)` |
| 17 | `step-best-normalize-wrong-params` | Medium | `candidates/allow_box_cox_shift/prefix` → `transforms/normality_test/standardize`; `cv_folds` default 3→5 |
| 18 | `step-select-for-model-threshold-prose` | Medium | `threshold` → `vif_threshold`/`adf_p_threshold` (+ `estimator`) |
| 19 | `phantom-recipe-steps` | Medium | `step_spectral/wavelet/tsfresh/lag_auto` documented but **not wired** to `Recipe` (classes exist orphaned) → remove/mark experimental in docs |
| 20 | `per-group-prep-default-stale` | Medium | workflowsets.rst claims `WorkflowSet.fit_nested` defaults `per_group_prep=False` — real default is `True` (leak-safe); inverts the correctness-relevant default |
| 21 | `parsnip-catalog-coverage-gap` | Medium | parsnip.rst is missing 13 active models (`glm, huber_reg, robust_reg, bayesian_ridge, quantile_reg, auto_ces, auto_theta, lm_boost, stl_boost, ets_boost, gam_boost, lm_gam, causal_forest`) → add `.. autofunction::` directives |
| 22 | `step-lead-lags-alias-vs-convention` | Low | recipes.rst example uses the deprecated `lags=` alias on `step_lead` (emits `DeprecationWarning`) → `leads=` |

## Refuted (2) — correctly not defects
- **`nonexistent-steps-in-comments`** — `step_corr/step_one_hot/…` appear only in **non-executable comment blocks** in notebooks; every notebook runs clean. Pure cosmetic; optional hygiene only.
- **`workflowsets-desirability-pareto-coverage-gap`** — `desirability()`/`pareto()` *are* rendered in the docs: workflowsets.rst uses `.. autoclass:: … :members: :undoc-members:` and `conf.py` enables autodoc, so the raw-source grep miss is not a real coverage gap.

## Remediation — APPLIED (all 21)
All 21 confirmed findings were applied **consumer-side** (the library was not touched — it is the source of truth) via a 7-agent file-disjoint fix wave (no two agents shared a file), then independently re-verified. The 2 code fixes are locked with regression tests.

**Edits:** 22 files — recipeSteps.ts (6: +3 steps, −2 phantom controls, −granger bidirectional), workflow_executor.py (granger `alpha` forwarded) + its test, py_mcp/tools/metadata.py (`forecast(horizon=30)`) + its test, 7 quickstart guides (18 edits), docs/api/recipes.rst (11 edits), 7 other docs/*.rst (14 edits), `_md/34` notebook (3 TA-step kwargs).

**Backstop greps (independent):** `forecast(h=`, `group_cols=`, `seasonal_periods=`, `date_column` (in _md/34), `bidirectional`, `h=30`/`freq=` (metadata) all → **0** in source; 3 new steps present (×3), 13 new `autofunction` directives in parsnip.rst, `min_periods` count = 1 (step_expanding only), granger `alpha` forwarded.

**Gates:** `pip install -e .` reinstall, then **349 passed, 2 skipped** (4 pre-existing warnings) across `tests/test_mcp/test_metadata.py::TestListForecastFrequencies`, `react-dashboard/tests/test_executor_cv_and_steps.py` (incl. the new granger-alpha lock), `react-dashboard/tests/test_recipe_step_parity.py` (validates the 3 new steps, 190 pass), `react-dashboard/tests/test_catalog_parity.py`. Frontend `tsc --noEmit` on recipeSteps.ts: clean.

### Non-obvious decisions
- **Granger** (`#2`): the `StepSelectGranger` *dataclass* supports `bidirectional`, but the public `Recipe.step_select_granger()` wrapper does not expose it — so the chosen fix forwards the real `alpha` and **removes** the unsupported `bidirectional` catalog control rather than widening the library wrapper (smaller surface, no library change).
- **Phantom steps** (`#19`): `StepSpectral/Wavelet/Tsfresh/LagAuto` classes exist but are never bound to `Recipe`. Conservative fix = remove/mark the docs (don't advertise an unwired call path) rather than wiring four new steps + counts + tests in this pass.
- `_build/html/*` generated doc artifacts are intentionally **not** edited — they regenerate on the next docs build from the corrected `.rst` sources.
