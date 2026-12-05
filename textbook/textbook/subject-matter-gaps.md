# Textbook subject-matter gaps

This page is the **in-tree pointer** for the 2026-09-16 review of what the live
library can do that chapters 1–50 did not adequately teach. Wave G1 filled
P0 #1 (ch 88) and P1 #2 (ch 82 §30.13). Wave G4 filled P1 #9 (`from_variants`
in ch 24) and P1 #10 (forecast ops in ch 35). Wave G3 filled P1 #6–#8
(ch 30, 32, 85). Wave G2 filled P1 #3–#5 (classification ch 7, `tune_genetic` in
ch 22, supervised encoding in ch 10).

The full evidence, coverage matrix, and remaining P0/P1 outlines live in the repo at:

**`.claude/checkpoints/20260916-194740/TEXTBOOK_SUBJECT_GAPS.md`**

That document is *not* the older R-vs-Python parity table
([`gap_analysis.md`](gap_analysis.md)). The calls that landed after that review
(`sliding_*`, validation splits, `last_fit`, `ForecastTable`, `chronos_reg`,
horizon search, and the rest) are indexed on
[Parity API homes](parity-homes.md).

**Wave G3 (this tree):** gaps 6–8 are taught — Chapter 32 (hybrid residual-correction
family), Chapter 85 (MCP home; live count **102 tools / 18 modules**), Chapter 30
(quantile vs conformal). Operator-session P0 remains Chapter 88 (Wave G1).
`from_variants` and forecast ops remain Chapter 24 / 35 (Wave G4).
Classification / `tune_genetic` / supervised encoding are Wave G2 (ch 7 + ch 22 / 17).

Sidebar order, including Parts X to XIII, is recorded in [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md).

## Top 10 gaps

| # | Sev | Gap | Remedy |
|---|-----|-----|--------|
| 1 | P0 | `OperatorSession` / `Proposal` (approve-gated Hub runs) | **Withdrawn:** the code was removed. [ch 88](chapters/42-approve-gated-operator-sessions.md) now teaches the approval gate that exists (MCP tool annotations plus `IterationState`). |
| 2 | P1 | Spatial Hub first session (What-If, Monitoring, SQL ingest, Server EDA) | **Addressed (Wave G1):** [ch 82 §30.13](chapters/30-interactive-visualizations-and-dashboards.md) — worked Hub path; §30.12 remains the catalog. |
| 3 | P1 | Classification workflow; ch 13 uses wrong metric names (`f1_score` vs `f_meas`) | **Addressed (Wave G2):** [ch 7](chapters/46-classification-workflows.md); ch 13 imports `f_meas` / `roc_auc` / `bal_accuracy`. |
| 4 | P1 | `tune_genetic` missing from ch 22 (lives in ch 157) | **Addressed (Wave G2):** [ch 22](chapters/14-iterative-search.md) lists it as the fifth iterative / eighth official method. |
| 5 | P1 | Ch 10 still says “four” encoders; `step_target_encode` / `step_woe` / `step_quantile_encode` exist | **Addressed (Wave G2):** [ch 10](chapters/17-encoding-categorical-data.md) supervised section; Gap Note removed. |
| 6 | P1 | Hybrid family `lm_boost` / `ets_boost` / `stl_boost` / `gam_boost` / `lm_gam` catalog-only | **Addressed (Wave G3):** [ch 32](chapters/43-hybrid-residual-correction.md) + ch 35 pointer + [LM_GAM_GUIDE](quickstart/LM_GAM_GUIDE.md). |
| 7 | P1 | `py_mcp` has no home chapter (ch 157: stale 86 tools / 12 modules; live is 90 / 15) | **Addressed (Wave G3):** [ch 85](chapters/44-mcp-for-modelers.md) — live **90 / 15** (incl. `agent`, `eda`, `governance`); ch 157 counts corrected. |
| 8 | P1 | Quantile intervals (`boost_tree(quantiles=)`, `quantile_reg`) vs conformal | **Addressed (Wave G3):** [ch 30](chapters/45-quantile-vs-conformal.md) + pointers in ch 13 / 19 / 32 / 36. |
| 9 | P1 | `WorkflowSet.from_variants` / `DatasetVariant` not in ch 24 | **Addressed (Wave G4):** [ch 24](chapters/15-screening-many-models.md#named-feature-subsets-with-datasetvariant) — named `DatasetVariant` stacks × models. |
| 10 | P1 | Forecast ops (`detect_anomalies`, `predict_nowcast`, multi-horizon) are a ch 35 sidebar | **Addressed (Wave G4):** [ch 35](chapters/21-time-series-forecasting.md#forecast-operations-anomalies-nowcast-multi-horizon) — anomalies / nowcast / direct multi-horizon. |

**Already taught (do not reopen):** Recipe → Workflow → Tune → Forecast; conformal; nested skip/`fit_residuals`; `desirability`/`pareto`; `dynamic_reg`/`update()`; causal metalearners; vintage CV; sensitivity; default-selector + univariate fallback; **approval gates via MCP annotations (ch 88; `OperatorSession` retired)**; **Spatial Hub first session (ch 82 §30.13)**; **hybrid residual-correction family (ch 32)**; **MCP host path (ch 85)**; **quantile-vs-conformal decision (ch 30)**; **`from_variants` / `DatasetVariant` (ch 24)**; **forecast ops (ch 35)**; **classification workflow (ch 7)**; **`tune_genetic` in Part III**; **supervised encoders in ch 10**; **feature-selection playbook (ch 68)**; **agentic four-loop map (ch 89)**.

All ten review rows are addressed. Wave G5 added the missing *when/how* homes for selection and agentic loops. #209's five new specs (`discrim_linear`, `discrim_quad`, `survival_reg`, `adam_reg`, `neural_forecast_reg`) are catalogued in [Chapter 182](chapters/36-the-model-catalog-in-depth.md) and [COMPLETE_MODEL_REFERENCE](quickstart/COMPLETE_MODEL_REFERENCE.md). Full matrix: checkpoint `TEXTBOOK_SUBJECT_GAPS.md`.

## Filled in Wave G1 (#187)

- #1 `OperatorSession` / `Proposal` (withdrawn, code removed) — [ch 88](chapters/42-approve-gated-operator-sessions.md)
- #2 Spatial Hub first session — [ch 82 §30.13](chapters/30-interactive-visualizations-and-dashboards.md)

## Filled in Wave G3 (#188)

| # | Gap | Where it is taught now |
|---|-----|------------------------|
| 6 | Hybrid residual-correction family | [Ch. 32](chapters/43-hybrid-residual-correction.md) — `lm_boost` / `ets_boost` / `stl_boost` / `gam_boost` / `lm_gam` |
| 7 | MCP home chapter (102 tools / 18 modules) | [Ch. 85](chapters/44-mcp-for-modelers.md) |
| 8 | Quantile intervals vs conformal | [Ch. 30](chapters/45-quantile-vs-conformal.md) |

## Filled in Wave G4 (#189)

| # | Gap | Where it is taught now |
|---|-----|------------------------|
| 9 | `WorkflowSet.from_variants` / `DatasetVariant` | [Ch. 24 — Named Feature Subsets with DatasetVariant](chapters/15-screening-many-models.md#named-feature-subsets-with-datasetvariant) |
| 10 | Forecast ops (`detect_anomalies`, `predict_nowcast`, multi-horizon) | [Ch. 35 — Forecast operations](chapters/21-time-series-forecasting.md#forecast-operations-anomalies-nowcast-multi-horizon) |

## Filled in Wave G2 (this PR)

| # | Gap | Where it is taught now |
|---|-----|------------------------|
| 3 | Classification workflow + stale yardstick names | [Ch. 7](chapters/46-classification-workflows.md); ch 13 `f_meas` / `roc_auc` / `bal_accuracy` |
| 4 | `tune_genetic` in Part III | [Ch. 22](chapters/14-iterative-search.md) — eighth official method; ch 157 remains the executed deep dive |
| 5 | Supervised encoding | [Ch. 10](chapters/17-encoding-categorical-data.md) — `step_target_encode` / `step_woe` / `step_quantile_encode` |

## Filled in Wave G5 (this PR)

The 2026-09-16 top-10 matrix was complete, but two *operator* questions were still scattered: “which select step, and when?” lived across ch 77 / 33 / 35 / Hub templates, and “what is agentic here?” lived across ch 22 / 42 / 44 without a map.

| Gap | Where it is taught now |
|-----|------------------------|
| Feature-selection playbook (what / when / Hub Filtering·Screening·Genetic, RL-GA, SGL, remaining causal screens) | [Ch. 68](chapters/47-feature-selection-playbook.md) + [FEATURE_SELECTION_PLAYBOOK](quickstart/FEATURE_SELECTION_PLAYBOOK.md) |
| Agentic four-loop map (`iterative_search` · MCP host · self-scheduled check) | [Ch. 89](chapters/48-agentic-workflows.md) + [AGENTIC_WORKFLOWS](quickstart/AGENTIC_WORKFLOWS.md) |

## Filled by the 2026-11-12 name scan (chapters 11, 17, 26, 42, 83, 103 and 125)

A scan matched every name the `py_*` packages export, every recipe step, model file and MCP tool against the chapters. It checks that a name appears, not how well it is taught. These had no chapter:

| Gap | Where it is taught now |
|-----|------------------------|
| `step_lencode_bayes` / `step_lencode_glm` / `step_lencode_mixed`, `step_pca_sparse`, `step_umap` | [Ch. 11](chapters/98-likelihood-encodings-and-embeddings.md) |
| `opt_spec` verb API (`set_objective`, `add_constraint`, `set_engine`) | [Ch. 125](chapters/99-the-opt-spec-verb-api.md) |
| `simulate_trades`, `random_entry_baseline`, `default_trade_params`, `split_as_of_dates` | [Ch. 103](chapters/100-simulating-trades-from-signals.md) |
| `Calibrator` / `cal_apply`, `BacktestResults.diebold_mariano_test()`, `roc_curve`, `residual_lag1`, the unrankable-metric constants | [Ch. 17](chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md) |
| `nested_tune_genetic` / `_race_win_loss` / `_sim_anneal`, `NestedFinalFit`, `calculate_resample_weights` | [Ch. 26](chapters/102-nested-tuning-with-every-tuner.md) |
| `recursive_reg` engine `skforecast_multiseries`; `stoch_vol_reg` `one_step_variance()` | [Ch. 42](chapters/103-multi-series-recursion-and-causal-volatility.md) |
| `create_model_card`, `create_monitoring_dashboard_data`, `validate_model_exists`, `overlap_plot` | [Ch. 83](chapters/104-model-cards-monitoring-data-and-overlap.md) |

The same pass removed two stale Gap Notes (ch 12 said there was no UMAP step, ch 10 said there was no target encoding) and corrected ch 182, which listed `skforecast` as the only `recursive_reg` engine.

**Correction to the Wave G2 rows above:** `step_target_encode` / `step_woe` / `step_quantile_encode` are taught in [ch 181](chapters/35-recipe-steps-in-depth.md), not in ch 10. Chapter 10 now points there.

Still not named in any chapter, by choice: about half of the MCP tools (ch 85 is a host guide, not a catalogue), the `Step*` and `Pymc*Engine` class names, and internal constants.
