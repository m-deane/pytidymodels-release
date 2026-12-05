# Chapter assets — visual teaching index

This file lists teaching figures added in **Bayesian Autopilot Wave C** and the
follow-on **visual / layout upgrade**. The Streamlit textbook
(`textbook/textbook/`) is the canonical surface; Vercel MkDocs
(`textbook/mkdocs.yml` → `textbook/_site`) reads the same tree.

**Policy:** original diagrams teach py-tidymodels APIs. Vault shots are
*layout inspiration only* — they are not Instagram marketing, bios, niche
pickers, or DM funnels, and they are never presented as product screenshots
of this library.

## Original diagrams — sleek Style A (2026-09-17)

Canonical whiteboard figures from the native DDODS API (`flow_diagram`,
`comparison`, `partition_bars`, `width_comparison`, `transformation`). Cool-gray
hairlines (`#D0D5DD` / `#B0B8C0`), soft gray arrows (`#95A5A6`), `#2C3E50` ink.
Regenerate with `python textbook/scripts/generate_style_a_chapter_figures.py`.
Output: `images/style-a/`.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/style-a/sa_ch06_modelspec.png` | Ch. 6, Model ref | Frozen `ModelSpec` → engine → `ModelFit` |
| `images/style-a/sa_ch07_workflow_bundle.png` | Ch. 8, Getting Started, Workflow ref | Workflow = recipe + spec |
| `images/style-a/sa_ch08_prep_bake.png` | Ch. 9, Data preprocessing | prep learns / bake applies |
| `images/style-a/sa_ch08_ts_step_order.png` | Ch. 9, TS recipe config | lag → rolling → Fourier → `naomit` |
| `images/style-a/sa_ch09_metric_set.png` | Ch. 13, Getting Started | `metric_set` → `metric` / `value` |
| `images/style-a/sa_ch10_holdout_cv_nested.png` | Ch. 18, Resampling | Holdout vs CV vs nested seal |
| `images/style-a/sa_ch11_workflowset_cross.png` | Ch. 19 | `from_cross` Cartesian product |
| `images/style-a/sa_ch12_tune_path.png` | Ch. 20, Tuning ref | `tune()` → resample → `select_best` |
| `images/style-a/sa_ch14_iterative_search.png` | Ch. 22, Iterative search | WorkflowSet + IterationState loop |
| `images/style-a/sa_ch15_from_variants.png` | Ch. 24, WorkflowSet ref | `from_cross` vs named `DatasetVariant` |
| `images/style-a/sa_ch19_point_vs_conformal.png` | Ch. 29 | Point vs conformal width |
| `images/style-a/sa_ch20_parallel_vs_sequential.png` | Ch. 149 | Bagging vs boosting |
| `images/style-a/sa_ch21_dual_path.png` | Ch. 35, Forecasting | mold/forge vs `fit_raw` |
| `images/style-a/sa_ch24_skip_vs_pool.png` | Ch. 44, Panel guide | Skip undersized groups vs leaky pool |
| `images/style-a/sa_ch26_predict_vs_cause.png` | Ch. 67, Storytelling | Predict vs intervene |
| `images/style-a/sa_ch29_monitor_loop.png` | Ch. 84, MLflow | fit → flavor → registry → monitor |
| `images/style-a/sa_ch35_selector.png` | Ch. 181, Recipe ref | Outcome-excluded default + fallback |
| `images/style-a/sa_ch42_approve_gate.png` | none (retired) | Depicts the removed `OperatorSession` approve gate; no chapter uses it. Delete or regenerate |
| `images/style-a/sa_ch45_quantile_vs_wrap.png` | Ch. 30, Getting Started conformal | Quantile model vs conformal wrap |

## Original diagrams — Wave G5 Style A (feature selection + agentic + sparse chapters)

Regenerate with `python textbook/scripts/generate_g5_subject_figures.py`.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/style-a/sa_ch01_eight_layers.png` | Ch. 1 | Acyclic stack, not a left-to-right pipeline |
| `images/style-a/sa_ch03_mold_forge.png` | Ch. 3 | `mold` trains / `forge(new_data, blueprint)` predicts |
| `images/style-a/sa_ch05_spend_data.png` | Ch. 5 | Train / CV / sealed test |
| `images/style-a/sa_ch13_grid_vs_random.png` | Ch. 21 | Lattice vs `tune_random(size=)` |
| `images/style-a/sa_ch16_reduce_vs_select.png` | Ch. 12, 68 | Keep named columns vs invent PCs |
| `images/style-a/sa_ch22_prior_posterior.png` | Ch. 48 | Prior → MCMC → `rhat_ok` |
| `images/style-a/sa_ch23_reconcile_flow.png` | Ch. 45 | `HierarchySpec(levels=)` then MinTrace |
| `images/style-a/sa_ch25_select_ladder.png` | Ch. 77 | Cheap filter → screen → GA → bake |
| `images/style-a/sa_ch25_when_filter.png` | Ch. 77 | Filter / wrapper / causal / evolve |
| `images/style-a/sa_ch25_select_in_workflow.png` | Ch. 77, 68 | Prep learns the mask; never prep(test) |
| `images/style-a/sa_ch27_story_arc.png` | Ch. 152 | `ModelStory` narrates `split='test'` |
| `images/style-a/sa_ch28_vintage.png` | Ch. 52 | Train as-of, score a later revision |
| `images/style-a/sa_ch31_regime.png` | Ch. 46 | Detect regime, then engineer |
| `images/style-a/sa_ch32_njobs_cap.png` | Ch. 81 | OOM cap when groups explode |
| `images/style-a/sa_ch33_ga_loop.png` | Ch. 78 | Evolve feature masks, not `tune_genetic` |
| `images/style-a/sa_ch34_sensitivity_when.png` | Ch. 134 | PFI / PDP / What-If |
| `images/style-a/sa_ch36_tabular_vs_raw.png` | Ch. 182 | mold/forge vs `fit_raw` |
| `images/style-a/sa_ch37_import_up.png` | Ch. 157 | Imports point up the stack |
| `images/style-a/sa_ch38_desire_vs_pareto.png` | Ch. 33 | One score vs a non-dominated front |
| `images/style-a/sa_ch39_hampel.png` | Ch. 31 | Trailing MAD despike |
| `images/style-a/sa_ch40_when_special.png` | Ch. 43 | Croston / TBATS / VARMAX |
| `images/style-a/sa_ch43_stage_stack.png` | Ch. 32 | Stage-1 then remainder |
| `images/style-a/sa_ch44_mcp_chain.png` | Ch. 85, 89 | Host load (`profile_panel`) → fit (`build_and_fit`) → evaluate (`evaluate_model`). Regenerated by `textbook/scripts/generate_ch44_ch48_figures.py` |
| `images/style-a/sa_ch46_class_mode.png` | Ch. 7 | Mode → predict type → `f_meas` |
| `images/style-a/sa_ch47_select_ladder.png` | Ch. 68, playbook QS | Same ladder as ch 77, playbook home |
| `images/style-a/sa_ch47_studio_templates.png` | Ch. 68, playbook QS | Hub Filtering / Screening / Genetic |
| `images/style-a/sa_ch47_ga_vs_rl.png` | Ch. 68 | Uniform bit-flip vs learned mutation |
| `images/style-a/sa_ch47_when_to_use.png` | Ch. 68, playbook QS | Match the question to the step |
| `images/style-a/sa_ch47_regularize.png` | Ch. 68 | L1/SGL vs VIF |
| `images/style-a/sa_ch48_four_layers.png` | Ch. 89, agentic QS | Search (`iterative_search`) → host (102 MCP tools) → scheduled check (your cron / CI). Regenerated by `textbook/scripts/generate_ch44_ch48_figures.py` |
| `images/style-a/sa_ch48_human_gate.png` | Ch. 89 | Proposal → approve → run (or 409) |
| `images/style-a/sa_ch48_agent_tick.png` | Ch. 89 | One check: residuals → threshold (n_sigmas x MAD) → alert; you own cron. Regenerated by `textbook/scripts/generate_ch44_ch48_figures.py` |
| `images/style-a/sa_ch48_studio_loop.png` | Ch. 89, agentic QS | Build → Formula Search → Operator → Run |
| `images/style-a/sa_ch48_oneshot_vs_loop.png` | Ch. 89 | `fit()` vs `iterative_search` |
| `images/style-a/sa_ch02_pandas_chain.png` | Ch. 2 | DataFrame → chain → recipe |
| `images/style-a/sa_ch04_ames_roles.png` | Ch. 4 | Sale_Price vs named predictors |
| `images/style-a/sa_ch17_encode_kinds.png` | Ch. 10 | Dummy vs target / WoE |
| `images/style-a/sa_ch18_explain_path.png` | Ch. 58 | explain() then explain_plot |
| `images/style-a/sa_ch30_hub_run.png` | Ch. 82 | Data → Build → Run |
| `images/style-a/sa_ch41_walk_vs_update.png` | Ch. 50 | DLM walk vs pymc update() |

---

Regenerate the original PNGs with:

```bash
python textbook/scripts/generate_wave_c_figures.py
python textbook/scripts/generate_visual_upgrade_figures.py
python textbook/scripts/generate_quickstart_figures.py
python textbook/scripts/generate_g1_operator_hub_figures.py
python textbook/scripts/generate_g3_figures.py
python textbook/scripts/generate_g4_figures.py
python textbook/scripts/generate_g2_figures.py
python textbook/scripts/generate_g5_subject_figures.py
```

Code fences in the upgraded chapters use Material titles
(`` ```python title="…" ``). Streamlit `app.py` parses the same info string
and shows the title in the code-window header.

---

## Original diagrams — Wave C (14)

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/visual_pipeline_carousel.png` | Home, Visual Atlas, Ch. 8 | Maps the vault 7-beat carousel arc onto Recipe → Workflow → Tune → Forecast |
| `images/visual_hierarchy_rules.png` | Visual Atlas | One-idea / left-to-right / color-as-role / caption-first rules used in this wave |
| `images/ch08_prep_bake_cycle.png` | Ch. 9 | Prep on train, bake everywhere — the leak-prevention contract |
| `images/ch20_stacking_flow.png` | Ch. 149 | OOF predictions → stacked matrix → elastic-net blend (PNG twin of the mermaid) |
| `images/ch23_reconciliation_methods.png` | Ch. 45 | BottomUp / TopDown / MinTrace / OptimalCombination at a glance |
| `images/ch32_production_lifecycle.png` | Ch. 81 | `n_jobs` → NaN-aware splits → grids → conformal → Blueprint |
| `images/ch34_sensitivity_methods.png` | Ch. 134 | Nine `method=` values on one dispatcher (chapter had zero figures) |
| `images/ch35_recipe_categories.png` | Ch. 181 | Twelve real step categories for 166 methods (chapter had zero figures) |
| `images/ch36_model_categories.png` | Ch. 182 | Catalog map for 57 specs / 67 engines (chapter had zero figures) |
| `images/ch37_eight_layer_stack.png` | Ch. 157 | Acyclic layer graph: Layer N may import 1..N-1 (chapter had zero figures) |
| `images/ch38_residual_boosting.png` | Ch. 33 | Nested residuals → `fit_residuals()` → desirability / Pareto (chapter had zero figures) |
| `images/ch39_panel_guards.png` | Ch. 31 | Hampel / sign-run / LOCF plus the three interval metrics (chapter had zero figures) |
| `images/ch40_special_ts_models.png` | Ch. 43 | `window_reg` / Croston / TBATS / VARMAX / `rule_fit` decision cards (chapter had zero figures) |
| `images/ch41_dlm_walk_and_update.png` | Ch. 50 | `linear_reg` vs walking `dynamic_reg` vs `ModelFit.update()` (chapter had zero figures) |

---

## Original diagrams — Wave G3 (3)

Subject-matter gaps #6–#8: residual-correction family, MCP home, quantile vs conformal.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/ch43_residual_boost_stack.png` | Ch. 32 | Stage-1 + residual stage-2 for `lm_boost` / `ets_boost` / `stl_boost` / `gam_boost` / `lm_gam` |
| `images/ch44_mcp_tool_map.png` | Ch. 85 | Regenerated 2026-10-28 by `textbook-site/scripts/generate_ch44_tool_map.py` (module list and counts computed from `py_mcp`): 18 modules / 102 tools; re-embedded after the counts table |
| `images/ch45_quantile_vs_conformal.png` | Ch. 30 | Decision tree: wrap-any-model conformal vs model-side quantiles |

---

## Original diagrams — visual upgrade (18)

Teaching plots and contract cards for chapters that still had a dense concept
without a figure beside it (early + middle + late — not only 34–41).

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/ch01_pit_of_success.png` | Ch. 1 | Easy-to-leak sklearn path vs Workflow pit of success |
| `images/ch06_modelspec_contract.png` | Ch. 6 | Frozen `ModelSpec` → engine → mode → `ModelFit` |
| `images/ch09_metric_set.png` | Ch. 13 | `metric_set()` contract: `metric` / `value` columns |
| `images/ch12_tune_placeholder.png` | Ch. 20 | `tune()` hole → grid → resample → `select_best` |
| `images/ch13_grid_regular_vs_random.png` | Ch. 21 | Same 25-point budget: lattice vs random draws |
| `images/ch15_workflowset_cross.png` | Ch. 24 | `from_cross` Cartesian product (3 × 3 = 9) |
| `images/ch17_encoding_methods.png` | Ch. 10 | dummy / other / novel / integer at a glance |
| `images/ch19_conformal_methods.png` | Ch. 29 | Five `method=` values; coverage vs width |
| `images/ch21_dual_path.png` | Ch. 35 | mold/forge vs `fit_raw` (PNG twin of the mermaid) |
| `images/ch24_nested_skip.png` | Ch. 44 | Skip undersized groups vs pooled-recipe leak |
| `images/ch29_mlflow_loop.png` | Ch. 84 | fit → flavor → registry → card → monitor |
| `images/ch34_pfi_tornado.png` | Ch. 134 | PFI bars + tornado swing (teaching plot) |
| `images/ch35_selector_policy.png` | Ch. 181 | Outcome-excluded selectors + univariate fallback |
| `images/ch36_dual_path_catalog.png` | Ch. 182 | Catalog split: tabular vs raw-path TS |
| `images/ch38_desirability_ramp.png` | Ch. 33 | Relative `rank_results` vs absolute desirability |
| `images/ch39_winkler.png` | Ch. 31 | Width + miss penalty (teaching plot) |
| `images/ch40_intermittent.png` | Ch. 43 | Sparse demand vs Croston-style level |
| `images/ch41_coef_walk.png` | Ch. 50 | Drifting β vs one OLS snapshot |

---

## Original diagrams — Wave G1 (4 PNG + 4 SVG)

Spatial Hub first session (ch 82 §30.13); the ch 88 operator-session figures are retired. Same Wave C / #184 palette. **Not** invented Studio screenshots. Each stem has a `.png` and `.svg` twin.

Regenerate with `python textbook/scripts/generate_g1_operator_hub_figures.py`.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/ch42_propose_approve_run.png` (+ `.svg`) | none (retired) | Depicts the removed Proposal / `run_block_reason` flow; no chapter uses it |
| `images/ch42_session_vs_search.png` (+ `.svg`) | none (retired) | Contrasts `IterationState` with the removed `OperatorSession`; no chapter uses it |
| `images/ch30_hub_station_map.png` (+ `.svg`) | Ch. 82 §30.13 | Four Hub bands / 13 stations (chapter twin of the QS map) |
| `images/ch30_hub_first_session.png` (+ `.svg`) | Ch. 82 §30.13 | Data → Explore → Run → What-If → Monitoring |

---

## Original diagrams — Wave G4 (from_variants + forecast ops)

P1 subject-matter gaps: named feature-subset screening and forecast-operator walkthroughs.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/ch15_from_variants_vs_cross.png` | Ch. 24 | `from_cross` enumerates formulas; `from_variants` names `DatasetVariant` stacks |
| `images/ch21_forecast_ops.png` | Ch. 35 | Three library-only ops: anomalies / nowcast / direct multi-horizon |
| `images/ch21_anomaly_nowcast.png` | Ch. 35 | MAD-z residual flags vs nowcast (`as_of`) vs `forecast(horizon=)` |
| `images/ch21_multi_horizon.png` | Ch. 35 | Recursive `forecast(horizon=)` vs `fit_direct_multi_horizon` |

MkDocs twin copies (kebab-case) live under `textbook-site/docs/assets/images/concepts/`.

---

## Original diagrams — Wave G2 (3)

Subject-matter gap fill: classification workflow, eighth tune method, supervised encoding.

| File | Chapter / page | Why it exists |
|------|----------------|---------------|
| `images/ch46_classification_pipeline.png` | Ch. 7 (after Ch. 13) | Split → recipe → `set_mode("classification")` → `type=` → live yardstick names (`f_meas` / `roc_auc`) |
| `images/ch14_genetic_tune_loop.png` | Ch. 22 | `tune_genetic` population loop; not the Chapter 78 feature-selection GA |
| `images/ch17_supervised_encoding.png` | Ch. 10 | Unsupervised four vs `step_target_encode` / `step_woe` / `step_quantile_encode` |

---

## Original diagrams — QuickStart (28)

Onboarding trio first, then COMPLETE_* and domain guides. Same Wave C
palette. **Not** invented Studio screenshots.

Regenerate with `python textbook/scripts/generate_quickstart_figures.py`.
Output directory: `images/quickstart/`.

| File | Guide | Why it exists |
|------|-------|---------------|
| `images/quickstart/qs_setup_to_hub.png` | Getting Started, index | venv → 5-line fit → recipe → Hub at `/` |
| `images/quickstart/qs_first_model_flow.png` | Getting Started | `linear_reg()` → `fit` → `predict` → `extract_outputs()` |
| `images/quickstart/qs_core_concepts.png` | Getting Started | ModelSpec / formula / Workflow / 3 DataFrames |
| `images/quickstart/qs_beginner_pitfalls.png` | Getting Started | Formula, mode, metric DataFrame, `conf_int` |
| `images/quickstart/qs_hub_vs_classic.png` | Studio + Hub walkthrough | Default `/` vs opt-in Classic |
| `images/quickstart/qs_first_session.png` | Studio + Hub walkthrough | Data → Build → Run → results un-dim |
| `images/quickstart/qs_hub_stations.png` | Studio + Hub walkthrough | 13 stations in four bands (diagram) |
| `images/quickstart/qs_auth_bind.png` | Studio + Hub walkthrough | Loopback open vs `0.0.0.0` + API key |
| `images/quickstart/qs_diag_flow.png` | Troubleshooting | Four smoke checks before deeper debug |
| `images/quickstart/qs_error_map.png` | Troubleshooting | Install / formula / leak / TS / grouped |
| `images/quickstart/qs_recipe_leak.png` | Data preprocessing | Holdout scale vs `prep`/`bake` |
| `images/quickstart/qs_selector_policy.png` | Recipes + preprocessing | Outcome-excluded default + univariate fallback |
| `images/quickstart/qs_recipe_categories.png` | Recipe reference | Five step families for 166 methods |
| `images/quickstart/qs_model_catalog.png` | Model reference | Tabular mold/forge vs raw-path TS |
| `images/quickstart/qs_nested_vs_global.png` | Model / forecast / panel | `fit_nested` vs `fit_global` |
| `images/quickstart/qs_tune_eight.png` | Tuning reference | Eight `py_tune` methods |
| `images/quickstart/qs_from_cross.png` | WorkflowSet reference | Cartesian `from_cross` |
| `images/quickstart/qs_ts_cv.png` | Resampling | Rolling `initial=` / `assess=` (not `v=`) |
| `images/quickstart/qs_ts_step_order.png` | TS recipe config | lag → rolling → Fourier → `naomit` |
| `images/quickstart/qs_forecast_horizon.png` | Forecasting | `forecast(horizon=)` + reconcile |
| `images/quickstart/qs_panel_skip.png` | Panel guide | Skip vs leaky pooled fallback |
| `images/quickstart/qs_workflow_compose.png` | Workflow reference | One preprocessor + model → fit / forecast |
| `images/quickstart/qs_iterative_search.png` | Iterative search | Rounds / shortlist / `state_path=` |
| `images/quickstart/qs_mcp_three_calls.png` | MCP server | `load_dataset` → profile → fit |
| `images/quickstart/qs_nsga2.png` | Genetic FS | Single-objective GA vs NSGA-II |
| `images/quickstart/qs_mlflow_loop.png` | MLflow | Run → artifacts → registry |
| `images/quickstart/qs_model_story.png` | Storytelling | Importance → causal split → summary |
| `images/quickstart/qs_lm_gam.png` | LM-GAM | Linear stage + GAM residual |

---

## Vault shots (4, layout inspiration)

Copied from the curated Instagram Claude-prompt vault pack. Captions on the
Visual Atlas page credit the vault entry. **Do not treat these as tidymodels UI.**

| File | Vault entry / shot | Teaching use |
|------|--------------------|--------------|
| `images/vault/vault_whitespace_hero.jpg` | `learn-second-brain-setup.jpg` · entry `2026-09-13-04` | Large type + whitespace = one idea per slide |
| `images/vault/vault_card_hierarchy.jpg` | `github-lfsadigital-content-to-carousel.jpg` · `2026-09-16-res-01` | Title / subtitle / metadata card hierarchy |
| `images/vault/vault_sequence_to_slides.jpg` | `blog-twitter-thread-to-carousel-claude.jpg` · `2026-09-14-01` | Linear thread → sequenced slides (notebook → chapter figures) |
| `images/vault/vault_reusable_skill_card.jpg` | `github-AdityaDutta02-carousel-skill.jpg` · `2026-09-16-res-02` | Reusable skill card = Workflow as a single composable unit |

Unused vault shots (marketing heroes, calendars, niche-pickers, reels) were
**not** copied.

---

## Chapters touched

| Chapter | Change |
|---------|--------|
| Style A coverage | Ch. 6 / 9 / 13 / 24 / 35 / 44 / 67 / 84 / 181 / 30 + matching QuickStarts (2026-09-17 denser pass) |
| Home (`index.md`) | Pipeline carousel after the opening |
| 7 Workflow | Pipeline carousel under the lifecycle figure |
| 8 Recipes | Prep/bake cycle figure |
| 20 Ensembles | Stacking flow PNG |
| 23 Reconciliation | Methods comparison |
| 32 Production | Production lifecycle |
| 34 Sensitivity | Methods grid (first figures in the chapter) |
| 35 Recipe reference | Category map (first figures) |
| 36 Model catalog | Category map (first figures) |
| 37 Submodules | 8-layer stack (first figures) |
| 38 Residual boosting | Residual / ranking figure (first figures) |
| 39 Panel guards | Steps + interval metrics (first figures) |
| 40 Special TS | Spec decision cards (first figures) |
| 41 Dynamic regression | DLM vs update (first figures) |
| Visual Atlas | New page: composition rules + vault credits |
| Streamlit nav | Visual Teaching section; hero stats synced to v1.0.2 |
| 1 Pit of success | Easy-to-leak vs Workflow figure + titled fence |
| 6 ModelSpec | Frozen-spec contract figure + titled fence |
| 8 Recipes | Titled opening fence (prep/bake figure already Wave C) |
| 9 Metrics | `metric_set` contract figure + live names (`f_meas` / `roc_auc` / `bal_accuracy`); pointer to Ch. 7 |
| 12 Tuning | `tune()` placeholder flow + titled fence |
| 13 Grid search | Regular vs random scatter + titled fence |
| 14 Iterative search | `tune_genetic` as eighth official method + loop figure |
| 15 Screening | `from_cross` Cartesian figure + titled fence |
| 15 Variants | `from_variants` / `DatasetVariant` vs `from_cross` (Wave G4) |
| 21 Forecast ops | Anomaly / nowcast / multi-horizon walkthrough (Wave G4) |
| 17 Encoding | Unsupervised four + supervised trio comparison (Gap Note removed) |
| 46 Classification | New teaching path after Ch. 13 (Wave G2; ch 88 is approval gates; ch 30, 32, 85 remain G3) |
| 19 Conformal | Five-method cards + titled fence |
| 21 Forecasting | Dual-path PNG twin + titled fence |
| 24 Nested | Skip vs pooled-fallback figure + titled fence |
| 29 MLflow | Tracking-loop figure + titled fence |
| 34 Sensitivity | PFI / tornado teaching plot + titled fences |
| 35 Recipe catalog | Selector-policy figure + titled opening fence |
| 36 Model catalog | Dual-path catalog figure + titled fence |
| 38 Residuals | Desirability vs relative-rank plot + titled fences |
| 39 Interval metrics | Winkler teaching plot + titled fences |
| 40 Special TS | Intermittent-demand plot + titled fence |
| 41 Dynamic reg | β walk vs OLS plot + titled fence |
| Streamlit `app.py` | Parses `title="…"` on fences; header shows caption + language |
| MkDocs `extra.css` | DDODS / Hugging Face course theme (navy sidebar, Playfair, orange H2) |
| QuickStart Getting Started | Setup / first-model / concepts / pitfalls / Hub session figures + titled fences |
| QuickStart Studio + Hub walkthrough | Hub vs Classic, first session, 13-station map, auth bind |
| QuickStart Troubleshooting | Diagnostic flow + error map; `min_group_size` skip (not pooled) |
| QuickStart Data / Resample / Workflow / MCP | Leak, TS CV, Workflow compose, three-call MCP |
| QuickStart twins (`quickstart/`) | Same figures via `../textbook/textbook/images/quickstart/` |
| QuickStart COMPLETE_* + domain | Catalog, tune eight, from_cross, panel skip, TS order, GA, MLflow, story, lm_gam, iterative |
| 30 Hub first session | §30.13 walkthrough + station-map / first-session figures (PNG+SVG) |
| 42 Approval gates | Originally `OperatorSession` / `Proposal` / `/api/operator/*` + two figures; rewritten to MCP annotations + `IterationState` because the operator code was removed. No figures now |
| 43 Hybrid residuals | New chapter: `lm_boost` / `ets_boost` / `stl_boost` / `gam_boost` / `lm_gam` + stack figure |
| 44 MCP home | New chapter: 90 tools / 15 modules + tool-map figure |
| 45 Quantile vs conformal | New chapter: `quantiles=` vs `conformal_predict` + decision figure |
| Subject-matter gaps | G1: P0 #1 and P1 #2 addressed; G3: P1 #6–#8 addressed; G4: P1 #9 and #10 addressed; G2: P1 #3–#5 addressed |

---

## Attribution

Vault pack README: curated Instagram Claude-prompt vault, for educational
carousel layouts and visual hierarchy only. Original diagrams are original
matplotlib figures in this repository (emerald / Material teal palette,
matching existing mermaid exports).

## Data figures for chapters 110-124 (2026-11-08)

Matplotlib figures drawn from each chapter's seeded data and real library output (no invented numbers). Regenerate with the script for the group; output goes to `images/` as `ch<NN>_*.png`.

| Script | Chapters |
|--------|----------|
| `textbook/scripts/generate_part11_optim_figures.py` | 50, 56-62 (prescriptive optimisation) |
| `textbook/scripts/generate_part10_signals_figures.py` | 51-55, 76-78 (signals; ch55 posteriors are closed-form Beta-Binomial, no pymc) |
| `textbook/scripts/generate_part12_sens_figures.py` | 63-69 (sensitivity analysis) |
| `textbook/scripts/generate_part13_story_figures.py` | 70-75 (stacking and model storytelling) |
| `textbook/scripts/generate_ch79_ch83_figures.py` | 79-83 |
| `textbook/scripts/generate_ch84_path_figures.py` | 84 |
| `textbook/scripts/generate_ch85_diagnostics_figures.py` | 85 |
| `textbook/scripts/generate_ch86_selection_figures.py` | 86 |
| `textbook/scripts/generate_ch87_refinery_figures.py` | 87 |
| `textbook/scripts/generate_ch88_pipeline_spreads_figures.py` | 88 |
| `textbook/scripts/generate_ch89_gas_storage_figures.py` | 89 |

## Data figures added 2026-11-08 (chapters 134, 110-56 follow-up)

One row per PNG in `images/`. Each figure was drawn from code run against the chapter's seeded data and real library output; the generator scripts were run from the session scratch directories and are not kept in `textbook/scripts/`.

| Chapter | PNG | Alt text | Description |
|---------|-----|----------|-------------|
| 34 | `images/ch34_pfi_in_dollars.png` | Linear fit test RMSE after shuffling each column | PFI converted to $/bbl, worked example 3 |
| 34 | `images/ch34_pfi_linear_vs_boosted.png` | Grouped bars of PFI, linear vs boosted, with std error bars | PFI worked example 2 |
| 34 | `images/ch34_temp_demand_collinear.png` | Scatter of gasoil demand against air temperature, r = -0.974 | temp/demand collinearity, 360 rows |
| 50 | `images/ch50_slope_range_effects.png` | Horizontal bars of the fitted slope times the observed range of each column, with 95 percent intervals | Margin effect of each column across its training range |
| 59 | `images/ch59_sign_check_moves.png` | Three panels of each lever's recommended move as a fraction of its range, red where it contradicts the sign | sign_check for short fit, full fit with slate cap, full fit without cap |
| 62 | `images/ch62_promised_vs_true_gain.png` | Grouped bars of promised against generator margin change for the short and full fits | prediction is not intervention |
| 62 | `images/ch62_range_and_corner.png` | Search bounds against training range, and the sparse heavy-share/throughput corner | range_report and corner count |
| 65 | `images/ch65_morris_winter_box.png` | Morris mu* full window vs 28 winter weeks, boosted and linear | winter box section |
| 66 | `images/ch66_ale2d_bin_count.png` | ale_2d score and ratio to null pair by n_bins | bin count section |
| 69 | `images/ch69_arima_eight_methods.png` | Eight panels demand vs stocks scores for ARIMA | ARIMA 8-method table |
| 69 | `images/ch69_pdp_raw_vs_baked.png` | PDP of stocks raw vs baked on lag recipe | raw vs baked slopes -0.406/-0.388 |
| 75 | `images/ch75_lag_evidence_by_name.png` | Horizontal bars for five candidate column names, in two colours for the formula fit and the recipe fit. Only brent_lag_1 on the recipe fit reaches moderate causal evidence; every other bar is none. | classify_relationship() output for 5 names on the formula fit vs the step_lag recipe fit |
| 90 | `images/ch90_inventory_symbols.png` | Horizontal bar chart of public symbols per py_* package from inventory.json | Public symbol counts for the 22 packages in inventory.json, py_recipes 97 and py_parsnip 82 at the top |
| 90 | `images/ch90_repo_layout.png` | Directory layout of pytidymodels-skills-standalone with counts of skills, examples and references | Layout drawn from the cloned tree: users (24 skills), developers (4), scripts (9 files), evals tasks (22) |
| 91 | `images/ch91_cpcv_split_map.png` | Train, test and purged or embargoed dates for each of the 15 splits, with the six groups marked by white lines | Split-by-date map of the 15 CPCV splits on 240 dates |
| 91 | `images/ch91_path_map.png` | Matrix of the split index that fills each group on each of the five paths | cpcv_path_map as a 5 x 6 matrix |
| 91 | `images/ch91_path_rank_ic.png` | Rank IC for the five CPCV paths with the blocked K-fold value drawn as a dashed line inside the shaded path range | Path rank_ic spread vs one blocked 5-fold number |
| 91 | `images/ch91_walk_forward_folds.png` | Eight expanding walk-forward folds with the five-date embargo and the assessed date, next to the rank IC of each one-date cross-section | Walk-forward timeline and per-fold rank_ic |
| 92 | `images/ch92_cs_rank_and_ic.png` | Histogram of mom before and after step_cs_rank, and a bar chart of rank_ic on each of the 60 dates with the mean as a dashed line | Raw vs ranked feature and per-date rank IC |
| 92 | `images/ch92_dsr_vs_trials.png` | Deflated Sharpe against the number of trials on a log axis, falling from 0.84 at one trial to 0.03 at 100 | DSR versus n_trials 1..100 |
| 92 | `images/ch92_equity_drawdown.png` | Equity curve of 500 simulated days and the drawdown below its running peak, with a maximum drawdown of -0.129 | Equity curve and drawdown |
| 92 | `images/ch92_pbo_distribution.png` | Histogram of PBO over 100 seeds: noise-only books centred near 0.5, books with one real edge mostly below 0.3 | PBO noise vs edge over 100 seeds |
| 93 | `images/ch93_panel_group_fills.png` | Left: three regions with persistence fills, each carrying its own last value. Right: per-region RMSE under persistence and first_release | group_by persistence fills and fit_backtests_grouped RMSE per region |
| 93 | `images/ch93_rmse_by_policy.png` | Per-fold RMSE for persistence, trailing_mean and first_release across 8 folds, with pooled values in the legend | fit_backtests RMSE by fold and policy; unavailable yields no result |
| 93 | `images/ch93_testing_predictor_policies.png` | Fold 1 test window for the driver x: unavailable is NaN, persistence is a flat line at the last published value, first_release tracks the final values closely | testing() predictor under each future_predictors policy for fold 1 |
| 50 | `images/ch50_shared_budget_split.png` | Left: bars of the shared-budget split, group A 10.0 and group B 0.0. Right: mean predicted outcome against the spend given to group A. | optimize_shared allocation and the rising mean outcome behind it |
| 50 | `images/ch50_desirability_tradeoff.png` | Sales and cost desirability ramps and their geometric mean peaking at 0.5 where mean x is 5. | optimize_desirability trade-off |
| 56 | `images/ch56_baseline_projection.png` | Two panels showing the 260 kb/d baseline clipped to 240 and the 5-cargo baseline mapped to level 2. | baseline projection onto bounds and levels |
| 57 | `images/ch57_constraint_cost.png` | Horizontal bars of predicted margin for five constraint sets, from 25.306 with no limits to 22.216 with the coker limit. | cost of each plant limit |
| 57 | `images/ch57_infeasible_violation.png` | Violation of 273 evaluations never reaching zero, and the returned row at the floors. | infeasible search history |
| 58 | `images/ch58_budget_settings.png` | Bars of logged evaluations for five search settings, all returning 225.719 kb/d. | budget and seed settings |
| 58 | `images/ch58_evaluation_cost.png` | Log-scale bars of logged evaluations by case: exact paths 2, search paths 63 to 999. | exact versus search cost |
| 59 | `images/ch59_omitted_variable_bridge.png` | Waterfall of the heavy share slope. The full fit's +10.30 loses 15.03 to the omitted crack spread and gains 0.28 from the omitted differential, which leaves the short fit's -4.45. | Omitted-variable decomposition of the confounded slope |
| 60 | `images/ch60_site_margin_gain.png` | Left: margin gain over baseline in dollars per barrel at north (+4.85), coast (+4.22) and inland (+3.50), with baseline and recommended margins printed inside each bar. Right: volume-weighted added margin of 1.974, 1.838 and 1.612 million dollars a day, 5.424 in total. | Per-site gain from the stacked slate search, per barrel and per day |
| 60 | `images/ch60_site_baselines_gain.png` | Left: margin gain over each site's own baseline, north +2.84, coast +1.01 and inland +2.71. Right: baseline and recommended throughput per site with dashed ceilings; coast stops at 230 kb/d while north and inland reach 240. | Per-site baselines and bounds: gains and throughput against ceilings |
| 60 | `images/ch60_shared_cap_site_cost.png` | Margin change against baseline under the shared 216 kb/d heavy crude cap: north +2.501 at heavy share 0.50, coast +0.564 at 0.35 and inland -1.812 at 0.05. | Who pays for the shared heavy crude cap |
| 61 | `images/ch61_geometric_vs_arithmetic.png` | Paired bars comparing the arithmetic and geometric mean for four pairs of ramp scores. Both give 0.50 for (0.5, 0.5); the geometric mean gives 0.30 for (0.9, 0.1) and 0.00 for (1.0, 0.0) and (0.0, 0.66). | Geometric versus arithmetic combination of ramp scores |
| 61 | `images/ch61_weight_vs_heavy_share.png` | Best heavy share against sulphur weight on a log axis. Search results follow the formula from 0.280 at weight 1/3 to 0.169 at weight 1, then sit flat at 0.143 for larger weights while the unfloored formula keeps falling toward 0.036. | Search versus closed-form heavy share as the sulphur weight varies |
| 62 | `images/ch62_heavy_bands_confounding.png` | Left: mean crack spread by heavy share band, 22.2, 18.0 and 14.0 dollars per barrel. Right: mean margin in the same bands, 21.5, 20.5 and 20.5 dollars per barrel. | Crack spread and margin by heavy share band in the training data |
| 34 | `images/ch34_fit_quality_coefficients.png` | Left: linear-fit coefficients with 95% bands, temp's band crosses zero. Right: test RMSE of linear (2.00) and boosted (1.80) fits. | Coefficients and test error of the two gasoil fits |
| 63 | `images/ch63_pdp_linear_vs_boosted.png` | PDP curves for stocks and temp, linear straight, boosted bent. | Boosted vs linear PDP at 6 grid points |
| 63 | `images/ch63_ice_span_vs_truth.png` | Generator's swing vs boosted fit's swing per test week, r = 0.931. | ICE span against the generator's true span, cold vs warm |
| 64 | `images/ch64_stocks_wide_sweep.png` | Stocks shocked -30% to +30%, linear straight, boosted asymmetric. | Wide OAT sweep on stocks |
| 64 | `images/ch64_elasticity_two_fits.png` | Elasticity bars for five inputs, linear vs boosted. | Elasticities on both fits |
| 64 | `images/ch64_elasticity_shock_size.png` | Boosted elasticities at 1%, 5% and 10% shocks. | Elasticity dependence on shock size |
| 64 | `images/ch64_winter_tornado.png` | Boosted tornado over all weeks vs 28 winter weeks. | Winter tornado against all-weeks tornado |
| 65 | `images/ch65_morris_levels.png` | Morris mu star against morris_levels 2 to 8, boosted fit. | mu* by number of grid levels |
| 65 | `images/ch65_morris_design_coverage.png` | Training weeks and Morris design cells on demand vs temperature, 28 of 60 points unsupported. | Morris box corners with no training data |
| 65 | `images/ch65_morris_inner_bounds.png` | mu star for full box vs 20th-80th percentile box. | Effect of narrowing Morris bounds |
| 66 | `images/ch66_hand_check_corners.png` | Bars of the crack lift from tight stocks (26 against 36 days of cover) at 2 deg C and 14 deg C for the linear and boosted fits. | Hand-check interaction: linear 3.97 in both weathers, boosted 7.54 cold vs 4.92 warm. |
| 66 | `images/ch66_null_pair_floor.png` | Horizontal bars of the stocks:temp score divided by the freight:brent score for each tool. H squared sits at 1.0. | Ratio of true pair to null pair for six scores. |
| 66 | `images/ch66_pdp_pair_scan.png` | Horizontal bars of pdp_2d importance for all 10 input pairs with the freight:brent null floor dashed. | PDP pair scan on a 4-point grid. |
| 67 | `images/ch67_seed_repeat_spread.png` | Boosted-fit stocks importance with 95% intervals for seed 42, seeds 1 to 6 and a 30-repeat run, with the demand estimate beside each. | Seed and repeat spread of PFI. |
| 67 | `images/ch67_pfi_by_hub.png` | Grouped bars of boosted-fit PFI per input at nwe, med and usgc. | Per-hub PFI; demand leads at med. |
| 67 | `images/ch67_weather_group.png` | Stacked demand-plus-temp PFI (0.523) next to the weather group score (0.777). | Grouped PFI exceeds the sum of parts. |
| 67 | `images/ch67_pfi_vs_lofo_windows.png` | Two heatmaps of linear-fit importance by window and input, PFI left and LOFO right. | PFI vs LOFO across 5 windows, nwe. |
| 67 | `images/ch67_shap_contributions.png` | Horizontal bars of mean absolute linear contribution in $/bbl per input across 5 windows with sd whiskers. | Linear shap-style contributions. |
| 68 | `images/ch68_aggregate_rules.png` | Grouped bars of PFI per input: linear, boosted, mean aggregate and max aggregate. | Effect of the aggregate rule. |
| 68 | `images/ch68_elasticity_two_fits.png` | Horizontal bars of signed elasticity for the linear and boosted fits. | Elasticities agree on sign, differ on freight and Brent. |
| 68 | `images/ch68_elasticity_per_hub.png` | Heatmap of per-hub signed elasticities from the linear fit at nwe, med and usgc. | Per-hub elasticities; usgc differs. |
| 69 | `images/ch69_pfi_baked_vs_raw.png` | Grouped bars of PFI per input on the lag-recipe fit, baked on 32 weeks against raw on 36 weeks. | Baked vs raw PFI. |
| 69 | `images/ch69_recipe_tornado.png` | Horizontal bars of the tornado gap in $/bbl per input on the lag-recipe fit. | Raw tornado on the recipe fit. |
| 84 | `images/ch84_forecast_interval.png` | Predicted weekly margin with an 80 percent interval for three flat throughput levels, with the mean of each lower bound in the legend. | Forecast-scorer interval bands at 170, 215 and 240 kb/d; shows why cvar picks 170. |
| 84 | `images/ch84_target_splits.png` | Grouped bars of the heavy-crude share for north, coast and inland at targets 12.5, 12.7 and 12.9 under the 0.9 cap. | optimize_shared target objective: splits differ by target; 12.9 unreachable. |
| 87 | `images/ch87_sum_vs_last.png` | Left: throughput by month under reduce sum and reduce last. Right: heavy-crude share by month under the same two settings. | reduce="last" parks every month but December at a floor. |
| 87 | `images/ch87_volume_budget.png` | Monthly throughput with no budget and with a 2,100 total budget. | Cumulative budget trims Feb, Mar, Sep, Oct. |
| 87 | `images/ch87_outage_vs_none.png` | Monthly throughput for the year with no outage and with the April turnaround. | Plans differ only March to May. |
| 87 | `images/ch87_search_vs_hand.png` | Monthly throughput from the search on the ARIMA scorer and from the ceiling plan written by hand. | Search 266.29 $M vs hand plan 304.81 $M. |
| 88 | `images/ch88_search_vs_slsqp.png` | Nominations on route A, route B and their total for each day, from optimize_path and from the SLSQP reference solve. | Search at 99.64% of SLSQP; route split rougher (Figure 3a). |
| 88 | `images/ch88_shared_split.png` | Predicted daily capture against flow for route A and route B on a 21 HDD day, with the optimiser's share of the 170 kMMBtu/d receipt cap marked. | optimize_shared split 101.9 / 68.1 (Figure 5a). |
| 89 | `images/ch89_same_total_two_inventories.png` | Month-end inventory for two plans whose injections both sum to zero, with the 10 and 55 TBtu bounds shaded. | Shows cumulative constraint misses a -29 TBtu inventory. |
| 89 | `images/ch89_end_target_rate_limit.png` | Left: cash margin for an end-of-December stock of 10, 25 and 40 TBtu. Right: cash margin for monthly rate limits of 5 to 30 TBtu. | Prices the end target and rate limit. |
| 34 | `images/ch34_survival_pfi_cindex.png` | Permutation importance by concordance index for age, prio, noise and fin on the Rossi survival fit, with the spread over 10 shuffles as error bars. | age 0.066, prio 0.047, noise 0.014, fin 0.009 (matches chapter output). |
| 82 | `images/ch82_tuner_outer_scores.png` | Outer RMSE mean with a one standard error bar for the grid, random, race_anova and bayes tuners | Outer score per nested tuner on the chapter's synthetic data |
| 82 | `images/ch82_pct_loss_picks.png` | Selected penalty in each outer fold for pct_loss limits of 0.01, 0.1 and 1, on a log axis | Per-fold pick under three pct_loss limits |
| 85 | `images/ch85_influence_leverage.png` | Hat value against externally studentized residual with marker area scaled by Cook's distance, and a bar chart of the eight largest Cook's distances, for the heteroscedastic linear_reg fit | influence_diagnostics output: hat value vs studentized residual, top Cook's distances |
| 85 | `images/ch85_influence_refit.png` | Scatter of the heteroscedastic data with the 11 influential rows in red and three fitted lines: all rows, without the top Cook's row, without all 11 influential rows | effect of dropping flagged rows on the fitted slope |
| 36 | `images/ch36_zero_inflated_counts.png` | Grouped bars of count frequencies from 0 to 8: observed zeros are 35.7% of rows, plain poisson_reg() implies 10.1%, and zero_inflated_reg() implies 35.6%; the zero-inflated bars follow the observed bars closely at every count value. | Observed count shares vs plain Poisson and zero-inflated fit |
| 36 | `images/ch36_vecm_cointegration.png` | Two panels. Top: series a and b rise from 2018 to 2026 and fall back, with flat dashed forecasts after April 2030 while the actual values climb about 6 units. Bottom: the spread a plus beta_b times b stays within 11 to 15.5 around a mean of 13.1 for the whole span. | Two cointegrated series with VECM forecast and the stationary spread |
| 36 | `images/ch36_dynamic_factor_forecast.png` | Three stacked panels for series s1, s2 and s3 showing the last 50 months of actuals and a 12-month forecast. The dashed forecast decays toward zero and the shaded 95% band widens to about 3 to 4 units either side, and every holdout point sits inside it. | Three series, 12-month dynamic factor forecast with 95% bands |
| 36 | `images/ch36_nnetar_scaling.png` | Line chart of monthly sales with a 12-month holdout: the scaled-target forecast follows the seasonal swing with RMSE 3.6, while the raw-target forecast sits far below the actuals with RMSE 21.4. | nnetar_reg forecast on raw vs scaled target |
| 36 | `images/ch36_temporal_hierarchy_levels.png` | Two panels. Top: the training series summed into 28 blocks of 3 months, repeating a yearly pattern between about 125 and 175. Bottom: the monthly holdout with bottom_up and average forecasts, both following the seasonal swing from about 62 down to 38. | Quarterly aggregate level and monthly bottom_up vs average forecasts |
| 36 | `images/ch36_proportional_hazards_ratios.png` | Forest plot of hazard ratios per 1 SD: age is 1.98 with a 95% interval from about 1.7 to 2.3, dose is 0.54 with an interval from about 0.47 to 0.63, and the true values of 2.01 and 0.61 fall inside or at the edge of those intervals. | Cox hazard ratios with 95% CI vs true values |
| 20 | `images/ch20_scorecard.png` | Horizontal bars of rmse and mae for the 3 members and 3 ensembles on the 52 held-out weeks, with boost lowest on rmse and the weighted mean lowest on mae | Scorecard of worked example 8 as grouped bars |
| 20 | `images/ch20_tight_week_residuals.png` | Weekly residuals of the linear, forest and boost models over the 52 test weeks, with the tight-stock weeks shaded and the largest spikes inside the shading | Residual time series behind worked example 3 |
| 09 | `images/ch09_loss_differential.png` | Monthly squared-error difference between lm_full and lm_wti over the 52 test months, with a mean of -0.345 and 31 months below zero | Loss differential behind the Diebold-Mariano test |
| 09 | `images/ch09_resample_spread.png` | Mean rmse with one standard deviation across 3 time-series folds for the four refinery-margin workflows, with overlapping bars | Rank table of the resample-spread section as dots and error bars |
| 63 | `images/ch63_plot_sensitivity_dispatch.png` | Two panels: a permutation importance bar chart with stocks and demand far above the other three inputs, and an ALE curve for demand that rises from about -2.9 to +2.4 dollars per barrel | plot_sensitivity picks the importance bar for PFI and the curve line for ALE on the chapter's boosted fit |
| 63 | `images/ch63_heatmap_stocks_temp.png` | Heatmap of the PDP surface for stocks against temp: tight stocks and cold weather are blue, tight stocks and warm weather are red, and loose stocks sit near zero | heatmap_2d surface from a pdp_2d result, redrawn with matplotlib from the plotly trace |
| 94 | `images/ch94_race_vs_anova_filter.png` | Bar chart of mean RMSE for 16 grid configurations, with 3 red bars near 1.5 to 1.76 labelled 2 folds, two green bars labelled 4 folds, and the rest labelled 5 folds | Racing with burn_in=2 versus filter_parameters_anova on the finished grid |
| 94 | `images/ch94_bayes_ei_vs_ucb.png` | Line chart of mean RMSE by evaluation order for two Bayes runs: the ei and ucb lines coincide for the 6 starts and both stay between 0.995 and 0.997 for the 4 guided picks | control_bayes acquisition ei versus ucb from the same 6 starts |
| 94 | `images/ch94_iv_estimates_and_selection.png` | Left panel: bars for the true effect of 1.50, the OLS estimate of 1.97 and the 2SLS estimate of 1.45. Right panel: absolute second-stage coefficients for x1 at 0.98, x2 at 0.76 and x3 at 0.01, with x1 and x2 selected | StepSelectIV treatment_ate versus OLS, and iv_estimates with the top_n=2 selection |
| 94 | `images/ch94_ges_entry_order.png` | Dot chart of the order in which columns entered the parent set: BIC enters treat, x1, x2, z1 and z2, and AIC adds x3 as a sixth | StepSelectGES entry order under bic and aic |
| 47 | `images/ch47_selection_stability.png` | Heatmap of which predictors the permutation screen kept in three overlapping windows of the refinery margin data. Diesel and HSFO cracks are kept in all three; the other columns come and go. | Heatmap of kept predictors by training window for the preem ladder refits |
| 47 | `images/ch47_filter_scores.png` | Three horizontal bar charts of the ANOVA, random forest importance and mutual information scores for the eight columns. wti_spread and curve_slope top all three, with inventory_surprise and opec_cut next. | Bar charts of ANOVA, RF importance and mutual information scores per column |
| 38 | `images/ch38_pareto_desirability.png` | Left, a scatter of RMSE against R squared for four workflows, coloured by Pareto rank, with the linear model on y ~ x1 + x2 at rank 0. Right, grouped bars of the two desirability components for each workflow with the overall score, from 0.81 down to 0.51. | Pareto scatter and desirability bars for the 2x2 WorkflowSet |
| 39 | `images/ch39_hampel_locf_signrun.png` | Top, the 80-day price series with 7 days circled by step_hampel and the two missing days at rows 30 and 31 filled forward at 106.0. Bottom, bars of the run length of same-sign returns for each day. | Hampel flags, LOCF fill and sign-run lengths on the baked panel frame |
| 39 | `images/ch39_regime_bake_repeats_last.png` | Training y is 0 for rows 0-19 (regime 1) and 100 for rows 20-39 (regime 2). Eight later rows at -50 are marked in the regime 2 colour. | Shorter bake of step_detect_regime_causal repeats the last training label. Regenerate with `python textbook/scripts/generate_ch39_panel_figures.py`. |
| 46 | `images/ch46_decision_surfaces.png` | Three contour panels of predicted probability of churn over x1 and x2 for naive_bayes, discrim_linear and discrim_quad, with the 0.5 boundary in black and the 40 test rows as circles for churn and squares for stay. The boundaries are close to straight and nearly the same in all three. | Decision surfaces of naive_bayes, discrim_linear and discrim_quad over the test rows |
| 37 | `images/ch37_expanding_window_folds.png` | Horizontal bars for the single initial_time_split and the four expanding-window folds from January to May 2024. Training windows start on January 1 and grow from 60 to 102 days; each assessment window is 14 days. | Calendar bars of the initial split and four expanding-window folds |
| 37 | `images/ch37_blended_stack_weights.png` | Left, bar chart of the stack weights: linear 0.60, tree 0.43 and forest 0.00. Right, holdout RMSE for the ensemble (1.237) and the three members (1.341, 1.395 and 1.675). | Stack weights and holdout RMSE of ensemble vs members |
| 35 | `images/ch35_stationary_diff.png` | Two stacked line charts of the simulated random walk. The top panel is the raw level, wandering between 38 and 62, with an ADF p-value of 0.84. The bottom panel is the differenced series, centred on zero, with an ADF p-value of 1.5e-29. | Random walk level and its differenced series with the two ADF p-values |
| 35 | `images/ch35_detrend.png` | Left, daily demand with the fitted linear trend rising from about 107 to 113. Right, the same series after step_detrend: it is centred on zero, and the seasonal swing is still there. | Demand with fitted linear trend, and the detrended series |
| 35 | `images/ch35_rolling_ewm_expanding.png` | Line chart of daily demand in grey with three smoothers over it: a 7-day rolling mean, a 10-span exponentially weighted mean and an expanding mean. The first two follow the swings; the expanding mean moves slowly from 100 to 110. | Demand with rolling, ewm and expanding means from the three steps |
| 80 | `images/ch80_variance_model_choice.png` | Grouped bars of AIC and BIC for garch, student-t, gjr and egarch, each measured from the best value of that criterion. Student-t has the lowest AIC and plain garch the lowest BIC; the largest gap is 6.3 points. | AIC and BIC distance from best for four variance specs |
| 27 | `images/ch27_train_vs_test_fit.png` | Left, grouped bars of RMSE and MAE for the boosted model on the training and test weeks: RMSE 1.79 and 8.21, MAE 1.35 and 5.44. Right, R-squared of 0.995 on training and 0.905 on test. | Train vs test RMSE, MAE and R squared for the boosted model |
| 82 | `images/ch82_nested_design.png` | A grid of 12 colour strips over the 160 data rows. Each outer fold has one strip, with analysis rows in blue and assessment rows in orange, followed by three inner strips. The inner strips leave the outer assessment rows in grey and split only the rest. | Outer and inner fold membership per row for the 3x3 nested design |
| 71 | `images/ch71_rmse_by_quarter.png` | Grouped bars of held-out RMSE by quarter for boost, the stack and the equal-weight mean, plus a group for the year without the 2024-06-17 week. The second quarter is far higher than the others, at 13.3, 15.3 and 18.1. | Held-out RMSE by quarter and without the spike week for boost, stack and mean |

## Data figures for chapters 88, 34 and 16-186 (2026-11-15)

One row per PNG in `images/`. Regenerate all 15 with `python textbook/scripts/generate_ch42_ch49_ch95_ch105_figures.py`. The script executes each chapter's own python blocks and plots the objects they leave behind, so the figures follow the chapter code. Chapter 88 has no modelling code and its figure reads `py_mcp.annotations`. Chapter 83 runs only its `py_causal` block, because the MLflow blocks need the optional `mlflow` package. Chapter 186's figure shows values at HEAD, while the chapter's printed output is from the pinned commit.

| Chapter | PNG | Alt text | Description |
|---------|-----|----------|-------------|
| 42 | `images/ch42_tool_annotation_classes.png` | Left: bar chart of the 112 annotated py_mcp tools by class, 88 read-only, 15 mutating and destructive, 9 mutating and non-destructive. Right: a grid of the 24 mutating tools against destructiveHint, idempotentHint and openWorldHint, with fit_workflow marked destructive, cancel_formula_search marked idempotent and log_workflow_to_mlflow the only open-world tool. | Counts by annotation class and the hint grid of the mutating tools, from `py_mcp.annotations` |
| 49 | `images/ch49_rmse_vs_decision_cost.png` | Left: grouped bars of RMSE and newsvendor cost per day for the four forecasts on the 2023 test year. full_mean has the lowest RMSE at 9,986 and quantile_0.8 the lowest cost at 14,175. Right: cost per day against the cost ratio cu/co for full_mean, quantile_tau and seasonal_naive. The three lines start together at a ratio of 1 and the quantile line stays far below the other two at 4 and 9. | The chapter's scoring table and its cost-ratio sweep |
| 95 | `images/ch95_shared_residuals.png` | Left: line chart of the test residuals of the linear, tree and forest models over 52 months from September 2017 to December 2021. The three lines rise and fall together and all sit near -5 through 2020. Right: heatmap of the pairwise residual correlations, 0.982 for linear and tree, 0.947 for tree and forest, 0.895 for linear and forest. | Test residuals of three models and `cross_model_residual_correlation` |
| 96 | `images/ch96_cv_lag_gap.png` | Two panels of four horizontal bars each, training days in blue and the 7 assessment days in orange. With lag=0 each assessment window starts the day after training ends and the audit reports 4 findings. With lag=7 a 7-day gap separates them and the audit reports 0. | `time_series_cv` splits at `lag=0` and `lag=7` with the `audit_resamples` finding count |
| 97 | `images/ch97_triage_posterior.png` | Horizontal bars for the seven hypotheses at three stages: prior, after the first analyst and after both analysts. skill_missing falls from 0.500 to 0.111 to 0.002. harness_context rises from 0.090 to 0.602 to 0.983 and crosses the dashed edit threshold at 0.75 only after the second analyst. | `posterior()` for the prior, the first analyst and both analysts |
| 98 | `images/ch98_encoder_shrinkage.png` | Dot chart with one row per region, ordered from north (n=89) to island (n=2). A cross marks the raw level mean and four markers show the value from step_lencode_bayes, step_lencode_glm, step_lencode_mixed and step_target_encode, with a dashed line at the grand mean of 11.04. The markers sit on the cross for north, south and east. For island the raw mean is 1.22 and the encoded values run from 3.99 (target) and 4.12 (glm) to 6.57 (mixed) and 8.23 (bayes). | Raw level means against the four encoders' values per region |
| 99 | `images/ch99_objectives.png` | Bar chart of predicted sales for the baseline (86.87 at price 11, promo 10) and for the recommendations under three objectives: minimize gives 65.41 at price 14 and promo 0, target gives 100.00 at price 9.08 and promo 14.63, and maximize gives 111.74 at price 8 and promo 30. A dashed line marks the target of 100. | Recommendations of one `opt_spec` under minimize, target and maximize |
| 99 | `images/ch99_constraints.png` | Contour map of predicted sales over price from 8 to 14 and promo from 0 to 30, darkest at low price and high promo. A solid line marks the dict rule promo - 2 price <= -4 and a dashed curve marks the callable promo x price <= 120. Stars mark the recommendation with no constraint at price 8 and promo 30, with the dict rule at promo 12, and with the callable at promo 15. A dot marks the baseline at price 11 and promo 10. | `shop_fit` surface with the dict rule, the callable and the three recommendations |
| 99 | `images/ch99_search_trace.png` | Left: scatter of the 249 evaluated price and promo pairs on the curved fit, coloured by prediction, dense along price 8 with a star at price 8.00 and promo 20.07. Right: the prediction of each evaluation in order with the best-so-far line, which reaches about 109 within 10 evaluations and 110.61 at evaluation 203. | The `augment()` frame of the search on the curved fit |
| 100 | `images/ch100_threshold_grid_and_pnl.png` | Left: total net P&L against the threshold multiple for tuning and holdout dates, with the trade count at each point. The tuning line peaks at 78.78 with 44 trades at 0.5 and the holdout line falls from 23.59 at 0 to 4.99 at 2. Right: cumulative net P&L by exit date for the two ledgers at 0.5, the tuning ledger rising to 78.78 by early 2022 and the holdout ledger to 15.02 by late 2023. | Threshold grid on tuning and holdout dates, and cumulative net P&L of the chosen ledgers |
| 101 | `images/ch101_calibration_maps_and_loss_differential.png` | Left: calibrated probability against raw probability for the logistic, isotonic and beta calibrators, with a dotted diagonal. The logistic curve runs from about 0.22 to 0.78, the isotonic curve is a staircase and the beta curve is steep at both ends. Right: bar chart of the 48 loss differentials in date order, squared error of full_lm minus x_only_lm, mostly negative with a dashed mean at -5.66. | `Calibrator.apply_values` for three methods and the loss differential behind `diebold_mariano_test` |
| 102 | `images/ch102_outer_scores_and_picks.png` | Left: outer RMSE with a one standard error bar for five tuners. grid, race_win_loss and race_anova are at 0.5774, genetic at 0.5792 and sim_anneal at 0.5905 with the widest bar. Right: the penalty and mixture each outer fold selected, on a log penalty axis. The grid and race picks coincide at penalties 0.001, 0.01 and 1, the genetic picks lie between 0.001 and 0.016, and the annealing picks between 0.04 and 0.08. | Outer RMSE and per-fold selections of five nested tuners |
| 103 | `images/ch103_multiseries_forecasts.png` | Four panels, one per store, each with the last 28 training days in grey, the 14 test days in black and the recursive forecast in orange. The forecast follows the weekly cycle in every store. Test RMSE is 2.04 for north, 3.74 for south, 0.73 for east and 1.28 for west. | `skforecast_multiseries` forecasts against the 14 test days of each store |
| 104 | `images/ch104_overlap_good_vs_poor.png` | Two histograms of propensity scores for control and treated units with dashed trim lines at 0.01 and 0.99. At strength 0.5 both groups spread between about 0.1 and 0.9 and overlap. At strength 4.0 the controls pile up near 0 and the treated near 1, with 0.34 and 0.33 of each group outside the trim lines. | Propensity scores from two `overlap_plot` figures, redrawn from the plotly traces |
| 105 | `images/ch105_pfi_two_units.png` | Two horizontal bar charts of permutation importance for price, temp and noise at HEAD. With the default metric the bars are 1.368, 0.491 and 0.000 as a drop in R squared. With neg_root_mean_squared_error they are 15.387, 8.124 and -0.015 as a rise in RMSE, next to a note that the standard deviation of sales is 16.07. | Permutation importance with the default metric and with `neg_root_mean_squared_error` |
