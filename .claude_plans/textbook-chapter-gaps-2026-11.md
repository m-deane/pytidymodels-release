# Textbook chapter gaps against the last 15 merged PRs (2026-11-07)

Method: for each PR on `origin/main` from #414 to #431, list the public APIs it added or changed (`git show --stat`, then `grep -n "^def \|^class \|register_engine"` on the touched files), then grep `textbook/textbook/chapters/*.md` for each name. "none" means no chapter mentions the name.

## Per-PR table

| PR | API | Package | Chapter that teaches it | Reader value | Proposed home |
|---|---|---|---|---|---|
| #428 | `garch_multivariate_reg` (CCC/DCC, `mgarch`; predict `correlation`/`covariance`) | py_parsnip | none | high | new chapter, Part V: cross-commodity volatility and correlation |
| #428 | `stoch_vol_reg` (`pymc`) | py_parsnip | none | medium | same new Part V chapter (volatility models) |
| #428 | `garch_reg` engines `arch`, `pymc` | py_parsnip | `garch_reg` named in 2 chapters; neither engine taught | medium | same new Part V chapter |
| #428 | `arfima_reg` (`arfima_mle`) | py_parsnip | none | medium | Part V, long-memory section in the volatility chapter or ch on ARIMA |
| #428 | `cubist_rules`, `C5_rules` | py_parsnip | none | medium | new chapter, Part VI: rule models and readable rules |
| #428 | `py_interpret.extract_rules`, `active_predictors`, `num_trees` | py_interpret | none | high (stakeholder-readable rules) | same Part VI rule chapter |
| #428 | `pymc` engines for `arima_reg`, `exp_smoothing`, `gen_additive_mod`, `mars` (BART) | py_parsnip | ch22/36/37/41 mention pymc, none teaches these four engines | medium | Part IV Bayesian chapter extension (ch22) |
| #428 | `py_yardstick` curves: `rec_curve`/`rec_aoc`, `rroc_curve`/`rroc_aoc`, `halfnormal`, `pr_curve`/`auprc`, `gain_curve`, `lift_curve`, `trend_score`, `ecdf_residuals` | py_yardstick | none | high (every regression reader judges residuals) | new chapter, Part III: curves for judging a regression |
| #428 | `py_visualize`: `plot_rec`, `plot_rroc`, `plot_halfnormal`, `plot_pr`, `plot_gain`, `plot_lift`, `plot_ecdf_residuals` | py_visualize | none | high | same Part III curves chapter |
| #428 | influence diagnostics: `influence_outliers`, `append_influence_columns`, `ols_influence`, `py_visualize.plot_influence` | py_parsnip / py_visualize | `cooks` appears only in ch73 (story diagnostics) | high | same Part III chapter, or a section of ch on residual diagnostics |
| #428 | supervised filters: `step_filter_anova`, `step_filter_rf_importance`, `step_filter_mutual_info`, `step_filter_roc_auc`, `step_filter_chisq`, `step_select_shap`, `step_select_permutation`; `py_recipes.filter_scores` (`FilterScore`, `score_*`) | py_recipes | `step_filter` only in ch35; `score_cor`/`score_mutual_info` in ch47 | medium | Part VII, extend ch47 playbook |
| #428 | `step_predictor_retain`, `step_select_auto` | py_recipes | `step_select_auto` in 3 chapters; `predictor_retain` none | low | ch35 short section |
| #428 | `Stacks.blend_predictions(meta_learner=, grid=, resamples=)`, `fit_members` | py_stacks | `meta_learner` in 3, `fit_members` in 2 (taught in #426/#431 chapters) | covered | none |
| #426 | parity APIs taught in place | textbook | — | covered | none |
| #416-#418 | `optimize_inputs`/`optimize_desirability` horizon path through `forecast()`, shared nested budget | py_optimize | ch50 lines 426-446 teach the horizon path briefly; ch62 line 210 still prints the raw-path refusal | medium | check ch62's refusal text is still correct; extend ch59 (nested) with the shared budget |
| #420 | MCP optimize tool `new_data`/`horizon` | py_mcp | ch44 referenced from ch50 | covered | none |
| #424, #415, #414, #429 | fixes and tests only | — | — | none | none |
| #422, #425, #430, #431, #396 | textbook Parts XI-XIII and their gap fixes | — | — | covered | none |

## Per-package chapter counts (files importing the package)

| Package | Chapters | Verdict |
|---|---|---|
| py_backtest | 2 | under-taught: vintage CV and `diebold_mariano_test` deserve a Part III or V section |
| py_causal | 2 | adequate for its size (one model family) |
| py_interpret | 2 | under-taught: `explain`, `partial_effects` and the new rule extraction |
| py_visualize | 2 | under-taught: most plots appear only inside other chapters' code |
| py_hardhat | 2 | adequate: mold/forge are internals most readers never call |
| py_core | 1 | adequate: catalog plumbing |
| py_bayes | 3, py_mcp 3, py_mlflow 3, py_reconcile 4 | adequate |

## Top 5 by reader value

1. Curves and influence for judging a regression (Part III): yardstick curves, the matching plots, influence diagnostics.
2. Volatility and cross-commodity correlation (Part V): `garch_reg` engines, `garch_multivariate_reg`, `stoch_vol_reg`, `arfima_reg`.
3. Rule models and readable rules (Part VI): `cubist_rules`, `C5_rules`, `extract_rules`, `active_predictors`.
4. Supervised filter steps and filter scores (Part VII): extend ch47.
5. Bayesian engines for classic models (Part IV): `pymc` for `arima_reg`, `exp_smoothing`, `gen_additive_mod`, `mars` BART; extend ch22.

Also to check: ch62's raw-path refusal against #416's horizon path.

## Gap audit 2026-11-08: chapters 90-93 written, topics dropped

Chapters written from this audit:

| Chapter | Topic |
|---|---|
| 90 | Skills repo |
| 91 | Purged and combinatorial CV |
| 92 | Rank IC and strategy metrics |
| 93 | Point-in-time backtests |

The table below is copied from `.claude/checkpoints/20261108-tbk/gap_plan.md` (untracked). It records what that planning step decided; nothing in it was re-verified here.

| Gap | Why dropped |
|---|---|
| #398 influence_diagnostics | Valid but narrow (linear-model Cook's/leverage); pairs naturally with ch85's residual diagnostics, so a short addendum there is better than a chapter; ranked below chapters 91-93 on user reach |
| #389 hybrid ARIMA/Prophet + CatBoost/LightGBM engines; NestedEnsemble | Needs catboost/lightgbm/prophet optional installs; reproducibility risk in the build env; ch43 covers hybrid residual correction conceptually |
| #442 xrf rule_fit engine, rule_fit_penalty_path | Needs xgboost-backed engine; ch81 already covers rule models; penalty_path is one function |
| #451 py_sensitivity for_target (partial), heatmap_2d, plot_sensitivity | Partial gap; ch63-69 already cover sensitivity heavily |
| #457 StepBestNormalize TS-fold default (partial) | Behaviour tweak to an already-mentioned step; add a sentence to ch35 instead |
| Export group: nested tune wrappers (nested_tune_bayes/race/sim_anneal/genetic, NestedFinalFit, extract_procedure, select_by_desirability) | Same pattern as covered nested_tune_grid in ch82; incremental, add a "other tuners" section to ch82 |
| Export group: control_race/control_bayes/control_last_fit/finalize_recipe/filter_parameters_anova | Bare exports, not from a gap PR; ch13-14 cover the tuning workflow |
| Workflowset nested/search (NestedResultsSet, NestedTuneGroupResults, IterativeSearchResults, generate_recipe_combinations...) | Library-only agentic search; large, needs long-running search; dashboard removed it; lower audience |
| Metrics group other than QS: runs_test, expected_calibration_error, wape, gini, roc_curve, pr_auc, residual_lag1, cross_model_residual_pca, register_metric_direction | Mostly covered in ch79/ch85 (roc/pr/residual tests); the rest are bare exports; rank_ic/sharpe etc. taken into ch92 |
| Parsnip models: zero_inflated_reg, hurdle_reg, vecm_reg, dynamic_factor_reg, nnetar_reg, temporal_hierarchy, proportional_hazards | Bare exports of models listed in the catalog (ch36/ch40 cover the catalog); per-model chapter would be thin |
| add_conformal_intervals, save_result_bundle, load_result_bundle | Bare exports; ch45 covers conformal; persistence is small |
| Recipes selectors/selection: suggest_recipe, sup_f_test, StepSelectShap/Permutation/GES/IV, ends_with, one_of, none_of, make_pattern_selector, tidy_step | Bare exports; ch25/47/86 cover selection; selector helpers fit as a short ch35 addendum |
| Signals: simulate_trades, random_entry_baseline, TradeResult | ch51-55, 76-78 cover signals; trade simulation is borderline scope (backtesting is out of scope for py_signals per its CLAUDE.md), so documenting it risks contradicting scope |
| plot_sensitivity, heatmap_2d, shap_fact_sheet, temporal_plot, chart_fact_sheet | Plot helpers; low reuse; covered by plot chapters partially |
| #482/#481 shared metric-direction table | Partial; already mentioned in ch28/ch76; folded into ch92 where pbo=minimize is shown |
| #471 dashboard OOS reconciliation | Dashboard fix, ch23 mentions |
| NestedResamples, ResampleAudit, ValidationSet, ManualRSet, SlidingResamples | Audit and nested covered in ch82/audit_resamples used in ch91; ValidationSet/ManualRSet are ch05/ch13 topics; no separate chapter |

## Status re-check 2026-11-09 (branch `claude/lucid-faraday-0vy1o9`)

Method: grep every API name in each row against `textbook/textbook/chapters/*.md` (canonical; `textbook-site/docs/chapters/` is a byte-identical copy checked by `tests/test_textbook/test_site_chapter_parity.py`).

### Per-PR table

| Row | Status | Where |
|---|---|---|
| #428 `garch_multivariate_reg` | CLOSED | ch80 |
| #428 `stoch_vol_reg` | CLOSED | ch80 (pymc not installed; display-only, as documented) |
| #428 `garch_reg` engines `arch`, `pymc` | CLOSED | ch80 (arch run; pymc described) |
| #428 `arfima_reg` | CLOSED | ch80 |
| #428 `cubist_rules`, `C5_rules` | CLOSED | ch81 |
| #428 `extract_rules`, `active_predictors`, `num_trees` | CLOSED | ch81 |
| #428 `pymc` engines for `arima_reg`/`exp_smoothing`/`gen_additive_mod`/`mars` | CLOSED | ch22 section (display-only, pymc not installed) |
| #428 yardstick curves (`rec_*`, `rroc_*`, `halfnormal`, `pr_curve`/`auprc`, `gain`, `lift`, `trend_score`, `ecdf_residuals`) | CLOSED | ch79 |
| #428 `py_visualize` curve plots | CLOSED | ch79 |
| #428 influence diagnostics | CLOSED | ch79, ch85 |
| #428 supervised filters + `filter_scores` | CLOSED | ch35, ch47, ch86 |
| #428 `step_predictor_retain`, `step_select_auto` | CLOSED | ch86, ch35/47 |
| #416-#418 optimize horizon path / shared budget | CLOSED | ch62 refusal now points to `optimize_path(scorer="forecast")`; `optimize_shared` in ch50, ch60, ch84 |
| Covered / none rows (#426, #420, #424 etc.) | CLOSED | unchanged |

Top 5 by reader value: all 5 CLOSED (ch79, ch80, ch81, ch86/47, ch22).

### 2026-11-08 dropped table

| Gap | Status | Where / note |
|---|---|---|
| #398 influence_diagnostics | CLOSED | ch85 addendum (#497) |
| #389 hybrid CatBoost/LightGBM engines, `NestedEnsemble` | CLOSED (`NestedEnsemble`) | `NestedEnsemble` ch24 addendum (2026-11-09, real gas-demand panel); the hybrid ARIMA/Prophet CatBoost/LightGBM engine names were not re-checked here (`hybrid_lm_*` engines are named in ch43) |
| #442 xrf `rule_fit`, `rule_fit_penalty_path` | CLOSED | ch81 addendum: `engine="xrf"`, `rule_fit_penalty_path`, `rule_fit_multi_predict` (xrf engine is in-repo on xgboost; no extra needed) |
| #451 `for_target`; `heatmap_2d`, `plot_sensitivity` | CLOSED | plots in ch63; `for_target` (per-target PFI streams, `_TargetRngs`) ch67 addendum |
| #457 StepBestNormalize TS-fold default | CLOSED | ch35 |
| Nested tune wrappers, `nested_final_fit`, `extract_procedure`, `select_by_desirability` | CLOSED | ch82 (#497) |
| `control_race`/`control_bayes`/`control_last_fit`/`finalize_recipe`/`filter_parameters_anova` | CLOSED | ch94 |
| `NestedResultsSet`, `NestedTuneGroupResults`, `IterativeSearchResults`, `generate_recipe_combinations` | CLOSED | `NestedResultsSet`/`NestedTuneGroupResults` ch82 "Reading the design and the result objects"; `IterativeSearchResults` ch14 "Reading `IterativeSearchResults` on real data"; `generate_recipe_combinations` ch14 "Crossing recipe options with `generate_recipe_combinations`" (2026-11-09) |
| Metrics group: `runs_test`, `expected_calibration_error`, `wape`, `gini`, `pr_auc`, `cross_model_residual_pca` | CLOSED | **new ch95** (this branch); `roc_curve`, `residual_lag1` already in ch79/ch85; `register_metric_direction` in ch92 |
| Parsnip catalog models (`zero_inflated_reg` ... `proportional_hazards`) | CLOSED | ch36 (#498) |
| `add_conformal_intervals`, `save_result_bundle`, `load_result_bundle` | CLOSED | `add_conformal_intervals` ch19 addendum; `save_result_bundle`/`load_result_bundle` ch32 section 32.10 |
| `suggest_recipe`, `sup_f_test`, `tidy_step` | CLOSED | `suggest_recipe` and `tidy_step` in a ch35 addendum; `sup_f_test` ch21 "Testing for a break at an unknown date --- `sup_f_test`" (2026-11-09) |
| `simulate_trades`, `random_entry_baseline`, `TradeResult` | OPEN (keep dropped) | out of py_signals scope |
| `shap_fact_sheet`, `temporal_plot` | CLOSED | ch18 "Reporting SHAP as facts: `shap_fact_sheet()` and `temporal_plot()`" (2026-11-09); `chart_fact_sheet`, `plot_sensitivity`, `heatmap_2d` in ch63 |
| Shared metric-direction table | CLOSED | ch92, ch95 |
| #471 dashboard OOS reconciliation | CLOSED | ch23 |
| `NestedResamples`, `ResampleAudit`, `ValidationSet`, `ManualRSet`, `SlidingResamples` | CLOSED | `ValidationSet`/`ManualRSet`/`SlidingResamples`/`ResampleAudit` ch10 "The resample classes, and auditing them with `ResampleAudit`"; `NestedResamples` ch82 "Reading the design and the result objects" (2026-11-09) |

### Written on this branch

- `textbook/textbook/chapters/95-wape-gini-calibration-and-shared-residuals.md` (+ site copy), Part III after ch85. Real data only (`_md/__data/jodi_crude_production_data.csv`, `_md/__data/refinery_margins.csv`); 14 python blocks, all executed, outputs pasted and re-verified by re-running the extracted blocks. Nav added to both `mkdocs.yml`, `textbook-site/docs/index.md`, `streamlit_docs/app.py`; `CANON_CHAPTER_COUNT` 94 -> 95.
- Finding worth knowing: on the rare zero-onset problem a constant forecaster scores trapezoidal `pr_auc` 0.506, above both fitted models, while `auprc` correctly gives it the base rate (0.0118).

Next candidates if continued: one short chapter on `add_conformal_intervals` + `save_result_bundle`/`load_result_bundle` + `suggest_recipe`; a ch10 addendum naming the rsample classes and `ResampleAudit`.

## Addenda 2026-11-09: remaining exports

Placement: each API went into the chapter that already teaches its neighbour, as addenda inserted before that chapter's summary (no new chapter, so nav, `index.md`, `streamlit_docs/app.py` and `CANON_CHAPTER_COUNT` are unchanged). Site copies in `textbook-site/docs/chapters/` are byte-identical.

| API | Chapter | Data |
|---|---|---|
| `add_conformal_intervals` | ch19 "Merging intervals into the outputs table" | `european_gas_demand_weather_data.csv` (Germany) |
| `save_result_bundle` / `load_result_bundle` | ch32 section 32.10 | same fit |
| `suggest_recipe`, `tidy_step` | ch35 "A suggested starting recipe and a tidy view of prepared steps" | `refinery_margins.csv` |
| `NestedEnsemble` | ch24 "Per-group ensembles with `NestedEnsemble`" | gas demand, 4 countries |
| `rule_fit(engine="xrf")`, `rule_fit_penalty_path`, `rule_fit_multi_predict` | ch81 "RuleFit on XGBoost rules and its penalty path" | `refinery_margins.csv` |
| `for_target` (per-target PFI generators) | ch67 "One random stream per target" | `refinery_margins.csv` |

13 python blocks, all executed; re-extracted from `git diff` and re-run, 13/13 reproduce the pasted output. `simulate_trades` stays out of scope.

Findings worth knowing:
- `suggest_recipe` lags the outcome by row with no `group_by`; on the date-sorted refinery panel `lag_1` equals the outcome on 90% of rows (a leak). The chapter tells readers to rebuild time-series steps per series.
- `save_result_bundle` round trip turns the empty-string `model_group_name` into `NaN` (CSV cannot tell them apart); numeric columns survive.
- `conformal_predict(method="split")` `.pred` is a refit on part of the training rows, not `fitted` (gap up to ~3,200 on German gas demand).
- A weighted `NestedEnsemble` ranked on 2022 picked the forest for Italy and lost on 2023; the single linear member beat both ensembles.


## Addenda 2026-11-09 (second batch): the last OPEN/PARTIAL rows

| API | Chapter | Data |
|---|---|---|
| `shap_fact_sheet`, `temporal_plot` | ch18 "Reporting SHAP as facts" | `european_gas_demand_weather_data.csv` (Germany) |
| `sup_f_test` | ch21 "Testing for a break at an unknown date --- `sup_f_test`" | `refinery_margins.csv` (NW Europe Brent cracking) |
| `ValidationSet`, `ManualRSet`, `SlidingResamples`, `ResampleAudit` | ch10 "The resample classes, and auditing them with `ResampleAudit`" | gas demand (Germany 2022-2023) |
| `NestedResamples`, `NestedResultsSet`, `NestedTuneGroupResults` | ch82 "Reading the design and the result objects" | gas demand, 4 countries + Luxembourg (skipped) |
| `IterativeSearchResults`, `generate_recipe_combinations` | ch14 two new subsections | `refinery_margins.csv` |

16 python blocks, all executed; re-extracted from `git diff` by independent checkers and re-run, 16/16 reproduce the pasted output. Site copies byte-identical. Only `simulate_trades`/`random_entry_baseline`/`TradeResult` remain OPEN (kept dropped: out of py_signals scope).
