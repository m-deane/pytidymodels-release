# WS8C section proposals (December 2026)

Checked against the library at `3ae628157`. A row is here only when the callable exists. Sections already added in this pass are marked implemented. The rest are for WS9 and the maintainer. No files were renamed or moved.

## Implemented in this pass

| Chapter | Section | Callable | Why it is short enough |
|---|---|---|---|
| 51 | Two series do not share a cohort | `py_signals.core.cohort.CohortCollection.from_panel` via `DivergencePanel.as_cohorts` | One refusal and one filtered cohort. |
| 76 | Keeping the fitted workflows | `py_signals.tidymodels.signals_from_workflow` (`keep_fits`) | Four vintages, `assess=False`. |
| 93 | When every workflow fails | `py_workflowsets.workflow_set.WorkflowSet.fit_backtests` (`on_all_failed`) | One workflow, thirty daily rows. |
| 93 | The context a vintage fit stores | `py_workflows.workflow_spec.Workflow.fit` (`fold_context`), `py_recipes.fold_context.FoldContext`, `py_recipes.fold_context.VintageContext` | One fold of a 24-month series. |
| 95 | MAPE versus WAPE bars | `py_yardstick.mape`, `py_yardstick.wape` | The figure uses the Libya block the chapter already runs. |

## Proposed sections

### Signals (51-55, 76-78)

- **51, after the first `align`.** `DivergencePanel.alignment_report` (`py_signals.core.divergence_panel`). Where: beside the column list the first panel prints. Why: the report is the drop count for that join, and chapter 78 is the only place a reader meets it.
- **52, after the walk-forward block.** `py_signals.tidymodels.entry_exit_pairs`. Where: after `walk_forward_test`. Why: the pairs are the public trade log the timing tests summarise.
- **53, after the gas cohort.** `align(..., group_col=)` on `py_signals.align` (same argument `signals_from_workflow` forwards). Where: the refinery-versus-gas comparison. Why: the chapter builds two panels by hand; one stacked panel is the shape `as_cohorts` now refuses.
- **54.** No new section. The three commodity panels are single-series, so the stacked-group refusal does not change their numbers.
- **55, after the merged panel.** `py_signals.tidymodels.signal_ic` with `inference=True`. Where: after the Beta-Binomial block, only if the panel has enough cohorts to show `n_eff`. Why: chapter 78 shows the bootstrap on coal; this chapter's panel is the other worked example.
- **77.** No new section. `plot_cohort_paths` and `PlotConfig` already carry the figures.
- **78.** No new section. `signal_ic(..., inference=True)`, `carry_adjusted_divergence` and `alignment_report` are already run.

### Stacks (70-71)

- **71, after the blended interval.** `py_stacks.stacks.BlendedStack.calibrate` then `predict(type="pred_int")`. Where: next to the cross-fitted half-width of 11.05. Why: the chapter says calibration residuals take precedence, and it never calls `calibrate()` on the stack itself. `SimpleEnsemble.calibrate` is already shown.

### Story (72-75)

- **73, in the time-varying section.** `py_story.analysis.time_varying.analyze_time_varying_importance` still takes `date_col` (that name is the story API, not the backtest rename). Where: the existing call. Why: leave the argument. Renaming it to `date_column` belongs in the library.
- **74.** No new section. `variable_report` / `variable_reports` already take `date_col` and `group_col`.
- **75.** No new section. The exporters and `check_enhanced_narrative` are the chapter.

### Curves, volatility, rules, nested CV, multi-predict (79-83)

- **80, after the MA(1) forecast table.** The psi-weighted variance is already in the prose under that table (`garch_reg` in `py_parsnip.engines.arch_garch`). No further section.
- **82, next to the race_anova call.** `py_tune.nested.nested_tune_race_anova` (`seed=`). Where: the four-tuner comparison. Why: since the racing tuners joined the seeded set, `seed=` also fixes the order each fold's resamples are raced in. The chapter passes `seed=7` and does not say what it does to the race.

### Diagnostics, filters, gas (85-86, 88-89)

- **88, next to the differential-evolution paragraph.** `py_optimize.optimize.optimize_path` with `method="slsqp"`. Where: the sentence that says a squared capture curve leaves the path search on differential evolution. Why: `method="slsqp"` raises `ValueError: method='slsqp' is only available for a scalar optimize_inputs search` (verified on a two-row `linear_reg` path). The chapter's external SLSQP reference is still the right check. The block was not added here because replaying this chapter's searches is the long path.
- **89.** No new section. `py_optimize.constraints` still has `ramp` and `cumulative` only. There is no running-balance constraint, which is what the chapter says.

### Purged CV, ranking, backtests, tuning, metrics (91-95)

- **91.** No new section. `py_rsample.combinatorial_purged_cv` and `py_rsample.audit_resamples` are the chapter.
- **92.** No new section. The file was updated with the selection cookbook on 17 Nov 2026.
- **93, optional follow-up.** `BacktestResults.diebold_mariano_test` (`py_backtest.backtest_results`). Where: after the policy RMSE table, once `step` is smaller than `assess`. Why: overlapping test windows make the fold-level paired test anti-conservative, and the method is the per-prediction replacement. Too long for this pass (it needs two workflows and a stored prediction frame).
- **94.** No new section. The seed fix for chapter 94 landed with chapters 96-97.
- **95, after the probability block.** A reliability diagram for `py_yardstick.expected_calibration_error`. Where: beside the ECE number. Why: the chapter reports the score and does not show the bin frequencies it comes from. Larger than the WAPE bars, because the bin edges have to be read out of the metric's frame and checked against the printed ECE.

## For WS9: order, not renames

Do not renumber these files. Cross-references use the numbers.

- Chapters 76-78 continue 51-55, with 70-75 between them in the file list. A Part X intro line that points at 76 is enough. Moving the files would split every signals figure generator (`textbook/scripts/generate_part10_signals_figures.py` keys chapters by number).
- Chapters 88 and 89 are `optimize_path` case studies. A nav pointer from the optimisation part to those two files would help. Leave the filenames.
- Chapter 93 is the point-in-time chapter. It should stay separate from the earlier vintage chapter: 93 is the fill policy, the panel guard, broom readers and stored-fit sensitivity.

## Notes for the sensitivity and optimisation chapters

WS3 (sensitivity) and WS4 (optimisation) own those chapters. This pass did not edit them.

- `BacktestResults.sensitivity` and `BacktestResultsGrouped.sensitivity` (`py_backtest.backtest_results`, `py_backtest.backtest_results_grouped`) score stored fits. The grouped frame's leading column is `group`. `importance_over_vintages` refits instead. Chapter 93 states that. A sensitivity chapter that still says the backtest passes `group_by`, or that importance always refits, is behind #504, #523 and #531.
- `optimize_path` refuses the scalar engines (`slsqp`, `trust_constr`, `tree_milp`, `optuna`, `cma`) via `py_optimize.engines.refuse_non_scalar`. `optimize_inputs` is where those engines run (`py_optimize.engines.SCALAR_ENGINES`). An optimisation chapter that shows `optimize_path(..., method="slsqp")` will raise.
