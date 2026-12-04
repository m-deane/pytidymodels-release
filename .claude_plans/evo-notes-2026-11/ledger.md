# evo-notes-2026-11 run ledger

- Base: HEAD 615c04c (notes dated 2026-10-25 to 2026-11-08). First written 2026-11-12 on branch `claude/vigilant-pascal-0g06y6` at ef6cb0d.
- Evidence grades used below: STRONG = executed and observed; MODERATE = direct code reading; WEAK = naming, plausibility or a note alone.

## §0 Status

State on 2026-11-14. This ledger covers wave 1 of the notebook items: five dashboard areas. The work merged in #555 on 2026-11-12 with defects still open in every area. #561 closes them and is open for review.

| cluster | item | status | acceptance tests (by file name) |
|---|---|---|---|
| compare | K1 | DONE | `compare-layout.spec.ts` |
| compare | K2 | DONE | `compare-grouped.spec.ts` |
| compare | K3 | DONE | `compare-layout.spec.ts` |
| compare | K4 | DONE | `compare-grouped.spec.ts` |
| compare | K5 | DONE | `compare-layout.spec.ts` |
| compare | K6 | DONE | `compare-layout.spec.ts` |
| compare | K7 | PROPOSED - deferred | none; see `proposals/compare.md` |
| compare | K8 | DONE | `compare-stacking.spec.ts` |
| compare | K9 | DONE | `compare-backtest-gdist.spec.ts`, `test_compare_backtest_gdist.py` |
| compare | L1 | DONE | `test_compare_pareto_per_group.py` |
| compare | L2 | DONE | `leaderboard-in-compare.spec.ts`, `leaderboard-route.test.tsx` |
| forecast | FC1 | DONE | `fc1-exog-forecast-guidance.spec.ts`, `test_forecast_exog_preflight.py` |
| tuning | T1 | DONE | `t1-dark-theme-plots.spec.ts` |
| tuning | T2 | DONE | `t2-facet-by.spec.ts` |
| featsel | F1 | DONE | `saved-dataset-select.spec.ts`, `test_featsel_saved_sample_dataset.py` |
| featsel | F2 | DONE | `required-params-block-run.spec.ts`, `test_featsel_cutoff_defaults.py`, `test_featsel_runnable_flags.py`, `list-param-coercion.test.ts` |
| featsel | F3 | DONE | `test_featsel_no_row_cap_no_timeout.py`, `test_featsel_long_run_request_timeout.py`, `no-row-cap-timeout.test.tsx` |
| featsel | F4 | DONE | `test_featsel_parallel_methods.py` |
| featsel | F5 | DONE | `results-visualisations.spec.ts` |
| featsel | F6 | DONE | `test_featsel_fold_stability.py` |
| models | M1 | DONE | `m1-options-top.spec.ts` |
| models | M2 | DONE | `m2-chart-text-zoom.spec.ts` |
| models | M4 | DONE | `m4-cv-folds.spec.ts`, `test_models_cv_folds.py` |
| models | M5 | DONE | `m5-model-selector.spec.ts` |
| models | M6 | DONE | `test_models_shap.py` |
| models | M7 | DONE | `m7-no-shortlist.spec.ts` |
| models | MQ | DONE (reviewed and fixed, per the owner's decision) | `mq-coefficients.spec.ts` |

DONE means the item's change is on `main` (#555) and every acceptance test written for the cluster passes on the #561 branch. The item-to-file column is read from the file names; the files were not re-opened to confirm each mapping.

Test runs on the #561 branch (a5fb39f), 2026-11-14:

- `npm run lint`: 0 errors, 38 warnings.
- `npm run test`: 2,561 of 2,561 pass.
- `npm run build`: passes.
- Dashboard backend suite, `python -m pytest tests/ -n 3`: 1,832 pass, 4 fail, 1 collection error. The same 4 tests and the same collection error fail on a clean checkout of `main` at c72314e.
- Browser tests (the acceptance folder plus the specs the closing fixes added): 64 pass, 2 skip because `shap` is not installed.
- Library suite: not run for #561; its diff changes no library file.

### Closing fixes, 2026-11-14

The run's merge rule (three open-ended checks, no strong refutation) did not converge for any cluster after two repairs: each new pass found further unrelated items. The closing round replaced it with one fix per area and one fresh check that re-measured each cited defect and looked for breakage. All five areas were confirmed on the first round.

| area | commits on the #561 branch | cited defects | left open (disclosed in #561) |
|---|---|---|---|
| compare | 97fcc3a, 20a0ea0, e56eb22, aac1f15, 399a07a | 11 of 12 fixed | the `#` rank in Summary Statistics mixes groups (shared ranking code in `resultsStore.ts`); the table still scrolls sideways at 1440 px with CV metrics or the optional column groups; the split-preview route still uses the snapshot |
| models | e2ca30c, c898ab3 | 5 of 5 fixed | badges on SHAP, coefficient and CV Folds cards still read "pooled · all groups" on a global fit; a group of a pooled fit has no training rows of its own |
| featsel | f1c803c | 4 of 4 fixed | a hung method holds a run slot with no cancel (follows from F3; open security thread on #555) |
| tuning | 1da43a0 | 4 of 4 fixed | touch-phone legend over the x-axis title in facet panels (shared chart chrome); untuned runs show no chart |
| forecast | 7428b0c | 2 of 2 fixed | none in the Forecast panel |

Two follow-ups came out of the confirmations and are in #561: a backtest table with several series is refused with a 422 (c777c20; it was a completed run on one arbitrary series with an as-of date, and a 500 without), and the FC1 browser test no longer overwrites a tracked screenshot (a5fb39f).

Two existing tests changed because they pinned behaviour the fixes replace: `test_as_of.py::test_backtest_vintage_cv_and_run_see_the_filtered_frame` (6 rows to 16) and `leaderboardScope.test.tsx` (the header now sticks). `ipad-hub.spec.ts` H-P1-14 is back to its original assertion.

Not deployed: the Space still runs the build deployed on 2026-11-12 (Space commit 1b83440a), which predates these fixes.

### Update, 2026-11-12: wave-1 work merged

This section describes the merge of 2026-11-12. The status table above is the current state.

- The branch now holds `origin/main` 22a727c and the latest commit of each wave-1 change set (merge 90e6a7d). The acceptance checks for all five areas are back in the test path.
- That tree, which includes `pyarrow` in the Space image, was deployed to the `helwyr55/py-tidymodels-dashboard` Space on 2026-11-12 at the owner's request (Space commit 1b83440a).
- No change set met the run's merge rule (no strong refutation from any of the three checks). They were merged anyway: the owner asked for the work to be deployed as it stood, and the open defects below are carried forward as closing fixes.

| cluster | commit merged | correctness check | UX check | regression check | open defects from the final checks |
|---|---|---|---|---|---|
| featsel (F1-F6) | 32a50e3 | held | refuted | held | consensus chart axis title overlaps a tick label; the "Parallel workers" select clips its option text; consensus table hard to read at 390 px |
| models (M1, M2, M4-M7, MQ) | 083e8e4 | held | refuted | held | SHAP waterfall unreadable at 390 px; Influence / Curves / Rules errors for grouped selections; Relationships view ignores the selected group |
| compare (K1-K6, K8, K9, L1, L2) | 32dbff6 | refuted | refuted | refuted | Create Stack refuses runs with time-series members (K8); backtest folds on as-of data drop the newest published observation (K9); low-contrast cells and chips in Summary Statistics and Metrics by Aggregation; one stale Leaderboard line in the textbook; pre-existing test ipad-hub H-P1-14 was rewritten to assert the opposite |
| tuning (T1, T2) | f7f7531 | held | refuted | held | y-axis title overlaps a tick label on the main scatter at 390 px |
| forecast (FC1) | dd914bd | refuted | held | held | no implementation defect found; the FC1 browser check is racy (two elements match "12 steps") |

All acceptance checks passed for every cluster in its final verification, apart from the racy FC1 browser check. The full verdict text for each cluster is in the run journal; the closing fixes work from it.

### Status table as first written (2026-11-12, superseded)

| cluster | item | status |
|---|---|---|
| compare | K1 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K2 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K3 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K4 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K5 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K6 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K7 | PROPOSED - deferred |
| compare | K8 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | K9 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | L1 | BLOCKED - verification incomplete (no verdict from: regression) |
| compare | L2 | BLOCKED - verification incomplete (no verdict from: regression) |
| forecast | FC1 | BLOCKED - verification incomplete (no verdict from: correctness, ux, regression) |
| tuning | T1 | BLOCKED - verification incomplete (no verdict from: correctness, ux, regression) |
| tuning | T2 | BLOCKED - verification incomplete (no verdict from: correctness, ux, regression) |
| featsel | F1 | BLOCKED - pipeline stage failed |
| featsel | F2 | BLOCKED - pipeline stage failed |
| featsel | F3 | BLOCKED - pipeline stage failed |
| featsel | F4 | BLOCKED - pipeline stage failed |
| featsel | F5 | BLOCKED - pipeline stage failed |
| featsel | F6 | BLOCKED - pipeline stage failed |
| models | M1 | BLOCKED - pipeline stage failed |
| models | M2 | BLOCKED - pipeline stage failed |
| models | M4 | BLOCKED - pipeline stage failed |
| models | M5 | BLOCKED - pipeline stage failed |
| models | M6 | BLOCKED - pipeline stage failed |
| models | M7 | BLOCKED - pipeline stage failed |
| models | MQ | BLOCKED - pipeline stage failed |

### User decisions on open questions (recorded, they override the notes and any prior)

- GQ: ignore it; it is a personal reminder.
- W5: keep the "Expected signs" name, nested under a new collapsible "Prediction adjustments" group together with postprocessors, with "?" helper pop-outs.
- MQ: review the model coefficients panel for defects (grouped/pooled display, readability) and fix what is found.
- F3: remove the row cap and the per-method timeout outright, as the note says. This settles the design question P7 raised.

GQ and W5 belong to wave 2 (GQ is skipped; W5 is in the Workflow Builder cluster). MQ and F3 are implemented; see the status table at the top.

## §1 Prior update summary

One posterior per prior. Single-cluster priors take that cluster's clamped posterior. P8 had three cluster rows; they are combined by multiplying each cluster's likelihood ratio against the shared prior in odds space (the clusters cover disjoint items). Caps: STRONG any move, MODERATE 0.30, WEAK 0.10.

| P<n> | prior | posterior | grade + evidence | disconfirming |
|---|---|---|---|---|
| P1 | 0.55 | 0.25 | STRONG (compare). K8 fails on ungrouped standard runs too (API job 76ef33fd; UI on refinery Algeria): StackingPanel never calls /stacks/fit, and /stacks/fit wants a `.pred` column, so grouping plays no part. K4 does depend on payload shape: grouped mode sets model_id = wflow_id, which matches only standard-run ids, so nested runs (ids join wflow and model with a pipe) lose every row. These are two separate root causes. | Group-unawareness does recur across Compare: heatmap and table rows carry no group label (K2); Pareto and desirability pool groups (L1). M4, M5, M6 and R1 were not examined (models stage failed; R1 not in this run). |
| P2 | 0.50 | 0.20 | STRONG (forecast). Live backend runs on preem.csv and gas data plus a Playwright run: in all 5 failing scenarios (formula, step_lag recipe, step_fourier+normalize recipe, nested rand_forest, `target ~ .`) the missing columns are the user's raw exogenous predictors, never recipe-generated or outcome-derived columns. Outcome-lag recipes (the R-N03 path in WorkflowFit.forecast) and step_fourier date features forecast without new_data. Root cause: a dead backend preflight; forecast.py:913 reads `wf_fit.predictors`, and hasattr is False on all 8 persisted WorkflowFit objects. | The second half of P2 holds: the fix belongs in the backend forecast route, and the UI already renders an exogenous-guidance panel (ForecastPanel.tsx:522-541) that appears once the backend sends the 422. |
| P3 | 0.60 | 0.35 | STRONG (compare). K1 and K3 come from JSX order in ModelComparisonTabNew.tsx: FilterBar renders after the time-series and Summary Statistics panels. Measured tops on a real run: Filters 1594 px, Variable Filters 2072 px, time-series panel 469 px. No grid-column or Plotly sizing primitive is involved. | Only ModelComparisonTabNew.tsx and its panels were searched. E1, G4 and M2 sit in other clusters and were not examined, so shared primitives may still explain those. |
| P4 | 0.65 | 0.30 | STRONG (tuning). The predicted effect is real: in the live dark-theme render the tuning charts are light (`_fullLayout.paper_bgcolor` and `plot_bgcolor` '#fff'). The stated cause is wrong. TuningExplorer.tsx:575-580 does use theme tokens, but as CSS `var()` strings ('var(--background)', 'var(--surface)', 'var(--on-surface)', 'var(--border)') that Plotly cannot parse, so Plotly falls back to its defaults; those strings also override SafePlot's resolved palette because the caller wins in deepMergeLayout. A grep of TuningExplorer for 'template' finds only hovertemplate, and there is no light hex literal for chrome. | The visible symptom matches P4 exactly, and the fix P4 implies (use the resolved tokens the rest of the app uses) is the right one. Only the "hard-coded light template" mechanism is false. |
| P5 | 0.60 | 0.40 | MODERATE (compare; move 0.20, inside the 0.30 cap). K5: ParallelCoordinatesChart is shared with TuningExplorer and a snapshot test, so deleting the file would break Tuning. L2: 'leaderboard' is referenced by Sidebar.test, SectionSkeleton.test, e2e closure-live.spec, preview-orbital sections, App.tsx and routes, and old URLs fall back to 'details'. K6 is a counterexample: ResidualStagePanel is referenced only by ModelComparisonTabNew, with no frontend test, route or store key depending on it. No persisted store keys at all: navigationStore has no persist middleware. | K5 and L2 do carry the predicted test and route dependencies. W1 and M7 were not examined. |
| P6 | 0.45 | 0.45 | No grade, no update (UNRESOLVED). The featsel pipeline stage failed, so no triage or verdict exists for F1. | An unparked acceptance check for F1 exists (react-dashboard/tests/acceptance_evo_notes_2026_11/test_featsel_saved_sample_dataset.py, which targets a sample dataset saved in the Data tab and its listing by GET /api/data/datasets). The integration gate reports 10 test_featsel_* failures as a group, not per file, so no F1-specific observation is recorded. |
| P7 | 0.40 | 0.40 | No grade, no update (UNRESOLVED). The featsel pipeline stage failed; no hang or OOM test was run. | The user decided F3: remove the cap and timeout outright. P7 is overridden as a design choice whatever its credence. |
| P8 | 0.35 | 0.17 | STRONG in three clusters: compare 0.35 -> 0.20 (all 11 compare items present on HEAD 615c04c; K4, K8, K9 reproduced in UI and API; K1, K3, K5, K6 observed in UI; K2, L1, L2 observed), forecast 0.35 -> 0.33 (FC1 reproduces: live 400, Playwright alert "Required base columns missing from new_data"), tuning 0.35 -> 0.32 (T1 fails live; T2 has no facet control). Combined odds 0.5385 x 0.4643 x 0.9146 x 0.8739 = 0.1999, so p = 0.17. 14 of 14 examined items are unfixed. | 13 status-table items (F1-F6, M1, M2, M4-M7, MQ) were not examined. git log since 2026-10-20 on the touched files shows only the squashed commits caa8e0e/57be9c9, so history cannot show whether other notes were fixed earlier. |

### New hypotheses (stated this run, none tested)

| id | cluster | claim | prior | status |
|---|---|---|---|---|
| H1 | compare | Compare sub-tabs whose only frontend tests mock the backend API (BacktestTab.payload.test mocks runBacktest) are broken end-to-end; a real-backend e2e per sub-tab would have caught K8 and K9. | 0.25 | UNRESOLVED |
| H2 | compare | Grouped Analysis mode also breaks other Compare panels that key on model_id (time-series model selection, Quick Compare, Model Analysis) on nested runs, not only Metrics by Aggregation. | 0.20 | UNRESOLVED |
| H3 | compare | EnsembleBuilder member metrics on a nested run do not reproduce the per-group fits (linear_reg pooled RMSE 9.09 against per-group 6.48 and 9.08, where the pooled value should be about 7.9), so nested members may be predicted on pooled rows. | 0.15 | UNRESOLVED |
| H4 | forecast | The Workflow Builder's default `${target} ~ .` formula (FormulaSurfaces.tsx:171, RecipeGridBuilder.tsx:109, workflowExecutionService.ts:194) makes most dashboard runs exogenous-predictor models, so FC1 hits the default path; observed in a live run where predictors=[] and `target ~ .` demanded 8 columns. | 0.25 | UNRESOLVED |
| H5 | forecast | Two other Forecast-tab failures also produce "columns not found" reports: a future-predictors CSV missing a predictor (400 with raw text), and a CSV whose row count differs from the Horizon box (400 "new_data must have N rows"). | 0.20 | UNRESOLVED |
| H6 | tuning | QuickComparePanel.tsx:228-229 sets Plotly paper_bgcolor/plot_bgcolor to 'var(--surface)', so it paints white in the dark theme by the T1 mechanism (not rendered this run). | 0.25 | UNRESOLVED |
| H7 | tuning | Tuning "Parameter Importance" reports more than 100% variance explained on multi-workflow runs (observed 233.2% and 188.5%): calculateParamImportance uses unweighted between-group variance and treats a parameter missing from a workflow as a 'null' level. | 0.25 | UNRESOLVED |
| H8 | tuning | Nested tuning runs mix pooled-CV means with per-group final-fit test-split stats in one landscape, so "Best Configuration" ranks Norway test rmse 44.65 against pooled CV means near 865. | 0.25 | UNRESOLVED |
| H9 | tuning | The Tuning Metric picker shows 'mae' while the charts plot rmse (an unset selectedMetric renders the first option); the serializer keeps only primary-metric combos, so choosing any other listed metric empties the charts. | 0.20 | UNRESOLVED |
| H10 | tuning | The tuning scatter plots configurations from workflows that lack the selected parameter at x=0, because Number(null) === 0 (for example boost_tree rows on the mixture axis). | 0.20 | UNRESOLVED (the tuning winner's commit 135f2db is titled "skip missing params"; WEAK, not verified) |
| H11 | tuning | In nested tune_grid runs, per-group final rand_forest rows report trees=500 although the tune_grid best was trees=200: either the per-group fits are not finalized or the stats report the default. | 0.15 | UNRESOLVED |

## §2 Surviving change sets - ranked by fitness

None is merged. All three are BLOCKED on missing verifier verdicts; compare-g0-1 also carries two open refutations.

| rank | id | cluster | seed | fitness | acceptance passes | branch @ sha (worktree) | status |
|---|---|---|---|---|---|---|---|
| 1 | forecast-g0-0 | forecast | minimal | 20.45 | 2 | evo/evo-notes-2026-11/forecast/forecast-g0-0-r1-2 @ 4744f14 (.claude/worktrees/wf_61dcbfe4-b40-68) | BLOCKED - verification incomplete (no verdict from: correctness, ux, regression) |
| 2 | compare-g0-1 | compare | literal | 19.75 | 14 | evo/evo-notes-2026-11/compare/compare-g0-1-r1 @ 1defcc6 (.claude/worktrees/wf_61dcbfe4-b40-70) | BLOCKED - verification incomplete (no verdict from: regression) |
| 3 | tuning-g1-0 | tuning | mut(tuning-g0-0) | 18.27 | 3 | evo/evo-notes-2026-11/tuning/tuning-g1-0-r1 @ 135f2db (.claude/worktrees/wf_61dcbfe4-b40-72) | BLOCKED - verification incomplete (no verdict from: correctness, ux, regression) |

### 1. forecast-g0-0 (20.45)

- Plan: in the forecast route, derive the fitted workflow's exogenous inputs so the existing 422 guidance fires (FC1).
- Commits on the branch: 061c7de "derive forecast exogenous inputs so the 422 guidance fires", 4744f14 "name the raw inputs a forecast needs, recipe-read ones too".
- Files changed outside the acceptance checks and plan files (`git diff --stat 615c04c...4744f14`): py_workflows/workflow_fit.py (+/-48, a library change), react-dashboard/backend/api/routes/forecast.py (+376), and new tests react-dashboard/tests/test_forecast_exog_preflight_paths.py and tests/test_workflows/test_forecast.py. Because it touches the library, the missing regression verdict matters more here than for compare-g0-1, which changes no py_* code.
- Acceptance: FC1-backend-exog-preflight and FC1-e2e-exog-guidance pass (implementer run; no independent verdict).
- Open refutations: none recorded, because no verifier ran.
- Code reading of 4744f14 for this ledger (MODERATE; I did not execute it): `_future_rows_message` takes `supplied = set(new_data.columns)` when rows are present and names only the absent candidate columns, and `_forecast_with_input_guidance` turns a library missing-column 400 into the same 422. So in code, the r1-2 revision covers the partial-CSV case that culled forecast-g0-1 and forecast-g1-0, and the error-text dependence that culled forecast-g0-2 is now only a fallback behind the preflight. `check_exog_forecast_feasibility` (lines 191-240) still returns None for non-empty new_data; the partial case runs through `_future_rows_message` instead.
- Known follow-up: the FC1 e2e check itself (fc1-exog-forecast-guidance.spec.ts) has one `no-irregular-whitespace` lint error at 32:48, per the compare correctness verifier. It must be fixed when that check is unparked.

### 2. compare-g0-1 (19.75)

- Plan: Compare, user-first: filters at the top, group-labelled summaries, working Stacking and Backtest, per-group Pareto, Leaderboard moved into Compare.
- Commits on the branch: 646ba4a "reorganise Compare and fix grouped summaries, stacking, backtest and per-group Pareto", 1defcc6 "Compare leaderboard header, stacking on phones, backtest plots and hub link".
- Passing evidence (STRONG, both verifiers executed it at 1defcc6): all 14 acceptance checks pass on fresh ports (K1, K3, K5, K6, K4, K2 x2, K8, K9 UI and route, L1 x2, L2 x2); `npx tsc -b` and a non-incremental `tsc -p tsconfig.app.json` exit 0; `npm run build` exits 0 with the 6144 MB heap; full vitest 2406 pass and 4 fail, all 4 featsel acceptance checks this branch does not touch; affected e2e 29 pass and 1 pre-existing skip; targeted backend 309 pass and 1 skip; two mutation checks (rank_score direction, groupKey forced to '') make the Best-badge tests fail as they should. The full backend suite did not complete (stalled over 30 min in tests/test_asof_signals.py::test_full_job_planted_vs_null), so full-suite status at this sha is unverified.
- Open refutation 1, correctness lens, grade MODERATE:
  - L1 is half done. Pareto is per group, but desirability still pools all groups: ModelLeaderboard.tsx lines 180-203 build default targets from min/max over all rows, and the /desirability route (results.py:2019) scores all rows together. On a real nested refinery job (Algeria + Denmark), pooled bounds give Denmark rand_forest 1.000, Denmark linear_reg 0.504, Algeria linear_reg 0.093 (Algeria's within-group Pareto-front model), Algeria rand_forest 0.000.
  - The pre-existing test ipad-hub.spec.ts H-P1-14 ("sticky Leaderboard header sits at the top") was edited to drop the Leaderboard tap and now passes on a header whose position is 'relative', so it no longer tests what its title says. This edit must be rewritten or reverted before any merge.
  - K8 on nested runs: stacks.py ranks members on the test rows and then scores the ensemble on the same rows; the panel labels those numbers "Ensemble vs Members (test rows)" with no note that they are optimistic.
  - Minor: src/sectionSkeleton.ts still lists a dead 'leaderboard' dashboard tab.
- Open refutation 2, UX lens, grade STRONG (screenshots plus DOM measurement, 144 files prefixed `skeptic-compare-g0-1-r1-` in screens/):
  - At 390 px the Plotly modebar covers chart titles: time series 190x16 px, Ensemble Member Weights 194x19 px, backtest Accuracy Over Time 145x19 px, Revision Impact 112x19 px. At 1440 px every overlap is 0.
  - Revision Impact x-axis title is clipped at 390 px ("Revision (final minus first relea").
  - Embedded leaderboard at 1440x900 with Desirability on: a 1244 px table in a 1120 px card; "CV trend" and its chips are cut off; R² "-2.59e-3" wraps.
  - Pareto badge digit contrast 1.14:1 (light) and 1.10:1 (dark).
  - Summary Statistics (K2 panel) in light theme: text contrast 1.37:1 on green cells and 1.62:1 on red cells.
  - Stacking weight labels at 390 px truncate to "Algeria · formula_…" and "Denmark · formul…", so each group's two rows look alike on touch screens.
  - Intent concerns (MODERATE): leaderboard ranks still pooled across groups; WinnerBanner on the nested run names models with no group label; K9 runs VintageCV on a one-vintage as-of snapshot and refits only the first workflow; nested stacking scored Algeria 152.70 against 150.77 for linear_reg alone.
- Fix hints carried by the refutations: per-group desirability bounds (frontend defaults or the route, as `_pareto_ranks` does for Pareto) with a nested refinery test; rewrite H-P1-14; an optimism note on nested stacking; keep the modebar off titles at narrow widths; shorten the Revision Impact axis title below sm; hide Engine and CV trend columns below xl; a contrasting Pareto badge; theme-aware heatmap tint text; group on its own line in phone weight labels.

### 3. tuning-g1-0 (18.27)

- Plan: Tuning tab: drop the unparseable `var()` chrome so SafePlot themes every chart, and add a "Facet by" control whose panels never mix tuning-resample rows with final-fit rows.
- Commits on the branch: d62db8b "theme Tuning charts from the palette and add a Facet by control", 135f2db "scope Tuning Best/1-SE markers per workflow and skip missing params".
- Acceptance: T1-a, T1-b and T2-a pass (implementer run; no independent verdict).
- Open refutations: none recorded, because no verifier ran.
- Lineage: mutation of tuning-g0-0 (17.85), which it displaced from the front at generation 1.
- No py_* library files changed (`git diff --stat 615c04c...135f2db -- 'py_*'` is empty; the same holds for compare-g0-1 at 1defcc6).

### Generations

| cluster | gen | born (fitness, passes) | front |
|---|---|---|---|
| compare | 0 | compare-g0-0 (19.2, 14); compare-g0-1 (19.75, 14); compare-g0-2 (18.8, 14) | compare-g0-1 |
| compare | 1 | compare-g1-0 (17.58, 12) | compare-g0-1 |
| forecast | 0 | forecast-g0-0 (20.45, 2); forecast-g0-1 (17.95, 2); forecast-g0-2 (20.29, 2) | forecast-g0-0 |
| forecast | 1 | forecast-g1-0 (18.55, 2) | forecast-g0-0 |
| tuning | 0 | tuning-g0-0 (17.85, 3); tuning-g0-1 (17.4, 3); tuning-g0-2 (15.45, 2) | tuning-g0-0 |
| tuning | 1 | tuning-g1-0 (18.27, 3) | tuning-g1-0 |

In compare and forecast the gen-1 mutation scored below its parent, so the gen-0 winner stayed on the front.

## §3 Culled candidates

- forecast-g0-2 -> 20.29 -> refusal keyed off library error text (a single-quoted training column inside a 400 from a ValueError), so a KeyError or an unquoted engine error fell through `_try_forecast_from_pkl` to the stored-JSON fallback instead of the 422.
- compare-g0-0 -> 19.2 -> L2 mounted a second, independent ModelLeaderboard (its own search, group filter and rank from activeResult.modelStats) that ignores Compare's FilterBar, Grouped Analysis, slicers and constraints, so WinnerBanner, Summary Statistics and the leaderboard can rank the same models differently; the Pareto badge still counted rank-0 rows across groups.
- compare-g0-2 -> 18.8 -> same L2 flaw: a standalone leaderboard beside Summary Statistics with its own /leaderboard and /pareto calls, ranking by the primary metric while Summary Statistics ranks by the composite rank_score; desirability stayed pooled.
- forecast-g1-0 -> 18.55 -> `_raise_if_exog_missing` still returned early for any non-empty new_data; posting the held-back rows without `new_sweet_sr_margin` returned the raw 400 "Required base columns missing from new_data".
- forecast-g0-1 -> 17.95 -> guidance fired only when new_data was empty, so a future-predictors CSV missing one predictor or with the wrong row count still got the raw 400; recipe column naming was a heuristic that could miss step-read columns or name dropped ones.
- tuning-g0-0 -> 17.85 -> not in the culled list supplied to this ledger; displaced from the front at generation 1 by its own mutation tuning-g1-0 (18.27); no separate cull reason was recorded.
- compare-g1-0 -> 17.58 -> K9 still failed (12 of 14 checks): `_run_backtest_sync` read the formula from `Workflow._formula` / `first_fit._blueprint`, neither of which exists, so it fell back to 'y ~ .', every fold was skipped ("outcome 'y' not in test data") and GET /backtest/results returned 400.
- tuning-g0-1 -> 17.4 -> T2 panel headings as specified join neighbouring text without a separator in card.textContent (for example "...Model typeGroupformula_1_boost_tree6 configs..."), so the T2-a label-boundary check fails for every facet.
- tuning-g0-2 -> 15.45 -> facet panels were labelled only through the Plotly title, which renders after tick labels and legend items, so textContent fails the T2-a lookbehind for every level; its unit test mocked SafePlot and could not catch this; the backend helper returned the string 'None' instead of None.

## §4 Calibration statement

### STRONG versus inferred

- STRONG (executed and observed): presence of all 14 examined items on HEAD 615c04c (11 compare, FC1, T1, T2) through live API calls, UI runs and Playwright. Every STRONG prior move (P1, P2, P3, P4, P8) rests on these runs. For compare-g0-1: 14/14 acceptance checks, tsc, build, vitest, targeted backend tests, mutation checks, and the UX defects measured from screenshots and the DOM. The integration gates on ef6cb0d (listed below).
- MODERATE (code reading): the P5 update (reference search); the K8 nested-optimism and K9 single-vintage concerns against compare-g0-1; this ledger's reading of forecast-g0-0 at 4744f14, which suggests the partial-CSV gap is closed in code but was not executed.
- WEAK: the tuning winner's commit subject "skip missing params" as a link to H10.
- Inferred only: the P8 combination assumes the three cluster updates are independent because they cover disjoint items.

### What could not be verified

- The featsel and models clusters: their pipeline stage failed, so F1-F6, M1, M2, M4-M7 and MQ have no triage, ranked candidates or verdicts. Candidate branches exist anyway (featsel-g0-0 @ 307a537, featsel-g0-0-r1 @ ee593cf, models-g0-1 @ 6abc68f, models-g0-1-r1 @ 81e22c1), but no fitness or verdict was recorded for them, so they appear in neither §2 nor §3. Their acceptance checks stay in the test paths and fail in the gates: 4 frontend (featsel/list-param-coercion, featsel/no-row-cap-timeout x3) and 14 backend (10 test_featsel_*, 3 test_models_cv_folds, 1 test_models_shap).
- P6 and P7: no evidence collected. P7 is settled by the F3 decision.
- A regression verdict for any winner. Forecast-g0-0 and tuning-g1-0 also lack correctness and UX verdicts.
- The full backend suite at compare-g0-1's sha (stalled in tests/test_asof_signals.py::test_full_job_planted_vs_null).
- Items named by priors but outside this run's examined set: E1, G4, W1, R1, plus GQ and W5 (decided by the user, no status row).
- The H1-H11 hypotheses: stated, none tested.

### Least-confident change

No change shipped: integration merged nothing. Of the surviving candidates, compare-g0-1 is the least confident. It is the only one with recorded refutations (UX STRONG, correctness MODERATE), it leaves half of L1 (pooled desirability) in place, and it edits a pre-existing test (ipad-hub.spec.ts H-P1-14) so that it passes without checking what its title claims. That edit has to be undone or rewritten before a merge. Forecast-g0-0 and tuning-g1-0 carry no independent verdict at all; their confidence rests on the implementer's own passes of 2 and 3 acceptance checks. Forecast-g0-0 also changes library code (py_workflows/workflow_fit.py) that no gate in this run exercised at its sha.

### Did the priors hold

No. They were not merely confirmed. Every prior that received evidence moved down and none rose: P1 0.55 -> 0.25, P2 0.50 -> 0.20, P3 0.60 -> 0.35, P4 0.65 -> 0.30, P5 0.60 -> 0.40, P8 0.35 -> 0.17. What survived was partial. P4 predicted the symptom correctly (light charts on the dark page) but named the wrong mechanism: the cause is unparseable `var()` strings, and there is no hard-coded template. P2's "fix belongs in the backend" half held while its "recipe-generated column" half failed. P5 held for K5 and L2, with K6 as a counterexample. P1's shared group-unawareness theme is real, but K4 and K8 have two different root causes. P6 and P7 were never tested.

### Integration record

- Head after integration: ef6cb0d1683b077376c96350b32307be27916be8. Conflicts: none. Merged: none.
- Gates on ef6cb0d:
  - `npm run build` with NODE_OPTIONS=--max-old-space-size=6144: exit 0, matches baseline.
  - `npm run lint`: exit 0, 0 errors and 38 warnings, matches baseline.
  - `npm run test`: exit 1, 2375 baseline tests pass, 4 failures all unparked featsel acceptance checks. No regressions.
  - Backend `python -m pytest tests/ -q -n 3 -p no:cacheprovider`: exit 1, 18 failed, 1708 passed, 54 skipped, 3 errors. Non-acceptance failures equal the baseline (test_demand_actual_fix collection error once per xdist worker, catboost params, two perf invariance tests, predictor_retain expression). The other 14 are unparked featsel and models acceptance checks. Run with -n 3 because serial runs stall at test_asof_signals.py::test_full_job_planted_vs_null.
  - Library fast gate (`-m "not slow" -n auto`): exit 1, 10 failed, 13675 passed, 367 skipped. 9 match the baseline; test_mcp/test_tuning.py::TestTuneHyperparameters::test_boost_tree_default_grid hit the 600 s MCP timeout under load and passes alone (exit 0, 5.08 s).
- Parked acceptance checks (git mv in e937154, under .claude_plans/evo-notes-2026-11/pending-checks/): K1-order (also K3, K5, K6), K4-grouped-aggregation (also K2 x2), K8-create-stack, K9-backtest-ui, K9-backtest-route, L1-pareto-every-group (also L1 within-group), L2-route-sidebar, L2-compare-hosts-leaderboard, FC1-backend-exog-preflight, FC1-e2e-exog-guidance, T1-a (also T1-b), T2-a, and `_support/` (compareRun.ts, tuningRun.ts). Each must move back into its test path with the change set it checks.
- Not committed: most screenshots in .claude_plans/evo-notes-2026-11/screens/ (about 325 MB in total, with the disk near full), and 28 untracked react-dashboard/uploads/ files written by the backend suite.
- Worktrees left (33, none pruned): branch worktrees b40-48 (featsel-g0-0, 307a537), b40-49 (models-g0-1, 6abc68f), b40-50 (compare-g0-1, 646ba4a), b40-51 (forecast-g0-0, 061c7de), b40-52 (tuning-g1-0, d62db8b), b40-68 (forecast-g0-0-r1-2, 4744f14), b40-69 (models-g0-1-r1, 81e22c1), b40-70 (compare-g0-1-r1, 1defcc6), b40-71 (forecast-g0-0-r1, 0c7acab), b40-72 (tuning-g1-0-r1, 135f2db). Detached verifier worktrees: b40-53..55 (307a537), b40-56..58 (6abc68f), b40-59..61 (646ba4a), b40-62..64 (061c7de), b40-65..67 (d62db8b), b40-73..75 (ee593cf), b40-76..78 (81e22c1), b40-79..80 (1defcc6). All under /home/user/py-tidymodels2/.claude/worktrees/wf_61dcbfe4-*.

### Open questions

1. K9: Which predictor policy should the dashboard backtest use on as-of data? Strict point-in-time leaves every test predictor blank, so every fold fails. Options: 'first_release', 'persistence' or a known-in-advance column list. Should it be a control on the Backtest sub-tab?
2. K9: Should the Backtest vintage column default to the Data tab's as-of column, and should the training window be set apart from the horizon? Today initial = assess = horizon months, which gives 2 folds on 48 months.
3. K2: Show the group as a label or column on every flat row, or nest each model's per-group rows under an expandable model row? This applies to both the table and the heatmap.
4. L1: On nested runs, should desirability bounds be per group, user-set targets, or the observed min/max (which always scores the worst model 0)?
5. L2: After the merge, should the leaderboard replace Compare's Summary Statistics/WinnerBanner ranking or sit beside it? Does the Spatial Hub (preview-orbital) keep a Leaderboard section?
6. K8: Should "Create Stack" be rewired to the working /stacks/ensemble path, with the /stacks/create, /stacks/fit and /stacks/weights routes retired? What should a single-workflow run show?
7. K7: Which new Compare panels are wanted, for example Diebold-Mariano pairwise significance or backtest drift analysis?
8. For exogenous-predictor models with no future CSV, should the Forecast tab refuse with guidance (the current design intent, which the FC1 checks assert), or offer a fill such as carrying the last observed predictor values forward the way py_backtest's future_predictors='persistence' does? A fill would forecast from assumed inputs.
9. When a future-predictors CSV is uploaded, should its row count set the horizon (the library already infers horizon from new_data when horizon is omitted), or should a mismatch with the Horizon box stay an error?
10. T2: Should faceting take one dimension at a time (Facet by: Group, Model type or Workflow), or combine two (for example rows = group, columns = model type)?
11. T2: Nested runs tune on the pooled data (combos carry no group), and the per-group rows are final-fit test-split stats. Should a Group facet show the pooled landscape as its own panel, repeat it in every group panel, or should the backend tune per group?
12. T2: Should the facet also apply to the parallel-coordinates and parameter-importance charts and to the config-mode bar chart, or only to the main chart?

Decisions requested by the compare proposal:

13. K7: After the fixes, which new Compare panels: none, significance only, or significance plus a drift summary? Keep the unused per-model routes (qq, importance, traffic_lights) and the two unused conformal client functions for Model Details, or remove them?
14. K7a: A significance panel? If so, based on the test split (new results route), on multi-workflow backtests (fix the backtest route after K9), or shown as a leaderboard column? Fix or remove the current /backtest/diebold-mariano route, which can never succeed today?
15. K7b: Keep drift as Backtest plots only, add a summary line built on detect_performance_degradation (with what threshold and window; the library defaults are 10% and 3 vintages), or invest in storing predictor drift?
16. K7c: Which table is the authoritative ranking on Compare (leaderboard, Summary Statistics, or both for now), and must WinnerBanner's winner always match the leaderboard's first row?
17. L1c: On nested runs, should desirability bounds come from each group's observed range, from a tolerance against each group's best model (with what default tolerance per metric), or from the selected group only?
18. L1d: Add user-set bounds, weights and exponents (the backend already accepts weights and exponent), or only explain current scores by showing the per-metric parts? Keep the zero-tolerance rule, where any metric at 0 makes the overall score 0?
19. L1e: Should the Pareto button show the front rows shown, "k of n" on the filtered view, or no count?

### Proposal paths

- /home/user/py-tidymodels2/.claude_plans/evo-notes-2026-11/proposals/compare.md: design note for K7 (K7a Diebold-Mariano, K7b drift analysis, K7c leaderboard inside Compare) and the unscheduled L1 findings (L1c pooled desirability bounds, L1d zero-at-worst bounds with no controls, L1e Pareto badge count). Recommends no new Compare panels until the fixes land, then one significance panel on test-split outputs; a drift summary after K9; per-group tolerance bounds for desirability; a bounds, weights and exponent popover; and a "k of n" Pareto count. Decisions 13-19 above come from it.
