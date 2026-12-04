# Compare tab: decisions still open

Date: 2026-11-09. Repo state: HEAD `0ee96fa`. Paths are relative to the repo root, and line numbers refer to that commit.

This note covers the Compare items that need your call before anyone writes code:

| Id | Topic |
|---|---|
| K7 | Should Compare get new panels, and which ones |
| K7a | Pairwise significance (Diebold-Mariano) |
| K7b | Backtest drift analysis |
| K7c | Leaderboard scoring and the Group column inside Compare |
| L1c | Desirability bounds are pooled across groups |
| L1d | Desirability bounds equal the observed min and max, and the UI has no controls for them |
| L1e | The Pareto badge ignores the group filter |

The fixes already scheduled (K1 to K6, K8, K9, per-group Pareto ranks in L1, and the L2 move of the leaderboard into Compare) are taken as done wherever a recommendation depends on them. Each section says when it does.

## Measurements used below

For this note I re-ran one real nested job: `_md/__data/refinery_margins.csv`, Algeria and Denmark, `linear_reg` and `rand_forest` (50 trees), an 80/20 `initial_time_split`, run through `WorkflowExecutor` in `react-dashboard/backend/services/workflow_executor.py` with the same config as `react-dashboard/tests/acceptance_evo_notes_2026_11/test_compare_pareto_per_group.py`. I then called `get_desirability` and `get_pareto` from `react-dashboard/backend/api/routes/results.py` and `py_yardstick.dm_test` on the stored outputs.

Test-split metrics (38 test rows for Algeria and 39 for Denmark, per model):

| Group | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Algeria | linear_reg | 150.77 | 83.91 | 0.074 |
| Algeria | rand_forest | 159.41 | 86.34 | -0.035 |
| Denmark | linear_reg | 14.89 | 9.13 | -0.003 |
| Denmark | rand_forest | 13.18 | 8.17 | 0.215 |

---

## K7: should Compare get new panels?

**What exists today**

`react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx` has three sub-tabs (`ComparisonSubTab`, line 110): Comparison, Backtest and Stacking. The Comparison sub-tab renders, in this order: WinnerBanner, Model Comparison (Time Series), Summary Statistics, Filters & Options, Metrics & Ranking, Variable Filters, Metrics by Aggregation, Per-Group Error Analysis (nested runs only), Interval Calibration (only when coverage metrics exist), Parallel Coordinates, Prediction profiler, Quick Compare, Model Analysis and Residual stage (nested runs only). K1 and K3 reorder these, and K5 and K6 remove Parallel Coordinates and Residual stage.

Backend capabilities with no Compare surface:

1. `POST /api/backtest/diebold-mariano` (`react-dashboard/backend/api/routes/backtest.py`, lines 1385-1412). No frontend code calls it; the only reference is a status probe in `react-dashboard/frontend/e2e/closure-live.spec.ts` (line 230). See K7a.
2. `GET /api/backtest/drift-analysis/{backtest_id}` (`backtest.py`, lines 968-1113). Its client function `getDriftAnalysis` (`react-dashboard/frontend/src/api/backtest.ts`, line 42) has no component caller. See K7b.
3. The leaderboard's Pareto and desirability scoring and its Group column, which live on a separate tab. See K7c and L2.
4. Per-model routes with no frontend caller at all: `GET /api/results/{job}/qq/{model_id}`, `/importance/{model_id}` and `/traffic_lights/{model_id}` in `results.py`, plus the client functions `compareConformalMethods` and `getConformalCoverageDiagnostics` in `react-dashboard/frontend/src/api/conformal.ts`, which no component calls. These describe one model at a time, so they belong with Model Details rather than Compare. Model Details already draws a Q-Q plot from the outputs in the browser (`'residual_qq'` in `react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx`). The traffic-light route uses fixed thresholds (green above R² 0.8, red at 0.5 or below, per its docstring at `results.py` lines 3017-3020). On the refinery run every test R² is below 0.25, so a side-by-side traffic-light panel would paint every model red and would not tell the models apart.

**Options**

- **A. No new panels until the scheduled fixes land.** Today three Compare surfaces are broken on real runs (K4 grouped aggregation, K8 Create Stack, K9 Backtest), and two panels are being removed. Adding panels now adds surface to a tab whose layout is still changing. The cost is that Compare still cannot say whether the winner is really ahead of the runner-up.
- **B. Add one panel: pairwise significance (K7a), after L2.** It answers the question the tab exists for, it works on every run with two or more workflows, and the library function already exists. It needs a new backend route and careful defaults (see K7a).
- **C. Add B, a drift summary (K7b), and a side-by-side diagnostics panel built on the unused per-model routes.** This reuses backend code that already exists. But the drift summary mostly repeats the Backtest plots, the traffic-light thresholds do not separate models on real test data, and K1 to K6 are trimming this tab.

**Recommendation:** A, then B. Leave the per-model routes for Model Details.

**Your decision:** After the fixes, which new Compare panels do you want: none, significance only, or significance plus a drift summary? Should the unused per-model routes (`qq`, `importance`, `traffic_lights`) and the two unused conformal client functions be kept for later Model Details work or removed?

---

## K7a: pairwise significance (Diebold-Mariano)

**What exists today**

- The route `POST /api/backtest/diebold-mariano` (`backtest.py`, lines 1385-1412) reads `_backtests.get(...)`, which is the in-memory cache only, so after a server restart it answers 404 even for a backtest saved on disk (the other backtest routes go through `_load_backtest`, line 182). It then reads `obj.get("results")`. `_run_backtest_sync` stores `results` as a plain dict, `{"fold_metrics": [...]}` (lines 479-481), so the check `hasattr(results_obj, "diebold_mariano_test")` fails and the route answers 400 for every backtest the dashboard creates. The usable fold data sits under `backtest_results_obj`, and `_get_backtest_results_obj` (line 503) already builds a `BacktestResults` from it.
- A dashboard backtest covers only one workflow. `_run_backtest_sync` takes `next(iter(fitted_workflows))` (line 350) or a single `workflow_config`. A Diebold-Mariano test needs two models in the same backtest, so even with the object fixed there is nothing to compare.
- The route passes no `by=` to `BacktestResults.diebold_mariano_test` (`py_backtest/backtest_results.py`, line 1288), and the stored fold predictions keep only `date`, `actual`, `.pred` and `residual` (`backtest.py`, lines 455-462), with no group column. On nested data the library would refuse with "duplicate predictions per keys; pass by=".
- `py_yardstick.dm_test(e1, e2, h, loss, hln, alternative)` (`py_yardstick/forecast_eval.py`, line 98) works on any two error vectors. It returns NaN when there are fewer than `2 * h` pairs (line 147). Its long-run variance gives every lag equal weight (lines 150-152), while `BacktestResults.diebold_mariano_test` uses Bartlett weights, so the two give different answers when `h > 1`.
- The MCP tool `compare_models_diebold_mariano` (`py_mcp/tools/governance.py`, line 94) pairs residuals by position (`iloc[:n]`) over train and test rows together. A dashboard route should pair test rows by date instead.

Measured on the refinery run: pairing each group's `linear_reg` and `rand_forest` test residuals by date, using `dm_test` with squared loss and the HLN correction:

| Group | Pairs | p at h=1 | p at h=6 | p at h=12 |
|---|---|---|---|---|
| Algeria | 38 | 0.172 | 0.310 | 0.261 |
| Denmark | 39 | 0.319 | 0.041 | 0.388 |

The leaderboard puts one model above the other in each group, but at `h=1` neither gap is significant at 5%. The Denmark verdict also changes with `h`, so `h` cannot stay a hidden default.

**Options**

1. **Fix the backtest route and put the panel in the Backtest sub-tab.** Read the object through `_get_backtest_results_obj`, let `/backtest/run` backtest every fitted workflow of the job, keep the group column in the fold predictions, and pass `by=`. Rolling vintage origins are the setting the test was designed for, and this uses the library method with its HLN and Bartlett handling. But it depends on K9, it only works for data with an as-of column, the refit cost grows with workflows times folds, and most runs would never get a result.
2. **Add a new route on the main run's test-split outputs and put the panel in the Comparison sub-tab.** For example `GET /api/results/{job}/diebold-mariano?model_a=&model_b=&group=&h=&loss=`, pairing test rows on `date` (plus `group`) and calling `py_yardstick.dm_test`. This works for every run with two or more workflows, works per group on nested runs, and needs no extra fitting. The weakness is that it uses one holdout window from one origin. A time-series model that forecasts the whole test window from the end of training has serially correlated errors, so `h` should be the window length, and then `dm_test` needs at least twice that many test rows before it returns a number. The table above shows how much the answer moves with `h`.
3. **Show the result as a leaderboard column instead of a panel:** each row's p-value against the top row of its group, using the route from option 2. There is no extra panel, and the answer sits where the ranking lives. But it runs many tests at once, which invites over-reading of the small p-values that appear by chance, and it couples this work to the L2 layout.

**Recommendation:** Option 2, as a small panel with two model pickers and a group picker. Default to squared loss and the HLN correction, and show `h` as a visible control. Its default should be 1 for models that predict each row from observed predictors, and the test-window length for models that forecast the window from the end of training. How the backend would tell the two kinds apart from stored results is unverified. When the library returns NaN, show "not enough test rows for this h" instead of a blank.

Since the current backtest route can never succeed, either fix it as in option 1 or remove it. Removal has to keep the `closure-live.spec.ts` probe (line 230), which expects a 404 for a missing id, passing or deliberately updated.

**Your decision:** Do you want a significance panel? If so, should it be based on the test split (option 2), on backtests (option 1), or shown as a leaderboard column (option 3)? And should the current `/backtest/diebold-mariano` route be fixed or removed?

---

## K7b: backtest drift analysis

**What exists today**

- `GET /api/backtest/drift-analysis/{backtest_id}` (`backtest.py`, lines 968-1113) returns three things:
  - `vintage_drift`, from `BacktestResults.analyze_vintage_drift(metric="rmse")`. Its `drift_pct` is the change from the first vintage (`py_backtest/backtest_results.py`, lines 394-397 and 425-435). The route sets `significant` to true when `|drift_pct| > 10` (line 1030), and its entries carry no `wflow_id` (lines 1014-1034).
  - `feature_drift`, built from the extra columns of the stored fold predictions.
  - `revision_impact`, summary numbers from `analyze_revision_magnitude`.
- The client `getDriftAnalysis` (`react-dashboard/frontend/src/api/backtest.ts`, line 42) has no component caller.
- `react-dashboard/frontend/src/features/backtest/BacktestTab.tsx` already has "Vintage Drift" and "Revision Impact" plot buttons (lines 32-38). They are served by `GET /api/backtest/visualize/{id}/{plot_type}` (`backtest.py`, lines 1121-1272), which calls the same `analyze_vintage_drift` and `analyze_revision_magnitude`.
- `feature_drift` always comes back empty. The loop skips `date`, `actual`, `.pred`, `residual`, `wflow_id` and `vintage_date` (lines 1050-1058), and `_run_backtest_sync` stores only `date`, `actual`, `.pred` and `residual` (lines 455-462). I found this by reading the code and did not run it: a backtest on as-of data cannot finish until K9 is fixed.
- The library has a monitoring summary the route does not use: `BacktestResults.detect_performance_degradation(metric, threshold_pct=10.0, window=3, maximize=None)` (`py_backtest/backtest_results.py`, line 1520). It compares the recent window with the historical average and returns `has_degradation`, `trend` and `affected_workflows`.

**Options**

1. **Delete the unused client function, and optionally the route.** This removes dead code, and the Backtest plots already show the drift series. You lose the flag and the summary numbers, but those can be read off the plots.
2. **Add a short drift summary above the Backtest plots,** built on `detect_performance_degradation` (trend, whether the recent window degraded, which workflows), together with the average and maximum revision. Drop `feature_drift` from the response. This gives a one-glance answer without clicking through two plot buttons, and it uses a library method instead of the route's own 10% rule. The threshold is still a fixed number, so it has to be shown in the label. It also adds one more request.
3. **Fill `feature_drift` properly:** store each fold's test-predictor means in `_run_backtest_sync` and show a per-feature drift table. This is the only new information the route could add. But it stores more per fold, and predictor drift across vintages is a question about the data, which may fit better beside the Data tab's as-of tools.

**Recommendation:** Option 2, after K9. If you want the Backtest sub-tab kept lean, option 1.

**Your decision:** Keep drift on the Backtest sub-tab as plots only (option 1), add a summary line (option 2), or invest in predictor drift (option 3)? With option 2, what degradation threshold and window should it use? The library defaults are 10% and 3 vintages.

---

## K7c: leaderboard scoring and the Group column inside Compare

**What exists today**

- `react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx` renders the "Model Leaderboard" card (line 541). It has a Group column whenever groups exist (header at line 333, column list from `getLeaderboardColumnKeys` in `react-dashboard/frontend/src/features/leaderboard/leaderboardTypes.ts`), a group filter (line 81), "Pareto front" and "Desirability" toggles (lines 579-607) and CV trend sparklines from `GET /api/results/{job}/leaderboard`.
- Compare ranks the same models three more times: WinnerBanner (`react-dashboard/frontend/src/components/dashboard/WinnerBanner.tsx`), the Summary Statistics table and heatmap (no group label, K2), and Metrics & Ranking. In `ModelComparisonTabNew.tsx`, WinnerBanner and Summary Statistics both read `rankedModels` (line 472), which the Metrics & Ranking constraints filter, and the table also receives `compositeScores` when custom ranking weights are on (lines 489-492). The Summary Statistics table's expanded row holds Relative Performance, CV fold RMSE and MAE, Top Features and Hyperparameters (`react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable.tsx`, lines 216-274).
- L2 is scheduled to move the leaderboard into Compare. Its acceptance checks (`react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11/compare/leaderboard-in-compare.spec.ts` and `react-dashboard/frontend/src/__tests__/acceptance/evo-notes-2026-11/compare/leaderboard-route.test.tsx`) require the "Model Leaderboard" heading with both scoring buttons on Compare, no Leaderboard entry in the sidebar, and a redirect from `/dashboard/leaderboard` to `/dashboard/comparison`. They say nothing about how the leaderboard relates to Summary Statistics.

**Options**

1. **The leaderboard becomes its own collapsible panel beside Summary Statistics.** This is the smallest change, the L2 checks pass as written, and nothing is lost. But Compare then shows two ranking tables, plus WinnerBanner and Metrics & Ranking, and the two tables can disagree: Summary Statistics follows the Metrics & Ranking constraints and optional weights, while the leaderboard follows one primary metric plus Pareto or desirability.
2. **The leaderboard replaces the Summary Statistics table view, and the heatmap view stays.** One ranking table, and its Group column fixes the table half of K2. The expanded-row details must be carried over or dropped, and the Metrics & Ranking weights must either drive the leaderboard order or go.
3. **Summary Statistics absorbs the leaderboard's features** (Group column, scoring toggles, CV trend), and the leaderboard component is retired. One table, with the expanded rows and weighting kept. It is the largest change, and the L2 check that looks for the "Model Leaderboard" heading would need rewriting with your agreement.

**Recommendation:** Option 1 now, as L2 specifies. Revisit option 2 once K2 has added group labels, so that Compare ends with one ranking table.

**Your decision:** Which table is the authoritative ranking on Compare: the leaderboard, Summary Statistics, or both for now? And must WinnerBanner's winner always match the leaderboard's first row?

---

## L1c: desirability bounds are pooled across groups

**What exists today**

- `desirabilityTargets` in `ModelLeaderboard.tsx` (lines 155-181) sets `low` and `high` to each metric's min and max over all `modelStats` rows, which means every (model, group) pair together. The component sends `{ targets }` only (line 222).
- `POST /api/results/{job}/desirability` (`results.py`, lines 2018-2105) applies one `targets` dict to every (model, group) row (lines 2073-2080), so per-group bounds are impossible today.
- In the library, `DesirabilityGoal` fills an unset bound from the run being scored (`py_tune/selection.py`, lines 40-43 and 78-79), as R's desirability2 does. `WorkflowSetResults.desirability` (`py_workflowsets/workflow_set_results.py`, line 416) scores workflows after metrics are averaged across groups (lines 124-138). Neither one scores within a group.

Measured on the refinery run:

| Group | Model | Pooled bounds (current UI default) | Per-group observed bounds |
|---|---|---|---|
| Denmark | rand_forest | 1.00 | 1.00 |
| Denmark | linear_reg | 0.50 | 0.00 |
| Algeria | linear_reg | 0.09 | 1.00 |
| Algeria | rand_forest | 0.00 | 0.00 |

Under pooled bounds, Algeria's better model scores 0.09 only because Denmark's errors are about ten times smaller. Under per-group observed bounds, with two models per group, the score turns into a 1-or-0 flag that repeats the ranking.

**Options**

1. **Per-group observed bounds.** When a request carries no bounds, the backend fills `low` and `high` from the rows of the same group. Each series is judged on its own scale, following the desirability2 convention within each group. But with few models per group the scores collapse to 1 and 0, as measured above, and add nothing over the rank.
2. **Per-group tolerance bounds.** In each group the best value scores 1, and a model scores 0 once it is more than X% worse than that group's best (for R², more than X points lower). One tolerance per metric applies to every group. This is scale-free, a close runner-up keeps a high score, and one control serves any number of groups. It is a new meaning that the library does not have, someone must choose the default tolerance, and the route must accept a tolerance field or per-group targets.
3. **Keep pooled bounds, but on nested runs compute desirability only when one group is selected,** and hide the column under "All groups". The frontend computes targets from the selected group's rows, so no backend change is needed. It still uses min and max, so two models still score 1 and 0, and the "All groups" view loses the column.

**Recommendation:** Option 2, computed on the server. The request names a tolerance per metric, and the route derives each group's `low` and `high` from that group's rows. On a single-series run this reduces to "best scores 1, X% worse scores 0". Keep the observed min and max as an explicit choice for anyone who wants desirability2 behaviour.

**Your decision:** On nested runs, should bounds come from each group's observed range (option 1), from a tolerance against each group's best model (option 2, and if so, what default tolerance per metric), or from the selected group only (option 3)?

---

## L1d: bounds equal the observed min and max, and the UI has no controls

**What exists today**

- The default `low` and `high` are the observed min and max (`ModelLeaderboard.tsx`, lines 171-178), so on each metric the worst row sits exactly at the 0 end. The backend applies zero tolerance: any per-metric score of 0 makes the overall score 0 (`results.py`, lines 2083-2088). So a model that is worst on even one metric scores 0 overall (Algeria `rand_forest` above).
- The UI offers only an on/off toggle (`ModelLeaderboard.tsx`, lines 596-607).
- The backend already accepts `weights` (`DesirabilityRequest`, `results.py` line 2015) and a per-metric `exponent` (`DesirabilityTargetSpec`, line 2008), but the frontend never sends them.
- Each response row carries the per-metric parts (`d_rmse`, `d_mae`, `d_r_squared`), but `applyScoring` (`react-dashboard/frontend/src/features/leaderboard/leaderboardTypes.ts`, lines 232-272) keeps only the composite, and the table shows one "Desirability" column (`ModelLeaderboard.tsx`, lines 349-370). A user cannot see which metric produced a 0.

**Options**

1. **A small settings popover for the Desirability toggle:** per metric, low and high (prefilled from the defaults, or from the L1c choice), a weight and an exponent, plus the per-metric parts shown on hover or as extra columns. This uses what the route already accepts, explains every 0, and lets a user enter business targets ("RMSE under 10 is fine"). It is more UI, and absolute bounds per group get heavy on runs with many groups unless L1c option 2 is chosen.
2. **Pad the defaults:** widen the observed range by a fixed margin so the worst model does not score exactly 0. No UI is needed. But the margin is arbitrary, the score stays unexplained, and it departs from the desirability2 convention that `py_tune` follows.
3. **Keep the defaults and only show the per-metric parts,** so a 0 is explained ("worst on MAE"). This is the smallest change and does not hide anything. But the "worst on anything scores 0" behaviour stays, and there are still no weights.

**Recommendation:** Option 1, with the per-metric parts from option 3 included. Do not pad the bounds silently.

**Your decision:** Do you want user-set bounds, weights and exponents (option 1), or only an explanation of the current scores (option 3)? Should the zero-tolerance rule (any metric at 0 makes the overall score 0) stay as it is, as the library has it?

---

## L1e: the Pareto badge ignores the group filter

**What exists today**

- `paretoFrontCount` (`ModelLeaderboard.tsx`, lines 298-301) counts rank-0 rows in the full server response, so it ignores the group filter and the search box. The table itself shows the filtered `rows` (lines 267-296), and the header already shows "{rows.length} models" (line 543). With the toggle on, that header count equals the number of front rows shown.
- After the scheduled per-group ranks in L1, every group will have at least one front row. With "All groups" selected the badge will then count front rows across all groups, and with one group selected it will still show that all-groups count.

**Options**

1. **Count the front rows the table shows.** The badge always matches what is on screen, and it is a one-line change. But with the toggle on it repeats the "N models" count beside it.
2. **Show "k of n"**: front rows shown out of scored rows in the current view. This tells the user how many dominated models the toggle hid. It puts slightly more text in a button.
3. **Remove the badge.** The "N models" count already reflects the filtered table. You lose the number of hidden models.

**Recommendation:** Option 2, computed on the filtered view.

**Your decision:** Which count should the Pareto button show: front rows shown (option 1), "k of n" (option 2), or nothing (option 3)?
