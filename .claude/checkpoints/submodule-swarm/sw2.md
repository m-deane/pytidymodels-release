# SW2 ledger: py_backtest

Workstream: SW2. Branch: `submodule-swarm/sw2-backtest`. Base: `origin/main` at `3ae628157`.
Ownership: `py_backtest/**` except `stored_sensitivity.py` and the sensitivity methods of `backtest_results.py`; `tests/test_backtest/**` except sensitivity tests; this ledger; `docs/reviews/2026-12-submodule-swarm/sw2-textbook-impact.md`.

Numbers are a working heuristic, not calibrated probabilities. The word after each number is how sure the writer is (low / medium / high).

Package on disk before any edit: 11 Python files, 7,298 lines (`wc -l`). 37 `test_*.py` files under `tests/test_backtest/`. Sensitivity code was not edited and was not treated as a candidate.

## Status

Phase 0 written before `py_backtest` source was opened. Phase 1 and Phase 2 are in this file. No library fix is in the same commit as this ledger.

Phase 3 (implementation) has not started. Phase 4 (falsifiers) has not been run. The calibration section below is a placeholder until those checks have been run.

Hard limits:

- Do not edit `stored_sensitivity.py` or `BacktestResults.sensitivity` / `BacktestResultsGrouped.sensitivity`.
- Hunks in `backtest_results.py` stay away from `importance_over_vintages` (lines 316-417) and `sensitivity` (lines 417-476).
- Merge `origin/main` before pushing if that file changes.
- No deletions or renames. `VintageCV.group_by` stays the stored attribute.
- Existing numeric rows of a backtest stay the same. A golden test lands before the other edits.
- CI is billing-blocked. Validate locally.

## Phase 0 priors

Written before opening `py_backtest` source. A "this is fine" prior stays at or below 0.75. A new hypothesis starts at or below 0.25.

| # | Prior | Credence | Confidence |
|---|---|---|---|
| P1 | The `apply_theme` imports from `py_story` can point at `py_visualize.themes` with no behaviour change | 0.60 | medium |
| P2 | `BacktestResults` and the grouped variant have API gaps (a method exists on one but not the other, with no stated reason) | 0.50 | medium |
| P3 | Vintage validation is implemented three times with subtly different rules | 0.50 | medium |
| P4 | `date_column` / `group_col` renames left stale names in docstrings or error messages | 0.55 | medium |
| P5 | Edge cases (single fold, empty horizon, group with one vintage) lack tests | 0.60 | medium |
| P6 | An MCP client can run a vintage point-in-time backtest through the one `py_backtest` import | 0.25 | low |
| P7 | A backtest result can be handed to `py_optimize` roll-forward without a new adapter | 0.20 | low |

## Prior updates

Evidence grades: Strong = ran it. Moderate = direct reading of code. Weak = names, size, someone else's report. Strong may move a credence by more than 0.3. Moderate by 0.3 at most. Weak by 0.1 at most.

| # | Claim | From | To | Deciding evidence | Against it, or the search that found none |
|---|---|---|---|---|---|
| P1 | theme re-export is behaviour-neutral | 0.60 | **0.90** medium | **Strong.** `from py_visualize.themes import apply_theme` and `from py_story.visualizations.themes import apply_theme` are the same object (`P1_SAME_OBJECT True`, module `py_visualize.themes`). Layout JSON of one corporate figure was equal (`LAYOUT_EQ True`). Probe: `/tmp/sw2-probe.txt`, `/tmp/sw2-probe2.txt`. | Read `py_story/visualizations/themes.py`: it only re-exports. No wrapper, no different default. |
| P2 | unstated method gaps between the two result objects | 0.50 | **0.30** low | **Moderate.** `dir` via the class bodies: grouped has no `best_value`, `compute_horizon_metrics`, `detect_performance_degradation`. `get_group_results` says it returns a `BacktestResults` "for detailed analysis of a single group using all BacktestResults methods." Neither class defines `summary` or `to_frame`. Both define `tidy` and `glance`. | The "no stated reason" half is false for the analysis methods. The `summary` / `to_frame` half is false on both sides. |
| P3 | three vintage validators with different rules | 0.50 | **0.20** low | **Strong.** `VintageCV.__init__` calls `validate_vintage_data` once. `vintage_split` filters `as_of <= vintage_date`; it does not re-check chronology. `validate_vintage_data` rejects `as_of < date` (probe `BACKTEST_EARLY_ASOF rejected`) and rejects a same-calendar-day earlier timestamp (`BACKTEST_INTRADAY rejected`). `py_signals.utils.validation._validate_vintage_integrity` rejects vintage **after** observation at day grain (`SIGNALS_VINTAGE_AFTER_OBS VintageIntegrityError`) and accepts vintage before observation (`SIGNALS_VINTAGE_BEFORE_OBS True`). | Searched `py_backtest` for a second chronology comparison. The only `as_of < date` check is in `validate_vintage_data`. The signals function is a different question (publication must not be later than the decision date). |
| P4 | stale names after the rename | 0.55 | **0.80** medium | **Strong.** `VintageCV(..., group_col="g")` has `date_column` and `group_by`, and `hasattr(cv, "group_col")` is False. `group_col="nope"` raises `group_by column(s) ['nope'] not found in data.` `validate_known_in_advance` labels a reserved group column `"group_by column"` (`vintage_split.py` line 102). Tests lock that string: `tests/test_backtest/test_vintage_cv.py` line 481, `test_canonical_arg_names.py` line 244. | Canonical kwargs work. `date_column` is already a property over `date_col`. Most docstrings in `vintage_cv.py` name `group_col`. The leftover is the attribute, two error strings, and the grouped `collect_metrics` docstring, which says the column is `group` while the frame uses `self.group_col`. |
| P5 | single fold, empty horizon, one vintage in a group lack tests | 0.60 | **0.40** medium | **Strong** on the three named cases, mixed. `slice_limit=1` built 1 split (`ONE_FOLD 1`). `tests/test_backtest/test_backtest_validation.py` uses `slice_limit=1`. Empty predictions warn (`test_horizon_plots.py` `test_compute_horizon_metrics_empty_workflow`). A horizon with one prediction returns 0 rows and 0 warnings (`HORIZON_N1_ROWS 0`, `HORIZON_N1_WARNS []`). | Single fold and the fully empty prediction frame are not untested. The quiet drop of a one-row horizon is the part that holds. |
| P6 | MCP can run a strict point-in-time vintage backtest | 0.25 | **0.10** low | **Moderate.** `py_mcp/tools/governance.py` `run_vintage_backtest` imports `VintageCV` and passes `future_predictors="first_release"`. Its docstring says that fill is how fold RMSE stays numeric after the library default became `"unavailable"`, and the library docstring says first_release is not point-in-time. One import, and it opts out of the strict default. | The tool does run a vintage backtest. That is reachability of `VintageCV`, not of the strict default. File is not in this workstream. |
| P7 | a backtest result feeds roll-forward with no adapter | 0.20 | **0.05** low | **Moderate.** `make_roll_forward_score_fn(fit, new_data, outcome_col=None, reduce="sum", decision_names=None, history=None)` scores a stored `predict`. It does not take `BacktestResults`. | Searched `py_optimize/roll_forward.py` for `BacktestResults`. No match. |
| P8 | `select_vintage(..., vintage_selection="exact", group_col=)` warns when one group is missing a date another group still has | 0.25 | **0.90** medium | Born in Phase 1 from reading the exact branch (no `group_cols` in the shortfall check). **Strong.** Frame with groups a and b, one as-of, b missing January: 11 rows, a=6, b=5, `EXACT_CLEAN_WARN []`. The latest branch warns on `(group, date)` keys. | The returned rows are the right 11. The miss is the warning, not a dropped group that should have been kept. |
| P9 | `validate_vintage_data` accepts a missing as-of timestamp | 0.25 | **0.85** medium | Born from reading the validator (dtype check, then `as_of < date`, no `isna`). **Strong.** One `NaT` as-of: `BACKTEST_NAT accepted`. `NaT < timestamp` is False in pandas, so the chronology check does not see it. Signals rejects a missing vintage. | A `NaT` row is excluded later by `as_of <= vintage_date` (also False), so it does not become training data. It is still accepted as a valid vintage frame. |

P2, P3, P5, P6 and P7 moved down. P1 and P4 moved up. P8 and P9 were not in the starting set. The pass did not only confirm the brief.

## Surviving change set ranked by fitness

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

Scores are 0 to 5. Blast starts at 3 for a public name another package imports. These six stayed: Gen 1 dropped the weaker wording of each, Gen 2 merged the pairs that share a root, and elitism kept the best score on each axis even when that candidate sat under the median of the six (median 13.75).

| Rank | Id | Fitness | Arithmetic |
|---|---|---|---|
| 1 | C-horizon | 16.8 | F1=4 -> 4.8; F2=4 -> 4.8; F3=2 -> 2.0; F4=4 -> 3.2; sum 14.8; blast 2 -> -4; gap 0 -> 0; realised 4 -> +6 |
| 2 | C-vintage-guards | 14.4 | F1=4 -> 4.8; F2=4 -> 4.8; F3=2 -> 2.0; F4=1 -> 0.8; sum 12.4; blast 2 -> -4; gap 0 -> 0; realised 4 -> +6 |
| 3 | C-names | 13.8 | F1=3 -> 3.6; F2=3 -> 3.6; F3=3 -> 3.0; F4=2 -> 1.6; sum 11.8; blast 2 -> -4; gap 0 -> 0; realised 4 -> +6 |
| 4 | C-audit | 13.7 | F1=3 -> 3.6; F2=5 -> 6.0; F3=1 -> 1.0; F4=4 -> 3.2; sum 13.8; blast 1 -> -2; gap 1 -> -1; realised 2 -> +3 |
| 5 | C-theme | 11.3 | F1=2 -> 2.4; F2=3 -> 3.6; F3=4 -> 4.0; F4=1 -> 0.8; sum 10.8; blast 2 -> -4; gap 0 -> 0; realised 3 -> +4.5 |
| 6 | C-degrade | 10.2 | F1=4 -> 4.8; F2=3 -> 3.6; F3=1 -> 1.0; F4=1 -> 0.8; sum 10.2; blast 3 -> -6; gap 0 -> 0; realised 4 -> +6 |

What each one will do:

- **C-horizon.** `compute_horizon_metrics(by_vintage=True)` scores each vintage on its own and keeps a group of one prediction (the timeline plot already does this, privately, and allows `n >= 1`). The default path still requires 2 predictions per horizon, so existing rows do not change. If predictions exist and every horizon was skipped, warn. Do not retarget `plot_horizon_error_timeline` in this pass (that function swallows metric exceptions; wiring it through the method would change warning behaviour).
- **C-vintage-guards.** `validate_vintage_data` raises `ValueError` when the as-of column or the observation-date column has a missing timestamp. `select_vintage(..., vintage_selection="exact")` uses the same `(group, date)` shortfall warning as `"latest"` when `group_col` is set. Returned rows stay as they are.
- **C-names.** `VintageCV.group_col` reads and writes `group_by`, the same way `date_column` reads `date_col`. Error text says `group_col` (`VintageCV` missing-column message, `validate_known_in_advance` reserved-column label). `BacktestResultsGrouped.collect_metrics` docstring names the real column. `group_by` remains the stored attribute and the deprecated alias.
- **C-audit.** `audit_point_in_time(split)` returns one row per check (`check`, `ok`, `n`, `n_bad`, `detail`) for a `VintageRSplit`: training publications at or before the vintage date, train and test dates inside their windows, `outcome_col` unset (testing then returns the final revision of the predictors), and unpublished test predictors left blank when `future_predictors="unavailable"`. Export it from `py_backtest`. `py_skills_ai.hooks.pit_leak` stays the event hook; this is the fold check. Do not edit the hook.
- **C-theme.** The 10 lazy imports of `apply_theme` in `backtest_plots.py` come from `py_visualize.themes` through one helper. Still lazy, so `import py_backtest` does not load the theme module until a figure is drawn.
- **C-degrade.** When no workflow has `window + 1` vintages, `detect_performance_degradation` returns `degradation_pct=None` (today it returns `0`, with `has_degradation=False`, `trend="unknown"`, `n_total=0`). A series long enough to compare is unchanged. Probe: `DEGRADE_ONE` and `DEGRADE_TWO`.

Process gate, not a fitness candidate: a golden-output test on a fixed frame (training values with `revision_std=0`, a two-point horizon RMSE, a six-vintage degradation of 150%) is committed and green before these edits.

## Culled candidates

| Id | Why it stopped |
|---|---|
| C-unify-signals | F3 temptation. The signals check is `vintage <= observation` at day grain. The backtest check is `as_of >= observation` at timestamp grain. Merging them would reject real vintages. Deliberate omission. Tabulate both in the textbook note. |
| C-rename-group-by-attr | `self.group_by` is what `VintageSplit` and the tests read (`test_canonical_arg_names.py` asserts `cv.group_by`). A property is the shim. Renaming the attribute is a break. Deliberate omission. |
| C-summary-to-frame | Neither result class has `summary` or `to_frame`. Both have `tidy` and `glance`. Adding a third name would be a synonym. |
| C-grouped-clones | `get_group_results` is documented as the way to reach `BacktestResults` methods, and `test_grouped_horizon_metrics.py` already uses it. Cloning `best_value` and the horizon method onto the grouped class defines new aggregations this pass does not need. |
| C-roll-forward-adapter | `make_roll_forward_score_fn` wants a fit and a horizon frame. A backtest result has many fits. Picking one is a policy, and `py_optimize` is not ours. |
| C-mcp-strict | `run_vintage_backtest` forces `first_release`. The file is `py_mcp`. Out of scope. |
| C-plot-calls-method | Would consolidate the timeline plot with `compute_horizon_metrics`. The plot swallows every metric exception. Left for a later pass so plot warnings do not change in the same diff. |
| C-n1-on-the-default-path | `test_backtest_review_fixes.py` describes the default as skipping horizons with fewer than 2 rows, and the golden rows must stay. `by_vintage=True` is where a single prediction is scored. |

Gen 0 had 16 one-line seeds (theme, group_col property, NaT, exact warning, degradation 0, by_vintage, empty-horizon warning, audit, grouped best_value, unify-with-signals, rename attribute, golden lock, summary/to_frame, roll-forward, MCP strict, grouped horizon wrapper). Gen 1 kept the narrower form of each name and horizon idea. Gen 2 merged by_vintage with the empty warning, and NaT with the exact warning. Nothing in a further merge beat C-horizon without raising blast, so Gen 2 stops.

## Deferred candidates

Anything in the culled list that is still worth a later workstream: plot/method consolidation, grouped convenience wrappers, MCP strict default. Not this PR.

## Calibration statement

Phase 4 ran after the edits. Falsifiers:

- P1. `tests/test_backtest/test_sw2_plot_theme.py` fails if `backtest_plots.py` still contains `py_story`, and it calls `plot_accuracy_over_time` with `py_story.visualizations.apply_theme` replaced by a raiser and `py_visualize.themes.apply_theme` replaced by a recorder. It passed. Layout equality was measured before the edit (`LAYOUT_EQ True`).
- P3. After the edits, an as-of one day before the observation is still rejected by `validate_vintage_data` (`BT_EARLY rejected`). A vintage 14 days after the observation still raises `VintageIntegrityError` in signals (`SIG_LATE`). The two checks were not merged.
- P4. `test_sw2_group_col_alias.py` failed first with `AttributeError: 'VintageCV' object has no attribute 'group_col'`, then passed. The chapter 93 sentence that quotes `group_by column(s)` is now stale. Recorded in the textbook note.
- P5. `slice_limit` and the empty-prediction warning were already tested. The new warning covers the one-prediction horizon. `test_sw2_horizon_by_vintage.py` failed first with `DID NOT WARN`, then passed. The golden two-point RMSE stayed 2.0 and the six-vintage degradation stayed 150.0.
- P8. The first probe (a group-date removed from the frame before `select_vintage`) was a bad reading: nothing was dropped, so silence was correct. The corrected frame (b's January lives on an earlier as-of) returned 5 rows and no warning before the change (`DID NOT WARN`), and warns after. Posterior 0.90 stands for that corrected claim.
- P9. `test_missing_as_of_or_observation_date_is_rejected` failed with `DID NOT RAISE`, then passed.

What was run: the probes in `/tmp/sw2-probe.txt` and `/tmp/sw2-probe2.txt`, the example script `/tmp/sw2-examples.txt`, and the new tests red then green. What was read and not executed as a full fit: `py_mcp/tools/governance.py` (the `first_release` opt-out) and `py_optimize/roll_forward.py` (signature only). The dashboard drift route was read. It already treats `n_total == 0` as a missing percentage, so `None` does not change that JSON. I did not boot the dashboard.

Least sure: the exact-mode warning. It counts `(group, date)` keys that are in the frame you passed, the same way `latest` does. A group-month that was never in the file still produces no warning. That matches `latest`. A reader who wanted a warning about an unbalanced panel, rather than about a key the selector dropped, will not get one. I almost shipped the unbalanced-panel reading. The corrected probe is what the test locks.

Priors: P1 and P4 got stronger on direct runs. P2, P3, P5, P6 and P7 got weaker. P8's first formulation was wrong and the corrected one held. The pass did not only confirm the brief.

## Phase 3 record

Ledger commit `7e4bef9da` is before the golden test and before every fix (`git log`). Library diff against `origin/main` is +267 / -59 lines under `py_backtest/` (net +208), under the 600-line stop. `backtest_results.py` hunks start at the horizon method and the degradation return. `sensitivity` and `importance_over_vintages` were not in the diff.
