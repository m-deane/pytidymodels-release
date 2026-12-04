# Spec: One name each for the date and group column arguments

Created: 2026-11-09
Status: APPROVED (2026-11-09, user-stated)
Class: Architectural (renames public parameters in three packages; old names stay as deprecated aliases)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, next step 12, finding A6-07
Decisions (user-stated 2026-11-09): canonical names `date_column` and `group_col`; old names become deprecated aliases.

## Problem Statement

The same concept has different argument names in sibling packages. A user moving from `py_rsample` to `py_workflowsets` to `py_backtest` has to remember which spelling each one takes:

| Concept | py_rsample | py_workflowsets | py_backtest |
|---|---|---|---|
| observation-date column | `date_column` (13 functions) | `date_column` (3), `date_col` (2 templates) | `date_column` (5), with `date_col` as the only name in `vintage_cv()`, the revision helpers and `plot_forecast_vs_actual` |
| group/series column | `group_col` (3) | `group_col` (10) | `group_by` (7) |

`vintage_cv()` rejects `date_column` outright (review A2-09), while `VintageCV` already treats `date_col` as deprecated.

**Correction to the review.** A6-07 lists py_optimize's `group=` as part of the drift. It is not: `optimize_inputs`, `optimize_path` and `optimize_desirability` take `group=` as a group **label** (`_resolve_group` looks it up in `fit.group_fits`, `py_optimize/optimize.py:230`), as do `BacktestResultsGrouped.get_group_results(group=)` and `py_signals.assess_signal(group=)`. Renaming it to `group_col`, a name that means a column, would be wrong. It stays.

## Scope (in)

Every public function or method in `py_backtest`, `py_workflowsets` and `py_optimize` that names a column takes the canonical name:

- `group_by` → `group_col`: `VintageCV.__init__`, `vintage_cv`, `select_vintage`, `get_latest_vintage_data`, `final_revision_metrics`, `validate_known_in_advance`, `BacktestResults.analyze_revision_magnitude`, `BacktestResults.detect_revision_outliers`. `group_col` keeps `group_by`'s type (a string or a list of strings).
- `date_col` → `date_column`: `vintage_cv`, `BacktestResults.__init__`, `BacktestResultsGrouped.__init__`, `analyze_revision_magnitude`, `detect_revision_outliers`, `validate_known_in_advance`, `plot_forecast_vs_actual`, `hybrid_ts_workflowset`, `workflowset_from_template`. The functions that already take both names keep their current alias handling.
- Alias rule, the same as `VintageCV`'s existing `date_col` handling: the old name still works and emits one `DeprecationWarning` naming the new parameter, and passing both raises `TypeError`. Results are identical either way.
- Every in-repo caller moves to the new names, so the library never warns at itself. This covers the library packages, `py_mcp`, `react-dashboard/backend` and the Gdist notebook builders (39 call sites flagged by AC5 on `main`). Notebooks whose builder source changes are rebuilt with `python3 notebooks/gdist/build_notebooks.py`.
- Docs that show these calls move to the new names: the textbook chapters (07, 28, 37, 93, canonical and `textbook-site` copies kept byte-identical), the Sphinx API and user-guide pages for backtest and workflowsets, and one CHANGELOG entry.

## Scope (out)

- Renaming attributes: `VintageCV.date_col`, `VintageCV.group_by` and `BacktestResults.date_col` stay, since pickles and downstream readers rely on them.
- py_optimize's `group=` and other label-valued `group=` parameters (see the correction above).
- `py_recipes` steps (`step_lag(group_by=)` and the like), `py_signals` (`date_col`/`pub_col`), `py_rsample` and `py_workflows`. Each is consistent within itself, so renaming would widen the change for little gain.
- Removing the old names. Deprecation only. Removal is a later major-version decision.
- MCP tool and dashboard API field names. Only their internal calls change.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/unify-date-group-args/ac/`. Run it from the repo root with `PYTHONPATH=.claude/specs/unify-date-group-args/ac python3 -B <script>`; exit 0 means pass. `_fixture.py` builds a two-series (`g` = A/B) monthly vintage panel.

1. `ac1_canonical_params.py`: an AST scan of `py_backtest`, `py_workflowsets` and `py_optimize` finds no public function or method that takes `date_col` without `date_column`, or `group_by` without `group_col`.
2. `ac2_backtest_aliases.py`: `VintageCV(group_col=)` gives the same training and testing frames as `group_by=`. `group_by=` warns, and passing both raises `TypeError`. `vintage_cv(date_column=, group_col=)` matches `VintageCV`, and `vintage_cv(date_col=)` warns. `select_vintage` and `get_latest_vintage_data` give equal frames under both names.
3. `ac3_revision_helpers.py`: `analyze_revision_magnitude` and `detect_revision_outliers` give equal frames with `date_column`/`group_col` and `date_col`/`group_by`, and the old names warn.
4. `ac4_templates.py`: `hybrid_ts_workflowset(date_column=)` builds the same workflow ids as `date_col=`, and `date_col=` warns.
5. `ac5_no_internal_old_names.py`: no call to an affected function in the library, `py_mcp`, the dashboard backend or the Gdist notebook builders passes `group_by=` or `date_col=`.

Regression gates:

- `python -m pytest tests/test_backtest tests/test_workflowsets tests/test_optimize -m "not slow" -q`
- `python -m pytest tests/test_mcp -k "backtest or vintage or governance or workflowset" -q`
- `cd react-dashboard && python -m pytest tests -k "backtest or asof or template" -q`
- `python -m pytest tests/test_textbook tests/test_gdist_notebooks -q`

### Falsification log (main 4dd6e1c1, 2026-11-09)

```
ac1_canonical_params.py      exit=1 :: py_workflowsets/templates.py:217 workflowset_from_template(date_col) lacks date_column
ac2_backtest_aliases.py      exit=1 :: TypeError: VintageCV.__init__() got an unexpected keyword argument 'group_col'
ac3_revision_helpers.py      exit=1 :: TypeError: analyze_revision_magnitude() got an unexpected keyword argument 'date_column'
ac4_templates.py             exit=1 :: TypeError: hybrid_ts_workflowset() got an unexpected keyword argument 'date_column'
ac5_no_internal_old_names.py exit=1 :: 39 call sites, first notebooks/gdist/e2e/_build_e2e_04.py:434 VintageCV(... group_by=...)
```

## Open Questions

1. **Test files.** Existing tests that pass `group_by=`/`date_col=` will start emitting `DeprecationWarning`. The plan is to keep them as they are, since they now cover the aliases, and add new-name tests. They would fail only if a test runs with warnings as errors, which none does today (I have not verified this across every `pytest.ini`/`conftest.py`, so treat it as unconfirmed).
2. **Executed notebook outputs.** Rebuilding a Gdist notebook regenerates its source. If its stored outputs printed a `DeprecationWarning`, they will differ and the notebook is re-executed. Otherwise outputs are unchanged.

### Re-falsified on main 8d410c4b (2026-11-09, before dispatch)

Canonical runner: `.claude/specs/run_ac.sh unify-date-group-args <repo-or-worktree-root>`, which sets `REPO_ROOT` and `PYTHONPATH` and reports each script's real exit code. All scripts exit 1 on `8d410c4b`. AC1 and AC5 of unify-date-group-args now refuse to pass when they scan too few files, after an earlier run from the wrong directory passed vacuously.
