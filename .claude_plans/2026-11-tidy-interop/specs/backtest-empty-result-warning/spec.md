# Spec: backtest-empty-result-warning

Created: 2026-11-08
Status: APPROVED (2026-11-08)
Class: Architectural (new public behaviour on `VintageCV.future_predictors`; ratcheted from Bounded on 2026-11-08)

## Problem Statement

On vintage data where test-date predictors are published after the forecast date,
the default `VintageCV(future_predictors="unavailable")` blanks every test predictor.
`WorkflowSet.fit_backtests()` and `fit_backtests_grouped()` then fail every workflow.
They print each error to stdout (`py_workflowsets/workflow_set.py:1692-1694`,
`:1839-1841`) and return a results object with zero metric rows. A caller that does
not read stdout cannot tell this apart from a successful run. `BacktestResults` keeps
the messages in `.errors` (`py_backtest/backtest_results.py:125`);
`BacktestResultsGrouped` drops them.

The only leak-free way to backtest such data today is a hand-written split wrapper.
The GDIST notebooks carry two (`notebooks/gdist/gdistlib.py:270-324`,
`notebooks/gdist/e2e/_build_e2e_04.py:279-326`). Each one calls `inner.testing()`,
which already holds the final-revision test target, and keeps that target out of
the fill only by excluding it by column name. They also depend on undocumented
attributes that `fit_backtests_grouped` reads from the resamples object.

## Scope (in)

1. **Fill modes on `future_predictors`.** `VintageCV`, `VintageSplit` and
   `create_vintage_cv` (`py_backtest/vintage_cv.py:375`) accept these values for
   `future_predictors`:
   - `"unavailable"`: the default, unchanged.
   - `"first_release"`: unchanged, including its FutureWarning.
   - `"persistence"`: new, built-in. Each blanked predictor takes the last non-null
     value of that column in the fold's training frame, per `group_by` group when
     `group_by` is set.
   - A callable: new. It is called as `fill(train_frame, test_keys)`:
     - `train_frame` is exactly what that fold's `training()` returns.
     - `test_keys` holds only the key columns (`group_by` columns plus the date
       column) of the test keys that strict mode would blank.
     - It must return a DataFrame with those key columns and any subset of the
       blanked predictor columns.

   The test target, the as-of column and any revision published after
   `vintage_date` are never passed to the callable.
   Amended 2026-11-08 (verification round 1): `"persistence"` and callable fills
   raise `ValueError` when `outcome_col` is `None`. Without it the library cannot
   tell the target from a predictor, and the fill would overwrite the test target.
2. **Validation of callable output.** The library raises `ValueError` if the
   returned frame:
   - adds or drops keys relative to `test_keys`;
   - contains the outcome column or the as-of column;
   - contains a column that is not in the data.

   Columns the callable leaves out stay NaN. Keys that strict mode does not blank
   (revisions published by `vintage_date`) are never passed to the callable and are
   never overwritten.
3. **Group label.** With `group_by` unset, strict mode blanks a single-series group
   label. Under `"persistence"` that label is filled like any other column. A
   callable may return it.
4. **One aggregated warning per call.** When `fit_backtests()` or
   `fit_backtests_grouped()` produces no successful workflow (or, for the grouped
   call, no successful workflow-group pair), it emits exactly one `UserWarning` via
   `warnings.warn`:
   - The message gives the failure count and quotes the first error.
   - When the resamples have `future_predictors == "unavailable"`, it adds that test
     predictors may have been unpublished at the forecast date. It names
     `future_predictors="persistence"` and the callable form.
   - It fires even with `suppress_warnings=True`, matching the docstring's "fitting
     errors still reported".
   - On partial failure, behaviour is unchanged: per-error `print`, no new warning.
5. **Grouped errors kept.** `BacktestResultsGrouped` gains `errors`, a dict
   `{(wflow_id, group): message}`. It defaults to empty, the constructor argument is
   optional, and older pickles without the attribute read as empty.
6. **Docs.**
   - Docstrings of `VintageCV`, `VintageSplit` and `VintageSplit.testing()` describe
     all four modes, and say that strict mode blanks calendar columns too.
   - The py_backtest row in `CLAUDE.md` lists the new modes.
7. **Notebooks use the library.**
   - `PersistenceFilledCV`, `_PersistenceFilledSplit` (gdistlib.py) and
     `PITInputSplit` / `PITInputCV` (e2e-04) are deleted.
   - gdistlib's `load_or_fit_backtest` and the two direct uses in
     `chapter_sources_asof.py` (lines 478-500 and 683-724) pass
     `future_predictors="persistence"` to `VintageCV`.
   - e2e-04 passes its `pit_inputs` seasonal rule as a callable.
   - e2e-05 imports analysis functions from `py_signals.analysis`.
   - The affected as-of notebooks and all six e2e notebooks are rebuilt and
     re-executed. The final/ notebooks import `load_or_fit_backtest` but call it
     only through the cached pickle, so they are re-executed only if that pickle is
     regenerated.

## Scope (out)

- Changing the default (`"unavailable"` stays strict).
- Changing what strict mode blanks.
- Any change to py_signals, and so none to the standalone py-tidysignal copy.
- Raising instead of warning on total failure.
- The `fit_resamples` and `tune_*` print-on-failure paths (`workflow_set.py:858, 975, 1088`).
- Dashboard or MCP exposure of the new modes.
- A resamples interface contract test (dropped: the wrappers it would protect are deleted).

## Acceptance Criteria

All test paths below are new files, so each command fails on HEAD.

1. `python3 -m pytest tests/test_backtest/test_future_predictor_fill.py::test_callable_receives_only_training_and_keys -q`:
   - the callable's `train_frame` equals `split.training()`;
   - `test_keys.columns` is exactly the key columns;
   - no value in `train_frame` comes from a revision after `vintage_date`.
2. `python3 -m pytest tests/test_backtest/test_future_predictor_fill.py::test_callable_output_is_validated -q`:
   returning an extra key, a missing key, the outcome column or an unknown column
   each raises `ValueError`.
3. `python3 -m pytest tests/test_backtest/test_future_predictor_fill.py::test_published_keys_never_overwritten -q`:
   a key with a revision at or before `vintage_date` keeps its published value under
   both `"persistence"` and a callable that returns a sentinel.
4. `python3 -m pytest tests/test_backtest/test_future_predictor_fill.py::test_persistence_last_non_null_per_group -q`:
   with a NaN on the last training date, the fill uses the previous non-null value,
   per group.
5. `python3 -m pytest tests/test_backtest/test_future_predictor_fill.py::test_persistence_backtest_scores -q`:
   `fit_backtests` and `fit_backtests_grouped` on strictly unpublished data give
   non-empty metrics with `"persistence"`, where `"unavailable"` gives empty ones.
6. `python3 -m pytest tests/test_backtest/test_strict_empty_warning.py -q`
   (tests `test_fit_backtests_warns_once_when_all_fail`,
   `test_fit_backtests_grouped_warns_once_when_all_fail`,
   `test_partial_failure_does_not_warn` and
   `test_suppress_warnings_still_reports_total_failure`):
   - exactly one warning on total failure, containing the count, the first error and
     `future_predictors`;
   - none on partial failure;
   - still raised with `suppress_warnings=True`;
   - grouped `results.errors` has one entry per failed `(wflow_id, group)`.
7. `grep -c "class PersistenceFilledCV\|class PITInputSplit\|class PITInputCV" notebooks/gdist/gdistlib.py notebooks/gdist/e2e/_build_e2e_04.py`
   prints `0` for both files, and
   `GDIST_NB_ONLY=e2e-04,e2e-05 python3 notebooks/gdist/execute_notebooks.py` exits 0.

Regression guard (passes on HEAD, so it is not an acceptance criterion; it must
still pass at the end):
- `python3 -m pytest tests/test_backtest/ tests/test_workflowsets/ tests/test_signals/ -q -m "not slow"`;
- `python3 -m pytest tests/test_gdist_notebooks/ -q` (corpus contract);
- all six e2e notebooks plus every as-of notebook that calls `load_or_fit_backtest`
  or `VintageCV` re-execute with no cell errors.

Falsification run on HEAD 6666db0a:
- AC1–AC6: pytest exits with `ERROR: file or directory not found`, because the test
  files do not exist yet.
- AC7: `grep -c` prints `1` for gdistlib.py and `2` for _build_e2e_04.py.

## Open Questions

(none: resolved by interview 2026-11-08, `.claude/checkpoints/20261108-backtest-empty-warning/interview.md`)
