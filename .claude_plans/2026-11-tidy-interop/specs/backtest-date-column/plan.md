# Plan: BacktestResults honours the VintageCV date column

Spec: `.claude/specs/backtest-date-column/spec.md` (APPROVED 2026-11-08)

## Global Constraints

- Done means AC1-AC3 in `ac/` exit 0 with `python3 -B`, and the gates `tests/test_backtest -m "not slow"` and `tests/test_workflowsets -k backtest` pass.
- `date_col` defaults to `"date"`, so every existing caller and pickled object behaves as before.
- Output frames keep the configured column name. No renames.
- Out of scope, carried from the spec: `vintage_date`, cross-package argument-name unification, revision-helper panel support, dashboard/MCP.
- Edit only `py_backtest/backtest_results.py`, `py_backtest/backtest_results_grouped.py` (only if it reads `"date"`), `py_workflowsets/workflow_set.py` (the two constructor calls at :1718 and :1872), and a new `tests/test_backtest/test_date_column.py`.

## Tasks

### Task 1: Carry the date column into the results objects
Interfaces:
- Consumes: `VintageCV.date_col` (`py_backtest/vintage_cv.py:194`)
- Produces: `BacktestResults(results, errors=None, date_col="date")`; a `__setstate__` default for old pickles; `fit_backtests` and `fit_backtests_grouped` pass `cv.date_col`
Notes:
- `BacktestResults` has no `__setstate__` today. Add one that sets `date_col="date"` when it is missing, following the existing pattern in `BacktestResultsGrouped.__setstate__` (`backtest_results_grouped.py:49`), and give the grouped class the same default.

### Task 2: Replace hardcoded "date" with self.date_col
Interfaces:
- Consumes: Task 1
- Produces: `collect_predictions_by_horizon`, `compute_horizon_metrics`, `diebold_mariano_test`, the join-key method at :628-656, and every other read, sort or join on the observation-date column, all using `self.date_col`
Notes:
- Leave methods with their own explicit `date_col=` argument (:807, :910) alone.
- grep `"date"` in both results files and decide each hit. A literal that names a column in a user-supplied vintage frame is a different thing from the prediction frame's date column.

### Task 3: Tests
Interfaces:
- Consumes: Tasks 1-2
- Produces: `tests/test_backtest/test_date_column.py`, with pytest versions of AC1-AC3, a pickle round-trip of an old-style object without `date_col`, and the grouped results on `date_column='ds'`.

Order: 1, then 2, then 3. One agent; the files are tightly coupled.
