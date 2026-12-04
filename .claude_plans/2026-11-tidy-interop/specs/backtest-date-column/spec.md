# Spec: BacktestResults honours the VintageCV date column

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated)
Class: Bounded (py_backtest results class and the place that constructs it; no new public API)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, finding A2-03

## Problem Statement

`VintageCV(date_column=...)` lets a panel use any name for its observation-date column. `WorkflowSet.fit_backtests` stores predictions under that name. `BacktestResults`, however, hardcodes `"date"` in its prediction-level methods:

- `collect_predictions_by_horizon` (`py_backtest/backtest_results.py:455`, reads `preds["date"]` at :500 and sorts on it at :518);
- `compute_horizon_metrics` (:522), which builds on it;
- `diebold_mariano_test` (:1155), which pairs on `["vintage_date", "date"]` (:1225) and sorts on `date` (:1244);
- the join keys of the method at :628-656.

With `date_column='ds'`, the first two raise `KeyError: 'date'` and the third raises `ValueError: Predictions are missing columns: ['date']` (checked on `main` @ `f74d7d89`). The Gdist notebooks use `date`, so they never hit this. Any other panel naming convention (`ds`, `obs_date`, `period`) breaks horizon analysis and the DM test.

## Scope (in)

- `BacktestResults` learns the date column at construction: `BacktestResults(results, errors=None, date_col="date")`. The default keeps every existing caller working.
- `WorkflowSet.fit_backtests` (`py_workflowsets/workflow_set.py:1718`) passes the VintageCV's date column (`VintageCV.date_col`, `py_backtest/vintage_cv.py:194`). So does `fit_backtests_grouped` when it builds `BacktestResultsGrouped`, if that class has the same dependency.
- Every `BacktestResults` method that reads, sorts, joins or groups on the observation-date column uses `self.date_col` instead of `"date"`. Output frames keep the configured name, so `collect_predictions_by_horizon` returns a `ds` column.
- Methods that already take an explicit `date_col` argument (the revision helpers at :807 and :910) keep their own argument.
- Pickled `BacktestResults` objects that predate the change load with `date_col="date"`, through a `__setstate__` default.

## Scope (out)

- Renaming `vintage_date`, or any other column.
- Unifying `date_col` and `date_column` naming across packages. That is review next step 12.
- The revision-analysis helpers' panel support (A2-04).
- Dashboard or MCP changes.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/backtest-date-column/ac/`. Run with `python3 -B <script>`; exit 0 means pass. The fixture backtests two identical one-group panels whose only difference is the date column's name (`date` vs `ds`). All three scripts exit 1 on `main` @ `f74d7d89` (checked 2026-11-08).

1. `ac1_predictions_by_horizon.py`: `collect_predictions_by_horizon()` on the `ds` run returns the same rows as the `date` run, with a `ds` column. Frames are compared with the date columns dropped.
2. `ac2_horizon_metrics.py`: `compute_horizon_metrics()` is frame-equal across the two runs.
3. `ac3_diebold_mariano.py`: `diebold_mariano_test(a, b)` gives identical `statistic`, `p_value` and `n_obs` across the two runs.

Regression gates:

- `python -m pytest tests/test_backtest -m "not slow" -q`
- `python -m pytest tests/test_workflowsets -k backtest -q`

### Falsification log (main f74d7d89)

```
ac1_predictions_by_horizon.py  exit=1 :: KeyError: 'date'
ac2_horizon_metrics.py         exit=1 :: KeyError: 'date'
ac3_diebold_mariano.py         exit=1 :: ValueError: Predictions are missing columns: ['date']
```

## Open Questions

1. Should `BacktestResults` instead infer the date column from the prediction frames, for example as the single datetime column other than `vintage_date`? The recommendation is no. Explicit is safer, and `fit_backtests` already knows the name.
