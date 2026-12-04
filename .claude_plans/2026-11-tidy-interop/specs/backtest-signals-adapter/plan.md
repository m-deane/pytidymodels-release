# Plan: Backtest-to-signals adapter and kept workflow fits

Spec: `.claude/specs/backtest-signals-adapter/spec.md` (APPROVED 2026-11-09)

## Global Constraints

- Done means AC1-AC4 in `ac/` exit 0 (run from `ac/` with `python3 -B`), and the gates `tests/test_signals -m "not slow"` and `tests/test_mcp/test_signals_tool.py` pass.
- `py_signals` must not import `py_backtest`. The adapter duck-types: it calls `results.collect_predictions()` and reads `results.date_col`.
- `SignalResult(panel, assessment, metrics)` built positionally keeps working, because `fits` defaults to `None`.
- `keep_fits=False` is the default, so memory use doesn't change unless a caller asks.
- Out of scope, carried from the spec: grouped results, e2e-05 rewrite, MCP/dashboard, standalone `py_tidysignals` port, argument renames.
- Edit only `py_signals/tidymodels.py`, a new `tests/test_signals/integration/test_backtest_adapter.py`, the py_signals bridge docs page that documents `vintaged_forecast_from_predictions` (find it with grep), and `CHANGELOG.md`.

## Tasks

### Task 1: `vintaged_forecast_from_backtest`
Interfaces:
- Consumes: `BacktestResults.collect_predictions()` (`py_backtest/backtest_results.py:1730`), `BacktestResults.date_col`, `VintagedForecast.from_long_dataframe` (`py_signals/core/vintaged_forecast.py:398`)
- Produces: `vintaged_forecast_from_backtest(results, *, wflow_id=None, product_type="spread") -> VintagedForecast`
Notes:
- Select the workflow first. Raise `ValueError` listing the available ids when several exist and `wflow_id` is None, and naming the id when it is unknown.
- Columns: `observation_date=vintage_date`, `target_period=date.strftime("%Y-%m")`, `fundamental_value=.pred`, `data_vintage=vintage_date`; `validate=True`.

### Task 2: `keep_fits` on `signals_from_workflow`
Interfaces:
- Consumes: the existing per-vintage loop in `signals_from_workflow`
- Produces: `SignalResult.fits: Optional[dict] = None`; `keep_fits: bool = False` keyword
Notes:
- With `fit_at=`, the loop refits per vintage today; check whether it reuses one fit, and map every vintage to the fit actually used.

### Task 3: Tests and docs
Interfaces:
- Consumes: Tasks 1-2
- Produces: pytest versions of AC1-AC4 plus a test that the adapter's output feeds `align()` with a forward curve and settlements without error; docs section; CHANGELOG entry.

Order: 1 and 2 (same file, one agent), then 3.
