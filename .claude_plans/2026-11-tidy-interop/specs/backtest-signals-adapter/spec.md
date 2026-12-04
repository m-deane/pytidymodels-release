# Spec: Backtest-to-signals adapter and kept workflow fits

Created: 2026-11-09
Status: APPROVED (2026-11-09, user-stated)
Class: Architectural (new public function in py_signals that reads a py_backtest object; new `SignalResult` field)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, next step 11, findings A6-04 and A6-05
Decisions (user-stated 2026-11-09): two separate specs for steps 11 and 12; adapter plus a `keep_fits` flag.

## Problem Statement

Two links in the Gdist chain (fair value, then backtest, then signal, then sensitivity or optimisation) are missing.

1. **No route from backtest to signals (A6-04).** `BacktestResults.collect_predictions()` returns one row per workflow, vintage and observation date (`wflow_id`, `vintage_date`, the date column, `actual`, `.pred`, `residual`). `py_signals` needs a `VintagedForecast`, and its only builder, `vintaged_forecast_from_predictions` (`py_signals/tidymodels.py:84`), takes a dict of per-vintage `(fit_frame, predict_frame, ndarray)`. A user who has run a point-in-time backtest has to rebuild its frames by hand to score the signal. The e2e-05 notebook does exactly that.
2. **Fitted workflows are thrown away (A6-05).** `signals_from_workflow` refits the workflow at every vintage (`fitted = wf.fit(...)` inside the loop) and keeps only the predictions. `SignalResult` holds `panel`, `assessment` and `metrics`, so nothing passes on to `fit.sensitivity()` or `py_optimize.optimize_inputs()`.

## Scope (in)

- New `py_signals.tidymodels.vintaged_forecast_from_backtest(results, *, wflow_id=None, product_type="spread") -> VintagedForecast`:
  - `results` is a `BacktestResults`. The function reads `results.collect_predictions()` and `results.date_col`, and imports nothing from `py_backtest`.
  - Mapping: `vintage_date` becomes `observation_date` and `data_vintage`. The month of the date column (`%Y-%m`) becomes `target_period`, and `.pred` becomes `fundamental_value`.
  - `wflow_id` picks one workflow. It is required when `results` holds more than one: `ValueError` lists the available ids. An unknown id also raises `ValueError`.
  - The result is built with `VintagedForecast.from_long_dataframe(..., validate=True)`, so the existing vintage-integrity checks apply.
  - Exported from `py_signals.tidymodels` alongside `vintaged_forecast_from_predictions`.
- `signals_from_workflow(..., keep_fits: bool = False)`. When `True`, `SignalResult.fits` is a dict `{vintage: fitted workflow}` in vintage order. When `False` (the default), `SignalResult.fits` is `None`. With `fit_at=`, every vintage maps to the one shared fit.
- `SignalResult` gains a `fits` field that defaults to `None`, so code that builds `SignalResult(panel, assessment, metrics)` positionally keeps working.
- Docs: a short section in the py_signals tidymodels-bridge docs and one CHANGELOG entry.

## Scope (out)

- `BacktestResultsGrouped` input (one call per group with `get_group_results(group)` works today).
- Changing `vintaged_forecast_from_predictions` or the e2e-05 notebook. Moving e2e-05 onto the adapter is a follow-up.
- MCP and dashboard exposure of the adapter or `keep_fits`.
- Port to the standalone `py_tidysignals` repo (see Open Questions).
- Argument-name changes. Those are review step 12, `.claude/specs/unify-date-group-args/`.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/backtest-signals-adapter/ac/`. Run it from that directory with `python3 -B <script>`; exit 0 means pass. `_fixture.py` backtests two `linear_reg` workflows over a 48-month panel with `VintageCV`, once with the date column named `date` and once named `ds`.

1. `ac1_adapter_rows.py`: for one workflow, the adapter's frame matches `collect_predictions()` row for row: `observation_date` = `vintage_date`, `target_period` = the date's month, `fundamental_value` = `.pred`, and `data_vintage` = `observation_date`.
2. `ac2_adapter_date_col.py`: the `ds` backtest gives a frame equal to the `date` backtest's, so the adapter reads `results.date_col`.
3. `ac3_adapter_needs_wflow_id.py`: with two workflows and no `wflow_id`, it raises `ValueError` naming both ids. An unknown `wflow_id` raises `ValueError` naming it.
4. `ac4_keep_fits.py`: by default `SignalResult.fits is None`. With `keep_fits=True`, `fits` has one entry per vintage in order, each one predicts, and refits on different vintages give different predictions.

Regression gates:

- `python -m pytest tests/test_signals -m "not slow" -q`
- `python -m pytest tests/test_mcp/test_signals_tool.py -q`

### Falsification log (main 4dd6e1c1, 2026-11-09)

```
ac1_adapter_rows.py           exit=1 :: ImportError: cannot import name 'vintaged_forecast_from_backtest'
ac2_adapter_date_col.py       exit=1 :: ImportError: cannot import name 'vintaged_forecast_from_backtest'
ac3_adapter_needs_wflow_id.py exit=1 :: ImportError: cannot import name 'vintaged_forecast_from_backtest'
ac4_keep_fits.py              exit=1 :: AttributeError: 'SignalResult' object has no attribute 'fits'
```

## Open Questions

1. **Standalone mirror.** `tests/test_signals/test_standalone_sync.py` requires `py_signals` modules to match the standalone `py-tidysignal/py_tidysignals` copy. It is skipped here because that checkout is absent, so this spec cannot check whether the standalone repo has `tidymodels.py`. If it does, the same change is owed there.
2. **`data_vintage` = `vintage_date`.** The backtest's training rows are as-of the vintage date, so this is the latest publication date the model could have seen. A stricter stamp (the latest `as_of` actually used) would need `VintageCV` to record it per fold, which it does not today. The recommendation is to accept `vintage_date`.
3. **Horizons.** Each vintage contributes as many target months as the `VintageCV` assess window (`assess=3` gives M+0 to M+2 relative to the vintage month). Signals that need M+3 need `assess>=4`. The plan is to document this rather than enforce it.

### Re-falsified on main 8d410c4b (2026-11-09, before dispatch)

Canonical runner: `.claude/specs/run_ac.sh backtest-signals-adapter <repo-or-worktree-root>`, which sets `REPO_ROOT` and `PYTHONPATH` and reports each script's real exit code. All scripts exit 1 on `8d410c4b`. AC1 and AC5 of unify-date-group-args now refuse to pass when they scan too few files, after an earlier run from the wrong directory passed vacuously.

### AC amendment (2026-11-09, during implementation)

AC1 compared `got.fundamental_value`, but `VintagedForecast.from_long_dataframe` stores the value column as `value` (`py_signals/core/vintaged_forecast.py:345`), so `to_dataframe()` has no `fundamental_value`. AC1 now compares `got.value` with `.pred`. The criterion is unchanged; only the column name the script reads was wrong. The defect was in the AC script, not the implementation.
