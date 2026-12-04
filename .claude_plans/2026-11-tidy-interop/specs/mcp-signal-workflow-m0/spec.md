# Spec: MCP run_signal_workflow predicts M+0 and honours its column arguments

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated: "when done launch a workflow…"; open questions take their recommended answers)
Class: Bounded (one MCP tool and its tests; no py_signals change)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, findings A6-02 and A6-01

## Problem Statement

The MCP tool `run_signal_workflow` (`py_mcp/tools/signals.py`) wraps `py_signals.tidymodels.signals_from_workflow` with a point-in-time split. Its `frames_for` closure (`py_mcp/tools/signals.py:185-195`) uses this rule:

- fit frame: rows with `date_col <= vintage`, among rows published by the vintage;
- predict frame: the next `n_ahead` rows with `date_col > vintage`.

So the vintage month itself, the settlement month M+0, is never predicted, and the cohorts that `signal_ic` and `convergence_hit_rate` need never complete. On the tool's own test fixture (`tests/test_mcp/test_signals_tool.py::env`), both headline metrics come back `None` with `n` 0. The existing test asserts only the metric names, so this went unnoticed (A6-02).

Separately, the tool takes `date_col` and `pub_col` arguments and checks that those columns exist, but it never passes them to `signals_from_workflow`. A dataset with renamed columns therefore fails with `KeyError: 'publication_date'` (A6-01, `py_mcp/tools/signals.py:198`).

Anyone using the MCP server to score a fair-value signal gets either empty metrics or an error.

## Scope (in)

- Change the split rule in `frames_for` (user-stated 2026-11-08: "predict the vintage month"):
  - fit frame: published rows (`pub_col <= vintage`) whose `date_col` month is strictly before the vintage's month;
  - predict frame: published rows whose `date_col` month is the vintage's month or later, the first `n_ahead + 1` of them, so M+0 through M+`n_ahead` are predicted.
- Pass `date_col` and `pub_col` through to `signals_from_workflow`, which already accepts both keywords (`py_signals/tidymodels.py:268-269`).
- Update the tool's docstring and the module docstring (`py_mcp/tools/signals.py:8` describes the old rule) to describe the new split.
- Tighten `tests/test_mcp/test_signals_tool.py` so it asserts defined metric values, not just metric names.

## Scope (out)

- Any change to `py_signals` (`signals_from_workflow`, the metrics, `assess_signal`). If the work turns out to need one, stop and amend this spec.
- Group-aware MCP output. Spec `group-aware-signal-metrics` (PR #484) changes the metric frames. This spec must pass both before and after #484 merges.
- The React dashboard signal services, which have their own split.
- New tool arguments such as an `include_m0` flag. That option was considered and declined.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/mcp-signal-workflow-m0/ac/`. Run with `python3 -B <script>`; exit 0 means pass. All three exit 1 on `origin/main` @ `b7ec3ea2` (checked 2026-11-08; output in the falsification log below).

1. `ac1_metrics_defined.py`: on the tool's own fixture, every returned metric (`signal_ic`, `convergence_hit_rate`) has a non-null value and `n > 0`.
2. `ac2_custom_columns.py`: with the date and publication columns renamed to `obs_month` and `released_on`, and `date_col` / `pub_col` passed, the tool returns the same metrics and `n_panel_rows` as with the default names.
3. `ac3_point_in_time.py`: for each of the 12 vintages, captured by spying on `signals_from_workflow`:
   - every fit-frame row's month is before the vintage month;
   - every fit and predict row is published by the vintage;
   - the predict frame's first row is in the vintage month.

Regression gates. These pass today and must still pass; they are not acceptance criteria:

- `python -m pytest tests/test_mcp -k signal -q`
- `python -m pytest tests/test_signals -m "not slow" -q`

### Falsification log (origin/main b7ec3ea2)

```
ac1_metrics_defined.py  exit=1 :: AssertionError: {'metric': 'signal_ic', 'value': None, 'n': 0, 'horizon': 1}
ac2_custom_columns.py   exit=1 :: MCPToolError: Signal scoring rejected the request. KeyError: 'publication_date'
ac3_point_in_time.py    exit=1 :: AssertionError: (Timestamp('2022-01-01'), Timestamp('2022-01-01'))   # fit frame includes the vintage month
```

## Open Questions

1. **Daily data.** The rule compares months. On daily data, rows from early in the vintage month move from the fit frame to the predict frame, so the model is fitted on slightly less history. That's the price of a forecast M+0, and it matches the e2e-05 notebook's split, but it should be stated in the docstring.
2. **`n_ahead` meaning.** `n_ahead` now counts horizons beyond M+0, so the predict frame has `n_ahead + 1` rows. An alternative is to keep `n_ahead` as the total row count. The recommendation is `n_ahead + 1` rows, so `n_ahead=3` still reaches M+3.
