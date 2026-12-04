# Plan: Group-aware signal metrics

Spec: `.claude/specs/group-aware-signal-metrics/spec.md` (APPROVED 2026-11-08)

## Global Constraints

- Done means all five `ac/ac*.py` scripts exit 0, and the regression gates in the spec pass. Run each with `python3 -B`.
- Group semantics follow `py_signals/analysis/trading.py:110-122`. A missing `group` column is one group, `"all"`. Cohorts are keyed on `(group, target_period)`.
- Output column order for both metrics: `group, metric, value, n, horizon`, rows sorted by group, with an opt-in `"(pooled)"` row last. These are the spec's recommended answers to Open Questions 1 and 2. Change them only by amending the spec first.
- Out of scope, carried from the spec: the standalone `py_tidysignals` port, group support in other py_signals functions, `signals_from_workflow`, MCP A6-01/A6-02, and notebook re-execution.
- No new dependencies. py_signals must not import any other `py_*` package beyond what it imports today. `py_mcp` stays the only allowed external importer.
- Tests go under `tests/test_signals/`. The spec's `ac/` scripts stay where they are, as the acceptance oracle.
- Clear `__pycache__` before running tests (root `CLAUDE.md` Essential Commands).

## Tasks

### Task 1: Group-keyed cohort extraction and per-group metrics
Interfaces:
- Consumes: `DivergencePanel.to_dataframe()`; the existing NaN/constant rules in `signal_ic` / `convergence_hit_rate` (`py_signals/tidymodels.py:149-189`)
- Produces: `_entry_exit(panel, horizon)` → per-group `(div, move, n)`; `signal_ic(panel, horizon=1, pooled=False)` and `convergence_hit_rate(panel, horizon=1, pooled=False)` returning the new frame shape
Notes:
- Apply the existing per-row rules (drop NaN rows, the constant-series NaN with n=0, the zero-direction exclusion) inside each group unchanged. A one-group panel must give byte-identical `value` and `n` (AC4).
- The pooled row concatenates the per-group `(div, move)` pairs. It does not re-run deduplication on the raw frame.
- Decided by AC1-AC4.

### Task 2: `group=` on `assess_signal`
Interfaces:
- Consumes: Task 1's group convention
- Produces: `assess_signal(panel, target_period, *, group=None, ...)` (`py_signals/assessment/signal_assessor.py:1261`) and the `DivergencePanel.assess_signal` method (`py_signals/core/divergence_panel.py:974`) with the same argument
Notes:
- With more than one group and `group=None`, raise `ConfigurationError` listing the groups. With `group=`, filter the panel to that group before building `SignalAssessor`, so every downstream path (cohorts, PIT filter, regime check) sees one series.
- An unknown group raises `ConfigurationError`.
- Decided by AC5.

### Task 3: Dashboard callers
Interfaces:
- Consumes: Task 1's output shape
- Produces: `react-dashboard/backend/services/signals_service.py:225` and `react-dashboard/backend/services/asof_signal_service.py:358-383` working on the new shape. The second file imports the private `_entry_exit`, so its call site has to follow Task 1's new return type.
Notes:
- Gate: `cd react-dashboard && python -m pytest tests/test_signals_route.py -q`.

### Task 4: Tests and existing-test updates
Interfaces:
- Consumes: Tasks 1-2
- Produces: a new `tests/test_signals/integration/test_group_aware_metrics.py` covering AC1-AC5, plus a richer AC5 fixture whose last divergence is non-zero (spec Open Question 3). Also updates to `test_textbook_gaps.py`, `analysis/test_trading.py`, and `integration/test_metric_undefined_rows.py`, `test_review_regressions.py`, `test_tidymodels_adapter.py` wherever they assert the old column list.
Notes:
- Each existing-test edit changes only the column assertion, never a value. If a value changes, stop: that means Task 1 broke AC4's invariant.
- Gates: `python -m pytest tests/test_signals -m "not slow" -q` and `python -m pytest tests/test_mcp -k signal -q`.

### Task 5: Docs and port note
Interfaces:
- Consumes: Tasks 1-2
- Produces: docstrings for `signal_ic`, `convergence_hit_rate` and `assess_signal` stating the group semantics and the pooled row; a `CHANGELOG.md` `[Unreleased]` entry naming the output-shape change; a port note listing the changed py_signals modules, for the follow-up `py_tidysignals` sync.

Order: Task 1, then Tasks 2 and 3 in parallel, then Tasks 4 and 5.
