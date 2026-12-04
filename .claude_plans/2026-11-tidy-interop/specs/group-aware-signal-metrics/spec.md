# Spec: Group-aware signal metrics

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated)
Class: Architectural (adds a group contract to py_signals; the module must stay identical to the standalone py_tidysignals copy)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, finding A1-01 / A6-03

## Problem Statement

`signal_ic` and `convergence_hit_rate` (`py_signals/tidymodels.py:149-189`) score whether forwards converge toward fair value. Both call `_entry_exit` (`py_signals/tidymodels.py:127-146`), which deduplicates rows on `target_period` alone. When a panel stacks several series (for example `GOE_NW` and `GOE_MED`), every group shares the same target months. So one group's cohorts silently replace the other's, and the result describes neither.

Reproduced at HEAD `e817f75a` with the fixture in `ac/_fixture.py`. Group A alone gives IC 1.0 (n 12), group B alone gives -1.0 (n 12), and the stacked panel gives -0.66 with n 12 and no warning. `assess_signal` filters on `target_period` only (`py_signals/assessment/signal_assessor.py:1341,1420`), so it mixes groups in the same way.

The convention for groups already exists in the package. `py_signals/analysis/trading.py:110-122` treats a missing `group` column as one group named `"all"` and iterates over `["group", "target_period"]`. The metrics do not follow it.

This affects anyone scoring an alpha signal on a multi-series panel: the Gdist notebooks, the React dashboard signal services and the MCP signal tool.

## Scope (in)

- `_entry_exit` keys cohorts on `(group, target_period)`. A panel with no `group` column is treated as a single group `"all"`, as in `trading.py`.
- `signal_ic(panel, horizon=1, pooled=False)` and `convergence_hit_rate(panel, horizon=1, pooled=False)` return one row per group. Columns, in order: `group, metric, value, n, horizon`. Rows are sorted by group.
- `pooled=True` appends one row with `group == "(pooled)"`. It is computed over every `(group, target_period)` cohort, so its `n` is the sum of the per-group `n`.
- `assess_signal(panel, target_period, *, group=None, ...)`, and the matching `DivergencePanel.assess_signal` method at `py_signals/core/divergence_panel.py:974`, gain `group=`. With more than one group and `group=None`, they raise `ConfigurationError` and the message names the available groups. With `group="A"`, the result equals assessing the A-only panel.
- Callers in this repo are updated to the new output shape:
  - `react-dashboard/backend/services/signals_service.py:225`
  - `react-dashboard/backend/services/asof_signal_service.py:358-383`, which also imports the private `_entry_exit`
- Docstrings for the three functions state the group semantics and the `"(pooled)"` row.
- A change note records which py_signals modules changed, so they can be ported to the standalone `py_tidysignals` repo.

## Scope (out)

- Porting the change to the standalone `py_tidysignals` repo. That repo is not in this session, and `tests/test_signals/test_standalone_sync.py` skips without it. The port is a required follow-up before the next release, tracked separately.
- Adding a group dimension to other py_signals analysis functions: the five functions that rely on caller truncation, cohorts, the visualizations.
- Making `signals_from_workflow` accept or return multi-group panels (A6-04, A6-05).
- The MCP `run_signal_workflow` bugs A6-01 and A6-02.
- Re-executing the Gdist notebooks. The notebooks pass one panel at a time, so their numbers do not change.
- Any change to the default for single-group panels other than the added `group` column.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/group-aware-signal-metrics/ac/`. Run with `python3 -B <script>`; exit 0 means pass. All five exit 1 at HEAD `e817f75a` (checked 2026-11-08; output in the falsification log below).

1. `ac1_signal_ic_per_group.py`: on the stacked A+B panel, `signal_ic` returns rows `A` and `B` with `group` as the leading column. Each row has n 12, and its value equals the single-group call.
2. `ac2_hit_rate_per_group.py`: the same contract for `convergence_hit_rate`.
3. `ac3_pooled_row.py`: `pooled=True` appends exactly one `"(pooled)"` row with n 24, the sum of the per-group n. Without `pooled=True`, no pooled row appears.
4. `ac4_no_group_column.py`: a panel without a `group` column returns one row with `group == "all"` and columns `group, metric, value, n, horizon`. Value and n are unchanged from HEAD: 1.0 and 12 for both metrics on this fixture.
5. `ac5_assess_signal_group.py`: `assess_signal` on the stacked panel without `group=` raises `ConfigurationError` mentioning `group`. With `group="A"`, the fields `current_divergence`, `direction`, `strength`, `convergence_probability` and `expected_return` equal the A-only result.

Regression gates. These pass today and must still pass; they are not acceptance criteria:

- `python -m pytest tests/test_signals -m "not slow" -q`
- `cd react-dashboard && python -m pytest tests/test_signals_route.py -q`
- `python -m pytest tests/test_mcp -k signal -q`

### Falsification log (HEAD e817f75a)

```
ac1_signal_ic_per_group.py exit=1 :: AssertionError: leading column must be 'group', got ['metric', 'value', 'n', 'horizon']
ac2_hit_rate_per_group.py  exit=1 :: AssertionError: leading column must be 'group', got ['metric', 'value', 'n', 'horizon']
ac3_pooled_row.py          exit=1 :: TypeError: signal_ic() got an unexpected keyword argument 'pooled'
ac4_no_group_column.py     exit=1 :: AssertionError: ('signal_ic', ['metric', 'value', 'n', 'horizon'])
ac5_assess_signal_group.py exit=1 :: AssertionError: multi-group panel without group= must raise ConfigurationError
```

## Open Questions

1. **Breaking output shape.** Adding a leading `group` column changes the frame every caller receives. The callers found by grep are the two dashboard services and five test files under `tests/test_signals/` (`test_textbook_gaps.py`, `analysis/test_trading.py`, and `integration/test_metric_undefined_rows.py`, `test_review_regressions.py`, `test_tidymodels_adapter.py`). A caller outside this repo that indexes `iloc[0]` still works on single-group panels, but one that compares column lists breaks. Accept the new shape, or keep the old shape when there is one group and add `group` only when there are several? The recommendation is to accept it, because a column that appears only sometimes is harder to consume.
2. **Pooled label.** `"(pooled)"` could collide with a real group named that. An alternative is `group = NaN` on the pooled row.
3. **AC5's discriminating power.** In this fixture the latest observation for `2024-12` has divergence 0, so the field comparison is weak and the raise branch carries the check. A richer fixture can be added during implementation.
