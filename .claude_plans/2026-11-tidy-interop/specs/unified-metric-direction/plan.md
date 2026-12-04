# Plan: One metric-direction source

Spec: `.claude/specs/unified-metric-direction/spec.md` (APPROVED 2026-11-08, amended the same day to add the metric-attribute step)

## Global Constraints

- Done means all four `ac/ac*.py` scripts exit 0 (run with `python3 -B`), and the spec's regression gates pass. The only allowed test edits are those asserting the old wrong direction for the names listed under Behaviour changes in the spec, and each one is named in the PR.
- Resolution order, everywhere: (1) the `register_metric_direction` registry, (2) a `.direction` attribute on the `py_yardstick.metrics` function of that name, (3) `BUILTIN_METRIC_DIRECTIONS`, (4) unknown → `"minimize"` plus a `UserWarning` naming the metric and `register_metric_direction`.
- An explicit `maximize=` argument on any public method beats inference.
- `get_metric_direction` keeps its contract: registry only, `None` when absent.
- Unknown-name warnings: warn on every call, as the spec states. Open Question 2 (warn once per process) stays open. Do not add de-duplication without a spec amendment.
- Layering: py_backtest, py_tune and py_workflowsets import from `py_yardstick.directions` only. No new cross-imports among the three.
- Out of scope, carried from the spec: other ranking packages (py_stacks, py_visualize, py_optimize, py_story, the dashboard), new metrics, `_weighted_rank` changes beyond delegation, and a deprecation period.
- Clear `__pycache__` before running tests.

## Tasks

### Task 1: Shared direction table and resolver
Interfaces:
- Consumes: `_MINIMIZE_METRICS` (`py_workflowsets/ranking.py:12`), `_MINIMIZE_METRICS` / `_MAXIMIZE_METRICS` (`py_tune/racing.py:19,40`), and the aliases in `py_tune/tune.py:54`
- Produces: `py_yardstick.directions.BUILTIN_METRIC_DIRECTIONS` and `resolve_metric_direction`, both exported from `py_yardstick/__init__.py` next to `register_metric_direction` (line 119)
Notes:
- Build the table as the union of the existing lists, with `aic`, `bic`, `deviance`, `pinball`, `quantile_loss` and `rmsle` set to `"minimize"`. Before setting them, run spec Open Question 1's grep, `grep -rnE "aic|bic|deviance|pinball|quantile_loss|rmsle" tests/test_workflowsets`, and record the result in the PR.
- Decided by AC1.

### Task 2: py_tune and py_workflowsets delegate
Interfaces:
- Consumes: Task 1
- Produces: `py_workflowsets/ranking.py` `_is_lower_better` and `py_tune` `_is_maximize_metric` / `_resolve_maximize` call `resolve_metric_direction`. The private tables are deleted.
Notes:
- `py_tune/tune.py` `_resolve_maximize` keeps its `_INFER` sentinel and its explicit-`maximize` handling. Only the inference branch delegates.
- Decided by AC4.
- Gate: `python -m pytest tests/test_workflowsets tests/test_tune -m "not slow" -q`. Time it, and if it is slow record a `-k rank` subset (spec Open Question 3).

### Task 3: py_backtest honours direction
Interfaces:
- Consumes: Task 1
- Produces:
  - `BacktestResultsGrouped` (`py_backtest/backtest_results_grouped.py`): `rank_results`, `compare_groups`, `identify_problem_groups` and `analyze_group_stability` gain `maximize: Optional[bool] = None`. Today they sort at :189, :201, :276, use `idxmin`/`idxmax` at :253-254, use `rankdata` and `.min()` in `identify_problem_groups`, and rank at `analyze_group_stability`.
  - `BacktestResults` (`py_backtest/backtest_results.py`): `rank_results(maximize: Optional[bool] = None)`, `extract_best_workflow(maximize=None)`, and `detect_performance_degradation` interpreting the sign of degradation and trend by direction (`_degradation_pct` at :24 and the slope test).
Notes:
- `gap_from_best` and `gap_from_best_pct` measure distance from the best group in the worse direction, so they stay ≥ 0 for both directions.
- Decided by AC2 and AC3.
- Gate: `python -m pytest tests/test_backtest tests/test_yardstick -m "not slow" -q`.

### Task 4: Tests, changelog
Interfaces:
- Consumes: Tasks 1-3
- Produces: `tests/test_yardstick/test_metric_directions_resolve.py` (AC1 + AC4 as pytest) and `tests/test_backtest/test_metric_direction.py` (AC2 + AC3 as pytest); a `CHANGELOG.md` `[Unreleased]` entry listing both behaviour changes from the spec verbatim; a follow-up note naming the out-of-scope ranking packages for audit.

Order: Task 1, then Tasks 2 and 3 in parallel (they touch disjoint files), then Task 4.
