# Spec: revision-panels-and-cvf
Status: DRAFT (autopilot, sign-off deferred to merge review)

## Problem Statement
Review findings A2-02 and A2-04 (`.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`).
- A2-02: `BacktestResults.compare_vintage_vs_final` documents passing a `fit_resamples` result but calls `final_results.results.keys()`; `WorkflowSet.fit_resamples` returns a `WorkflowSetResults` whose `.results` is a `list`, so it raised `AttributeError: 'list' object has no attribute 'keys'`.
- A2-04: `analyze_revision_magnitude` and `detect_revision_outliers` group only by the observation date, so a 2-group panel (96 (group, date) keys) collapses to 48 rows.

## Decisions (from evidence)
- A2-02 -> ACCEPT. `WorkflowSetResults.collect_metrics(summarize=False)` returns raw per-resample `wflow_id/metric/value` rows, which average per workflow into the same `final_<metric>` shape a `BacktestResults` gives. So a `fit_resamples` result can supply comparable metrics. Anything that is neither a `BacktestResults` nor a `WorkflowSetResults`-shaped object (duck-typed; py_backtest does not import py_workflowsets) raises a clear `TypeError`. The fold-count warning is skipped for resample results (resamples are not vintages).
- A2-04 -> add `group_by: Optional[str|list]=None` to both helpers. `final_revision_metrics` (`py_backtest/vintage_utils.py:201`) already takes `group_by` and delegates to `get_latest_vintage_data(group_by=...)`; it does NOT have the bug, so it is not edited.

## Scope (in)
`py_backtest/backtest_results.py` (`compare_vintage_vs_final`, `analyze_revision_magnitude`, `detect_revision_outliers`, two small private helpers); `tests/test_backtest/test_revision_panels_cvf.py`; this spec dir.

## Scope (out)
`vintage_utils.py`; other findings (A2-01, A2-03, ...); nested/global `WorkflowSetResults` semantics beyond a per-workflow mean; renaming `group_by`/`group_col` siblings.

## Acceptance Criteria
All scripts under `.claude/specs/revision-panels-and-cvf/ac/`, exit 0 = pass, shared `_fixture.py`.
1. `ac1_cvf_accepts_fit_resamples.py` - real `WorkflowSet.fit_resamples` result accepted; `final_rmse` equals an independent groupby-mean of the raw per-resample rows.
2. `ac2_cvf_rejects_bad_type.py` - list/dict/str/int raise `TypeError` naming `final_results`; `BacktestResults` still works (self-comparison impact 0).
3. `ac3_analyze_group_by.py` - `group_by="group"` and `["group"]` give 96 rows with a `group` column; revisions equal the closed-form oracle per group.
4. `ac4_outliers_group_by.py` - 96 rows; the single planted spike in group A is the only A flag even when group B has a 100x revision scale; iqr path keeps 96 rows.
5. `ac5_default_unchanged.py` - `group_by=None` keeps the exact column lists and values; a missing group column raises `ValueError`.
Also: `tests/test_backtest/test_revision_panels_cvf.py` (10 tests); gate `pytest tests/test_backtest tests/test_workflowsets -m "not slow" -q -n 4`.

## Open Questions
- Averaging a nested/global `WorkflowSetResults` across groups is a plain mean of per-group rows; a weighted mean may be wanted later.

## Falsification log (ACs run on unchanged origin/main 3a0c11b3 via worktree + PYTHONPATH)
| AC | exit on main | reason |
|----|-----|--------|
| 1 | 1 | `AttributeError: 'list' object has no attribute 'keys'` (the bug) |
| 2 | 1 | `AttributeError` instead of `TypeError` |
| 3 | 1 | `TypeError: unexpected keyword argument 'group_by'` |
| 4 | 1 | same unexpected keyword |
| 5 | 1 | same unexpected keyword (default-behaviour assertions before it pass on main, by design) |
On the branch: all five exit 0; new tests 10 passed; gate 948 passed, 4 skipped, 0 failed (baseline 938 + 10 new).
