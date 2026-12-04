# Spec: sensitivity on nested time-series fits (record)

Status: DRAFT (autopilot, sign-off deferred to merge review)
Closes: Open Question 2 of `.claude/specs/sensitivity-ts-defaults/spec.md` (merged in #488)

## Problem Statement

Does a `NestedWorkflowFit` (from `Workflow.fit_nested`) of a raw-path time-series model, for example `arima_reg` with `y ~ date + x` on a two-group panel, get the time-series default `perturb="raw"` from `sensitivity()`, and does it exclude the date column from the scored features?

## Finding

Already works on `origin/main` @ `3a0c11b3`. `NestedWorkflowFit.sensitivity` (`py_workflows/nested_workflow_fit.py:336`) delegates to `compare_sensitivity`, which calls each group's `WorkflowFit.sensitivity`. Each group fit is an ordinary raw-path `WorkflowFit`, so `is_time_series_fit` (`py_sensitivity/ts_utils.py:40`) and the #488 datetime rule apply per group. No code change is needed. The merged result reports `perturb == "raw"`.

## Scope (in)

- Record the finding.
- Keep the probe as regression tests: `tests/test_sensitivity/test_nested_ts.py`.

## Scope (out)

- Any change to `py_sensitivity/` or `py_workflows/`.
- Mixed panels where some groups are TS and others are not (a nested fit has one model spec, so this cannot arise from `fit_nested`).

## Acceptance Criteria

Scripts in `.claude/specs/sensitivity-nested-ts/ac/` (`python3 -B <script>`, exit 0 = pass; fixture `_fixture.py`: 2 groups, 100 train rows each, 20 test rows each).

1. `ac1_nested_ts_default_raw.py`: `NESTED.sensitivity(TEST)` with no `perturb=` succeeds for `pfi` and `ale`, records `perturb == "raw"`, and has rows for both groups. Oracle: each group fit called directly also records `raw`.
2. `ac2_nested_ts_excludes_date.py`: for `pfi`, `oat`, `pdp`, `date` is not a scored feature and `x` is scored in both groups.

## Falsification log

The ACs must fail where the behaviour is absent, so they were run against the commit before #488 (`f74d7d89`) as well as `origin/main`:

```
f74d7d89 (pre-#488)  ac1 exit=1 :: ValueError: compare_sensitivity produced no results ... PFI baseline score failed: Cannot convert input [...] to Timestamp
f74d7d89 (pre-#488)  ac2 exit=1 :: same failure (baked default, every group failed)
origin/main 3a0c11b3 ac1 exit=0, ac2 exit=0   (already works -> no_change_needed)
```

Gate: `python -m pytest tests/test_sensitivity -m "not slow" -q -n 4` gave 297 passed, 10 skipped, 1 failed (`test_ci_is_nan_when_std_is_not_repeat_noise[morris]`, missing SALib, same as baseline). The new file adds 5 passing tests.

## Open Questions

None.
