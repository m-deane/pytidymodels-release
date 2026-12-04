# WS2 py_sensitivity review

Status: done. Branch `textbook-refresh/ws2-sensitivity-review` off `3ae628157`.

## Plan

Review `py_sensitivity` from `__init__.py` and `core.py` through the engines. Fix only defects a closed-form probe or a bare `ModelFit` reproduced.

## Files

- `py_sensitivity/engines/_common.py` (missing Intercept on a bare fit)
- `py_sensitivity/core.py` (keep raw when the design rebuilds columns; n_jobs warning)
- `py_sensitivity/preprocess.py` (constructed columns; history buffer frame selection)
- `py_sensitivity/h_statistic.py`, `engines/pdp_2d.py`, `engines/ale_2d.py`
- `py_sensitivity/caveats.py`, `engines/morris.py`
- `tests/test_sensitivity/test_ws2_review_defects.py`
- `docs/reviews/2026-12-py-sensitivity-architecture-review.md`

## Validation

`pytest tests/test_sensitivity tests/test_docs/test_sensitivity_workflow_placement.py -q`: 466 passed, 7 skipped.
`pytest tests/test_backtest -q -k sensitiv`: 20 passed.
New defect file: 11 failed before the fix, 13 passed after.

## Out of scope

`docs/user_guide/sensitivity.rst` is stale (nine engines, `plot(kind=)`, `sample_n`, `pct_change`, `compare_sensitivity` on a result). WS4. `WorkflowFit.sensitivity` docstring omits `h_statistic`. Issue 553 items outside py_sensitivity were left alone. The sensitivity item in that issue is the bare-ModelFit Intercept error, fixed here.
