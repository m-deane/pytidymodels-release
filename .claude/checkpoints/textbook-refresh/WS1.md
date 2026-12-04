# WS1 py_optimize review

Status: ready for review. Branch `textbook-refresh/ws1-optimize-review` off `3ae628157` (`origin/main`, PR #606).

## Plan

Review the public entry points against the composition table in `py_optimize/__init__.py`. A refused combination raises `ValueError` and names the argument to change. Fix only defects a test can show. Leave a split of `optimize.py` in the architecture memo.

## Files

- `py_optimize/space.py`, `linear_exact.py`, `solvers/tree_milp.py`: integer bounds snapped onto the integer lattice
- `py_optimize/grammar.py`: shared constraint together with `new_data` raises
- `py_optimize/optimize.py`: path `method='milp'` raises; integer and curved paths name the cause
- `py_optimize/constraints.py`, `signs.py`, `search.py`, `nested.py`, `desirability.py`: refusal text and whole-number budgets
- `tests/test_optimize/test_review_2026_12.py`: 11 regressions, fail on origin/main, pass here
- `docs/reviews/2026-12-py-optimize-architecture-review.md`

## Status

Local checks: `pytest tests/test_optimize` 287 passed, 3 skipped. `pytest tests/test_mcp -k optimi` 7 passed after installing the `mcp` extra (`fastmcp` was missing on the first collection). black check clean. mypy 37 errors on this branch, 38 on origin/main. ruff has no project config: 886 findings here, 883 on origin/main. The 3 extra findings are TRY004 on the `ValueError` refusals.

## Out-of-scope findings

- `py_mcp/tools/optimize.py` still lists `milp` as a method without saying a horizon call rejects it. The wrapper already turns that `ValueError` into `MCPToolError`. No signature changed, so the file was left alone.
- `to_dict()` omits `baseline_inputs`. The key set is locked by `tests/test_optimize/test_result_tidy.py` and `test_path_table.py`. The dashboard route reads `to_dict()`.
- `docs/api/optimisation.rst` and `docs/user_guide/optimisation.rst` belong to WS3. The memo's "What WS3 must update" list is their input.
