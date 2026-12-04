# Spec: optimize-shared-topline
Status: DRAFT (autopilot, sign-off deferred to merge review)

## Problem Statement
Review finding A3-02. `py_optimize.optimize_shared` reports a finite mean `predicted`/`baseline_predicted`/`improvement`, while stacked nested `optimize_inputs` reports NaN by the documented rule in `py_optimize/result.py` (a mean of per-group outcomes mixes units). The `nested.py` docstring wrongly says both use "the same stacking".

## Scope (in)
- `optimize_shared` top line follows the NaN rule; per-group values (`by_group`, `best_inputs`) unchanged.
- The shared scalar objective stays available through the existing `OptimizeResult.history["predicted"]` column (no new attribute).
- A warning, as in nested `optimize_inputs`, pointing to `by_group`.
- Docstring corrections; textbook chapters 60 and 84 (and byte-identical site copies) that print the old finite top line; design note.
- `converged` still judged on the internal shared mean.

## Scope (out)
- `promotion_gate`, `result.py` semantics, `optimize_inputs`, CHANGELOG.md, docs outside the files listed.

## Acceptance Criteria
Scripts in `.claude/specs/optimize-shared-topline/ac/` (exit 0 = pass):
1. `ac1_topline_nan.py`: predicted/baseline_predicted/improvement are NaN; `to_dict()` gives None.
2. `ac2_by_group_unchanged.py`: per-group values equal an independent slope*spend oracle; cap binds.
3. `ac3_scalar_in_history.py`: best feasible `history["predicted"]` equals the oracle mean.
4. `ac4_warning_and_docstring.py`: warning names NaN and by_group; docstrings drop "the same stacking".
5. `ac5_target_converged.py`: target hit by the shared mean still converges.

## Open Questions
- CHANGELOG G13 says "optimize_shared keeps its mean"; this change reverses that. CHANGELOG is outside the editable file list, so an entry is left to the merge reviewer.
- `test_shared_budgets.py::test_shared_target_hit_within_tolerance_converges_without_solver_success` reads `result.predicted`, which pins the old behaviour; it must read the mean from `history` instead.

## Falsification log (unchanged main)
Run with PYTHONPATH at a worktree of origin/main 3a0c11b3:
- ac1: exit 1, "predicted should be NaN, got 10.0" (intended)
- ac4: exit 1, warnings held only the signs warning (intended)
- ac2, ac3, ac5: exit 0 on main. These are preservation guards for behaviour the spec requires to stay unchanged (per-group values, shared mean in history, target convergence); they cannot fail on main by design.
After the change on the branch: ac1-ac5 all exit 0.
