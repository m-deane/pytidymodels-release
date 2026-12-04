# Rebase of feat/r-gap-implementation onto main (2026-11-07)

PR #389 was squash-merged into main as `f277342d` at head `21b229f`. The
branch then got 22 more commits that were not on main. The branch was rebuilt
on `origin/main` (`c11a7b7e`, #420) by cherry-picking `21b229f..backup/r-gap-pre-rebase`
in order. The pre-rebase branch is kept as `backup/r-gap-pre-rebase` (`ddb8a2a2`).
Nothing was pushed.

## Picked / dropped

- 22 commits on the old branch. 21 picked, 1 dropped, plus 1 final fix commit.
- **Dropped: `ecc83601` fix(catalog): keep allowlisted steps supervised when
  they inherit a helper base.** main already holds an equivalent fix in
  `scripts/generate_catalog.py::_effective_supervised`: a supervised base makes the
  subclass supervised, and the class's own allowlist entry is still honoured.
  The hybrid LightGBM/CatBoost engines that this commit added to the catalog are
  already in main's catalog from #397. #414 changed the catalog check. Main's
  generator and check were kept unchanged, and `generate_catalog.py --check`
  passed on main before any pick.

## Conflicts and how they were resolved

| Commit | File | Resolution |
|---|---|---|
| `65077634` stacks: NestedEnsemble + tunable meta-learner | `py_stacks/stacks.py` | main added `fit_members()` (`needs_fit_members` / `members_fitted`, zero-weight members not refit). Both kept. The `fit_members` guard moved into our `_check_members()`, which now returns the non-zero member set, so `predict`, `forecast` and `refit` all enforce it. `predict` keeps main's zero-fill for dropped members. `forecast` forecasts only the active members and zero-fills dropped ones. `refit` refits only the active members and carries `needs_fit_members` / `members_fitted` over. `_nonzero_member_names` treats `coef_ is None` (our non-linear parsnip meta-learner) as "every candidate is a member". Without that, main's helper raised a coefficient/member mismatch (`test_nonlinear_meta_learner_has_no_weights`). |
| `15bb0d96` filter-score registry + `step_predictor_retain` | `tests/test_recipes/test_step_front_door.py` | main went to 182 steps (`step_arrange`, #401). This commit adds `step_predictor_retain`, so the count is now **183**. The catalog (`py_core/catalog.json`, `generatedCatalog.ts`) was regenerated with `scripts/generate_catalog.py`. The output was identical to git's auto-merge. |
| `c34d9fcd` influence diagnostics | `py_parsnip/__init__.py` `__all__` | Kept main's `chronos_reg` and our `influence_outliers`. A union of both, with no change to content. |

All other picks applied cleanly. After the last pick, `generate_catalog.py`
regenerated identical output (77 models, 183 steps). No generated file needed a hand merge.

Commits whose content changed materially (`65077634`, `15bb0d96`) carry the line
"Rebased onto main after #389 was squash-merged."

## Final commit: fix: reconcile R-gap work with main

- `tests/test_recipes/step_front_door_signatures.json`: the locked
  `step_select_knockoff` signature still had `statistic='lasso_coef'`. #395
  changed the Recipe method default to `"lasso"`, which knockpy recognises, but did
  not update the golden file. `test_front_door_signatures_match_the_locked_set`
  also fails on origin/main (checked in a worktree). The golden file now matches #395.

## Test results (after the last pick, 4 cores)

- `pip install -e . --no-deps`: ok. `generate_catalog.py --check`: `catalog ok: 77 models, 183 steps`.
- Architecture tests and the new-feature files (curves, extract_rules,
  PFI rollup, stacks, influence, garch, cubist, C5, mgarch, arfima, filter
  scores, predictor_retain, desirability spec, case weights, front door,
  `tests/test_bayes -m "not slow"`): **793 passed, 6 skipped, 0 failed**.
- Full fast gate, chunked per `tests/` subdirectory (40 files per chunk at most;
  `tests/test_mlflow` ignored; `-n auto -m "not slow"`): **12694 passed,
  461 skipped, 1 failed**. Every chunk finished in under 9 minutes.
  `test_data` and `test_notebooks` collect only slow tests, so no tests ran there.
  - The one failure is `tests/test_mcp/test_annotations_and_counts.py::TestToolCountDrift::test_live_count_matches_decorators`
    (106 live tools against 105 `@mcp.tool` decorators). It is **pre-existing on
    origin/main** (reproduced in a worktree). #420 registers `optimize_inputs` as
    `mcp.tool()(...)` instead of a decorator. The branch does not cause it, and it
    was left alone.
- React dashboard backend `react-dashboard/tests -m "not slow"`: 1625 passed, 53 skipped, 0 failed.
- Frontend: `npx tsc --noEmit -p .` clean; `npm run test -- --run`
  237 files, 2369 tests passed.
