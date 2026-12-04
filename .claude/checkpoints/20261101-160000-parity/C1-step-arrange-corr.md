# C1-step-arrange-corr

Agent: C1-step-arrange-corr
Gaps: preprocessing-01, preprocessing-10
Branch: cursor/step-arrange-corr-3995
Base: origin/main `e6cfeda8` (influence_diagnostics #398). Fetched again 2026-11-05; main had not moved.

## Overlap check

No merged PR and no open PR implements `Recipe.step_arrange` or unsupervised
`Recipe.step_corr`. Search of PRs for those names returns only closed #325
(dashboard performance, unrelated). Open drafts #355 and #356 are CI lint.
Merged #386–#398 are yardstick, catalog/gdist, optimize, knockoff, notebooks,
textbook, nested CV, and dashboard. None add these two steps.

`step_cs_rank` is already on main (`py_recipes/front_door/normalization.py`,
signature lock). Remote branch `cursor/step-cs-rank-4db2` is a parallel
unmerged copy of that step plus catalog/generatedCatalog edits. Not C1, not
reused, not modified here. `docs/claude-md-recipe-step-count` only edits
CLAUDE.md (164 → 179) and is not merged.

Dashboard executor and bake preview still call `step_select_corr` for the
string `step_corr`. Those files were not edited. The library method is the
unsupervised filter. MCP `build_recipe` now calls `Recipe.step_corr`.

## Scope shipped

- preprocessing-01: `Recipe.step_arrange`. Stable mergesort. Missing keys last.
  `desc()` and `ascending=False`. Expressions and selectors. Prep and bake both sort.
- preprocessing-10: `Recipe.step_corr`. No outcome. A pair above `threshold`
  drops the higher mean absolute correlation; a tie drops the earlier column.
  `step_select_corr(outcome)` is unchanged and, on a tie, drops the later column.
- Front-door signature lock 180 → 182. Library catalog aliases for both names
  removed (`py_core/catalog.json`, `scripts/generate_catalog.py`). No textbook
  edits. No `react-dashboard/` edits. `generatedCatalog.ts` stays at main.
  Studio follow-up: regenerate that projection. Until then
  `scripts/generate_catalog.py --check` reports drift in
  `react-dashboard/frontend/src/data/generatedCatalog.ts` only.
  Dashboard executor and bake preview still call `step_select_corr` for the
  string `step_corr`. Palette `recipeSteps.ts` already lists both names;
  `step_arrange` is still marked unavailable.

## Test evidence

Python 3.12 full gate (`pytest tests/ --ignore=tests/test_mlflow/ --ignore=tests/test_bayes/ -n 4`),
7113s: 12881 passed, 500 skipped, 1 xfailed, 4 failed.

New failures, both because `generatedCatalog.ts` was left at main:
- `test_generate_catalog_check_is_clean` — drift is only that file
- `test_generated_typescript_matches_projection` — index 63 wants `step_corr`

Not new:
- `test_front_door_signatures_match_the_locked_set` fails on origin/main too.
  `step_select_knockoff` default is `lasso` in code and `lasso_coef` in the lock (#395).
- `test_boost_tree_default_grid` hit the 600s MCP timeout under the full parallel
  gate and passed alone in 3.8s. This diff does not touch tune or boost_tree.

Python 3.10.22 touched suites: 175 passed (arrange, unsupervised corr,
feature selection, catalogue, MCP recipes, feature-selection drift).

Not merged. Studio must regenerate `generatedCatalog.ts` before the
architecture check is green. No `react-dashboard/` or textbook edits.
