# Wave-1 fast-gate triage (2026-11-03)

Gate: `pytest <dir> --ignore=tests/test_mlflow/ --ignore=tests/test_bayes/ -n 4 -m "not slow" -q -rfE`, run per top-level `tests/` dir
(Python 3.13.18 venv, 4 cores). Main baseline: `git worktree` of origin/main (5d270cf2), run with `PYTHONPATH=<worktree>`
(imports verified to resolve to the worktree).

**Result: 0 failures caused by this branch. Every failure seen also fails on origin/main, or is an environment/load effect.**

| Failing node id(s) | Caused by branch? (evidence) | Fix | Re-run |
|---|---|---|---|
| `tests/test_recipes/test_step_front_door.py::test_front_door_signatures_match_the_locked_set` (first mismatch `step_discretize`; actually all 180 methods mismatch) | No. Also fails on main. Cause: Python 3.13 `ast.dump` leaves out empty lists and None fields (`posonlyargs=[]`), but the golden JSON was written on Python 3.10–3.12 (the CI matrix). | `tests/test_recipes/test_step_front_door.py:38` `_normalise_dump()` rebuilds the golden node from the stored text and dumps it again under the running Python. The comparison is no looser, and now works on any version. | 3 passed |
| 14 FAILED + 26 ERROR in `tests/test_mcp/*` (e.g. `test_default_selector_columns.py::*`, `test_row_alignment_fixes.py::*`, collection errors for 26 modules) | No. `ModuleNotFoundError: No module named 'fastmcp'` (40 of 40). The `[mcp]` extra is not installed in the venv. | None (environment). Re-ran with `fastmcp>=3,<4.1` installed to an isolated `--target` dir: 834 passed, 6 failed (see below). | see below |
| `test_mcp/test_advanced.py::TestFitStacks::test_holdout_metrics_tail_aligned_when_recipe_drops_rows`, `test_advanced.py::TestReconcileForecasts::test_nested_reconcile_ambiguous_substring_group_labels`, `test_evaluation.py::TestExportResults::test_export_coefficients_markdown`, `test_modeling.py::TestClassificationSupport::test_evaluate_model_naive_bayes_mixed_class_and_prob_metrics`, `test_tool_use_eval.py::TestOfflineRun::test_every_reference_sequence_yields_the_recorded_answer` | No. The same 5 fail on main. `tabulate` is not installed, so `DataFrame.to_markdown` falls back to plain text and the markdown-table parsing finds no `\|` rows. | None (environment: install `tabulate`) | 5 failed on main as well |
| `test_mcp/test_tuning.py::TestTuneHyperparameters::test_boost_tree_default_grid` | No. Hit the 600 s `COMPUTATION_TIMEOUT_SECONDS` while sharing CPU with the gate. On its own it passes on the branch (509 s) and on main (559 s). | None (load-sensitive timeout) | passed |
| `tests/test_comprehensive_combinations` chunk (exit 124) | No. Hit the 1500 s chunk timeout while competing with the MCP run; no F before the kill. | None | 168 passed, 3 skipped (241 s idle) |

All other chunks were green: yardstick 365, stacks 90, architecture 301, tune 299, parsnip 1953, recipes 2792, dashboard 3,
dashboard_review_regression 88, workflowsets 498, workflows 498, backtest 338, causal 131, docs 5, gdist_notebooks 20,
hardhat 236, integration 36, interpret 37, optimize 29, reconcile 94, regression 61, rsample 240, sensitivity 140,
signals 1578, story 394, textbook 65, ultrareview_blockers 21, utils 16, visualize 500, root-level files 29.

## Pending request implemented
- `combine: str = "and"` added to `Recipe.step_filter_anova/_rf_importance/_mutual_info/_roc_auc/_chisq`
  (`py_recipes/front_door/filter_supervised.py`) and passed through to the step.
- Locked set updated for those 5 methods (`tests/test_recipes/step_front_door_signatures.json`, regenerated with
  `/usr/bin/python3.12` so the file keeps the 3.10–3.12 dump format).
- New test `tests/test_recipes/test_filter_supervised_scores.py::TestCountPlusCutoff::test_recipe_front_door_passes_combine_or`.
- Re-run: filter_supervised_scores + step_front_door + feature_selection_catalogue + generated_catalog = 43 passed.

## Cleanup
- Deleted 12 untracked `react-dashboard/uploads/*.csv|*.meta.json` (?? only). Removed the main worktree.
