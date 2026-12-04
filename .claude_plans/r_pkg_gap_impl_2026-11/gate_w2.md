# Wave-2 fast-gate triage (2026-11-03)

Gate: `pytest <dir> --ignore=tests/test_mlflow/ --ignore=tests/test_bayes/ -n 4 -m "not slow" -q -rfE -p no:cacheprovider`,
run per top-level `tests/` dir (Python 3.13 venv, 4 cores), at d0d01bfb (Wave 2 = `e230fe4..d0d01bfb`). Main baseline: git
worktree of origin/main (5d270cf2) with `PYTHONPATH=<worktree>`. Imports were checked and resolve to the worktree
(`main_wt2/py_mcp/__init__.py`, `main_wt2/py_parsnip/__init__.py`).

**Result: 0 failures caused by this branch. No source or test files were changed.** The only failures are the
environment failures already listed in gate_w1.md.

| Node id | Branch-caused? (evidence) | Fix | Re-run |
|---|---|---|---|
| 14 FAILED + 26 ERROR in `tests/test_mcp/*` (the same 40 as in W1: `test_default_selector_columns.py::*`, `test_row_alignment_fixes.py::*`, 26 collection errors) | No. All 40 are `ModuleNotFoundError: No module named 'fastmcp'`; the env does not have the `[mcp]` extra. | None (env) | With `PYTHONPATH=scratchpad/mcpdeps` (fastmcp): 835 passed, 21 skipped, 5 failed (next row) |
| `test_mcp/test_advanced.py::TestFitStacks::test_holdout_metrics_tail_aligned_when_recipe_drops_rows`, `test_advanced.py::TestReconcileForecasts::test_nested_reconcile_ambiguous_substring_group_labels`, `test_evaluation.py::TestExportResults::test_export_coefficients_markdown`, `test_modeling.py::TestClassificationSupport::test_evaluate_model_naive_bayes_mixed_class_and_prob_metrics`, `test_tool_use_eval.py::TestOfflineRun::test_every_reference_sequence_yields_the_recorded_answer` | No. These are the 5 known from W1. `import tabulate` gives ModuleNotFoundError, so `to_markdown` falls back to plain text and no `\|` rows get parsed. Re-ran on the origin/main worktree: 5 failed. | None (env: install `tabulate`) | 5 failed on main as well |

Chunks that were green: architecture 301 (3 skipped), stacks 119, sensitivity 154, interpret 51 (49 skipped because `shap`
is not installed), yardstick 395, visualize 511, parsnip 1986, recipes 2860, workflows 498, workflowsets 498, tune 299,
backtest 338, causal 131, docs 5, gdist_notebooks 20, hardhat 236, integration 36, optimize 29, reconcile 94,
regression 61, rsample 240, signals 1578, story 394, textbook 65, ultrareview_blockers 21, utils 16, dashboard 3,
dashboard_review_regression 88, comprehensive_combinations 168, root-level files 29. No chunk timed out this time; the
`test_boost_tree_default_grid` timeout from W1 did not recur.

Other checks:
- `scripts/generate_catalog.py --check` gives `catalog ok: 72 models, 181 steps`
- `tests/test_architecture/`: 301 passed, 3 skipped (this includes the deploy-manifest drift guard)

## Cleanup
- Removed the main worktree (`git worktree remove` + `prune`).
- There were no untracked `react-dashboard/uploads/*` artifacts (0 `??` entries), so nothing was deleted.
- Note: HEAD moved to ed2c8585 during the gate because another agent committed concurrently. The gate covered d0d01bfb.
