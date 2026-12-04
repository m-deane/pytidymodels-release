# Final fast gate (2026-11-03)

Gate run at HEAD d4f5eaf6 (`feat/r-gap-implementation`), using the Python 3.13.18 venv on 4 cores. The command was
`pytest <chunk> --ignore=tests/test_mlflow/ -n auto -m "not slow" -q -rfE -p no:cacheprovider`, run once for each top-level `tests/` directory.
This gate also includes `tests/test_bayes` (pymc 5.25.1). The venv now has `fastmcp` and `tabulate` installed, so none of
the environment failures from gate_w1.md/gate_w2.md came back.

**Result: 0 failures, and 0 of them were caused by the branch. No source or test files were changed.** Nothing failed, so the
origin/main worktree (`main_wt3`) was never needed and was not created.

## Per-chunk counts (pytest)

| Chunk | Result | Time |
|---|---|---|
| test_architecture | 301 passed, 3 skipped | 518 s (ran alongside vitest) |
| test_yardstick | 395 passed, 5 skipped | 8 s |
| test_hardhat | 236 passed, 2 skipped | 5 s |
| test_rsample | 240 passed, 1 skipped | 6 s |
| test_stacks | 119 passed | 7 s |
| test_sensitivity | 178 passed, 4 skipped | 14 s |
| test_interpret | 53 passed, 48 skipped (`shap` is not installed) | 9 s |
| test_visualize | 511 passed, 7 skipped | 11 s |
| test_parsnip | 2040 passed, 106 skipped | 562 s |
| test_recipes | 2925 passed, 148 skipped | 307 s |
| test_workflows | 498 passed, 4 skipped | 40 s |
| test_workflowsets | 498 passed, 2 skipped | 28 s |
| test_tune | 299 passed | 22 s |
| test_backtest | 338 passed, 1 skipped | 13 s |
| test_causal | 131 passed | 12 s |
| test_docs | 5 passed | 5 s |
| test_gdist_notebooks | 20 passed | 3 s |
| test_integration | 36 passed, 19 skipped | 7 s |
| test_optimize | 29 passed | 13 s |
| test_reconcile | 94 passed | 2 s |
| test_regression | 61 passed, 2 skipped | 7 s |
| test_signals | 1578 passed, 9 skipped | 39 s |
| test_story | 394 passed, 72 skipped | 24 s |
| test_textbook | 65 passed | 7 s |
| test_ultrareview_blockers | 21 passed | 5 s |
| test_utils | 16 passed | 4 s |
| dashboard | 3 passed | 4 s |
| dashboard_review_regression | 88 passed | 48 s |
| test_comprehensive_combinations | 168 passed, 3 skipped | 304 s |
| test_data / test_notebooks | no tests collected (rc 5; test_notebooks has 1 skip) | — |
| root-level `tests/test_*.py` | 29 passed, 1 skipped | 14 s |
| **test_bayes** | **68 passed** | 113 s |
| test_mcp | 840 passed, 21 skipped | 97 s |
| **Python total** | **11 377 passed, 0 failed** | |
| react-dashboard `tests/` (`-n auto`) | 1621 passed, 53 skipped | 84 s |
| frontend `npx tsc --noEmit -p .` | rc 0 | |
| frontend `npm run test -- --run` | 236 files, 2358 tests passed | 180 s |

## Failures

| Node id | Branch-caused? (evidence) | Fix |
|---|---|---|
| (none) | — | — |

Note: in the first root-level run, the non-test scripts `tests/scenario_1_gas_demand.py` and `tests/scenario_3_model_zoo.py` were passed
to pytest by name (glob `tests/*.py`). This produced 8 collection errors, all `FileNotFoundError: _md/__data/european_gas_demand_weather_data.csv`.
These scripts do not match `test_*.py` and the gate never collects them. Re-running only `tests/test_*.py` gave 29 passed, 1 skipped.
This was a mistake in how the command was run, not a failure.

## Cleanup
- black: nothing to run, because no files were changed.
- No worktree was created (`git worktree list` shows only the main checkout).
- Deleted 28 untracked `react-dashboard/uploads/*.csv|*.meta.json` artifacts (from `git ls-files --others` only). `git status` is clean
  apart from this file.
