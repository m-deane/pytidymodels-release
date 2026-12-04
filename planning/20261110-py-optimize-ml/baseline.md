# Baseline — py_optimize ML expansion

Recorded 2026-11-10 after `git fetch origin main`.

| Item | Value |
|---|---|
| Repository | m-deane/py-tidymodels2 |
| Branch fetched | `origin/main` |
| SHA | `ccf0e2ef2f126056f8cf85aaddfe2f3d2dc0a4ba` |
| Subject | `docs(textbook): optimisation additions for broom verbs, path tables and desirability composition (#532)` |
| Local HEAD at record time | same SHA |
| Package version | `py_optimize` 1.1.0 |
| Python used for the probe and the optimise-suite run | 3.12.3 (`/tmp/optvenv`) |
| Python 3.10 | not installed on this machine (`python3.10: command not found`). No 3.10 gate was run. |
| Install | `pip install -e ".[gam]"` into `/tmp/optvenv`. Resolved `xgboost` 3.4.1, `lightgbm` 4.7.0, `catboost` 1.2.10, `scikit-learn` 1.9.1, `scipy` 1.16.3, `pygam` 0.12.0, `numpy` 2.5.4. `cma` 4.5.0 and `optuna` 5.0.0 were installed only inside that venv for the benchmark. `pyproject.toml` was not edited. |
| Optimise suite | `pytest tests/test_optimize tests/test_mcp/test_optimize_tool.py -q` → **206 passed, 1 skipped, 15 warnings in 55.13s** |
| Full `pytest tests/` gate | not run. The optimise suite above is the baseline this spec uses. |
| `def test_` count under `tests/test_optimize/test_*.py` | 197 functions across 22 test modules. The directory has 25 entries. Parametrisation is why pytest collects more than 197. |
| Tree or GAM tests in `tests/test_optimize/` | none (`boost_tree`, `rand_forest`, `gen_additive_mod` do not appear) |
| Import hygiene | `import py_optimize` loaded none of `optuna`, `cma`, `skopt`, `pyomo`, `omlt`, even with `cma` and `optuna` installed |
| Template fetch | `https://github.com/m-deane/claude-template` returned HTTP 404 to unauthenticated HTTPS and to `gh api` with this run's GitHub token. Live `SKILL.md`, `gepa-ea.py` and `verify-review-contract.py` were not retrieved. The attached skill texts were followed. Selector and contract checker used for this run live under `/tmp/ct` and are not committed. |
| Autonomy | no `autonomy-level: autonomous` checkpoint. Spec gate is not auto-advanced. |

Probe outputs: `probe-2var.json`, `bench.json` in this folder.
