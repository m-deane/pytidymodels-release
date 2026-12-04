# WS5 checkpoint: quickstart guides

Status: in progress. Branch `textbook-refresh/ws5-quickstarts` off `3ae62815` (`origin/main`).

## Plan

1. Derive model, engine, step, test and MCP counts from the installed tree. Do not copy them from `CLAUDE.md`.
2. Add `OPTIMISATION_QUICKSTART.md` and `SENSITIVITY_QUICKSTART.md` with one runnable example each, exact error text, and a Style A flow figure.
3. Fix the Hub station map (17 stations from `stationMeta.ts`) in the figure script, the Studio guide, and the root dashboard guide.
4. Point `fit_backtests_grouped` at `group_col=`.
5. Audit every bare `python` fence. Mark fences that do not run (syntax, missing names, API errors) as illustrative with the failure reason. Update stale count banners to the derived census.
6. Keep both quickstart trees correct for shared filenames. Do not delete the root tree.
7. Nav: only the Quickstart Guides block in both `mkdocs.yml` files. Mirror new and edited textbook guides into `textbook-site/docs/quickstart/` because that directory is a byte copy, not a symlink, and `--strict` needs the files the nav names.

## Census (script, venv `/tmp/qs-venv`, import of this tree)

- 78 model spec files, including deprecated `sarimax_reg` (77 active).
- 99 engines in `ENGINE_REGISTRY` after `import py_parsnip.engines`. 76 model types. After `import py_bayes`: 103 engines, 78 types (`logistic_bayes`, `poisson_bayes`).
- 184 callable `Recipe.step_*` methods.
- 1169 `test_*.py` files: 1000 under `tests/`, 169 under `react-dashboard/tests/`.
- 23 `py_*` packages (`py_tidymodels.egg-info` excluded).
- MCP: 110 `@mcp.tool` decorators plus `optimize_inputs` and `list_optimize_engines` registered with `mcp.tool()` in `py_mcp/tools/optimize.py`. 112 tools, 20 modules.

## New guides

Only optimisation and sensitivity. Vintage backtesting, stacking, Bayesian models, causal inference, conformal intervals, interpretability and skills already have chapters (28, 93, 70, 71, 22, 55, 26, 45, 34, 63, 90, 96, 97). No second quickstart for those.

## Two-tree

Shared filenames differ. Textbook copies are the ones the site builds. Root `REACT_DASHBOARD_GUIDE.md` is root-only and carried a 13-station table (Leaderboard, Causal Studio, Monitoring). That table is being rewritten to the 17 stations. Textbook-only filenames are listed in both README banners.

`CLAUDE.md` calls the root tree stale and says edit `textbook/textbook/quickstart/` only. Both README banners say reconcile both trees. `CLAUDE.md` is out of scope.

## Out of scope

- `CLAUDE.md` still says 183 recipe steps, 1045 test files, and "edit the textbook copy" for quickstarts. Not edited.
- `textbook-site/docs/quickstart/` is a full copy, not a symlink. Mirroring it is required for the site build. It is not in the ownership list as a source tree.
- Open PRs #586 and #588 not touched.
- Chapters, Sphinx, `py_*` code not edited.

## Validation

- `pytest tests/test_textbook -q`: 144 passed (PY_EXIT 0).
- `mkdocs build --strict -f textbook/mkdocs.yml`: built in 24.08s (MK1 0).
- `cd textbook-site && mkdocs build --strict`: built in 24.75s (MK2 0).
- `generate_quickstart_figures.py /tmp/figs-check`: 30 figures, exit 0. `generate_wave_c_figures.py` is not in the tree; the card helpers it used to export are now inlined in the quickstart script.
- `run_doc_snippets.py --changed origin/main`: ran 430 fence(s), 0 failure(s) (SNIP_EXIT 0). Bare fences that failed the audit (syntax, NameError, missing files, optional imports, demonstrated errors) carry a `title="Illustrative: ..."` so the runner skips them.
