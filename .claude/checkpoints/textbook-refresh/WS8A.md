# WS8A checkpoint: chapters 01-33

Status: validating. Branch `textbook-refresh/ws8a-chapters-01-33`.

## What changed

Currency fixes, with the numbers taken from a local install of this tree:

- Chapter 1: 23 packages (layer 0 `py_core` plus optimize, sensitivity, signals, mcp, skills_ai). 77 active spec files. `import py_parsnip` registers 99 rows (76 model types, 47 engine names). `import py_bayes.engines` makes that 103, 78, 48. 184 recipe steps from `py_core.list_steps()`. The left-to-right package mermaid is gone; the layer figure is the import rule.
- Chapter 3: `check_formula_expressions`, `UnsafeFormulaError`, `allow_unsafe_formulas`, `validate_formula`. New Style A figure `sa_ch03_formula_guard`.
- Chapter 6: the `list_engines()` transcript now matches a live run (99 76 47, then 103 78 48).
- Chapter 9: metric scale is distinguished from Part XII input sensitivity, with a link to chapter 34.
- Chapter 18: raw-path `explain()` raises `NotImplementedError` via `is_raw_path_fit`. The old "dead guard / AttributeError" section is gone. The existing Style A figure is embedded. Hybrids go to `explain_hybrid` first. Part XII is linked, including `perturb="raw"`.
- Chapter 19: interval width vs which inputs move the point, linked to chapter 34. `extract_outputs()` does not take `conformal_alpha`.
- Chapter 30: dashboard tabs match `DASHBOARD_TABS`. Catalog count is 77 (`list_models()`), 76 selectable, `sarimax_reg` deprecated, `chronos_reg` not in the catalog. The prediction profiler is in the tree. `py_visualize.__all__` is 32 names. Plotly `Figure.show()` was opening a browser and hanging the snippet runner, so those calls print the figure type instead.

Python fences in the edited chapters are self-contained. Each one that used a name from an earlier block now rebuilds that object. That is why the diffs are large.

## Proposals

`textbook/textbook/reviews/2026-12-refresh-ws8a-proposals.md` has one note per chapter 01-33. Implemented rows are marked. The rest cite a real function and are left for WS9.

## Out-of-scope findings

- `chronos_reg` is a spec file and is missing from `react-dashboard/frontend/src/data/generatedCatalog.ts`.
- GitHub Actions does not run (billing). Not retried.
- `.gitignore` ignores `.claude*/`. This checkpoint is force-added because the sprint requires it in the PR.
- `run_doc_snippets.py` crashes if a fence times out (`TimeoutExpired.stdout` is bytes). No fence in this diff times out, so the script was not changed.

## Validation

In progress: `run_doc_snippets.py --changed origin/main`, `pytest tests/test_textbook -q`, both strict MkDocs builds. Commands use `/tmp/ptm-venv` because the image had no project environment.
