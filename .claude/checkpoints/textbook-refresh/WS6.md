# WS6 API reference refresh

Status: done. Branch `textbook-refresh/ws6-api-reference` off `3ae62815`.

## Plan

1. `textbook/scripts/check_api_coverage.py` imports each `py_*` package, reads `__all__` (or public names when `__all__` is absent), and checks a signature catalog on the Sphinx page and the markdown mirror. Callable lines must equal `name + str(inspect.signature(obj))`, with `object()` defaults written as `<sentinel>` so the address does not change between processes.
2. Catalogs are on every owned API page. New Sphinx pages: `docs/api/core.rst`, `docs/api/skills_ai.rst`, `docs/api/signals.rst`. A hidden toctree in `docs/complete_api_reference.rst` includes them. `docs/index.rst` is outside this workstream.
3. Each owned page links to its user-guide page (where one exists) and the textbook chapters that teach it.
4. Factory signatures in the complete reference were rewritten from `inspect.signature`. Parameter sections for `naive_bayes`, `prophet_reg`, `exp_smoothing`, `null_model` and `naive_reg` were replaced where the old names were not the constructor arguments. `list_models()` inventory is 77 rows, plus exported `chronos_reg`.
5. Style A figure `api_hardhat_mold_forge.png` on the hardhat page.
6. Markdown mirrors copied to `textbook-site/docs/sphinx/`. `textbook/scripts/sync_sphinx_to_mkdocs.py` is not in the repo.

## Counts

Before (name absent from the page source): owned markdown 165, owned Sphinx 417 (three packages had no `.rst`). After: 624 owned exports, 0 missing, 0 signature mismatches, 0 factory mismatches.

Separate, not edited: `py_optimize` 7 exports, 0 absent. `py_sensitivity` 26 exports, 16 absent from the Sphinx page, 7 absent from the markdown mirror.

## Validation

- `python textbook/scripts/check_api_coverage.py` exit 0
- `pytest tests/test_docs tests/test_textbook -q`: 152 passed
- `cd docs && make html`: exit 0, 454 warnings (orphan docs, docstring markup, duplicate members on classes that were already autodoc'd)
- `mkdocs build --strict -f textbook/mkdocs.yml`: exit 0
- `cd textbook-site && mkdocs build --strict`: exit 0

The API Reference nav blocks already listed core, skills_ai and tidysignals. No new markdown page, so those nav blocks were left as they were.

## Out-of-scope findings

- `docs/index.rst` still does not list `api/core`, `api/skills_ai` or `api/signals`. The pages are included from the hidden toctree in `complete_api_reference.rst`.
- `chronos_reg` is in `py_parsnip.__all__` and has a model file. `list_models()` does not return it.
- `py_sensitivity` still has undocumented exports (WS4). `py_optimize` is fully named on its pages.
- Installing `mlflow` so `py_mlflow` imports downgraded `python-dateutil` to 2.9.0, which conflicts with `holidays` (`python-dateutil>=4`).
- `.gitignore` ignores `.claude*/`, so this checkpoint is force-added.
