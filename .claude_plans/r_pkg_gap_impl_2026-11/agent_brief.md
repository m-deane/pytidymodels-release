# Shared brief for every implementation agent (read fully before starting)
Repo: /home/user/py-tidymodels2, branch feat/r-gap-implementation (already checked out; do NOT switch branches, commit, push, or stash — the orchestrator commits).
Python: /tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/venv/bin/python (editable install of this repo, full core deps, imodels, pytest, xdist; NOT pymc). Use `$PY -m pytest`. Install any extra test/optional libs ONLY into this venv.
Work list: .claude_plans/r_pkg_gap_review_2026-11-03/gap_ledger.md (§Implementation roadmap, §Side findings) and the per-domain evidence files in the same folder. Read CLAUDE.md (6-file new-model checklist, _SUPERVISED_STEP_TYPE_NAMES, API conventions, default-selector policy all_numeric_predictors()).

Protocol per item:
1. RE-PROBE first: reproduce the gap on current code with a small script (seeded synthetic data). Record CONFIRMED or REFUTED. REFUTED → write no code; report probe output.
2. TDD: write failing tests in the stated tests/ file using real fits on seeded synthetic numpy/pandas data. No mocks of the code under test, no fabricated results, never skip/xfail to get green.
3. Implement fully (no stubs/TODOs). Follow existing patterns in neighbouring files. New packages → optional extra in pyproject.toml [project.optional-dependencies] with lazy import + clear ImportError (like step_umap); never core deps.
4. Run your test file(s) + the existing tests of every package you touched (`$PY -m pytest tests/test_<pkg>/ -q -m "not slow" -n 4`). All must pass. Run `$PY -m black <files you changed>`.
5. Only edit files in your OWNED list. If you need a change elsewhere, stop and report it as a REQUEST in your return (do not edit).
6. Dashboard (user wants every user-facing feature exposed): only if your owned list includes dashboard files.

Output:
- FIRST write .claude/checkpoints/impl-20261103-072600/<AGENT>.md (status: started), update at end with ≤150-word summary.
- Append one row per item to your own file .claude_plans/r_pkg_gap_impl_2026-11/rows_<AGENT>.md: `| item | IMPLEMENTED/REFUTED | test file::test names | probe/evidence | files changed |`
- Inline return ≤150 words: per-item status, tests added (count), test command + pass count, REQUESTs for files outside your ownership, any CHANGELOG line needed.

## Wave 2 additions
- Shared files you must NOT edit (the orchestrator does them at the wave gate; put exact lines you need under REQUEST): py_core/catalog.json, react-dashboard/frontend/src/data/generatedCatalog.ts (run nothing that regenerates them), package `__init__.py` files you are not listed as owning, CLAUDE.md, CHANGELOG.
- Dashboard UI work for Wave 2 features is a separate later agent; do not edit react-dashboard unless your owned list says so.
- Long test runs: keep each command under ~25 min; run only your package's tests plus your new test file.

## Wave 3 additions (new models)
- You write ONLY your own new model spec file(s) in py_parsnip/models/, engine file(s) in py_parsnip/engines/, tests, and an optional-extra entry in pyproject.toml [project.optional-dependencies] (one new key per agent, named in your prompt).
- Shared registration files are applied by the orchestrator. Do NOT edit: py_parsnip/__init__.py, py_parsnip/engines/__init__.py, py_core/catalog.json, generatedCatalog.ts, py_mcp/*, react-dashboard/*. Instead return an exact REQUEST block per file: the import lines, __all__ names, catalog.json model entry (copy the shape of an existing model entry incl. category/description/engines/mode), and dashboard entries for api/routes/models.py, frontend/src/data/modelDefinitions.ts and services/workflow_executor.py MODEL_FACTORIES (copy the shape of a similar existing model).
- In your own tests import your engine module explicitly (e.g. `import py_parsnip.engines.<your_engine>`) so registration works before the orchestrator wires __init__.
- Optional dependencies: install them only into the venv; import lazily inside fit with a clear ImportError naming the extra; tests use pytest.importorskip.
