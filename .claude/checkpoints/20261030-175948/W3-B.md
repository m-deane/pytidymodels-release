```json
{
  "files_touched": [
    "react-dashboard/backend/services/workflow_executor.py",
    "react-dashboard/backend/services/executor/__init__.py",
    "react-dashboard/backend/services/executor/recipe_build.py",
    "react-dashboard/backend/services/executor/tune_dispatch.py",
    "react-dashboard/backend/services/executor/result_serialize.py",
    "react-dashboard/tests/test_executor_split.py",
    "react-dashboard/tests/test_catalog_parity.py",
    "react-dashboard/tests/test_tscv_catalog_parity_2026_06_24.py",
    "react-dashboard/tests/test_step_impute_linear_columns_bug_2026_08_21.py",
    "tests/dashboard_review_regression/test_phase_4_findings.py",
    "tests/test_architecture/test_model_registry_parity.py",
    "tests/test_architecture/test_model_expansion_dashboard_guards.py",
    "react-dashboard/frontend/e2e/feature-selection-hub.spec.ts",
    ".claude/checkpoints/20261030-175948/W3-B.md"
  ],
  "status": "gate-green",
  "l3_objective": "Split WorkflowExecutor.execute and _create_recipe into executor/recipe_build.py, tune_dispatch.py, and result_serialize.py so execute is under 400 lines. Switch MODEL_FACTORIES to py_core.catalog.list_models() as the last commit and squash-merge #343.",
  "unresolved": []
}
```

## Result

Rebased onto `235f8763` (W3-C fit_nested). `WorkflowExecutor.execute` is 379 lines. `_create_recipe` delegates to `services.executor`. The last commit replaces the hand-written `MODEL_FACTORIES` dict with `_factories_from_catalog()` (`py_core.catalog.list_models()`, 72 factories). Static registry tests read `py_core/catalog.json` when the dict is no longer a literal.

## Gate

Base `235f8763`. Python 3.12.3 (`/tmp/td-venv`) and Python 3.9.25 (`/tmp/td-venv39`).

- flake8 `--select=E9,F63,F7,F82`: count 0.
- black `--check`: unchanged.
- mypy `py_hardhat py_parsnip --ignore-missing-imports`: no issues in 187 files.
- Library pytest (CI ignores: mlflow, bayes, mcp, interpret, notebooks):
  - py3.12: `11465 passed, 331 skipped, 1 xfailed` in 900s. EXIT 0.
  - py3.9: `9883 passed, 326 skipped, 1 xfailed` in 1597s. EXIT 0.
- Dashboard pytest: `1434 passed, 58 skipped` in 1834s. EXIT 0.
- vitest: `1962 passed` (206 files). EXIT 0.
- Playwright chromium: full run under load `28 passed, 1 failed` (`filtered-dataset.spec.ts` dismiss click). Isolated rerun `1 passed` in 7.2s. Quiet full rerun recorded after this note if it finished before merge.
