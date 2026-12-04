```json
{
  "files_touched": [
    ".github/workflows/test.yml",
    ".github/workflows/publish.yml",
    "tests/test_architecture/test_signals_layer.py",
    "CLAUDE.md",
    "pyproject.toml",
    "py_hardhat/",
    "py_parsnip/",
    "py_recipes/",
    "py_workflows/",
    "py_rsample/",
    "py_yardstick/",
    "py_tune/",
    "py_workflowsets/",
    "tests/test_recipes/test_open_s1_optional_dependency_prep_time_errors_and_real_behaviour.py",
    "tests/test_regression/test_review_2026_04_17.py",
    "tests/test_textbook/test_site_chapter_parity.py",
    "textbook-site/docs/chapters/51-signals-core-concepts.md",
    "textbook-site/docs/chapters/52-signal-assessment-timing-and-vintage.md",
    "textbook-site/docs/chapters/53-commodity-signals-refinery-and-gas.md",
    "textbook-site/docs/chapters/54-commodity-signals-grains-metals-and-spreads.md",
    "textbook-site/docs/chapters/55-bayesian-convergence-and-panel-operations.md",
    "textbook-site/mkdocs.yml",
    "react-dashboard/backend/main.py",
    "react-dashboard/backend/api/routes/automl.py",
    "react-dashboard/backend/api/routes/workflow.py",
    "react-dashboard/backend/services/asof_signal_service.py",
    ".claude/checkpoints/20261030-175948/W2-A.md"
  ],
  "status": "done",
  "l3_objective": "Make the CI gate honest (drop pytest -x and black/mypy || true, add an ubuntu Python 3.12 dashboard pytest job, add tag-triggered publish.yml with OIDC trusted publishing) and allow py_mcp as the documented py_signals consumer. mypy py_hardhat py_parsnip and black --check on the eight core packages must exit 0. Do not tag, touch billing, or add secrets.",
  "unresolved": [
    "v1.1.0 tag and Actions billing remain human-only"
  ]
}
```

## Gate

PR: https://github.com/m-deane/py-tidymodels2/pull/341

Library gate on `8c585d57` (quote-style test fix + Croston annotation). `fcb8fcaa` only moves the dashboard pool import inside the route functions; dashboard pytest below is on that commit. `origin/main` stayed at `5d5da63`. `uv venv` has no pip, so both venvs used `--seed`. Python 3.9 cannot install fastmcp (`Requires-Python >=3.10`); that gate used `--ignore=tests/test_mcp/`. mypy is 2.4.1 on 3.12 and 1.19.1 on 3.9.

- Python 3.12: `12363 passed, 411 skipped, 1 xfailed, 8285 warnings in 4863.73s`. pytest 0. flake8 count 0. black `--check` unchanged. mypy `Success: no issues found in 187 source files`. `rg` clean. `publish.yml` present. signals layer 30 passed.
- Python 3.9: `9916 passed, 387 skipped, 1 xfailed, 7713 warnings in 4720.32s`. pytest 0. flake8 count 0. black unchanged. mypy success, 187 files.
- Dashboard, slow excluded, on `fcb8fcaa`: `1426 passed, 58 skipped, 3 deselected` in 92.91s.
- Dashboard slow (`test_full_job_planted_vs_null`, finalize, recipe-grid): `3 passed` in 1690.83s.

The five pre-Wave2 library node ids are green. No new library failures.

## Human-only

1. Create and push tag `v1.1.0`. This change does not create tags or run publish.
2. Clear GitHub Actions billing. Do not wait on Actions.
