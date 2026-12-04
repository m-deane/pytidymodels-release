```json
{
  "files_touched": [
    "react-dashboard/backend/services/asof_signal_service.py",
    "react-dashboard/backend/api/routes/signals.py",
    "react-dashboard/tests/test_asof_signal_service_flat_layout.py",
    ".claude/checkpoints/20261030-175948/W1-B.md"
  ],
  "status": "done",
  "l3_objective": "Replace module-level Path(__file__).parents[3] in asof_signal_service.py with the #323 lazy resolver, add a flat-layout test, and squash-merge only if there are zero new failures versus the sprint baseline and the touched suites are green.",
  "unresolved": []
}
```

## Files

- `react-dashboard/backend/services/asof_signal_service.py` — `resolve_generator_path()` walks parents for `_md/__data/generate_gdist_fvm_synthetic.py`. `ASOF_SIGNAL_GENERATOR_PATH` wins when set and does not fall through if that file is missing. Import does not touch the filesystem.
- `react-dashboard/backend/api/routes/signals.py` — `generator_available` uses the resolver. `POST /api/signals/asof/run` returns HTTP 503 with `GENERATOR_MISSING` when the script is absent.
- `react-dashboard/tests/test_asof_signal_service_flat_layout.py` — one-segment directory at the filesystem root (same depth as `/app`; a path under `/tmp` still has a fourth parent).

## Decisions

- Copied the catalogue resolver rather than catching `IndexError` around `parents[3]`.
- Did not copy the generator into the image. A missing script is the 503 path.
- Did not reformat the rest of either module.
- Rebased onto `origin/main` `89d90037` (#338) after the first gate, then repeated the library gates on that tip.

## Gate

NumPy 1.26.4. flake8 E9,F63,F7,F82 count 0 on 3.12 and 3.9. No `DID NOT WARN`.

Post-rebase library gate, head `18aa0c1d` plus this checkpoint commit:

- Python 3.12: `5 failed, 12349 passed, 411 skipped, 1 xfailed, 8285 warnings in 1035.06s`. Same five baseline node ids.
- Python 3.9 (`--ignore=tests/test_mcp/`): `5 failed, 9902 passed, 387 skipped, 1 xfailed, 7707 warnings in 884.78s`. Same five node ids.
- Dashboard, slow tests excluded, after the rebase: `4 failed, 1421 passed, 59 skipped, 3 deselected`. The four failures are the baseline automl tests.
- Full dashboard suite before the #338 rebase, same dashboard diff: `5 failed, 1423 passed, 59 skipped`. Extra failure is `test_full_job_planted_vs_null` (fitted set lacks `panel_reg`). The two baseline catalogue flat-layout failures are gone.
- Touched suites: 28 passed, 1 deselected.

Zero new failures versus the baseline allowlist.
