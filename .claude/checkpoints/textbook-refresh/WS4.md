# WS4 checkpoint: Part XII sensitivity textbook

Status: done, pending PR. Branch `textbook-refresh/ws4-part12-sensitivity-textbook` off `3ae62815` (origin/main, PR #606). The architecture memo was not on main.

## Plan

1. Currency: the architecture memo `docs/reviews/2026-12-py-sensitivity-architecture-review.md` is not on main. Work from the library at HEAD.
2. Fix the false dispatcher sentence in chapter 34 (unknown keywords are rejected; `None` is skipped) and add `oat` to the correlation-scan list. Later cells in that chapter depend on earlier ones, so each edited fence reloads the gasoil scenario from `generate_part12_sens_figures.build_scenario` and refits the two PFI results. Quoted output stays the runs of those same calls.
3. New chapters 112-117, each fence self-contained, numbers from a probe script:
   - 112 which question, which method (strict keywords, `n_jobs`, `importance_std`, `is_raw_path_fit`, `is_time_series_fit`, `required_history_buffer`, `TIME_SERIES_MODEL_TYPES`)
   - 113 reading `metadata['caveats']` and `sensitivity_caveats`
   - 114 `BacktestResults.sensitivity` with `keep_fits=True`, the point-in-time guard, `attrs['caveats']`
   - 115 survival PFI and the raw-path predicate (`survival_reg` is raw-path and not a time-series fit)
   - 116 stories (`caveats=False`), stacks (no `sensitivity` method), dashboard allowlist, MCP tools
   - 117 one winter planning pass on the gasoil boosted fit (PFI, tornado, caveats)
4. Rewrite `docs/api/sensitivity.rst` so every `__all__` name is documented, and bring `docs/user_guide/sensitivity.rst` up to the same calls as the markdown mirror. Add `docs/examples/sensitivity_analysis.rst` and the mkdocs mirror. Hidden toctree from the user guide so Sphinx builds the example without editing `docs/index.rst`.
5. Extend `generate_part12_sens_figures.py` for ch112-117 figures. Copy new and edited chapters to `textbook-site/docs/chapters/`. Nav: Part XII block and one Examples line, in both mkdocs files.

## File list

- textbook chapters 34, 112-117 and textbook-site copies
- textbook/scripts/generate_part12_sens_figures.py and new images
- docs/api/sensitivity.rst, docs/user_guide/sensitivity.rst, docs/examples/sensitivity_analysis.rst
- textbook/textbook/sphinx mirrors of those three
- textbook/mkdocs.yml and textbook-site/mkdocs.yml (Part XII nav and one Examples line)
- this checkpoint

## Out of scope (do not edit)

- `py_sensitivity/**`, other chapters (ch09, ch18, ch19), quickstart, `docs/index.rst`, dashboard code, open PRs #586 and #588.

## Done

Chapters 112-117 added. Chapter 34 prose corrected (strict keywords, oat in the correlation scan, silent raw-to-baked fallback, `h_statistic` in the baked column) and later cells reload `chapter_34_state()` so each fence runs alone. API page rewritten for version 1.1.0 and all 26 `__all__` names. User guide rst regenerated from the markdown mirror, with the required workflow heading kept. Example page added. New figures from `generate_part12_sens_figures.py`.

Local checks: snippet fences for the new chapters match their quoted blocks; `pytest tests/test_textbook tests/test_sensitivity tests/test_docs -q` was 616 passed, 4 skipped; both `mkdocs build --strict` succeeded after the quickstart path was left as a code span (a markdown link 404s until that file exists); Sphinx build succeeded. A full Sphinx build still prints pre-existing warnings (missing mlflow/mcp imports, duplicate autodoc). None of those warnings name `docs/user_guide/sensitivity.rst`, `docs/api/sensitivity.rst` or `docs/examples/sensitivity_analysis.rst` after the underline fix.

## Out-of-scope findings

- `docs/reviews/2026-12-py-sensitivity-architecture-review.md` is not on main.
- `py_mcp/tools/sensitivity.py` accepts every `SUPPORTED_METHODS` name, but the error hint still lists eight methods and omits `pdp_2d`, `ale_2d` and `h_statistic`. Not edited.
- `pdp_2d` on `survival_reg` says "raw-path time-series engine" while `is_time_series_fit` is False. Quoted in chapter 115. The message is in `py_sensitivity`, which this workstream does not edit.
- Chapters 9, 18 and 19 were not edited. WS8A should check any sentence that still says unknown sensitivity keywords are passed through, or that PFI runs with `n_jobs`.
- `docs/index.rst` was not edited. The example is pulled in by a hidden toctree in `docs/user_guide/sensitivity.rst`.
- `textbook/textbook/quickstart/SENSITIVITY_QUICKSTART.md` does not exist yet. A real markdown link fails `mkdocs build --strict`, so chapter 112 names the path in code font.
- `importance_over_resamples` defaults `n_repeats` to 5. `sensitivity()` defaults it to 10. The old API page had used 5 for the dispatcher.

## Findings to verify before writing

- Ch34 says unnamed keywords are passed through. `sensitivity()` raises `SensitivityError` via `_check_method_kwargs` (PR #495).
- Correlation scan includes `oat` (`_CORR_SENSITIVE`). Ch34 lists pfi, pdp, ice, morris only.
- PFI ignores `n_jobs` other than 1/None and stores `metadata['n_jobs']=1` (PR #519).
- `docs/api/sensitivity.rst` still describes 9 engines, `n_repeats=5`, `metric="rmse"`, and a `compare_sensitivity(results)` wide frame. The live function takes fits and returns a `SensitivityResult`.
- User-guide markdown is closer to the library than the rst. Perturb defaults in that table mark PDP and ICE as baked; `_DEFAULT_PERTURB` has them as raw.
