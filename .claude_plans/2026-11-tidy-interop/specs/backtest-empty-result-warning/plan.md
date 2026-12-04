# Plan: backtest-empty-result-warning

## Global Constraints
- Spec: .claude/specs/backtest-empty-result-warning/spec.md (APPROVED 2026-11-08). Diverge → amend spec first.
- Branch feat/backtest-future-predictor-fill from origin/main 0dceda8d. System python3 3.13; no venv; no installs.
- Default future_predictors stays "unavailable". Callable never receives the target, the as-of column, or post-vintage revisions. Published keys never overwritten.
- No change to py_signals, fit_resamples, tune_*, dashboard, MCP.
- Notebooks: edit the _build_*.py / chapter_sources*.py sources and regenerate; never hand-edit .ipynb; nbformat only.
- Tests in tests/test_backtest/. No mocks of library code under test.
- Reader boundary: no priors/scores/credences in code comments, docstrings, notebook prose, commit or PR body.

## Tasks

### Task 1: fill modes in py_backtest (AC1–AC5)
Interfaces:
- Consumes: VintageSplit.training()/testing()/_point_in_time_test_predictors (py_backtest/vintage_split.py), FUTURE_PREDICTOR_POLICIES (:17), VintageCV.__init__ validation (vintage_cv.py:170), create_vintage_cv (vintage_cv.py:375).
- Produces: future_predictors ∈ {"unavailable","first_release","persistence", callable}; ValueError on bad callable output; docstrings; tests/test_backtest/test_future_predictor_fill.py.
Notes: write failing tests first. Fill only the rows strict mode blanks (first_rows). Callable gets split.training() and first_rows[key_cols].

### Task 2: aggregated warning + grouped errors (AC6)
Interfaces:
- Consumes: fit_backtests (workflow_set.py:1563-1700), fit_backtests_grouped (:1701-1850), BacktestResultsGrouped.__init__ (backtest_results_grouped.py:49).
- Produces: one UserWarning on total failure (also with suppress_warnings=True); BacktestResultsGrouped.errors; tests/test_backtest/test_strict_empty_warning.py.

### Task 3: notebooks + docs (AC7) — depends on Task 1
Interfaces:
- Consumes: Task 1 API; gdistlib.py:270-365; e2e/_build_e2e_04.py:279-326; e2e/_build_e2e_05.py:133-146; chapter_sources_asof.py:478-500, :683-724; CLAUDE.md:203.
- Produces: wrappers deleted; persistence/callable used; rebuilt + re-executed e2e-04/05 and affected as-of notebooks; CLAUDE.md row updated.

### Task 4: independent verification (Opus) — after 1–3
Leakage-focused review of Task 1 (target/as-of/post-vintage never reach the callable; published keys untouched), AC1–AC7 commands, regression guard. Verdict PASS/FAIL with evidence.
