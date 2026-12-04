# WS8C checkpoint

Status: done. Branch `textbook-refresh/ws8c-chapters-signals-story-backtest` off `3ae628157` (#606).

Validation (local): `run_doc_snippets.py --changed origin/main` ran 59 fences, 0 failures. `pytest tests/test_textbook -q` 144 passed. Both `mkdocs build --strict` runs exited 0.

## Plan

Owned chapters were last edited 8-17 Nov 2026. Voice tells the house test checks (em dash, "X, not Y.", "This chapter covers/explores") are already clean. Currency gaps that the later PRs opened and the chapters do not show:

- #534 `as_cohorts()` refuses a stacked `group` (ch 51, last edit 8 Nov).
- #500 `signals_from_workflow(..., keep_fits=)` (ch 76 covers the rest of #500/#527/#530 but not `keep_fits`).
- #525 `on_all_failed` on `fit_backtests` and public `fold_context=` (ch 93 has `step=`, broom verbs, `keep_fits` sensitivity; it does not have these two).
- #536 `method="slsqp"` is scalar-only. Ch 88 still correctly uses differential evolution for `optimize_path`. A code demo would force every block in that chapter to rerun, including the long searches, so it stays a proposal.

`run_doc_snippets.py` executes each python fence alone. These chapters build names in earlier fences. Any edit has to replay the earlier fences or the check fails. The replay is a short preamble on each dependent fence, stdout of the earlier fences suppressed. It recomputes earlier blocks in process. It does not read or write a cache. A `/tmp` pickle was removed after the preview review: the filename was predictable and `pickle.loads` would have run whatever a local user planted there.

## Files

- `textbook/textbook/chapters/51-signals-core-concepts.md`
- `textbook/textbook/chapters/76-signals-from-a-workflow.md`
- `textbook/textbook/chapters/93-point-in-time-backtests.md`
- `textbook/textbook/chapters/95-wape-gini-calibration-and-shared-residuals.md`
- matching `textbook-site/docs/chapters/` copies
- `textbook/scripts/generate_part10_signals_figures.py` (one new figure)
- `textbook/scripts/generate_ch95_wape_figures.py` (new)
- `textbook/textbook/images/ch51_one_series_per_cohort.png`
- `textbook/textbook/images/ch95_mape_vs_wape.png`
- `textbook/textbook/reviews/2026-12-refresh-ws8c-proposals.md`

## Out of scope so far

- Library code, nav, other workstreams' chapters.
- Open PRs #586 and #588.
- Ch 88 code: `optimize_path(..., method="slsqp")` raises `ValueError: method='slsqp' is only available for a scalar optimize_inputs search` (verified). Not edited, because replaying that chapter's searches is the long path.
