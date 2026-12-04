# Calibration ledger
date | prior | claim | verdict | tag
--- | --- | --- | --- | ---
2026-11-03 | P1 0.55 | Static selection on final data recovers >=7/9 parents (recall) with precision >=0.6, per group | FALSIFIED → 0.40 (recall 3/9 both groups, precision 0.75; grade B, e2e-01 cell 15) | gdist-e2e
2026-11-03 | P2 0.75 | Rolling coefficients for diesel_crack / refinery_utilization stay stable over time (generator is stationary) | SUPPORTED → 0.90 (both variables pass coverage>=0.90 and year-test p>=0.05 in both groups; grade B, e2e-02) | gdist-e2e
2026-11-03 | P3 0.55 | As-of selection keeps fewer true parents than static selection | FALSIFIED → 0.40 (as-of keeps 3 = static 3 true parents in both groups; grade B, e2e-03 cell 25) | gdist-e2e
2026-11-03 | P4 0.60 | RMSE rises monotonically from M+1 to M+3 for every model and group | FALSIFIED → 0.10 (monotone in 5/12 cells under strict PIT; grade A, e2e-04) | gdist-e2e
2026-11-03 | P5 0.35 | M+1 signal IC survives Holm correction on the holdout slice | FALSIFIED → 0.15 (no M+1 holdout IC survives Holm, best p_holm 0.18, n=7-14; low power; grade A, e2e-05) | gdist-e2e
2026-11-03 | P6 0.40 | Signal trades beat random_entry_baseline on the holdout slice | SUPPORTED → 0.65 (holdout net PnL beats random entry p=0.011/0.006, 4-5 trades, planted signal; grade A, e2e-05) | gdist-e2e

## Entries
2026-11-03 | part4-horizon used future_predictors='first_release' (lag-0 publication = same-day predictors) despite the no-future-vintages constraint; caught only by the adversarial reviewer — keep a leakage-focused review stage on every as-of backtest sprint | 20261103-082650
2026-11-09 | brief notebook-output rule violated by impl-unify (followed literally): 'keep stored outputs unless a new warning appears' missed reworded error messages — brief must say re-execute any notebook whose exercised code path changes text, and verifier must diff outputs vs base | 20261109-112209
2026-11-09 | brief test-edit rule violated by impl-unify (justified): 'leave existing tests on old names' was over-strict — allow edits to tests that assert the old behaviour, but require each edit listed with reason in the checkpoint | 20261109-112209
2026-11-09 | AC scripts must read real output columns (VintagedForecast stores 'value', not 'fundamental_value') and resolve paths from REPO_ROOT with a min-files-scanned guard — unify AC1/AC5 passed vacuously from ac/ cwd | 20261109-112209
2026-11-09 | never print exit codes as "$(cmd) exit=$?": the substitution resets $? to 0 — use .claude/specs/run_ac.sh, which captures rc before formatting | 20261109-112209

## Confidence calibration
date | label | claim | outcome | sprint
--- | --- | --- | --- | ---
2026-11-08 | prior 0.80 | VintageCV lacks a leak-free fill mode the GDIST wrappers need (I1) | UNRESOLVED | gdist-signals-backtest
2026-11-08 | prior 0.10 | fit_backtests group_by path is not a library defect; per-group loop is a notebook choice (I3) | UNRESOLVED | gdist-signals-backtest
2026-11-08 | prior 0.15 | py_signals needs no rolling fair-value builder for e2e-06 (I4) | UNRESOLVED | gdist-signals-backtest
2026-11-08 | prior 0.10 | e2e-05 deep py_signals imports are style, not missing exports (I5) | UNRESOLVED | gdist-signals-backtest
2026-11-08 | prior 0.60 | strict mode blanking calendar columns warrants docs, not a default change (I6) | UNRESOLVED | gdist-signals-backtest
2026-11-08 | prior 0.85 | all-failed fit_backtests returning empty results silently warrants a UserWarning (I7) | UNRESOLVED | gdist-signals-backtest
