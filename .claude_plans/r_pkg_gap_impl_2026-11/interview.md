# Interview — gap-ledger implementation (sprint impl-20261103-072600)
Protocol: /run-ask-me-questions-bayesian --deep (20-question ceiling). Confidence = words-only framing, not calibrated.

## Redundancy pool (already settled)
- L1: py-tidymodels2; work list = gap_ledger.md roadmap + side findings (user-stated via prompt)
- L2: implementation; L4: no mocks, 6-file checklist, wave gating, feature branches (prompt)

## Round 1 working assumptions
- L3 scope of L-effort items: defer all L items (Cubist, C5, Bayesian TS, MGARCH, ARFIMA, case weights) (confidence: low)
- L4 new optional extras: acceptable as optional extras only (confidence: medium)
- L6 PR granularity: one PR per wave (confidence: medium)

## Round 1 answers
- L-items → all four in scope: Cubist+C5, Bayesian TS engines, Multivariate GARCH, ARFIMA+case weights (user-stated) — OVERTURNED (defer all)
- New deps → optional extra only, lazy import (user-stated) — CONFIRMED
- PRs → single PR (user-stated) — OVERTURNED (per wave)

## Round 2 answers
- Wave gate → continue automatically if fast gate + architecture tests green (user-stated) — OVERTURNED (pause)
- Dashboard → everything user-facing (models/engines + ensemble, influence, curve views) (user-stated) — OVERTURNED
- rule_fit → fix in place + CHANGELOG note (user-stated) — CONFIRMED

## Conditions Block — Interview Result
| Layer | Value | Provenance |
|---|---|---|
| L1 Jurisdiction | py-tidymodels2 branch feat/r-gap-implementation off origin/main | user-stated |
| L2 Posture | Implementation (TDD, real data, no mocks) | user-stated |
| L3 Objective | Close every roadmap item + side finding (all 3 phases) as IMPLEMENTED / REFUTED in impl_ledger.md | user-stated |
| L4 Constraints | new packages = optional extras w/ lazy import; 6-file checklist; _SUPERVISED_STEP_TYPE_NAMES; default selector all_numeric_predictors; never skip tests | user-stated + CLAUDE.md |
| L5 Facts | gap_ledger.md roadmap; verified bugs imodels_rule_fit.py:63-66/110-116/276-279, metrics.py:515-521 | verified |
| L6 Output | single PR; dashboard exposure for all user-facing features; CHANGELOG note for rule_fit | user-stated |
| Switch variables | wave-gating: auto-advance on green; gap-reverification: on; autonomy-level: assisted→autonomous between waves | user-stated |
Terminated: all layers answered (6/20)
Contradictions resolved: none
Declined: none
