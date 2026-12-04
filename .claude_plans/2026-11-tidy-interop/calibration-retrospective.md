# Calibration Retrospective

Sprint: 20261109-112209
Generated: 2026-11-09T13:05Z
Conditions reviewed: 9. These are the switch variables written into the four briefs. This repo's `CLAUDE.md` has no Critical Patterns table, so each violation pattern below is derived from the switch variable's own "wrong value" consequence as written in the brief.

## Conditions Effectiveness Table

| Condition | Classification | Evidence |
|-----------|---------------|---------|
| group-meaning (unify) | POSSIBLY REDUNDANT | The situation arose: py_optimize `optimize_inputs/optimize_path/optimize_desirability` take `group=`. The impl checkpoint never cites it. The verifier found `git diff --stat -- py_optimize` empty. Nothing was violated, but nothing shows the condition steered the agent. |
| attribute-stability (unify) | POSSIBLY REDUNDANT | The situation arose, since `VintageCV.date_col`/`.group_by` sit next to the renamed parameters. The impl checkpoint has 0 mentions. The verifier confirmed both attributes exist with the same values (verify-unify check 6). |
| python-import-root (both) | EFFECTIVE | The impl checkpoints do not cite it. The evidence is in the code results: AC results passed in the worktrees and failed on main, and the main checkout is the editable install, so the tests imported worktree code. Both verifier checkpoints cite `PYTHONPATH=/home/user/wt-*`. |
| import-direction (adapter) | EFFECTIVE | Impl handback: "duck-typed, with no py_backtest import". Verifier check 4: the grep returned exit 1. |
| fits-default (adapter) | EFFECTIVE | Impl decision: "`keep_fits` defaults to False, so `SignalResult.fits` is None by default". Verifier: 4 citations, and AC4 passed. |
| data_vintage (adapter) | EFFECTIVE | Impl handback: "`data_vintage` equals `vintage_date`". Verifier check 4: the mapping matches the spec. |
| alias-behaviour (unify) | EFFECTIVE | Impl decisions: "old names keyword-only aliases", "exactly one warning". The verifier tested all 13 callables: one DeprecationWarning attributed to the caller, and TypeError when both names are passed. |
| scope (verifiers) | EFFECTIVE | Both verifiers ran `git diff --stat` against `8d410c4b` and listed every path. verify-unify also flagged the whole-file black reformat noise and the 12 untracked upload artefacts. |
| fit_at mapping (adapter, plan note, not a switch variable) | EFFECTIVE | The impl changed `fit_at` to share one fit. The verifier judged it in scope and found predictions identical for `linear_reg` and seeded `rand_forest`. |

## Drift Signals Found

| Agent | Signal | Condition implicated |
|-------|--------|---------------------|
| impl-backtest-signals-adapter | Reported AC1 as blocked and asked for the AC script to be fixed or a core change approved, instead of changing `VintagedForecast` to emit `fundamental_value` | Brief L4 "Edit only …" (held). The AC script was the defect, not the agent. |
| impl-unify-date-group-args | Reworded two error messages ("group_col (formerly group_by)"), which the brief neither asked for nor forbade | alias-behaviour (adjacent). This rewording invalidated the brief's own notebook-output rule. |

No literal drift phrases ("I assumed", "normally I would", …) appear in any checkpoint. The implementer checkpoints are 15 and 21 lines long, too short to carry reasoning, so the absence is weak evidence.

## Violations Found

| Agent | Violation | File | Condition |
|-------|-----------|------|-----------|
| impl-unify-date-group-args | Stored outputs merged back into rebuilt notebooks still showed the pre-rename error text in 28-9 cells 2/4, e2e-03 cell 38 and e2e-04 cell 16. The agent followed the brief literally ("re-execute only if stored outputs contain one of the new DeprecationWarnings"). The rule itself was wrong: it did not foresee message rewording. Caught only by the verifier. | verify-unify-date-group-args.md §7 | Brief L4 notebook rule (orchestrator defect) |
| impl-unify-date-group-args | Edited 3 existing tests despite "Leave existing tests on the old names". Each edit was justified: the no-spurious-warning tests now pass `date_column`, a loader allow-list gained the new helper, and a notebook-source assertion changed. | tests/test_backtest/test_date_col_alias.py:290,313; test_final_revision_metrics.py:23; test_gdist_helpers.py:219 | Brief L4 test rule (over-strict) |
| orchestrator | AC1 read `got.fundamental_value`, but `VintagedForecast.from_long_dataframe` renames the column to `value`. | .claude/specs/backtest-signals-adapter/ac/ac1_adapter_rows.py:22 | AC authoring (not a brief condition) |
| orchestrator | unify AC1/AC5 scanned relative paths, so they passed vacuously when run from `ac/`. A loop `echo "$(basename $f) exit=$?"` reported exit 0 for scripts that had failed. | .claude/specs/unify-date-group-args/ac/ac1_canonical_params.py, ac5_no_internal_old_names.py | AC authoring (not a brief condition) |

## Confidence Calibration

| Label | Cumulative CORRECT | Cumulative INCORRECT | Hit-rate |
|-------|--------------------|----------------------|----------|
| — | 0 | 0 | n<10 — indicative |

No confidence labels emitted this sprint. Calibration table is small-n (<10 resolved), so hit-rates are indicative only.

## Recommendations

- Condition 'group-meaning' is a switch variable, not a skill — `/run-prompt-ab-test` cannot test it (it requires `.claude/skills/{name}/SKILL.md` and a reference-input library). Verifying it needs a conditions experiment: run a sprint that *does* exercise it, with and without the condition, and compare whether the constraint held.
- Condition 'attribute-stability' is a switch variable, not a skill — `/run-prompt-ab-test` cannot test it (it requires `.claude/skills/{name}/SKILL.md` and a reference-input library). Verifying it needs a conditions experiment: run a sprint that *does* exercise it, with and without the condition, and compare whether the constraint held.
- Condition 'brief notebook-output rule' was violated by impl-unify-date-group-args. This indicates the condition is present but not reliably enforced. Create a hookify rule to catch this violation pattern before it reaches dispatch.
- Condition 'brief test-edit rule' was violated by impl-unify-date-group-args. This indicates the condition is present but not reliably enforced. Create a hookify rule to catch this violation pattern before it reaches dispatch.
- Condition 'python-import-root' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'import-direction' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'fits-default' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'data_vintage' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'alias-behaviour' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'scope' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
- Condition 'fit_at mapping' was effective — keep it. Consider moving it to the top of the switch variables list for higher attention weight.
