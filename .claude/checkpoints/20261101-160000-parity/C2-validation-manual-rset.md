# C2 — validation / manual rset

Agent: C2-validation-manual-rset
Gap IDs: resampling-tuning-02, resampling-tuning-03, resampling-tuning-07
Base: origin/main `e6cfeda8` (influence_diagnostics #398). Prior attempt was not pushed; these APIs are absent on main.
Branch: `cursor/validation-manual-rset-5b69`

## Scope

py_rsample only. No react-dashboard/, textbook/, streamlit_docs/.

R rsample (not the sprint shorthand "analysis + validation + assessment"):

- `initial_validation_split`: random three-way split. `prop` is length 2, shares of the whole sample. `n_train = floor(n * prop[0])`, `n_val = floor((n - n_train) * prop[1] / (1 - prop[0]))`, test is the remainder. Roles are `training` / `validation` / `testing`. `analysis()` and `assessment()` raise.
- `initial_validation_time_split`: same floors, row order (training, then validation, then test). Same R help page.
- `validation_set`: one-split rset. Data is training stacked on validation (test rows omitted). Analysis = training, assessment = validation. `fit_resamples` / `tune_grid` call `testing()` as the assessment accessor, so that method returns the validation rows. The held-out test is not on the object.
- `make_splits` / `manual_rset`: rsplit from 0-based analysis/assessment positions (R examples are 1-based; this library's `in_id`/`out_id` are iloc positions) or from two frames, then an rset with one id per split.

`group_initial_validation_split` is not in the gap list.

## Plan

1. `py_rsample/validation_split.py`, `py_rsample/manual.py`.
2. Export `analysis`, `assessment`, `validation`.
3. `audit_resamples`: time-ordered `ValidationSet` is a forward scheme.
4. Golden panel `widget_orders`.
5. Gate on py3.12 and py3.10. Rebase onto latest main before squash-merge.

## Reconciliation (2026-11-05)

`origin/main` is still `e6cfeda8` (#398). No newer commits to rebase.

No merged or open PR defines `initial_validation_split`, `make_splits`, `manual_rset`, or `validation_set`. GitHub code search on main finds those names only as documentation or as `last_fit`'s refusal. Open PRs #355 and #356 are CI lint (parsnip engines, mlflow tests, dashboard). They do not touch `py_rsample`.

Adjacent work left in place:

- #372 `last_fit(add_validation_set=True)` still raises. The locked test expects that. This PR does not change `py_tune/last_fit.py`.
- #390 / #393 nested resamples stay as they are. `ValidationSet` and `ManualRSet` are not nested constructors.
- #359 sliding resamples and #342 combinatorial purged CV / walk-forward are different schemes.
- Textbook gap tables still say the three-way split is missing. Those files are out of scope.

Pre-existing, not introduced here: flake8 F821 on the quoted `NestedResultsSet` return in `py_workflowsets/workflow_set.py`; mypy reports 17 errors in existing parsnip engines. New modules are mypy-clean.

## Merge order

Do not merge until C1 recipes is on `main`. As of `51e2cf0b`, C3 #399 (finalize / tunable / resample weights) is already on `main` and must be preserved on rebase. Do not edit `py_tune/last_fit.py`; C3 owns validation-set integration there after this split API lands. No dashboard or textbook edits.

## Shipped

APIs and `tests/test_rsample/test_validation_manual_rset.py` are on this branch. rsample suite: 299 passed, 1 skipped on Python 3.12 and 3.10. Full gate still running.
