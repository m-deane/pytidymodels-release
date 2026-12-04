# Spec: py_optimize roll_forward works on formula and recipe lag fits

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated: "when done launch a workflow…"; open questions take their recommended answers)
Class: Architectural (adds a `history=` argument to two public entry points, and changes how outcome lags are detected)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, finding A3-01

## Problem Statement

`roll_forward=True` on `optimize_path` scores a decision path recursively. Each step's prediction is supposed to be written into the next step's outcome-lag column. Both real routes fail on `origin/main` @ `b7ec3ea2`:

- **Formula route.** For a workflow such as `y ~ x + y_lag_1`, `_lag_columns` (`py_optimize/roll_forward.py:104`) detects lags only when `_lags_outcome(fit, outcome)` finds a recipe step whose name contains "lag" and whose `columns` include the outcome. A formula fit has no such step, so no lag is detected, and every step uses whatever value sits in `new_data`'s `y_lag_1` column, with no warning. On the AC fixture this scored -140.57 instead of the rolled 10.60.
- **Recipe route.** For a workflow whose recipe runs `step_lag(["y"], lags=[1])`, `predict_row` (`py_optimize/predict.py:197`) sends one row through `fit.predict()`. A one-row frame can't produce a lag, and a `y_lag_1` column in `new_data` collides with the one `step_lag` creates. The result is an opaque pandas or sklearn error: `The truth value of a Series is ambiguous`, or `Found array with 0 sample(s)`.

The existing tests in `tests/test_optimize/test_roll_forward.py` use a mock fit, so neither route was covered. Textbook chapter 87 (`textbook/textbook/chapters/87-optimising-a-refinery-over-a-horizon.md:425-443`) documents the recipe-route failure as a known gap.

## Scope (in)

Both routes are in scope (user-stated 2026-11-08).

- **Formula route.** When the fit has no outcome-lag recipe step, detect outcome lags by name: predictor columns matching `<outcome>_lag_<n>` (the existing `_LAG_NAME` pattern, `py_optimize/predict.py:57`) that appear in `new_data`. Roll them forward as the recipe-step route already does. Only row 0's lag values are used as history.
- **Recipe route.** Add `history: Optional[pd.DataFrame] = None` to `make_roll_forward_score_fn` and `optimize_path`. `history` holds trailing raw rows, including the outcome, from before the horizon. At step `t`, the scored frame is `history`, then the horizon rows `0..t` with the decision values written in and the outcome filled with the predictions for steps `0..t-1`. `fit.predict()` is called on that frame and its last prediction is step `t`'s value. No outcome-lag columns are written into rows the recipe builds them for.
- A recipe-lag fit called with `roll_forward=True` and no `history` raises `ValueError`. The message names `history=` and the minimum number of rows the lag steps need.
- `history` must contain the outcome column and every raw predictor the recipe reads. Otherwise `ValueError`.
- Docstrings for `optimize_path` and `make_roll_forward_score_fn`.
- Textbook text that describes the old behaviour is updated to match: chapter 87 (lines 425-443), chapter 84 (line 598), and their `textbook-site/docs/chapters/` copies.
- A `CHANGELOG.md` entry.

## Scope (out)

- Changing `scorer="predict"` or `scorer="forecast"` paths, or `optimize_inputs`.
- Lags of predictors other than the outcome.
- Multi-step recursions where the recipe also creates rolling windows (`step_rolling`) of the outcome. A recipe with `history` covers them only incidentally; they are not tested here.
- Refitting. The stored fit is never refit, and that invariant is already tested.
- Performance: the recipe route calls `fit.predict()` once per horizon step on a growing frame, so it costs O(H x (len(history) + H)). That's acceptable for the horizons the textbook uses (≤ 24).

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/optimize-roll-forward-lags/ac/`. Run with `python3 -B <script>`; exit 0 means pass.

The oracle is independent of the code under test. `_fixture.py` fits OLS `y ~ x + y_lag_1` on explicit lag columns. The recipe fit is OLS on the same rows, so its coefficients match, and the formula fit's one-row predictions chained by hand give the expected rolled path. All four scripts exit 1 on `origin/main` @ `b7ec3ea2` (checked 2026-11-08).

1. `ac1_formula_route.py`: on the formula fit, with only row 0 carrying `y_lag_1` (later rows are decoys at -99), the rolled sum equals the oracle within 1e-8.
2. `ac2_recipe_route.py`: on the recipe fit with `history=DATA.tail(5)`, the rolled sum equals the oracle within 1e-6.
3. `ac3_recipe_needs_history.py`: the recipe fit without `history=` raises `ValueError` whose message contains `history`.
4. `ac4_optimize_path_history.py`: `optimize_path(..., roll_forward=True, history=...)` runs on the recipe fit, and `result.predicted` equals the oracle for `result.best_path` within 1e-6.

Regression gates. These pass today and must still pass:

- `python -m pytest tests/test_optimize -m "not slow" -q` (includes the mock-fit roll-forward tests)
- `python -m pytest tests/test_textbook -q`

### Falsification log (origin/main b7ec3ea2)

```
ac1_formula_route.py          exit=1 :: AssertionError: (-140.56730639223863, 10.603572321601817)
ac2_recipe_route.py           exit=1 :: TypeError: make_roll_forward_score_fn() got an unexpected keyword argument 'history'
ac3_recipe_needs_history.py   exit=1 :: AssertionError: Found array with 0 sample(s) (shape=(0, 2)) ...   # ValueError, but not naming history
ac4_optimize_path_history.py  exit=1 :: TypeError: optimize_path() got an unexpected keyword argument 'history'
```

## Open Questions

1. **Name-based detection on formula fits.** A formula predictor called `y_lag_1` is assumed to be the outcome shifted by 1. A user column with that name that means something else would be rolled wrongly. Should the formula route require opting in, for example `roll_forward="lags"`, or warn once naming the columns it rolls? The recommendation is to warn once.
2. **Chapter 84 contradiction.** Chapter 84 (line 598) says that with a `step_lag()` recipe, roll-forward "matched the held-lag result (108.51)", while chapter 87 says the same route does not run. Re-run chapter 84's example during implementation and correct whichever chapter is wrong.
3. **History length.** Should the minimum `history` length be derived from the prepared lag steps' maximum lag (plus any row-dropping steps such as `step_naomit`), or should it be documented as "at least max lag rows"? The recommendation is to derive it from the prepared steps where possible.
