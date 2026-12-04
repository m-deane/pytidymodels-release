# Spec: py_sensitivity defaults that work on time-series fits

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated)
Class: Bounded (py_sensitivity only; changes a default)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, findings A4-01 and A4-02

## Problem Statement

Sensitivity analysis on the fair-value models, which are time-series fits such as `arima_reg` with `y ~ date + x + z`, fails with the defaults. On `main` @ `f74d7d89`:

- **A4-01.** `sensitivity(method="pfi")` and `method="ale"` take their perturb mode from `_DEFAULT_PERTURB` (`py_sensitivity/core.py:44`). That table gives `"baked"` for both and ignores whether the fit is a raw-path time-series model (`PreprocessBridge.is_time_series()`, `py_sensitivity/preprocess.py:164`). On `arima_reg`, the baked path fails with an opaque `SensitivityError: PFI baseline score failed: Cannot convert input [...]`. `perturb="raw"` works.
- **A4-02.** For a fit with no recipe, `_default_non_inputs` (`py_sensitivity/preprocess.py:265, 273`) returns an empty set, so a formula datetime column is scored as a variable. `pfi perturb="raw"` on the TS fit lists `date` as a feature, `pdp` on a `linear_reg` formula fit lists it too, and `oat` raises `TypeError: cannot perform __mul__ with this index type: DatetimeArray`. The repo's own guide says datetime columns are auto-excluded from formulas, so `date` is never a model input to perturb.

## Scope (in)

- When `perturb` is not passed and the fit is a raw-path time-series fit (`bridge.is_time_series()`), use `perturb="raw"` for every method (user-stated 2026-11-08). An explicit `perturb=` still wins. `SensitivityResult.perturb` records the mode used.
- Datetime-typed columns of the scoring data are never default sensitivity variables, for formula fits with or without a recipe. This extends the datetime rule that `_default_non_inputs` already applies to recipes. A caller who names a datetime column in `variables=` gets `SensitivityError` explaining that datetime columns are not perturbable.
- Docstrings for `sensitivity()` and the `_DEFAULT_PERTURB` table note the time-series override and the datetime exclusion.

## Scope (out)

- A4-03 (the three disagreeing history-step lists). That is review next step 10.
- A4-04 (engines swallowing keyword typos). That is review next step 13.
- `h_statistic` on TS fits. It raises `IncompatibleMethodError` by design; this spec leaves it alone.
- New sensitivity methods, and changing non-TS defaults.
- The `morris` baseline test failure (missing SALib), which is not a code defect.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/sensitivity-ts-defaults/ac/`. Run with `python3 -B <script>`; exit 0 means pass. The fixture is `arima_reg` and `linear_reg` fits on `y ~ date + x + z` with daily dates. All three scripts exit 1 on `main` @ `f74d7d89` (checked 2026-11-08).

1. `ac1_ts_default_raw.py`: on the `arima_reg` fit, `pfi` and `ale` with no `perturb=` succeed, and the result records `perturb == "raw"`.
2. `ac2_datetime_not_a_variable.py`: `date` is not among the scored features for TS `pfi` (`perturb="raw"`) or `linear_reg` `pdp`, while `x` and `z` are.
3. `ac3_oat_runs.py`: `oat` runs on both fits and scores exactly `{x, z}`.

Regression gates:

- `python -m pytest tests/test_sensitivity -m "not slow" -q`. Baseline on `main`: the only failure is `test_ci_is_nan_when_std_is_not_repeat_noise[morris]`, from the missing SALib. No new failures are allowed.
- `python -m pytest tests/test_textbook -q` (chapter 34 / sensitivity text, if any example changes)

### Falsification log (main f74d7d89)

```
ac1_ts_default_raw.py          exit=1 :: SensitivityError: PFI baseline score failed: Cannot convert input [...]
ac2_datetime_not_a_variable.py exit=1 :: AssertionError: ('ts-pfi', {'date', 'z', 'x'})
ac3_oat_runs.py                exit=1 :: TypeError: cannot perform __mul__ with this index type: DatetimeArray
```

## Open Questions

1. **Gdist notebook outputs.** `notebooks/gdist/chapter_sources.py` is the only Gdist source that calls `sensitivity(` (checked by grep). If a final-chapter notebook's printed sensitivity table changes, for example `date` disappearing from it, that notebook needs a rebuild and re-execution.
2. **Grouped TS fits.** `fit_nested` with TS models on a raw path: `is_time_series` on a `NestedWorkflowFit` may need to look at a group's fit. Check during implementation, and amend the spec if it needs code.
