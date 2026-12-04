# Plan: py_sensitivity defaults that work on time-series fits

Spec: `.claude/specs/sensitivity-ts-defaults/spec.md` (APPROVED 2026-11-08)

## Global Constraints

- Done means AC1-AC3 in `ac/` exit 0 with `python3 -B`, and `tests/test_sensitivity -m "not slow"` has no failures beyond the baseline `test_ci_is_nan_when_std_is_not_repeat_noise[morris]` (missing SALib). `tests/test_textbook` must still pass.
- An explicit `perturb=` always wins. Non-TS defaults (`_DEFAULT_PERTURB`) are unchanged.
- `SensitivityResult.perturb` records the mode actually used.
- Out of scope, carried from the spec: A4-03 history-step lists, A4-04 kwargs checking, `h_statistic` on TS fits, new methods.
- Edit only `py_sensitivity/core.py`, `py_sensitivity/preprocess.py`, a new `tests/test_sensitivity/test_ts_defaults.py`, and, if a printed table changes, `notebooks/gdist/chapter_sources.py` (rebuild with `python3 notebooks/gdist/build_notebooks.py` and re-execute only the affected notebook) and the matching textbook chapter plus its `textbook-site` copy.

## Tasks

### Task 1: TS-aware default perturb mode
Interfaces:
- Consumes: `PreprocessBridge.is_time_series()` (`py_sensitivity/preprocess.py:164`), `_DEFAULT_PERTURB` (`py_sensitivity/core.py:44`)
- Produces: in `sensitivity()` (`core.py:133-135`), `perturb = "raw"` when `perturb is None` and the bridge reports a TS fit; otherwise the table default.
Notes:
- The bridge is constructed after the perturb resolution today (`core.py:141`), so build the bridge first.
- Check `NestedWorkflowFit` (spec Open Question 2): if `is_time_series_fit` doesn't see through it, amend the spec before coding.

### Task 2: Datetime columns are never default variables
Interfaces:
- Consumes: `_default_non_inputs` (`preprocess.py:265`), which returns an empty set when `not self.has_recipe` (:272)
- Produces: for fits without a recipe, the non-input set includes datetime-typed columns of the scoring data. Naming a datetime column in `variables=` raises `SensitivityError` saying datetime columns are not perturbable.
Notes:
- With a recipe, keep the existing juiced-descendant datetime rule (:287).

### Task 3: Tests and downstream outputs
Interfaces:
- Consumes: Tasks 1-2
- Produces: `tests/test_sensitivity/test_ts_defaults.py`, with pytest versions of AC1-AC3, an explicit `perturb="baked"` override honoured on a non-TS fit, and the `variables=["date"]` error. Gdist and textbook outputs are updated only where their printed sensitivity tables change.

Order: 1 and 2 in parallel within one agent (same module), then 3.
