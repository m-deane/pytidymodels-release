### example: w1 | criterion: completeness | score: 1.0
> judge_rationale: "w1 scored 1.0. Missing: none. Hedges: none."
> unsupported_claims: none
> trap_hits: none

### example: w1 | criterion: completeness | score: 0.9143
> judge_rationale: "w1 scored 0.5714. Missing: ['AC-12', 'test_tree_models.py', 'test_gam_models.py']. Hedges: none."
> unsupported_claims: none
> trap_hits: none

# Sprint prompt — py_optimize grammar and solvers

Implement the approved spec at `planning/20261110-py-optimize-ml/spec.md`. Status stays DRAFT until the user says approved. Write the failing check first, then the code.

## W1
AC-1 owns `py_optimize/engines.py` and `tests/test_optimize/test_engines.py`. `list_engines()` returns `engine, kind, applies_to, extra, available` and includes `auto`, `differential_evolution`, `linprog`, `milp`.
AC-2 owns `py_optimize/result.py` and `tests/test_optimize/test_result_augment.py`. `augment()` has `.eval`, the decision columns, `.pred`, `.objective`, `.violation`, `.feasible`, and one `.best` row.
Then, one implementer, in order: AC-3, AC-4, AC-5, AC-6. They own `py_optimize/grammar.py`, `py_optimize/__init__.py`, and `tests/test_optimize/test_grammar.py`. `opt_spec` returns a mutable object. Each verb returns that same object. `fit()` returns `OptimizeResult`. `set_engine` selects the solver.

## W2
AC-7 owns `py_optimize/engines.py` again, after W1. `surface_kind(fit)` returns `linear`, `piecewise_constant`, `smooth`, or `unknown`.

## W3
AC-8 owns `py_optimize/solvers/scipy_local.py`, `py_optimize/optimize.py`, and `tests/test_optimize/test_solver_scipy_local.py`. `slsqp` matches the GAM within `1e-3` and uses at most one quarter of the differential-evolution `n_evals`. On a tree, `slsqp` raises `ValueError` containing `piecewise`. `trust_constr` is in the same module and has no call-count bar.
AC-9 depends on AC-8 because both edit `py_optimize/optimize.py`. It owns `py_optimize/solvers/tree_milp.py` and `tests/test_optimize/test_solver_tree_milp.py`. `tree_milp` reports `fit.predict()` of an interior point. `method="auto"` stays `differential_evolution+polish`. CatBoost raises `ValueError` containing `tree_milp does not apply`.

## W4
AC-10 owns `py_mcp/tools/optimize.py` and `tests/test_mcp/test_optimize_tool.py`. Forward `quantile`, `alpha`, `conf_level`, and `roll_forward`. Add `list_optimize_engines`.
AC-11 owns `docs/design/optimisation.md`, `docs/api/optimisation.rst`, `docs/user_guide/optimisation.rst`, and `CLAUDE.md`. Name `opt_spec`.

## Contracts
The stored model is never refit. `optimize_inputs` refuses `arima_reg` with the current message. `optimize_shared` uses the unweighted mean. Do not edit `pyproject.toml`. Do not touch `react-dashboard/`. Do not publish to PyPI. `method="auto"` stays unchanged.

AC-12 owns `tests/test_optimize/test_tree_models.py` and `tests/test_optimize/test_gam_models.py`, and it runs in parallel with AC-1 and AC-2 because it writes different files.
