# Spec: py_optimize tidy grammar, tree and GAM coverage, and SciPy solver engines

Created: 2026-11-10
Status: APPROVED 2026-11-10
Approved by: Helwyr55
Baseline: m-deane/py-tidymodels2 `ccf0e2ef2f126056f8cf85aaddfe2f3d2dc0a4ba`
Successor: W1 is the registry, `augment()`, and the immutable `opt_spec` grammar. Later waves are sequential. Do not hand W2–W4 to a parallel sprint.

## Problem Statement

`py_optimize` searches decision inputs by calling `predict()` on a stored fit. It never refits. That path already runs on boosted trees, sklearn tree ensembles and a pygam GAM. What is missing is a tidy way to say the objective, the constraints and the solver, a row-per-candidate `augment()`, tests that lock the tree and GAM behaviour, and a solver that respects the shape of the surface.

On a smooth GAM, SLSQP reached the same prediction as differential evolution in 22 evaluations against 175. On tree fits, SLSQP reported success without leaving the baseline. On a five-variable xgboost fit, differential evolution, Optuna TPE and CMA-ES tied. A correct reading of one decision tree's leaves matched `predict()`. Cross-sectional GAM fits resolve `adjust_deg_free` through the yearly/short fallback. The MCP tool still cannot pass `quantile`, `alpha`, `conf_level` or `roll_forward`.

Users are people who fit a workflow and want the best inputs under constraints, and agents calling the MCP tool.

## Decisions (2026-11-10)

1. Keep the Pyomo refusal. Reword it: SciPy remains the core solver dependency. The only optional solvers are `cma` and `optuna`, in the `[optimize]` extra.
2. Add `[optimize]` = `cma` and `optuna`. Only the W3 lead edits `pyproject.toml`.
3. Include Optuna TPE now as an optional engine. `import py_optimize` must not import `optuna` or `cma`.
4. `method="auto"` selects `tree_milp` for a supported tree fit: an eligible model, untransformed decision columns, and a scalar `optimize_inputs`. Every other `auto` path stays byte-identical, including existing tests, the time-series acceptance checks, call budgets and seeds.
5. `augment()` columns are `.eval`, the decision columns, `.pred`, `.objective`, `.violation`, `.feasible`, any other history columns, then `.best`.
6. `OptSpec` is immutable. Each verb returns a new `OptSpec`. `fit()` returns the existing `OptimizeResult`.
7. `tree_milp` covers xgboost, lightgbm, sklearn decision tree, random forest, extra trees and bagging, and CatBoost oblivious trees. At most 20,000 leaves. Time limit 30 seconds.
8. No GitHub issue. Fix GAM default smoothing for non-time-series data in `py_parsnip` `gen_additive_mod`, with its own acceptance check and no regressions in the `py_parsnip` tests.
9. MCP gains `quantile`, `alpha`, `conf_level`, `roll_forward`, the new solver names, and `list_optimize_engines` only.
10. W1 records a full `pytest tests/` baseline on Python 3.12 and Python 3.10 before its first test commit.

## Scope (in)

- `opt_spec(fit, baseline=..., decision_vars=..., new_data=None)` returns a frozen `OptSpec`. `set_objective`, `add_constraint` and `set_engine` each return a new `OptSpec`. `fit()` returns `OptimizeResult`.
- `set_engine` chooses the solver. It does not change the model engine on the stored fit.
- Dispatch: `set_objective("desirability", desirabilities=, fits=)` calls `optimize_desirability`; a constraint added with `shared=True` calls `optimize_shared`; `new_data=` calls `optimize_path`; otherwise `optimize_inputs`. `seed`, `max_evals` and `n_starts` on `set_engine` are forwarded. Existing signatures of those four functions stay as they are.
- `OptimizeResult.augment()` is a view of `history`. Column order: a leading `group` only when `history` already has one, then `.eval`, the decision columns in their history order, `.pred`, `.objective`, `.violation`, `.feasible`, any other history columns, then `.best`. `.best` is true on exactly one row.
- `py_optimize/engines.py`: `list_engines()` with columns `engine, kind, applies_to, extra, available`, and `surface_kind(fit)` returning `linear`, `piecewise_constant`, `smooth` or `unknown`.
- `slsqp` and `trust_constr` in `py_optimize/solvers/scipy_local.py`, SciPy only. `slsqp` on a piecewise-constant fit raises `ValueError` containing `piecewise`. Scalar `optimize_inputs` only.
- `tree_milp` in `py_optimize/solvers/tree_milp.py`, `scipy.optimize.milp` only. Eligible fits: `decision_tree`, `boost_tree` with xgboost, lightgbm or catboost, `rand_forest`, `extra_trees`, `bag_tree`, and only when every decision column is an untransformed model feature (`Intercept` is not a decision). The returned point is inside the chosen cell. `predicted` is `fit.predict()` of that point. Refuse a transformed column, a callable constraint, `objective="target"`, and any non-scalar entry point. More than 20,000 leaves or a solve past 30 seconds raises `ValueError`. `method="auto"` selects this engine for those fits.
- Optuna TPE (`method="optuna"`) and CMA-ES (`method="cma"`), imported lazily from the `[optimize]` extra. A missing extra raises `ImportError` naming `[optimize]`.
- `[optimize]` in `pyproject.toml`, edited only in W3: `cma` and `optuna`.
- For non-time-series data, unset `gen_additive_mod` `adjust_deg_free` resolves to 10. A yearly short series still resolves to 3.
- Coverage tests in `tests/test_optimize/test_tree_models.py` and `tests/test_optimize/test_gam_models.py`.
- MCP `optimize_inputs` gains `quantile`, `alpha`, `conf_level` and `roll_forward`, and accepts the new solver names. `list_optimize_engines` returns the registry.
- Docs: `docs/design/optimisation.md`, `docs/api/optimisation.rst`, `docs/user_guide/optimisation.rst`, and the `py_optimize` row in `CLAUDE.md`. The Pyomo sentence is the rewording in decision 1.

## Scope (out)

- Refitting, updating or tuning the stored model, except the GAM default fill for non-time-series data.
- Changing `_polish`, the differential-evolution generation formula, seeds, or the predict-call budgets.
- Changing `method="auto"` on any fit that is not a supported scalar tree.
- Pyomo, Ipopt, OMLT and scikit-optimize.
- `HistGradientBoosting` inside `tree_milp`.
- A GitHub issue for the GAM default.
- New MCP tools for desirability or shared budgets.
- `react-dashboard/`, `reference/`, `py_signals/`, and any `py_*` package this spec does not name.
- Moving xgboost, lightgbm or catboost (core) or pygam (`[gam]`).

## Contracts every AC must keep

- The stored model is never refit.
- `optimize_inputs` refuses `arima_reg` and other raw-path fits with today's message.
- Outcome and outcome-lag decisions stay refused.
- CVaR stays on the current rule in `risk_score`.
- `optimize_shared` scores the unweighted mean of the group predictions. There is no fairness term. The stacked top line stays NaN.
- Predict-call budgets stay. `max_evals` stays a target, not a hard interrupt inside a generation.
- Existing public signatures and `OptimizeResult` fields stay. `import py_optimize` does not import `optuna` or `cma`.
- `method="auto"` on a non-tree fit returns the same method string it returns on this baseline.
- The optimise tests that passed on this baseline stay green.

## Acceptance Criteria

Each command is run from the repo root. It exits non-zero on `ccf0e2ef`. Logs: `ac_falsification.txt`.

| AC | What must be true | Command | Owns | Depends on | Wave |
|---|---|---|---|---|---|
| AC-1 | `list_engines()` has columns `engine, kind, applies_to, extra, available` and includes `auto`, `differential_evolution`, `linprog`, `milp` | `python planning/20261110-py-optimize-ml/ac_checks/ac01_engines_registry.py` | `py_optimize/engines.py`, `tests/test_optimize/test_engines.py` | none | W1 |
| AC-2 | `augment()` returns one row per history row with `.eval`, the decision columns, `.pred`, `.objective`, `.violation`, `.feasible` and a single `.best` row | `python planning/20261110-py-optimize-ml/ac_checks/ac02_augment.py` | `py_optimize/result.py`, `tests/test_optimize/test_result_augment.py` | none | W1 |
| AC-3 | `opt_spec` returns a frozen `OptSpec`. Each verb returns a new object. `set_objective("target")` without a target, `set_engine("nope")`, and `fit()` with no decision variables raise `ValueError` | `python planning/20261110-py-optimize-ml/ac_checks/ac03_builder.py` | `py_optimize/grammar.py`, `py_optimize/__init__.py`, `tests/test_optimize/test_grammar.py` | AC-1 | W1 |
| AC-4 | On an xgboost fit, the chained grammar with a linear cap and `set_engine("differential_evolution", seed=1, max_evals=40)` matches `tidy()`, `glance()` and `history` of the direct call | `python planning/20261110-py-optimize-ml/ac_checks/ac04_parity_inputs.py` | `py_optimize/grammar.py`, `tests/test_optimize/test_grammar.py` | AC-3 | W1 |
| AC-5 | The same frame equality for `optimize_path`, `optimize_desirability` and `optimize_shared` | `python planning/20261110-py-optimize-ml/ac_checks/ac05_parity_routes.py` | `py_optimize/grammar.py`, `tests/test_optimize/test_grammar.py` | AC-4 | W1 |
| AC-6 | An outcome lever and an `arima_reg`-shaped fit raise the same `ValueError` text as `optimize_inputs`. The grammar does not call `fit`, `refit`, `update` or `fit_nested` | `python planning/20261110-py-optimize-ml/ac_checks/ac06_refusals.py` | `py_optimize/grammar.py`, `tests/test_optimize/test_grammar.py` | AC-4 | W1 |
| AC-7 | `surface_kind(fit)` is `piecewise_constant` for the tree models, `smooth` for pygam, and `linear` for `linear_reg` | `python planning/20261110-py-optimize-ml/ac_checks/ac07_surface_kind.py` | `py_optimize/engines.py`, `tests/test_optimize/test_engines.py` | AC-1 | W2 |
| AC-8 | On a GAM with `adjust_deg_free=10`, `slsqp` is within `1e-3` of differential evolution and uses at most one quarter of its `n_evals`. On an xgboost fit, `slsqp` raises `ValueError` containing `piecewise` | `python planning/20261110-py-optimize-ml/ac_checks/ac08_slsqp.py` | `py_optimize/solvers/scipy_local.py`, `py_optimize/optimize.py`, `tests/test_optimize/test_solver_scipy_local.py` | AC-7 | W3 |
| AC-9 | `tree_milp` on a depth-3 decision tree matches a leaf-interior `predict()` within `1e-6`, with `n_evals<=3`. CatBoost is accepted. The leaf cap is 20,000 and the time limit is 30 seconds | `python planning/20261110-py-optimize-ml/ac_checks/ac09_tree_milp.py` | `py_optimize/solvers/tree_milp.py`, `py_optimize/optimize.py`, `tests/test_optimize/test_solver_tree_milp.py` | AC-8 | W3 |
| AC-10 | The MCP tool exposes `quantile`, `roll_forward`, `conf_level` and `list_optimize_engines` | `python planning/20261110-py-optimize-ml/ac_checks/ac10_mcp.py` | `py_mcp/tools/optimize.py`, `tests/test_mcp/test_optimize_tool.py` | AC-8, AC-9, AC-13, AC-16 | W4 |
| AC-11 | The optimisation docs and the `CLAUDE.md` row name `opt_spec`, and the design doc states that SciPy is the core solver and that `cma` and `optuna` are the only optional solvers | `python planning/20261110-py-optimize-ml/ac_checks/ac11_docs.py` | `docs/design/optimisation.md`, `docs/api/optimisation.rst`, `docs/user_guide/optimisation.rst`, `CLAUDE.md` | AC-5, AC-10 | W4 |
| AC-12 | The tree and GAM optimise test files name the engines and pin `adjust_deg_free` | `python planning/20261110-py-optimize-ml/ac_checks/ac12_coverage.py` | `tests/test_optimize/test_tree_models.py`, `tests/test_optimize/test_gam_models.py` | none | W2 |
| AC-13 | `list_engines()` reports `optuna` as available when the extra is installed, and `import py_optimize` has not imported `optuna` | `python planning/20261110-py-optimize-ml/ac_checks/ac13_optuna.py` | `py_optimize/solvers/optuna_tpe.py`, `py_optimize/optimize.py`, `py_optimize/engines.py`, `tests/test_optimize/test_solver_optuna.py` | AC-1 | W3 |
| AC-14 | With no date frequency, unset `gen_additive_mod` `adjust_deg_free` resolves to 10. A yearly short series still resolves to 3 | `python planning/20261110-py-optimize-ml/ac_checks/ac14_gam_default.py` | `py_parsnip/utils/default_params.py`, `tests/test_parsnip/test_gam_cross_section_default.py` | none | W2 |
| AC-15 | `method="auto"` on a supported decision tree returns a method starting with `tree_milp` | `python planning/20261110-py-optimize-ml/ac_checks/ac15_auto_tree.py` | `py_optimize/optimize.py`, `tests/test_optimize/test_solver_tree_milp.py` | AC-9 | W3 |
| AC-16 | `list_engines()` reports `cma` as available when the extra is installed, and `import py_optimize` has not imported `cma` | `python planning/20261110-py-optimize-ml/ac_checks/ac16_cma.py` | `py_optimize/solvers/cma_es.py`, `py_optimize/optimize.py`, `py_optimize/engines.py`, `tests/test_optimize/test_solver_cma.py` | AC-1 | W3 |

AC-5 and AC-6 both write `tests/test_optimize/test_grammar.py`. The implementer runs them in order AC-4, AC-5, AC-6.

AC-8, AC-9, AC-13, AC-15 and AC-16 all write `py_optimize/optimize.py`. W3 does that work in one lead, and that lead is the only edit to `pyproject.toml`.

### Guards, not acceptance criteria

- `import py_optimize` loads none of `optuna`, `cma`, `skopt`, `pyomo`, `omlt`.
- `method="auto"` on `linear_reg` and on a GAM stays on its current route.
- Python 3.12 and Python 3.10 `pytest tests/` gains no new failures against the W1 baseline log. Known baseline noise: fastmcp MCP collection failures, the knockoff signature lock, mlflow collection errors, and the flaky `race_anova` `early_stopping` test.

## Wave plan

- **W1.** AC-1 and AC-2 in parallel, then AC-3, AC-4, AC-5 and AC-6 in `grammar.py`. No `pyproject.toml` edit. Record the full 3.12 and 3.10 baseline before the first test commit.
- **W2.** AC-7, AC-12 and AC-14. AC-14 is the GAM default fix in `py_parsnip`. The `py_parsnip` tests stay green.
- **W3.** AC-8, AC-9, AC-13, AC-15 and AC-16, plus the `[optimize]` extra. One lead. This is the only wave that edits `pyproject.toml`.
- **W4.** AC-10, then AC-11.
