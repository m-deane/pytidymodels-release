# Research: solvers for py_optimize

Date: 2026-11-10. Baseline `ccf0e2ef`. Question for each family: should py_optimize include it in core, ship it as an optional extra, or defer it?

Measured on this machine (Python 3.12.3, SciPy 1.16.3). Numbers are the fitted `predict()` at the returned point. The other machine's draft claimed a 5-variable gap (differential evolution 9.35, CMA-ES 9.83, tree MILP 9.99). That gap was not reproduced here. Those figures are not used.

## What was run

**Two-variable quadratic**, `y = 10 + 3x - x^2 + 0.5z`, training `x` on `[-2, 2]`, decisions on `[-2, 2]`, `optimize_inputs(method="auto", seed=1, max_evals=200)`. Every model returned a result. `predict` calls were `n_evals + 1`. L-BFGS-B inside `_polish` used 3 evaluations on every tree and 12 on both GAMs, then stopped. Nelder-Mead then used 40 evaluations on every model. Details are in `probe-2var.json`.

**Five-variable tree**, `y = 10 - Σ(x_i - c_i)^2 + 0.7 sin(3 x_0)` on `[-2, 2]^5`, xgboost with 30 trees of depth 3, budget 120, seeds 1–3 (`bench.json`):

| solver | mean prediction | evaluations |
|---|---|---|
| current differential evolution + polish | 7.895 | 231, `converged=False` on all three seeds |
| Optuna 5.0.0 TPE | 7.895 | 120 |
| CMA-ES (`cma` 4.5.0) | 7.895 | 81, 97, 129 |
| SLSQP from the origin | 7.671 | 6, and the point stayed at the origin |

**Smooth GAM** (`adjust_deg_free=10`) on the same formula in two variables:

| solver | prediction | evaluations |
|---|---|---|
| differential evolution + polish | 10.676 | 175, `converged=False` |
| SLSQP | 10.676 | 22 |
| trust-constr | 10.676 | 135 |
| Optuna TPE | 10.673 | 120 |

**One sklearn decision tree.** Walking each leaf's box and scoring an interior point through `fit.predict()` matched the leaf value exactly (difference 0) and matched differential evolution (9.187). A hand-rolled `scipy.optimize.milp` encoding of the same tree did not: its objective was 12.229 and `predict()` at that point was 11.114, below the differential-evolution result 12.414. An exact engine has to return a point inside the chosen cell and report `predict()`, and the encoding has to be tested against that oracle.

XGBoost's booster feature names on the five-variable fit were `Intercept, x0, x1, x2, x3, x4`. The sklearn tree's names were `x, z`. An exact solver has to map decision columns through the fitted blueprint and refuse a column a recipe or `I()` term transforms.

`gen_additive_mod()` with no `adjust_deg_free` resolved `adjust_deg_free=3` (the yearly/short fallback in `py_parsnip/utils/default_params.py`; the pygam engine then clamps `n_splines` to at least 4). On the in-range quadratic the optimiser still returned `x≈1.51`, `z=2`, next to the `adjust_deg_free=10` result `x≈1.50`, `z=2`. The coarse default is real. It did not push this surface to a bound.

## Verdicts

| Family | Verdict | Why |
|---|---|---|
| Optuna TPE | **defer** | Tied differential evolution on the five-variable tree and was slightly worse on the GAM. Native integers and categoricals are real, and the user asked for Bayesian optimisation by name. Optuna 5.0 deprecated `constraints_func` and added `trial.set_constraint` ([TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html), [v5 discussion](https://github.com/optuna/optuna/discussions/6787)). The install pulls SQLAlchemy and Alembic. CMA-ES tied it with a smaller dependency, and even that tie is not a reason to add a dependency. |
| scikit-optimize GP | **defer** | The original repository was archived in February 2024 ([PyPI support request](https://github.com/pypi/support/issues/4554), [archived repo](https://github.com/scikit-optimize/scikit-optimize)). A one-person fork is not a core solver. Not benchmarked here; the maintenance fact is enough. |
| SciPy SLSQP and trust-constr | **include** | Both are already installed with SciPy ([SciPy optimize tutorial](https://docs.scipy.org/doc/scipy/tutorial/optimize.html)). SLSQP matched the GAM optimum in 22 calls against 175 for differential evolution, and again in 18 calls on the quadratic GAM. On xgboost, the decision tree, and the five-variable tree it reported success without leaving the baseline, because the finite-difference gradient is zero on a flat cell. trust-constr matched the GAM optimum but used 135 calls, so it does not earn a call-count claim. Ship both as explicit engines. `slsqp` must refuse a piecewise-constant fit. `method="auto"` stays as it is. |
| Pyomo + Ipopt | **defer** | Pyomo's own install page says solvers are not installed with Pyomo ([installation](https://pyomo.readthedocs.io/en/6.9.2/getting_started/installation.html)) and that Pyomo does not bundle solvers ([using solvers](https://pyomo.readthedocs.io/en/6.10.1/getting_started/solvers.html)). Ipopt needs a separate binary. Trees have no derivatives. A grey-box wrapper around `predict()` is what SLSQP already is. The design doc's "No Pyomo" line stays unless you explicitly lift it. |
| CMA-ES (`cma`) | **defer** | On the five-variable surface it tied differential evolution (7.895) and sometimes used fewer evaluations (81 and 97), and once overshot a budget of 120 (129). `cma` 4.5.0 installed from PyPI in the probe venv and is pure Python. A tie does not justify a new extra. It stays available as an override if you want the extra anyway. |
| SciPy differential-evolution retune | **defer** | `_run_de` sets `maxiter = max_evals // (n_starts * ndim) - 1`. At five variables and `max_evals=120` the run used 231 evaluations and reported `converged=False`, but the prediction matched TPE and CMA-ES. Changing the formula would change every existing caller. The design doc already says `max_evals` is not a hard interrupt inside a generation. |
| Tree MILP, direct `scipy.optimize.milp` | **include**, opt-in | [Mišić, Optimization of Tree Ensembles](https://arxiv.org/abs/1705.10883) is the formulation. HiGHS ships inside SciPy's `milp`. A correct leaf-box readback matched `predict()` on one decision tree. The ensemble encoding was not executed successfully: the incorrect prototype disagreed with `predict()`. Include `method="tree_milp"` for `decision_tree` and for xgboost, lightgbm, `rand_forest`, `extra_trees` and `bag_tree` when every decision column passes through unchanged. Return an interior point and the `predict()` value. Refuse CatBoost, a transformed column, a callable constraint, `objective="target"`, and any use from `optimize_path`, `optimize_desirability` or `optimize_shared`. Do not put it on `method="auto"`. |
| OMLT | **defer** | OMLT represents neural nets and gradient-boosted trees inside Pyomo ([package](https://github.com/cog-imperial/omlt), [OMLT paper](https://arxiv.org/html/2202.02414v2)). That reintroduces Pyomo and an external MIP solver for an encoding `scipy.optimize.milp` can express directly. |

## Case for and against each included engine

**SLSQP / trust-constr.** For: same GAM optimum, far fewer `predict` calls, no new dependency, and a hard refusal on trees so a zero gradient cannot look like success. Against: SLSQP is local. A multimodal smooth fit can stop in a basin the current multi-start evolution would leave. trust-constr was not cheaper on the measured GAM (135 calls). Mitigation: keep differential evolution as `auto`, and start SLSQP from the baseline plus the same Latin-hypercube starts the budget allows.

**Tree MILP.** For: trees are piecewise constant, SLSQP cannot move on them, and differential evolution reported `converged=False` on all three five-variable seeds even when it had found the same plateau as the other solvers. A certified cell is a different result from another heuristic. Against: the only encoding executed here was wrong, and on the easy two-variable tree differential evolution already matched the best leaf. An ensemble MILP that reports success on a bad cell is worse than the heuristic. Mitigation: the acceptance check compares `predicted` with an independent leaf-interior oracle for `decision_tree`, and with `fit.predict()` of the returned point for every ensemble. A mismatch fails the test.

## Steelman

### Strongest Case FOR: add no new solver; ship only the grammar plus tree and GAM tests

Tree and GAM fits already run. On the two-variable quadratic, differential evolution landed on or above a 21×21 grid of the fit for every model that was tried. On the five-variable xgboost surface, Optuna and CMA-ES tied it at 7.895. The design doc can keep "SciPy remains the solver dependency" without an edit, `pyproject.toml` stays untouched, and the 206 passing optimise tests stay the contract. The grammar and `augment()` are the part a tidymodels user can read, and they do not depend on a new solver. Coverage tests are the missing protection, and they would pass as soon as they are written because the behaviour already exists.

The grammar still wants a name for the solver (`set_engine`), and that name can stay inside the four methods that exist today. Nothing in the interview requires a fifth method on day one. Deferring every solver family leaves a later spec free to add one after a correct tree encoding exists.

### Conceded Weaknesses

SLSQP's call-count win on the GAM is measured (22 against 175) and costs no dependency. Refusing it throws away a gain the heuristic cannot match on a smooth surface. A tree user who reads `converged=False` is not told that the search simply ran out of generations.

### Verdict

The no-new-solver position is defensible for Optuna, scikit-optimize, Pyomo, OMLT and CMA-ES. It is weaker than adding the two SciPy engines, because those two do not add a dependency and the smooth-surface measurement is large.

## Red team

Proposal: a pipe-able `opt_spec` delegates to the four existing entry points, and two new SciPy engines sit behind `set_engine` without changing `method="auto"`.

### Correctness Risk

`set_engine` is the name `ModelSpec` uses for the model backend. A grammar that stores a model engine, or that calls `fit()` on the workflow, refits the stored model and breaks the contract. The second correctness risk is the tree encoding: the prototype MILP's objective and `predict()` disagreed. The strongest case against adoption is shipping `converged=True` from an encoding that has not matched `predict()` on an ensemble.

**Mitigation**: `set_engine` accepts only solver names. The acceptance checks compare the grammar with the direct call, require the same `ValueError` text for an outcome lever and for `arima_reg`, and count calls to `fit` / `refit` / `update` / `fit_nested`. `tree_milp` is not on `auto`, and its check compares `predicted` with `fit.predict()` and with a leaf oracle.

### Performance Risk

A tree MILP grows with the number of leaves. A booster with tens of thousands of leaves can spend far longer than `max_evals` predictions, and `n_evals` would still look small because only the baseline and the solution are logged. That hides the cost in solver time rather than in `predict` calls.

**Mitigation**: refuse above a leaf cap and a time limit, both opt-in parameters with a documented default, and do not run the encoding from `optimize_path`.

### Security Risk

The grammar takes caller constraints and bounds and passes them to SciPy. It does not take a shell command, a solver licence, or another user's model. The MCP tool already accepts JSON bounds from the agent client; new parameter names do not widen that trust boundary if they are forwarded as data to the existing functions.

Injection checklist:

1. Untrusted input is labelled as data. Yes. Bounds, constraints and engine names are arguments, not instructions.
2. Instruction hierarchy. Not applicable inside the library. The MCP tool remains a function call.
3. Tools that can write, send or delete. The implementation wave must not. This spec does not authorise a push to `main`, a tag, or a PyPI upload.
4. A person approves sensitive actions. Yes. This spec stops at the phase gate. No production edit is approved by this file.
5. Planning and execution are split. Yes. This document is the plan. Implementation is a later session after approval.

**Mitigation**: keep solver names on an allow-list. An unknown name raises before `predict()`.

## Sources

- Optuna `TPESampler`, `constraints_func` deprecated in v5.0: https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
- Optuna v5 constraint interface: https://github.com/optuna/optuna/discussions/6787
- scikit-optimize archived repository: https://github.com/scikit-optimize/scikit-optimize
- Archive discussion (February 2024): https://github.com/pypi/support/issues/4554
- SciPy constrained solvers, including SLSQP and trust-constr: https://docs.scipy.org/doc/scipy/tutorial/optimize.html
- Pyomo installation, solvers not included: https://pyomo.readthedocs.io/en/6.9.2/getting_started/installation.html
- Pyomo does not bundle solvers: https://pyomo.readthedocs.io/en/6.10.1/getting_started/solvers.html
- Mišić, Optimization of Tree Ensembles, arXiv:1705.10883: https://arxiv.org/abs/1705.10883
- OMLT repository: https://github.com/cog-imperial/omlt
- OMLT paper: https://arxiv.org/html/2202.02414v2

This analysis may still be biased because the benchmarks are three synthetic surfaces, not a library user's model, and because the ensemble MILP was only executed in a form that failed its own readback.
