# [COMPLEX] Bayesian × EvoPrompt Review — py_optimize ML grammar and solvers

> Ledger file. Priors, grades and fitness live here only. The spec does not carry them.

## Switch table
| Switch | Value | Provenance | Wrong value → consequence |
|---|---|---|---|
| review-scope | `py_optimize/`, `py_mcp/tools/optimize.py`, `tests/test_optimize/`, `docs/design/optimisation.md`, `pyproject.toml` extras only | user-stated 2026-11-10 | a wider scope edits `py_parsnip` GAM defaults inside this change set |
| agent-topology | single | user-stated 2026-11-10 | extra replicates with no new measurement |
| autonomy-level | review only | user-stated 2026-11-10 | code lands before the spec gate |
| priors | P1–P5 from the prompt, each capped at 0.75 | user-stated 2026-11-10 | the review confirms the prompt instead of updating it |
| fitness-axes | F1 Correctness on non-smooth fits ×1.2, F2 Contract safety ×1.2, F3 Bloat reduction / reuse ×1.0, F4 Tidy-grammar reach ×0.8 | user-stated 2026-11-10 | a new dependency outranks a contract |

## Corpus
Read, in order: `py_optimize/{__init__,optimize,search,result,predict,nested,linear_exact}.py`, `docs/design/optimisation.md`, `py_mcp/tools/optimize.py`, `tests/test_optimize/` (197 `def test_` functions, pytest 206 passed and 1 skipped), `py_parsnip` engine registrations and `default_params.py` for the GAM resolver, `pyproject.toml` extras. Then the probe in `planning/20261110-py-optimize-ml/probe-2var.json` and `bench.json`. Out of scope: `react-dashboard/`. Not run: the full `pytest tests/` suite, Python 3.10.

`https://github.com/m-deane/claude-template` returned HTTP 404. The attached skill text was followed. No template file was committed.

## §0 Status
| Survivor | Status |
|---|---|
| C-1 SciPy local engines | SPEC_EMITTED |
| C-2 augment() | SPEC_EMITTED |
| C-3 MCP pass-through | SPEC_EMITTED |
| C-4 tree and GAM coverage tests | SPEC_EMITTED |
| C-5 solver registry and surface kind | SPEC_EMITTED |
| C-6 opt_spec grammar | SPEC_EMITTED |
| C-7 tree_milp | SPEC_EMITTED |
| C-8 keep polish and the DE budget | OMITTED |
| C-9 keep method=auto | OMITTED |
| C-10 defer Optuna, CMA-ES, Pyomo, OMLT, skopt | OMITTED |
| C-11 docs | SPEC_EMITTED |

## §1 Prior update summary
| # | Prior hypothesis | Prior | Posterior | Evidence | Disconfirming |
|---|---|---|---|---|---|
| P1 | L-BFGS-B polish wastes evaluations on piecewise-constant fits | 0.70 | **0.28** | **Strong.** On all seven tree fits L-BFGS-B used 3 evaluations and stopped. Nelder-Mead then used 40. | Nelder-Mead is the bulk of the polish, and several tree runs still matched a 21×21 grid of the fit. |
| P2 | An exact tree MILP beats differential evolution for three or fewer decisions | 0.60 | **0.35** | **Strong.** A leaf-box interior point matched `predict()` and matched DE (9.187, difference 0). A hand-rolled MILP of the same tree scored 12.229 in the solver and 11.114 through `predict()`, below DE at 12.414. | The leaf oracle did not beat DE. The bad encoding shows the formulation can be wrong. |
| P3 | Optuna TPE beats differential evolution at an equal budget on GAM and tree fits | 0.50 | **0.20** | **Strong.** Five-variable xgboost, seeds 1–3, budget 120: both means 7.895. GAM: TPE 10.673 against DE 10.676. | The five-variable case is a tie, not a loss, so TPE is not dominated on every surface. |
| P4 | Pyomo plus Ipopt is worth an optional extra despite the written refusal | 0.40 | **0.18** | **Moderate.** Pyomo's install docs say solvers are not bundled. A black-box `predict()` has no algebraic derivatives; SLSQP already wraps that case. | Pyomo can express constraints the current dict-and-callable API does not ask for. |
| P5 | A grammar can sit on the four entry points without changing their signatures | 0.65 | **0.80** | **Moderate.** The four functions return `OptimizeResult`. `history` columns are `eval, feasible, violation, predicted, objective` plus decisions. No grammar prototype was executed. | New solver names widen the accepted `method` values. That is a value domain, not a signature change, and it is still a change. |
| H1 | `converged` is uninformative on non-linear fits at the default budget | 0.25 | **0.72** | **Strong.** Five-variable DE was `converged=False` on three seeds while the prediction tied TPE and CMA-ES. | xgboost, lightgbm, decision_tree and bag_tree were `converged=True` on the two-variable quadratic. |
| H2 | DE's generation budget starves search at five decisions | 0.20 | **0.15** | **Strong.** At five variables DE tied TPE and CMA-ES at 7.895. It used 231 evaluations and reported failure, but the point was not worse. | `n_evals` of 231 against `max_evals=120` shows the budget is not a hard cap, which is the documented contract. |
| H3 | The default GAM spline count pushes the optimum to a bound | 0.20 | **0.25** | **Strong.** Unset `adjust_deg_free` resolved to 3. The recommended point was `x≈1.51`, `z=2`, next to the `adjust_deg_free=10` point `x≈1.50`, `z=2`. | The coarse count is real, and on this box it did not move the optimum to a non-bound edge. `z=2` is the upper bound of a linear term for both settings. |
| H4 | XGBoost stores an Intercept column a tree encoding must not treat as a decision | 0.25 | **0.90** | **Strong.** Booster feature names were `Intercept, x0, x1, x2, x3, x4`. | The sklearn decision tree's names were `x, z`, with no Intercept. |

## §2 Surviving change set — ranked by fitness

### C-1: Add SciPy `slsqp` and `trust_constr` for smooth fits
Fitness: 20.9 (F1=5→6.0; F2=5→6.0; F3=4→4.0; F4=3→2.4; blast 1→-2; gap 0→-0; realised 3→+4.5)  |  Axes: F1 primary
Confidence: 0.80  |  Evidence: strong — GAM optimum matched in 22 calls against 175, and SLSQP stayed on the baseline for every tree that was tried
Blast radius: 1  |  Realised risk: 3 — smooth fits pay the full heuristic budget today
**Problem:** A smooth `predict()` is differentiable enough for SLSQP, and a piecewise-constant `predict()` makes SLSQP report success without moving.
**Change:** `py_optimize/solvers/scipy_local.py` and a branch in `py_optimize/optimize.py`. `slsqp` raises `ValueError` containing `piecewise` when `surface_kind` is `piecewise_constant`. `trust_constr` is the same module without a call-count claim. Scalar `optimize_inputs` only. `method="auto"` is unchanged. Tests in `tests/test_optimize/test_solver_scipy_local.py`.
**Owns:** py_optimize/solvers/scipy_local.py, py_optimize/optimize.py, tests/test_optimize/test_solver_scipy_local.py
**Sync implications:** none.
**Verification:** `planning/20261110-py-optimize-ml/ac_checks/ac08_slsqp.py`
**Depends on:** C-5
**Risk if wrong:** a local basin on a multimodal GAM. `auto` remains differential evolution, so existing callers do not change.

### C-2: Add `OptimizeResult.augment()` as a view of history
Fitness: 15.7 (F1=1→1.2; F2=4→4.8; F3=5→5.0; F4=4→3.2; blast 0→-0; gap 0→-0; realised 1→+1.5)  |  Axes: F4 primary
Confidence: 0.85  |  Evidence: strong — `history` already has one row per candidate and there is no `augment` method
Blast radius: 0  |  Realised risk: 1 — `tidy` and `glance` exist and `augment` does not
**Problem:** Results have no row-per-candidate broom verb.
**Change:** `py_optimize/result.py` gains `augment()`. Columns `.eval`, decision columns, `.pred`, `.objective`, `.violation`, `.feasible`, remaining history columns, `.best`. Tests in `tests/test_optimize/test_result_augment.py`.
**Owns:** py_optimize/result.py, tests/test_optimize/test_result_augment.py
**Sync implications:** none.
**Verification:** `planning/20261110-py-optimize-ml/ac_checks/ac02_augment.py`
**Depends on:** none
**Risk if wrong:** column names churn. The spec pins them.

### C-3: Forward risk-objective arguments through the MCP tool
Fitness: 12.8 (F1=1→1.2; F2=3→3.6; F3=3→3.0; F4=5→4.0; blast 1→-2; gap 0→-0; realised 2→+3.0)  |  Axes: F4 primary
Confidence: 0.80  |  Evidence: strong — `py_mcp/tools/optimize.py` contains none of `quantile`, `roll_forward`, `conf_level`
Blast radius: 1  |  Realised risk: 2 — `objective="cvar"` is rejected by the tool while `risk_score` implements it
**Problem:** MCP exposes four method names and three objectives.
**Change:** `py_mcp/tools/optimize.py` gains `quantile`, `alpha`, `conf_level`, `roll_forward`, accepts the new solver names, and a `list_optimize_engines` tool. Tests in `tests/test_mcp/test_optimize_tool.py`.
**Owns:** py_mcp/tools/optimize.py, tests/test_mcp/test_optimize_tool.py
**Sync implications:** none. `react-dashboard/` stays untouched.
**Verification:** `planning/20261110-py-optimize-ml/ac_checks/ac10_mcp.py`
**Depends on:** C-1, C-7
**Risk if wrong:** MCP schema churn for agents. The parameters are optional and default to today's behaviour.

### C-4: Add tree and GAM coverage tests
Fitness: 12.5 (F1=2→2.4; F2=4→4.8; F3=3→3.0; F4=1→0.8; blast 0→-0; gap 0→-0; realised 1→+1.5)  |  Axes: F2 primary
Confidence: 0.90  |  Evidence: strong — no tree or GAM test under `tests/test_optimize/`, and the probe shows the calls already succeed
Blast radius: 0  |  Realised risk: 1 — nothing locks this behaviour
**Problem:** The models the user named are untested in this package.
**Change:** `tests/test_optimize/test_tree_models.py` and `tests/test_optimize/test_gam_models.py`. The GAM test pins `adjust_deg_free` and skips without pygam. The files are absent, so the check fails today.
**Owns:** tests/test_optimize/test_tree_models.py, tests/test_optimize/test_gam_models.py
**Sync implications:** none.
**Verification:** `ac12_coverage.py`
**Depends on:** none
**Risk if wrong:** slower tests. The fits in the probe were small.

### C-5: Add a solver registry and `surface_kind`
Fitness: 11.6 (F1=2→2.4; F2=4→4.8; F3=4→4.0; F4=3→2.4; blast 1→-2; gap 0→-0; realised 0→+0)  |  Axes: F2 primary
Confidence: 0.80  |  Evidence: strong — `_METHODS` is a tuple in `optimize.py` and again in `nested.py`, and model type is readable on the fit
Blast radius: 1  |  Realised risk: 0 — no defect today
**Problem:** Applicability of a solver is implicit, so a gradient method can report success on a flat tree.
**Change:** `py_optimize/engines.py` with `list_engines()` and `surface_kind(fit)`. Tests in `tests/test_optimize/test_engines.py`.
**Owns:** py_optimize/engines.py, tests/test_optimize/test_engines.py
**Sync implications:** none.
**Verification:** `ac01_engines_registry.py`, `ac07_surface_kind.py`
**Depends on:** none
**Risk if wrong:** a mislabelled surface refuses a legal solver. The refusal fails closed.

### C-6: Add `opt_spec()` over the four entry points
Fitness: 11.0 (F1=1→1.2; F2=4→4.8; F3=4→4.0; F4=5→4.0; blast 1→-2; gap 1→-1; realised 0→+0)  |  Axes: F4 primary
Confidence: 0.75  |  Evidence: moderate — signatures and return type were read; a grammar prototype was not executed
Blast radius: 1  |  Realised risk: 0 — new surface
**Problem:** Objectives, constraints and the solver are separate arguments with no chain a recipes user can read.
**Change:** `py_optimize/grammar.py`, a mutable `OptSpec` whose verbs return `self`, exported from `py_optimize/__init__.py`. `fit()` returns `OptimizeResult`. Tests in `tests/test_optimize/test_grammar.py`.
**Owns:** py_optimize/grammar.py, py_optimize/__init__.py, tests/test_optimize/test_grammar.py
**Sync implications:** none.
**Verification:** `ac03_builder.py`, `ac04_parity_inputs.py`, `ac05_parity_routes.py`, `ac06_refusals.py`
**Depends on:** C-5
**Risk if wrong:** a second caller drifts from the function it wraps. Frame equality against the direct call is the check.

### C-7: Add an opt-in `tree_milp` engine that reports `predict()`
Fitness: 11.0 (F1=3→3.6; F2=4→4.8; F3=3→3.0; F4=2→1.6; blast 2→-4; gap 1→-1; realised 2→+3.0)  |  Axes: F1 primary
Confidence: 0.55  |  Evidence: strong for one decision tree's leaf oracle; the ensemble encoding was not shown to match `predict()`
Blast radius: 2  |  Realised risk: 2 — five-variable DE reports `converged=False` on a plateau the other solvers also found, and SLSQP cannot move on a tree
**Problem:** Piecewise-constant fits have no gradient, and the heuristic cannot certify a cell.
**Change:** `py_optimize/solvers/tree_milp.py` using `scipy.optimize.milp`, routed from `py_optimize/optimize.py` for scalar search only. Interior point, `predicted` from `fit.predict()`. Refuses CatBoost, transformed columns, callables, `target`, and path or shared or desirability calls. Tests in `tests/test_optimize/test_solver_tree_milp.py`.
**Owns:** py_optimize/solvers/tree_milp.py, py_optimize/optimize.py, tests/test_optimize/test_solver_tree_milp.py
**Sync implications:** none.
**Verification:** `ac09_tree_milp.py`
**Depends on:** C-5, C-1
**Risk if wrong:** `converged=True` on a point `predict()` does not score as the MILP did. The check compares the two.

### C-8: Keep `_polish` and the differential-evolution budget
Fitness: 11.0 (F1=0→0; F2=5→6.0; F3=5→5.0; F4=0→0; blast 0→-0; gap 0→-0; realised 0→+0)  |  Axes: F3 primary
Confidence: 0.80  |  Evidence: strong — L-BFGS-B is 3 evaluations on trees; the five-variable quality tie says the generation cap is not a quality defect on that surface
Blast radius: 0  |  Realised risk: 0
**Problem:** The prior said the polish wastes the budget.
**Change:** None.
**Verification:** the existing optimise tests stay green.
**Depends on:** none
**Risk if wrong:** about 40 Nelder-Mead evaluations remain on tree runs.

### C-9: Leave `method="auto"` on its current route
Fitness: 10.0 (F1=0→0; F2=5→6.0; F3=4→4.0; F4=0→0; blast 0→-0; gap 0→-0; realised 0→+0)  |  Axes: F2 primary
Confidence: 0.80  |  Evidence: strong — `auto` on every probe returned `differential_evolution+polish` for non-linear fits
Blast radius: 0  |  Realised risk: 0
**Problem:** Selecting `tree_milp` or `slsqp` automatically would change results current callers already store.
**Change:** None.
**Verification:** AC-9 asserts `auto` stays `differential_evolution+polish` on a tree.
**Depends on:** none
**Risk if wrong:** tree users keep a heuristic until they ask for `tree_milp`.

### C-10: Add no Optuna, CMA-ES, Pyomo, OMLT or scikit-optimize engine
Fitness: 8.8 (F1=0→0; F2=4→4.8; F3=5→5.0; F4=0→0; blast 0→-0; gap 1→-1; realised 0→+0)  |  Axes: F3 primary
Confidence: 0.75  |  Evidence: strong for the Optuna and CMA-ES tie; moderate for Pyomo, which was read from install docs and not imported
Blast radius: 0  |  Realised risk: 0
**Problem:** The brief asked whether those families belong in the library.
**Change:** None.
**Verification:** `pyproject.toml` has no new extra, and `import py_optimize` stays free of those modules.
**Depends on:** none
**Risk if wrong:** a user who wants a native categorical Bayesian search does not get one here.

### C-11: Document the grammar, the two SciPy engines and the Pyomo refusal
Fitness: 8.3 (F1=0→0; F2=3→3.6; F3=2→2.0; F4=4→3.2; blast 1→-2; gap 0→-0; realised 1→+1.5)  |  Axes: F4 primary
Confidence: 0.80  |  Evidence: strong — none of the three optimisation docs contain `opt_spec`
Blast radius: 1  |  Realised risk: 1 — the design doc lists four methods
**Problem:** After the engines land, the design doc would be wrong.
**Change:** `docs/design/optimisation.md`, `docs/api/optimisation.rst`, `docs/user_guide/optimisation.rst`, and the `CLAUDE.md` py_optimize row.
**Owns:** docs/design/optimisation.md, docs/api/optimisation.rst, docs/user_guide/optimisation.rst, CLAUDE.md
**Sync implications:** none.
**Verification:** `ac11_docs.py`
**Depends on:** C-3, C-6
**Risk if wrong:** the docs describe an engine the code does not ship. They land last.

## §3 Culled candidates
| Candidate | Fitness | Why culled |
|---|---|---|
| Put `tree_milp` on `method="auto"` | 6.4 | changes existing tree results; kept as C-9 |
| CMA-ES optional extra | 6.1 | tied DE at 7.895; a new extra for a tie fails F3 |
| Optuna TPE engine | 5.4 | same tie, plus SQLAlchemy and a v5 constraint-API change |
| Skip Nelder-Mead on piecewise-constant fits | 4.2 | would change current tree results for a step that sometimes moves |
| Scale DE generations with dimension | 1.0 | changes every existing caller and the documented budget contract |
| trust-constr as its own call-count win | 3.5 | 135 calls against SLSQP's 22 on the same GAM; kept inside C-1 without that claim |
| Pyomo + Ipopt engine | -2.0 | solver binary is not installed with Pyomo; grey-box duplicates SLSQP |
| OMLT tree formulation | 0.5 | Pyomo plus an external MIP solver for a model SciPy `milp` can express |
| scikit-optimize GP | 1.2 | upstream archived February 2024; not measured, and not needed for the tie |
| Fix GAM default `n_splines` | n/a | `py_parsnip` resolver, out of scope; the bound-trap claim was not reproduced |
| Grammar returns a wrapper instead of `OptimizeResult` | 7.0 | a second result type duplicates `tidy` / `glance` |

## §4 Calibration statement
Strong, because it was executed: the two-variable probe, the five-variable tie, the GAM call counts, the leaf-box oracle, the failed MILP readback, the XGBoost feature names, and the MCP source check. Moderate: P4 and P5, and the Pyomo half of C-10. Not verified: Python 3.10, the full `pytest tests/` suite, a correct ensemble MILP, and CatBoost's tree layout. The least-confident survivor is C-7. The priors were not all supported. P1, P2 and P3 fell. P5 rose on a reading, not on a prototype. H2's quality-starvation claim fell.

## Falsifiers
| Claim | Falsified if |
|---|---|
| P2 posterior 0.35 | a correct `tree_milp` readback beats DE by more than `1e-3` on the decision-tree oracle in AC-9 |
| P3 posterior 0.20 | Optuna TPE beats DE by more than 0.05 on the five-variable surface over ten seeds |
| P5 posterior 0.80 | any grammar route fails `assert_frame_equal` against its direct call |
| C-1 call-count claim | SLSQP on the AC-8 GAM uses more than one quarter of DE's `n_evals` |
| H4 posterior 0.90 | an xgboost workflow fit of `y ~ x + z` has no `Intercept` in `get_booster().feature_names` |

## Generations
Gen 0 seeded 16 candidates: prior-driven (polish skip, MILP, Optuna, Pyomo, grammar), contract-driven (registry, augment, auto unchanged, budget unchanged), lineage-driven (the other machine's CMA extra and its 0.64 MILP gap, both dropped after this machine's tie and failed encoding), absence-driven (MCP parameters, coverage tests, docs). Median fitness was about 8. Culled below the median except the F3 omissions C-8 and C-10, which the diversity floor keeps.
Gen 1 narrowed C-1 so trust-constr does not carry a call-count claim, and narrowed C-7 so the oracle is a leaf interior rather than the other machine's unreproduced margin.
Gen 2 crossed the grammar with the registry (C-6 depends on C-5) and crossed `tree_milp` with the SLSQP refusal (both are scalar-only and opt-in). No later candidate outscored C-1. Stop.
