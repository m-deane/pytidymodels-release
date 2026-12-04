# Phase gate packet — spec → plan

Artifact: `planning/20261110-py-optimize-ml/spec.md`
Status: DRAFT
Baseline: `ccf0e2ef2f126056f8cf85aaddfe2f3d2dc0a4ba`
Branch: `cursor/py-optimize-ml-spec-3242`
Autonomy: `review only`. The spec gate is not auto-advanced.

## Summary: spec artifact

- **Commits to**: a mutable `opt_spec()` that delegates to the four existing optimisers, an `augment()` view of history, a solver registry, SciPy `slsqp` and `trust_constr` for smooth fits, an opt-in `tree_milp`, tree and GAM tests, MCP risk-objective arguments, and the matching docs.
- **Out of scope**: refitting, changing `method="auto"` or the differential-evolution budget, Optuna, scikit-optimize, CMA-ES, Pyomo, Ipopt, OMLT, a new `pyproject.toml` extra, CatBoost inside `tree_milp`, GAM default smoothing, new MCP desirability or shared tools, and `react-dashboard/`.
- **Risks / open questions**: the ensemble tree encoding has not yet matched `predict()`, the leaf cap and time limit are unmeasured proposals, and Python 3.10 plus the full test suite were not run on this machine.
- **Next phase starts with**: a plan that schedules AC-1, AC-2 and AC-12 together, then runs the grammar chain and the later shared-file criteria one after another.

## Decisions encoded in the draft

Answering **approved** accepts all ten. A different answer is **update** before any code.

1. Keep the "No Pyomo, Gurobi, or other commercial solver" sentence.
2. Add no optional dependency group. `pyproject.toml` stays unchanged.
3. Defer Optuna, scikit-optimize, CMA-ES and OMLT.
4. Leave `method="auto"` on its current route.
5. `augment()` columns are `.eval`, the decision columns, `.pred`, `.objective`, `.violation`, `.feasible`, then `.best`.
6. `OptSpec` is mutable and each verb returns the same object. `fit()` returns `OptimizeResult`.
7. `tree_milp` covers `decision_tree`, xgboost, lightgbm, `rand_forest`, `extra_trees` and `bag_tree`, scalar only, and refuses CatBoost. Proposed, unmeasured limits: 8,000 leaves and 30 seconds.
8. Do not change GAM defaults in `py_parsnip`, and do not open a GitHub issue.
9. MCP gains `quantile`, `alpha`, `conf_level`, `roll_forward` and `list_optimize_engines` only.
10. Ship `trust_constr` beside `slsqp` with no call-count bar.

## Report

- Acceptance criteria: 12. Every check exits 1 on this baseline (`ac_falsification.txt`).
- Wave plan: W1 is AC-1, AC-2 and AC-12 in parallel, then AC-3 through AC-6 in order. W2 is AC-7. W3 is AC-8 then AC-9. W4 is AC-10 then AC-11. `/sprint` is only for the opening trio.
- Research verdicts: include SciPy SLSQP and trust-constr; include opt-in tree MILP; defer Optuna, scikit-optimize, Pyomo+Ipopt, CMA-ES, differential-evolution retuning, and OMLT.
- Evo-review winner: C-1, add SciPy `slsqp` and `trust_constr` for smooth fits.
- GEPA winner wording: `sprint-prompt-winner.md`. Not promoted.

**Phase gate: spec → plan**

Before approving, consider:
1. **What's missing?** — Is anything assumed but not stated? Any edge cases not covered?
2. **What's ambiguous?** — Are there terms or requirements that could be interpreted differently?
3. **What's risky?** — What's the highest-risk element that could derail the next phase?

Options:
- **approved** — proceed to next phase
- **clarify [question]** — answer this question before proceeding
- **update [section]** — modify a specific section of the artifact
- **hold** — stop; do not advance (work can resume later with `/run-phase-gate spec plan`)
