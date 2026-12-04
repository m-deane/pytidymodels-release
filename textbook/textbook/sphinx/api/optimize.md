# py-optimize

`py_optimize` searches decision-variable values inside bounds and constraints by calling `predict` on a stored fit. `OptSpec.fit()` does not fit or refit the model. The verb walkthrough is [The opt_spec verb API](../../chapters/99-the-opt-spec-verb-api.md). This page records the signatures and one runnable search per scalar engine.

## Public names

- `optimize_inputs` `(fit: 'Any', baseline: 'Any', decision_vars: 'Dict[str, Any]', objective: 'str' = 'maximize', target: 'Optional[float]' = None, constraints: 'Any' = None, fixed: 'Optional[Dict[str, Any]]' = None, method: 'str' = 'auto', n_starts: 'int' = 8, max_evals: 'int' = 200, seed: 'Optional[int]' = None, group: 'Any' = None, expected_signs: 'Optional[Dict[str, Any]]' = None, _score_fn: 'Optional[ScoreFn]' = None) -> 'OptimizeResult'` — Search ''decision_vars'' on a fitted workflow without refitting it.

- `optimize_desirability` `(fits: 'Dict[str, Any]', desirabilities: 'Dict[str, Dict[str, Any]]', baseline: 'Any' = None, decision_vars: 'Optional[Dict[str, Any]]' = None, weights: 'Optional[Dict[str, float]]' = None, constraints: 'Any' = None, fixed: 'Optional[Dict[str, Any]]' = None, method: 'str' = 'auto', n_starts: 'int' = 8, max_evals: 'int' = 200, seed: 'Optional[int]' = None, group: 'Any' = None, expected_signs: 'Optional[Dict[str, Any]]' = None, new_data: 'Any' = None, reduce: 'str' = 'mean', scorer: 'Any' = 'predict', roll_forward: 'Any' = False, history: 'Any' = None) -> 'OptimizeResult'` — Maximise the weighted geometric mean of one desirability ramp per fit.

- `OptimizeResult` `(best_inputs: 'Dict[str, Any]', predicted: 'float', baseline_predicted: 'float', improvement: 'float', history: 'pd.DataFrame', n_evals: 'int', converged: 'bool', method: 'str', warnings: 'List[str]', sign_check: 'pd.DataFrame', by_group: 'Optional[pd.DataFrame]' = None, best_path: 'Optional[pd.DataFrame]' = None, solver_success: 'bool' = True, responses: 'Optional[Dict[str, float]]' = None, baseline_inputs: 'Optional[Dict[str, Any]]' = None, path_predictions: 'Optional[pd.DataFrame]' = None) -> None` — Best decision-variable assignment and the search that produced it.

- `optimize_path` `(fit: 'Any', new_data: 'Any', decision_vars: 'Dict[str, Any]', objective: 'str' = 'maximize', reduce: 'str' = 'sum', target: 'Optional[float]' = None, constraints: 'Any' = None, fixed: 'Optional[Dict[str, Any]]' = None, method: 'str' = 'auto', n_starts: 'int' = 8, max_evals: 'int' = 200, seed: 'Optional[int]' = None, group: 'Any' = None, expected_signs: 'Optional[Dict[str, Any]]' = None, scorer: 'str' = 'predict', roll_forward: 'bool' = False, quantile: 'Optional[float]' = None, alpha: 'Optional[float]' = None, conf_level: 'Optional[float]' = None, history: 'Optional[pd.DataFrame]' = None) -> 'OptimizeResult'` — Search a decision path across ''new_data'' without refitting ''fit''.

- `optimize_shared` `(fit: 'Any', baseline: 'Any', decision_vars: 'Dict[str, Any]', shared_constraints: 'Any', objective: 'str' = 'maximize', target: 'Optional[float]' = None, constraints: 'Any' = None, fixed: 'Optional[Dict[str, Any]]' = None, method: 'str' = 'auto', n_starts: 'int' = 8, max_evals: 'int' = 200, seed: 'Optional[int]' = None, expected_signs: 'Optional[Dict[str, Any]]' = None) -> 'OptimizeResult'` — Search nested groups under one shared budget without refitting.

- `OptSpec` `(model: 'Any', baseline: 'Any' = None, decision_vars: 'Optional[Mapping[str, Any]]' = None, new_data: 'Any' = None, objective: 'str' = 'maximize', target: 'Optional[float]' = None, constraints: 'Tuple[Mapping[str, Any], ...]' = (), shared_constraints: 'Tuple[Mapping[str, Any], ...]' = (), desirabilities: 'Optional[Mapping[str, Any]]' = None, fits: 'Optional[Mapping[str, Any]]' = None, engine: 'str' = 'auto', seed: 'Optional[int]' = None, max_evals: 'Optional[int]' = None, n_starts: 'Optional[int]' = None, args: 'Mapping[str, Any]' = <factory>) -> None` — Immutable search specification.

- `opt_spec` `(fit: 'Any', *, baseline: 'Any' = None, decision_vars: 'Optional[Mapping[str, Any]]' = None, new_data: 'Any' = None) -> 'OptSpec'` — Start a search specification for ''fit''.

## Result readers and the grammar

`tidy` is baseline against recommended. `glance` is one row (`method`, predictions, `n_evals`, `converged`, `solver_success`, `n_warnings`). `augment` is one row per candidate with `.best`. `path_table` is the horizon and raises `ValueError` when `best_path` is unset.

`add_decision(name, bounds)` adds one lever. `set_args` carries `group`, `fixed`, `expected_signs`, `reduce`, `weights`, `scorer`, `roll_forward`, `history`, `quantile`, `alpha` and `conf_level`. `surface_kind` and `list_engines` live in `py_optimize.engines` and are not in `__all__`.

## Engines

`set_engine` accepts `slsqp`, `optuna`, `cma` and `tree_milp` (plus the other registered solvers). `slsqp` is a local SciPy solver and refuses a piecewise-constant model such as a tree. `tree_milp` is the exact mixed-integer encoding for a single decision tree. `optuna` and `cma` are in the `optimize` extra.

## Checked example

```python
import numpy as np
import pandas as pd
from py_parsnip import decision_tree, linear_reg
from py_optimize import opt_spec
from py_workflows import workflow

rng = np.random.default_rng(1)
frame = pd.DataFrame({"x": rng.normal(size=40), "z": rng.normal(size=40)})
frame["y"] = 3 + 2 * frame["x"] - frame["z"] + rng.normal(scale=0.2, size=40)
linear = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
tree = (
    workflow()
    .add_formula("y ~ x + z")
    .add_model(decision_tree(tree_depth=3, min_n=5))
    .fit(frame)
)

def search(fit, engine):
    result = (
        opt_spec(
            fit,
            baseline={"x": 0.0, "z": 0.0},
            decision_vars={"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        )
        .set_objective("maximize")
        .set_engine(engine, seed=1, max_evals=20)
        .fit()
    )
    assert result.method == engine
    assert isinstance(result.predicted, float)
    return result

search(linear, "slsqp")
search(linear, "optuna")
search(linear, "cma")
search(tree, "tree_milp")
```

## December 2026

`decision_stability` lives in `py_optimize.decision_stability`. `to_frame`, `result_summary` and `decision_note` live in `py_optimize.result_access`. They are not on `py_optimize.__all__`. `to_frame` adds `delta`. `result_summary` adds `baseline_inputs`. `decision_note` is one paragraph. Chapter 131 runs them.
