# Prescriptive optimisation

Optimise decision inputs over a model that is already fitted. The search never
refits that model. `fit.predict()`, and `fit.forecast()` when the scorer is
`"forecast"`, apply the preprocessor learned on the training rows.

This document is the design for the `py_optimize` package. The core search
(continuous, integer, and categorical decisions, linear and callable
constraints, per-group nested fits, outcome-derived guards) is the library
surface. Exact linear solutions, expected-sign checks, and multi-response
desirability are part of the same design and are called from
`optimize_inputs` / `optimize_desirability`. A future exogenous path is
`optimize_path`, under Time-series limits.

## Problem

What-if scoring and sensitivity analysis move inputs and report how the
prediction changes. They do not search. Prescriptive optimisation picks values
of a few decision columns, inside bounds and constraints, that improve a
prediction from a stored fit relative to a baseline row.

The evaluation loop is the same one the What-If route uses: build one row,
call `predict()`, read `.pred`. Recipes, formulas, and `I()` terms are applied
inside that call. The optimiser does not reimplement them. A horizon search
states the same problem on the rows of `new_data`.

## API

```python
optimize_inputs(
    fit,
    baseline,
    decision_vars,
    objective="maximize",
    target=None,
    constraints=None,
    fixed=None,
    method="auto",
    n_starts=8,
    max_evals=200,
    seed=None,
    group=None,
    expected_signs=None,
) -> OptimizeResult
```

`baseline` is one row (`dict` or a one-row `DataFrame`) holding every column
the fit needs that is not a decision variable. `decision_vars` maps a raw
input column to one of:

- `(low, high)` continuous bounds
- `(low, high, "integer")` or `{"low": low, "high": high, "type": "integer"}`
- a list of categorical levels, for example `[0, 1]` or `["east", "west"]`

A list is always a set of levels, including a list of numbers. A tuple of two
numbers is a continuous interval.

`fixed` holds extra columns constant and overrides `baseline`. A name that
appears in both `fixed` and `decision_vars` is an error.

`OptimizeResult` carries `best_inputs`, `predicted`, `baseline_predicted`,
`improvement`, `history` (one row per scored candidate; the exact path logs
only the baseline and the solution, and its slope probes are not logged),
`n_evals` (the length of `history`), `converged`, `solver_success`, `method`,
`warnings`, and `sign_check`. A nested fit optimised for every group also sets
`by_group`, a tidy frame with one row per group and decision variable. On that
stacked result `predicted`, `baseline_predicted` and `improvement` are NaN
(`None` in `to_dict()`), because a mean of per-group outcomes mixes units;
read each group's values from `by_group`, or pass `group=` for one group.
`improvement` is the gain in the objective: higher means better for
maximize, minimize, and target-matching.

`optimize_desirability(fits, desirabilities, ...)` maximises the weighted
geometric mean of Derringer-Suich ramps, one ramp per fitted response, using
`py_recipes.selection.derringer_desirability`. A response with
desirability 0 makes the composite 0. `history` carries one `pred_<response>`
column per fit, and the result's `responses` field holds each response's
prediction at `best_inputs` (reduced over the horizon on a path search), so
the composite can be read back as the responses that made it. `predicted`
stays the composite.

The same `seed` repeats the same `best_inputs`. `max_evals` is the target
evaluation budget (population times generations), not a hard interrupt inside a
generation. The baseline row, the initial population and the local polish are
evaluated on top of it. When discrete levels are enumerated, each combination
gets `max(n_starts, max_evals // n_combinations)` and its own polish.

## Objectives

| `objective` | Search maximises | `target` |
|---|---|---|
| `"maximize"` | predicted outcome | ignored |
| `"minimize"` | negative predicted outcome | ignored |
| `"target"` | negative absolute distance to `target` | required |

Desirability is a separate entry point, not a fourth string, because it scores
several fits at once.

## Constraints

A linear constraint is a dict `{"coef": {column: weight, ...}, "lb": ..., "ub": ...}`.
At least one of `lb` and `ub` is set. Coefficients may name decision columns
or columns held at the baseline. The row is feasible when `lb <= coef · x <= ub`.

A callable constraint is `g(row) <= 0`, where `row` is the candidate dict of
raw columns. Callables are enforced with a penalty inside the search and by
rejecting infeasible history rows when a feasible row was evaluated. A
callable that returns a non-finite value counts as a violation of 1e6; one that
raises stops the run with its own exception. Bounds
are enforced by projection, so a returned numeric decision lies inside its
interval and a categorical decision is one of its levels.

`method="auto"` uses an exact linear program only when every constraint is
linear (no callables) and the prediction is affine in the decision variables.
Otherwise the penalty search is used.

`parse_constraints` returns `(linear, callables)`. A ramp or cumulative dict
has no `"coef"`, so that helper raises on it. Those dicts belong to
`parse_path_constraints`. See Time-series limits.

## Algorithms

`method="auto"` chooses:

1. **Tree MILP.** A scalar `optimize_inputs` search whose fit is an eligible
   tree, whose decision columns are untransformed model features, with no
   categorical decision and no callable constraint, and whose objective is
   maximize or minimize. `method`
   is `"tree_milp"`. See Solvers. A fit that is not that tree stays on the
   route below, the same `auto` result as before this engine existed.
2. **Monotone bound.** One continuous decision variable, no constraint, and an
   expected sign of `+1` or `-1`. The sign is the direction in which the
   outcome moves when the input moves. Maximize with `+1` (or minimize with
   `-1`) returns the upper bound; the opposite pairing returns the lower
   bound. `method` is `"monotone_bound"`. The fit is probed at the lower
   bound, the midpoint and the upper bound first. If any step runs against
   the declared sign, the shortcut is skipped, a warning gives the three
   predictions, and the search below runs instead. With more than one free
   variable, or any constraint, the sign is not used as a shortcut.
3. **Exact linear program.** The fit is `linear_reg`, there are no callable
   constraints, the objective is minimize or maximize, and finite differences
   of `predict()` at two interior points agree. The prediction is treated as
   `intercept + slope · x` in the raw decision columns (recipes that are
   affine, such as center, scale, and normalize, keep the slope constant;
   `I(x**2)`, products of two free variables, and `step_log` do not).
   Continuous problems go to `scipy.optimize.linprog` (`highs`). Integer
   decisions go to `scipy.optimize.milp` when SciPy is at least 1.9; older
   SciPy keeps the heuristic and records a warning. Categorical levels up to
   the enumeration cap are enumerated and the linear program is solved inside
   each combination. `method` is `"linprog"` or `"milp"`.
4. **Heuristic.** `scipy.optimize.differential_evolution`, then a local
   polish. Integer coordinates use the `integrality` argument when SciPy is
   at least 1.9; otherwise they are rounded after every evaluation.
   Categorical variables are enumerated when the Cartesian product is at most
   32 and the remaining coordinates are searched inside each combination.
   Larger products are encoded as integer indexes inside the same evolution.
   The polish is L-BFGS-B on the continuous coordinates (it honours bounds,
   including a linear objective whose optimum sits on a vertex). If that
   polish fails, Nelder-Mead runs on the continuous coordinates with the
   same box projection. `method` is `"differential_evolution+polish"`,
   `"enumeration"`, or `"enumeration+differential_evolution+polish"`.
   `method="differential_evolution"` forces this path so tests can compare it
   with the exact solver.

The point returned is the best feasible row in the evaluation history. The
baseline row is always evaluated, so a feasible baseline cannot be replaced
by an infeasible candidate. When no evaluated row is feasible, the returned
row is the least violating one. `converged` is true when the returned row is
feasible and the objective criterion is met. For `objective="target"` the
criterion is a prediction within `py_optimize.search.TARGET_TOLERANCE` (1e-6,
relative to `max(1, |target|)`) of the target, whatever the solver reported.
For every other objective it is the solver's success: `solver_success`, which
is true when the solver reported success (for enumeration plus differential
evolution, every inner evolution reported success), the search was a finite
enumeration, or a monotone bound or exact program was applied.
`solver_success` is exposed on its own because a run can hit its target while
the solver reports that it ran out of budget.

`warnings` also flags inputs that change what the numbers mean: a baseline
lever value outside its bounds or levels (it is projected before scoring), a
baseline row that breaks a constraint, a decision or `fixed` column that is not
in the fit's training data, a numeric decision bound that reaches outside the
training range of that column by more than 5% of the observed range (the model
extrapolates there), candidate rows
`predict()` could not score, a declared sign that the fit contradicts (the
monotone shortcut is skipped), and expected signs that name unknown columns
or cover no decision variable. When the exact path
declines for a known reason (a lever with one allowed value, an infeasible
linear program, a row `predict()` cannot score), its note replaces the generic
not-affine warning.

SciPy is a core dependency (`scipy>=1.8`) and remains the core solver
dependency. `linprog` is available at that floor. `integrality` and `milp`
require SciPy 1.9 and are guarded at runtime. No commercial solver is used.
The only optional solvers are cma and optuna, in the `[optimize]` extra.
They are imported lazily. `import py_optimize` does not import them. A
missing extra raises `ImportError` naming `[optimize]`.

### Solvers

`list_engines()` names every solver: `auto`, `differential_evolution`,
`linprog`, `milp`, `slsqp`, `trust_constr`, `tree_milp`, `optuna`, and
`cma`.

`slsqp` and `trust_constr` are SciPy local solvers for a scalar
`optimize_inputs` search. `slsqp` on a piecewise-constant fit raises
`ValueError` containing `piecewise`, because a finite-difference step inside
a flat cell has a zero gradient. `trust_constr` has no call-count claim.

`tree_milp` encodes an eligible tree with `scipy.optimize.milp` only.
Eligible fits are `decision_tree`, `rand_forest`, `extra_trees`, `bag_tree`,
and `boost_tree` with xgboost, lightgbm, or catboost, and only when every
decision column is an untransformed model feature. `Intercept` is not a
decision. The returned point lies inside the chosen cell, and `predicted`
is `fit.predict()` of that point. A transformed column, a callable
constraint, `objective="target"`, a categorical decision, and any non-scalar
entry point are refused. HistGradientBoosting is not encoded. More than
20,000 leaves, or a solve that does not finish within 30 seconds, raises
`ValueError`. That cap is enforced for an explicit `method="tree_milp"` and
under `method="auto"` when the fit is a supported tree: `auto` selects
`tree_milp` there, and crossing either limit raises rather than falling
through to the heuristic.

`optuna` is Optuna TPE and `cma` is CMA-ES. Both are scalar
`optimize_inputs` engines. The only optional solvers are cma and optuna.

### Builder

`opt_spec(fit, baseline=..., decision_vars=..., new_data=None)` returns a
frozen `OptSpec`. `set_objective`, `add_constraint`, and `set_engine` each
return a new `OptSpec`. `set_engine` chooses the solver. It does not change
the model engine on the stored fit. `fit()` returns the existing
`OptimizeResult` and does not refit the stored model.

```python
result = (
    opt_spec(fit, baseline=row, decision_vars={"price": (5, 15)})
    .set_objective("maximize")
    .add_constraint({"coef": {"price": 1}, "ub": 12})
    .set_engine("slsqp", seed=1, max_evals=40)
    .fit()
)
result.tidy()
result.glance()
result.augment()
```

`set_objective("desirability", desirabilities=, fits=)` calls
`optimize_desirability`. A constraint added with `shared=True` calls
`optimize_shared`. `new_data=` calls `optimize_path`. Otherwise the call is
`optimize_inputs`. `seed`, `max_evals`, and `n_starts` on `set_engine` are
forwarded. `augment()` is one row per history row.

## Recipes and derived features

Candidates are raw rows. `fit.predict()` applies the fitted formula or
recipe, including lags that need training history (the workflow already
prepends that history). The optimiser does not read baked column names and
does not try to invert a transform.

A decision variable that is the outcome raises `ValueError`. A decision
variable whose name is `{outcome}_lag_{k}` or `{outcome}_lag{k}`, when a lag
step was prepared on the outcome, raises:

```text
ValueError: 'sales_lag1' is derived from the outcome and cannot be a decision variable
```

That blocks using a lag of the target as a lever. Lags of predictors are
ordinary inputs: they are fixed by the baseline history unless the caller
puts the raw predictor in `decision_vars`.

## Per-group fits

`NestedWorkflowFit` holds one `WorkflowFit` per group. `group="A"` optimises
that group's fit and returns one `OptimizeResult`. `group=None` optimises
every group with the same budget and seed and returns an `OptimizeResult`
whose `by_group` frame is tidy: `group`, `variable`, `value`, `predicted`,
`baseline_predicted`, `improvement`. The top-line `predicted`,
`baseline_predicted` and `improvement` of that stacked result are NaN. The
group column is not sent to the per-group `predict()`.

`baseline`, `decision_vars` and `fixed` each accept either one shared value or
a `{group: value}` dict that names every fitted group, so each group can start
from its own baseline row and search its own bounds. A dict whose keys are not
all group names is read as an ordinary row or spec, and a keyed dict that
leaves a group out raises `ValueError`. `optimize_shared` still takes one
baseline and one set of bounds for all groups. `min_group_size` and `per_group_prep` are whatever
the fit was trained with; the optimiser does not refit or pool groups.

Passing `group` on a fit that is not nested raises `ValueError`.

## Time-series limits

Raw-path engines (`fit_raw` / `predict_raw`: ARIMA, Prophet, exponential
smoothing, and the other forecast specs) do not score an isolated feature
row. `optimize_inputs` raises `ValueError` for those fits. Default
`optimize_path(..., scorer="predict")` calls `assert_not_time_series` without
`allow_horizon`, so the same fits stay refused. A regression with lag
features of predictors is supported on one row, because `predict()` already
applies the recipe.

Horizon search chooses a future exogenous path (prices, promotions, cargoes)
across the rows of `new_data`. The stored model is never refitted.

```python
optimize_path(
    fit,
    new_data,
    decision_vars,
    objective="maximize",
    reduce="sum",
    target=None,
    constraints=None,
    fixed=None,
    method="auto",
    n_starts=8,
    max_evals=200,
    seed=None,
    group=None,
    expected_signs=None,
    scorer="predict",
    roll_forward=False,
    quantile=None,
    alpha=None,
    conf_level=None,
) -> OptimizeResult
```

`new_data` is the horizon template: one row per step, length `H`. `None`, an
empty frame, or a resolved horizon of 0 raises `ValueError` whose message
says the horizon must include at least one step.

`reduce` is `"sum"`, `"mean"`, or `"last"`. `scorer` is `"predict"` or
`"forecast"`. `quantile` and `alpha` feed `risk_score` when `objective` is
`"quantile"` or `"cvar"`, including when `scorer="forecast"` or
`roll_forward=True`. Those scorers return the reduced point path and its
prediction frame. `optimize_path` wraps minimize, target, quantile, and
CVaR from that frame. It does not treat the reduction as a higher-is-better
score. `conf_level` is forwarded to `make_forecast_score_fn`. `None` leaves
a point-only forecast on the point path. It is not passed to `fit.predict`.
`fixed`, `method`, `n_starts`, `max_evals`, `seed`, and `expected_signs`
keep the meaning they have on `optimize_inputs`.

A nested fit needs `group=`. Omitting `group` raises `ValueError`:
`optimize_path` does not stack groups, and shared budgets are not part of
this call. Pass `group=` to select one fitted group. `optimize_shared` is the
shared-budget entry point.

`OptimizeResult` is the same object `optimize_inputs` returns. A path search
sets `best_path`, a frame with one row per step. A scalar search leaves
`best_path` unset, and `to_dict` includes that key only when the frame is
present. The same `seed` repeats `best_inputs` and `best_path`.

### Path expansion

`expand_path_vars`, `encode_path`, and `decode_path` live on
`py_optimize.space`. They are importable from that module and are not in
`py_optimize.__all__`.

`expand_path_vars(decision_vars, horizon)` returns one `DecisionVar` per
column and step. `horizon` is an int `>= 1`. `horizon=1` matches
`parse_decision_vars` on names, kinds, bounds, and levels. `DecisionVar.step`
is 0-based (`Optional[int]`, default `None` on a scalar variable).
`DecisionVar.path_label` is `price[t=2]` when `step` is set, and the column
name otherwise. Order is column insertion order, then step, contiguous per
column. `{"bounds": spec}` unwraps a scalar spec at every step.

`encode_path(frame, variables)` encodes the frame into one vector. Row `i` is
step `i`. Vector order matches `variables`.

`decode_path(vector, variables, baseline=None, new_data=None)` builds the
horizon frame. `new_data` is a horizon-length template and keeps columns that
are not decisions. With no `new_data`, a one-row `baseline` is repeated. When
both are passed, `new_data` is the template.

Scalar `parse_decision_vars`, `encode_row`, `decode_vector`, `project_vector`,
and `search_bounds` stay valid. `decode_vector` keys by `DecisionVar.name`, so
an expanded path fed to `make_evaluator` or `optimize_variables` collapses one
column across steps (`price` at `t=0` and `t=2` become one dict entry). Build
each candidate with `decode_path`. A starting vector uses `encode_path`.
`project_vector` and `search_bounds` still apply to the flat vector.

`ScoreFn` is `Callable[[Dict[str, Any]], Tuple[float, float]]`: one row in,
`(score, reported_prediction)` out. Path scoring does not use that
row-shaped default evaluator.

### Ramp and cumulative constraints

`parse_constraints` still returns `(linear, callables)`. It raises on a ramp
or cumulative dict, because those dicts have no `"coef"`. `optimize_path`
splits a mixed `constraints=` list: `type` of `"ramp"` or `"cumulative"` goes
to `parse_path_constraints`; every other item goes to `parse_constraints`.
`parse_path_constraints` accepts only those two dicts. A linear dict or a
callable raises there.

- `{"type": "ramp", "column": ..., "max_delta": ...}` becomes
  `RampConstraint(column, max_delta)`: `|x[t] - x[t - 1]| <= max_delta`.
- `{"type": "cumulative", "column": ..., "ub": ...}` with optional `"lb"`
  becomes `CumulativeConstraint(column, lb, ub)`: `lb <= sum(column) <= ub`.
  Either bound may be unset. At least one is required.

`PathConstraint` is `Union[RampConstraint, CumulativeConstraint]`.
`path_violation(frame, linear, callables, path_constraints)` adds each row's
`violation(...)`, plus `sum_t max(0, |x[t] - x[t - 1]| - max_delta)`, plus
cumulative bound violations on the column sum. Zero means the path is feasible.

### Reducers and interval-aware scores

These helpers are importable from their modules and are not in
`py_optimize.__all__`.

`prediction_path(result)` in `py_optimize.predict` keeps the point column and
any `.pred_lower`, `.pred_upper`, `.conf_lo`, `.conf_hi`, and quantile columns
already on the frame (`.pred_quantile_*` or `.pred_q*`). It does not invent
missing interval columns. `prediction_value` and `predict_row` stay
point-only. `prediction_value` still reads the first row.

`score_horizon(frame, reduce="sum", column=None)` reduces with `"sum"`,
`"mean"`, or `"last"`. The default column is the one `prediction_value` would
read from the first row.

`horizon_score(predicted, objective="maximize", target=None, reduce="sum")`
in `py_optimize.search` reduces a point path, then wraps the total with
`objective_score`. Scalar `objective_score` still accepts only `"maximize"`,
`"minimize"`, and `"target"`. An unknown string such as `"nope"` still raises
`ValueError`.

`risk_score(frame, objective, quantile=None, alpha=None, reduce="mean")`
scores `"quantile"` or `"cvar"`.

`"quantile"` requires a matching quantile column. A missing column raises
`ValueError`. The score is `horizon_score` of that column under `"maximize"`
and `reduce` (default `"mean"`).

`"cvar"` requires `alpha` in `(0, 1]`. Omitting `alpha` raises. `"cvar"` is
not treated as maximize. The helper returns the CVaR value itself. A
higher-is-better search score is `objective_score(cvar, "minimize")`.

Distributional CVaR comes first. When any quantile column is present, CVaR is
the mean of the values in columns whose parsed levels are `<= alpha`, taken
over the path. Quantile columns that are all above `alpha` raise. Interval
columns are not a fallback while a quantile column is present. When no
quantile column is present and a lower interval column is (`.pred_lower` or
`.conf_lo`), lower-tail CVaR is the mean of that column over the path. An
interval frame with no lower bound raises. `py_optimize` does not invent the
bound. When neither quantile nor interval columns are present, CVaR is the
mean of the lowest `max(1, ceil(alpha * H))` point predictions on `.pred`.

### Scorers

Default `scorer="predict"` scores the stored `fit.predict` and still calls
`assert_not_time_series` without `allow_horizon`. `optimize_inputs` and
`scorer="predict"` both refuse raw-path engines.

`assert_not_time_series(fit, *, allow_horizon=False)` raises on `arima_reg`
and on any engine with `fit_raw` when `allow_horizon` is omitted or `False`.
`allow_horizon=True` does not raise.

`scorer="forecast"` imports `make_forecast_score_fn`. While that module is
absent the call raises `ValueError`: `scorer='forecast' needs
py_optimize.forecast_score.make_forecast_score_fn, which is not available
yet.` The helper, once present, writes the candidate path into future
exogenous `new_data` and calls
`fit.forecast(horizon=len(frame), new_data=frame, conf_level=...)` when that
method exists, otherwise `ForecastTable`. `optimize_path` calls it as
`make_forecast_score_fn(fit, new_data, reduce=reduce, conf_level=conf_level)`
and passes `allow_horizon=True`. One `forecast()` call covers the whole
candidate. The helper's `PathScore.frame` keeps the interval columns that
call returned, and the objective is applied to that frame.

`roll_forward=True` is taken ahead of `scorer="forecast"`. It calls
`make_roll_forward_score_fn(fit, new_data, reduce=reduce)` and passes
`allow_horizon=True`. The helper also accepts `outcome_col` and
`decision_names`. When `decision_names` is omitted, the levers are the path
columns other than the outcome and its lags. At each step it applies that
step's decisions, copies outcome lags from the previous step's prediction
(history on the first step), and calls the stored `fit.predict`. It never
refits. An outcome lag is still not a searchable lever. If the helper cannot
be imported the error is `ValueError`: `roll_forward=True needs
py_optimize.roll_forward.make_roll_forward_score_fn, which is not available
yet.`

### Shared budgets

`optimize_shared` searches one nested fit under a budget shared across
groups. `{"coef": {"spend": 1.0}, "ub": 10.0}` sums the named columns across
groups. Each group is one baseline row. A horizon path is not an argument of
this call, so the sum is not taken across time. The objective is the
efficient stacked unweighted mean of the group predictions. There is no
fairness rule and no proportional split: a group with the steeper slope can
take the whole budget. The result is an `OptimizeResult` with `by_group`.
`optimize_inputs(..., group="A")` is unchanged and does not apply the shared
cap. A fit that is not nested raises `ValueError`. The stored model is never
refitted.

### Refusals that stay

- The outcome, and an outcome lag such as `sales_lag1`, still raise
  `ValueError` from `assert_decision_allowed`.
- Empty `new_data` raises `ValueError`.
- The search never refits, never updates a posterior, and never tunes
  hyperparameters.
- No Pyomo, Gurobi, or other commercial solver. SciPy remains the core solver
  dependency. The only optional solvers are cma and optuna, in the
  `[optimize]` extra. Pyomo is a design reference only.
- When every evaluated path is infeasible, the returned path is a
  least-violating candidate, `converged` is `False`, and a warning is
  recorded. The same policy is used for a one-row search. An explicit exact
  method (`method="linprog"` or `"milp"`) that finds no feasible point raises
  `ValueError`, as it does now.

### Predict-call budgets

`n_evals` counts scored candidates, one score per path, as
`OptimizeResult.n_evals` does today. `E` is the extras a scalar search already
allows: the baseline evaluation, the initial population, and the local polish.
`max_evals` stays a target budget for the inner search. It is not a hard
interrupt inside a generation.

- `scorer="predict"`: at most one `fit.predict` per step per scored candidate,
  so predict calls are at most `n_evals * H + E`.
- `roll_forward=True`: one stored `predict` per step per scored candidate
  (`n_evals * H`), plus at most one extra baseline path (`+ H` calls). No
  refit.
- `scorer="forecast"`: one `forecast()` (or one `ForecastTable.forecast`) per
  scored candidate, not per step (`n_evals + E`).
- `optimize_shared`: one score per group per candidate
  (`n_groups * n_evals * H_or_1 + E`).

## Expected signs (R11)

`expected_signs` is a `Dict[str, int]` of `+1`, `-1`, or `0`. The resolver
reads `expected_signs=` when the caller passes it, otherwise
`getattr(fit, "expected_signs", None)`. Prompt B's
`WorkflowFit.expected_signs` is that attribute once it is on `main`. Until
then the explicit argument is the supported path; the optimiser does not
import a module that is not on `main`.

When no signs are available, `sign_check` is an empty frame and `warnings`
records that only bounds and constraints were used.

`sign_check` columns are `variable`, `baseline`, `recommended`,
`expected_sign`, `direction`, `contradicts`. `direction` is the sign of
`recommended - baseline`. `contradicts` is true when the move is nonzero and
disagrees with a nonzero expected sign. A one-dimensional shortcut follows
the sign, so that row does not contradict itself. A higher-dimensional search
follows the model, and a move that raises a column whose expected sign is
`-1` is flagged. The flag does not reject the recommendation.

## Out of scope

- Refitting, updating posteriors, or tuning hyperparameters.
- Commercial or licence-bound solvers (Gurobi and similar).
- A quadratic-program solver for `I(x**2)` models. Those use the heuristic;
  the analytic check in the tests is a fixture, not a QP.
- Forecast reconciliation. `optimize_path` chooses the exogenous path.
  Reconciling a hierarchy stays outside this package.
- Changing What-If scoring, the Compare tab, theme, or as-of internals.
- Learning constraints from data. Constraints are caller input. Anything
  fitted (scalers, selectors) was fitted when the workflow was fit, on
  training rows only.
