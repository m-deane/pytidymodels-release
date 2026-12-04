Prescriptive optimisation
=========================

``py_optimize`` searches the inputs of a model that is already fitted. It does
not refit. Every candidate row is scored with ``fit.predict()``, so a fitted
recipe is applied exactly as it was at training time.

.. code-block:: python

   from py_optimize import optimize_inputs

   result = optimize_inputs(
       fit,
       baseline={"price": 10, "promo": 0, "temp": 18},
       decision_vars={"price": (5, 15), "promo": [0, 1]},
       objective="maximize",
       seed=1,
   )
   result.best_inputs
   result.predicted
   result.history

``decision_vars`` maps a raw column to a continuous bound ``(low, high)``, an
integer bound ``(low, high, "integer")``, or a list of categorical levels.
``baseline`` is one row, as a dict or a one-row data frame. Linear constraints
use ``{"coef": {...}, "lb": ..., "ub": ...}``. A callable constraint
``g(row) <= 0`` is accepted from Python and is not accepted from the dashboard
or MCP JSON APIs.

``method="auto"`` uses ``tree_milp`` for a supported scalar tree, a linear
program when the fitted prediction is affine in the decision variables, and a
differential-evolution search with a local polish otherwise. The same ``seed``
returns the same ``best_inputs``. ``slsqp`` and ``trust_constr`` are SciPy
local solvers for a smooth scalar search. ``tree_milp`` stops with
``ValueError`` above 20,000 leaves or 30 seconds, including under ``auto``.
``optuna`` and ``cma`` are the ``[optimize]`` extra.

The same search can be written as a frozen builder. ``opt_spec`` returns an
``OptSpec``. ``set_objective``, ``add_constraint``, and ``set_engine`` each
return a new spec. ``fit()`` returns ``OptimizeResult``.

.. code-block:: python

   from py_optimize import opt_spec

   result = (
       opt_spec(fit, baseline={"price": 10}, decision_vars={"price": (5, 15)})
       .set_objective("maximize")
       .add_constraint({"coef": {"price": 1}, "ub": 12})
       .set_engine("differential_evolution", seed=1, max_evals=40)
       .fit()
   )
   result.tidy()
   result.glance()
   result.augment()

Pass ``expected_signs={"price": -1}`` when a predictor should move in one
direction. A recommendation that raises a negative-sign predictor is flagged in
``result.sign_check``. When no signs are available the search still runs on the
bounds, and ``warnings`` says so.

``optimize_desirability(fits, desirabilities, ...)`` maximises a Derringer-Suich
composite across several fitted responses.

The outcome, and a lag created from the outcome, cannot be a decision variable.
Time-series models that need a history window rather than one feature row are
rejected unless you pass a horizon (``optimize_path``, or ``new_data=`` on a
spec) and score it with ``scorer="forecast"`` or ``roll_forward=True``. A nested
fit accepts ``group=`` for one series, or omits it to stack every series into
``by_group``. On a stack, ``predicted`` is NaN. Read ``by_group``.

Which entry point
-----------------

- ``optimize_inputs``: one baseline row. Nested fits take ``group=`` or stack.
- ``optimize_path``: a horizon frame in ``new_data``. ``path_table()`` is one
  row per step.
- ``optimize_desirability``: one Derringer-Suich ramp per fitted response.
  ``group=``, ``scorer=`` and ``roll_forward=`` take one value or a dict keyed
  by response.
- ``optimize_shared``: one budget across every group of a nested fit. There is
  no desirability argument.
- ``opt_spec(...).fit()`` routes to those four. ``set_objective("desirability")``
  selects the composite. ``add_constraint(..., shared=True)`` selects the shared
  budget. ``new_data=`` selects the path. Anything else is ``optimize_inputs``.

``set_args`` carries ``group``, ``fixed``, ``expected_signs``, ``reduce``,
``weights``, ``scorer``, ``roll_forward``, ``history``, ``quantile``, ``alpha``
and ``conf_level``. An unknown name raises at the call. A name the routed
function does not take raises at ``fit()``.

Reading the result
------------------

``tidy()`` is baseline against recommended, one row per decision variable.
``glance()`` is one row: method, predictions, ``n_evals``, ``converged``,
``solver_success``, ``n_warnings``. ``augment()`` is one row per candidate, with
``.best`` on the returned row (one per group on a stack, one joint row on a
shared budget). ``path_table()`` is the horizon. A scalar result raises
``ValueError`` from ``path_table()``.

Solvers
-------

``method="auto"`` tries ``tree_milp`` for an eligible tree, then a monotone
bound, then ``linprog`` or ``milp``, then differential evolution with a polish.
``slsqp`` and ``trust_constr`` are local SciPy solvers for a smooth scalar
search. ``slsqp`` raises on a piecewise-constant fit. ``tree_milp`` raises above
20,000 leaves or 30 seconds. ``optuna`` and ``cma`` are the ``[optimize]`` extra
and are scalar searches. Those five names are refused on a path.

``surface_kind(fit)`` returns ``linear``, ``smooth``, ``piecewise_constant`` or
``unknown``. ``auto`` does not switch a GAM to ``slsqp``. Pass ``method="slsqp"``
when you want that local solver.

Dashboard and MCP
-----------------

The Optimise panel posts the selected bounds to ``POST /api/optimize``. The MCP
tools are ``optimize_inputs`` and ``list_optimize_engines`` in
``py_mcp/tools/optimize.py``. The tool caps ``max_evals`` at 400, ``n_starts``
at 32 and ``horizon`` at 10000. A ``new_data`` list, or ``horizon`` greater than
1, calls ``optimize_path``. Callables are not accepted from JSON.
