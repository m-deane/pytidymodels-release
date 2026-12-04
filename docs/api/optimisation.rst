py-optimize: Prescriptive Optimisation
=======================================

``py_optimize`` searches decision-variable bounds on a fitted workflow.

.. autofunction:: py_optimize.optimize_inputs

.. autofunction:: py_optimize.optimize_path

.. autofunction:: py_optimize.optimize_desirability

.. autofunction:: py_optimize.optimize_shared

.. autofunction:: py_optimize.opt_spec

.. autoclass:: py_optimize.OptSpec

.. autoclass:: py_optimize.OptimizeResult
   :members:

Readers that are not on ``py_optimize.__all__``
-----------------------------------------------

Import them from the modules. ``decision_stability`` returns a ``DecisionStability``.
``to_frame`` adds ``delta``. ``result_summary`` adds ``baseline_inputs``.
``decision_note`` returns one paragraph.

.. code-block:: python

   from py_optimize.decision_stability import decision_stability
   from py_optimize.result_access import to_frame, result_summary, decision_note

Composition
-----------

Which entry point combines with which feature. A cell names the argument that
opens it, or says it is refused (each refusal is a ``ValueError`` that names the
argument to change).

- ``optimize_inputs``: nested fit with ``group=`` for one group, or omit it to stack
  every group; horizon no (one baseline row); raw-path time series refused (use
  ``optimize_path``); desirability no (use ``optimize_desirability``); shared budget no.
- ``optimize_path``: nested fit needs ``group=`` (groups are not stacked); horizon
  always (``new_data``); raw-path time series with ``scorer="forecast"`` or
  ``roll_forward=True``; desirability no (use ``optimize_desirability``); shared budget
  no.
- ``optimize_desirability``: nested fit needs ``group=`` (a pooled fit may sit beside a
  per-group one); horizon with ``new_data=``; raw-path time series with
  ``scorer="forecast"`` or ``roll_forward=True`` per response, with ``new_data=``;
  desirability yes, it is its job; shared budget no.
- ``optimize_shared``: desirability: not available (no desirability argument); nested
  fit required, every group shares the budget; horizon no (one baseline row); raw-path
  time series refused; shared budget yes, it is its job.
- ``opt_spec`` returns a frozen ``OptSpec``. ``set_objective`` / ``add_decision`` /
  ``add_constraint`` / ``set_args`` / ``set_engine`` each return a new spec, ``fit()`` returns
  ``OptimizeResult``, and ``tidy`` / ``glance`` / ``augment`` read that result.
  ``augment`` is one row per history row. ``set_objective("desirability")`` calls
  ``optimize_desirability``; ``add_constraint(..., shared=True)`` calls ``optimize_shared``;
  ``new_data=`` calls ``optimize_path``; otherwise ``optimize_inputs``. ``fit()``
  does not refit the stored model. ``add_decision(name, bounds)`` adds one decision
  variable per call (a repeated name is refused). ``set_args(...)`` carries the routed
  entry point's keyword arguments (``group``, ``fixed``, ``expected_signs``, ``reduce``,
  ``weights``, ``scorer``, ``roll_forward``, ``history``, ``quantile``, ``alpha``,
  ``conf_level``); an unknown name is refused at the call, and a name the routed entry
  point does not take is refused at ``fit()``. A shared constraint with
  ``set_objective("desirability")`` is refused at ``fit()``. The spec copies its inputs,
  and ``add_constraint`` / ``set_engine`` check theirs when called. On a stacked nested
  result ``augment`` marks one ``.best`` row per group, and on a shared-budget result
  one. ``set_engine`` accepts ``auto``,
  ``differential_evolution``, ``linprog``, ``milp``, ``slsqp``, ``trust_constr``,
  ``optuna``, ``cma``, and ``tree_milp``. The only optional solvers are cma and
  optuna, in the ``[optimize]`` extra.

``optimize_desirability`` with ``group=`` picks the same fitted group from every
nested fit. A nested fit without ``group=`` is refused because one composite over
several groups would need one shared decision vector for groups that each have
their own decision. ``scorer=``, ``roll_forward=`` and ``history=`` take one value
for every response or a ``{response: value}`` dict, so a time-series margin can sit
beside a regression cost. ``OptimizeResult.path_table()`` reads the per-step
prediction of any horizon result. ``tidy``, ``glance`` and ``augment`` read the
same result: baseline against recommended, a one-row run summary, and one row
per candidate with ``.best``. ``surface_kind`` (in ``py_optimize.engines``, not
in ``__all__``) labels a fit ``linear``, ``smooth``, ``piecewise_constant`` or
``unknown``. ``list_engines`` in that module is the solver registry.
