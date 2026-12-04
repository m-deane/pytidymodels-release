"""
py_optimize: prescriptive optimisation over a fitted py-tidymodels model.

Search decision-variable values inside bounds and constraints by calling
``fit.predict()`` on the stored fit. The model is never refit.

Public API
----------
- ``optimize_inputs(fit, baseline, decision_vars, ...)``
- ``optimize_path(fit, new_data, decision_vars, ...)``
- ``optimize_desirability(fits, desirabilities, ...)``
- ``optimize_shared(fit, baseline, decision_vars, shared_constraints, ...)``
- ``opt_spec(fit, baseline=..., decision_vars=..., new_data=None)``
- ``OptSpec``
- ``OptimizeResult``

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
- ``opt_spec`` returns a frozen ``OptSpec``. ``set_objective("desirability")`` calls
  ``optimize_desirability``; ``add_constraint(..., shared=True)`` calls ``optimize_shared``;
  ``new_data=`` calls ``optimize_path``; otherwise ``optimize_inputs``. ``fit()`` returns
  ``OptimizeResult`` and does not refit the stored model.
  ``add_decision(name, bounds)`` adds one decision variable per call (a repeated name is
  refused). ``set_args(...)`` carries the routed entry point's keyword arguments
  (``group``, ``fixed``, ``expected_signs``, ``reduce``, ``weights``, ``scorer``,
  ``roll_forward``, ``history``, ``quantile``, ``alpha``, ``conf_level``); an unknown name
  is refused at the call, and a name the routed entry point does not take is refused at
  ``fit()``. A shared constraint with ``set_objective("desirability")`` is refused at
  ``fit()``. The spec copies its inputs, and ``add_constraint`` / ``set_engine`` check
  theirs when called.

``optimize_desirability`` with ``group=`` picks the same fitted group from every
nested fit. A nested fit without ``group=`` is refused because one composite over
several groups would need one shared decision vector for groups that each have
their own decision. ``scorer=``, ``roll_forward=`` and ``history=`` take one value
for every response or a ``{response: value}`` dict, so a time-series margin can sit
beside a regression cost. ``OptimizeResult.path_table()`` reads the per-step
prediction of any horizon result. ``OptimizeResult.augment()`` marks one ``.best`` row
per group on a stacked nested result and one on a shared-budget result.
"""

from py_optimize.desirability import optimize_desirability
from py_optimize.grammar import OptSpec, opt_spec
from py_optimize.nested import optimize_shared
from py_optimize.optimize import optimize_inputs, optimize_path
from py_optimize.result import OptimizeResult

__version__ = "1.1.0"

__all__ = [
    "optimize_inputs",
    "optimize_desirability",
    "OptimizeResult",
    "optimize_path",
    "optimize_shared",
    "OptSpec",
    "opt_spec",
]
