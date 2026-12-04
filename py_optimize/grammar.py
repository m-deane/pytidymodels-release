"""Pipeable specification for a prescriptive search.

``OptSpec`` is frozen. Each verb returns a new spec. ``fit`` delegates to the
existing entry point and returns that function's ``OptimizeResult``.

The spec holds its own copies of the baseline, decision variables, constraints
and arguments, so changing the caller's objects afterwards does not change it.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import pandas as pd

from py_optimize.constraints import parse_constraints
from py_optimize.desirability import optimize_desirability
from py_optimize.engines import list_engines
from py_optimize.nested import optimize_shared
from py_optimize.optimize import _split_path_constraints, optimize_inputs, optimize_path
from py_optimize.result import OptimizeResult
from py_optimize.search import require_count, require_seed
from py_optimize.space import parse_decision_vars

_OBJECTIVES = ("maximize", "minimize", "target", "desirability")

# Keyword arguments of the entry points that ``set_args`` carries. Everything
# else an entry point takes is set by ``opt_spec`` or another verb.
_ARG_NAMES = (
    "group",
    "fixed",
    "expected_signs",
    "reduce",
    "weights",
    "scorer",
    "roll_forward",
    "history",
    "quantile",
    "alpha",
    "conf_level",
)

# Entry-point arguments that already have a home, and where that home is.
_ARG_OWNERS = {
    "baseline": "opt_spec(baseline=...)",
    "decision_vars": "opt_spec(decision_vars=...) or add_decision()",
    "new_data": "opt_spec(new_data=...)",
    "objective": "set_objective()",
    "target": "set_objective('target', target=...)",
    "desirabilities": "set_objective('desirability', desirabilities=...)",
    "fits": "set_objective('desirability', fits=...)",
    "constraints": "add_constraint()",
    "shared_constraints": "add_constraint(..., shared=True)",
    "method": "set_engine()",
    "engine": "set_engine()",
    "seed": "set_engine(seed=...)",
    "max_evals": "set_engine(max_evals=...)",
    "n_starts": "set_engine(n_starts=...)",
}


def _own(value: Any) -> Any:
    """Copy of a caller's container, so later changes to it do not reach the spec."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.copy()
    if isinstance(value, (dict, list, tuple, set)):
        return copy.deepcopy(value)
    return value


@dataclass(frozen=True)
class OptSpec:
    """Immutable search specification.

    ``set_engine`` selects the solver. It does not change the model engine on
    the stored fit.
    """

    model: Any
    baseline: Any = None
    decision_vars: Optional[Mapping[str, Any]] = None
    new_data: Any = None
    objective: str = "maximize"
    target: Optional[float] = None
    constraints: Tuple[Mapping[str, Any], ...] = ()
    shared_constraints: Tuple[Mapping[str, Any], ...] = ()
    desirabilities: Optional[Mapping[str, Any]] = None
    fits: Optional[Mapping[str, Any]] = None
    engine: str = "auto"
    seed: Optional[int] = None
    max_evals: Optional[int] = None
    n_starts: Optional[int] = None
    args: Mapping[str, Any] = field(default_factory=dict)

    def set_objective(
        self,
        objective: str,
        *,
        target: Optional[float] = None,
        desirabilities: Optional[Mapping[str, Any]] = None,
        fits: Optional[Mapping[str, Any]] = None,
    ) -> "OptSpec":
        """Return a spec with this objective. ``target`` is required for ``"target"``."""
        if objective == "target" and target is None:
            raise ValueError("set_objective('target') requires target=")
        if objective == "desirability" and (not desirabilities or not fits):
            raise ValueError("set_objective('desirability') requires desirabilities= and fits=")
        if objective not in _OBJECTIVES:
            raise ValueError(f"objective must be one of {_OBJECTIVES}, got {objective!r}")
        return replace(
            self,
            objective=objective,
            target=target,
            desirabilities=_own(desirabilities),
            fits=None if fits is None else dict(fits),
        )

    def add_decision(self, name: str, bounds: Any) -> "OptSpec":
        """Return a spec with one more decision variable.

        ``bounds`` takes what a ``decision_vars`` value takes: ``(low, high)``,
        ``(low, high, "integer")``, a dict, or a list of levels. Variables keep the
        order they were added in, after any given to ``opt_spec(decision_vars=...)``.
        A name the spec already has raises ``ValueError``.
        """
        current = dict(self.decision_vars or {})
        if name in current:
            raise ValueError(
                f"decision variable {name!r} is already in the spec. "
                "Each variable is added once; start a new spec to change its bounds."
            )
        held = _own(bounds)
        parse_decision_vars({name: held})
        current[name] = held
        return replace(self, decision_vars=current)

    def add_constraint(self, constraint: Any, *, shared: bool = False) -> "OptSpec":
        """Return a spec with ``constraint`` appended. ``shared=True`` is a shared budget.

        The constraint is parsed here, so a malformed one raises ``ValueError`` at
        this call. A dict is copied.
        """
        held = constraint if callable(constraint) else _own(constraint)
        if shared:
            parse_constraints([held])
            return replace(self, shared_constraints=self.shared_constraints + (held,))
        _split_path_constraints([held])
        return replace(self, constraints=self.constraints + (held,))

    def set_args(self, **kwargs: Any) -> "OptSpec":
        """Return a spec carrying keyword arguments for the entry point ``fit`` calls.

        Accepted names: ``group``, ``fixed``, ``expected_signs``, ``reduce``,
        ``weights``, ``scorer``, ``roll_forward``, ``history``, ``quantile``,
        ``alpha`` and ``conf_level``. Later calls add to earlier ones and replace a
        repeated name. Any other name raises ``ValueError`` here. A name the routed
        entry point does not take (``reduce`` without ``new_data``, for example)
        raises ``ValueError`` at ``fit()``.
        """
        for name in kwargs:
            if name in _ARG_OWNERS:
                raise ValueError(f"set_args does not take {name!r}: use {_ARG_OWNERS[name]}.")
            if name not in _ARG_NAMES:
                raise ValueError(
                    f"set_args got an unknown argument {name!r}. "
                    f"Accepted names: {', '.join(_ARG_NAMES)}."
                )
        merged = dict(self.args)
        merged.update({name: _own(value) for name, value in kwargs.items()})
        return replace(self, args=merged)

    def set_engine(
        self,
        engine: str,
        *,
        seed: Optional[int] = None,
        max_evals: Optional[int] = None,
        n_starts: Optional[int] = None,
    ) -> "OptSpec":
        """Return a spec that will call ``engine``.

        Unknown names raise ``ValueError``, as do ``max_evals`` or ``n_starts``
        below 1 and a ``seed`` that is not an integer.
        """
        known = list(list_engines()["engine"].astype(str))
        if engine not in known:
            raise ValueError(f"unknown engine {engine!r}. Registered engines: {', '.join(known)}.")
        if max_evals is not None:
            max_evals = require_count("max_evals", max_evals)
        if n_starts is not None:
            n_starts = require_count("n_starts", n_starts)
        seed = require_seed(seed)
        return replace(
            self,
            engine=engine,
            seed=seed,
            max_evals=max_evals,
            n_starts=n_starts,
        )

    def fit(self) -> OptimizeResult:
        """Run the search. Does not fit or refit the stored model."""
        if not self.decision_vars:
            raise ValueError("decision_vars is required")
        decisions = _own(dict(self.decision_vars))
        local = [_own(item) for item in self.constraints] or None
        if (
            self.shared_constraints
            and self.new_data is not None
            and self.objective != "desirability"
        ):
            raise ValueError(
                "new_data= cannot be combined with a shared constraint: optimize_shared "
                "searches one baseline row, and optimize_path has no shared budget. "
                "Drop new_data, or drop add_constraint(..., shared=True)."
            )
        if self.objective == "desirability":
            if self.shared_constraints:
                raise ValueError(
                    "a shared constraint cannot be combined with "
                    "set_objective('desirability'): optimize_desirability has no shared "
                    "budget. Drop add_constraint(..., shared=True) or use another objective."
                )
            return optimize_desirability(
                dict(self.fits or {}),
                _own(dict(self.desirabilities or {})),
                baseline=_own(self.baseline),
                decision_vars=decisions,
                constraints=local,
                method=self.engine,
                new_data=self.new_data,
                **self._call_kwargs(optimize_desirability),
            )
        if self.shared_constraints:
            return optimize_shared(
                self.model,
                _own(self.baseline),
                decisions,
                [_own(item) for item in self.shared_constraints],
                objective=self.objective,
                target=self.target,
                constraints=local,
                method=self.engine,
                **self._call_kwargs(optimize_shared),
            )
        if self.new_data is not None:
            return optimize_path(
                self.model,
                self.new_data,
                decisions,
                objective=self.objective,
                target=self.target,
                constraints=local,
                method=self.engine,
                **self._call_kwargs(optimize_path),
            )
        return optimize_inputs(
            self.model,
            _own(self.baseline),
            decisions,
            objective=self.objective,
            target=self.target,
            constraints=local,
            method=self.engine,
            **self._call_kwargs(optimize_inputs),
        )

    def _call_kwargs(self, entry: Callable[..., Any]) -> Dict[str, Any]:
        """Engine numbers plus ``set_args`` values, checked against ``entry``."""
        accepted = inspect.signature(entry).parameters
        refused = [name for name in self.args if name not in accepted]
        if refused:
            takes = [name for name in _ARG_NAMES if name in accepted]
            raise ValueError(
                f"{entry.__name__} does not take {', '.join(repr(name) for name in refused)} "
                f"(set with set_args). This spec routes to {entry.__name__}, which takes: "
                f"{', '.join(takes)}."
            )
        call = self._engine_kwargs()
        call.update({name: _own(value) for name, value in self.args.items()})
        return call

    def _engine_kwargs(self) -> Dict[str, Any]:
        call: Dict[str, Any] = {}
        if self.seed is not None:
            call["seed"] = self.seed
        if self.max_evals is not None:
            call["max_evals"] = self.max_evals
        if self.n_starts is not None:
            call["n_starts"] = self.n_starts
        return call


def opt_spec(
    fit: Any,
    *,
    baseline: Any = None,
    decision_vars: Optional[Mapping[str, Any]] = None,
    new_data: Any = None,
) -> OptSpec:
    """Start a search specification for ``fit``.

    ``baseline``, ``decision_vars`` and ``new_data`` are copied. Decision
    variables can also be added one at a time with ``add_decision``.
    """
    return OptSpec(
        model=fit,
        baseline=_own(baseline),
        decision_vars=None if decision_vars is None else _own(dict(decision_vars)),
        new_data=_own(new_data),
    )
