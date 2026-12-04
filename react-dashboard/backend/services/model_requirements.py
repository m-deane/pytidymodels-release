"""What a model type needs from the dataset before a run can fit it."""

from __future__ import annotations

import inspect
from typing import Optional


def needs_date_column(model_type: Optional[str], engine: Optional[str] = None) -> bool:
    """Whether fitting ``model_type`` fails on data that has no date column.

    ``ModelSpec.fit`` hands a raw-path engine (one with ``fit_raw``) the date
    column whenever ``fit_raw`` declares a ``date_col`` parameter, and raises
    "No datetime column found" when the data has none. Raw-path engines that do
    not declare it (``window_reg``, ``survival_reg``) and every standard-path
    engine fit without one.

    ``engine`` narrows the answer to that engine when it is registered for the
    type; otherwise every engine of the type must need the column. An unknown
    type needs nothing.
    """
    if not model_type:
        return False
    import py_parsnip  # noqa: F401  (registers the engines)
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    engines = {name: cls for (mtype, name), cls in ENGINE_REGISTRY.items() if mtype == model_type}
    if not engines:
        return False
    if engine in engines:
        engines = {engine: engines[engine]}
    return all(_takes_date_col(cls) for cls in engines.values())


def _takes_date_col(engine_cls: type) -> bool:
    fit_raw = getattr(engine_cls, "fit_raw", None)
    if fit_raw is None:
        return False
    try:
        return "date_col" in inspect.signature(fit_raw).parameters
    except (TypeError, ValueError):
        return False


def date_required_message(model_name: str) -> str:
    """The reason shown when a model needs a date column the dataset lacks."""
    return f"{model_name} needs a date column. Assign one on the Data tab, or disable this model."
