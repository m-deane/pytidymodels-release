"""Turn MCP model arguments into a ModelSpec, including quantile mode.

``mode`` and ``quantile_levels`` are ``ModelSpec.set_mode`` arguments. They
are not factory kwargs. Callers pass them as explicit tool fields or inside
``model_params``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from py_parsnip.quantile_mode import QUANTILE_MODE, parse_quantile_levels


def build_model_spec(
    model_func: Callable,
    engine: str,
    model_params: Optional[Dict[str, Any]] = None,
    mode: Optional[str] = None,
    quantile_levels: Any = None,
    default_unknown: bool = True,
):
    """Create a spec and apply mode when the caller set one.

    ``default_unknown`` keeps the historical ``add_model`` behaviour of
    filling mode ``"unknown"`` with ``"regression"``. Callers that did not
    do that pass ``False``.
    """
    params = dict(model_params or {})
    param_mode = params.pop("mode", None)
    param_levels = params.pop("quantile_levels", None)
    chosen_mode = mode if mode not in (None, "") else param_mode
    if quantile_levels not in (None, ""):
        chosen_levels = quantile_levels
    else:
        chosen_levels = param_levels
    spec = model_func(engine=engine, **params)
    return _apply_mode(spec, chosen_mode, chosen_levels, default_unknown)


def _apply_mode(spec, mode, levels, default_unknown: bool):
    if mode in (None, ""):
        if levels not in (None, ""):
            raise ValueError("quantile_levels is only valid for mode 'quantile regression'")
        if default_unknown and getattr(spec, "mode", None) == "unknown":
            return spec.set_mode("regression")
        return spec
    if mode == QUANTILE_MODE:
        return spec.set_mode(mode, quantile_levels=parse_quantile_levels(levels))
    if levels not in (None, ""):
        raise ValueError("quantile_levels is only valid for mode 'quantile regression'")
    return spec.set_mode(mode)
