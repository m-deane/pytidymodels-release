"""
Engine capability matrix (ultrareview FEAT-CAP).

Single source of truth for model/engine parameter support. Catalogs, factories,
and tune-grid builders should filter through these helpers so unsupported knobs
are not advertised, stored, or searched as silent no-ops.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Set, Tuple

# (model_type, engine) -> frozenset of tidymodels param names that are no-ops
# or rejected by that engine backend.
UNSUPPORTED_PARAMS: Dict[Tuple[str, str], frozenset] = {
    ("boost_tree", "catboost"): frozenset({"reg_alpha", "loss_reduction"}),
    ("boost_tree", "hist_gradient"): frozenset(
        {"reg_alpha", "loss_reduction", "sample_size", "mtry", "quantile", "quantiles"}
    ),
    ("recursive_reg", "skforecast"): frozenset({"series_col", "steps"}),
    ("recursive_reg", "skforecast_direct"): frozenset({"series_col"}),
    ("recursive_reg", "skforecast_multiseries"): frozenset({"steps"}),
}


def unsupported_params(model_type: str, engine: Optional[str]) -> frozenset:
    """Return the set of unsupported param names for ``model_type`` + ``engine``."""
    if not engine:
        return frozenset()
    return UNSUPPORTED_PARAMS.get((model_type, engine), frozenset())


def is_param_supported(model_type: str, engine: Optional[str], param: str) -> bool:
    """True when ``param`` is supported (or engine is unknown / unrestricted)."""
    return param not in unsupported_params(model_type, engine)


def filter_unsupported(
    model_type: str,
    engine: Optional[str],
    params: Mapping[str, object],
) -> Dict[str, object]:
    """Return a copy of ``params`` with unsupported knobs removed."""
    blocked = unsupported_params(model_type, engine)
    if not blocked:
        return dict(params)
    return {k: v for k, v in params.items() if k not in blocked}


def drop_unsupported_inplace(
    model_type: str,
    engine: Optional[str],
    params: MutableMapping[str, object],
) -> List[str]:
    """Remove unsupported knobs from ``params`` in place; return dropped names."""
    blocked = unsupported_params(model_type, engine)
    dropped = [name for name in list(params) if name in blocked]
    for name in dropped:
        params.pop(name, None)
    return dropped


def unsupported_engines_for_param(model_type: str, param: str) -> List[str]:
    """Engines for which ``param`` is unsupported on ``model_type`` (sorted)."""
    engines = [
        eng
        for (mt, eng), blocked in UNSUPPORTED_PARAMS.items()
        if mt == model_type and param in blocked
    ]
    return sorted(engines)


def filter_param_names(
    model_type: str,
    engine: Optional[str],
    names: Iterable[str],
) -> List[str]:
    """Filter an iterable of param names to those supported for the engine."""
    blocked = unsupported_params(model_type, engine)
    return [n for n in names if n not in blocked]


def capability_manifest(
    model_type: Optional[str] = None, engine: Optional[str] = None
) -> List[Dict[str, object]]:
    """Machine-readable engine capabilities generated from the live registry.

    One dict per registered ``(model_type, engine)`` pair, sorted:

    * ``model_type`` / ``engine``
    * ``path``: ``"raw"`` when the engine class defines ``fit_raw`` (time-series
      engines that bypass mold/forge), otherwise ``"standard"``
    * ``unsupported_params``: sorted names from ``UNSUPPORTED_PARAMS``
    * ``engine_class``: dotted path of the registered class

    Only engines that imported successfully are registered, so a model whose
    optional dependency is missing is absent rather than listed as broken.
    ``model_type`` / ``engine`` filter the result (no match gives ``[]``).
    """
    # Importing the engines package populates ENGINE_REGISTRY.
    import py_parsnip.engines  # noqa: F401
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    rows: List[Dict[str, object]] = []
    for (mt, eng), cls in sorted(ENGINE_REGISTRY.items()):
        if model_type is not None and mt != model_type:
            continue
        if engine is not None and eng != engine:
            continue
        rows.append(
            {
                "model_type": mt,
                "engine": eng,
                "path": "raw" if hasattr(cls, "fit_raw") else "standard",
                "unsupported_params": sorted(unsupported_params(mt, eng)),
                "engine_class": f"{cls.__module__}.{cls.__qualname__}",
            }
        )
    return rows
