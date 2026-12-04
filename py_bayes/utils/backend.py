"""PyTensor compilation-backend selection shared by every PyMC engine.

PyTensor compiles model graphs with a C++ compiler by default. When no
working compiler is configured (``pytensor.config.cxx == ""`` -- e.g. a Mac
whose clang++ headers are broken, or a slim container without ``g++``)
PyTensor silently falls back to evaluating graphs in pure Python/NumPy, which
makes NUTS sampling one to two orders of magnitude slower (measured: 230 s vs
3.5 s for the same fit).

If ``numba`` is importable, PyTensor's Numba backend gives compiled speed
without a C++ toolchain. :func:`sampling_compile_kwargs` returns the
``compile_kwargs`` to pass to ``pm.sample`` / ``pm.sample_prior_predictive`` so
every engine (the four ``py_bayes`` engines and ``dynamic_reg``'s ``pymc``
engine) makes the same choice.

Behaviour is unchanged whenever a C++ compiler exists, or when the user has
explicitly chosen a non-default ``pytensor.config.mode`` (e.g. ``"NUMBA"`` or
``"JAX"``): the helper then returns ``{}`` and PyMC uses PyTensor's own default.
"""

from __future__ import annotations

import importlib.util
import logging
import shlex
import shutil
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: PyTensor mode names that mean "the user has not chosen a backend".
DEFAULT_PYTENSOR_MODES = frozenset({"Mode", "FAST_RUN"})

#: Backend used when no C++ compiler is available but numba is.
NUMBA_MODE = "NUMBA"

_LOGGED_BACKEND: Optional[str] = None


def resolve_cxx(cxx: Optional[str]) -> str:
    """Return ``cxx`` only if it names a compiler that exists, else ``""``.

    ``pytensor.config.cxx`` can be set (by a ``PYTENSOR_FLAGS`` entry, a
    ``.pytensorrc`` or a stale default) to a compiler that is not on ``PATH``.
    Trusting the bare string would skip the numba fallback and leave sampling
    in pure-Python mode, so the configured value is resolved with
    :func:`shutil.which` (on its first token, so ``"ccache g++"`` style values
    resolve to the launcher). An unresolvable value is treated as no compiler.
    """
    cxx = (cxx or "").strip()
    if not cxx:
        return ""
    try:
        head = shlex.split(cxx)[0]
    except ValueError:
        head = cxx
    if shutil.which(head):
        return cxx
    # POSIX shlex parsing drops the backslashes of a Windows path and splits it at
    # the space in "C:\\Program Files\\...", so also accept the longest
    # whitespace-delimited prefix that resolves (the rest is compiler flags).
    words = cxx.split()
    for end in range(len(words), 0, -1):
        if shutil.which(" ".join(words[:end])):
            return cxx
    return ""


def select_pytensor_mode(cxx: str, numba_available: bool, current_mode: str) -> Optional[str]:
    """Decide which PyTensor compile mode PyMC sampling should use.

    Pure decision function (no side effects) so the policy is testable for
    every environment combination.

    Args:
        cxx: The configured C++ compiler (``pytensor.config.cxx``); ``""``
            means PyTensor has no compiler and would run in pure Python.
        numba_available: Whether the ``numba`` package is importable.
        current_mode: ``pytensor.config.mode`` as currently configured.

    Returns:
        ``"NUMBA"`` when there is no C++ compiler, numba is available and the
        user has not already picked a non-default mode; otherwise ``None``
        (leave PyTensor's configuration alone).
    """
    if cxx:
        return None
    if not numba_available:
        return None
    if str(current_mode) not in DEFAULT_PYTENSOR_MODES:
        return None
    return NUMBA_MODE


def describe_backend(mode: Optional[str], cxx: str, current_mode: str) -> str:
    """Human-readable name of the backend PyMC will compile with."""
    if mode is not None:
        return f"{mode} (no C++ compiler configured; numba fallback)"
    if str(current_mode) not in DEFAULT_PYTENSOR_MODES:
        return f"{current_mode} (user-configured pytensor.config.mode)"
    if cxx:
        return f"C (pytensor.config.cxx={cxx!r})"
    return "pure Python (no C++ compiler and numba not installed; sampling will be slow)"


def sampling_compile_kwargs() -> Dict[str, Any]:
    """Return ``compile_kwargs`` for ``pm.sample`` reflecting the backend policy.

    Logs the chosen backend once per process (at WARNING when falling back or
    stuck in pure-Python mode, INFO otherwise).

    Returns:
        ``{"mode": "NUMBA"}`` when falling back to numba, else ``{}``.
    """
    global _LOGGED_BACKEND
    import pytensor

    cxx = resolve_cxx(pytensor.config.cxx)
    current_mode = str(pytensor.config.mode)
    numba_available = importlib.util.find_spec("numba") is not None
    mode = select_pytensor_mode(cxx, numba_available, current_mode)

    backend = describe_backend(mode, cxx, current_mode)
    if _LOGGED_BACKEND != backend:
        _LOGGED_BACKEND = backend
        level = logging.INFO if (cxx and mode is None) else logging.WARNING
        if str(current_mode) not in DEFAULT_PYTENSOR_MODES:
            level = logging.INFO
        logger.log(level, "py_bayes: PyMC sampling backend = %s", backend)

    return {} if mode is None else {"mode": mode}


def sampling_backend_name() -> str:
    """Short label of the backend :func:`sampling_compile_kwargs` selects.

    Recorded on fits as ``fit_data["sampling_backend"]``: ``"NUMBA"`` for the
    fallback, otherwise ``"default"`` (PyTensor's own configuration).
    """
    return sampling_compile_kwargs().get("mode", "default")


__all__ = [
    "DEFAULT_PYTENSOR_MODES",
    "NUMBA_MODE",
    "select_pytensor_mode",
    "describe_backend",
    "sampling_compile_kwargs",
    "sampling_backend_name",
]
