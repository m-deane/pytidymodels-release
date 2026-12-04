"""Helpers for steps that depend on optional third-party packages."""

import importlib


def require_package(step: str, package: str, module: str = None) -> None:
    """Raise a clear ImportError when ``module`` (default ``package``) is not importable.

    Intended to be called from ``prep()`` so steps can be constructed (and
    recipes assembled) without the optional dependency installed.
    """
    try:
        importlib.import_module(module or package)
    except ImportError as exc:
        raise ImportError(
            f"{step} requires the '{package}' package. Install it with: pip install {package}"
        ) from exc
