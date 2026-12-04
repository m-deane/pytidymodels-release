"""
Registry Completeness Test (M10)

Asserts that every model spec file under py_parsnip/models/*.py has at
least one engine registered in ENGINE_REGISTRY, so a missing engine import
fails loudly at test time rather than silently at call time.

Documented skip-list: sarimax_reg is deprecated (use arima_reg instead) and
the Bayes models (logistic_bayes, poisson_bayes) live in py_bayes which
registers via a separate import path — both are expected omissions when
py_bayes is not installed, so they are handled gracefully.
"""

import importlib
import importlib.util
import os
import re
import sys

import pytest

# The skip-list covers deprecated/special models that intentionally have
# non-standard engine registration paths.
_DEPRECATED_MODELS = {
    "sarimax_reg",  # deprecated; use arima_reg; engine still registered for compat
}

# Bayes models register their engines only when py_bayes is importable.
_OPTIONAL_REGISTRY_MODELS = {
    "logistic_bayes",
    "poisson_bayes",
}


def _models_dir() -> str:
    """Absolute path to py_parsnip/models/."""
    this_file = os.path.abspath(__file__)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(this_file)))
    return os.path.join(repo_root, "py_parsnip", "models")


def _get_model_names_from_files() -> list:
    """Return all model names derived from py_parsnip/models/*.py."""
    models_dir = _models_dir()
    names = []
    for fname in sorted(os.listdir(models_dir)):
        if fname.startswith("_") or not fname.endswith(".py"):
            continue
        model_name = fname[:-3]  # strip .py
        names.append(model_name)
    return names


class TestRegistryCompleteness:
    """Assert every models/*.py has at least one registered engine."""

    def test_all_model_files_have_registered_engine(self):
        """
        For each file in py_parsnip/models/*.py, verify that at least one
        (model_type, engine) pair exists in ENGINE_REGISTRY whose model_type
        matches the file stem.

        Failures here mean an engine import was omitted from
        py_parsnip/engines/__init__.py (or the engine's @register_engine
        decorator uses a different model_type name).
        """
        # Ensure all engines are registered (trigger __init__.py side effects)
        from py_parsnip.engine_registry import ENGINE_REGISTRY  # noqa: PLC0415

        registered_model_types = set(mt for mt, _ in ENGINE_REGISTRY.keys())
        model_file_names = _get_model_names_from_files()

        missing = []
        for model_name in model_file_names:
            if model_name in _DEPRECATED_MODELS:
                # Deprecated; warn only — do not fail
                continue
            if model_name in _OPTIONAL_REGISTRY_MODELS:
                # Optional dep; skip if not registered
                if model_name not in registered_model_types:
                    continue
            if model_name not in registered_model_types:
                missing.append(model_name)

        assert not missing, (
            "The following model spec files have NO registered engine in "
            "ENGINE_REGISTRY. Add the missing engine import to "
            "py_parsnip/engines/__init__.py:\n" + "\n".join(f"  - {m}" for m in sorted(missing))
        )

    def test_registry_has_entries(self):
        """Sanity-check: ENGINE_REGISTRY must be non-empty after import."""
        from py_parsnip.engine_registry import ENGINE_REGISTRY  # noqa: PLC0415

        assert len(ENGINE_REGISTRY) > 0, "ENGINE_REGISTRY is empty — engine imports broken"

    def test_all_registered_engines_have_required_methods(self):
        """
        Every registered engine class must expose at least one fit interface
        (fit or fit_raw) and extract_outputs.
        """
        from py_parsnip.engine_registry import ENGINE_REGISTRY  # noqa: PLC0415

        bad = []
        for (model_type, engine_name), engine_cls in ENGINE_REGISTRY.items():
            has_fit = hasattr(engine_cls, "fit") or hasattr(engine_cls, "fit_raw")
            has_extract = hasattr(engine_cls, "extract_outputs")
            if not has_fit:
                bad.append(f"{model_type} + {engine_name}: missing fit/fit_raw method")
            if not has_extract:
                bad.append(f"{model_type} + {engine_name}: missing extract_outputs method")

        assert not bad, "Engine classes missing required interface methods:\n" + "\n".join(
            f"  - {b}" for b in bad
        )
