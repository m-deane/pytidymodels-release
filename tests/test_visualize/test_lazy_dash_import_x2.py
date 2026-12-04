"""
Tests for X2 (ultra-review 2026-06-12, High): lazy `dash` import.

`py_visualize/__init__.py` must NOT eagerly import the optional
`dash` / `dash_bootstrap_components` packages (the `[dashboard]` extra). Plotting
functions (`plot_forecast`, etc.) and the public `create_dashboard` /
`run_dashboard` names must remain importable on a base install; the dash
dependency is deferred until those dashboard functions are actually called, at
which point a missing extra raises an actionable ImportError.
"""

import builtins
import importlib
import sys

import pytest


class TestPyVisualizeImportable:
    """`import py_visualize` and its public API stay importable on base installs."""

    def test_import_py_visualize(self):
        """`import py_visualize` succeeds without the [dashboard] extra path."""
        import py_visualize  # noqa: F401

    def test_plotting_and_dashboard_names_importable(self):
        """Plotting functions AND the dashboard names import together."""
        from py_visualize import (  # noqa: F401
            plot_forecast,
            plot_residuals,
            create_dashboard,
            run_dashboard,
        )

        assert callable(plot_forecast)
        assert callable(create_dashboard)
        assert callable(run_dashboard)

    def test_dash_submodule_not_eagerly_imported(self):
        """Importing py_visualize must not eagerly import the dash app submodule.

        The lazy structure means `py_visualize.dash.app` is only imported when a
        dashboard function is called. Re-import py_visualize from a clean slate
        and assert the app submodule did not get pulled in at module top-level.
        """
        # Drop any cached py_visualize.* modules so the import runs its top-level
        # body fresh.
        for mod_name in list(sys.modules):
            if mod_name == "py_visualize" or mod_name.startswith("py_visualize."):
                del sys.modules[mod_name]

        importlib.import_module("py_visualize")

        # The dash app submodule (which does the heavy dash import) must NOT have
        # been imported merely by importing py_visualize.
        assert "py_visualize.dash.app" not in sys.modules


class TestLazyImportErrorWhenExtraMissing:
    """Simulate the missing-[dashboard]-extra case and assert actionable errors."""

    @pytest.fixture
    def simulate_missing_dash(self, monkeypatch):
        """Make `import dash` / `dash_bootstrap_components` raise ImportError.

        Mirrors a base install where the optional extra is absent. We patch
        builtins.__import__ to reject the dash packages and evict any already
        imported dash modules / cached py_visualize.dash.app so the deferred
        import re-runs and fails the way it would on a real base install.
        """
        blocked = {"dash", "dash_bootstrap_components"}

        def _is_blocked(mod_name):
            return (
                mod_name in blocked
                or mod_name.split(".")[0] in blocked
                or mod_name == "py_visualize.dash.app"
            )

        # Evict so the lazy import actually re-executes the blocked import.
        # Keep the original module objects and put them back: later tests
        # imported dbc.Table at collection time, and a fresh import is a
        # different class, so isinstance checks fail for the rest of the run.
        saved = {}
        for mod_name in list(sys.modules):
            if _is_blocked(mod_name):
                saved[mod_name] = sys.modules.pop(mod_name)

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name in blocked or name.split(".")[0] in blocked:
                raise ImportError(f"No module named '{name}' (simulated missing extra)")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        yield
        # monkeypatch restores __import__. Drop anything imported while dash
        # was blocked, then restore the modules this fixture removed.
        sys.modules.pop("py_visualize.dash.app", None)
        for mod_name in list(sys.modules):
            if _is_blocked(mod_name):
                del sys.modules[mod_name]
        sys.modules.update(saved)

    def test_py_visualize_still_imports_without_dash(self, simulate_missing_dash):
        """Even with dash unavailable, `import py_visualize` works."""
        for mod_name in list(sys.modules):
            if mod_name == "py_visualize" or mod_name.startswith("py_visualize."):
                del sys.modules[mod_name]

        py_visualize = importlib.import_module("py_visualize")
        assert callable(py_visualize.create_dashboard)
        assert callable(py_visualize.run_dashboard)
        # Plotting functions must still be usable references.
        assert callable(py_visualize.plot_forecast)

    def test_create_dashboard_call_raises_actionable_importerror(self, simulate_missing_dash):
        """Calling create_dashboard without the extra raises an actionable error."""
        import py_visualize

        with pytest.raises(ImportError) as exc_info:
            py_visualize.create_dashboard(None, None, None)

        message = str(exc_info.value)
        assert "[dashboard]" in message
        assert "create_dashboard" in message

    def test_run_dashboard_call_raises_actionable_importerror(self, simulate_missing_dash):
        """Calling run_dashboard without the extra raises an actionable error."""
        import py_visualize

        with pytest.raises(ImportError) as exc_info:
            py_visualize.run_dashboard(None)

        message = str(exc_info.value)
        assert "[dashboard]" in message
        assert "run_dashboard" in message
