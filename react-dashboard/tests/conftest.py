"""Dashboard pytest session fixtures.

The library suite clears warning registries in ``tests/conftest.py``. That
file is not a parent of this directory, so a repeated RuntimeWarning (for
example the mase training-series skip) was recorded once and then invisible
to a later ``catch_warnings`` assertion.
"""

import sys
import warnings

import pytest


@pytest.fixture(autouse=True)
def _clear_warning_registries():
    saved_filters = warnings.filters[:]
    saved_warn = warnings.warn
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        reg = getattr(mod, "__warningregistry__", None)
        if isinstance(reg, dict):
            reg.clear()
    yield
    warnings.filters[:] = saved_filters
    warnings.warn = saved_warn
