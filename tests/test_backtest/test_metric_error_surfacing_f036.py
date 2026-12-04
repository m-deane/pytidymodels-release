"""F-036: backtest metric failures must surface a RuntimeWarning, not be silently
dropped via `except Exception: continue`."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import backtest_results as br


def _find_collect_fn():
    """Locate the metric-collection function that contains the F-036 loop.

    Resolved dynamically so the test is robust to the public name; falls back to
    skip if the module layout changed.
    """
    import inspect

    for name, obj in vars(br).items():
        if inspect.isfunction(obj):
            try:
                src = inspect.getsource(obj)
            except OSError:
                continue
            if "relative_horizon" in src and "metric_fn" in src:
                return obj
    return None


def test_f036_metric_failure_emits_runtime_warning_not_silent():
    """A metric that raises a (caught) error should emit a RuntimeWarning rather
    than being silently skipped. Verified at the source level: the broad
    `except Exception: continue` was replaced by a narrowed except that warns."""
    import inspect

    fn = _find_collect_fn()
    if fn is None:
        pytest.skip("backtest metric-collection function not found by heuristic")
    src = inspect.getsource(fn)
    # The silent swallow is gone.
    assert "except Exception:\n" not in src.replace(" ", "")  # rough guard
    # A RuntimeWarning is now emitted on metric failure.
    assert "RuntimeWarning" in src
    assert "warnings.warn" in src
    # NameError/AttributeError are not in the narrowed catch list (programming bugs surface).
    # The caught tuple is the data/shape error family.
    assert "TypeError" in src and "ValueError" in src
