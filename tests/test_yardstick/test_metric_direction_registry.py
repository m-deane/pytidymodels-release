"""py_tune and WorkflowSet ranking must agree on a registered custom metric."""

import pytest

from py_tune.racing import _is_maximize_metric
from py_workflowsets.workflowset import _is_lower_better
from py_yardstick import get_metric_direction, register_metric_direction


def test_unregistered_custom_metric_minimises_everywhere():
    name = "zz_unregistered_hit_rate"
    assert get_metric_direction(name) is None
    # unified fallback: every path minimises an unregistered name (with a UserWarning)
    with pytest.warns(UserWarning):
        assert _is_maximize_metric(name) is False
    with pytest.warns(UserWarning):
        assert _is_lower_better(name) is True


def test_registered_maximize_metric_agrees_everywhere():
    register_metric_direction("zz_signal_ic", "maximize")
    assert _is_maximize_metric("zz_signal_ic") is True
    assert _is_lower_better("zz_signal_ic") is False


def test_registered_minimize_metric_agrees_everywhere():
    register_metric_direction("ZZ_Tracking_Cost", "minimize")
    assert _is_maximize_metric("zz_tracking_cost") is False
    assert _is_lower_better("zz_tracking_cost") is True


def test_invalid_direction_rejected():
    with pytest.raises(ValueError):
        register_metric_direction("zz_x", "bigger")
