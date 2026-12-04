"""weighted_interval_score must be ranked lower-is-better by the MCP tools (D-WIS)."""

import inspect

from py_yardstick.directions import get_metric_direction


def test_yardstick_registers_wis_as_minimize():
    assert get_metric_direction("weighted_interval_score") == "minimize"


def test_mcp_is_minimize_honours_registered_direction():
    from py_mcp.tools.tuning import _is_minimize

    assert _is_minimize("weighted_interval_score") is True
    assert _is_minimize("rmse") is True
    assert _is_minimize("r_squared") is False


def test_mcp_workflowset_rankers_use_shared_direction():
    import py_mcp.tools.workflowsets as ws

    src = inspect.getsource(ws)
    assert "_MINIMIZE = {" not in src
    assert src.count("ascending = _is_minimize(metric)") == 2


def test_metric_info_lists_wis():
    from py_mcp.tools._model_constants import METRIC_INFO

    assert "weighted_interval_score" in METRIC_INFO["probabilistic"]
