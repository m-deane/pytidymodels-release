"""Parse MCP optimize path arguments without starting FastMCP.

Acceptance criteria 38-40. Importing the parse helpers must not import the
FastMCP server. Constraint callables stay rejected. Ramp and cumulative JSON
objects stay allowed.
"""

import json

import pytest

from py_mcp.errors import MCPToolError


def test_parses_two_step_new_data():
    """A two-step new_data list and price bounds parse without error."""
    from py_mcp.tools.optimize import _new_data_rows, _object

    rows = _new_data_rows('[{"price": 6, "promo": 0}, {"price": 7, "promo": 1}]')
    variables = _object(
        '{"price": {"low": 5, "high": 10}}',
        "decision_vars",
        required=True,
    )
    assert rows == [
        {"price": 6, "promo": 0},
        {"price": 7, "promo": 1},
    ]
    assert variables == {"price": {"low": 5, "high": 10}}


def test_callable_constraints_rejected():
    """Callable-like constraints raise; ramp and cumulative dicts are kept."""
    from py_mcp.tools.optimize import _constraint_list

    with pytest.raises(MCPToolError):
        _constraint_list('[{"type": "callable", "code": "lambda row: 0"}]')
    with pytest.raises(MCPToolError):
        _constraint_list("[\"lambda row: row['price'] - 1\"]")
    with pytest.raises(MCPToolError):
        _constraint_list("[1]")

    ramp = _constraint_list('[{"type": "ramp", "column": "price", "max_delta": 1.0}]')
    cumulative = _constraint_list('[{"type": "cumulative", "column": "spend", "ub": 100.0}]')
    assert ramp == [{"type": "ramp", "column": "price", "max_delta": 1.0}]
    assert cumulative == [{"type": "cumulative", "column": "spend", "ub": 100.0}]


def test_horizon_above_cap_rejected():
    """A huge horizon fails before the tool copies the baseline row that many times."""
    from py_mcp.tools.optimize import _MAX_HORIZON, _horizon_steps

    with pytest.raises(MCPToolError, match="too large"):
        _horizon_steps(_MAX_HORIZON + 1)
    assert _horizon_steps(_MAX_HORIZON) == _MAX_HORIZON


def test_new_data_above_cap_rejected():
    """A huge new_data list is rejected the same way as an oversized horizon."""
    from py_mcp.tools.optimize import _MAX_HORIZON, _new_data_rows

    payload = json.dumps([{"price": 1}] * (_MAX_HORIZON + 1))
    with pytest.raises(MCPToolError, match="too large"):
        _new_data_rows(payload)


def test_invalid_json_raises():
    """Invalid new_data or decision_vars JSON raises MCPToolError, not JSONDecodeError."""
    from py_mcp.tools.optimize import _new_data_rows, _object

    with pytest.raises(MCPToolError) as new_data_error:
        _new_data_rows("{not-json")
    assert not isinstance(new_data_error.value, json.JSONDecodeError)
    assert isinstance(new_data_error.value.__cause__, json.JSONDecodeError)

    with pytest.raises(MCPToolError) as decision_error:
        _object("{not-json", "decision_vars", required=True)
    assert not isinstance(decision_error.value, json.JSONDecodeError)
    assert isinstance(decision_error.value.__cause__, json.JSONDecodeError)
