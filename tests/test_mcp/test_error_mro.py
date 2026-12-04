"""L-10 regression: _ERROR_MAP lookup must walk the exception MRO so subclasses
of a mapped exception get the base's message instead of the generic fallback."""

import pytest

from py_mcp.errors import handle_tool_error, MCPToolError


class _CustomValueError(ValueError):
    """A user/library ValueError subclass not present in _ERROR_MAP."""


def test_subclass_of_value_error_uses_value_error_message():
    @handle_tool_error
    def boom():
        raise _CustomValueError("bad value")

    with pytest.raises(MCPToolError) as ei:
        boom()
    # The ValueError mapping ("Invalid parameter value" / list_models suggestion)
    # must be used, NOT the generic "An unexpected error occurred" fallback.
    msg = str(ei.value)
    assert "Invalid parameter value" in msg
    assert "unexpected error occurred" not in msg


def test_module_not_found_uses_import_error_handling():
    @handle_tool_error
    def boom():
        raise ModuleNotFoundError("No module named 'foo'")

    with pytest.raises(MCPToolError) as ei:
        boom()
    msg = str(ei.value)
    # ModuleNotFoundError < ImportError → the ImportError mapping applies and the
    # package name is extracted into the install suggestion.
    assert "Required package not installed" in msg
    assert "pip install foo" in msg


def test_unmapped_exception_still_falls_back():
    class WeirdError(Exception):
        pass

    @handle_tool_error
    def boom():
        raise WeirdError("???")

    with pytest.raises(MCPToolError) as ei:
        boom()
    assert "An unexpected error occurred" in str(ei.value)
