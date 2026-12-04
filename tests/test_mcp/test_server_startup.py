"""F-1 / F-2: fastmcp version guard, module-load tracking and health resource."""

import asyncio
import json

import pytest
from fastmcp import Client

import py_mcp.server as server


@pytest.mark.mcp
class TestFastmcpVersionGuard:
    @pytest.mark.parametrize("bad", ["2.14.7", "0.4.0", "4.1.0", "5.0.0"])
    def test_unsupported_versions_exit_with_clear_message(self, bad):
        with pytest.raises(SystemExit) as exc:
            server.check_fastmcp_version(bad)
        assert "fastmcp>=3.0.0,<4.1" in str(exc.value)
        assert bad in str(exc.value)

    @pytest.mark.parametrize("ok", ["3.0.0", "3.4.7", "4.0.10", "4.0.10rc1"])
    def test_supported_versions_pass(self, ok):
        server.check_fastmcp_version(ok)

    def test_installed_version_is_supported(self):
        server.check_fastmcp_version()


@pytest.mark.mcp
class TestToolModuleLoading:
    def test_no_tool_module_failed_to_load(self):
        assert server._FAILED_TOOL_MODULES == []

    def test_health_resource_and_all_tools_listed(self):
        async def _scenario():
            async with Client(server.mcp) as client:
                tools = await client.list_tools()
                health = await client.read_resource("health://status")
                return tools, json.loads(health[0].text)

        tools, health = asyncio.run(_scenario())
        names = {t.name for t in tools}
        assert "run_vintage_backtest" in names  # governance module loaded
        assert health["status"] == "ok"
        assert health["failed_tool_modules"] == []
        assert health["tool_modules_total"] == len(server._TOOL_MODULES)
