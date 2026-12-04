"""
py-mcp: MCP Server for py-tidymodels

Exposes py-tidymodels functionality via the Model Context Protocol (MCP),
allowing LLMs like Claude to build, fit, evaluate, and forecast with
tidymodels-style workflows.

Usage:
    python -m py_mcp                    # STDIO transport (Claude Desktop)
    python -m py_mcp --transport http   # HTTP transport (multi-user)
"""

__version__ = "1.1.0"

__all__ = ["create_server", "__version__"]


def create_server():
    """Create and return the configured MCP server instance."""
    from py_mcp.server import mcp

    return mcp
