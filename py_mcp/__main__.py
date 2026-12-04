"""
CLI entry point for the py-tidymodels MCP server.

Usage:
    python -m py_mcp                         # STDIO transport (Claude Desktop)
    python -m py_mcp --transport http        # HTTP transport
    python -m py_mcp --transport http --port 8001
    MCP_AUTH_TOKEN=<secret> python -m py_mcp --transport http --host 0.0.0.0

HTTP on a non-loopback host requires MCP_AUTH_TOKEN (bearer token); the server
exits with status 2 otherwise. CORS_ORIGINS (comma-separated) enables CORS.
"""

import argparse
import ipaddress
import logging
import sys

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost"}


def _is_loopback(host: str) -> bool:
    host = (host or "").strip().strip("[]")
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_http_auth(host: str, token: str):
    """Return an error message when HTTP would be exposed without auth, else None.

    Binding to a loopback address is allowed without a token. Any other address
    (including 0.0.0.0 / ::, which listen on every interface) requires
    MCP_AUTH_TOKEN, since every tool would otherwise be callable by anyone who
    can reach the port.
    """
    if _is_loopback(host) or token:
        return None
    return (
        f"Refusing to serve HTTP on non-loopback host {host!r} without authentication. "
        "Set MCP_AUTH_TOKEN to a long random secret (clients then send "
        "'Authorization: Bearer <token>'), or bind to 127.0.0.1."
    )


def build_http_middleware(cors_origins: str) -> list:
    """Build the ASGI middleware list for the HTTP transport from CORS_ORIGINS."""
    origins = [o.strip() for o in (cors_origins or "").split(",") if o.strip()]
    if not origins:
        return []
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware

    return [
        Middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["mcp-session-id"],
        )
    ]


def main():
    parser = argparse.ArgumentParser(
        description="py-tidymodels MCP Server",
        prog="py_mcp",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=None,
        help="Transport type (default: from MCP_TRANSPORT env var or 'stdio')",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="HTTP bind address (default: from MCP_HOST env var or '127.0.0.1')",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP port (default: from MCP_PORT env var or 8001)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Logging level (default: from LOG_LEVEL env var or 'INFO')",
    )

    args = parser.parse_args()

    # Import after parsing to avoid slow imports on --help
    from py_mcp.config import settings
    from py_mcp.server import mcp

    # Resolve settings: CLI args > env vars > defaults
    transport = args.transport or settings.transport
    host = args.host or settings.host
    port = args.port or settings.port
    log_level = args.log_level or settings.log_level

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    logger = logging.getLogger("py_mcp")
    logger.info(f"Starting py-tidymodels MCP server (transport={transport})")

    if transport == "stdio":
        mcp.run(transport="stdio")
    elif transport == "http":
        problem = check_http_auth(host, settings.auth_token)
        if problem:
            print(f"py_mcp: {problem}", file=sys.stderr)
            sys.exit(2)
        if settings.auth_token:
            from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

            mcp.auth = StaticTokenVerifier(
                tokens={settings.auth_token: {"client_id": "py_mcp_client", "scopes": []}}
            )
            logger.info("HTTP bearer-token authentication enabled")
        mcp.run(
            transport="streamable-http",
            host=host,
            port=port,
            middleware=build_http_middleware(settings.cors_origins),
        )
    else:
        print(f"Unknown transport: {transport}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
