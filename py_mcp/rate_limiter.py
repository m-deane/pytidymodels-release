"""Simple in-memory rate limiter for MCP tool calls."""

import time
import threading
from collections import defaultdict


class RateLimiter:
    """Token bucket rate limiter for MCP tool invocations.

    Tracks calls per (client_id, tool_name) key within a sliding time window.
    Thread-safe via a reentrant lock.

    Usage in a tool handler::

        from fastmcp import Context

        @mcp.tool()
        async def my_tool(ctx: Context) -> str:
            limiter = ctx.lifespan_context.rate_limiter
            if not limiter.check("my_tool"):
                remaining = limiter.remaining("my_tool")
                return f"Rate limited. Try again shortly. ({remaining} calls remaining)"
            # ... normal tool logic ...
    """

    def __init__(self, max_calls: int = 60, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._calls: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def check(self, tool_name: str, client_id: str = "default") -> bool:
        """Check if a tool call is allowed and record it.

        Returns True if the call is within the rate limit, False otherwise.
        """
        key = f"{client_id}:{tool_name}"
        now = time.monotonic()

        with self._lock:
            # Remove expired entries
            self._calls[key] = [t for t in self._calls[key] if now - t < self.window_seconds]

            if len(self._calls[key]) >= self.max_calls:
                return False

            self._calls[key].append(now)
            return True

    def remaining(self, tool_name: str, client_id: str = "default") -> int:
        """Return remaining calls allowed in the current window."""
        key = f"{client_id}:{tool_name}"
        now = time.monotonic()

        with self._lock:
            active = [t for t in self._calls.get(key, []) if now - t < self.window_seconds]
            return max(0, self.max_calls - len(active))
