"""
MCP progress notifications and cancellation for long-running tools (F-31).

Heavy tools are synchronous functions that fastmcp runs in an AnyIO worker
thread, and their computation runs in a killable worker *process*
(:func:`py_mcp.timeouts.run_with_timeout`). This module bridges the two:

* :func:`mcp_progress` returns the ``on_progress`` / ``heartbeat`` callbacks
  that ``run_with_timeout`` calls while it waits. They forward progress to the
  client with ``ctx.report_progress`` (sent only when the client supplied a
  progress token) and poll ``anyio.from_thread.check_cancelled()``. When the
  client cancels the request (``notifications/cancelled``) that call raises,
  ``run_with_timeout`` terminates the worker process, and the cancellation
  propagates -- so a cancelled tune stops consuming CPU instead of running on
  in the background.

Outside an AnyIO worker thread (direct Python calls in unit tests with a mocked
context) both callbacks degrade to no-ops.
"""

from __future__ import annotations

import logging
from typing import Optional

import anyio.from_thread

logger = logging.getLogger("py_mcp.progress")

try:  # anyio >= 4.6
    from anyio import NoEventLoopError as _NoLoop
except ImportError:  # pragma: no cover - older anyio raises RuntimeError
    _NoLoop = RuntimeError


def _send(ctx, progress: float, total: Optional[float], message: Optional[str]) -> None:
    try:
        anyio.from_thread.run(ctx.report_progress, progress, total, message)
    except (_NoLoop, RuntimeError):
        pass  # not inside an MCP request thread
    except Exception:  # noqa: BLE001 - progress is best-effort
        logger.debug("progress notification failed", exc_info=True)


def check_cancelled() -> None:
    """Raise the host's cancellation exception if the MCP request was cancelled."""
    try:
        anyio.from_thread.check_cancelled()
    except (_NoLoop, RuntimeError):
        pass


def mcp_progress(ctx, tool_name: str, *, elapsed_progress: bool = True):
    """Build ``(on_progress, heartbeat)`` callbacks for ``run_with_timeout``.

    Parameters
    ----------
    ctx : fastmcp.Context
        The tool's request context.
    tool_name : str
        Used in the progress messages.
    elapsed_progress : bool
        When True the heartbeat reports elapsed seconds against the
        computation budget (for computations without their own progress
        hooks, e.g. a tune). When False the heartbeat only checks for
        cancellation, so the computation's own fractional progress stays
        monotonic.
    """
    last = {"p": float("-inf")}

    def on_progress(progress: float, total: Optional[float], message: Optional[str]) -> None:
        if progress >= last["p"]:
            last["p"] = progress
            _send(ctx, progress, total, message)
        check_cancelled()

    def heartbeat(elapsed: float, timeout: float) -> None:
        check_cancelled()
        if elapsed_progress and elapsed >= last["p"]:
            last["p"] = elapsed
            _send(
                ctx,
                round(elapsed, 1),
                float(timeout),
                f"{tool_name}: running, {elapsed:.0f}s elapsed of a {timeout:g}s budget",
            )

    return on_progress, heartbeat
