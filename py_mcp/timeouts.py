"""
Run heavy tool computations in a killable worker process (F-6).

A Python thread cannot be stopped, so a runaway tune would block the server
forever. ``run_with_timeout`` runs a picklable, module-level function in a
fresh ``spawn`` process and terminates it when ``COMPUTATION_TIMEOUT_SECONDS``
elapses, raising a ``TIMEOUT`` ``MCPToolError`` instead.

``spawn`` (not ``fork``) is used deliberately: the server process runs an
asyncio loop and worker threads, and forking such a process is unsafe.
"""

from __future__ import annotations

import logging
import multiprocessing
import threading
import time
from typing import Any, Callable, Optional

from py_mcp.errors import MCPToolError

logger = logging.getLogger("py_mcp.timeouts")

# Grace period for a terminated worker to exit before it is SIGKILLed.
_TERMINATE_GRACE_SECONDS = 5.0


def current_timeout_seconds() -> float:
    """The configured computation timeout (<= 0 disables the worker process)."""
    from py_mcp import config

    return float(config.settings.computation_timeout_seconds)


# ``report_progress`` destination. In a worker process it is the result pipe
# (set by ``_worker``); for in-process runs (timeout <= 0) it is a per-thread
# callback installed by ``run_with_timeout``.
_WORKER_SEND: Optional[Callable[[float, Optional[float], Optional[str]], None]] = None
_LOCAL = threading.local()

# How often the parent wakes to relay progress / check for cancellation.
POLL_INTERVAL_SECONDS = 0.5

ProgressFn = Callable[[float, Optional[float], Optional[str]], None]
HeartbeatFn = Callable[[float, float], None]


def report_progress(
    progress: float, total: Optional[float] = None, message: Optional[str] = None
) -> None:
    """Report progress from inside a computation run by ``run_with_timeout``.

    Safe to call anywhere: it is a no-op when nobody is listening, and a
    failure to deliver a progress message never breaks the computation.
    """
    fn = getattr(_LOCAL, "progress", None) or _WORKER_SEND
    if fn is None:
        return
    try:
        fn(float(progress), None if total is None else float(total), message)
    except Exception:  # noqa: BLE001 - progress is best-effort
        logger.debug("progress report dropped", exc_info=True)


def _worker(conn, func: Callable[..., Any], kwargs: dict) -> None:
    global _WORKER_SEND
    _WORKER_SEND = lambda p, t, m: conn.send(("progress", (p, t, m)))  # noqa: E731
    try:
        result = func(**kwargs)
        conn.send(("ok", result))
    except BaseException as exc:  # noqa: BLE001 - shipped back to the parent
        try:
            conn.send(("error", exc))
        except Exception:
            # Unpicklable exception: send a faithful text description instead.
            conn.send(("error_text", (type(exc).__name__, str(exc))))
    finally:
        conn.close()


def _stop(proc) -> None:
    if proc.is_alive():
        proc.terminate()
        proc.join(_TERMINATE_GRACE_SECONDS)
    if proc.is_alive():
        proc.kill()
        proc.join(_TERMINATE_GRACE_SECONDS)


def run_with_timeout(
    func: Callable[..., Any],
    kwargs: dict,
    *,
    tool_name: str,
    timeout: float | None = None,
    on_progress: Optional[ProgressFn] = None,
    heartbeat: Optional[HeartbeatFn] = None,
) -> Any:
    """Call ``func(**kwargs)`` in a worker process, bounded by ``timeout`` seconds.

    ``func`` must be a module-level function and ``kwargs``/the return value
    must be picklable. Exceptions raised in the worker are re-raised here.
    With ``timeout <= 0`` the call runs in-process (no limit).

    While waiting, the parent wakes every ``POLL_INTERVAL_SECONDS``:

    * messages the worker sent with :func:`report_progress` are passed to
      ``on_progress(progress, total, message)``;
    * ``heartbeat(elapsed, timeout)`` is called. It may report elapsed-time
      progress and may raise (e.g. on client cancellation) -- the worker is then
      terminated before the exception propagates, so a cancelled call never
      leaves a computation running.
    """
    if timeout is None:
        timeout = current_timeout_seconds()
    if timeout <= 0:
        previous = getattr(_LOCAL, "progress", None)
        _LOCAL.progress = on_progress
        try:
            return func(**kwargs)
        finally:
            _LOCAL.progress = previous

    mp = multiprocessing.get_context("spawn")
    recv_conn, send_conn = mp.Pipe(duplex=False)
    proc = mp.Process(target=_worker, args=(send_conn, func, kwargs), daemon=True)
    started = time.monotonic()
    proc.start()
    send_conn.close()
    deadline = started + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop(proc)
                logger.warning("%s exceeded the %.0fs computation timeout", tool_name, timeout)
                raise MCPToolError(
                    f"{tool_name} did not finish within {timeout:g}s",
                    "The computation was stopped by the server's COMPUTATION_TIMEOUT_SECONDS limit",
                    "Reduce the search (fewer iterations/generations, a smaller population "
                    "or grid, fewer cv_folds) or ask the operator to raise "
                    "COMPUTATION_TIMEOUT_SECONDS",
                    code="TIMEOUT",
                )
            if recv_conn.poll(min(POLL_INTERVAL_SECONDS, remaining)):
                try:
                    status, payload = recv_conn.recv()
                except EOFError:
                    proc.join(_TERMINATE_GRACE_SECONDS)
                    raise MCPToolError(
                        f"{tool_name} worker process exited unexpectedly "
                        f"(exit code {proc.exitcode})",
                        "The computation crashed before returning a result",
                        "Check the server log; retry with smaller inputs",
                    ) from None
                if status == "progress":
                    if on_progress is not None:
                        on_progress(*payload)
                    continue
                break
            if heartbeat is not None:
                heartbeat(time.monotonic() - started, timeout)
    finally:
        recv_conn.close()
        if proc.is_alive():
            proc.join(2.0)  # normal exit after sending the result
        _stop(proc)
        logger.debug("%s worker finished in %.2fs", tool_name, time.monotonic() - started)

    if status == "ok":
        return payload
    if status == "error":
        raise payload
    exc_name, message = payload
    raise MCPToolError(f"{exc_name}: {message}", "Computation failed in the worker process")
