"""One joblib loky pool user at a time in the server process.

joblib keeps one process-wide loky executor. When a ``Parallel`` call needs
an executor with other settings (a different ``n_jobs`` changes the worker
environment), ``get_reusable_executor`` shuts the old one down while holding
loky's module lock, and waits for the old executor's manager thread. If
another thread's ``Parallel`` is still running on that executor, the manager
thread is busy dispatching that call's next batch, which needs the same lock.
Neither side can move, and every later loky call in the process blocks on the
lock. joblib 1.6.0 does this in under a minute with three threads calling
``Parallel(n_jobs=2|3|4, backend="loky")`` (``tests/test_loky_guard.py``).

The server runs model code on several threads at once (workflow runs, Signals
as-of jobs, backtests, forecast and conformal routes), and the library and
MAPIE start loky pools from all of them. ``install_loky_guard`` registers a
loky backend that lets one thread at a time hold the pool from ``configure``
to ``terminate``. A call from another thread while the pool is held runs
sequentially in its own thread (joblib's ``SequentialBackend``, same results)
instead of rotating the executor under the holder, and instead of waiting:
a Signals as-of job can hold the pool for many minutes, and a forecast's
conformal interval should not queue behind it. A thread that already holds
the pool may start a nested call on it.
"""

from __future__ import annotations

import threading
from typing import Optional

from joblib import register_parallel_backend
from joblib._parallel_backends import FallbackToBackend, LokyBackend, SequentialBackend


class _LokySlot(object):
    """A slot the holding thread may take again; any thread may release it.

    joblib can terminate a backend from a thread other than the caller's
    (a generator closed early), so ownership is not checked on release.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: Optional[int] = None
        self._depth = 0

    def try_acquire(self) -> bool:
        """Take the slot when it is free or already this thread's; never wait."""
        me = threading.get_ident()
        with self._lock:
            if self._owner is not None and self._owner != me:
                return False
            self._owner = me
            self._depth += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._depth == 0:
                return
            self._depth -= 1
            if self._depth == 0:
                self._owner = None

    @property
    def held(self) -> bool:
        with self._lock:
            return self._owner is not None


LOKY_SLOT = _LokySlot()


class SerialLokyBackend(LokyBackend):
    """The loky backend, holding ``LOKY_SLOT`` while it has a pool; sequential when another thread holds it."""

    def configure(self, n_jobs=1, parallel=None, **kwargs):
        if self.effective_n_jobs(n_jobs) == 1:
            # Raises FallbackToBackend(SequentialBackend): no pool, no wait.
            return super().configure(n_jobs=n_jobs, parallel=parallel, **kwargs)
        if not LOKY_SLOT.try_acquire():
            # Another thread holds the pool: run this call in the calling thread.
            raise FallbackToBackend(SequentialBackend(nesting_level=self.nesting_level))
        try:
            n_workers = super().configure(n_jobs=n_jobs, parallel=parallel, **kwargs)
        except BaseException:
            LOKY_SLOT.release()
            raise
        self._holds_loky_slot = True
        return n_workers

    def terminate(self):
        try:
            super().terminate()
        finally:
            if getattr(self, "_holds_loky_slot", False):
                self._holds_loky_slot = False
                LOKY_SLOT.release()


_installed = False


def install_loky_guard() -> None:
    """Make ``backend="loky"`` (joblib's default) the guarded backend. Idempotent."""
    global _installed
    if _installed:
        return
    register_parallel_backend("loky", SerialLokyBackend)
    _installed = True
