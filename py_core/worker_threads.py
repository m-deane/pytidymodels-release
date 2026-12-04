"""Per-worker thread caps for loky process pools, whatever the start method.

joblib limits every loky worker's BLAS and OpenMP pools to ``cpu_count //
n_jobs`` by passing environment variables to loky's own process class. With
the "spawn" or "forkserver" start method (the dashboard backend sets
``LOKY_START_METHOD=spawn``) loky uses the standard library's process class,
which takes no environment, so each worker starts one thread per core and
``n`` workers run ``n * cpu_count`` threads.

This module is Layer 0 so every package that starts its own joblib pool can
apply the same caps: ``py_workflows.parallel_utils.parallel_map`` and the
direct ``Parallel`` calls in ``py_recipes``. It imports nothing from another
``py_*`` package.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Any, Callable, Optional

from joblib.externals.loky.backend.context import get_start_method, set_start_method

# joblib 1.6 does not read LOKY_START_METHOD. Pools created with no context
# call loky get_context(), which uses the method registered here and otherwise
# the built-in "loky" method. "fork" is omitted: a loky reusable executor
# rejects it.
_LOKY_START_METHODS = frozenset({"loky", "loky_init_main", "spawn", "forkserver"})

# Thread-pool variables joblib sets in each loky worker (joblib 1.6
# ``ParallelBackendBase.MAX_NUM_THREADS_VARS``).
_THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Start methods whose loky process class accepts joblib's worker environment.
# loky hands "spawn" and "forkserver" to the standard library, which drops it.
_ENV_AWARE_START_METHODS = frozenset({None, "loky", "loky_init_main"})

_OUTER_PARALLEL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "py_tidymodels_outer_parallel", default=False
)


@contextlib.contextmanager
def outer_parallel_scope():
    """Mark the current call as running inside an outer worker pool."""
    token = _OUTER_PARALLEL.set(True)
    try:
        yield
    finally:
        _OUTER_PARALLEL.reset(token)


def in_outer_parallel() -> bool:
    """True when this process is executing an outer parallel worker task."""
    return bool(_OUTER_PARALLEL.get())


def apply_loky_start_method() -> None:
    """Register ``LOKY_START_METHOD`` with vendored loky, once per process.

    No-op when the variable is unset, names a method loky will not run
    (including ``fork``), or a method was already registered.
    """
    method = (os.environ.get("LOKY_START_METHOD") or "").strip()
    if method not in _LOKY_START_METHODS:
        return
    if get_start_method() is not None:
        return
    set_start_method(method)


def _worker_thread_env(n_workers: int) -> Optional[dict]:
    """The thread caps joblib would give each of ``n_workers`` workers, or None.

    joblib limits every worker's BLAS and OpenMP pools to ``cpu_count //
    n_jobs`` (a variable already set in the parent wins) by passing environment
    variables to loky's own process class. With the "spawn" or "forkserver"
    start method loky uses the standard library's process class, which takes no
    environment, so each worker starts one thread per core. ``n_workers``
    workers then run ``n_workers * cpu_count`` threads and, on a busy host,
    small fits slow down by orders of magnitude. Returns None when joblib's own
    mechanism applies.
    """
    if get_start_method() in _ENV_AWARE_START_METHODS:
        return None
    from joblib import cpu_count

    default = str(max(cpu_count() // max(int(n_workers), 1), 1))
    return {var: os.environ.get(var, default) for var in _THREAD_LIMIT_VARS}


@contextlib.contextmanager
def _worker_thread_limits(env: Optional[dict], parent_pid: Optional[int] = None):
    """Apply ``_worker_thread_env`` inside a worker: libraries loaded later read
    the variables, pools already loaded are capped for the task.

    ``parent_pid`` is the process that built the pool. joblib can still run a
    task in that process (a ``SequentialBackend`` fallback, such as the
    dashboard's loky guard gives a second thread while another holds the
    pool), and there the caps would throttle every other thread of the caller.
    So nothing is applied when the task runs in ``parent_pid``. The variables
    are restored when the task ends.
    """
    if not env or (parent_pid is not None and os.getpid() == parent_pid):
        yield
        return
    previous = {var: os.environ.get(var) for var in env}
    os.environ.update(env)
    try:
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:  # pragma: no cover - scikit-learn depends on it
            yield
            return
        limits = {
            "openmp": int(env["OMP_NUM_THREADS"]),
            "blas": int(env["OPENBLAS_NUM_THREADS"]),
        }
        with threadpool_limits(limits=limits):
            yield
    finally:
        for var, value in previous.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


class CappedTask:
    """Picklable wrapper that runs ``func`` as one task of an outer worker pool.

    Inside the task, ``outer_parallel_scope`` tells ensemble engines to stay on
    one thread, and ``thread_env`` (from ``_worker_thread_env``) caps BLAS and
    OpenMP pools where the start method drops joblib's own caps.
    """

    def __init__(self, func: Callable[..., Any], thread_env: Optional[dict]):
        self.func = func
        self.thread_env = thread_env
        # The caps belong to worker processes only; see _worker_thread_limits.
        self.parent_pid = os.getpid()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with outer_parallel_scope(), _worker_thread_limits(self.thread_env, self.parent_pid):
            return self.func(*args, **kwargs)


def capped_worker_task(func: Callable[..., Any], n_jobs: Optional[int]) -> Callable[..., Any]:
    """Wrap ``func`` for ``joblib.Parallel(n_jobs=n_jobs)``.

    Registers ``LOKY_START_METHOD`` first, so the cap is computed for the start
    method the pool will use. When ``n_jobs`` resolves to one worker joblib
    runs the tasks in this process, so ``func`` is returned unchanged: the caps
    would otherwise be written into the caller's own environment. A task that
    joblib still runs in this process (a sequential fallback) applies no caps.
    """
    from joblib import effective_n_jobs

    n_workers = effective_n_jobs(n_jobs)
    if n_workers <= 1:
        return func
    apply_loky_start_method()
    return CappedTask(func, _worker_thread_env(n_workers))
