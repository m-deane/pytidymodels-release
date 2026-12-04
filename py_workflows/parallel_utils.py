"""
Loky-based parallel processing utilities for py-tidymodels.

Uses joblib with loky backend for true multiprocessing. This is now possible
because formulaic's ModelSpec is fully picklable (unlike patsy's DesignInfo).

Key advantages of loky over threading:
- True multiprocessing - bypasses GIL for CPU-bound tasks
- Full parallelism for model fitting and hyperparameter tuning
- Significant speedup (3-6x) compared to threading (~1.2x)
- Robust process management and memory handling

This is the canonical implementation. Higher layers (py_tune, py_workflowsets)
re-export from here to maintain correct dependency direction: higher layers
import lower ones, never the reverse.
"""

import os
import warnings
import contextlib
from typing import Callable, List, Any, Optional, Iterable, Tuple

from joblib import Parallel, delayed

# The start-method and per-worker thread-cap helpers live in Layer 0 so that
# py_recipes, which may not import this package, applies the same caps to its
# own joblib pools. They are re-exported here for existing imports.
from py_core.worker_threads import (  # noqa: F401
    _ENV_AWARE_START_METHODS,
    _LOKY_START_METHODS,
    _THREAD_LIMIT_VARS,
    _worker_thread_env,
    _worker_thread_limits,
    apply_loky_start_method,
    outer_parallel_scope,
)

# Try to import tqdm for progress bars (optional dependency via prophet)
try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    tqdm = None


# ----------------------------------------------------------------------------
# OOM guard for large group counts
# ----------------------------------------------------------------------------
# When ``n_jobs=-1`` fans out one worker per group across a panel/nested fit,
# each loky worker holds its own copy of the per-group data + a fitted model.
# At a high group count (e.g. 120+ groups) this can exhaust system memory and
# trigger an OS OOM kill. To prevent that, when the group count crosses
# ``OOM_GROUP_THRESHOLD`` we cap the resolved worker count to
# ``MAX_WORKERS_LARGE_GROUPS`` and emit a warning so the behaviour change is
# explicit (never silent). The threshold is a heuristic — it is exposed as a
# module constant so callers/operators can tune it for their hardware.
OOM_GROUP_THRESHOLD = 120
MAX_WORKERS_LARGE_GROUPS = 4


@contextlib.contextmanager
def suppress_all_warnings():
    """Context manager to suppress all warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@contextlib.contextmanager
def tqdm_joblib(tqdm_instance):
    """
    Context manager to enable tqdm progress bar with joblib's Parallel.

    This patches joblib's batch completion callback to update the tqdm
    progress bar after each batch of tasks completes. Works with loky backend.

    Parameters
    ----------
    tqdm_instance : tqdm
        A tqdm progress bar instance to update.

    Examples
    --------
    >>> with tqdm(total=100, desc="Processing") as pbar:
    ...     with tqdm_joblib(pbar):
    ...         results = Parallel(n_jobs=4)(delayed(fn)(x) for x in items)
    """
    import joblib

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        """Callback that updates tqdm after each batch completes."""

        def __call__(self, *args, **kwargs):
            tqdm_instance.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback


def get_cpu_count() -> int:
    """
    Get the number of available CPU cores.

    Returns:
        Number of CPU cores (minimum 1 even if detection fails)
    """
    try:
        cpu_count = os.cpu_count()
        return cpu_count if cpu_count is not None else 1
    except Exception:
        return 1


def get_n_workers(n_jobs: int) -> int:
    """
    Convert n_jobs parameter to worker count.

    Parameters
    ----------
    n_jobs : int
        Number of jobs:
        - 1: Sequential execution
        - -1: Use all CPU cores
        - -2: Use all cores minus 1
        - N > 1: Use exactly N workers

    Returns
    -------
    int
        Number of workers to use.
    """
    if n_jobs == 1 or n_jobs == 0:
        return 1
    elif n_jobs == -1:
        return get_cpu_count()
    elif n_jobs < -1:
        # sklearn convention: -2 means all cores - 1, etc.
        return max(1, get_cpu_count() + n_jobs + 1)
    else:
        return n_jobs


def cap_workers_for_large_groups(n_workers: int, group_count: int, verbose: bool = False) -> int:
    """
    Cap the resolved worker count when fanning out over a large number of groups.

    Each parallel worker in a per-group (nested/panel) fit holds its own copy of
    the group's data plus a fitted model. Spawning one worker per group at high
    group counts (with ``n_jobs=-1``) can exhaust memory and trigger an OS OOM
    kill. When ``group_count`` reaches :data:`OOM_GROUP_THRESHOLD`, the worker
    count is capped to :data:`MAX_WORKERS_LARGE_GROUPS` and a ``UserWarning`` is
    emitted so the change is never silent.

    Parameters
    ----------
    n_workers : int
        The already-resolved number of workers (positive integer, where ``1``
        means sequential execution).
    group_count : int
        Number of groups that will be fit in parallel.
    verbose : bool, default False
        If True, print a note when the cap engages.

    Returns
    -------
    int
        ``n_workers`` unchanged when ``group_count < OOM_GROUP_THRESHOLD`` or
        when execution is already sequential (``n_workers <= 1``); otherwise
        ``min(n_workers, MAX_WORKERS_LARGE_GROUPS)``.

    Warnings
    --------
    UserWarning
        Emitted when the cap reduces the worker count, explaining why and
        suggesting alternatives.
    """
    # Never override an explicit sequential request, and no cap below threshold.
    if n_workers <= 1 or group_count < OOM_GROUP_THRESHOLD:
        return n_workers

    capped = min(n_workers, MAX_WORKERS_LARGE_GROUPS)
    if capped < n_workers:
        warnings.warn(
            f"Fanning out over {group_count} groups (>= {OOM_GROUP_THRESHOLD}) with "
            f"{n_workers} workers risks exhausting memory (OOM). Capping to {capped} "
            f"worker(s). Use n_jobs=1 for sequential execution, or pass an explicit "
            f"n_jobs=N <= {MAX_WORKERS_LARGE_GROUPS} to silence this warning.",
            UserWarning,
            stacklevel=3,
        )
        if verbose:
            print(
                f"  Note: Capping to {capped} workers for {group_count} groups "
                f"(OOM guard, threshold={OOM_GROUP_THRESHOLD})"
            )
    return capped


def validate_n_jobs(
    n_jobs: Optional[int],
    task_count: int,
    verbose: bool = False,
    group_count: Optional[int] = None,
) -> int:
    """
    Validate and resolve n_jobs parameter with warnings.

    Args:
        n_jobs: Number of parallel jobs
            - None or 1: Sequential execution
            - -1: Use all CPU cores
            - N > 1: Use N cores
        task_count: Number of tasks to execute
        verbose: If True, print validation messages
        group_count: Optional number of groups in a per-group (nested/panel)
            fan-out. When provided and at/above :data:`OOM_GROUP_THRESHOLD`, the
            resolved worker count is capped to :data:`MAX_WORKERS_LARGE_GROUPS`
            to prevent OOM (see :func:`cap_workers_for_large_groups`). When
            ``None`` (the default), behaviour is unchanged — backward compatible.

    Returns:
        Resolved n_jobs value (positive integer or 1 for sequential)

    Warnings:
        - If n_jobs > available CPU cores
        - If n_jobs > task_count (inefficient)
        - If group_count >= OOM_GROUP_THRESHOLD (worker count capped)
    """
    if n_jobs is None or n_jobs == 1:
        return 1

    effective_jobs = get_n_workers(n_jobs)
    cpu_count = get_cpu_count()

    # Warn if requesting more cores than available
    if effective_jobs > cpu_count:
        warnings.warn(
            f"n_jobs={effective_jobs} requested but only {cpu_count} CPU core(s) available. "
            f"This may cause oversubscription. Consider using n_jobs=-1.",
            UserWarning,
            stacklevel=3,
        )

    # Warn if more workers than tasks (inefficient)
    if effective_jobs > task_count and task_count > 0:
        effective_jobs = min(effective_jobs, task_count)
        if verbose:
            print(f"  Note: Using {effective_jobs} workers (limited by {task_count} tasks)")

    # Cap workers when fanning out over a large number of groups (OOM guard).
    if group_count is not None:
        effective_jobs = cap_workers_for_large_groups(effective_jobs, group_count, verbose=verbose)

    return effective_jobs


def format_parallel_info(n_jobs: int, task_count: int, task_type: str) -> str:
    """
    Format informative message about parallel execution.

    Args:
        n_jobs: Resolved number of jobs
        task_count: Number of tasks
        task_type: Description of tasks (e.g., "CV folds", "workflows")

    Returns:
        Formatted info string
    """
    cpu_count = get_cpu_count()

    if n_jobs == 1:
        return f"Processing {task_count} {task_type} (sequential)"
    else:
        core_info = f"{n_jobs}/{cpu_count} cores" if n_jobs < cpu_count else f"{n_jobs} cores"
        return f"Processing {task_count} {task_type} using {core_info} (loky)"


def parallel_map(
    func: Callable[[Any], Any],
    items: Iterable[Any],
    n_jobs: int = 1,
    verbose: bool = False,
    desc: str = "Processing",
    return_exceptions: bool = True,
    show_progress: bool = False,
) -> List[Any]:
    """
    Apply function to items in parallel using joblib with loky backend.

    Uses true multiprocessing via loky for significant speedup on CPU-bound
    tasks. This is enabled by formulaic's picklable ModelSpec objects.

    Parameters
    ----------
    func : Callable[[Any], Any]
        Function to apply to each item.
    items : Iterable[Any]
        Items to process.
    n_jobs : int, default 1
        Number of parallel workers:
        - 1: Sequential execution (default)
        - -1: Use all available CPU cores
        - N > 1: Use N workers
    verbose : bool, default False
        If True, show detailed progress text messages.
    desc : str, default "Processing"
        Description for progress output.
    return_exceptions : bool, default True
        If True, catch exceptions and return them in results.
        If False, raise first exception immediately.
    show_progress : bool, default False
        If True, show a tqdm progress bar instead of verbose text.
        Takes precedence over verbose when both are True.

    Returns
    -------
    List[Any]
        Results in same order as input items.

    Examples
    --------
    >>> def process(x):
    ...     return x * 2
    >>> results = parallel_map(process, [1, 2, 3], n_jobs=2)
    >>> results
    [2, 4, 6]

    >>> # With progress bar
    >>> results = parallel_map(process, [1, 2, 3], show_progress=True)
    """
    items_list = list(items)
    n_items = len(items_list)

    if n_items == 0:
        return []

    effective_n_jobs = get_n_workers(n_jobs)

    # Determine progress mode: progress bar takes precedence
    use_progress_bar = show_progress and TQDM_AVAILABLE
    use_verbose = verbose and not use_progress_bar

    # Sequential execution
    if effective_n_jobs == 1:
        results = []

        # Create iterator with optional progress bar
        if use_progress_bar:
            iterator = tqdm(enumerate(items_list), total=n_items, desc=desc, unit="item")
        else:
            iterator = enumerate(items_list)

        for i, item in iterator:
            if use_verbose:
                print(f"  [{i+1}/{n_items}] {desc}...")
            try:
                results.append(func(item))
            except Exception as e:
                if return_exceptions:
                    results.append(e)
                else:
                    raise
        return results

    # Parallel execution with joblib/loky
    apply_loky_start_method()
    thread_env = _worker_thread_env(effective_n_jobs)
    parent_pid = os.getpid()
    if use_verbose:
        print(f"  Using {effective_n_jobs} parallel workers (loky)")
    elif use_progress_bar:
        print(f"  Using {effective_n_jobs} parallel workers (loky)")

    def safe_func(item):
        """Wrapper to catch exceptions if return_exceptions=True.

        The scope tells ensemble engines they are already inside a worker
        pool, so they stay on one thread instead of starting another pool.
        ``thread_env`` caps BLAS/OpenMP pools where the start method drops
        joblib's own caps (see ``_worker_thread_env``); not in this process,
        where a sequential fallback would cap the caller's other threads.
        """
        with outer_parallel_scope(), _worker_thread_limits(thread_env, parent_pid):
            try:
                return func(item)
            except Exception as e:
                if return_exceptions:
                    return e
                else:
                    raise

    # Use joblib with loky backend for true multiprocessing
    # verbose=0 to suppress joblib's own progress output (we handle it manually)

    if use_progress_bar:
        # With progress bar - use tqdm_joblib context manager for real-time updates
        with tqdm(total=n_items, desc=desc, unit="item") as pbar:
            with tqdm_joblib(pbar):
                results = Parallel(n_jobs=effective_n_jobs, backend="loky", verbose=0)(
                    delayed(safe_func)(item) for item in items_list
                )
    else:
        results = Parallel(n_jobs=effective_n_jobs, backend="loky", verbose=0)(
            delayed(safe_func)(item) for item in items_list
        )

    if use_verbose:
        # Count errors
        errors = [(i, str(r)) for i, r in enumerate(results) if isinstance(r, Exception)]
        if errors:
            print(f"  Warning: {len(errors)} task(s) failed")
        else:
            print(f"  Completed {n_items}/{n_items} tasks")

    return results


def parallel_starmap(
    func: Callable[..., Any],
    args_list: List[Tuple],
    n_jobs: int = 1,
    verbose: bool = False,
    desc: str = "Processing",
    show_progress: bool = False,
) -> List[Any]:
    """
    Like parallel_map but unpacks arguments from tuples.

    Parameters
    ----------
    func : Callable[..., Any]
        Function to apply with unpacked arguments.
    args_list : List[Tuple]
        List of argument tuples.
    n_jobs : int, default 1
        Number of parallel workers.
    verbose : bool, default False
        Show progress.
    desc : str, default "Processing"
        Progress description.
    show_progress : bool, default False
        If True, show a tqdm progress bar instead of verbose text.

    Returns
    -------
    List[Any]
        Results in same order as input.

    Examples
    --------
    >>> def add(a, b):
    ...     return a + b
    >>> results = parallel_starmap(add, [(1, 2), (3, 4)], n_jobs=2)
    >>> results
    [3, 7]
    """

    def wrapper(args):
        return func(*args)

    return parallel_map(
        wrapper, args_list, n_jobs=n_jobs, verbose=verbose, desc=desc, show_progress=show_progress
    )


def get_joblib_backend() -> str:
    """
    Get the parallel backend type.

    Returns:
        'loky' - using joblib with loky backend for true multiprocessing
    """
    return "loky"


# ============================================================================
# CV Truth/Prediction Alignment
# ============================================================================


def align_truth_to_baked(
    test_data: "Any",
    baked: "Any",
    outcome: str,
) -> "Any":
    """
    Align truth values from ``test_data`` to the rows that survived recipe baking.

    Recipe steps such as ``step_naomit`` (after ``step_lag``) drop leading NaN
    rows; ``step_outlier(strategy='remove')`` drops arbitrary interior rows.
    In both cases the baked DataFrame retains the *original* integer index of
    the surviving rows.  We use that index to slice the corresponding truth
    values from ``test_data``, giving exact row alignment regardless of *where*
    rows were removed.

    Parameters
    ----------
    test_data : pd.DataFrame
        The raw (un-baked) test split, still carrying all original rows.
    baked : pd.DataFrame
        The baked test predictors, whose index is a subset of
        ``test_data.index``.
    outcome : str
        Name of the outcome column in ``test_data``.

    Returns
    -------
    pd.Series
        Truth values with a reset integer index (0, 1, 2, …) aligned
        one-to-one with the rows of ``baked``.

    Raises
    ------
    ValueError
        If ``baked.index`` is not a subset of ``test_data.index``.  This
        guards against a recipe that silently reset its index, which would
        make alignment impossible and produce wrong metrics.
    ValueError
        If the intersection is empty (no surviving rows → no metrics possible).
    """
    import pandas as pd

    surviving_idx = baked.index
    test_idx = test_data.index

    # Fast path: baked index is already aligned (e.g. no rows were dropped)
    if len(surviving_idx) == len(test_idx) and (surviving_idx == test_idx).all():
        return test_data[outcome].reset_index(drop=True)

    # Validate that baked.index is a subset of test_data.index
    missing = surviving_idx.difference(test_idx)
    if len(missing) > 0:
        raise ValueError(
            f"align_truth_to_baked: baked index contains {len(missing)} label(s) not found in "
            f"test_data.index.  This usually means a recipe step called reset_index() on baked "
            f"data, destroying the original labels needed for alignment.  "
            f"First few missing labels: {missing[:5].tolist()}"
        )

    if len(surviving_idx) == 0:
        raise ValueError("align_truth_to_baked: no rows survived baking — cannot compute metrics.")

    return test_data.loc[surviving_idx, outcome].reset_index(drop=True)


def check_windows_compatibility(verbose: bool = False) -> bool:
    """
    Check if parallel execution is compatible with Windows.

    Returns:
        True - loky/joblib works on all platforms including Windows
    """
    return True


__all__ = [
    "get_cpu_count",
    "get_n_workers",
    "validate_n_jobs",
    "cap_workers_for_large_groups",
    "OOM_GROUP_THRESHOLD",
    "MAX_WORKERS_LARGE_GROUPS",
    "format_parallel_info",
    "parallel_map",
    "parallel_starmap",
    "suppress_all_warnings",
    "tqdm_joblib",
    "get_joblib_backend",
    "check_windows_compatibility",
    "align_truth_to_baked",
]
