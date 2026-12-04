"""Test-harness configuration for the Bayesian (PyMC) test suite.

WHY THIS FILE EXISTS
--------------------
On macOS the default ``multiprocessing`` start method is ``spawn``. PyMC's NUTS
sampler runs each MCMC chain in its own worker process whenever ``cores > 1``.
The PyMC engines in ``py_bayes/engines/`` call ``pm.sample(...)`` passing
``chains`` explicitly but NOT ``cores``; PyMC therefore defaults
``cores = min(chains, os.cpu_count())``. Every test in this directory uses
``chains=2`` (a few use ``chains=1``), so the default sampling fans out to two
spawned worker processes.

Under pytest those spawned workers re-import the test session, and the
combination of pytest's import machinery + PyTensor compilation + spawn
frequently DEADLOCKS: the parent process blocks forever inside a native
``join()`` while the worker processes spin at ~98% CPU.

Because the parent is stuck in a C-level ``join()``:
  * pytest-timeout's default *thread* method cannot interrupt it,
  * even the *signal* method does not reliably break the native wait, and
  * the runaway workers escape ``killpg`` by re-parenting,
so the whole ``pytest tests/`` run hangs indefinitely. This is the
infrastructure-level deadlock that froze the full suite. (Setting
``JOBLIB_MULTIPROCESSING=0`` / ``LOKY_MAX_CPU_COUNT=1`` does not help because
PyMC's chain parallelism is its own ``multiprocessing.Pool``, not joblib/loky.)

This is purely a *test-execution* concern. Production code is unaffected: real
users do not run sampling inside pytest's spawn-reimport context, and the
engines' real default is ``chains=4`` which only matters at runtime.

THE FIX (test-harness only -- no production logic changed)
----------------------------------------------------------
Wrap ``pymc.sample`` so every call made during this test session uses
``cores=1`` (single-process sampling). The number of chains is left untouched,
so statistical behaviour / convergence diagnostics (r-hat, ESS, multi-chain
divergence checks) are preserved -- only the *parallelism* of sampling changes.
Single-core sampling cannot deadlock on the spawn re-import and completes
quickly for the small models used in tests.

The patch is installed in ``pytest_configure`` (runs before collection, so it
also covers any import/collection-time sampling) and is idempotent.
"""

_PYMC_PATCHED = False


def _patch_pymc_single_core():
    """Wrap ``pymc.sample`` so every call uses cores=1. Idempotent."""
    global _PYMC_PATCHED
    if _PYMC_PATCHED:
        return
    try:
        import pymc as pm
    except Exception:
        # PyMC not installed -> nothing to patch; bayes tests handle their own
        # import guards / skips.
        _PYMC_PATCHED = True
        return

    original_sample = pm.sample

    def _single_core_sample(*args, **kwargs):
        # Force single-process sampling for the whole test session. We OVERRIDE
        # ``cores`` (rather than setdefault) because PyMC computes a >1 default
        # from ``chains`` when ``cores`` is absent -- which is exactly what
        # triggers the spawn deadlock. ``chains`` is left as the caller
        # specified, so convergence diagnostics behave identically.
        kwargs["cores"] = 1
        kwargs.setdefault("progressbar", False)
        return original_sample(*args, **kwargs)

    _single_core_sample._py_tidymodels_original = original_sample  # for debug
    pm.sample = _single_core_sample
    _PYMC_PATCHED = True


def pytest_configure(config):
    # Earliest reliable hook: runs before test collection in this directory.
    _patch_pymc_single_core()
