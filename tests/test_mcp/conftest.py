"""
Shared test fixtures for MCP server tests.
"""

import multiprocessing
import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

# py_mcp.server imports fastmcp, an optional dependency. CI's main test job
# (test.yml) passes --ignore=tests/test_mcp/ to skip this package entirely,
# but that only controls which paths get collected FOR TESTS -- pytest's
# "initial conftest" bootstrap phase (pytest_load_initial_conftests) walks
# and imports every conftest.py under testpaths first, unaffected by
# --ignore/--ignore-glob, and any exception raised there (including
# pytest.importorskip's Skipped) crashes the whole run rather than being
# caught as a normal per-test skip. A plain try/except keeps this file
# importable with or without fastmcp; fixtures that need the real classes
# skip themselves at fixture-call time (a normal collection phase, where
# skips ARE handled gracefully) by checking whether the import succeeded.
try:
    from py_mcp.registries import DatasetRegistry, ModelRegistry, ResultsRegistry
    from py_mcp.server import AppState
except ImportError:
    DatasetRegistry = ModelRegistry = ResultsRegistry = AppState = None

try:
    from fastmcp import Context
except ImportError:
    Context = None


def child_pids():
    """Pids of processes already alive in this interpreter.

    joblib's reusable loky executor stays in ``active_children()`` after any
    earlier parallel fit in the same pytest process. Timeout tests compare
    against this snapshot so they only fail on a worker they themselves left
    behind.
    """
    return {p.pid for p in multiprocessing.active_children() if p.pid is not None}


def children_spawned_since(before):
    return [p for p in multiprocessing.active_children() if p.pid not in before and p.is_alive()]


def shutdown_loky_workers():
    """Stop joblib's reusable loky pool.

    A parallel fit leaves those workers in ``multiprocessing.active_children()``
    for the rest of the process. Shut the pool down between tests so a later
    timeout assertion is not looking at someone else's workers.
    """
    try:
        from joblib.externals.loky import reusable_executor
    except ImportError:
        return
    executor = reusable_executor._executor
    if executor is None:
        return
    try:
        executor.shutdown(wait=True, kill_workers=True)
    except Exception:
        return
    reusable_executor._executor = None
    reusable_executor._executor_kwargs = None


@pytest.fixture(autouse=True)
def _reap_loky_workers():
    shutdown_loky_workers()
    yield
    shutdown_loky_workers()


@pytest.fixture(autouse=True)
def _mcp_data_root(monkeypatch):
    """Point MCP_DATA_ROOT at tests/test_mcp (holds fixtures/) for every test.

    The path-containment check in ``load_dataset`` stays fully active; files
    outside this directory (e.g. ``tmp_path``) are still rejected.
    """
    try:
        import dataclasses

        import py_mcp.tools.data as data_tools
    except ImportError:
        yield
        return
    root = os.path.realpath(os.path.dirname(__file__))
    monkeypatch.setattr(
        data_tools, "settings", dataclasses.replace(data_tools.settings, data_root=root)
    )
    yield


# ---------------------------------------------------------------------------
# Mock Context helper
# ---------------------------------------------------------------------------


def make_mock_ctx(
    *,
    max_datasets: int = 5,
    max_dataset_memory_mb: int = 100,
    max_models: int = 5,
    max_results: int = 10,
    app_state=None,
):
    """Build a mock fastmcp Context carrying a fresh AppState.

    Real fastmcp ``Context`` objects have no ``.app_state`` attribute --
    server-lifespan-scoped shared state is reached through
    ``ctx.lifespan_context`` (see ``fastmcp.server.context.Context.
    lifespan_context``), which returns whatever object the server's
    ``lifespan`` context manager yielded (here, an ``AppState``).

    The mock is built with ``spec=Context`` rather than a bare ``MagicMock()``
    so it only exposes attributes the real ``Context`` class actually has.
    A bare ``MagicMock()`` auto-vivifies any attribute access -- including a
    stale ``ctx.app_state`` reference -- into a fresh child mock, so tool
    code reading a nonexistent attribute would silently "succeed" against
    the mock while crashing with ``AttributeError`` against a real client.
    Reading ``ctx.app_state`` off this mock raises the same ``AttributeError``
    a real ``Context`` would, so that class of bug can't hide in the test
    suite again.
    """
    if Context is None or AppState is None:
        pytest.skip("fastmcp not installed")
    if app_state is None:
        app_state = AppState(
            datasets=DatasetRegistry(max_count=max_datasets, max_memory_mb=max_dataset_memory_mb),
            models=ModelRegistry(max_count=max_models),
            results=ResultsRegistry(max_count=max_results),
        )
    ctx = MagicMock(spec=Context)
    ctx.lifespan_context = app_state
    return ctx


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_regression_df():
    """Simple regression dataset with 100 rows."""
    np.random.seed(42)
    n = 100
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def sample_ts_df():
    """Time series dataset with date column, 200 rows."""
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(100, 150, n)
    seasonal = 10 * np.sin(np.arange(n) * 2 * np.pi / 7)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": dates,
            "value": trend + seasonal + noise,
            "temperature": 15 + 10 * np.sin(np.arange(n) * 2 * np.pi / 365) + np.random.randn(n),
            "day_of_week": [d.dayofweek for d in dates],
        }
    )


@pytest.fixture
def sample_csv_string():
    """CSV string for testing inline data loading."""
    return """date,sales,price,promo
2024-01-01,100,9.99,1
2024-01-02,120,9.99,0
2024-01-03,90,10.99,0
2024-01-04,150,8.99,1
2024-01-05,110,9.99,0
2024-01-06,130,9.49,1
2024-01-07,95,10.99,0
2024-01-08,140,8.99,1
2024-01-09,105,9.99,0
2024-01-10,125,9.49,1
"""


# ---------------------------------------------------------------------------
# Registry fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dataset_registry():
    """Fresh DatasetRegistry instance."""
    if DatasetRegistry is None:
        pytest.skip("fastmcp not installed")
    return DatasetRegistry(max_count=5, max_memory_mb=100, ttl_seconds=3600)


@pytest.fixture
def model_registry():
    """Fresh ModelRegistry instance."""
    if ModelRegistry is None:
        pytest.skip("fastmcp not installed")
    return ModelRegistry(max_count=5, ttl_seconds=3600)


@pytest.fixture
def results_registry():
    """Fresh ResultsRegistry instance."""
    if ResultsRegistry is None:
        pytest.skip("fastmcp not installed")
    return ResultsRegistry(max_count=10, ttl_seconds=3600)


@pytest.fixture
def app_state(dataset_registry, model_registry, results_registry):
    """AppState with fresh registries."""
    return AppState(
        datasets=dataset_registry,
        models=model_registry,
        results=results_registry,
    )


# ---------------------------------------------------------------------------
# CSV fixture files
# ---------------------------------------------------------------------------

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def regression_csv_path():
    """Path to regression CSV fixture file."""
    return os.path.join(FIXTURES_DIR, "regression.csv")


@pytest.fixture
def timeseries_csv_path():
    """Path to time series CSV fixture file."""
    return os.path.join(FIXTURES_DIR, "timeseries.csv")
