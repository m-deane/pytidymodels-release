"""
Root conftest.py - Shared fixtures for py-tidymodels test suite.

Centralizes commonly duplicated fixtures used across multiple test packages.
These fixtures provide standard test data that can be reused without duplication.
"""

import os
import sys
import warnings

# mlflow>=3.17 refuses filesystem tracking URIs (the suites' temp ``file://``
# stores) unless this opt-out is set before a store is opened.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import pytest
import pandas as pd
import numpy as np


@pytest.fixture(autouse=True)
def _clear_warning_registries():
    """Clear __warningregistry__ and restore warnings.filters before each test.

    Two cross-test pollution vectors:
    1. Per-module __warningregistry__ dicts suppress repeated warnings.
    2. warnings.filters mutations (simplefilter/filterwarnings) persist globally.

    Also restore ``warnings.warn`` itself — some tests monkeypatch it, and a
    leaked stub breaks later ``pytest.warns`` / ``catch_warnings`` assertions
    across the long release-gate session.

    This fixture clears both before each test and restores the filter list after,
    so every test sees a fresh warning state regardless of execution order.
    """
    saved_filters = warnings.filters[:]
    saved_warn = warnings.warn
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        reg = getattr(mod, "__warningregistry__", None)
        if reg is not None and isinstance(reg, dict):
            reg.clear()
    yield
    warnings.filters[:] = saved_filters
    warnings.warn = saved_warn


# ============================================================================
# Shared DataFrame Fixtures
# ============================================================================


@pytest.fixture
def simple_regression_data():
    """Simple numeric regression DataFrame (5 rows, 2 predictors).

    Columns: y, x1, x2
    Used by: test_hardhat, test_parsnip, test_workflows
    """
    return pd.DataFrame(
        {
            "y": [100, 200, 150, 300, 250],
            "x1": [10, 20, 15, 30, 25],
            "x2": [5, 10, 7, 15, 12],
        }
    )


@pytest.fixture
def medium_regression_data():
    """Medium-sized numeric regression DataFrame (50 rows, 3 predictors).

    Columns: y, x1, x2, x3
    Used by: test_rsample, test_tune, test_workflowsets
    """
    np.random.seed(42)
    n = 50
    x1 = np.random.randn(n) * 2 + 10
    x2 = np.random.randn(n) * 3 + 5
    x3 = np.random.randn(n) * 1.5 + 3
    y = 2 * x1 + 3 * x2 - 1.5 * x3 + np.random.randn(n) * 2
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def categorical_regression_data():
    """Regression DataFrame with a categorical predictor.

    Columns: y, x, category (str with levels A, B, C)
    Used by: test_hardhat, test_parsnip
    """
    return pd.DataFrame(
        {
            "y": [100, 200, 150, 300, 250, 180],
            "x": [10, 20, 15, 30, 25, 18],
            "category": ["A", "B", "A", "C", "B", "A"],
        }
    )


@pytest.fixture
def time_series_data():
    """Time series DataFrame with date column (100 rows).

    Columns: date, value, x1
    Used by: test_rsample, test_parsnip, test_integration
    """
    np.random.seed(42)
    dates = pd.date_range(start="2020-01-01", periods=100, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "value": np.cumsum(np.random.randn(100)) + 50,
            "x1": np.random.randn(100) * 2 + 10,
        }
    )


@pytest.fixture
def grouped_data():
    """Grouped DataFrame for panel/nested modeling (3 groups x 40 rows).

    Columns: date, group, y, x1
    Used by: test_workflows, test_workflowsets, test_integration
    """
    np.random.seed(42)
    dfs = []
    for grp in ["A", "B", "C"]:
        dates = pd.date_range("2020-01-01", periods=40, freq="D")
        x1 = np.random.randn(40) * 2 + (10 if grp == "A" else 15 if grp == "B" else 8)
        y = 5 * x1 + np.random.randn(40) * 3 + 100
        dfs.append(pd.DataFrame({"date": dates, "group": grp, "y": y, "x1": x1}))
    return pd.concat(dfs, ignore_index=True)


@pytest.fixture
def prediction_pair():
    """Matched truth/estimate pair for metric testing.

    Returns: (truth: pd.Series, estimate: pd.Series)
    Used by: test_yardstick
    """
    truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
    return truth, estimate


@pytest.fixture
def classification_pair():
    """Matched binary classification data for metric testing.

    Returns: (truth: pd.Series, estimate: pd.Series, probabilities: pd.Series)
    Used by: test_yardstick
    """
    truth = pd.Series([0, 1, 0, 1, 1, 0, 1, 0])
    estimate = pd.Series([0, 1, 0, 0, 1, 0, 1, 1])
    probs = pd.Series([0.1, 0.9, 0.2, 0.4, 0.8, 0.15, 0.85, 0.6])
    return truth, estimate, probs


# ============================================================================
# Shared Feature Selection Fixtures
# ============================================================================


@pytest.fixture
def feature_selection_data():
    """Dataset for genetic algorithm feature selection tests (200 rows, 6 features).

    Columns: y, x1, x2, x3 (important), x4, x5, x6 (noise)
    Outcome: y = 3*x1 + 2*x2 + x3 + noise
    Used by: test_genetic_selection, test_nsga2_multiobjective, test_ensemble_mode,
             test_adaptive_params, test_warm_start, test_parallel_eval,
             test_diversity_maintenance
    """
    np.random.seed(42)
    n = 200
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    x4 = np.random.randn(n)
    x5 = np.random.randn(n)
    x6 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + x3 + np.random.randn(n) * 0.5
    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5,
            "x6": x6,
        }
    )


# ============================================================================
# Shared Model Fixtures
# ============================================================================


@pytest.fixture
def fitted_linear_reg(simple_regression_data):
    """A pre-fitted linear_reg model on simple data.

    Returns: ModelFit from linear_reg().fit()
    Used by: test_parsnip, test_workflows, test_integration
    """
    from py_parsnip import linear_reg

    spec = linear_reg()
    return spec.fit(simple_regression_data, "y ~ x1 + x2")


# ============================================================================
# Shared Empty/Edge Case Fixtures
# ============================================================================


@pytest.fixture
def empty_dataframe():
    """An empty DataFrame with numeric columns.

    Columns: y, x1, x2 (all empty)
    Used by: test_hardhat, test_parsnip
    """
    return pd.DataFrame(
        {
            "y": pd.Series(dtype="float64"),
            "x1": pd.Series(dtype="float64"),
            "x2": pd.Series(dtype="float64"),
        }
    )


@pytest.fixture
def single_row_dataframe():
    """A single-row DataFrame.

    Columns: y, x1, x2
    Used by: test_hardhat, test_parsnip
    """
    return pd.DataFrame({"y": [1.0], "x1": [10.0], "x2": [5.0]})
