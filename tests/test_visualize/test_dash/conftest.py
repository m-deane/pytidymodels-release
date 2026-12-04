"""Shared fixtures for dash tests."""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_outputs():
    """Create sample outputs DataFrame matching extract_outputs() format."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D")

    # Create data for two models
    data = []
    for model_name in ["model_a", "model_b"]:
        actuals = np.random.randn(n) * 10 + 100
        fitted = actuals + np.random.randn(n) * 2

        model_data = pd.DataFrame(
            {
                "date": dates,
                "actuals": actuals,
                "fitted": fitted,
                "forecast": fitted,
                "residuals": actuals - fitted,
                "split": ["train"] * 70 + ["test"] * 30,
                "model": [model_name] * n,
                "model_group_name": ["default"] * n,
                "group": ["all"] * n,
            }
        )
        data.append(model_data)

    return pd.concat(data, ignore_index=True)


@pytest.fixture
def sample_coefficients():
    """Create sample coefficients DataFrame matching extract_outputs() format."""
    data = []
    for model_name in ["model_a", "model_b"]:
        model_data = pd.DataFrame(
            {
                "variable": ["(Intercept)", "x1", "x2", "x3"],
                "coefficient": [10.5, 2.3, -1.1, 0.5],
                "std_error": [0.5, 0.1, 0.2, 0.15],
                "p_value": [0.001, 0.01, 0.05, 0.12],
                "vif": [1.0, 1.2, 2.5, 1.8],
                "z_stat": [21.0, 23.0, -5.5, 3.3],
                "model": [model_name] * 4,
                "model_group_name": ["default"] * 4,
                "group": ["all"] * 4,
            }
        )
        data.append(model_data)

    return pd.concat(data, ignore_index=True)


@pytest.fixture
def sample_stats():
    """Create sample stats DataFrame matching extract_outputs() format."""
    data = []
    for model_name in ["model_a", "model_b"]:
        for split in ["train", "test"]:
            model_data = pd.DataFrame(
                {
                    "metric": ["rmse", "mae", "smape", "rsq"],
                    "value": [2.1, 1.5, 5.2, 0.85] if split == "train" else [2.5, 1.8, 6.1, 0.78],
                    "split": [split] * 4,
                    "model": [model_name] * 4,
                    "model_group_name": ["default"] * 4,
                    "group": ["all"] * 4,
                }
            )
            data.append(model_data)

    return pd.concat(data, ignore_index=True)


@pytest.fixture
def sample_processed_data():
    """Create sample processed data from recipe.bake()."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D")

    return pd.DataFrame(
        {
            "date": dates,
            "x1": np.random.randn(n) * 5 + 10,
            "x2": np.random.randn(n) * 3 + 5,
            "x3": np.random.randn(n) * 2 + 3,
            "y": np.random.randn(n) * 10 + 100,
            "split": ["train"] * 70 + ["test"] * 30,
        }
    )


@pytest.fixture
def sample_cv_results():
    """Create sample CV results DataFrame."""
    data = []
    for fold in range(1, 6):
        for model_name in ["model_a", "model_b"]:
            fold_data = pd.DataFrame(
                {
                    "fold": [fold],
                    "model": [model_name],
                    "rmse": [2.0 + np.random.rand() * 0.5],
                    "mae": [1.5 + np.random.rand() * 0.3],
                    "rsq": [0.8 + np.random.rand() * 0.1],
                }
            )
            data.append(fold_data)

    return pd.concat(data, ignore_index=True)


@pytest.fixture
def empty_dataframe():
    """Create an empty DataFrame."""
    return pd.DataFrame()


@pytest.fixture
def single_model_outputs(sample_outputs):
    """Filter outputs to single model."""
    return sample_outputs[sample_outputs["model"] == "model_a"].copy()


@pytest.fixture
def single_model_coefficients(sample_coefficients):
    """Filter coefficients to single model."""
    return sample_coefficients[sample_coefficients["model"] == "model_a"].copy()


@pytest.fixture
def single_model_stats(sample_stats):
    """Filter stats to single model."""
    return sample_stats[sample_stats["model"] == "model_a"].copy()
