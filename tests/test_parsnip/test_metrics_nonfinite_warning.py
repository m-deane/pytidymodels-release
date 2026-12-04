"""metrics_utils must say when it drops non-finite rows instead of doing so silently."""

import warnings

import numpy as np
import pytest

from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def test_nonfinite_rows_warn_with_count():
    actuals = np.array([1.0, 2.0, 3.0, 4.0])
    fitted = np.array([1.1, np.nan, 2.9, 4.2])
    with pytest.warns(UserWarning, match="dropped 1 of 4"):
        metrics = calculate_engine_metrics(actuals, fitted)
    assert np.isfinite(metrics["rmse"])


def test_finite_inputs_do_not_warn():
    actuals = np.array([1.0, 2.0, 3.0])
    fitted = np.array([1.1, 2.1, 2.9])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        calculate_engine_metrics(actuals, fitted)
