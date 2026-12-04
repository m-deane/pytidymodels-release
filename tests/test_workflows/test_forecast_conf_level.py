"""Tests for WorkflowFit.forecast() conf_level validation and conformal error handling.

Covers two surgical fixes in py_workflows/workflow.py:

- F-015: forecast() must validate ``conf_level`` is a fraction in (0, 1).
  Passing 95 (meaning 95%) previously produced alpha = 1 - 95 = -94, which is
  invalid. It now raises a clear ValueError.
- F-014: forecast() narrows the conformal-prediction except clause to
  ``NotImplementedError`` only, so genuinely-unsupported models still degrade
  gracefully (warn + point forecast) while real bugs propagate.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_workflows import Workflow
from py_parsnip import linear_reg


@pytest.fixture
def simple_ts_workflow():
    """A fitted Workflow with a date column for forecasting."""
    n = 50
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - 1.0 * x2 + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})

    # The date column is carried through the formula (matching the existing
    # tests/test_workflows/test_forecast.py pattern); it is auto-excluded from
    # the predictor matrix as a datetime column.
    wf = Workflow().add_formula("y ~ x1 + x2 + date")
    wf = wf.add_model(linear_reg().set_engine("sklearn"))
    fitted = wf.fit(df)
    return fitted


@pytest.fixture
def future_data():
    """Future exogenous predictors for a horizon-3 forecast."""
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-02-20", periods=3, freq="D"),
            "x1": rng.normal(size=3),
            "x2": rng.normal(size=3),
        }
    )


class TestForecastConfLevelValidation:
    """F-015: conf_level must be a fraction in (0, 1) exclusive."""

    def test_conf_level_95_raises_value_error(self, simple_ts_workflow):
        """conf_level=95 (a percentage) must raise a clear ValueError."""
        with pytest.raises(ValueError) as exc_info:
            simple_ts_workflow.forecast(horizon=3, conf_level=95)
        msg = str(exc_info.value)
        assert "conf_level" in msg
        # Message should steer the user toward a fraction like 0.95.
        assert "0.95" in msg or "fraction" in msg.lower()

    def test_conf_level_zero_raises_value_error(self, simple_ts_workflow):
        """conf_level=0 is out of the open interval and must raise."""
        with pytest.raises(ValueError):
            simple_ts_workflow.forecast(horizon=3, conf_level=0)

    def test_conf_level_one_raises_value_error(self, simple_ts_workflow):
        """conf_level=1 is out of the open interval and must raise."""
        with pytest.raises(ValueError):
            simple_ts_workflow.forecast(horizon=3, conf_level=1)

    def test_conf_level_negative_raises_value_error(self, simple_ts_workflow):
        """A negative conf_level must raise."""
        with pytest.raises(ValueError):
            simple_ts_workflow.forecast(horizon=3, conf_level=-0.5)

    def test_conf_level_valid_fraction_does_not_raise(self, simple_ts_workflow, future_data):
        """A valid fraction like 0.95 must not raise the validation error."""
        # Should not raise ValueError from conf_level validation. Conformal
        # may be unsupported (handled gracefully), so we only assert a result
        # comes back here.
        result = simple_ts_workflow.forecast(horizon=3, new_data=future_data, conf_level=0.95)
        assert result is not None

    def test_conf_level_none_does_not_raise(self, simple_ts_workflow, future_data):
        """conf_level=None (no intervals requested) must be accepted."""
        result = simple_ts_workflow.forecast(horizon=3, new_data=future_data, conf_level=None)
        assert result is not None


class TestForecastConformalGracefulDegradation:
    """F-014: genuinely-unsupported conformal degrades gracefully to point forecast."""

    def test_forecast_returns_point_when_conformal_unsupported(
        self, simple_ts_workflow, future_data
    ):
        """When the model raises NotImplementedError for conformal prediction,
        forecast() warns and returns point forecasts rather than crashing."""

        # Force the genuinely-unsupported path: conformal_predict raises
        # NotImplementedError (the signal a model does not support conformal
        # prediction). Patch the WorkflowFit-level method that forecast() calls.
        def _raise_not_implemented(*args, **kwargs):
            raise NotImplementedError("Conformal prediction is not supported for this model")

        simple_ts_workflow.conformal_predict = _raise_not_implemented

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simple_ts_workflow.forecast(horizon=3, new_data=future_data, conf_level=0.95)

        # Still returns a (point) forecast.
        assert result is not None
        assert len(result) == 3
        # And emitted a user warning about falling back to point forecasts.
        assert any("point forecast" in str(w.message).lower() for w in caught)

    def test_forecast_propagates_real_bug_from_conformal(self, simple_ts_workflow, future_data):
        """A real bug (e.g. AttributeError) inside conformal_predict must
        propagate, not be swallowed into a generic warning."""

        def _raise_attribute_error(*args, **kwargs):
            raise AttributeError("simulated real bug in conformal_predict")

        simple_ts_workflow.conformal_predict = _raise_attribute_error

        with pytest.raises(AttributeError):
            simple_ts_workflow.forecast(horizon=3, new_data=future_data, conf_level=0.95)
