"""skforecast constructor / interval units differ across the unpinned range.

Python 3.9 CI installs the last 0.18.x wheel (``regressor=``, percentile
intervals). 3.10+ resolves to current skforecast (``estimator=``, unit
quantiles). These helpers must accept both; the live engine tests exercise
whichever copy is installed.
"""

import inspect
from types import SimpleNamespace

import pandas as pd
from skforecast.recursive import ForecasterRecursive

from py_parsnip.engines.skforecast_recursive import (
    _base_estimator,
    _forecaster_init_kwargs,
    _interval_arg,
    _interval_prediction_columns,
)


class _EstimatorInit:
    def __init__(self, estimator, lags, differentiation=None):
        self.estimator = estimator


class _RegressorInit:
    def __init__(self, regressor, lags, differentiation=None):
        self.regressor = regressor


def test_forecaster_kwargs_use_estimator_when_present():
    kwargs = _forecaster_init_kwargs(_EstimatorInit.__init__, "model", 7, None)
    assert kwargs == {"estimator": "model", "lags": 7, "differentiation": None}


def test_forecaster_kwargs_fall_back_to_regressor():
    kwargs = _forecaster_init_kwargs(_RegressorInit.__init__, "model", 3, 1)
    assert kwargs == {"regressor": "model", "lags": 3, "differentiation": 1}


def test_interval_arg_quantile_api_from_source():
    def predict_interval(self, interval=None):
        """Lower interval bound (5) must be >= 0 and < 1."""
        return interval

    assert _interval_arg(predict_interval) == [0.05, 0.95]


def test_interval_arg_percentile_api_from_default():
    def predict_interval(self, interval=[5, 95]):
        """interval as percentiles in (0, 100)."""
        return interval

    assert _interval_arg(predict_interval) == [5, 95]


def test_base_estimator_reads_either_attribute():
    assert _base_estimator(SimpleNamespace(estimator="est")) == "est"
    assert _base_estimator(SimpleNamespace(regressor="reg")) == "reg"


def test_interval_arg_matches_installed_skforecast():
    """Lock the helper to whichever skforecast CI actually installed."""
    interval = _interval_arg(ForecasterRecursive.predict_interval)
    param = inspect.signature(ForecasterRecursive.predict_interval).parameters.get("interval")
    default = param.default if param is not None else None
    if isinstance(default, (list, tuple)) and default and 0 <= float(default[0]) < 1:
        assert interval == [0.05, 0.95]
    else:
        assert interval == [5, 95]


def test_interval_prediction_columns_accept_both_names():
    modern = pd.DataFrame({"pred": [1.0], "lower_bound": [0.0], "upper_bound": [2.0]})
    pred, lower, upper = _interval_prediction_columns(modern)
    assert list(pred) == [1.0]
    assert list(lower) == [0.0]
    assert list(upper) == [2.0]

    legacy = pd.DataFrame({"pred": [1.0], "lower": [0.0], "upper": [2.0]})
    pred, lower, upper = _interval_prediction_columns(legacy)
    assert list(pred) == [1.0]
    assert list(lower) == [0.0]
    assert list(upper) == [2.0]
