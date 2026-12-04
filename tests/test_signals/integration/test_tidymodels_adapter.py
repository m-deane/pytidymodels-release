"""Point-in-time adapter: py_signals.tidymodels."""

import numpy as np
import pandas as pd
import pytest

from py_signals.exceptions import VintageIntegrityError
from py_signals.tidymodels import vintaged_forecast_from_predictions
from py_yardstick import get_metric_direction


def _frame(dates, pubs):
    return pd.DataFrame({"date": pd.to_datetime(dates), "publication_date": pd.to_datetime(pubs)})


def test_data_vintage_is_latest_input_publication_date():
    fcast = pd.Timestamp("2025-06-27")
    fit = _frame(["2025-05-01"], ["2025-06-20"])
    pred = _frame(["2025-07-01", "2025-08-01"], ["2025-06-27", "2025-06-27"])
    vf = vintaged_forecast_from_predictions({fcast: (fit, pred, np.array([1.0, 2.0]))})
    assert (pd.to_datetime(vf.to_dataframe()["data_vintage"]) == fcast).all()


def test_input_published_after_forecast_date_raises():
    fcast = pd.Timestamp("2025-06-27")
    fit = _frame(["2025-05-01"], ["2025-06-20"])
    pred = _frame(["2025-07-01"], ["2025-07-04"])
    with pytest.raises(VintageIntegrityError, match="2025-06-27") as exc:
        vintaged_forecast_from_predictions({fcast: (fit, pred, np.array([1.0]))})
    assert exc.value.violations[0]["column"] == "publication_date"


def test_signal_metrics_register_as_maximise():
    assert get_metric_direction("signal_ic") == "maximize"
    assert get_metric_direction("convergence_hit_rate") == "maximize"
