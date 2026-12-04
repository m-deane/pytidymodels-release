"""chart_fact_sheet on real extract_outputs() frames."""

import json

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_visualize import chart_fact_sheet


@pytest.fixture(scope="module")
def outputs():
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=n)
    # AR(1)-style noise so the lag-1 autocorrelation is clearly positive
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal(scale=0.3)
    df = pd.DataFrame({"y": 2.0 * x + e, "x": x})
    fit = linear_reg().set_engine("sklearn").fit(df, "y ~ x")
    out, _, _ = fit.extract_outputs()
    return out


def test_residual_facts_match_the_frame(outputs):
    sheet = chart_fact_sheet("residuals", outputs)
    train = outputs[outputs["split"] == "train"]["residuals"].dropna()
    assert sheet["n"] == len(train)
    assert sheet["mean"] == pytest.approx(float(train.mean()))
    assert sheet["std"] == pytest.approx(float(train.std(ddof=1)))
    assert sheet["acf_lag1"] > 0.3 and sheet["durbin_watson"] < 1.5
    assert "positive lag-1 autocorrelation" in sheet["alt_text"]
    json.dumps(sheet)  # serialisable


def test_all_residual_plot_types_supported_and_split_none(outputs):
    for kind in ("residuals", "acf", "pacf", "diagnostics"):
        assert chart_fact_sheet(kind, outputs)["plot_type"] == kind
    assert chart_fact_sheet("residuals", outputs, split=None)["split"] == "all"


def test_forecast_facts(outputs):
    sheet = chart_fact_sheet("forecast", outputs)
    assert sheet["plot_type"] == "forecast" and sheet["n_forecast"] > 0
    assert sheet["forecast_min"] <= sheet["forecast_last"] <= sheet["forecast_max"]
    assert "Forecast of" in sheet["alt_text"]


def test_errors():
    with pytest.raises(ValueError, match="No fact sheet"):
        chart_fact_sheet("comparison", pd.DataFrame())
    with pytest.raises(ValueError, match="residual"):
        chart_fact_sheet("residuals", pd.DataFrame({"fitted": [1.0, 2.0]}))
