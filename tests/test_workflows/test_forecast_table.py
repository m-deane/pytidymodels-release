"""Golden forecast-table tests for modeltime-style calibrate, forecast, accuracy.

Fixture ``golden_holdout_y_on_x`` is monthly, 2020-01 through 2020-12:

    x = 1..12
    y = [2, 4, 5, 7, 8, 11, 12, 14, 15, 17, 19, 20]

Train is the first 8 rows. Holdout is the last 4. OLS of y on x has slope
143/84 and intercept 3/14. Holdout predictions are

    [15.535714285714286, 17.238095238095237, 18.94047619047619, 20.642857142857142]

Accuracy on that holdout (yardstick definitions used by modeltime_accuracy;
mase scaled by the holdout lag-1 naive MAE; rsq is squared correlation):

    mae   0.36904761904761907
    mape  2.124889429455993
    mase  0.22142857142857142
    smape 2.0942029658616015
    rmse  0.4360296802812485
    rsq   0.9796610169491525

conformal_default scale is the sample sd of the residuals concatenated with
their negation: 0.4661353354505753. The 95% normal half-width is
1.959963984540054 * that scale = 0.9136084694046243.
conformal_split at 95% uses ceiling(0.95 * 4) = 4, the largest absolute
residual 0.6428571428571429.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import forecast_table, workflow

Z95 = 1.959963984540054
HALF_WIDTH_95 = 0.9136084694046243
SPLIT_Q95 = 0.6428571428571429
YHAT = [
    15.535714285714286,
    17.238095238095237,
    18.94047619047619,
    20.642857142857142,
]
HOLDOUT_Y = [15.0, 17.0, 19.0, 20.0]
ACCURACY = {
    "mae": 0.36904761904761907,
    "mape": 2.124889429455993,
    "mase": 0.22142857142857142,
    "smape": 2.0942029658616015,
    "rmse": 0.4360296802812485,
    "rsq": 0.9796610169491525,
}


def _golden_frame():
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=12, freq="MS"),
            "x": np.arange(1, 13, dtype=float),
            "y": [2, 4, 5, 7, 8, 11, 12, 14, 15, 17, 19, 20],
        }
    )


def _fit_golden():
    data = _golden_frame()
    train = data.iloc[:8].copy()
    holdout = data.iloc[8:].copy()
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
    return data, train, holdout, fit


class _Repeat:
    """Predict a fixed vector, or a constant when the frame length differs."""

    formula = "y ~ x"

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, new_data):
        if len(new_data) == len(self.values):
            predicted = self.values
        else:
            predicted = np.full(len(new_data), self.values[0])
        return pd.DataFrame({".pred": predicted})


class TestGoldenHoldout:
    def test_calibrate_forecast_accuracy_match_closed_form(self):
        data, _train, holdout, fit = _fit_golden()
        table = forecast_table(fit, descriptions=["OLS"]).calibrate(holdout)

        calibration = table.calibration_data(1)
        assert list(calibration.columns) == ["date", ".actual", ".prediction", ".residuals"]
        assert calibration[".actual"].tolist() == HOLDOUT_Y
        np.testing.assert_allclose(calibration[".prediction"], YHAT, atol=1e-8)
        np.testing.assert_allclose(
            calibration[".residuals"],
            calibration[".actual"] - calibration[".prediction"],
            atol=1e-12,
        )

        accuracy = table.accuracy()
        assert list(accuracy.columns) == [
            ".model_id",
            ".model_desc",
            ".type",
            "mae",
            "mape",
            "mase",
            "smape",
            "rmse",
            "rsq",
        ]
        assert accuracy.loc[0, ".model_id"] == 1
        assert accuracy.loc[0, ".model_desc"] == "OLS"
        assert accuracy.loc[0, ".type"] == "Test"
        for name, expected in ACCURACY.items():
            assert accuracy.loc[0, name] == pytest.approx(expected, abs=1e-8)

        forecast = table.forecast(new_data=holdout, actual_data=data, conf_interval=0.95)
        assert list(forecast.columns) == [
            ".model_id",
            ".model_desc",
            ".key",
            ".index",
            ".value",
            ".conf_lo",
            ".conf_hi",
        ]
        actual = forecast[forecast[".key"] == "actual"]
        predicted = forecast[forecast[".key"] == "prediction"]
        assert len(actual) == 12
        assert len(predicted) == 4
        assert actual[".model_desc"].eq("ACTUAL").all()
        assert actual[".model_id"].isna().all()
        assert actual[".conf_lo"].isna().all()
        assert actual[".value"].tolist() == data["y"].tolist()
        np.testing.assert_allclose(predicted[".value"], YHAT, atol=1e-8)
        np.testing.assert_allclose(
            predicted[".conf_lo"], np.asarray(YHAT) - HALF_WIDTH_95, atol=1e-6
        )
        np.testing.assert_allclose(
            predicted[".conf_hi"], np.asarray(YHAT) + HALF_WIDTH_95, atol=1e-6
        )
        # Half-width is z_0.975 * sd(residuals concatenated with their negation).
        width = float(predicted[".conf_hi"].iloc[0] - predicted[".conf_lo"].iloc[0])
        assert width / 2 == pytest.approx(Z95 * 0.4661353354505753, abs=1e-6)

    def test_conformal_split_uses_ceiling_order_statistic(self):
        _data, _train, holdout, fit = _fit_golden()
        table = forecast_table(fit).calibrate(holdout)
        wide = table.forecast(conf_method="conformal_split", conf_interval=0.95)
        half = float(wide[".conf_hi"].iloc[0] - wide[".value"].iloc[0])
        assert half == pytest.approx(SPLIT_Q95, abs=1e-8)

        narrow = table.forecast(conf_method="conformal_split", conf_interval=0.5)
        # ceiling(0.5 * 4) = 2, the second-smallest absolute residual (5/21).
        half_narrow = float(narrow[".conf_hi"].iloc[0] - narrow[".value"].iloc[0])
        assert half_narrow == pytest.approx(5 / 21, abs=1e-8)

    def test_two_models_bind_actuals_once(self):
        data, _train, holdout, fit = _fit_golden()
        other = _Repeat([1.0, 1.0, 1.0, 1.0])
        table = forecast_table(fit, other, descriptions=["OLS", "ONES"]).calibrate(holdout)
        accuracy = table.accuracy(metric_set=["mae", "rmse"])
        assert accuracy[".model_desc"].tolist() == ["OLS", "ONES"]
        assert accuracy.loc[1, "mae"] == pytest.approx(
            np.mean(np.abs(np.asarray(HOLDOUT_Y) - 1.0)), abs=1e-8
        )
        forecast = table.forecast(actual_data=data)
        assert (forecast[".key"] == "actual").sum() == 12
        assert (forecast[".key"] == "prediction").sum() == 8
        assert forecast.attrs["conf_method"] == "conformal_default"


class TestForecastTableEdges:
    def test_uncalibrated_forecast_omits_intervals(self):
        data, _train, holdout, fit = _fit_golden()
        forecast = forecast_table(fit).forecast(new_data=holdout, actual_data=data)
        assert ".conf_lo" not in forecast.columns
        assert forecast.attrs["conf_interval"] is None
        np.testing.assert_allclose(
            forecast.loc[forecast[".key"] == "prediction", ".value"], YHAT, atol=1e-8
        )

    def test_accuracy_requires_calibration_or_new_data(self):
        _data, _train, holdout, fit = _fit_golden()
        table = forecast_table(fit)
        with pytest.raises(ValueError, match="calibrated"):
            table.accuracy()
        scored = table.accuracy(new_data=holdout, metric_set=["mae"])
        assert scored.loc[0, "mae"] == pytest.approx(ACCURACY["mae"], abs=1e-8)
        assert table.is_calibrated is False

    def test_h_extends_dates_for_a_model_without_regressors(self):
        holdout = _golden_frame().iloc[8:].copy()
        model = _Repeat(np.ones(len(holdout)))
        table = forecast_table(model, descriptions=["ONES"]).calibrate(holdout)
        forecast = table.forecast(h=2)
        assert len(forecast) == 2
        assert list(pd.to_datetime(forecast[".index"])) == list(
            pd.to_datetime(["2021-01-01", "2021-02-01"])
        )
        np.testing.assert_allclose(forecast[".value"], [1.0, 1.0])

    def test_h_and_new_data_together_raise(self):
        _data, _train, holdout, fit = _fit_golden()
        table = forecast_table(fit).calibrate(holdout)
        with pytest.raises(ValueError, match="not both"):
            table.forecast(new_data=holdout, h=2)

    def test_acc_by_id_and_conf_by_id(self):
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=4, freq="MS"),
                "y": [10.0, 12.0, 11.0, 15.0],
                "series": ["A", "A", "B", "B"],
            }
        )
        # Predictions: A residuals +1, -1; B residuals +5, -5.
        model = _Repeat([9.0, 13.0, 6.0, 20.0])
        table = forecast_table(model, descriptions=["FIXED"]).calibrate(frame, id="series")
        by_id = table.accuracy(acc_by_id=True, metric_set=["mae", "mase", "rsq"])
        assert by_id["series"].tolist() == ["A", "B"]
        assert by_id.loc[0, "mae"] == pytest.approx(1.0)
        assert by_id.loc[1, "mae"] == pytest.approx(5.0)
        # Holdout lag-1 naive MAE is |12-10| = 2 for A and |15-11| = 4 for B.
        assert by_id.loc[0, "mase"] == pytest.approx(0.5)
        assert by_id.loc[1, "mase"] == pytest.approx(1.25)
        assert by_id.loc[0, "rsq"] == pytest.approx(1.0)

        forecast = table.forecast(conf_by_id=True)
        group_a = forecast[forecast["series"] == "A"]
        group_b = forecast[forecast["series"] == "B"]
        width_a = float(group_a[".conf_hi"].iloc[0] - group_a[".conf_lo"].iloc[0])
        width_b = float(group_b[".conf_hi"].iloc[0] - group_b[".conf_lo"].iloc[0])
        # sd of [1, -1, -1, 1] is sqrt(4/3); sd of [5, -5, -5, 5] is sqrt(100/3).
        assert width_a / 2 == pytest.approx(Z95 * np.sqrt(4 / 3), abs=1e-6)
        assert width_b / 2 == pytest.approx(Z95 * np.sqrt(100 / 3), abs=1e-6)
        assert width_b > width_a

    def test_arrange_index_and_keep_data(self):
        data, _train, holdout, fit = _fit_golden()
        shuffled = data.iloc[::-1].copy()
        holdout = holdout.copy()
        holdout["note"] = ["n1", "n2", "n3", "n4"]
        table = forecast_table(fit).calibrate(holdout.drop(columns=["note"]))
        forecast = table.forecast(
            new_data=holdout,
            actual_data=shuffled,
            keep_data=True,
            arrange_index=True,
        )
        actual_dates = pd.to_datetime(forecast.loc[forecast[".key"] == "actual", ".index"])
        assert list(actual_dates) == list(pd.date_range("2020-01-01", periods=12, freq="MS"))
        assert forecast[".key"].tolist()[:12] == ["actual"] * 12
        predicted = forecast[forecast[".key"] == "prediction"]
        assert predicted["note"].tolist() == ["n1", "n2", "n3", "n4"]
        assert "x" in forecast.columns

    def test_default_description_uses_model_type(self):
        _data, _train, _holdout, fit = _fit_golden()
        table = forecast_table(fit)
        assert table.entries[0].model_desc == "LINEAR_REG"
