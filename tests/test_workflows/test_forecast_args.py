"""Unit tests for py_workflows.forecast_args helpers added in dashboard wave 1.

WorkflowFit.forecast and the dashboard route share these parsers. A bool slipping
through as horizon=1, a percentage 95 becoming alpha=-94, or kept columns
overwriting .pred would change every forecast without a model-level failure.
"""

import pandas as pd
import pytest

from py_workflows.forecast_args import (
    arrange_forecast_index,
    attach_kept_columns,
    prepend_actuals,
    resolve_conf_level,
    resolve_horizon,
)


class TestResolveHorizon:
    def test_bool_true_is_not_horizon_one(self):
        with pytest.raises(ValueError, match="horizon must be > 0"):
            resolve_horizon(True, None, None)

    def test_bool_false_is_not_horizon_zero(self):
        with pytest.raises(ValueError, match="horizon must be > 0"):
            resolve_horizon(False, None, None)

    def test_fractional_horizon_is_refused(self):
        with pytest.raises(ValueError, match="horizon must be > 0"):
            resolve_horizon(1.5, None, None)

    def test_infers_steps_from_new_data_when_horizon_omitted(self):
        new_data = pd.DataFrame({"x": [1, 2, 3, 4]})
        assert resolve_horizon(None, None, new_data) == 4

    def test_does_not_infer_when_told_not_to(self):
        new_data = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="horizon must be > 0"):
            resolve_horizon(None, None, new_data, infer_from_new_data=False)

    def test_one_quarter_phrase_counts_three_month_starts(self):
        dates = pd.date_range("2020-01-01", periods=6, freq="MS")
        assert resolve_horizon("1 quarter", None, None, dates=dates) == 3


class TestResolveConfLevel:
    def test_omitted_interval_is_none(self):
        assert resolve_conf_level(None, None, None) is None

    def test_alpha_is_one_minus_coverage(self):
        assert resolve_conf_level(None, None, 0.05) == pytest.approx(0.95)

    def test_three_aliases_that_agree_return_one_coverage(self):
        assert resolve_conf_level(0.9, 0.9, 0.1) == pytest.approx(0.9)

    def test_bool_true_is_not_coverage_one(self):
        with pytest.raises(ValueError, match="conf_level"):
            resolve_conf_level(True, None, None)

    def test_percentage_95_names_the_fraction(self):
        with pytest.raises(ValueError, match="0.95") as exc:
            resolve_conf_level(95, None, None)
        assert "conf_level" in str(exc.value)

    def test_conf_interval_disagrees_with_conf_level(self):
        with pytest.raises(ValueError, match="same coverage"):
            resolve_conf_level(0.95, 0.8, None)


class TestPrependActuals:
    def test_omitted_actuals_leave_the_forecast_unchanged(self):
        forecast = pd.DataFrame({".pred": [1.0, 2.0], "date": [1, 2]})
        out = prepend_actuals(forecast, None, "y")
        pd.testing.assert_frame_equal(out, forecast)
        assert ".key" not in out.columns

    def test_copies_the_outcome_onto_pred_when_missing(self):
        forecast = pd.DataFrame({".pred": [9.0], "date": ["2020-01-03"]})
        actual = pd.DataFrame({"y": [1.0, 2.0], "date": ["2020-01-01", "2020-01-02"]})
        out = prepend_actuals(forecast, actual, "y")
        assert list(out[".key"]) == ["actual", "actual", "prediction"]
        assert list(out[".pred"]) == [1.0, 2.0, 9.0]
        assert list(out.columns[:1]) == [".key"]

    def test_does_not_overwrite_an_existing_pred_on_actuals(self):
        forecast = pd.DataFrame({".pred": [9.0]})
        actual = pd.DataFrame({".pred": [3.0], "y": [99.0]})
        out = prepend_actuals(forecast, actual, "y")
        assert out.loc[out[".key"] == "actual", ".pred"].tolist() == [3.0]


class TestAttachKeptColumns:
    def test_length_mismatch_leaves_the_frame_unchanged(self):
        frame = pd.DataFrame({".pred": [1.0, 2.0]})
        source = pd.DataFrame({"x": [10.0]})
        out = attach_kept_columns(frame, source)
        pd.testing.assert_frame_equal(out, frame)

    def test_does_not_overwrite_pred_date_or_key(self):
        frame = pd.DataFrame(
            {".pred": [1.0], "date": ["2020-01-01"], ".key": ["prediction"], "keep": [0]}
        )
        source = pd.DataFrame(
            {".pred": [99.0], "date": ["1999-01-01"], ".key": ["actual"], "x": [7.0]}
        )
        out = attach_kept_columns(frame, source)
        assert out[".pred"].tolist() == [1.0]
        assert out["date"].tolist() == ["2020-01-01"]
        assert out[".key"].tolist() == ["prediction"]
        assert out["x"].tolist() == [7.0]


class TestArrangeForecastIndex:
    def test_false_leaves_row_order_alone(self):
        frame = pd.DataFrame(
            {
                ".key": ["prediction", "actual"],
                "date": ["2020-01-02", "2020-01-01"],
            }
        )
        out = arrange_forecast_index(frame, arrange_index=False)
        pd.testing.assert_frame_equal(out, frame)

    def test_true_puts_actuals_before_predictions(self):
        frame = pd.DataFrame(
            {
                ".key": ["prediction", "actual", "prediction"],
                "date": ["2020-01-03", "2020-01-02", "2020-01-01"],
            }
        )
        out = arrange_forecast_index(frame, arrange_index=True)
        assert list(out[".key"]) == ["actual", "prediction", "prediction"]
        assert list(out["date"]) == ["2020-01-02", "2020-01-01", "2020-01-03"]
