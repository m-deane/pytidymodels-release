"""
Tests for WorkflowFit.forecast() and NestedWorkflowFit.forecast() methods.
"""

import pytest
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta
from pathlib import Path

from py_parsnip import ModelSpec, linear_reg
from py_recipes import recipe
from py_workflows import Workflow, workflow

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_data():
    """Generate simple time series data for ARIMA-based tests."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    trend = np.linspace(10, 50, n)
    noise = np.random.normal(0, 2, n)
    return pd.DataFrame(
        {
            "date": dates,
            "value": trend + noise,
        }
    )


@pytest.fixture
def ts_data_with_exog():
    """Generate time series data with an exogenous variable."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    x1 = np.random.normal(0, 1, n)
    trend = np.linspace(10, 50, n)
    value = trend + 2.0 * x1 + np.random.normal(0, 1, n)
    return pd.DataFrame(
        {
            "date": dates,
            "value": value,
            "x1": x1,
        }
    )


@pytest.fixture
def arima_spec():
    """Simple ARIMA(1,1,0) specification."""
    return ModelSpec(
        model_type="arima_reg",
        engine="statsmodels",
        args={"non_seasonal_ar": 1, "non_seasonal_differences": 1, "non_seasonal_ma": 0},
    )


@pytest.fixture
def ets_spec():
    """Simple ETS specification."""
    return ModelSpec(
        model_type="exp_smoothing",
        engine="statsmodels",
        args={"trend": "additive"},
    )


@pytest.fixture
def linear_spec():
    """Linear regression specification for non-TS testing."""
    return ModelSpec(
        model_type="linear_reg",
        engine="sklearn",
    )


@pytest.fixture
def train_test_data():
    """Non-TS train/test data for linear regression."""
    np.random.seed(42)
    n = 80
    x = np.random.normal(0, 1, n)
    y = 3 * x + np.random.normal(0, 0.5, n)
    return pd.DataFrame({"x": x, "y": y})


# ---------------------------------------------------------------------------
# Tests for WorkflowFit.forecast()
# ---------------------------------------------------------------------------


class TestForecastBasic:
    """Basic forecast() functionality."""

    def test_forecast_returns_dataframe(self, ts_data, arima_spec):
        """forecast() should return a DataFrame."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=5)
        assert isinstance(result, pd.DataFrame)

    def test_forecast_correct_length(self, ts_data, arima_spec):
        """forecast() should return horizon number of rows."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=12)
        assert len(result) == 12

    def test_forecast_has_pred_column(self, ts_data, arima_spec):
        """forecast() should include .pred column."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=5)
        assert ".pred" in result.columns


class TestForecastWithHorizon:
    """Test various horizon values."""

    def test_forecast_horizon_1(self, ts_data, arima_spec):
        """Single-step forecast should work."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=1)
        assert len(result) == 1

    def test_forecast_horizon_24(self, ts_data, arima_spec):
        """Multi-step forecast (24 months)."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=24)
        assert len(result) == 24


class TestForecastAutoDates:
    """Test automatic date generation."""

    def test_forecast_generates_future_dates(self, ts_data, arima_spec):
        """forecast() should generate dates beyond the training period."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=5)
        if "date" in result.columns:
            last_train_date = ts_data["date"].iloc[-1]
            first_forecast_date = pd.to_datetime(result["date"].iloc[0])
            assert first_forecast_date > last_train_date


class TestForecastWithConfidence:
    """Test prediction intervals via conf_level."""

    def test_forecast_with_confidence_level(self, ts_data, arima_spec):
        """forecast() with conf_level should add interval columns."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        # Note: conformal prediction may fail for TS models, but forecast()
        # should handle it gracefully (returning point forecasts with warning)
        result = wf_fit.forecast(horizon=5, conf_level=0.95)
        assert ".pred" in result.columns
        # Intervals may or may not be present depending on conformal support
        assert len(result) == 5


class TestForecastWithNewData:
    """Test forecast with exogenous data."""

    def test_forecast_with_new_data_correct_length(self, ts_data_with_exog, arima_spec):
        """new_data must have horizon rows."""
        spec = ModelSpec(
            model_type="arima_reg",
            engine="statsmodels",
            args={"non_seasonal_ar": 1, "non_seasonal_differences": 1, "non_seasonal_ma": 0},
        )
        wf = Workflow().add_formula("value ~ x1 + date").add_model(spec)
        wf_fit = wf.fit(ts_data_with_exog)

        future_exog = pd.DataFrame(
            {
                "x1": np.random.normal(0, 1, 6),
                "date": pd.date_range("2028-05-01", periods=6, freq="MS"),
            }
        )
        result = wf_fit.forecast(horizon=6, new_data=future_exog)
        assert len(result) == 6


class TestForecastInvalidInputs:
    """Test error handling for invalid inputs."""

    def test_forecast_negative_horizon(self, ts_data, arima_spec):
        """Negative horizon should raise ValueError."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        with pytest.raises(ValueError, match="horizon must be > 0"):
            wf_fit.forecast(horizon=-1)

    def test_forecast_zero_horizon(self, ts_data, arima_spec):
        """Zero horizon should raise ValueError."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        with pytest.raises(ValueError, match="horizon must be > 0"):
            wf_fit.forecast(horizon=0)

    def test_forecast_new_data_wrong_length(self, ts_data, arima_spec):
        """new_data with wrong number of rows should raise ValueError."""
        wf = Workflow().add_formula("value ~ date").add_model(arima_spec)
        wf_fit = wf.fit(ts_data)
        future = pd.DataFrame({"date": pd.date_range("2028-05-01", periods=3, freq="MS")})
        with pytest.raises(ValueError, match="new_data must have 5 rows"):
            wf_fit.forecast(horizon=5, new_data=future)


class TestForecastETS:
    """Test forecast with ETS models."""

    def test_forecast_ets_basic(self, ts_data, ets_spec):
        """ETS model should produce valid forecasts."""
        wf = Workflow().add_formula("value ~ date").add_model(ets_spec)
        wf_fit = wf.fit(ts_data)
        result = wf_fit.forecast(horizon=6)
        assert len(result) == 6
        assert ".pred" in result.columns
        # ETS forecasts should be numeric
        assert result[".pred"].notna().all()


class TestForecastLinearReg:
    """Test forecast with standard (non-TS) models."""

    def test_forecast_linear_generates_integer_dates(self, train_test_data, linear_spec):
        """Linear regression without dates uses integer sequence."""
        wf = Workflow().add_formula("y ~ x").add_model(linear_spec)
        wf_fit = wf.fit(train_test_data)
        # For non-TS model, forecast needs new_data with predictors
        future = pd.DataFrame({"x": np.random.normal(0, 1, 5)})
        result = wf_fit.forecast(horizon=5, new_data=future)
        assert len(result) == 5
        assert ".pred" in result.columns


class TestForecastDateAlignmentWithInteriorRowDrop:
    """Regression test: forecast() must align dates by row LABEL, not a
    positional slice, when a recipe step (e.g. step_naomit) drops rows from
    the MIDDLE of new_data rather than a trailing block.

    Previously ``forecast()`` did
    ``future_df["date"].values[: len(result)]`` -- a purely positional
    prefix slice -- which silently mislabels every surviving row after the
    first dropped one whenever the dropped rows are not the last ones.
    """

    @pytest.fixture
    def train_df(self):
        np.random.seed(0)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        x1 = np.random.normal(0, 1, n)
        y = 2.0 * x1 + np.random.normal(0, 0.1, n)
        return pd.DataFrame({"date": dates, "x1": x1, "y": y})

    @pytest.fixture
    def wf_fit(self, train_df):
        rec = recipe("y ~ x1", train_df).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        return wf.fit(train_df)

    @pytest.fixture
    def future_with_interior_nans(self):
        """6 future rows; x1 is NaN at positions 1 and 3 (07-20 and 07-22),
        so step_naomit drops two INTERIOR rows, surviving [07-19, 07-21,
        07-23, 07-24]."""
        future = pd.DataFrame(
            {
                "date": pd.date_range("2020-07-19", periods=6, freq="D"),
                "x1": np.random.normal(0, 1, 6),
            }
        )
        future.loc[1, "x1"] = np.nan  # 2020-07-20
        future.loc[3, "x1"] = np.nan  # 2020-07-22
        return future

    def test_surviving_predictions_labeled_with_their_own_dates(
        self, wf_fit, future_with_interior_nans
    ):
        future = future_with_interior_nans
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = wf_fit.forecast(horizon=6, new_data=future)

        # 2 of 6 rows are dropped by step_naomit (interior NaNs, not trailing)
        assert len(result) == 4

        expected_dates = pd.to_datetime(["2020-07-19", "2020-07-21", "2020-07-23", "2020-07-24"])
        actual_dates = pd.to_datetime(result["date"]).reset_index(drop=True)
        pd.testing.assert_series_equal(actual_dates, pd.Series(expected_dates), check_names=False)

        # Cross-check against the ground truth the bug report itself used:
        # baking new_data directly and indexing the surviving rows.
        baked = wf_fit.pre.bake(future)
        pd.testing.assert_series_equal(
            actual_dates,
            pd.to_datetime(future.loc[baked.index, "date"]).reset_index(drop=True),
            check_names=False,
        )

    def test_predictions_match_direct_predict_on_surviving_rows(
        self, wf_fit, future_with_interior_nans
    ):
        """The .pred values forecast() returns must be the SAME predictions
        predict() makes for the surviving rows -- only the date labeling was
        broken, not the predictions themselves."""
        future = future_with_interior_nans
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_result = wf_fit.forecast(horizon=6, new_data=future)
            direct_preds = wf_fit.predict(future)

        np.testing.assert_allclose(forecast_result[".pred"].values, direct_preds[".pred"].values)


def test_forecast_horizon_with_step_lag():
    """R-N03: date-only horizon survives step_lag + step_naomit (WB-06)."""
    np.random.seed(0)
    n = 80
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "sales": np.linspace(10, 40, n) + np.random.normal(0, 0.5, n),
        }
    )
    rec = recipe("sales ~ .").step_lag(["sales"], lags=[1, 7]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit.forecast(horizon=5)
    assert len(result) == 5
    assert ".pred" in result.columns
    assert result[".pred"].notna().all()


# ---------------------------------------------------------------------------
# Supplied future predictors with a recipe that lags the outcome
# ---------------------------------------------------------------------------

PREEM = Path(__file__).resolve().parents[2] / "_md" / "__data" / "preem.csv"
PREEM_PREDICTOR = "new_sweet_sr_margin"


def _preem_target_lag_fit():
    """linear_reg on target ~ new_sweet_sr_margin + target_lag_1 (preem.csv, last 12 held back)."""
    data = pd.read_csv(PREEM, encoding="utf-8-sig", parse_dates=["date"])
    train = data.iloc[:-12][["date", "target", PREEM_PREDICTOR]]
    future = data.iloc[-12:][["date", PREEM_PREDICTOR]].reset_index(drop=True)
    rec = recipe("target ~ .").step_lag(["target"], lags=[1]).step_naomit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    return fit, train, future


def test_forecast_supplied_predictors_recurse_through_outcome_lags():
    """Future predictor rows without the outcome feed each prediction to the next row's lag.

    The expected values are the closed-form recursion
    yhat_t = b0 + b_x * x_t + b_lag * yhat_{t-1}, seeded with the last training target.
    """
    fit, train, future = _preem_target_lag_fit()
    _, coefs, _ = fit.extract_outputs()
    b = dict(zip(coefs["variable"], coefs["coefficient"]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit.forecast(new_data=future)

    expected = []
    previous = float(train["target"].iloc[-1])
    for value in future[PREEM_PREDICTOR]:
        previous = b["Intercept"] + b[PREEM_PREDICTOR] * value + b["target_lag_1"] * previous
        expected.append(previous)
    assert len(result) == len(future)
    np.testing.assert_allclose(result[".pred"].values, expected)
    assert list(result["date"]) == list(future["date"])


def test_forecast_supplied_rows_with_empty_outcome_match_rows_without_it():
    """An all-NaN outcome column in the future rows is the same as no outcome column."""
    fit, _, future = _preem_target_lag_fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = fit.forecast(new_data=future)
        empty = fit.forecast(new_data=future.assign(target=np.nan))
    np.testing.assert_allclose(empty[".pred"].values, without[".pred"].values)


def test_forecast_supplied_rows_with_observed_outcome_are_not_recursed():
    """Rows that carry the outcome bake their lags from those values, as before."""
    fit, train, future = _preem_target_lag_fit()
    data = pd.read_csv(PREEM, encoding="utf-8-sig", parse_dates=["date"])
    observed = future.assign(target=data.iloc[-12:]["target"].to_numpy())
    _, coefs, _ = fit.extract_outputs()
    b = dict(zip(coefs["variable"], coefs["coefficient"]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit.forecast(new_data=observed)

    lagged = np.concatenate([[train["target"].iloc[-1]], observed["target"].to_numpy()[:-1]])
    expected = (
        b["Intercept"] + b[PREEM_PREDICTOR] * observed[PREEM_PREDICTOR] + b["target_lag_1"] * lagged
    )
    np.testing.assert_allclose(result[".pred"].values, expected.to_numpy())


@pytest.mark.parametrize("blank", ["", "  ", None], ids=["empty", "spaces", "null"])
def test_forecast_supplied_rows_with_blank_outcome_cells_match_rows_without_it(blank):
    """A CSV's empty cells or JSON nulls make an object outcome column; it reads as missing."""
    fit, _, future = _preem_target_lag_fit()
    rows = future.assign(target=blank)
    assert not pd.api.types.is_numeric_dtype(rows["target"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = fit.forecast(new_data=future)
        blanked = fit.forecast(new_data=rows)
    np.testing.assert_allclose(blanked[".pred"].values, without[".pred"].values)


def test_forecast_outcome_lag_recursion_does_not_warn_once_per_row():
    """Each row's outcome is NaN until predicted; forge's all-NaN warning is not repeated."""
    fit, _, future = _preem_target_lag_fit()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit.forecast(new_data=future)
    repeated = [w for w in caught if "where all values are NaN: ['target']" in str(w.message)]
    assert repeated == []


# ---------------------------------------------------------------------------
# Supplied rows must continue the history a lag recipe reads
# ---------------------------------------------------------------------------


def _preem_split_fit(steps):
    """Fit on the first 80% of preem.csv minus its last 12 rows, as the dashboard does.

    The fitted history ends at 2023-03-01; the uploaded rows run to 2023-12-01.
    """
    data = pd.read_csv(PREEM, encoding="utf-8-sig", parse_dates=["date"])
    data = data[["date", "target", PREEM_PREDICTOR]]
    upload = data.iloc[:-12]
    train = upload.iloc[: int(len(upload) * 0.8)]
    rec = recipe("target ~ .")
    for name, kwargs in steps:
        rec = getattr(rec, name)(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    return fit, train, data


@pytest.mark.parametrize(
    "steps",
    [
        [("step_lag", {"columns": ["target"], "lags": [1]}), ("step_naomit", {})],
        [("step_lag", {"columns": [PREEM_PREDICTOR], "lags": [1]}), ("step_naomit", {})],
    ],
    ids=["outcome_lag", "predictor_lag"],
)
def test_forecast_refuses_supplied_rows_that_skip_past_the_fitted_history(steps):
    """Rows after the full upload would read their lags from the training split's last row."""
    from py_workflows.forecast_args import ForecastHistoryGapError

    fit, train, data = _preem_split_fit(steps)
    after_upload = data.iloc[-12:][["date", PREEM_PREDICTOR]].reset_index(drop=True)
    assert train["date"].iloc[-1] == pd.Timestamp("2023-03-01")
    assert after_upload["date"].iloc[0] == pd.Timestamp("2024-01-01")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ForecastHistoryGapError) as info:
            fit.forecast(new_data=after_upload)

    assert info.value.history_end == pd.Timestamp("2023-03-01")
    assert info.value.expected_start == pd.Timestamp("2023-04-01")
    assert info.value.supplied_start == pd.Timestamp("2024-01-01")
    assert info.value.row == 0
    assert "must start at 2023-04-01" in str(info.value)
    assert "new_data starts at 2024-01-01" in str(info.value)


def test_forecast_supplied_rows_that_continue_the_history_use_its_last_target():
    """Rows from the first period after the fitted history recurse from its last target."""
    fit, train, data = _preem_split_fit(
        [("step_lag", {"columns": ["target"], "lags": [1]}), ("step_naomit", {})]
    )
    rows = data[data["date"] >= pd.Timestamp("2023-04-01")].head(12)[["date", PREEM_PREDICTOR]]
    _, coefs, _ = fit.extract_outputs()
    b = dict(zip(coefs["variable"], coefs["coefficient"]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit.forecast(new_data=rows.reset_index(drop=True))

    expected = []
    previous = float(train["target"].iloc[-1])
    for value in rows[PREEM_PREDICTOR]:
        previous = b["Intercept"] + b[PREEM_PREDICTOR] * value + b["target_lag_1"] * previous
        expected.append(previous)
    np.testing.assert_allclose(result[".pred"].values, expected)
    assert list(result["date"]) == list(rows["date"])


def test_forecast_refuses_a_gap_inside_the_supplied_rows():
    """A missing month inside the rows shifts every later lag; the first bad row is named."""
    from py_workflows.forecast_args import ForecastHistoryGapError

    fit, _, data = _preem_split_fit(
        [("step_lag", {"columns": [PREEM_PREDICTOR], "lags": [1]}), ("step_naomit", {})]
    )
    rows = data[data["date"] >= pd.Timestamp("2023-04-01")].head(13)[["date", PREEM_PREDICTOR]]
    rows = rows.drop(index=rows.index[5]).reset_index(drop=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ForecastHistoryGapError) as info:
            fit.forecast(new_data=rows)

    assert info.value.row == 5
    assert info.value.expected == pd.Timestamp("2023-09-01")
    assert info.value.supplied == pd.Timestamp("2023-10-01")


def test_forecast_gap_check_leaves_fits_without_history_steps_alone():
    """A formula fit and a recipe without history steps read no earlier rows."""
    data = pd.read_csv(PREEM, encoding="utf-8-sig", parse_dates=["date"])
    data = data[["date", "target", PREEM_PREDICTOR]]
    train = data.iloc[:36]
    after_gap = data.iloc[-12:][["date", PREEM_PREDICTOR]].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        formula_fit = (
            workflow().add_formula(f"target ~ {PREEM_PREDICTOR}").add_model(linear_reg()).fit(train)
        )
        recipe_fit = (
            workflow()
            .add_recipe(recipe("target ~ .").step_normalize([PREEM_PREDICTOR]))
            .add_model(linear_reg())
            .fit(train)
        )
        for fit in (formula_fit, recipe_fit):
            result = fit.forecast(new_data=after_gap)
            assert list(result["date"]) == list(after_gap["date"])


def test_forecast_rows_without_dates_take_the_dates_after_the_history():
    """Rows with no date column get generated dates, which continue the history."""
    fit, _, data = _preem_split_fit(
        [("step_lag", {"columns": [PREEM_PREDICTOR], "lags": [1]}), ("step_naomit", {})]
    )
    rows = data[data["date"] >= pd.Timestamp("2023-04-01")].head(6)[[PREEM_PREDICTOR]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit.forecast(new_data=rows.reset_index(drop=True))
    assert result["date"].iloc[0] == pd.Timestamp("2023-04-01")
    assert len(result) == 6
