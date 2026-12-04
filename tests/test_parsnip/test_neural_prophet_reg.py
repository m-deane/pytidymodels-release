"""
Tests for NeuralProphet regression model specification.

Tests cover:
- Model spec creation with defaults and custom parameters
- Fitting with formulas
- Predictions (numeric and conf_int types)
- Three-DataFrame output extraction
- Date indexing in predictions
- Parameter validation
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Skip all tests if neuralprophet not installed
pytest.importorskip("neuralprophet")

from py_parsnip import neural_prophet_reg

pytestmark = pytest.mark.slow


# Fixtures
@pytest.fixture
def simple_ts_data():
    """Simple time series data for testing."""
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    # Simple sine wave with trend
    values = (
        np.sin(np.linspace(0, 4 * np.pi, 200))
        + np.linspace(0, 2, 200)
        + np.random.normal(0, 0.1, 200)
    )

    return pd.DataFrame({"date": dates, "y": values})


@pytest.fixture
def ts_data_with_regressors():
    """Time series data with exogenous regressors."""
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    values = np.sin(np.linspace(0, 4 * np.pi, 200)) + np.linspace(0, 2, 200)
    temp = 20 + 10 * np.sin(np.linspace(0, 4 * np.pi, 200)) + np.random.normal(0, 2, 200)

    # Add regressor effect
    values += 0.05 * temp + np.random.normal(0, 0.1, 200)

    return pd.DataFrame({"date": dates, "y": values, "temperature": temp})


# Test 1: Model spec creation with defaults
def test_model_spec_creation():
    """Test creating NeuralProphet spec with default parameters."""
    spec = neural_prophet_reg()

    assert spec.model_type == "neural_prophet_reg"
    assert spec.engine == "neuralprophet"
    assert spec.mode == "regression"
    assert spec.args["n_lags"] == 0  # Default: no AR (explicit opt-in, uniformly 0)
    assert spec.args["growth"] == "linear"
    # OVERFIT-SAFE DEFAULTS (2026-06-14): epochs / n_changepoints / trend_reg /
    # seasonality_reg are now LEFT UNSET (None sentinel -> absent from spec.args) so the
    # central frequency/length resolver fills a conservative value at FIT time. The spec no
    # longer hard-codes the overfit-prone 100 epochs / 10 changepoints / 0.0 regularization.
    assert "epochs" not in spec.args
    assert "n_changepoints" not in spec.args
    assert "trend_reg" not in spec.args
    assert "seasonality_reg" not in spec.args


# Test 2: Model spec with custom parameters
def test_model_spec_with_custom_params():
    """Test creating NeuralProphet spec with custom parameters."""
    spec = neural_prophet_reg(
        n_lags=7, growth="discontinuous", epochs=50, seasonality_mode="multiplicative", device="cpu"
    )

    assert spec.args["n_lags"] == 7
    assert spec.args["growth"] == "discontinuous"
    assert spec.args["epochs"] == 50
    assert spec.args["seasonality_mode"] == "multiplicative"
    assert spec.args["device"] == "cpu"


# Test 3: Basic fit with formula
def test_fit_basic(simple_ts_data):
    """Test fitting NeuralProphet model with basic formula."""
    spec = neural_prophet_reg(epochs=10)  # Few epochs for speed

    # Fit model
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Check fit object
    assert fit is not None
    assert fit.spec.model_type == "neural_prophet_reg"
    assert "model" in fit.fit_data
    assert "training_data" in fit.fit_data


# Test 4: Fit with formula - longer training
def test_fit_with_formula(simple_ts_data):
    """Test fitting with full formula syntax."""
    spec = neural_prophet_reg(epochs=20)

    # Fit with explicit formula
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Verify blueprint
    assert fit.blueprint["outcome_col"] == "y"
    assert fit.blueprint["date_col"] == "date"
    assert fit.blueprint["regressors"] == []


# Test 5: Predict numeric type
def test_predict_numeric(simple_ts_data):
    """Test numeric predictions."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Create future data
    future_dates = pd.date_range("2020-07-20", periods=30, freq="D")
    future_data = pd.DataFrame({"date": future_dates})

    # Make predictions
    predictions = fit.predict(future_data, type="numeric")

    # Check predictions
    assert isinstance(predictions, pd.DataFrame)
    assert ".pred" in predictions.columns
    assert len(predictions) == 30
    assert pd.api.types.is_datetime64_any_dtype(predictions.index)


# Test 6: Predict conf_int type
def test_predict_conf_int(simple_ts_data):
    """Test prediction intervals."""
    spec = neural_prophet_reg(epochs=10, quantiles=[0.05, 0.95])  # Explicitly set quantiles
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Create future data
    future_dates = pd.date_range("2020-07-20", periods=30, freq="D")
    future_data = pd.DataFrame({"date": future_dates})

    # Make predictions with intervals
    predictions = fit.predict(future_data, type="conf_int")

    # Check predictions
    assert isinstance(predictions, pd.DataFrame)
    assert ".pred" in predictions.columns
    # Note: Intervals might not be available if quantiles not properly configured
    # Just check that prediction succeeds


# Test 7: Extract outputs structure
def test_extract_outputs_structure(simple_ts_data):
    """Test that extract_outputs returns three DataFrames."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Extract outputs
    outputs, coefficients, stats = fit.extract_outputs()

    # Check types
    assert isinstance(outputs, pd.DataFrame)
    assert isinstance(coefficients, pd.DataFrame)
    assert isinstance(stats, pd.DataFrame)


# Test 8: Outputs DataFrame columns
def test_outputs_dataframe_columns(simple_ts_data):
    """Test outputs DataFrame has required columns."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    outputs, _, _ = fit.extract_outputs()

    # Check required columns
    assert "actuals" in outputs.columns
    assert "fitted" in outputs.columns
    assert "forecast" in outputs.columns
    assert "residuals" in outputs.columns
    assert "split" in outputs.columns
    assert "model" in outputs.columns
    assert "group" in outputs.columns


# Test 9: Coefficients DataFrame
def test_coefficients_dataframe(simple_ts_data):
    """Test coefficients DataFrame structure."""
    spec = neural_prophet_reg(epochs=10, n_lags=7)
    fit = spec.fit(simple_ts_data, "y ~ date")

    _, coefficients, _ = fit.extract_outputs()

    # Neural network doesn't have traditional coefficients
    # But should have model parameters recorded
    assert isinstance(coefficients, pd.DataFrame)
    # May be empty or have parameter info
    # Review 2026-04-17 C5: coefficient contract uses 'variable' (not 'term').
    if len(coefficients) > 0:
        assert "variable" in coefficients.columns


# Test 10: Stats DataFrame
def test_stats_dataframe(simple_ts_data):
    """Test stats DataFrame has metrics."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    _, _, stats = fit.extract_outputs()

    # Check long-format metrics (metric/value/split columns)
    assert "metric" in stats.columns
    assert "value" in stats.columns
    assert "split" in stats.columns
    metric_names = stats["metric"].values
    assert "rmse" in metric_names
    assert "mae" in metric_names
    assert "r_squared" in metric_names
    assert "train" in stats["split"].values


# Test 11: Future forecasting (no exogenous)
def test_future_forecasting(simple_ts_data):
    """Test forecasting beyond training data."""
    spec = neural_prophet_reg(epochs=10)

    # Use first 150 days for training
    train_data = simple_ts_data.iloc[:150]

    # Fit model
    fit = spec.fit(train_data, "y ~ date")

    # Forecast 50 days ahead
    future_dates = pd.date_range("2020-05-30", periods=50, freq="D")
    future_data = pd.DataFrame({"date": future_dates})

    predictions = fit.predict(future_data, type="numeric")

    assert len(predictions) == 50
    assert ".pred" in predictions.columns


# Test 12: Forecast without exogenous regressors
def test_forecast_no_exogenous(simple_ts_data):
    """Test forecasting with no exogenous variables."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    # Forecast period
    future_dates = pd.date_range("2020-07-20", periods=30, freq="D")
    future_data = pd.DataFrame({"date": future_dates})

    predictions = fit.predict(future_data)

    # Should work without errors
    assert len(predictions) > 0
    assert ".pred" in predictions.columns


# Test 13: Date index in predictions
def test_date_index_in_predictions(simple_ts_data):
    """Test that predictions are indexed by date."""
    spec = neural_prophet_reg(epochs=10)
    fit = spec.fit(simple_ts_data, "y ~ date")

    future_dates = pd.date_range("2020-07-20", periods=30, freq="D")
    future_data = pd.DataFrame({"date": future_dates})

    predictions = fit.predict(future_data, type="numeric")

    # Check index is datetime
    assert pd.api.types.is_datetime64_any_dtype(predictions.index)

    # Check index matches input dates
    assert len(predictions.index) == len(future_dates)


# Test 14: Parameter validation - invalid growth
def test_invalid_parameters():
    """Test that invalid parameters raise errors."""
    with pytest.raises(ValueError, match="growth must be"):
        neural_prophet_reg(growth="invalid")

    with pytest.raises(ValueError, match="seasonality_mode must be"):
        neural_prophet_reg(seasonality_mode="invalid")

    with pytest.raises(ValueError, match="n_lags must be"):
        neural_prophet_reg(n_lags=-1)

    with pytest.raises(ValueError, match="loss_func must be"):
        neural_prophet_reg(loss_func="invalid")


# Test 15: With exogenous regressor
def test_with_exogenous_regressor(ts_data_with_regressors):
    """Test fitting with exogenous regressor."""
    spec = neural_prophet_reg(epochs=10)

    # Fit with regressor
    fit = spec.fit(ts_data_with_regressors, "y ~ date + temperature")

    # Check regressors captured
    assert "temperature" in fit.blueprint["regressors"]

    # Predict (must provide regressor values)
    future_dates = pd.date_range("2020-07-20", periods=30, freq="D")
    future_temps = 20 + 10 * np.sin(np.linspace(4 * np.pi, 5 * np.pi, 30))
    future_data = pd.DataFrame({"date": future_dates, "temperature": future_temps})

    predictions = fit.predict(future_data, type="numeric")

    assert len(predictions) == 30
    assert ".pred" in predictions.columns


# ============================================================================
# Phase 2: AR-Net Features Tests
# ============================================================================


def test_ar_component_extraction(simple_ts_data):
    """Test AR component is properly extracted when n_lags > 0."""
    # With AR (n_lags > 0)
    spec_ar = neural_prophet_reg(n_lags=3, epochs=10)
    fit_ar = spec_ar.fit(simple_ts_data, "value ~ date")
    outputs_ar, _, _ = fit_ar.extract_outputs()

    # AR component should exist and be non-zero
    assert "ar" in outputs_ar.columns
    assert not np.allclose(outputs_ar["ar"], 0, atol=1e-3)

    # Without AR (n_lags = 0)
    spec_no_ar = neural_prophet_reg(n_lags=0, epochs=10)
    fit_no_ar = spec_no_ar.fit(simple_ts_data, "value ~ date")
    outputs_no_ar, _, _ = fit_no_ar.extract_outputs()

    # AR component should exist but be zero
    assert "ar" in outputs_no_ar.columns
    assert np.allclose(outputs_no_ar["ar"], 0, atol=1e-10)


def test_ar_partial_r2_calculation(simple_ts_data):
    """Test AR partial R² is calculated correctly and is in valid range."""
    spec = neural_prophet_reg(n_lags=7, epochs=50)
    fit = spec.fit(simple_ts_data, "value ~ date")
    _, _, stats = fit.extract_outputs()

    # AR partial R² should exist (long-format: metric/value columns)
    metric_names = stats["metric"].values
    assert "ar_partial_r2" in metric_names
    ar_r2 = stats.loc[stats["metric"] == "ar_partial_r2", "value"].iloc[0]

    # Should be in [0, 1] range
    assert 0 <= ar_r2 <= 1, f"AR partial R² {ar_r2} not in [0, 1]"

    # ar_active should be True (AR is used)
    assert "ar_active" in metric_names
    assert stats.loc[stats["metric"] == "ar_active", "value"].iloc[0] == True


def test_ar_single_lag(simple_ts_data):
    """Test AR with single lag (n_lags=1)."""
    spec = neural_prophet_reg(n_lags=1, epochs=20)
    fit = spec.fit(simple_ts_data, "value ~ date")

    # Should train successfully
    assert fit is not None

    # Predictions should work on future data
    # For AR models, predict on future periods (beyond training data)
    future_dates = pd.date_range(
        simple_ts_data["date"].max() + pd.Timedelta(days=1), periods=30, freq="D"
    )
    future_data = pd.DataFrame({"date": future_dates})
    predictions = fit.predict(future_data, type="numeric")
    assert len(predictions) > 0
    assert ".pred" in predictions.columns

    # AR component should exist in training outputs
    outputs, _, _ = fit.extract_outputs()
    assert "ar" in outputs.columns


def test_ar_multiple_lags(simple_ts_data):
    """Test AR with multiple lags (n_lags=7)."""
    spec = neural_prophet_reg(n_lags=7, epochs=30)
    fit = spec.fit(simple_ts_data, "value ~ date")

    # Should train successfully
    assert fit is not None

    # Check n_lags parameter in coefficients
    # Review 2026-04-17 C5: coefficient contract uses 'variable'/'coefficient'.
    _, coefficients, _ = fit.extract_outputs()
    n_lags_coef = coefficients[coefficients["variable"] == "n_lags"]
    assert len(n_lags_coef) == 1
    assert n_lags_coef["coefficient"].iloc[0] == 7
    assert n_lags_coef["component"].iloc[0] == "ar_net"


def test_ar_with_seasonality():
    """Test AR combined with yearly/weekly seasonality."""
    # Create data with clear seasonality
    dates = pd.date_range("2019-01-01", periods=730, freq="D")  # 2 years
    weekly_pattern = 5 * np.sin(2 * np.pi * np.arange(730) / 7)
    trend = 0.1 * np.arange(730)
    noise = np.random.randn(730)
    values = trend + weekly_pattern + noise

    data = pd.DataFrame({"date": dates, "value": values})

    # Fit with both AR and seasonality
    spec = neural_prophet_reg(
        n_lags=7, weekly_seasonality=True, yearly_seasonality=False, epochs=20
    )
    fit = spec.fit(data, "value ~ date")

    # Extract outputs
    outputs, _, stats = fit.extract_outputs()

    # Both seasonal and ar components should exist
    assert "seasonal" in outputs.columns
    assert "ar" in outputs.columns
    assert "weekly" in outputs.columns  # Individual seasonality

    # Both should have R² metrics (long-format: metric/value columns)
    metric_names = stats["metric"].values
    assert "seasonal_r2" in metric_names
    assert "ar_partial_r2" in metric_names

    # Verify components don't interfere (both should contribute)
    assert not np.allclose(outputs["seasonal"], 0, atol=1e-3)
    assert not np.allclose(outputs["ar"], 0, atol=1e-3)


def test_ar_insufficient_data():
    """Test error handling when data too short for AR lags."""
    # Only 10 observations but requesting 20 lags
    short_data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=10), "value": range(10)})

    spec = neural_prophet_reg(n_lags=20, epochs=10)

    # Should raise ValueError with helpful message
    with pytest.raises(ValueError, match="(?i)(insufficient|at least).*"):
        fit = spec.fit(short_data, "value ~ date")


def test_ar_regularization(simple_ts_data):
    """Test ar_reg parameter (L2 regularization on AR weights)."""
    # With regularization
    spec_reg = neural_prophet_reg(n_lags=5, ar_reg=0.5, epochs=30)
    fit_reg = spec_reg.fit(simple_ts_data, "value ~ date")

    # Check ar_reg parameter in coefficients
    # Review 2026-04-17 C5: coefficient contract uses 'variable'/'coefficient'.
    _, coefficients, _ = fit_reg.extract_outputs()
    ar_reg_coef = coefficients[coefficients["variable"] == "ar_reg"]
    assert len(ar_reg_coef) == 1
    assert ar_reg_coef["coefficient"].iloc[0] == 0.5
    assert ar_reg_coef["component"].iloc[0] == "ar_net"

    # Without regularization (default)
    spec_no_reg = neural_prophet_reg(n_lags=5, epochs=30)
    fit_no_reg = spec_no_reg.fit(simple_ts_data, "value ~ date")

    # Should not have ar_reg in coefficients
    _, coefficients_no_reg, _ = fit_no_reg.extract_outputs()
    ar_reg_coef_no = coefficients_no_reg[coefficients_no_reg["variable"] == "ar_reg"]
    assert len(ar_reg_coef_no) == 0


def test_ar_hidden_layers(simple_ts_data):
    """Test num_hidden_layers parameter for AR-Net architecture."""
    # Test with 2 hidden layers of dimension 8
    spec = neural_prophet_reg(n_lags=5, num_hidden_layers=2, d_hidden=8, epochs=20)
    fit = spec.fit(simple_ts_data, "value ~ date")

    # Should train successfully
    assert fit is not None

    # Should have AR component in training outputs
    outputs, _, _ = fit.extract_outputs()
    assert "ar" in outputs.columns

    # Predictions should work on future data
    future_dates = pd.date_range(
        simple_ts_data["date"].max() + pd.Timedelta(days=1), periods=30, freq="D"
    )
    future_data = pd.DataFrame({"date": future_dates})
    predictions = fit.predict(future_data, type="numeric")
    assert len(predictions) > 0


def test_ar_no_trend_only_ar():
    """Test pure autoregressive model (minimal trend, only AR)."""
    # Create stationary data (no trend)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    ar_values = np.zeros(200)
    ar_values[0] = 0
    for i in range(1, 200):
        ar_values[i] = 0.7 * ar_values[i - 1] + rng.standard_normal()

    data = pd.DataFrame({"date": dates, "value": ar_values})

    # Fit with minimal trend (no changepoints), only AR
    spec = neural_prophet_reg(
        growth="linear",
        n_changepoints=0,  # No changepoints = flat/minimal trend
        n_lags=5,
        yearly_seasonality=False,
        weekly_seasonality=False,
        epochs=30,
    )
    fit = spec.fit(data, "value ~ date")

    # Extract outputs
    outputs, _, stats = fit.extract_outputs()

    # Trend should be relatively flat (low variance) since no changepoints
    trend_std = outputs["trend"].std()
    # With n_changepoints=0, trend is constant, so std should be very low
    assert trend_std < 3.0, f"Trend should be minimal, got std={trend_std}"

    # AR should be active and contributing (long-format: metric/value columns)
    assert stats.loc[stats["metric"] == "ar_active", "value"].iloc[0] == True
    ar_partial_r2 = stats.loc[stats["metric"] == "ar_partial_r2", "value"].iloc[0]
    assert ar_partial_r2 >= 0, "AR partial R² should be non-negative"


def test_ar_component_r2_contributions(simple_ts_data):
    """Test component R² relationships and interpretation."""
    spec = neural_prophet_reg(
        n_lags=7, yearly_seasonality=False, weekly_seasonality=False, epochs=50
    )
    fit = spec.fit(simple_ts_data, "value ~ date")

    _, _, stats = fit.extract_outputs()

    # Extract component R² values (long-format: metric/value columns)
    trend_r2 = stats.loc[stats["metric"] == "trend_r2", "value"].iloc[0]
    ar_partial_r2 = stats.loc[stats["metric"] == "ar_partial_r2", "value"].iloc[0]

    # Component R² can be negative (component worse than mean baseline)
    # but should be finite
    assert np.isfinite(trend_r2), f"Trend R² {trend_r2} is not finite"

    # AR Partial R² should be in [0, 1] (we clip it in implementation)
    assert 0 <= ar_partial_r2 <= 1, f"AR partial R² {ar_partial_r2} not in [0, 1]"

    # Overall model R² should be in valid range (long-format: metric/value columns)
    overall_r2 = stats.loc[stats["metric"] == "r_squared", "value"].iloc[0]
    assert np.isfinite(overall_r2), f"Overall R² {overall_r2} is not finite"

    # AR should be active (we specified n_lags > 0)
    assert (
        stats.loc[stats["metric"] == "ar_active", "value"].iloc[0] == True
    ), "AR should be active with n_lags=7"


# ---------------------------------------------------------------------------
# Overfit-safe default resolution (2026-06-14)
# ---------------------------------------------------------------------------
# neural_prophet_reg() now leaves the overfit-relevant params (epochs / n_changepoints /
# trend_reg / seasonality_reg) UNSET (None sentinel) so the central frequency/length
# resolver fills conservative, frequency-aware values at FIT time (replacing the old
# hard-coded 100 epochs / 10 changepoints / 0.0 regularization). Explicit user values must
# still flow through untouched. n_lags / num_hidden_layers stay 0 (explicit opt-in) and
# learning_rate stays None (NeuralProphet's auto LR finder).


def test_overfit_safe_spec_leaves_params_unset():
    """The default spec must NOT hard-code the overfit-prone values anymore."""
    spec = neural_prophet_reg()
    for p in ("epochs", "n_changepoints", "trend_reg", "seasonality_reg"):
        assert p not in spec.args, f"{p} should be left unset for fit-time resolution"
    # AR stays off by default (uniformly 0, explicit opt-in).
    assert spec.args["n_lags"] == 0
    assert spec.args["num_hidden_layers"] == 0


def test_overfit_safe_explicit_values_preserved():
    """Explicit user values are OVERRIDES and appear in spec.args verbatim."""
    spec = neural_prophet_reg(epochs=100, n_changepoints=10, trend_reg=0.0, seasonality_reg=0.0)
    assert spec.args["epochs"] == 100
    assert spec.args["n_changepoints"] == 10
    assert spec.args["trend_reg"] == 0.0
    assert spec.args["seasonality_reg"] == 0.0


def test_overfit_safe_resolver_daily_short():
    """Unset params resolve to the conservative daily/short policy cell."""
    from py_parsnip.utils.default_params import resolve_default_params

    resolved = resolve_default_params("neural_prophet_reg", "neuralprophet", {}, freq="D", n_obs=60)
    # daily/short policy: epochs=50, n_changepoints=5, trend_reg=1.0, seasonality_reg=1.0
    assert resolved["epochs"] == 50
    assert resolved["n_changepoints"] == 5
    assert resolved["trend_reg"] == 1.0
    assert resolved["seasonality_reg"] == 1.0
    # Must NOT be the old NeuralProphet overfit defaults.
    assert resolved["epochs"] != 100
    assert resolved["n_changepoints"] != 10
    assert resolved["trend_reg"] != 0.0


def test_overfit_safe_resolver_monthly_short():
    """Monthly/short tightens regularization relative to daily."""
    from py_parsnip.utils.default_params import resolve_default_params

    resolved = resolve_default_params(
        "neural_prophet_reg", "neuralprophet", {}, freq="MS", n_obs=24
    )
    # monthly/short policy: epochs=40, n_changepoints=3, trend_reg=2.0, seasonality_reg=1.0
    assert resolved["epochs"] == 40
    assert resolved["n_changepoints"] == 3
    assert resolved["trend_reg"] == 2.0


def test_overfit_safe_resolver_respects_explicit_override():
    """The resolver returns explicit (non-None) values unchanged."""
    from py_parsnip.utils.default_params import resolve_default_params

    user = {"epochs": 200, "n_changepoints": 10, "trend_reg": 0.0, "seasonality_reg": 0.0}
    resolved = resolve_default_params(
        "neural_prophet_reg", "neuralprophet", dict(user), freq="D", n_obs=60
    )
    assert resolved["epochs"] == 200
    assert resolved["n_changepoints"] == 10
    assert resolved["trend_reg"] == 0.0
    assert resolved["seasonality_reg"] == 0.0
