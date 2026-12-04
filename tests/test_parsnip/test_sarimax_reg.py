"""
Tests for sarimax_reg() model specification and statsmodels SARIMAX engine.
"""

import pytest

pytestmark = pytest.mark.slow
import pandas as pd
import numpy as np
from py_parsnip import sarimax_reg


@pytest.fixture
def monthly_seasonal_data():
    """
    Generate monthly time series data with yearly seasonality.
    """
    np.random.seed(42)
    n = 120  # 10 years of monthly data

    dates = pd.date_range(start="2010-01-01", periods=n, freq="MS")

    # Trend component
    trend = np.linspace(100, 200, n)

    # Seasonal component (yearly pattern with period=12)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n) / 12)

    # Exogenous variable
    temperature = 15 + 10 * np.sin(2 * np.pi * np.arange(n) / 12) + np.random.normal(0, 2, n)

    # Target variable
    y = trend + seasonal + 0.5 * temperature + np.random.normal(0, 5, n)

    df = pd.DataFrame({"date": dates, "sales": y, "temperature": temperature})

    return df


@pytest.fixture
def weekly_seasonal_data():
    """
    Generate daily time series data with weekly seasonality.
    """
    np.random.seed(123)
    n = 180  # ~6 months of daily data

    dates = pd.date_range(start="2020-01-01", periods=n, freq="D")

    # Trend component
    trend = np.linspace(50, 100, n)

    # Weekly seasonal component (period=7)
    seasonal = 15 * np.sin(2 * np.pi * np.arange(n) / 7)

    # Exogenous variable (day of week effect)
    day_of_week = np.arange(n) % 7
    promo_effect = (day_of_week == 5).astype(float) * 10  # Friday promotions

    # Target variable
    y = trend + seasonal + promo_effect + np.random.normal(0, 3, n)

    df = pd.DataFrame({"date": dates, "daily_sales": y, "promo": promo_effect})

    return df


class TestSarimaxRegSpecification:
    """Test sarimax_reg() model specification function."""

    def test_create_basic_spec(self):
        """Test creating basic SARIMAX specification."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        assert spec.model_type == "sarimax_reg"
        assert spec.engine == "statsmodels"
        assert spec.mode == "regression"
        assert spec.args["non_seasonal_ar"] == 1
        assert spec.args["seasonal_period"] == 12

    def test_default_parameters(self):
        """Test default parameter values."""
        spec = sarimax_reg()

        assert spec.args["non_seasonal_ar"] is None
        assert spec.args["non_seasonal_differences"] is None
        assert spec.args["seasonal_period"] is None
        assert spec.args["with_intercept"] is True

    def test_set_engine(self):
        """Test setting different engine."""
        spec = sarimax_reg().set_engine("statsmodels")
        assert spec.engine == "statsmodels"


class TestSarimaxRegFitting:
    """Test fitting SARIMAX models."""

    def test_fit_basic_sarimax(self, monthly_seasonal_data):
        """Test fitting basic SARIMAX model with seasonal components."""
        # SARIMAX(1,1,1)(1,1,1,12) - standard seasonal model
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        assert fit is not None
        assert fit.spec.model_type == "sarimax_reg"
        assert fit.fit_data["order"] == (1, 1, 1)
        assert fit.fit_data["seasonal_order"] == (1, 1, 1, 12)

    def test_fit_with_exogenous(self, monthly_seasonal_data):
        """Test SARIMAX with exogenous variables."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date + temperature")

        assert fit is not None
        assert "temperature" in fit.fit_data["exog_cols"]
        assert fit.fit_data["outcome_name"] == "sales"

    def test_fit_weekly_seasonal(self, weekly_seasonal_data):
        """Test SARIMAX with weekly seasonality."""
        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=7)

        train = weekly_seasonal_data.iloc[:150]
        fit = spec.fit(train, "daily_sales ~ date + promo")

        assert fit is not None
        assert fit.fit_data["seasonal_order"] == (1, 0, 0, 7)
        assert "promo" in fit.fit_data["exog_cols"]

    def test_fit_without_seasonal(self, monthly_seasonal_data):
        """Test SARIMAX reduces to ARIMA when no seasonal components."""
        spec = sarimax_reg(non_seasonal_ar=2, non_seasonal_differences=1, non_seasonal_ma=1)

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        assert fit is not None
        assert fit.fit_data["order"] == (2, 1, 1)
        assert fit.fit_data["seasonal_order"] == (0, 0, 0, 0)

    def test_fit_no_intercept(self, monthly_seasonal_data):
        """Test SARIMAX without intercept."""
        spec = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=False
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        assert fit is not None
        # Verify trend parameter was set correctly
        # (Can't easily check without accessing model internals)


class TestSarimaxRegPrediction:
    """Test SARIMAX predictions."""

    def test_predict_numeric(self, monthly_seasonal_data):
        """Test numeric predictions."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        fit = spec.fit(train, "sales ~ date + temperature")
        predictions = fit.predict(test, type="numeric")

        assert predictions is not None
        assert ".pred" in predictions.columns
        assert len(predictions) == len(test)
        # Check that prediction index matches test dates
        pd.testing.assert_index_equal(predictions.index, pd.DatetimeIndex(test["date"]))

    def test_predict_conf_int(self, monthly_seasonal_data):
        """Test predictions with confidence intervals."""
        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12)

        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        fit = spec.fit(train, "sales ~ date + temperature")
        predictions = fit.predict(test, type="conf_int")

        assert predictions is not None
        assert ".pred" in predictions.columns
        assert ".pred_lower" in predictions.columns
        assert ".pred_upper" in predictions.columns
        assert len(predictions) == len(test)

        # Check that intervals are ordered correctly
        assert (predictions[".pred_lower"] <= predictions[".pred"]).all()
        assert (predictions[".pred"] <= predictions[".pred_upper"]).all()

    def test_predict_future_without_exog(self, monthly_seasonal_data):
        """Test predictions on future dates without exogenous variables."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        # Create future dates
        future_dates = pd.DataFrame(
            {
                "date": pd.date_range(
                    start=train["date"].max() + pd.DateOffset(months=1), periods=12, freq="MS"
                )
            }
        )

        predictions = fit.predict(future_dates, type="numeric")

        assert predictions is not None
        assert len(predictions) == 12
        assert ".pred" in predictions.columns


class TestSarimaxRegExtractOutputs:
    """Test extract_outputs() method."""

    def test_extract_outputs_structure(self, monthly_seasonal_data):
        """Test that extract_outputs returns proper three-DataFrame structure."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date + temperature")

        outputs, coefficients, stats = fit.extract_outputs()

        # Check outputs DataFrame
        assert isinstance(outputs, pd.DataFrame)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "forecast" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns
        assert len(outputs) == len(train)

        # Check coefficients DataFrame (ARIMA-compatible schema)
        assert isinstance(coefficients, pd.DataFrame)
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns
        assert "std_error" in coefficients.columns
        assert "p_value" in coefficients.columns
        assert len(coefficients) > 0

        # Check stats DataFrame (long format: metric, value, split)
        assert isinstance(stats, pd.DataFrame)
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert "split" in stats.columns
        # Verify key metrics exist as rows
        metric_names = stats["metric"].tolist()
        assert "rmse" in metric_names
        assert "mae" in metric_names
        assert "aic" in metric_names
        assert "bic" in metric_names

    def test_extract_outputs_seasonal_info(self, monthly_seasonal_data):
        """Test that seasonal order information is in stats."""
        spec = sarimax_reg(
            non_seasonal_ar=2,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        # Stats are now in long format - look up by metric name
        stats_dict = dict(zip(stats["metric"], stats["value"]))
        assert "order" in stats_dict
        assert "seasonal_order" in stats_dict
        assert "(2, 1, 1)" == stats_dict["order"]
        assert "(1, 1, 1, 12)" == stats_dict["seasonal_order"]

    def test_forecast_column_semantics(self, monthly_seasonal_data):
        """Test that forecast column follows combine_first semantics."""
        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12)

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        outputs, _, _ = fit.extract_outputs()

        # Forecast should equal actuals where actuals exist
        assert np.allclose(
            outputs["forecast"].values, outputs["actuals"].values, rtol=1e-10, equal_nan=True
        )


class TestSarimaxRegEvaluation:
    """Test evaluate() method."""

    def test_evaluate_basic(self, monthly_seasonal_data):
        """Test basic evaluation on test set."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )

        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        fit = spec.fit(train, "sales ~ date + temperature")
        fit_eval = fit.evaluate(test)

        assert fit_eval is not None
        # Check that evaluation data was stored
        assert "test_data" in fit_eval.evaluation_data
        assert "test_predictions" in fit_eval.evaluation_data

        # Verify predictions were generated
        test_preds = fit_eval.evaluation_data["test_predictions"]
        assert ".pred" in test_preds.columns
        assert len(test_preds) == len(test)


class TestSarimaxRegDifferentPeriods:
    """Test SARIMAX with different seasonal periods."""

    def test_quarterly_seasonality(self):
        """Test quarterly data with yearly seasonality (period=4)."""
        np.random.seed(42)
        n = 60  # 15 years of quarterly data

        dates = pd.date_range(start="2000Q1", periods=n, freq="QS")
        seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 4)
        y = 100 + np.arange(n) * 0.5 + seasonal + np.random.normal(0, 3, n)

        df = pd.DataFrame({"date": dates, "y": y})

        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=4)

        train = df.iloc[:50]
        fit = spec.fit(train, "y ~ date")

        assert fit is not None
        assert fit.fit_data["seasonal_order"] == (1, 0, 0, 4)

    def test_hourly_daily_seasonality(self):
        """Test hourly data with daily seasonality (period=24)."""
        np.random.seed(456)
        n = 168  # 1 week of hourly data

        dates = pd.date_range(start="2023-01-01", periods=n, freq="h")
        seasonal = 5 * np.sin(2 * np.pi * np.arange(n) / 24)
        y = 50 + seasonal + np.random.normal(0, 2, n)

        df = pd.DataFrame({"date": dates, "demand": y})

        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=24)

        train = df.iloc[:150]
        fit = spec.fit(train, "demand ~ date")

        assert fit is not None
        assert fit.fit_data["seasonal_order"] == (1, 0, 0, 24)


class TestSarimaxRegEdgeCases:
    """Test edge cases and error handling."""

    def test_high_order_parameters(self, monthly_seasonal_data):
        """Test with higher order AR/MA parameters."""
        spec = sarimax_reg(
            non_seasonal_ar=3, non_seasonal_ma=2, seasonal_ar=2, seasonal_ma=1, seasonal_period=12
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date")

        assert fit is not None
        assert fit.fit_data["order"] == (3, 0, 2)
        assert fit.fit_data["seasonal_order"] == (2, 0, 1, 12)

    def test_multiple_exogenous(self, monthly_seasonal_data):
        """Test with multiple exogenous variables."""
        # Add another exogenous variable
        monthly_seasonal_data["promo"] = np.random.binomial(1, 0.2, len(monthly_seasonal_data))

        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12)

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date + temperature + promo")

        assert fit is not None
        assert set(fit.fit_data["exog_cols"]) == {"temperature", "promo"}

    def test_dot_notation_exog(self, monthly_seasonal_data):
        """Test dot notation for including all exogenous variables."""
        spec = sarimax_reg(non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12)

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ .")

        assert fit is not None
        # Should include temperature but not date (datetime excluded)
        assert "temperature" in fit.fit_data["exog_cols"]
        assert "date" not in fit.fit_data["exog_cols"]


class TestSarimaxRegModelComparison:
    """Test comparing SARIMAX models with different specifications."""

    def test_compare_seasonal_vs_nonseasonal(self, monthly_seasonal_data):
        """Compare seasonal vs non-seasonal SARIMAX models."""
        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        # Non-seasonal ARIMA
        spec_arima = sarimax_reg(non_seasonal_ar=2, non_seasonal_differences=1, non_seasonal_ma=1)
        fit_arima = spec_arima.fit(train, "sales ~ date + temperature")

        # Seasonal SARIMAX
        spec_sarimax = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )
        fit_sarimax = spec_sarimax.fit(train, "sales ~ date + temperature")

        # Both should fit successfully
        assert fit_arima is not None
        assert fit_sarimax is not None

        # Get predictions
        pred_arima = fit_arima.predict(test)
        pred_sarimax = fit_sarimax.predict(test)

        assert len(pred_arima) == len(test)
        assert len(pred_sarimax) == len(test)

        # Extract stats to compare AIC/BIC (now in long format)
        _, _, stats_arima = fit_arima.extract_outputs()
        _, _, stats_sarimax = fit_sarimax.extract_outputs()

        # Both should have valid AIC/BIC (look up by metric name)
        aic_arima = stats_arima.loc[stats_arima["metric"] == "aic", "value"].iloc[0]
        aic_sarimax = stats_sarimax.loc[stats_sarimax["metric"] == "aic", "value"].iloc[0]
        assert not pd.isna(aic_arima)
        assert not pd.isna(aic_sarimax)


class TestSarimaxRegIntercept:
    """Test SARIMAX with and without intercept parameter."""

    def test_with_intercept(self, monthly_seasonal_data):
        """Test SARIMAX with intercept (default behavior)."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
            with_intercept=True,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date + temperature")

        # Extract outputs
        outputs, coefficients, stats = fit.extract_outputs()

        # Should have intercept/drift parameter (now uses 'variable' column)
        has_intercept = any(
            "intercept" in str(term).lower() or "drift" in str(term).lower()
            for term in coefficients["variable"]
        )
        assert has_intercept, "Model with_intercept=True should have intercept parameter"

        # Verify all DataFrames are valid
        assert len(outputs) == len(train)
        assert len(coefficients) > 0
        # Stats is now long format
        assert "metric" in stats.columns

    def test_without_intercept(self, monthly_seasonal_data):
        """Test SARIMAX without intercept."""
        spec = sarimax_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
            with_intercept=False,
        )

        train = monthly_seasonal_data.iloc[:100]
        fit = spec.fit(train, "sales ~ date + temperature")

        # Extract outputs
        outputs, coefficients, stats = fit.extract_outputs()

        # Should NOT have intercept/drift parameter (now uses 'variable' column)
        has_intercept = any(
            "intercept" in str(term).lower() or "drift" in str(term).lower()
            for term in coefficients["variable"]
        )
        assert not has_intercept, "Model with_intercept=False should not have intercept parameter"

        # Verify all DataFrames are valid
        assert len(outputs) == len(train)
        assert len(coefficients) > 0
        # Stats is now long format
        assert "metric" in stats.columns

    def test_intercept_parameter_difference(self, monthly_seasonal_data):
        """Test that intercept parameter adds exactly one additional parameter."""
        train = monthly_seasonal_data.iloc[:100]

        # Fit with intercept
        spec_with = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=True
        )
        fit_with = spec_with.fit(train, "sales ~ date + temperature")
        _, coefs_with, _ = fit_with.extract_outputs()

        # Fit without intercept
        spec_without = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=False
        )
        fit_without = spec_without.fit(train, "sales ~ date + temperature")
        _, coefs_without, _ = fit_without.extract_outputs()

        # Difference should be exactly 1 parameter (the intercept)
        param_diff = len(coefs_with) - len(coefs_without)
        assert param_diff == 1, f"Expected 1 parameter difference, got {param_diff}"

    def test_extract_outputs_compatibility(self, monthly_seasonal_data):
        """Test that extract_outputs() works correctly for both intercept configurations."""
        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        # Test with intercept
        spec_with = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=True
        )
        fit_with = spec_with.fit(train, "sales ~ date + temperature")
        outputs_with, coefs_with, stats_with = fit_with.extract_outputs()

        # Test without intercept
        spec_without = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=False
        )
        fit_without = spec_without.fit(train, "sales ~ date + temperature")
        outputs_without, coefs_without, stats_without = fit_without.extract_outputs()

        # Both should have same DataFrame structure (same columns)
        assert list(outputs_with.columns) == list(outputs_without.columns)
        assert list(coefs_with.columns) == list(coefs_without.columns)
        assert list(stats_with.columns) == list(stats_without.columns)

        # Both should have all required columns (ARIMA-compatible schema)
        assert "actuals" in outputs_with.columns
        assert "fitted" in outputs_with.columns
        assert "forecast" in outputs_with.columns
        assert "residuals" in outputs_with.columns

        assert "variable" in coefs_with.columns
        assert "coefficient" in coefs_with.columns
        assert "std_error" in coefs_with.columns
        assert "p_value" in coefs_with.columns

        # Stats are now in long format
        assert "metric" in stats_with.columns
        assert "value" in stats_with.columns
        metric_names = stats_with["metric"].tolist()
        assert "rmse" in metric_names
        assert "aic" in metric_names
        assert "bic" in metric_names

    def test_predictions_with_both_configurations(self, monthly_seasonal_data):
        """Test that predictions work for both intercept configurations."""
        train = monthly_seasonal_data.iloc[:100]
        test = monthly_seasonal_data.iloc[100:110]

        # With intercept
        spec_with = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=True
        )
        fit_with = spec_with.fit(train, "sales ~ date + temperature")
        preds_with = fit_with.predict(test, type="conf_int")

        # Without intercept
        spec_without = sarimax_reg(
            non_seasonal_ar=1, seasonal_ar=1, seasonal_period=12, with_intercept=False
        )
        fit_without = spec_without.fit(train, "sales ~ date + temperature")
        preds_without = fit_without.predict(test, type="conf_int")

        # Both should have predictions
        assert len(preds_with) == len(test)
        assert len(preds_without) == len(test)

        # Both should have confidence intervals
        assert ".pred" in preds_with.columns
        assert ".pred_lower" in preds_with.columns
        assert ".pred_upper" in preds_with.columns

        assert ".pred" in preds_without.columns
        assert ".pred_lower" in preds_without.columns
        assert ".pred_upper" in preds_without.columns

        # Predictions should be different (but both valid)
        assert not preds_with[".pred"].equals(preds_without[".pred"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
