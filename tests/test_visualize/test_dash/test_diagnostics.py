"""Tests for py_visualize.dash.utils.diagnostics module."""

import pytest
import pandas as pd
import numpy as np

from py_visualize.dash.utils.diagnostics import (
    calculate_durbin_watson,
    calculate_shapiro_wilk,
    calculate_breusch_pagan,
    calculate_traffic_lights,
    get_traffic_light_color,
)


class TestCalculateDurbinWatson:
    """Tests for calculate_durbin_watson function."""

    def test_durbin_watson_no_autocorrelation(self):
        """Test DW statistic with random residuals (no autocorrelation)."""
        np.random.seed(42)
        residuals = np.random.randn(100)
        result = calculate_durbin_watson(residuals)
        # Should be close to 2 for random data
        assert 1.0 < result < 3.0

    def test_durbin_watson_positive_autocorrelation(self):
        """Test DW statistic with positive autocorrelation."""
        # Create positively autocorrelated residuals
        np.random.seed(42)
        residuals = np.zeros(100)
        residuals[0] = np.random.randn()
        for i in range(1, 100):
            residuals[i] = 0.9 * residuals[i - 1] + np.random.randn() * 0.1
        result = calculate_durbin_watson(residuals)
        # Should be less than 2 for positive autocorrelation
        assert result < 2.0

    def test_durbin_watson_bounded(self):
        """Test that DW is bounded between 0 and 4."""
        np.random.seed(42)
        residuals = np.random.randn(100)
        result = calculate_durbin_watson(residuals)
        assert 0 <= result <= 4

    def test_durbin_watson_short_series(self):
        """Test DW with short series."""
        residuals = np.array([1, -1, 1])
        result = calculate_durbin_watson(residuals)
        assert isinstance(result, (int, float))


class TestCalculateShapiroWilk:
    """Tests for calculate_shapiro_wilk function."""

    def test_shapiro_normal_data(self):
        """Test Shapiro-Wilk with normal data."""
        np.random.seed(42)
        data = np.random.randn(100)
        stat, p_value = calculate_shapiro_wilk(data)
        # P-value should be high for normal data
        assert p_value > 0.05

    def test_shapiro_non_normal_data(self):
        """Test Shapiro-Wilk with non-normal data."""
        # Highly skewed data
        np.random.seed(42)
        data = np.exp(np.random.randn(100))
        stat, p_value = calculate_shapiro_wilk(data)
        # P-value should be low for non-normal data
        assert p_value < 0.05

    def test_shapiro_bounded(self):
        """Test that Shapiro-Wilk statistic is bounded."""
        np.random.seed(42)
        data = np.random.randn(100)
        stat, p_value = calculate_shapiro_wilk(data)
        assert 0 <= stat <= 1
        assert 0 <= p_value <= 1


class TestCalculateBreuschPagan:
    """Tests for calculate_breusch_pagan function."""

    def test_breusch_pagan_basic(self):
        """Test Breusch-Pagan test basic functionality."""
        np.random.seed(42)
        residuals = np.random.randn(100)
        fitted = np.random.randn(100) * 10 + 100
        result = calculate_breusch_pagan(residuals, fitted)
        assert isinstance(result, (tuple, float))

    def test_breusch_pagan_homoscedastic(self):
        """Test BP with homoscedastic residuals."""
        np.random.seed(42)
        fitted = np.linspace(0, 10, 100)
        residuals = np.random.randn(100) * 2  # Constant variance
        stat, p_value = calculate_breusch_pagan(residuals, fitted)
        # P-value should be high for homoscedastic data
        assert p_value > 0.01


class TestCalculateTrafficLights:
    """Tests for calculate_traffic_lights function."""

    def test_traffic_lights_basic(self, single_model_outputs, single_model_coefficients):
        """Test basic traffic lights calculation."""
        result = calculate_traffic_lights(single_model_outputs, single_model_coefficients)
        assert isinstance(result, dict)

    def test_traffic_lights_has_required_keys(
        self, single_model_outputs, single_model_coefficients
    ):
        """Test that result has required diagnostic keys."""
        result = calculate_traffic_lights(single_model_outputs, single_model_coefficients)
        expected_keys = [
            "autocorrelation",
            "multicollinearity",
            "normality",
            "p_values",
            "max_p_value",
        ]
        for key in expected_keys:
            assert key in result

    def test_traffic_lights_values_are_dicts(self, single_model_outputs, single_model_coefficients):
        """Test that each diagnostic has value and color."""
        result = calculate_traffic_lights(single_model_outputs, single_model_coefficients)
        for key, value in result.items():
            assert isinstance(value, dict)
            assert "value" in value
            assert "color" in value

    def test_traffic_lights_empty_data(self, empty_dataframe, single_model_coefficients):
        """Test traffic lights with empty data."""
        result = calculate_traffic_lights(empty_dataframe, single_model_coefficients)
        assert isinstance(result, dict)


class TestGetTrafficLightColorFunction:
    """Tests for get_traffic_light_color function with different metric types."""

    def test_durbin_watson_good(self):
        """Test DW good range (1.5-2.5)."""
        color = get_traffic_light_color(2.0, "durbin_watson")
        assert color == "green"

    def test_durbin_watson_warning(self):
        """Test DW warning range."""
        color = get_traffic_light_color(1.3, "durbin_watson")
        assert color == "yellow"

    def test_durbin_watson_bad(self):
        """Test DW bad range."""
        color = get_traffic_light_color(0.5, "durbin_watson")
        assert color == "red"

    def test_vif_good(self):
        """Test VIF good range (<5)."""
        color = get_traffic_light_color(2.0, "vif")
        assert color == "green"

    def test_vif_warning(self):
        """Test VIF warning range (5-10)."""
        color = get_traffic_light_color(7.0, "vif")
        assert color == "yellow"

    def test_vif_bad(self):
        """Test VIF bad range (>10)."""
        color = get_traffic_light_color(15.0, "vif")
        assert color == "red"

    def test_normality_pvalue_good(self):
        """Test normality p-value good (>0.05)."""
        color = get_traffic_light_color(0.5, "normality_pvalue")
        assert color == "green"

    def test_normality_pvalue_bad(self):
        """Test normality p-value bad (<0.01)."""
        color = get_traffic_light_color(0.005, "normality_pvalue")
        assert color == "red"

    def test_p_value_significant(self):
        """Test coefficient p-value significant (<0.05)."""
        color = get_traffic_light_color(0.01, "p_value")
        assert color == "green"

    def test_p_value_not_significant(self):
        """Test coefficient p-value not significant (>0.10)."""
        color = get_traffic_light_color(0.15, "p_value")
        assert color == "red"

    def test_nan_value(self):
        """Test that NaN values return gray."""
        color = get_traffic_light_color(np.nan, "durbin_watson")
        assert color == "gray"

    def test_unknown_metric_type(self):
        """Test unknown metric type returns gray."""
        color = get_traffic_light_color(1.0, "unknown_metric")
        assert color == "gray"
