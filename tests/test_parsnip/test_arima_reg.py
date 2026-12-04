"""
Tests for arima_reg() model specification and statsmodels ARIMA engine.
"""

import pytest

pytestmark = pytest.mark.slow
import pandas as pd
import numpy as np
from py_parsnip import arima_reg


@pytest.fixture
def ts_data():
    """Generate simple time series data: trend + noise + exogenous."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "y": np.cumsum(np.random.randn(100)) + np.arange(100) * 0.1,
            "x1": np.random.randn(100),
        }
    )
    return df


@pytest.fixture
def seasonal_data():
    """Generate monthly data with yearly seasonality."""
    np.random.seed(42)
    n = 120
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    trend = np.linspace(100, 200, n)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n) / 12)
    y = trend + seasonal + np.random.normal(0, 5, n)
    return pd.DataFrame({"date": dates, "y": y})


class TestArimaRegSpecification:
    """Test arima_reg() model specification."""

    def test_arima_reg_basic_spec(self):
        """Test creating a basic ARIMA spec with order params."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        assert spec.model_type == "arima_reg"
        assert spec.engine == "statsmodels"
        assert spec.mode == "regression"
        assert spec.args["non_seasonal_ar"] == 1
        assert spec.args["non_seasonal_differences"] == 1
        assert spec.args["non_seasonal_ma"] == 1

    def test_arima_reg_defaults(self):
        """Test default parameter values (ARIMA(0,0,0))."""
        spec = arima_reg()
        assert spec.args["non_seasonal_ar"] == 0
        assert spec.args["non_seasonal_differences"] == 0
        assert spec.args["non_seasonal_ma"] == 0
        assert spec.args["seasonal_period"] is None

    def test_arima_reg_seasonal_params(self):
        """Test seasonal parameter specification."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )
        assert spec.args["seasonal_ar"] == 1
        assert spec.args["seasonal_differences"] == 1
        assert spec.args["seasonal_ma"] == 1
        assert spec.args["seasonal_period"] == 12


class TestArimaRegFitting:
    """Test fitting ARIMA models."""

    def test_arima_reg_basic_fit(self, ts_data):
        """Create arima_reg with order params, fit on simple data."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")

        assert fit is not None
        assert fit.spec.model_type == "arima_reg"
        assert fit.fit_data["order"] == (1, 1, 1)
        assert fit.fit_data["seasonal_order"] == (0, 0, 0, 0)
        assert fit.fit_data["n_obs"] == 80

    def test_arima_reg_predict(self, ts_data):
        """Verify predict returns DataFrame with .pred column."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        test = ts_data.iloc[80:]

        fit = spec.fit(train, "y ~ date")
        preds = fit.predict(test)

        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == 20
        assert preds[".pred"].notna().all()

    def test_arima_reg_extract_outputs(self, ts_data):
        """Verify 3-DataFrame pattern (outputs, coefficients, stats)."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")
        outputs, coefficients, stats = fit.extract_outputs()

        # Outputs
        assert isinstance(outputs, pd.DataFrame)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns
        assert len(outputs) > 0

        # Coefficients
        assert isinstance(coefficients, pd.DataFrame)
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns
        assert "std_error" in coefficients.columns

        # Stats
        assert isinstance(stats, pd.DataFrame)
        assert "metric" in stats.columns
        assert "value" in stats.columns

    def test_arima_reg_exogenous(self, ts_data):
        """Test ARIMA with exogenous variables in formula."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        test = ts_data.iloc[80:]

        fit = spec.fit(train, "y ~ date + x1")

        assert fit.fit_data["exog_vars"] == ["x1"]
        assert fit.fit_data["outcome_name"] == "y"

        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == 20

    def test_arima_reg_seasonal(self, seasonal_data):
        """Test with seasonal parameters SARIMA(1,1,1)(1,1,1)[12]."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=12,
        )
        train = seasonal_data.iloc[:96]
        fit = spec.fit(train, "y ~ date")

        assert fit.fit_data["order"] == (1, 1, 1)
        assert fit.fit_data["seasonal_order"] == (1, 1, 1, 12)

    def test_arima_reg_white_noise(self, ts_data):
        """Test ARIMA(0,0,0) which is essentially white noise / intercept-only."""
        spec = arima_reg(
            non_seasonal_ar=0,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")

        assert fit.fit_data["order"] == (0, 0, 0)

    def test_arima_reg_residual_diagnostics(self, ts_data):
        """Stats should include DW, Shapiro-Wilk, Ljung-Box."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")
        _, _, stats = fit.extract_outputs()

        metric_names = stats["metric"].tolist()
        # Check for residual diagnostic metrics
        assert "durbin_watson" in metric_names
        assert "shapiro_wilk_stat" in metric_names or "shapiro_wilk_pvalue" in metric_names
        assert "ljung_box_stat" in metric_names or "ljung_box_pvalue" in metric_names

    def test_arima_reg_coefficients_schema(self, ts_data):
        """Coefficients have variable, coefficient, std_error columns."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")
        _, coefficients, _ = fit.extract_outputs()

        required_cols = ["variable", "coefficient", "std_error"]
        for col in required_cols:
            assert col in coefficients.columns, f"Missing column: {col}"
        assert len(coefficients) > 0

    def test_arima_reg_in_workflow(self, ts_data):
        """Test ARIMA inside a Workflow."""
        from py_workflows import workflow

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        wf = workflow().add_formula("y ~ date").add_model(spec)

        train = ts_data.iloc[:80]
        test = ts_data.iloc[80:]

        fit = wf.fit(train)
        assert fit is not None

        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == 20

    def test_arima_reg_aic_bic_in_stats(self, ts_data):
        """Stats should include AIC and BIC model selection criteria."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        fit = spec.fit(train, "y ~ date")
        _, _, stats = fit.extract_outputs()

        metric_names = stats["metric"].tolist()
        assert "aic" in metric_names
        assert "bic" in metric_names

        aic_val = stats.loc[stats["metric"] == "aic", "value"].iloc[0]
        bic_val = stats.loc[stats["metric"] == "bic", "value"].iloc[0]
        assert np.isfinite(aic_val)
        assert np.isfinite(bic_val)

    def test_arima_reg_predict_conf_int(self, ts_data):
        """Test prediction intervals via conf_int type."""
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        train = ts_data.iloc[:80]
        test = ts_data.iloc[80:]

        fit = spec.fit(train, "y ~ date")
        preds = fit.predict(test, type="conf_int")

        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert (preds[".pred_lower"] <= preds[".pred"]).all()
        assert (preds[".pred_upper"] >= preds[".pred"]).all()
