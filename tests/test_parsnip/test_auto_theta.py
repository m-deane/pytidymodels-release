"""
Tests for auto_theta (Auto Theta) specification.

Requires: statsforecast (skipped gracefully when absent).

Verifies:
- ModelSpec creation and defaults
- fit_raw path on univariate time series
- Three-DataFrame extract_outputs() contract
- predict() returns a DataFrame with .pred column
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

from py_parsnip import auto_theta, ModelSpec, ModelFit  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_data():
    """Short univariate time series suitable for Theta method."""
    rng = np.random.default_rng(42)
    n = 48
    trend = np.linspace(200, 260, n)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = rng.normal(0, 4, n)
    y = trend + seasonal + noise
    dates = pd.date_range("2019-01-01", periods=n, freq="ME")
    return pd.DataFrame({"date": dates, "y": y})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestAutoThetaSpec:
    """Test auto_theta() model specification."""

    def test_default_spec(self):
        spec = auto_theta()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "auto_theta"
        assert spec.engine == "statsforecast"
        assert spec.mode == "regression"

    def test_season_length_stored(self):
        spec = auto_theta(season_length=12)
        assert spec.args.get("season_length") == 12

    def test_decomposition_type_stored(self):
        spec = auto_theta(decomposition_type="additive")
        assert spec.args["decomposition_type"] == "additive"

    def test_default_decomposition_type(self):
        spec = auto_theta()
        assert spec.args.get("decomposition_type", "multiplicative") == "multiplicative"

    def test_spec_immutability(self):
        spec1 = auto_theta(decomposition_type="multiplicative")
        spec2 = spec1.set_args(decomposition_type="additive")
        assert spec1.args["decomposition_type"] == "multiplicative"
        assert spec2.args["decomposition_type"] == "additive"

    def test_invalid_decomposition_type_raises(self):
        with pytest.raises(ValueError, match="decomposition_type must be one of"):
            auto_theta(decomposition_type="Additive")

    def test_invalid_decomposition_type_misspelling_raises(self):
        with pytest.raises(ValueError, match="decomposition_type must be one of"):
            auto_theta(decomposition_type="additve")


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestAutoThetaFit:
    """Test auto_theta fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        preds = fit.predict(ts_data)
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns

    def test_extract_outputs_three_dataframes(self, ts_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) > 0
        assert "actual" in outputs.columns or "actuals" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "n_obs", "season_length"))

    def test_extract_outputs_coefficients_is_dataframe(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        # Theta has no traditional coefficients — may be empty DataFrame
        assert isinstance(coefficients, pd.DataFrame)


# ---------------------------------------------------------------------------
# F-044: three-DataFrame metadata contract (collect_metrics / autoplot / ranking)
# ---------------------------------------------------------------------------


class TestAutoThetaMetadataContract:
    """Verify the three-DataFrame metadata contract (F-044)."""

    def test_outputs_has_model_and_group_columns(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        outputs, _, _ = fit.extract_outputs()
        for col in ("model", "model_group_name", "group", "split"):
            assert col in outputs.columns, f"outputs missing '{col}'"
        assert (outputs["split"] == "train").any()
        assert (outputs["group"] == "global").all()

    def test_coefficients_have_full_column_contract(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        for col in (
            "variable",
            "coefficient",
            "std_error",
            "p_value",
            "model",
            "model_group_name",
            "group",
        ):
            assert col in coefficients.columns, f"coefficients missing '{col}'"
        assert len(coefficients) > 0

    def test_stats_have_model_and_group_columns(self, ts_data):
        spec = auto_theta()
        fit = spec.fit(ts_data, "y ~ date")
        _, _, stats = fit.extract_outputs()
        for col in ("metric", "value", "model", "model_group_name", "group"):
            assert col in stats.columns, f"stats missing '{col}'"
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae"))
