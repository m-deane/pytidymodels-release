"""
Tests for auto_ces (Auto CES) specification.

Requires: statsforecast (skipped gracefully when absent).

Verifies:
- ModelSpec creation and defaults
- fit_raw path on univariate time series
- Three-DataFrame extract_outputs() contract
- predict_raw / predict returns a DataFrame with .pred column
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

from py_parsnip import auto_ces, ModelSpec, ModelFit  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_data():
    """Short univariate time series suitable for CES."""
    rng = np.random.default_rng(42)
    n = 48
    trend = np.linspace(100, 150, n)
    noise = rng.normal(0, 3, n)
    y = trend + noise
    dates = pd.date_range("2020-01-01", periods=n, freq="ME")
    return pd.DataFrame({"date": dates, "y": y})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestAutoCESSpec:
    """Test auto_ces() model specification."""

    def test_default_spec(self):
        spec = auto_ces()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "auto_ces"
        assert spec.engine == "statsforecast"
        assert spec.mode == "regression"

    def test_season_length_stored(self):
        spec = auto_ces(season_length=12)
        assert spec.args.get("season_length") == 12

    def test_model_type_stored(self):
        spec = auto_ces(model="N")
        assert spec.args["model"] == "N"

    def test_spec_immutability(self):
        spec1 = auto_ces(model="Z")
        spec2 = spec1.set_args(model="N")
        assert spec1.args["model"] == "Z"
        assert spec2.args["model"] == "N"

    def test_spec_invalid_model_rejected_at_construction(self):
        with pytest.raises(ValueError, match="model must be one of"):
            auto_ces(model="X")


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestAutoCESFit:
    """Test auto_ces fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        preds = fit.predict(ts_data)
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns

    def test_extract_outputs_three_dataframes(self, ts_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) > 0
        assert "actual" in outputs.columns or "actuals" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "n_obs", "season_length"))

    def test_extract_outputs_coefficients_is_dataframe(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        # CES has no traditional coefficients — DataFrame may be empty
        assert isinstance(coefficients, pd.DataFrame)


# ---------------------------------------------------------------------------
# F-044: three-DataFrame metadata contract (collect_metrics / autoplot / ranking)
# ---------------------------------------------------------------------------


class TestAutoCESMetadataContract:
    """Verify the three-DataFrame metadata contract (F-044)."""

    def test_outputs_has_model_and_group_columns(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        outputs, _, _ = fit.extract_outputs()
        for col in ("model", "model_group_name", "group", "split"):
            assert col in outputs.columns, f"outputs missing '{col}'"
        # split should be populated for observation-level rows
        assert (outputs["split"] == "train").any()
        # group defaults to "global" for ungrouped fits
        assert (outputs["group"] == "global").all()

    def test_coefficients_have_full_column_contract(self, ts_data):
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        # Coefficients may carry placeholder rows but must expose the standard
        # contract columns so downstream concat/ranking does not KeyError.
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
        spec = auto_ces()
        fit = spec.fit(ts_data, "y ~ date")
        _, _, stats = fit.extract_outputs()
        for col in ("metric", "value", "model", "model_group_name", "group"):
            assert col in stats.columns, f"stats missing '{col}'"
        # Model-level metrics present so collect_metrics finds rmse/mae
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae"))
