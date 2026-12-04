"""
Tests for TimeSeriesEngine abstract base class and TSBlueprint.
"""

import pytest
import pandas as pd
import numpy as np
import pickle

from py_hardhat.blueprint import Blueprint, TSBlueprint
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.engines.statsmodels_arima import StatsmodelsARIMAEngine


class TestTSBlueprint:
    """Test TSBlueprint dataclass."""

    def test_tsblueprint_creation(self):
        """TSBlueprint can be created with TS-specific fields."""
        ts_bp = TSBlueprint(
            formula="y ~ date",
            roles={"outcome": ("y",), "predictor": ()},
            factor_levels={},
            column_order=(),
            ptypes={"y": "float64"},
            date_col="date",
            frequency="M",
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            training_end_date=pd.Timestamp("2024-12-31"),
            training_length=120,
        )
        assert ts_bp.date_col == "date"
        assert ts_bp.frequency == "M"
        assert ts_bp.order == (1, 1, 1)
        assert ts_bp.seasonal_order == (1, 1, 1, 12)
        assert ts_bp.training_length == 120

    def test_tsblueprint_inherits_blueprint(self):
        """TSBlueprint is a subclass of Blueprint."""
        ts_bp = TSBlueprint(
            formula="y ~ x",
            roles={"outcome": ("y",), "predictor": ("x",)},
            factor_levels={},
            column_order=("x",),
            ptypes={"y": "float64"},
        )
        assert isinstance(ts_bp, Blueprint)

    def test_tsblueprint_frozen(self):
        """TSBlueprint should be immutable."""
        ts_bp = TSBlueprint(
            formula="y ~ x",
            roles={"outcome": ("y",), "predictor": ("x",)},
            factor_levels={},
            column_order=("x",),
            ptypes={"y": "float64"},
            date_col="date",
        )
        with pytest.raises(AttributeError):
            ts_bp.date_col = "other"

    def test_tsblueprint_picklable(self):
        """TSBlueprint must be picklable for parallel processing."""
        ts_bp = TSBlueprint(
            formula="y ~ date",
            roles={"outcome": ("y",), "predictor": (), "time_index": ("date",)},
            factor_levels={},
            column_order=(),
            ptypes={"y": "float64", "date": "datetime64[ns]"},
            date_col="date",
            frequency="M",
            order=(1, 1, 1),
            training_end_date=pd.Timestamp("2024-12-31"),
            training_length=120,
        )
        data = pickle.dumps(ts_bp)
        restored = pickle.loads(data)
        assert restored.date_col == "date"
        assert restored.frequency == "M"
        assert restored.order == (1, 1, 1)
        assert restored.training_length == 120
        assert isinstance(restored, TSBlueprint)
        assert isinstance(restored, Blueprint)

    def test_tsblueprint_defaults_to_none(self):
        """TS-specific fields default to None."""
        ts_bp = TSBlueprint(
            formula="y ~ x",
            roles={"outcome": ("y",), "predictor": ("x",)},
            factor_levels={},
            column_order=("x",),
            ptypes={"y": "float64"},
        )
        assert ts_bp.date_col is None
        assert ts_bp.frequency is None
        assert ts_bp.order is None
        assert ts_bp.seasonal_order is None
        assert ts_bp.training_end_date is None
        assert ts_bp.training_length is None

    def test_tsblueprint_roles_frozen(self):
        """TSBlueprint roles should be MappingProxyType."""
        from types import MappingProxyType

        ts_bp = TSBlueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x"]},
            factor_levels={},
            column_order=["x"],
            ptypes={"y": "float64"},
        )
        assert isinstance(ts_bp.roles, MappingProxyType)
        assert isinstance(ts_bp.column_order, tuple)


class TestBlueprintPickle:
    """Test Blueprint pickling (both base and TS)."""

    def test_blueprint_picklable(self):
        """Base Blueprint should be picklable."""
        bp = Blueprint(
            formula="y ~ x",
            roles={"outcome": ("y",), "predictor": ("x",)},
            factor_levels={"cat": ("A", "B")},
            column_order=("x",),
            ptypes={"y": "float64", "x": "float64"},
        )
        data = pickle.dumps(bp)
        restored = pickle.loads(data)
        assert restored.formula == "y ~ x"
        assert "outcome" in restored.roles
        assert restored.factor_levels["cat"] == ("A", "B")


class TestTimeSeriesEngineABC:
    """Test TimeSeriesEngine abstract base class."""

    def test_arima_inherits_ts_engine(self):
        """StatsmodelsARIMAEngine should inherit from TimeSeriesEngine."""
        assert issubclass(StatsmodelsARIMAEngine, TimeSeriesEngine)

    def test_infer_date_column_datetime_col(self):
        """_infer_date_column should find datetime column."""
        engine = StatsmodelsARIMAEngine()
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10, freq="D"),
                "value": range(10),
            }
        )
        assert engine._infer_date_column(df) == "date"

    def test_infer_date_column_datetime_index(self):
        """_infer_date_column should detect DatetimeIndex."""
        engine = StatsmodelsARIMAEngine()
        df = pd.DataFrame(
            {"value": range(10)},
            index=pd.date_range("2020-01-01", periods=10, freq="D"),
        )
        assert engine._infer_date_column(df) == "__index__"

    def test_infer_date_column_no_dates(self):
        """_infer_date_column should return None when no datetime found."""
        engine = StatsmodelsARIMAEngine()
        df = pd.DataFrame({"x": range(10), "y": range(10)})
        assert engine._infer_date_column(df) is None

    def test_infer_frequency(self):
        """_infer_frequency should detect frequency from dates."""
        engine = StatsmodelsARIMAEngine()
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        freq = engine._infer_frequency(dates)
        assert freq == "D"

    def test_infer_frequency_monthly(self):
        """_infer_frequency should detect monthly frequency."""
        engine = StatsmodelsARIMAEngine()
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        freq = engine._infer_frequency(dates)
        assert freq == "MS"

    def test_build_outputs_df(self):
        """_build_outputs_df should create standardized output."""
        engine = StatsmodelsARIMAEngine()
        n = 10
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        actuals = np.random.normal(0, 1, n)
        fitted = actuals + np.random.normal(0, 0.1, n)
        residuals = actuals - fitted

        df = engine._build_outputs_df(
            dates=dates.values,
            actuals=actuals,
            fitted=fitted,
            residuals=residuals,
            split="train",
            model_name="arima",
        )
        assert "date" in df.columns
        assert "actuals" in df.columns
        assert "fitted" in df.columns
        assert "forecast" in df.columns
        assert "residuals" in df.columns
        assert "split" in df.columns
        assert "model" in df.columns
        assert len(df) == n
        assert df["split"].iloc[0] == "train"
        assert df["model"].iloc[0] == "arima"

    def test_build_stats_df(self):
        """_build_stats_df should create standardized stats output."""
        engine = StatsmodelsARIMAEngine()
        metrics = {"rmse": 1.5, "mae": 1.2, "r_squared": 0.85}
        df = engine._build_stats_df(
            metrics_dict=metrics,
            split="train",
            model_name="arima",
        )
        assert "metric" in df.columns
        assert "value" in df.columns
        assert "split" in df.columns
        assert len(df) == 3
        assert set(df["metric"].tolist()) == {"rmse", "mae", "r_squared"}

    def test_calculate_metrics_delegation(self):
        """_calculate_metrics should delegate to centralized utility."""
        engine = StatsmodelsARIMAEngine()
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([1.1, 2.2, 2.8, 4.1, 5.3])
        metrics = engine._calculate_metrics(actuals, preds)
        assert "rmse" in metrics
        assert "mae" in metrics
        assert metrics["rmse"] > 0

    def test_calculate_residual_diagnostics_delegation(self):
        """_calculate_residual_diagnostics should delegate to centralized utility."""
        engine = StatsmodelsARIMAEngine()
        residuals = np.random.normal(0, 1, 50)
        diag = engine._calculate_residual_diagnostics(residuals)
        assert "durbin_watson" in diag
        assert "shapiro_wilk_stat" in diag
        assert "ljung_box_stat" in diag
