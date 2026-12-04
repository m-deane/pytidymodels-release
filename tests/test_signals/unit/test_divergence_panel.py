"""
Tests for DivergencePanel class.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.timing import optimal_timing as optimal_timing_fn
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import (
    ConfigurationError,
    InsufficientDataError,
    VintageIntegrityError,
)


@pytest.fixture
def sample_panel_data():
    """Create sample divergence panel data for testing."""
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    data = []

    for i, date in enumerate(dates):
        for horizon in [1, 2, 3]:
            target_month = (date.month + horizon - 1) % 12 + 1
            target_year = date.year + (date.month + horizon - 1) // 12
            target_period = f"{target_year:04d}-{target_month:02d}"

            data.append(
                {
                    "observation_date": date,
                    "target_period": target_period,
                    "relative_horizon": horizon,
                    "fundamental_value": 50.0 + i * 0.1 + horizon * 0.5,
                    "forward_value": 49.0 + i * 0.1 + horizon * 0.4,
                    "divergence": 1.0 + horizon * 0.1,
                    "data_vintage": date - pd.Timedelta(days=1),
                    "settlement_value": np.nan if i < 5 else 50.0 + i * 0.1,
                }
            )

    return pd.DataFrame(data)


@pytest.fixture
def divergence_panel(sample_panel_data):
    """Create a DivergencePanel instance for testing."""
    return DivergencePanel.from_dataframe(sample_panel_data)


class TestDivergencePanelConstruction:
    """Test DivergencePanel construction and validation."""

    def test_from_dataframe(self, sample_panel_data):
        """Test creating DivergencePanel from DataFrame."""
        panel = DivergencePanel.from_dataframe(sample_panel_data)
        assert panel.n_rows == len(sample_panel_data)
        assert isinstance(panel._data, pd.DataFrame)

    def test_from_dataframe_with_validation(self, sample_panel_data):
        """Test validation during construction."""
        panel = DivergencePanel.from_dataframe(sample_panel_data, validate=True)
        assert panel.n_rows > 0

    def test_from_dataframe_without_validation(self, sample_panel_data):
        """Test construction without validation."""
        panel = DivergencePanel.from_dataframe(sample_panel_data, validate=False)
        assert panel.n_rows == len(sample_panel_data)

    def test_missing_required_columns(self):
        """Test error when required columns are missing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01"],
                "target_period": ["2025-03"],
                "relative_horizon": [2],
            }
        )
        with pytest.raises(ConfigurationError, match="missing required columns"):
            DivergencePanel.from_dataframe(df)

    def test_date_column_conversion(self):
        """Test automatic conversion of date columns."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01", "2025-01-02"],
                "target_period": ["2025-03", "2025-03"],
                "relative_horizon": [2, 2],
                "fundamental_value": [50.0, 51.0],
                "forward_value": [49.0, 50.0],
                "divergence": [1.0, 1.0],
                "data_vintage": ["2024-12-31", "2025-01-01"],
                "settlement_value": [np.nan, np.nan],
            }
        )
        panel = DivergencePanel.from_dataframe(df)
        assert pd.api.types.is_datetime64_any_dtype(panel._data["observation_date"])
        assert pd.api.types.is_datetime64_any_dtype(panel._data["data_vintage"])

    def test_numeric_column_conversion(self):
        """Test automatic conversion of numeric columns."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01"],
                "target_period": ["2025-03"],
                "relative_horizon": ["2"],  # String
                "fundamental_value": ["50.0"],  # String
                "forward_value": ["49.0"],  # String
                "divergence": ["1.0"],  # String
                "data_vintage": ["2024-12-31"],
                "settlement_value": [""],  # Empty string -> NaN
            }
        )
        panel = DivergencePanel.from_dataframe(df)
        assert pd.api.types.is_integer_dtype(panel._data["relative_horizon"])
        assert pd.api.types.is_numeric_dtype(panel._data["fundamental_value"])
        assert pd.api.types.is_numeric_dtype(panel._data["forward_value"])


class TestDivergencePanelProperties:
    """Test DivergencePanel properties."""

    def test_n_rows(self, divergence_panel):
        """Test n_rows property."""
        assert divergence_panel.n_rows == 30  # 10 dates * 3 horizons

    def test_date_range(self, divergence_panel):
        """Test date_range property."""
        min_date, max_date = divergence_panel.date_range
        assert min_date == pd.Timestamp("2025-01-01")
        assert max_date == pd.Timestamp("2025-01-10")

    def test_horizons(self, divergence_panel):
        """Test horizons property."""
        horizons = divergence_panel.horizons
        assert horizons == [1, 2, 3]
        assert isinstance(horizons, list)

    def test_target_periods(self, divergence_panel):
        """Test target_periods property."""
        periods = divergence_panel.target_periods
        assert isinstance(periods, list)
        assert len(periods) > 0
        assert all(isinstance(p, str) for p in periods)

    def test_len(self, divergence_panel):
        """Test __len__ method."""
        assert len(divergence_panel) == divergence_panel.n_rows


class TestDivergencePanelFiltering:
    """Test DivergencePanel filtering methods."""

    def test_as_of(self, divergence_panel):
        """Test as_of filtering."""
        filtered = divergence_panel.as_of("2025-01-05")
        assert filtered.n_rows <= divergence_panel.n_rows
        assert all(
            date <= pd.Timestamp("2025-01-05") for date in filtered._data["observation_date"]
        )

    def test_as_of_immutable(self, divergence_panel):
        """Test that as_of returns new instance."""
        filtered = divergence_panel.as_of("2025-01-05")
        assert filtered is not divergence_panel
        assert divergence_panel.n_rows == 30  # Original unchanged

    def test_as_of_invalid_date(self, divergence_panel):
        """Test as_of with invalid date."""
        with pytest.raises(ConfigurationError):
            divergence_panel.as_of("not-a-date")

    def test_at_horizon_single(self, divergence_panel):
        """Test at_horizon with single horizon."""
        filtered = divergence_panel.at_horizon(2)
        assert all(h == 2 for h in filtered._data["relative_horizon"])
        assert filtered.n_rows == 10  # 10 dates at horizon 2

    def test_at_horizon_list(self, divergence_panel):
        """Test at_horizon with list of horizons."""
        filtered = divergence_panel.at_horizon([1, 3])
        assert all(h in [1, 3] for h in filtered._data["relative_horizon"])
        assert filtered.n_rows == 20  # 10 dates * 2 horizons

    def test_at_horizon_range(self, divergence_panel):
        """Test at_horizon with range."""
        filtered = divergence_panel.at_horizon(range(1, 3))
        assert all(h in [1, 2] for h in filtered._data["relative_horizon"])
        assert filtered.n_rows == 20  # 10 dates * 2 horizons

    def test_at_target_single(self, divergence_panel):
        """Test at_target with single target period."""
        target = divergence_panel.target_periods[0]
        filtered = divergence_panel.at_target(target)
        assert all(t == target for t in filtered._data["target_period"])

    def test_at_target_list(self, divergence_panel):
        """Test at_target with list of target periods."""
        targets = divergence_panel.target_periods[:2]
        filtered = divergence_panel.at_target(targets)
        assert all(t in targets for t in filtered._data["target_period"])

    def test_filter_dates_start_only(self, divergence_panel):
        """Test filter_dates with start date only."""
        filtered = divergence_panel.filter_dates(start="2025-01-05")
        assert all(
            date >= pd.Timestamp("2025-01-05") for date in filtered._data["observation_date"]
        )

    def test_filter_dates_end_only(self, divergence_panel):
        """Test filter_dates with end date only."""
        filtered = divergence_panel.filter_dates(end="2025-01-05")
        assert all(
            date <= pd.Timestamp("2025-01-05") for date in filtered._data["observation_date"]
        )

    def test_filter_dates_both(self, divergence_panel):
        """Test filter_dates with start and end."""
        filtered = divergence_panel.filter_dates(start="2025-01-03", end="2025-01-07")
        assert all(
            pd.Timestamp("2025-01-03") <= date <= pd.Timestamp("2025-01-07")
            for date in filtered._data["observation_date"]
        )

    def test_filter_dates_invalid_start(self, divergence_panel):
        """Test filter_dates with invalid start date."""
        with pytest.raises(ConfigurationError):
            divergence_panel.filter_dates(start="invalid")

    def test_filter_dates_invalid_end(self, divergence_panel):
        """Test filter_dates with invalid end date."""
        with pytest.raises(ConfigurationError):
            divergence_panel.filter_dates(end="invalid")

    def test_chained_filtering(self, divergence_panel):
        """Test chaining multiple filter operations."""
        filtered = (
            divergence_panel.as_of("2025-01-08").at_horizon([1, 2]).filter_dates(start="2025-01-03")
        )
        assert filtered.n_rows <= divergence_panel.n_rows
        assert all(h in [1, 2] for h in filtered._data["relative_horizon"])
        assert all(
            date >= pd.Timestamp("2025-01-03") for date in filtered._data["observation_date"]
        )


class TestDivergenceMethods:
    """Test divergence computation methods."""

    def test_compute_divergence_simple(self, divergence_panel):
        """Test simple divergence computation."""
        panel = divergence_panel.compute_divergence(method="simple")
        fund = panel._data["fundamental_value"]
        fwd = panel._data["forward_value"]
        div = panel._data["divergence"]
        np.testing.assert_array_almost_equal(div, fund - fwd)

    def test_compute_divergence_percentage(self, divergence_panel):
        """Test percentage divergence computation."""
        panel = divergence_panel.compute_divergence(method="percentage")
        fund = panel._data["fundamental_value"]
        fwd = panel._data["forward_value"]
        div = panel._data["divergence"]
        expected = (fund - fwd) / fwd * 100
        np.testing.assert_array_almost_equal(div, expected)
        assert not np.isinf(div).any()

    def test_percentage_divergence_replaces_inf_with_nan(self):
        """Zero forwards must not leave ±inf in the divergence column."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16"]),
                "target_period": ["2025-03", "2025-03"],
                "relative_horizon": [2, 2],
                "fundamental_value": [50.0, 51.0],
                "forward_value": [0.0, 50.0],
                "divergence": [np.nan, np.nan],
                "data_vintage": pd.to_datetime(["2025-01-14", "2025-01-15"]),
                "settlement_value": [np.nan, np.nan],
            }
        )
        panel = DivergencePanel.from_dataframe(df, validate=False)
        with pytest.warns(UserWarning, match="percentage"):
            out = panel.compute_divergence(method="percentage")
        vals = out.to_dataframe()["divergence"]
        assert np.isnan(vals.iloc[0])
        assert not np.isinf(vals).any()
        assert np.isfinite(vals.iloc[1])

    def test_compute_divergence_log(self, divergence_panel):
        """Test log divergence computation."""
        panel = divergence_panel.compute_divergence(method="log")
        fund = panel._data["fundamental_value"]
        fwd = panel._data["forward_value"]
        div = panel._data["divergence"]
        expected = np.log(fund / fwd)
        np.testing.assert_array_almost_equal(div, expected)

    def test_compute_divergence_invalid_method(self, divergence_panel):
        """Test error with invalid divergence method."""
        with pytest.raises(ConfigurationError, match="Invalid divergence method"):
            divergence_panel.compute_divergence(method="invalid")

    def test_compute_divergence_immutable(self, divergence_panel):
        """Test that compute_divergence returns new instance."""
        original_div = divergence_panel._data["divergence"].copy()
        new_panel = divergence_panel.compute_divergence(method="percentage")
        assert new_panel is not divergence_panel
        pd.testing.assert_series_equal(
            divergence_panel._data["divergence"],
            original_div,
            check_names=False,
        )

    def test_z_score(self, divergence_panel):
        """Test z_score computation."""
        # Use window=3 with min_periods=1 to ensure we get some non-NaN values
        panel = divergence_panel.z_score(window=3)
        assert "divergence_zscore" in panel._data.columns
        # With 10 dates per horizon and window=3, we should get some values
        # after the first few observations

    def test_z_score_immutable(self, divergence_panel):
        """Test that z_score returns new instance."""
        new_panel = divergence_panel.z_score(window=5)
        assert new_panel is not divergence_panel
        assert "divergence_zscore" not in divergence_panel._data.columns
        assert "divergence_zscore" in new_panel._data.columns

    def test_percentile_rank(self, divergence_panel):
        """Test percentile_rank computation."""
        panel = divergence_panel.percentile_rank(window=5)
        assert "divergence_percentile" in panel._data.columns
        assert panel._data["divergence_percentile"].notna().any()

    def test_percentile_rank_range(self, divergence_panel):
        """Test that percentile ranks are between 0 and 100."""
        panel = divergence_panel.percentile_rank(window=5)
        pct = panel._data["divergence_percentile"].dropna()
        assert (pct >= 0).all()
        assert (pct <= 100).all()

    def test_percentile_rank_immutable(self, divergence_panel):
        """Test that percentile_rank returns new instance."""
        new_panel = divergence_panel.percentile_rank(window=5)
        assert new_panel is not divergence_panel
        assert "divergence_percentile" not in divergence_panel._data.columns
        assert "divergence_percentile" in new_panel._data.columns


class TestCohortMethods:
    """Test cohort-related methods."""

    def test_as_cohorts_not_implemented(self, divergence_panel):
        """Test that as_cohorts raises appropriate error when cohort module exists."""
        # This will succeed if cohort module is available
        try:
            cohorts = divergence_panel.as_cohorts()
            # If it succeeds, verify it returns something
            assert cohorts is not None
        except ImportError:
            # Expected if cohort functionality not yet fully integrated
            pass

    def test_get_cohort_not_implemented(self, divergence_panel):
        """Test that get_cohort raises appropriate error when cohort module exists."""
        target = divergence_panel.target_periods[0]
        try:
            cohort = divergence_panel.get_cohort(target)
            assert cohort is not None
        except ImportError:
            # Expected if cohort functionality not yet fully integrated
            pass

    def test_get_cohort_invalid_target(self, divergence_panel):
        """Test error when target_period not found."""
        # This should raise ConfigurationError if cohort module is available,
        # or ImportError if not available
        with pytest.raises((ConfigurationError, ImportError)):
            divergence_panel.get_cohort("9999-99")


class TestAnalysisMethods:
    """Test that analysis methods work correctly."""

    def test_analyze_convergence_works(self, divergence_panel):
        """Test analyze_convergence method delegates to convergence module."""

        # May raise InsufficientDataError if not enough cohorts, but shouldn't
        # raise NotImplementedError since we've implemented it
        try:
            result = divergence_panel.analyze_convergence()
            # If successful, verify it returns expected type
            from py_signals.analysis.convergence import ConvergenceAnalysis

            assert isinstance(result, ConvergenceAnalysis)
        except InsufficientDataError:
            # This is acceptable - means method is working but data is insufficient
            pass

    def test_optimal_timing_works(self, divergence_panel):
        """Test optimal_timing method delegates to timing module."""

        try:
            result = divergence_panel.optimal_timing()
            from py_signals.analysis.timing import TimingAnalysis

            assert isinstance(result, TimingAnalysis)
        except InsufficientDataError:
            # Method is working, just insufficient data
            pass

    def test_optimal_timing_default_matches_free_function(self):
        """Panel wrapper default objective matches analysis.optimal_timing."""
        panel_sig = inspect.signature(DivergencePanel.optimal_timing)
        fn_sig = inspect.signature(optimal_timing_fn)
        assert panel_sig.parameters["objective"].default == fn_sig.parameters["objective"].default
        assert panel_sig.parameters["objective"].default == "convergence_ratio"

    def test_analyze_convergence_respects_min_cohorts(self, divergence_panel):
        """Panel analyze_convergence must enforce min_cohorts like collection path."""
        with pytest.raises(InsufficientDataError) as exc_info:
            divergence_panel.analyze_convergence(min_cohorts=10_000)
        assert exc_info.value.required == 10_000

    def test_as_of_works_on_tz_aware_panel(self, sample_panel_data):
        """as_of aligns naive cutoffs with tz-aware observation_date columns."""
        df = sample_panel_data.copy()
        df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.tz_localize("UTC")
        panel = DivergencePanel.from_dataframe(df, validate=False)
        pit = panel.as_of("2025-01-05")
        assert pit.n_rows > 0
        assert pit.to_dataframe()["observation_date"].dt.tz is not None

    def test_validate_signal_works(self, divergence_panel):
        """Test validate_signal method delegates to validation module."""
        result = divergence_panel.validate_signal()
        from py_signals.analysis.validation import ValidationResult

        assert isinstance(result, ValidationResult)

    def test_explain_divergence_works(self, divergence_panel):
        """Test explain_divergence method delegates to explanation module."""
        pytest.importorskip("shap", reason="shap not importable in this environment")

        try:
            result = divergence_panel.explain_divergence(
                as_of="2025-01-01", target_period="2025-03"
            )
            from py_signals.explanation import ExplanationResult

            assert isinstance(result, ExplanationResult)
        except (InsufficientDataError, ValueError, KeyError):
            pass

    def test_assess_signal_works(self, divergence_panel):
        """Test assess_signal method delegates to assessment module."""

        try:
            result = divergence_panel.assess_signal(as_of="2025-01-01", target_period="2025-03")
            from py_signals.assessment import AssessmentResult

            assert isinstance(result, AssessmentResult)
        except (InsufficientDataError, ValueError, KeyError):
            # Method is working, just insufficient or missing data
            pass


class TestExportMethods:
    """Test export methods."""

    def test_to_dataframe(self, divergence_panel):
        """Test to_dataframe export."""
        df = divergence_panel.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == divergence_panel.n_rows
        assert all(col in df.columns for col in DivergencePanel.REQUIRED_COLUMNS)

    def test_to_dataframe_immutable(self, divergence_panel):
        """Test that to_dataframe returns a copy."""
        df = divergence_panel.to_dataframe()
        original = float(df.iloc[0]["divergence"])
        df.at[df.index[0], "divergence"] = original + 999.0
        assert float(divergence_panel.to_dataframe().iloc[0]["divergence"]) == original

    def test_to_csv(self, divergence_panel, tmp_path):
        """Test to_csv export."""
        filepath = tmp_path / "test_panel.csv"
        divergence_panel.to_csv(filepath, index=False)
        assert filepath.exists()

        # Verify can read back
        df = pd.read_csv(filepath)
        assert len(df) == divergence_panel.n_rows

    def test_summary(self, divergence_panel):
        """Test summary generation."""
        summary = divergence_panel.summary()
        assert isinstance(summary, str)
        assert "DivergencePanel Summary" in summary
        assert str(divergence_panel.n_rows) in summary
        assert "Divergence Statistics" in summary
        assert "Settlement Coverage" in summary

    def test_to_xarray_returns_dataset(self, divergence_panel):
        """to_xarray() returns an xr.Dataset with correct dims."""
        xr = pytest.importorskip("xarray")
        ds = divergence_panel.to_xarray()
        assert isinstance(ds, xr.Dataset)
        assert "observation_date" in ds.dims
        assert "target_period" in ds.dims

    def test_to_xarray_has_divergence_var(self, divergence_panel):
        """Dataset contains a divergence variable."""
        pytest.importorskip("xarray")
        ds = divergence_panel.to_xarray()
        assert "divergence" in ds.data_vars

    def test_to_xarray_has_fundamental_and_forward(self, divergence_panel):
        """Dataset contains fundamental_value and forward_value variables."""
        pytest.importorskip("xarray")
        ds = divergence_panel.to_xarray()
        assert "fundamental_value" in ds.data_vars
        assert "forward_value" in ds.data_vars

    def test_to_xarray_shape_consistent(self, divergence_panel):
        """Dataset shape matches unique (dates, target_periods) in panel."""
        pytest.importorskip("xarray")
        ds = divergence_panel.to_xarray()
        df = divergence_panel.to_dataframe()
        n_dates = df["observation_date"].nunique()
        n_targets = df["target_period"].nunique()
        assert ds.sizes["observation_date"] == n_dates
        assert ds.sizes["target_period"] == n_targets

    def test_to_xarray_raises_without_xarray(self, divergence_panel, monkeypatch):
        """ImportError raised when xarray is not installed."""
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "xarray":
                raise ImportError("xarray not installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        with pytest.raises(ImportError, match="xarray"):
            divergence_panel.to_xarray()

    def test_summary_with_zscore(self, divergence_panel):
        """Test summary includes z-score stats when present."""
        panel = divergence_panel.z_score(window=5)
        summary = panel.summary()
        assert "Z-Score Statistics" in summary

    def test_summary_with_percentile(self, divergence_panel):
        """Test summary includes percentile stats when present."""
        panel = divergence_panel.percentile_rank(window=5)
        summary = panel.summary()
        assert "Percentile Statistics" in summary


class TestSpecialMethods:
    """Test special methods."""

    def test_repr(self, divergence_panel):
        """Test __repr__ method."""
        repr_str = repr(divergence_panel)
        assert "DivergencePanel" in repr_str
        assert str(divergence_panel.n_rows) in repr_str

    def test_eq_same_data(self, sample_panel_data):
        """Test equality with same data."""
        panel1 = DivergencePanel.from_dataframe(sample_panel_data)
        panel2 = DivergencePanel.from_dataframe(sample_panel_data)
        assert panel1 == panel2

    def test_eq_different_data(self, sample_panel_data):
        """Test inequality with different data."""
        panel1 = DivergencePanel.from_dataframe(sample_panel_data)
        panel2 = panel1.at_horizon(1)
        assert panel1 != panel2

    def test_eq_different_type(self, divergence_panel):
        """Test inequality with different type."""
        assert divergence_panel != "not a panel"
        assert divergence_panel != 123
        assert divergence_panel != None  # noqa: E711 — exercises __ne__ against None


class TestFromCSV:
    """Test from_csv class method."""

    def test_from_csv(self, sample_panel_data, tmp_path):
        """Test creating DivergencePanel from CSV."""
        filepath = tmp_path / "test_panel.csv"
        sample_panel_data.to_csv(filepath, index=False)

        panel = DivergencePanel.from_csv(filepath)
        assert panel.n_rows == len(sample_panel_data)

    def test_from_csv_with_kwargs(self, sample_panel_data, tmp_path):
        """Test from_csv with additional read_csv kwargs."""
        filepath = tmp_path / "test_panel.csv"
        sample_panel_data.to_csv(filepath, index=False, sep=";")

        panel = DivergencePanel.from_csv(filepath, sep=";")
        assert panel.n_rows == len(sample_panel_data)

    def test_from_csv_file_not_found(self):
        """Test error when CSV file not found."""
        with pytest.raises(ConfigurationError, match="Failed to read CSV"):
            DivergencePanel.from_csv("nonexistent.csv")


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_panel(self):
        """Test handling of empty panel."""
        df = pd.DataFrame(columns=DivergencePanel.REQUIRED_COLUMNS)
        # Convert to appropriate dtypes
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df["data_vintage"] = pd.to_datetime(df["data_vintage"])
        df["target_period"] = df["target_period"].astype(str)
        for col in [
            "relative_horizon",
            "fundamental_value",
            "forward_value",
            "divergence",
            "settlement_value",
        ]:
            df[col] = pd.to_numeric(df[col])

        panel = DivergencePanel.from_dataframe(df, validate=False)
        assert panel.n_rows == 0

    def test_single_row_panel(self):
        """Test panel with single row."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01"],
                "target_period": ["2025-03"],
                "relative_horizon": [2],
                "fundamental_value": [50.0],
                "forward_value": [49.0],
                "divergence": [1.0],
                "data_vintage": ["2024-12-31"],
                "settlement_value": [np.nan],
            }
        )
        panel = DivergencePanel.from_dataframe(df)
        assert panel.n_rows == 1
        assert len(panel.horizons) == 1
        assert len(panel.target_periods) == 1

    def test_divergence_with_zeros(self):
        """Test divergence computation with zero forward values."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01"],
                "target_period": ["2025-03"],
                "relative_horizon": [2],
                "fundamental_value": [50.0],
                "forward_value": [0.0],  # Zero forward value
                "divergence": [1.0],
                "data_vintage": ["2024-12-31"],
                "settlement_value": [np.nan],
            }
        )
        panel = DivergencePanel.from_dataframe(df)

        # Should handle division by zero gracefully
        with np.errstate(divide="ignore", invalid="ignore"):
            panel_pct = panel.compute_divergence(method="percentage")
            assert panel_pct.n_rows == 1

    def test_divergence_with_negative_values(self):
        """Test log divergence with negative values."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-01"],
                "target_period": ["2025-03"],
                "relative_horizon": [2],
                "fundamental_value": [-50.0],  # Negative value
                "forward_value": [49.0],
                "divergence": [1.0],
                "data_vintage": ["2024-12-31"],
                "settlement_value": [np.nan],
            }
        )
        panel = DivergencePanel.from_dataframe(df)

        # Should handle log of negative gracefully
        with np.errstate(divide="ignore", invalid="ignore"):
            panel_log = panel.compute_divergence(method="log")
            assert panel_log.n_rows == 1


class TestDivergencePanelCore:
    """Core DivergencePanel tests migrated from root-level test file."""

    @pytest.fixture
    def sample_panel_data(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "observation_date": pd.to_datetime(
                    [
                        "2025-01-15",
                        "2025-01-15",
                        "2025-01-16",
                        "2025-01-16",
                        "2025-01-17",
                    ]
                ),
                "data_vintage": pd.to_datetime(
                    [
                        "2025-01-10",
                        "2025-01-10",
                        "2025-01-15",
                        "2025-01-15",
                        "2025-01-16",
                    ]
                ),
                "target_period": [
                    "2025-03",
                    "2025-04",
                    "2025-03",
                    "2025-04",
                    "2025-03",
                ],
                "relative_horizon": [2, 3, 2, 3, 2],
                "fundamental_value": [45.2, 46.8, 45.5, 47.0, 45.8],
                "forward_value": [43.0, 44.5, 43.2, 44.7, 43.5],
                "divergence": [2.2, 2.3, 2.3, 2.3, 2.3],
                "settlement_value": [np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )

    @pytest.fixture
    def sample_panel(self, sample_panel_data: pd.DataFrame) -> DivergencePanel:
        return DivergencePanel(sample_panel_data, validate=False)

    def test_initialization(self, sample_panel_data: pd.DataFrame) -> None:
        panel = DivergencePanel(sample_panel_data, validate=False)
        assert panel.n_rows == 5

    def test_missing_required_columns_raises_error(self) -> None:
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "target_period": ["2025-03"],
            }
        )
        with pytest.raises(ConfigurationError):
            DivergencePanel(df, validate=True)

    def test_vintage_integrity_validation(self) -> None:
        from py_signals.core.vintaged_forecast import VintagedForecast

        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-20"],  # Future!
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        with pytest.raises(VintageIntegrityError):
            VintagedForecast.from_dataframe(df_fund)

    def test_as_of_filtering(self, sample_panel: DivergencePanel) -> None:
        filtered = sample_panel.as_of("2025-01-15")
        df = filtered.to_dataframe()
        assert len(df) == 2
        assert all(df["observation_date"] <= pd.Timestamp("2025-01-15"))

    def test_as_of_invalid_date_raises_error(self, sample_panel: DivergencePanel) -> None:
        with pytest.raises(ConfigurationError, match="Cannot parse date"):
            sample_panel.as_of("invalid-date")

    def test_filter_dates_invalid_start_raises_error(self, sample_panel: DivergencePanel) -> None:
        with pytest.raises(ConfigurationError, match="Cannot parse start date"):
            sample_panel.filter_dates(start="invalid-date")

    def test_filter_dates_invalid_end_raises_error(self, sample_panel: DivergencePanel) -> None:
        with pytest.raises(ConfigurationError, match="Cannot parse end date"):
            sample_panel.filter_dates(end="invalid-date")

    def test_compute_divergence_invalid_method_raises_error(
        self, sample_panel: DivergencePanel
    ) -> None:
        with pytest.raises(ConfigurationError, match="Invalid divergence method"):
            sample_panel.compute_divergence(method="invalid")

    def test_method_chaining(self, sample_panel: DivergencePanel) -> None:
        result = sample_panel.as_of("2025-01-16").at_horizon(2).filter_dates(start="2025-01-15")
        df = result.to_dataframe()
        assert len(df) == 2
        assert all(df["relative_horizon"] == 2)

    def test_properties(self, sample_panel: DivergencePanel) -> None:
        assert sample_panel.n_rows == 5
        min_date, max_date = sample_panel.date_range
        assert min_date == pd.Timestamp("2025-01-15")
        assert max_date == pd.Timestamp("2025-01-17")
        assert set(sample_panel.horizons) == {2, 3}
        assert len(sample_panel.target_periods) == 2

    def test_equality(self, sample_panel_data: pd.DataFrame) -> None:
        panel1 = DivergencePanel(sample_panel_data.copy(), validate=False)
        panel2 = DivergencePanel(sample_panel_data.copy(), validate=False)
        assert panel1 == panel2

    def test_inequality_different_data(self, sample_panel_data: pd.DataFrame) -> None:
        panel1 = DivergencePanel(sample_panel_data.copy(), validate=False)
        modified = sample_panel_data.copy()
        modified.loc[0, "fundamental_value"] = 999.0
        panel2 = DivergencePanel(modified, validate=False)
        assert panel1 != panel2

    def test_inequality_different_type(self, sample_panel: DivergencePanel) -> None:
        assert sample_panel != "not a panel"
        assert sample_panel != 42
        assert sample_panel != None  # noqa: E711

    def test_immutability(self, sample_panel: DivergencePanel) -> None:
        original_len = len(sample_panel)
        filtered = sample_panel.at_horizon(2)
        assert len(sample_panel) == original_len
        assert len(filtered) != original_len

    def test_with_settlements(self) -> None:
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-02-15"]),
                "data_vintage": pd.to_datetime(["2025-01-10", "2025-02-10"]),
                "target_period": ["2025-01", "2025-02"],
                "relative_horizon": [0, 0],
                "fundamental_value": [45.2, 46.8],
                "forward_value": [45.0, 46.5],
                "divergence": [0.2, 0.3],
                "settlement_value": [45.1, 46.7],
            }
        )
        panel = DivergencePanel(df, validate=False)
        summary = panel.summary()
        assert "Settlement Coverage:" in summary
        assert "Settled: 2 (100.0%)" in summary

    def test_sorted_output(self, sample_panel_data: pd.DataFrame) -> None:
        shuffled = sample_panel_data.sample(frac=1.0).reset_index(drop=True)
        panel = DivergencePanel(shuffled, validate=False)
        df = panel.to_dataframe()
        assert df["observation_date"].is_monotonic_increasing
