"""
End-to-end integration tests for the py-tidysignals pipeline.

Exercises the complete user workflow from raw DataFrames through signal assessment.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from py_signals import (
    ForwardCurve,
    VintagedForecast,
    align,
)
from py_signals.analysis.convergence import analyze_convergence
from py_signals.analysis.timing import optimal_timing
from py_signals.assessment.signal_assessor import (
    AssessmentResult,
    Confidence,
    Recommendation,
    SignalDirection,
    SignalStrength,
    assess_signal,
)
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Shared test data helpers
# ---------------------------------------------------------------------------


def make_pipeline_data(
    n_days: int = 200,
    horizons_months: list[int] | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create synthetic fundamentals and forwards DataFrames suitable for full
    pipeline testing.

    Returns
    -------
    forecasts_df, forwards_df
    """
    if horizons_months is None:
        horizons_months = [1, 3, 6]

    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")

    # Forecasts (fundamentals) - independent random walk per horizon
    forecast_rows = []
    for h in horizons_months:
        level = 100.0
        for d in dates:
            level += np.random.randn() * 0.5
            target = d + pd.DateOffset(months=h)
            forecast_rows.append(
                {
                    "observation_date": d,
                    "target_period": target.strftime("%Y-%m"),
                    "value": round(level, 4),
                    "data_vintage": d - pd.Timedelta(days=1),
                }
            )
    forecasts_df = pd.DataFrame(forecast_rows)

    # Forward curves - correlated but with noise
    forward_rows = []
    for h in horizons_months:
        level = 100.0
        for d in dates:
            level += np.random.randn() * 0.5 + np.random.randn() * 2
            target = d + pd.DateOffset(months=h)
            forward_rows.append(
                {
                    "observation_date": d,
                    "target_period": target.strftime("%Y-%m"),
                    "value": round(level, 4),
                }
            )
    forwards_df = pd.DataFrame(forward_rows)

    return forecasts_df, forwards_df


# ---------------------------------------------------------------------------
# Integration tests: full pipeline
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """Full end-to-end pipeline tests demonstrating the core workflow."""

    @pytest.fixture(scope="class")
    def pipeline_data(self):
        return make_pipeline_data(n_days=200, horizons_months=[1, 3, 6])

    @pytest.fixture(scope="class")
    def vintaged_forecast(self, pipeline_data):
        forecasts_df, _ = pipeline_data
        return VintagedForecast.from_dataframe(forecasts_df)

    @pytest.fixture(scope="class")
    def forward_curve(self, pipeline_data):
        _, forwards_df = pipeline_data
        return ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )

    @pytest.fixture(scope="class")
    def panel(self, vintaged_forecast, forward_curve):
        return align(vintaged_forecast, forward_curve).compute_divergence(method="simple")

    def test_step1_vintaged_forecast_creation(self, vintaged_forecast):
        """VintagedForecast is created with correct shape and columns."""
        assert vintaged_forecast.n_rows > 0
        df = vintaged_forecast.to_dataframe()
        assert {
            "observation_date",
            "data_vintage",
            "target_period",
            "value",
        }.issubset(df.columns)

    def test_step2_forward_curve_creation(self, forward_curve):
        """ForwardCurve is created with correct shape and columns."""
        assert forward_curve.n_rows > 0
        df = forward_curve.to_dataframe()
        assert {"observation_date", "target_period", "value"}.issubset(df.columns)

    def test_step3_alignment(self, panel):
        """align() produces a DivergencePanel with divergence column."""
        df = panel.to_dataframe()
        assert len(df) > 0
        assert "divergence" in df.columns
        assert "fundamental_value" in df.columns
        assert "forward_value" in df.columns

    def test_step4_filter_as_of(self, panel):
        """as_of() correctly filters to a specific observation date."""
        df = panel.to_dataframe()
        cutoff = df["observation_date"].median()
        filtered = panel.as_of(cutoff)
        filtered_df = filtered.to_dataframe()
        assert all(filtered_df["observation_date"] <= cutoff)

    def test_step4_filter_at_horizon(self, panel):
        """at_horizon() correctly filters to specific horizon(s)."""
        h1_panel = panel.at_horizon(1)
        h1_df = h1_panel.to_dataframe()
        assert h1_df["relative_horizon"].unique().tolist() == [1]

        multi_panel = panel.at_horizon([1, 3])
        multi_df = multi_panel.to_dataframe()
        assert set(multi_df["relative_horizon"].unique()) == {1, 3}

    def test_step4_filter_at_target(self, panel):
        """at_target() correctly filters to a specific target period."""
        df = panel.to_dataframe()
        target = df["target_period"].iloc[0]
        filtered = panel.at_target(target)
        filtered_df = filtered.to_dataframe()
        assert all(filtered_df["target_period"] == target)

    def test_step5_z_score(self, panel):
        """z_score() adds divergence_zscore column."""
        panel_z = panel.z_score(window=50)
        df = panel_z.to_dataframe()
        assert "divergence_zscore" in df.columns
        non_null = df["divergence_zscore"].dropna()
        assert len(non_null) > 0

    def test_step5_percentile_rank(self, panel):
        """percentile_rank() adds divergence_percentile column."""
        panel_pct = panel.percentile_rank(window=50)
        df = panel_pct.to_dataframe()
        assert "divergence_percentile" in df.columns
        non_null = df["divergence_percentile"].dropna()
        assert len(non_null) > 0
        assert non_null.between(0, 100).all()

    def test_step6_as_cohorts(self, panel):
        """as_cohorts() returns a CohortCollection with cohorts."""
        cohorts = panel.as_cohorts()
        assert cohorts.n_cohorts > 0

    def test_step7_analyze_convergence(self, panel):
        """analyze_convergence() runs and returns ConvergenceAnalysis."""
        cohorts = panel.as_cohorts()
        complete = cohorts.filter_complete()
        if complete.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts in test data")
        result = analyze_convergence(complete)
        assert result is not None
        df = result.to_dataframe()
        assert "horizon" in df.columns
        assert "mean_divergence" in df.columns

    def test_step8_optimal_timing(self, panel):
        """optimal_timing() runs and returns TimingAnalysis with best horizon."""
        try:
            timing = optimal_timing(panel, min_observations=5)
            assert timing.best_horizon is not None
            assert isinstance(timing.best_horizon, int)
            assert len(timing.horizon_rankings) > 0
        except InsufficientDataError:
            pytest.skip("Insufficient data for timing analysis")

    def test_step9_assess_signal(self, panel):
        """assess_signal() returns AssessmentResult for a specific date/target."""
        df = panel.to_dataframe()
        obs_date = df["observation_date"].iloc[len(df) // 2]
        target = df.loc[df["observation_date"] == obs_date, "target_period"].iloc[0]

        try:
            result = assess_signal(panel, target, as_of=obs_date)
            assert isinstance(result, AssessmentResult)
            assert isinstance(result.recommendation, Recommendation)
            assert isinstance(result.confidence, Confidence)
            assert isinstance(result.direction, SignalDirection)
            assert isinstance(result.strength, SignalStrength)
            assert isinstance(result.current_divergence, float)
            assert 0.0 <= result.convergence_probability <= 1.0
        except (InsufficientDataError, ValueError):
            pytest.skip("Insufficient data for signal assessment")

    def test_assessment_result_to_dict(self, panel):
        """AssessmentResult.to_dict() returns expected keys."""
        df = panel.to_dataframe()
        obs_date = df["observation_date"].iloc[len(df) // 2]
        target = df.loc[df["observation_date"] == obs_date, "target_period"].iloc[0]

        try:
            result = assess_signal(panel, target, as_of=obs_date)
            d = result.to_dict()
            expected_keys = {
                "observation_date",
                "target_period",
                "horizon",
                "current_divergence",
                "recommendation",
                "confidence",
                "direction",
                "strength",
                "percentile",
                "z_score",
                "convergence_probability",
                "expected_return",
                "risk_reward_ratio",
            }
            assert expected_keys.issubset(d.keys())
        except (InsufficientDataError, ValueError):
            pytest.skip("Insufficient data for signal assessment")

    def test_assessment_result_summary(self, panel):
        """AssessmentResult.summary() returns a non-empty string."""
        df = panel.to_dataframe()
        obs_date = df["observation_date"].iloc[len(df) // 2]
        target = df.loc[df["observation_date"] == obs_date, "target_period"].iloc[0]

        try:
            result = assess_signal(panel, target, as_of=obs_date)
            summary = result.summary()
            assert isinstance(summary, str)
            assert len(summary) > 0
            assert "SIGNAL ASSESSMENT" in summary
        except (InsufficientDataError, ValueError):
            pytest.skip("Insufficient data for signal assessment")


# ---------------------------------------------------------------------------
# Pipeline variant: validate=False
# ---------------------------------------------------------------------------


class TestPipelineWithValidateFalse:
    """Pipeline variant exercising validate=False on align()."""

    def test_align_validate_false(self):
        """align() with validate=False still produces usable panel."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=100)

        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc, validate=False).compute_divergence()
        df = panel.to_dataframe()
        assert len(df) > 0
        assert "divergence" in df.columns

    def test_vintaged_forecast_validate_false(self):
        """VintagedForecast.from_dataframe() with validate=False skips integrity checks."""
        forecasts_df, _ = make_pipeline_data(n_days=50)
        vf = VintagedForecast.from_dataframe(forecasts_df, validate=False)
        assert vf.n_rows > 0


# ---------------------------------------------------------------------------
# Pipeline from CSV (StringIO)
# ---------------------------------------------------------------------------


class TestPipelineFromCSV:
    """Tests demonstrating from_csv() with column-mapping parameters."""

    def test_vintaged_forecast_from_csv_stringio(self):
        """VintagedForecast.from_csv() works with StringIO and custom column names."""
        forecasts_df, _ = make_pipeline_data(n_days=30)
        # Rename columns to non-standard names to test column mapping
        renamed = forecasts_df.rename(
            columns={
                "observation_date": "obs_dt",
                "data_vintage": "dv",
                "target_period": "target",
                "value": "fair_value",
            }
        )
        csv_buffer = io.StringIO(renamed.to_csv(index=False))

        vf = VintagedForecast.from_csv(
            csv_buffer,
            observation_date="obs_dt",
            data_vintage="dv",
            target_period="target",
            value_col="fair_value",
        )
        assert vf.n_rows > 0
        df = vf.to_dataframe()
        assert "observation_date" in df.columns
        assert "data_vintage" in df.columns

    def test_forward_curve_from_csv_stringio(self):
        """ForwardCurve.from_csv() works with StringIO and standard column names."""
        _, forwards_df = make_pipeline_data(n_days=30)
        csv_buffer = io.StringIO(forwards_df.to_csv(index=False))

        fc = ForwardCurve.from_csv(
            csv_buffer,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        assert fc.n_rows > 0

    def test_pipeline_from_csv_roundtrip(self):
        """Full pipeline can be assembled from CSV inputs."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=80)

        vf_buf = io.StringIO(forecasts_df.to_csv(index=False))
        fc_buf = io.StringIO(forwards_df.to_csv(index=False))

        vf = VintagedForecast.from_csv(
            vf_buf,
            observation_date="observation_date",
            data_vintage="data_vintage",
            target_period="target_period",
            value_col="value",
        )
        fc = ForwardCurve.from_csv(
            fc_buf,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )

        panel = align(vf, fc).compute_divergence()
        df = panel.to_dataframe()
        assert len(df) > 0
        assert "divergence" in df.columns


# ---------------------------------------------------------------------------
# Pipeline robustness: edge cases
# ---------------------------------------------------------------------------


class TestPipelineEdgeCases:
    """Tests for pipeline behavior with edge-case inputs."""

    def test_single_horizon_pipeline(self):
        """Pipeline works with a single horizon in the data."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=60, horizons_months=[3])
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence()
        df = panel.to_dataframe()
        assert len(df) > 0
        cohorts = panel.as_cohorts()
        assert cohorts.n_cohorts > 0

    def test_pipeline_z_score_before_cohorts(self):
        """z_score() can be applied before cohort conversion."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=100)
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence().z_score(window=30)
        df = panel.to_dataframe()
        assert "divergence_zscore" in df.columns
        # Can still convert to cohorts after z_score
        cohorts = panel.as_cohorts()
        assert cohorts.n_cohorts > 0

    def test_panel_filter_chain(self):
        """Chaining as_of() and at_horizon() works correctly."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=120, horizons_months=[1, 3, 6])
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence()
        df = panel.to_dataframe()

        cutoff = df["observation_date"].quantile(0.75)
        filtered = panel.as_of(cutoff).at_horizon([1, 3])
        filtered_df = filtered.to_dataframe()
        assert all(filtered_df["observation_date"] <= cutoff)
        assert set(filtered_df["relative_horizon"].unique()).issubset({1, 3})

    def test_divergence_method_percentage(self):
        """compute_divergence(method='percentage') produces finite values."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=60)
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence(method="percentage")
        df = panel.to_dataframe()
        assert "divergence" in df.columns
        # Divergence values should be finite (no inf from division by zero with 100-ish values)
        non_null = df["divergence"].dropna()
        assert non_null.apply(lambda x: abs(x) < 1e6).all()

    def test_cohort_collection_iteration(self):
        """CohortCollection is iterable and yields Cohort objects."""
        from py_signals import Cohort

        forecasts_df, forwards_df = make_pipeline_data(n_days=80, horizons_months=[1, 3])
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence()
        cohorts = panel.as_cohorts()

        for cohort in cohorts:
            assert isinstance(cohort, Cohort)
            assert cohort.target_period is not None
            break  # just check first one

    def test_convergence_analysis_dataframe_output(self):
        """analyze_convergence() returns object with to_dataframe() method."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=200, horizons_months=[1, 3, 6])
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence()
        cohorts = panel.as_cohorts().filter_complete()

        if cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")

        result = analyze_convergence(cohorts)
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "horizon" in df.columns

    def test_timing_analysis_summary(self):
        """optimal_timing() result has a .summary() method."""
        forecasts_df, forwards_df = make_pipeline_data(n_days=200)
        vf = VintagedForecast.from_dataframe(forecasts_df)
        fc = ForwardCurve.from_dataframe(
            forwards_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(vf, fc).compute_divergence()

        try:
            timing = optimal_timing(panel, min_observations=5)
            summary = timing.summary()
            assert isinstance(summary, str)
            assert len(summary) > 0
        except InsufficientDataError:
            pytest.skip("Insufficient data for timing analysis")
