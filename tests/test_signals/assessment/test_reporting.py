"""
Tests for SignalReport dataclass and create_signal_report() in
py_signals/assessment/reporting.py.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.assessment.reporting import SignalReport, create_signal_report

# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def aligned_panel(sample_fundamentals_df, sample_forwards_df, sample_settlements_df):
    from py_signals import ForwardCurve, VintagedForecast, align

    fundamentals = VintagedForecast.from_dataframe(
        sample_fundamentals_df,
        observation_date="forecast_date",
        target_period="delivery_month",
        value_col="fair_value",
        data_vintage="data_as_of",
    )
    forwards = ForwardCurve.from_dataframe(
        sample_forwards_df,
        observation_date="price_date",
        target_period="contract_month",
        value_col="price",
    )
    panel = align(fundamentals, forwards)
    return panel.compute_divergence()


@pytest.fixture
def deep_history_panel() -> DivergencePanel:
    """A panel long enough to yield complete cohorts so the embedded
    assess_signal() call in create_signal_report() actually succeeds."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=200, freq="B")
    rows = []
    for d in dates:
        for h in [1, 3, 6]:
            target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 5
            fw = fv + np.random.randn() * 2
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# TestCreateSignalReport
# ---------------------------------------------------------------------------


class TestCreateSignalReport:
    """Tests for create_signal_report()."""

    def test_returns_signal_report(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert isinstance(report, SignalReport)

    def test_overall_verdict_valid(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        valid_verdicts = {
            "STRONG_SIGNAL",
            "MODERATE_SIGNAL",
            "WEAK_SIGNAL",
            "NO_SIGNAL",
        }
        assert report.overall_verdict in valid_verdicts

    def test_summary_returns_string(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        summary = report.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_to_dataframe_single_row(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        df = report.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_to_dataframe_columns(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        df = report.to_dataframe()
        required_cols = {"overall_verdict", "recommendation", "confidence"}
        assert required_cols.issubset(set(df.columns))

    def test_key_findings_is_list(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert isinstance(report.key_findings, list)

    def test_warnings_is_list(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert isinstance(report.warnings, list)

    def test_include_validation_false(self, aligned_panel):
        report = create_signal_report(aligned_panel, include_validation=False)
        assert isinstance(report, SignalReport)
        assert report.validation is None

    def test_include_convergence_false(self, aligned_panel):
        report = create_signal_report(aligned_panel, include_convergence=False)
        assert isinstance(report, SignalReport)
        assert report.convergence is None

    def test_include_timing_false(self, aligned_panel):
        report = create_signal_report(aligned_panel, include_timing=False)
        assert isinstance(report, SignalReport)
        assert report.timing is None

    def test_all_includes_false(self, aligned_panel):
        """Disabling all optional steps should still return a valid SignalReport."""
        report = create_signal_report(
            aligned_panel,
            include_validation=False,
            include_convergence=False,
            include_timing=False,
        )
        assert isinstance(report, SignalReport)
        assert report.validation is None
        assert report.convergence is None
        assert report.timing is None
        assert report.overall_verdict in {
            "STRONG_SIGNAL",
            "MODERATE_SIGNAL",
            "WEAK_SIGNAL",
            "NO_SIGNAL",
        }

    def test_significance_parameter(self, aligned_panel):
        """Different significance levels should still produce a valid report."""
        report_strict = create_signal_report(aligned_panel, significance=0.01)
        report_lenient = create_signal_report(aligned_panel, significance=0.10)
        assert isinstance(report_strict, SignalReport)
        assert isinstance(report_lenient, SignalReport)

    def test_panel_summary_contains_n_observations(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert "n_observations" in report.panel_summary
        assert report.panel_summary["n_observations"] > 0

    def test_panel_summary_contains_n_targets(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert "n_targets" in report.panel_summary
        assert report.panel_summary["n_targets"] > 0

    def test_metadata_contains_timestamp(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        assert "generated_at" in report.metadata

    def test_metadata_contains_significance(self, aligned_panel):
        report = create_signal_report(aligned_panel, significance=0.05)
        assert report.metadata.get("significance") == 0.05

    def test_key_findings_not_empty(self, aligned_panel):
        """create_signal_report always adds at least one panel summary finding."""
        report = create_signal_report(aligned_panel)
        assert len(report.key_findings) >= 1

    def test_assessment_populated_when_cohorts_complete(self, deep_history_panel):
        """Regression: the embedded assess_signal() call must use keyword as_of=,
        not a third positional arg. The historical bug passed
        ``assess_signal(panel, latest_date, target)`` which raised a TypeError that
        was swallowed by the broad except, silently dropping the assessment from
        every report."""
        report = create_signal_report(deep_history_panel)
        assert report.assessment is not None
        assert hasattr(report.assessment, "recommendation")
        # The swallowed-TypeError warning must NOT be present.
        assert not any("assess_signal failed" in w for w in report.warnings), report.warnings
        # Both significance dimensions (#10) must surface on the embedded result.
        assert hasattr(report.assessment, "statistical_significance")
        assert hasattr(report.assessment, "economic_significance")


# ---------------------------------------------------------------------------
# TestSignalReport
# ---------------------------------------------------------------------------


class TestSignalReport:
    """Tests for the SignalReport dataclass methods."""

    def test_repr(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        r = repr(report)
        assert isinstance(r, str)
        assert "SignalReport" in r

    def test_repr_contains_verdict(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        r = repr(report)
        assert report.overall_verdict in r

    def test_summary_contains_verdict(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        summary = report.summary()
        assert report.overall_verdict in summary

    def test_summary_contains_header(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        summary = report.summary()
        assert "SIGNAL ASSESSMENT REPORT" in summary

    def test_to_dataframe_returns_one_row(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        df = report.to_dataframe()
        assert len(df) == 1

    def test_to_dataframe_overall_verdict_matches(self, aligned_panel):
        report = create_signal_report(aligned_panel)
        df = report.to_dataframe()
        assert df["overall_verdict"].iloc[0] == report.overall_verdict

    def test_direct_construction(self):
        """SignalReport can be constructed directly from its fields."""
        report = SignalReport(
            panel_summary={"n_observations": 100, "n_targets": 5},
            assessment=None,
            validation=None,
            convergence=None,
            timing=None,
            overall_verdict="WEAK_SIGNAL",
            key_findings=["Finding 1", "Finding 2"],
            warnings=["Warning 1"],
            metadata={"generated_at": "2026-01-01T00:00:00"},
        )
        assert report.overall_verdict == "WEAK_SIGNAL"
        assert len(report.key_findings) == 2
        assert len(report.warnings) == 1

    def test_direct_construction_summary(self):
        """summary() works when assessment is None."""
        report = SignalReport(
            panel_summary={"n_observations": 50},
            assessment=None,
            validation=None,
            convergence=None,
            timing=None,
            overall_verdict="NO_SIGNAL",
            key_findings=["No predictive power detected"],
            warnings=[],
        )
        summary = report.summary()
        assert "NO_SIGNAL" in summary
        assert isinstance(summary, str)

    def test_direct_construction_to_dataframe(self):
        """to_dataframe() works when assessment and validation are None."""
        report = SignalReport(
            panel_summary={"n_observations": 50, "n_targets": 3},
            assessment=None,
            validation=None,
            convergence=None,
            timing=None,
            overall_verdict="NO_SIGNAL",
            key_findings=[],
            warnings=[],
        )
        df = report.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df["overall_verdict"].iloc[0] == "NO_SIGNAL"
        assert df["recommendation"].iloc[0] is None
