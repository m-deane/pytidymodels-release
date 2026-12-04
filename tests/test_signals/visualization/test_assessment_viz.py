"""Tests for assessment visualization: scorecard, evolution, convergence outcomes."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.bayesian import (
    BetaPosterior,
    calibration_report,
)
from py_signals.assessment.signal_assessor import (
    AssessmentResult,
    Confidence,
    HistoricalContext,
    Recommendation,
    SignalDirection,
    SignalStrength,
    assess_signal_evolution,
)
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.visualization.assessment import (
    plot_assessment_scorecard,
    plot_calibration_curve,
    plot_convergence_outcomes,
    plot_signal_evolution,
)

matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_posterior():
    return BetaPosterior(alpha=8.0, beta_param=4.0, n_observations=11, horizon=3)


@pytest.fixture
def sample_calibration_report():
    rng = np.random.default_rng(0)
    probs = np.repeat([0.1, 0.3, 0.5, 0.7, 0.9], 200)
    outcomes = (rng.random(probs.size) < probs).astype(int)
    return calibration_report(probs, outcomes, n_bins=10)


@pytest.fixture
def sample_result():
    ctx = HistoricalContext(
        percentile=82.0,
        z_score=2.1,
        similar_cohorts=25,
        avg_convergence_rate=0.4,
        pct_converged=0.72,
        avg_days_to_convergence=63.0,
    )
    return AssessmentResult(
        observation_date=pd.Timestamp("2024-03-15"),
        target_period="2024-06",
        horizon=3,
        current_divergence=4.2,
        recommendation=Recommendation.LONG,
        confidence=Confidence.HIGH,
        direction=SignalDirection.LONG,
        strength=SignalStrength.MODERATE,
        historical_context=ctx,
        convergence_probability=0.72,
        expected_return=0.035,
        risk_reward_ratio=2.1,
        key_factors=["High historical convergence rate"],
        warnings=[],
        convergence_posterior=BetaPosterior(
            alpha=8.0, beta_param=3.0, n_observations=10, horizon=3
        ),
    )


@pytest.fixture
def sample_evolution_df():
    dates = pd.date_range("2023-10-01", "2024-03-01", freq="MS")
    recs = ["no_trade", "wait", "weak_long", "long", "long", "strong_long"]
    confs = ["insufficient_data", "low", "low", "moderate", "high", "high"]
    probs = [0.45, 0.50, 0.58, 0.65, 0.72, 0.78]
    divs = [1.0, 2.0, 3.0, 3.5, 4.0, 4.2]
    return pd.DataFrame(
        {
            "observation_date": dates[: len(recs)],
            "recommendation": recs,
            "direction": ["neutral"] * 2 + ["long"] * 4,
            "confidence": confs,
            "current_divergence": divs,
            "convergence_probability": probs,
            "strength": ["none"] * 2 + ["weak"] + ["moderate"] * 2 + ["strong"],
        }
    )


@pytest.fixture
def panel_for_assessment():
    """Build a DivergencePanel with enough cohorts for assess_signal."""
    rows = []
    np.random.seed(42)
    for i in range(15):
        tp = f"202{i // 12 + 2}-{(i % 12) + 1:02d}"
        base = pd.Timestamp("2020-01-01") + pd.DateOffset(months=i)
        for h in range(1, 7):
            obs = base + pd.DateOffset(months=6 - h)
            div = 3.0 * (h / 6.0) + np.random.normal(0, 0.1)
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": tp,
                    "fundamental_value": 50.0 + div,
                    "forward_value": 50.0,
                    "divergence": div,
                    "relative_horizon": h,
                    "data_vintage": obs,
                    "settlement_value": 50.0 if h == 1 else float("nan"),
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# plot_convergence_outcomes
# ---------------------------------------------------------------------------


class TestPlotConvergenceOutcomes:
    def test_matplotlib_returns_figure(self, sample_posterior):
        import matplotlib.figure

        fig = plot_convergence_outcomes(sample_posterior, backend="matplotlib")
        assert isinstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_plotly_returns_figure(self, sample_posterior):
        pytest.importorskip("plotly")
        fig = plot_convergence_outcomes(sample_posterior, backend="plotly")
        assert fig is not None

    def test_custom_title(self, sample_posterior):
        import matplotlib.pyplot as plt

        fig = plot_convergence_outcomes(sample_posterior, title="My Title", backend="matplotlib")
        assert "My Title" in fig.texts[0].get_text()
        plt.close("all")

    def test_no_prior_overlay(self, sample_posterior):
        import matplotlib.pyplot as plt

        fig = plot_convergence_outcomes(sample_posterior, show_prior=False, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_custom_credible_interval(self, sample_posterior):
        import matplotlib.pyplot as plt

        fig = plot_convergence_outcomes(
            sample_posterior, credible_interval=0.90, backend="matplotlib"
        )
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# plot_assessment_scorecard
# ---------------------------------------------------------------------------


class TestPlotAssessmentScorecard:
    def test_matplotlib_returns_figure(self, sample_result):
        import matplotlib.figure
        import matplotlib.pyplot as plt

        fig = plot_assessment_scorecard(sample_result, backend="matplotlib")
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close("all")

    def test_plotly_returns_figure(self, sample_result):
        pytest.importorskip("plotly")
        fig = plot_assessment_scorecard(sample_result, backend="plotly")
        assert fig is not None

    def test_custom_title(self, sample_result):
        import matplotlib.pyplot as plt

        fig = plot_assessment_scorecard(sample_result, title="Custom Title", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_result_without_posterior(self):
        """Works when convergence_posterior is None (no CI in display)."""
        import matplotlib.pyplot as plt

        ctx = HistoricalContext(50.0, 1.0, 20, 0.3, 0.6, 63.0)
        result = AssessmentResult(
            observation_date=pd.Timestamp("2024-01-15"),
            target_period="2024-04",
            horizon=3,
            current_divergence=2.0,
            recommendation=Recommendation.LONG,
            confidence=Confidence.MODERATE,
            direction=SignalDirection.LONG,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            convergence_probability=0.6,
            expected_return=0.02,
            risk_reward_ratio=1.5,
            convergence_posterior=None,
        )
        fig = plot_assessment_scorecard(result, backend="matplotlib")
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# plot_signal_evolution
# ---------------------------------------------------------------------------


class TestPlotSignalEvolution:
    def test_matplotlib_returns_figure(self, sample_evolution_df):
        import matplotlib.figure
        import matplotlib.pyplot as plt

        fig = plot_signal_evolution(
            sample_evolution_df, target_period="2024-06", backend="matplotlib"
        )
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close("all")

    def test_plotly_returns_figure(self, sample_evolution_df):
        pytest.importorskip("plotly")
        fig = plot_signal_evolution(sample_evolution_df, target_period="2024-06", backend="plotly")
        assert fig is not None

    def test_no_show_confidence(self, sample_evolution_df):
        import matplotlib.pyplot as plt

        fig = plot_signal_evolution(
            sample_evolution_df, show_confidence=False, backend="matplotlib"
        )
        assert fig is not None
        plt.close("all")

    def test_custom_title(self, sample_evolution_df):
        import matplotlib.pyplot as plt

        fig = plot_signal_evolution(sample_evolution_df, title="My Evolution", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_integration_with_assess_signal_evolution(self, panel_for_assessment):
        """End-to-end: assess_signal_evolution → plot_signal_evolution."""
        import matplotlib.pyplot as plt

        df = panel_for_assessment.to_dataframe()
        target = sorted(df["target_period"].unique())[5]
        evolution = assess_signal_evolution(panel_for_assessment, target)
        fig = plot_signal_evolution(evolution, target_period=target, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_exported_from_visualization_init(self):
        from py_signals.visualization import (
            plot_assessment_scorecard as psa,
        )
        from py_signals.visualization import (
            plot_convergence_outcomes as pco,
        )
        from py_signals.visualization import (
            plot_signal_evolution as pse,
        )

        assert psa is plot_assessment_scorecard
        assert pco is plot_convergence_outcomes
        assert pse is plot_signal_evolution


# ---------------------------------------------------------------------------
# plot_calibration_curve
# ---------------------------------------------------------------------------


class TestPlotCalibrationCurve:
    def test_matplotlib_returns_figure(self, sample_calibration_report):
        import matplotlib.figure
        import matplotlib.pyplot as plt

        fig = plot_calibration_curve(sample_calibration_report, backend="matplotlib")
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close("all")

    def test_plotly_returns_figure(self, sample_calibration_report):
        pytest.importorskip("plotly")
        fig = plot_calibration_curve(sample_calibration_report, backend="plotly")
        assert fig is not None

    def test_matplotlib_no_counts_panel(self, sample_calibration_report):
        import matplotlib.figure
        import matplotlib.pyplot as plt

        fig = plot_calibration_curve(
            sample_calibration_report, show_counts=False, backend="matplotlib"
        )
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close("all")

    def test_plotly_no_counts_panel(self, sample_calibration_report):
        pytest.importorskip("plotly")
        fig = plot_calibration_curve(sample_calibration_report, show_counts=False, backend="plotly")
        assert fig is not None

    def test_custom_title(self, sample_calibration_report):
        import matplotlib.pyplot as plt

        fig = plot_calibration_curve(
            sample_calibration_report, title="My Calibration", backend="matplotlib"
        )
        assert "My Calibration" in fig.texts[0].get_text()
        plt.close("all")

    def test_quantile_report_renders(self):
        import matplotlib.pyplot as plt

        rng = np.random.default_rng(3)
        probs = rng.random(300)
        outcomes = (rng.random(300) < probs).astype(int)
        report = calibration_report(probs, outcomes, n_bins=8, strategy="quantile")
        fig = plot_calibration_curve(report, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_skips_cleanly_if_plotly_absent(self, sample_calibration_report, monkeypatch):
        """If plotly is unavailable, requesting it raises ImportError, not a crash."""
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "plotly" or name.startswith("plotly."):
                raise ImportError("no plotly")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError):
            plot_calibration_curve(sample_calibration_report, backend="plotly")

    def test_importable_from_module(self):
        from py_signals.visualization.assessment import (
            plot_calibration_curve as pcc,
        )

        assert pcc is plot_calibration_curve
