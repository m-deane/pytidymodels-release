"""
Tests for signal assessment module.

Covers SignalAssessor, AssessmentResult, enums, and assess_signal() convenience function.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.assessment.signal_assessor import (
    AssessmentResult,
    Confidence,
    HistoricalContext,
    Recommendation,
    SignalAssessor,
    SignalDirection,
    SignalStrength,
    assess_signal,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_panel_df(
    n_dates: int = 200,
    horizons: list[int] | None = None,
    divergence_scale: float = 3.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a synthetic DivergencePanel DataFrame.

    Parameters
    ----------
    n_dates : int
        Number of observation dates (business days).
    horizons : list[int]
        Relative horizons to include.
    divergence_scale : float
        Standard deviation for divergence noise.
    seed : int
        Random seed.
    """
    if horizons is None:
        horizons = [1, 3, 6]
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 5
            fw = fv + np.random.randn() * 2
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def assessment_panel() -> DivergencePanel:
    """Standard panel with 200 dates x 3 horizons for signal assessment."""
    df = make_panel_df(n_dates=200, horizons=[1, 3, 6])
    return DivergencePanel(df)


@pytest.fixture
def large_divergence_panel() -> DivergencePanel:
    """Panel with large divergence values (scale=15) to trigger STRONG signals."""
    np.random.seed(7)
    dates = pd.date_range("2019-01-01", periods=300, freq="B")
    horizons = [3, 6]
    rows = []
    for d in dates:
        for h in horizons:
            target_str = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            fv = 100.0
            # Large positive divergence for all historical rows, spike for target row
            div = 15.0 + np.random.randn() * 0.5
            fw = fv - div
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": div,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.fixture
def minimal_panel() -> DivergencePanel:
    """Panel with very few rows — triggers insufficient data path."""
    rows = []
    for i in range(5):
        d = pd.Timestamp("2024-01-01") + pd.DateOffset(days=i)
        rows.append(
            {
                "observation_date": d,
                "target_period": "2024-06",
                "fundamental_value": 100.0,
                "forward_value": 98.0,
                "divergence": 2.0,
                "relative_horizon": 6,
                "data_vintage": d,
                "settlement_value": np.nan,
            }
        )
    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


class TestEnums:
    """Tests for Confidence, Recommendation, SignalDirection, SignalStrength enums."""

    def test_confidence_values(self):
        assert Confidence.HIGH.value == "high"
        assert Confidence.MODERATE.value == "moderate"
        assert Confidence.LOW.value == "low"
        assert Confidence.INSUFFICIENT_DATA.value == "insufficient_data"

    def test_recommendation_values(self):
        assert Recommendation.STRONG_LONG.value == "strong_long"
        assert Recommendation.LONG.value == "long"
        assert Recommendation.WEAK_LONG.value == "weak_long"
        assert Recommendation.HOLD.value == "hold"
        assert Recommendation.WEAK_SHORT.value == "weak_short"
        assert Recommendation.SHORT.value == "short"
        assert Recommendation.STRONG_SHORT.value == "strong_short"
        assert Recommendation.WAIT.value == "wait"
        assert Recommendation.NO_TRADE.value == "no_trade"

    def test_signal_direction_values(self):
        assert SignalDirection.LONG.value == "long"
        assert SignalDirection.SHORT.value == "short"
        assert SignalDirection.NEUTRAL.value == "neutral"

    def test_signal_strength_values(self):
        assert SignalStrength.STRONG.value == "strong"
        assert SignalStrength.MODERATE.value == "moderate"
        assert SignalStrength.WEAK.value == "weak"
        assert SignalStrength.NONE.value == "none"

    def test_all_confidence_members(self):
        members = {m.value for m in Confidence}
        assert members == {"high", "moderate", "low", "insufficient_data"}

    def test_all_recommendation_members(self):
        members = {m.value for m in Recommendation}
        assert "strong_long" in members
        assert "no_trade" in members


# ---------------------------------------------------------------------------
# HistoricalContext tests
# ---------------------------------------------------------------------------


class TestHistoricalContext:
    """Tests for HistoricalContext dataclass."""

    def test_construction(self):
        ctx = HistoricalContext(
            percentile=75.0,
            z_score=1.8,
            similar_cohorts=20,
            avg_convergence_rate=0.5,
            pct_converged=0.7,
            avg_days_to_convergence=63.0,
        )
        assert ctx.percentile == 75.0
        assert ctx.z_score == 1.8
        assert ctx.similar_cohorts == 20
        assert ctx.avg_convergence_rate == 0.5
        assert ctx.pct_converged == 0.7
        assert ctx.avg_days_to_convergence == 63.0


# ---------------------------------------------------------------------------
# AssessmentResult tests
# ---------------------------------------------------------------------------


class TestAssessmentResult:
    """Tests for AssessmentResult dataclass and its methods."""

    @pytest.fixture
    def sample_result(self) -> AssessmentResult:
        ctx = HistoricalContext(
            percentile=80.0,
            z_score=2.1,
            similar_cohorts=15,
            avg_convergence_rate=0.3,
            pct_converged=0.72,
            avg_days_to_convergence=63.0,
        )
        return AssessmentResult(
            observation_date=pd.Timestamp("2024-03-15"),
            target_period="2024-06",
            horizon=3,
            current_divergence=4.5,
            recommendation=Recommendation.LONG,
            confidence=Confidence.HIGH,
            direction=SignalDirection.LONG,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            convergence_probability=0.72,
            expected_return=0.065,
            risk_reward_ratio=1.8,
            key_factors=["High convergence probability (72%)"],
            warnings=[],
        )

    def test_to_dict_keys(self, sample_result):
        d = sample_result.to_dict()
        assert "observation_date" in d
        assert "recommendation" in d
        assert "confidence" in d
        assert "direction" in d
        assert "strength" in d
        assert "convergence_probability" in d
        assert "expected_return" in d
        assert "risk_reward_ratio" in d
        assert "percentile" in d
        assert "z_score" in d

    def test_to_dict_enum_values_are_strings(self, sample_result):
        d = sample_result.to_dict()
        assert isinstance(d["recommendation"], str)
        assert isinstance(d["confidence"], str)
        assert isinstance(d["direction"], str)
        assert isinstance(d["strength"], str)

    def test_summary_contains_key_sections(self, sample_result):
        s = sample_result.summary()
        assert "SIGNAL ASSESSMENT" in s
        assert "RECOMMENDATION" in s
        assert "ANALYSIS" in s
        assert "2024-06" in s

    def test_summary_shows_key_factors(self, sample_result):
        s = sample_result.summary()
        assert "High convergence probability" in s

    def test_summary_shows_warnings(self):
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=0.5,
            similar_cohorts=2,
            avg_convergence_rate=0.0,
            pct_converged=0.5,
            avg_days_to_convergence=63.0,
        )
        result = AssessmentResult(
            observation_date=pd.Timestamp("2024-01-10"),
            target_period="2024-02",
            horizon=1,
            current_divergence=1.0,
            recommendation=Recommendation.NO_TRADE,
            confidence=Confidence.INSUFFICIENT_DATA,
            direction=SignalDirection.LONG,
            strength=SignalStrength.NONE,
            historical_context=ctx,
            convergence_probability=0.5,
            expected_return=0.01,
            risk_reward_ratio=0.5,
            warnings=["Very close to settlement - limited time for convergence"],
        )
        s = result.summary()
        assert "Warnings" in s
        assert "close to settlement" in s

    def test_key_signals_alias(self, sample_result):
        assert sample_result.key_signals == sample_result.key_factors

    def test_risk_factors_alias(self, sample_result):
        assert sample_result.risk_factors == sample_result.warnings

    def test_empty_key_factors(self, sample_result):
        sample_result.key_factors.clear()
        s = sample_result.summary()
        assert "Key Factors" not in s


# ---------------------------------------------------------------------------
# SignalAssessor constructor tests
# ---------------------------------------------------------------------------


class TestSignalAssessorInit:
    """Tests for SignalAssessor constructor."""

    def test_init_default_params(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._convergence_threshold == 0.5
        assert assessor._strong_threshold == 2.5
        assert assessor._moderate_threshold == 1.5
        assert assessor._min_cohorts == 10

    def test_init_custom_params(self, assessment_panel):
        with pytest.warns(DeprecationWarning, match="relative_threshold"):
            assessor = SignalAssessor(
                assessment_panel,
                convergence_threshold=0.3,
                strong_signal_threshold=3.0,
                moderate_signal_threshold=2.0,
                min_historical_cohorts=5,
            )
        assert assessor._convergence_threshold == 0.3
        assert assessor._relative_threshold == 0.3
        assert assessor._absolute_threshold == 0.5
        assert assessor._strong_threshold == 3.0
        assert assessor._moderate_threshold == 2.0
        assert assessor._min_cohorts == 5

    def test_init_split_thresholds(self, assessment_panel):
        assessor = SignalAssessor(
            assessment_panel,
            relative_threshold=0.4,
            absolute_threshold=1.25,
        )
        assert assessor._relative_threshold == 0.4
        assert assessor._absolute_threshold == 1.25
        assert assessor._convergence_threshold == 0.4

    def test_init_stores_panel_data(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert len(assessor._df) > 0
        assert "divergence" in assessor._df.columns

    def test_init_with_minimal_panel(self, minimal_panel):
        # Should not raise even with insufficient data for convergence analysis
        assessor = SignalAssessor(minimal_panel)
        assert assessor._convergence_analysis is None


# ---------------------------------------------------------------------------
# SignalAssessor.assess() tests
# ---------------------------------------------------------------------------


class TestSignalAssessorAssess:
    """Tests for SignalAssessor.assess() method."""

    def test_assess_returns_assessment_result(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert isinstance(result, AssessmentResult)

    def test_assess_string_date(self, assessment_panel):
        """assess() should accept string dates."""
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        assessor = SignalAssessor(assessment_panel)
        result = assessor.assess(str(row["observation_date"].date()), row["target_period"])
        assert isinstance(result, AssessmentResult)

    def test_assess_result_fields_populated(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assessor.assess(row["observation_date"], row["target_period"])

        assert result.target_period == row["target_period"]
        assert isinstance(result.recommendation, Recommendation)
        assert isinstance(result.confidence, Confidence)
        assert isinstance(result.direction, SignalDirection)
        assert isinstance(result.strength, SignalStrength)
        assert isinstance(result.historical_context, HistoricalContext)
        assert 0.0 <= result.convergence_probability <= 1.0
        assert result.horizon > 0

    def test_assess_missing_observation_raises(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        with pytest.raises(ValueError, match="No observation found"):
            assessor.assess("1990-01-01", "1990-03")

    def test_assess_correct_divergence_value(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        assessor = SignalAssessor(assessment_panel)
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert abs(result.current_divergence - row["divergence"]) < 1e-9

    def test_assess_direction_positive_divergence(self):
        """Positive divergence → LONG direction."""
        rows = []
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        for d in dates:
            target_str = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": 105.0,
                    "forward_value": 100.0,
                    "divergence": 5.0,
                    "relative_horizon": 3,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
        panel = DivergencePanel(pd.DataFrame(rows))
        assessor = SignalAssessor(panel)
        df = panel.to_dataframe()
        row = df.iloc[50]
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert result.direction == SignalDirection.LONG

    def test_assess_direction_negative_divergence(self):
        """Negative divergence → SHORT direction."""
        rows = []
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        for d in dates:
            target_str = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": 95.0,
                    "forward_value": 100.0,
                    "divergence": -5.0,
                    "relative_horizon": 3,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
        panel = DivergencePanel(pd.DataFrame(rows))
        assessor = SignalAssessor(panel)
        df = panel.to_dataframe()
        row = df.iloc[50]
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert result.direction == SignalDirection.SHORT

    def test_assess_horizon_1_returns_no_trade(self, assessment_panel):
        """Horizon <=1 should yield NO_TRADE (unfavorable condition)."""
        df = assessment_panel.to_dataframe()
        h1_rows = df[df["relative_horizon"] == 1]
        if len(h1_rows) == 0:
            pytest.skip("No horizon=1 rows in fixture")
        row = h1_rows.iloc[10]
        assessor = SignalAssessor(assessment_panel)
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert result.recommendation == Recommendation.NO_TRADE

    def test_assess_expected_return_non_negative(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert result.expected_return >= 0.0

    def test_assess_risk_reward_positive(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assessor.assess(row["observation_date"], row["target_period"])
        assert result.risk_reward_ratio >= 0.0


# ---------------------------------------------------------------------------
# SignalAssessor internal method tests
# ---------------------------------------------------------------------------


class TestSignalAssessorInternals:
    """Tests for private classification methods."""

    def test_classify_direction_positive(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_direction(3.0) == SignalDirection.LONG

    def test_classify_direction_negative(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_direction(-3.0) == SignalDirection.SHORT

    def test_classify_direction_zero(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_direction(0.0) == SignalDirection.NEUTRAL

    def test_classify_strength_strong(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_strength(3.0) == SignalStrength.STRONG
        assert assessor._classify_strength(-3.0) == SignalStrength.STRONG

    def test_classify_strength_moderate(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_strength(2.0) == SignalStrength.MODERATE
        assert assessor._classify_strength(-2.0) == SignalStrength.MODERATE

    def test_classify_strength_weak(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_strength(1.2) == SignalStrength.WEAK
        assert assessor._classify_strength(-1.2) == SignalStrength.WEAK

    def test_classify_strength_none(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        assert assessor._classify_strength(0.5) == SignalStrength.NONE
        assert assessor._classify_strength(-0.5) == SignalStrength.NONE

    def test_estimate_convergence_probability_bounded(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=10,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
        )
        for horizon in [1, 3, 6]:
            prob, _, _ = assessor._estimate_convergence_probability(horizon, ctx)
            assert 0.1 <= prob <= 0.95

    def test_estimate_convergence_probability_returns_empirical_base(self, assessment_panel):
        """P0-2: fallback path returns clamped empirical base when insufficient cohorts."""
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=10,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
        )
        # horizon 99 will have no cohort data → fallback to empirical base
        prob, posterior, _ece = assessor._estimate_convergence_probability(99, ctx)
        assert posterior is None
        assert prob == pytest.approx(0.6)

    def test_estimate_convergence_probability_clamped(self, assessment_panel):
        """P0-2: fallback result clamped to [0.1, 0.95]."""
        assessor = SignalAssessor(assessment_panel)
        ctx_zero = HistoricalContext(
            percentile=50.0,
            z_score=0.0,
            similar_cohorts=10,
            avg_convergence_rate=0.0,
            pct_converged=0.0,
            avg_days_to_convergence=63.0,
        )
        ctx_one = HistoricalContext(
            percentile=50.0,
            z_score=0.0,
            similar_cohorts=10,
            avg_convergence_rate=1.0,
            pct_converged=1.0,
            avg_days_to_convergence=63.0,
        )
        prob_zero, _, _ = assessor._estimate_convergence_probability(99, ctx_zero)
        prob_one, _, _ = assessor._estimate_convergence_probability(99, ctx_one)
        assert prob_zero == pytest.approx(0.1)
        assert prob_one == pytest.approx(0.95)

    def test_generate_recommendation_insufficient_data(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=2.0,
            similar_cohorts=2,  # below min_cohorts=10
            avg_convergence_rate=0.0,
            pct_converged=0.5,
            avg_days_to_convergence=63.0,
        )
        rec, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.STRONG,
            historical_context=ctx,
            conv_prob=0.8,
            posterior=None,
            risk_reward=2.0,
            horizon=3,
        )
        assert conf == Confidence.INSUFFICIENT_DATA
        assert rec == Recommendation.NO_TRADE

    def test_generate_recommendation_strong_long(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=95.0,
            z_score=3.0,
            similar_cohorts=50,
            avg_convergence_rate=0.8,
            pct_converged=0.85,
            avg_days_to_convergence=63.0,
        )
        rec, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.STRONG,
            historical_context=ctx,
            conv_prob=0.8,
            posterior=None,
            risk_reward=2.0,
            horizon=3,
        )
        assert rec == Recommendation.STRONG_LONG

    def test_generate_recommendation_strong_short(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=5.0,
            z_score=-3.0,
            similar_cohorts=50,
            avg_convergence_rate=0.8,
            pct_converged=0.85,
            avg_days_to_convergence=63.0,
        )
        rec, conf = assessor._generate_recommendation(
            direction=SignalDirection.SHORT,
            strength=SignalStrength.STRONG,
            historical_context=ctx,
            conv_prob=0.8,
            posterior=None,
            risk_reward=2.0,
            horizon=3,
        )
        assert rec == Recommendation.STRONG_SHORT

    def test_generate_recommendation_moderate_long(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=80.0,
            z_score=2.0,
            similar_cohorts=50,
            avg_convergence_rate=0.5,
            pct_converged=0.65,
            avg_days_to_convergence=63.0,
        )
        rec, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            conv_prob=0.65,
            posterior=None,
            risk_reward=1.2,
            horizon=3,
        )
        assert rec == Recommendation.LONG

    def test_generate_recommendation_weak_long(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=65.0,
            z_score=1.2,
            similar_cohorts=50,
            avg_convergence_rate=0.3,
            pct_converged=0.55,
            avg_days_to_convergence=63.0,
        )
        rec, _ = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.WEAK,
            historical_context=ctx,
            conv_prob=0.55,
            posterior=None,
            risk_reward=1.0,
            horizon=3,
        )
        assert rec == Recommendation.WEAK_LONG

    def test_generate_recommendation_weak_short(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=35.0,
            z_score=-1.2,
            similar_cohorts=50,
            avg_convergence_rate=0.3,
            pct_converged=0.55,
            avg_days_to_convergence=63.0,
        )
        rec, _ = assessor._generate_recommendation(
            direction=SignalDirection.SHORT,
            strength=SignalStrength.WEAK,
            historical_context=ctx,
            conv_prob=0.55,
            posterior=None,
            risk_reward=1.0,
            horizon=3,
        )
        assert rec == Recommendation.WEAK_SHORT

    def test_generate_recommendation_moderate_short(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=20.0,
            z_score=-2.0,
            similar_cohorts=50,
            avg_convergence_rate=0.5,
            pct_converged=0.65,
            avg_days_to_convergence=63.0,
        )
        rec, _ = assessor._generate_recommendation(
            direction=SignalDirection.SHORT,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            conv_prob=0.65,
            posterior=None,
            risk_reward=1.2,
            horizon=3,
        )
        assert rec == Recommendation.SHORT

    def test_generate_recommendation_neutral_direction(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.5,
            similar_cohorts=50,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
        )
        rec, _ = assessor._generate_recommendation(
            direction=SignalDirection.NEUTRAL,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            conv_prob=0.6,
            posterior=None,
            risk_reward=1.0,
            horizon=3,
        )
        assert rec == Recommendation.HOLD

    def test_generate_recommendation_strength_none_no_trade(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=0.3,
            similar_cohorts=50,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
        )
        rec, _ = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.NONE,
            historical_context=ctx,
            conv_prob=0.6,
            posterior=None,
            risk_reward=1.0,
            horizon=3,
        )
        assert rec == Recommendation.NO_TRADE

    def test_historical_context_insufficient_data(self, assessment_panel):
        """_compute_historical_context returns default context when < 10 hist rows."""
        assessor = SignalAssessor(assessment_panel)
        # Use a target_period that has no history before it
        ctx = assessor._compute_historical_context(
            divergence=2.0,
            horizon=6,
            target_period="2020-01",  # earliest possible — no prior history
        )
        assert ctx.percentile == 50.0
        assert ctx.z_score == 0.0
        assert ctx.similar_cohorts == 0

    def test_historical_context_with_enough_data(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        df = assessment_panel.to_dataframe()
        # Pick a late target_period so there is plenty of history
        late_target = df["target_period"].max()
        ctx = assessor._compute_historical_context(
            divergence=0.0,
            horizon=3,
            target_period=late_target,
        )
        # With data, percentile should reflect real calculation (0-100)
        assert 0.0 <= ctx.percentile <= 100.0

    def test_identify_factors_high_percentile(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=95.0,
            z_score=2.0,
            similar_cohorts=20,
            avg_convergence_rate=0.5,
            pct_converged=0.8,
            avg_days_to_convergence=63.0,
        )
        factors, _ = assessor._identify_factors_and_warnings(2.0, ctx, 3, 0.8)
        assert any("top 10%" in f for f in factors)

    def test_identify_factors_low_percentile(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=5.0,
            z_score=-2.0,
            similar_cohorts=20,
            avg_convergence_rate=0.5,
            pct_converged=0.8,
            avg_days_to_convergence=63.0,
        )
        factors, _ = assessor._identify_factors_and_warnings(-2.0, ctx, 3, 0.8)
        assert any("bottom 10%" in f for f in factors)

    def test_identify_warnings_horizon_1(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=5,
            avg_convergence_rate=0.3,
            pct_converged=0.5,
            avg_days_to_convergence=21.0,
        )
        _, warnings = assessor._identify_factors_and_warnings(1.0, ctx, 1, 0.5)
        assert any("settlement" in w.lower() for w in warnings)

    def test_identify_warnings_extreme_z_score(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=99.0,
            z_score=4.0,
            similar_cohorts=20,
            avg_convergence_rate=0.3,
            pct_converged=0.5,
            avg_days_to_convergence=63.0,
        )
        _, warnings = assessor._identify_factors_and_warnings(5.0, ctx, 3, 0.5)
        assert any("z-score" in w.lower() or "extreme" in w.lower() for w in warnings)

    def test_identify_warnings_insufficient_cohorts(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=2,
            avg_convergence_rate=0.3,
            pct_converged=0.5,
            avg_days_to_convergence=63.0,
        )
        _, warnings = assessor._identify_factors_and_warnings(1.0, ctx, 3, 0.5)
        assert any("limited" in w.lower() or "similar cohort" in w.lower() for w in warnings)

    def test_compute_risk_reward_non_negative(self, assessment_panel):
        assessor = SignalAssessor(assessment_panel)
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=10,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
        )
        rr = assessor._compute_risk_reward(2.0, 0.05, ctx)
        assert rr >= 0.0

    def test_estimate_expected_return_near_settlement(self, assessment_panel):
        """Capture rate is higher for near-settlement (horizon <=2)."""
        assessor = SignalAssessor(assessment_panel)
        ret_near = assessor._estimate_expected_return(5.0, 1, 0.7)
        ret_far = assessor._estimate_expected_return(5.0, 6, 0.7)
        assert ret_near > ret_far


# ---------------------------------------------------------------------------
# assess_signal() convenience function tests
# ---------------------------------------------------------------------------


class TestAssessSignalFunction:
    """Tests for the assess_signal() convenience function."""

    def test_returns_assessment_result(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assess_signal(
            assessment_panel, row["target_period"], as_of=row["observation_date"]
        )
        assert isinstance(result, AssessmentResult)

    def test_equivalent_to_assessor(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        obs_date = row["observation_date"]
        target = row["target_period"]

        result_fn = assess_signal(assessment_panel, target, as_of=obs_date)
        assessor = SignalAssessor(assessment_panel)
        result_cls = assessor.assess(obs_date, target)

        assert result_fn.recommendation == result_cls.recommendation
        assert result_fn.confidence == result_cls.confidence
        assert abs(result_fn.current_divergence - result_cls.current_divergence) < 1e-9

    def test_missing_observation_raises(self, assessment_panel):
        with pytest.raises(ValueError, match="No observation found"):
            assess_signal(assessment_panel, "1990-03", as_of="1990-01-01")

    def test_string_date_accepted(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assess_signal(
            assessment_panel,
            row["target_period"],
            as_of=str(row["observation_date"].date()),
        )
        assert isinstance(result, AssessmentResult)

    def test_default_as_of_uses_latest_date(self, assessment_panel):
        """P1-8: assess_signal() without as_of should use latest observation date."""
        df = assessment_panel.to_dataframe()
        latest_date = df["observation_date"].max()
        target = df[df["observation_date"] == latest_date]["target_period"].iloc[0]
        result = assess_signal(assessment_panel, target)
        assert result.observation_date == latest_date


# ---------------------------------------------------------------------------
# Confidence path tests
# ---------------------------------------------------------------------------


class TestConfidencePaths:
    """Test that each confidence level is reachable."""

    def test_high_confidence_conditions(self, assessment_panel):
        """HIGH confidence: conv_prob >= 0.7 and risk_reward >= 1.5."""
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=90.0,
            z_score=3.0,
            similar_cohorts=50,
            avg_convergence_rate=0.9,
            pct_converged=0.85,
            avg_days_to_convergence=63.0,
        )
        _, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.STRONG,
            historical_context=ctx,
            conv_prob=0.75,
            posterior=None,
            risk_reward=2.0,
            horizon=3,
        )
        assert conf == Confidence.HIGH

    def test_moderate_confidence_conditions(self, assessment_panel):
        """MODERATE confidence: conv_prob >= 0.5 and risk_reward >= 1.0."""
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=70.0,
            z_score=2.0,
            similar_cohorts=50,
            avg_convergence_rate=0.5,
            pct_converged=0.65,
            avg_days_to_convergence=63.0,
        )
        _, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            conv_prob=0.55,
            posterior=None,
            risk_reward=1.1,
            horizon=3,
        )
        assert conf == Confidence.MODERATE

    def test_low_confidence_conditions(self, assessment_panel):
        """LOW confidence: conv_prob < 0.5 or risk_reward < 1.0."""
        assessor = SignalAssessor(assessment_panel, min_historical_cohorts=1)
        ctx = HistoricalContext(
            percentile=40.0,
            z_score=1.6,
            similar_cohorts=50,
            avg_convergence_rate=0.2,
            pct_converged=0.4,
            avg_days_to_convergence=63.0,
        )
        _, conf = assessor._generate_recommendation(
            direction=SignalDirection.LONG,
            strength=SignalStrength.MODERATE,
            historical_context=ctx,
            conv_prob=0.35,
            posterior=None,
            risk_reward=0.8,
            horizon=3,
        )
        assert conf == Confidence.LOW


# ---------------------------------------------------------------------------
# #7 Regime-conditioned assessment
# ---------------------------------------------------------------------------


def _level_shift_panel(
    n_dates: int = 120,
    shift_at: int = 70,
    low: float = 2.0,
    high: float = 12.0,
    noise: float = 0.3,
    seed: int = 0,
) -> DivergencePanel:
    """Panel whose divergence level shifts partway through (a regime break)."""
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for i, d in enumerate(dates):
        base = low if i < shift_at else high
        for h in [1, 3, 6]:
            target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            div = base + np.random.randn() * noise
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target,
                    "fundamental_value": 100.0,
                    "forward_value": 100.0 - div,
                    "divergence": div,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


class TestRegimeConditionedAssessment:
    """#7: a recent CUSUM structural break must downgrade the assessment."""

    def _latest_target(self, panel: DivergencePanel):
        df = panel.to_dataframe()
        last = df["observation_date"].max()
        tgt = (
            df[df["observation_date"] == last]
            .sort_values("relative_horizon")["target_period"]
            .iloc[-1]
        )
        return last, tgt

    def test_recent_break_downgrades_confidence(self):
        """regime_aware=True yields lower-or-equal confidence vs regime_aware=False
        and flags the break when a recent break exists."""
        panel = _level_shift_panel()
        last, tgt = self._latest_target(panel)

        aware = assess_signal(panel, tgt, as_of=last, regime_aware=True)
        off = assess_signal(panel, tgt, as_of=last, regime_aware=False)

        # A break must have been detected with regime_aware on, but not flagged off.
        assert aware.regime_break_detected is True
        assert off.regime_break_detected is False

        order = {
            Confidence.HIGH: 3,
            Confidence.MODERATE: 2,
            Confidence.LOW: 1,
            Confidence.INSUFFICIENT_DATA: 0,
        }
        # Regime-aware confidence is strictly lower (downgraded one level).
        assert order[aware.confidence] < order[off.confidence]

    def test_break_adds_warning_rationale(self):
        panel = _level_shift_panel()
        last, tgt = self._latest_target(panel)
        aware = assess_signal(panel, tgt, as_of=last, regime_aware=True)
        assert any("structural break" in w.lower() for w in aware.warnings)
        assert "STRUCTURAL BREAK" in aware.summary()

    def test_no_break_no_downgrade(self):
        """Stationary history: no recent break flagged, no downgrade."""
        np.random.seed(11)
        dates = pd.date_range("2020-01-01", periods=120, freq="B")
        rows = []
        for d in dates:
            for h in [1, 3, 6]:
                target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
                div = 5.0 + np.random.randn() * 1.0
                rows.append(
                    {
                        "observation_date": d,
                        "target_period": target,
                        "fundamental_value": 100.0,
                        "forward_value": 100.0 - div,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": d,
                        "settlement_value": np.nan,
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows))
        last, tgt = self._latest_target(panel)
        aware = assess_signal(panel, tgt, as_of=last, regime_aware=True)
        off = assess_signal(panel, tgt, as_of=last, regime_aware=False)
        assert aware.regime_break_detected is False
        assert aware.confidence == off.confidence

    def test_old_break_outside_recency_window_does_not_penalise(self):
        """The recency gate must ignore a break that lies *before* the recent
        window of observation dates on or before the assessed date."""
        panel = _level_shift_panel()
        df = panel.to_dataframe()
        obs_dates = sorted(pd.to_datetime(df["observation_date"].unique()))
        last = obs_dates[-1]

        assessor = SignalAssessor(panel, regime_recency=3)
        # Inject a single break far in the past (date #5), bypassing CUSUM so we
        # test the recency gate in isolation. _break_detection_done short-circuits
        # the real detector.
        assessor._break_detection_done = True
        assessor._break_dates = [obs_dates[5]]
        assert assessor._recent_regime_break(last) is False

        # A break inside the recent window (one of the last 3 dates) DOES trigger.
        assessor._break_dates = [obs_dates[-2]]
        assert assessor._recent_regime_break(last) is True

    def test_regime_recency_zero_disables_window(self):
        """regime_recency<=0 means 'no recent window' -> never penalise. Guards the
        Python ``-0 == 0`` slice trap (``prior_dates[-0:]`` is the WHOLE list, which
        would otherwise make every historical break trigger a downgrade)."""
        panel = _level_shift_panel()
        df = panel.to_dataframe()
        obs_dates = sorted(pd.to_datetime(df["observation_date"].unique()))
        last = obs_dates[-1]

        assessor = SignalAssessor(panel, regime_recency=0)
        assessor._break_detection_done = True
        # A break even on the most recent date must NOT trigger when recency<=0.
        assessor._break_dates = [obs_dates[-1]]
        assert assessor._recent_regime_break(last) is False
        # And an old break certainly must not.
        assessor._break_dates = [obs_dates[5]]
        assert assessor._recent_regime_break(last) is False

    def test_regime_detection_skipped_on_short_panel(self):
        """Too few observation dates for the burn-in window: detection is skipped
        gracefully (no exception, no break flagged)."""
        np.random.seed(5)
        # 12 weekly dates spanning ~3 months -> < window (24) observation dates but
        # enough distinct target periods (horizons 1,2,3) for >= 3 cohorts.
        dates = pd.date_range("2020-01-06", periods=12, freq="W-MON")
        rows = []
        for d in dates:
            for h in [1, 2, 3]:
                target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
                div = 3.0 + np.random.randn() * 0.5
                rows.append(
                    {
                        "observation_date": d,
                        "target_period": target,
                        "fundamental_value": 100.0,
                        "forward_value": 100.0 - div,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": d,
                        "settlement_value": np.nan,
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows))
        df = panel.to_dataframe()
        n_dates = df["observation_date"].nunique()
        assert n_dates < 24  # below burn-in window -> detection must be skipped
        last = df["observation_date"].max()
        tgt = (
            df[df["observation_date"] == last]
            .sort_values("relative_horizon")["target_period"]
            .iloc[-1]
        )
        # window default 24 >> n_dates -> InsufficientDataError caught internally.
        result = assess_signal(panel, tgt, as_of=last, regime_aware=True)
        assert result.regime_break_detected is False


# ---------------------------------------------------------------------------
# #10 Statistical vs economic significance (fixes bug #9)
# ---------------------------------------------------------------------------


class TestSignificanceSeparation:
    """risk_reward / economic significance must be INDEPENDENT of conv_prob, and
    statistical vs economic significance must be distinct dimensions."""

    @pytest.fixture
    def assessor(self, assessment_panel):
        return SignalAssessor(assessment_panel)

    def test_risk_reward_independent_of_conv_prob(self, assessor):
        """Holding divergence + dispersion fixed, varying conv_prob must NOT change
        the risk/reward ratio (it no longer collapses to ~1.6 * conv_prob)."""
        ctx = HistoricalContext(
            percentile=50.0,
            z_score=1.0,
            similar_cohorts=10,
            avg_convergence_rate=0.3,
            pct_converged=0.6,
            avg_days_to_convergence=63.0,
            dispersion=1.0,
        )
        rr_low = assessor._compute_risk_reward(
            4.0, assessor._estimate_expected_return(4.0, 3, 0.3), ctx
        )
        rr_high = assessor._compute_risk_reward(
            4.0, assessor._estimate_expected_return(4.0, 3, 0.9), ctx
        )
        assert rr_low == pytest.approx(rr_high)

    def test_risk_reward_varies_with_dispersion(self, assessor):
        """Same divergence + conv_prob, different dispersion -> different RR.
        Confirms RR now carries independent (economic) information."""
        er = assessor._estimate_expected_return(4.0, 3, 0.7)
        ctx_low = HistoricalContext(50.0, 1.0, 10, 0.3, 0.6, 63.0, dispersion=0.5)
        ctx_high = HistoricalContext(50.0, 1.0, 10, 0.3, 0.6, 63.0, dispersion=5.0)
        rr_low = assessor._compute_risk_reward(4.0, er, ctx_low)
        rr_high = assessor._compute_risk_reward(4.0, er, ctx_high)
        # Larger dispersion (more noise) => smaller risk/reward.
        assert rr_high < rr_low

    def test_risk_reward_not_fixed_multiple_of_conv_prob(self, assessor):
        """Across fixtures with different divergence/dispersion, RR/conv_prob ratio
        is NOT constant (the old bug had RR == ~1.6 * conv_prob always)."""
        fixtures = [
            (2.0, 0.5, 0.6),  # (divergence, dispersion, conv_prob)
            (6.0, 0.5, 0.6),
            (4.0, 3.0, 0.8),
            (8.0, 1.0, 0.4),
        ]
        ratios = []
        for div, disp, cp in fixtures:
            ctx = HistoricalContext(50.0, 1.0, 10, 0.3, cp, 63.0, dispersion=disp)
            er = assessor._estimate_expected_return(div, 3, cp)
            rr = assessor._compute_risk_reward(div, er, ctx)
            ratios.append(rr / cp)
        # If RR were a fixed multiple of conv_prob, all rr/cp ratios would be equal.
        assert max(ratios) - min(ratios) > 1e-6

    def test_statistical_significance_independent_of_magnitude(self, assessor):
        """Statistical significance depends on the EVIDENCE (conv_prob / posterior),
        not on the divergence magnitude."""
        s_low = assessor._statistical_significance(0.55, None)
        s_high = assessor._statistical_significance(0.95, None)
        assert s_high > s_low
        assert 0.0 <= s_low <= 1.0 and 0.0 <= s_high <= 1.0

    def test_economic_significance_independent_of_evidence(self, assessor):
        """Economic significance depends on effect size (divergence vs dispersion),
        not on how certain convergence is."""
        ctx_small = HistoricalContext(
            50.0, 0.0, 10, 0.3, 0.6, 63.0, dispersion=5.0
        )  # small effect (div within noise)
        ctx_large = HistoricalContext(
            50.0, 0.0, 10, 0.3, 0.6, 63.0, dispersion=0.5
        )  # large effect (div >> noise)
        e_small = assessor._economic_significance(1.0, ctx_small)
        e_large = assessor._economic_significance(1.0, ctx_large)
        assert e_large > e_small
        assert 0.0 <= e_small <= 1.0 and 0.0 <= e_large <= 1.0

    def test_both_significances_surfaced_on_result(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assess_signal(
            assessment_panel, row["target_period"], as_of=row["observation_date"]
        )
        assert hasattr(result, "statistical_significance")
        assert hasattr(result, "economic_significance")
        d = result.to_dict()
        assert "statistical_significance" in d
        assert "economic_significance" in d
        s = result.summary()
        assert "Statistical Significance" in s
        assert "Economic Significance" in s


# ---------------------------------------------------------------------------
# #14 Percentile tie handling and near-zero dispersion guard
# ---------------------------------------------------------------------------


class TestPercentileAndStdGuard:
    """#14: midrank percentile for ties; defined z for near-constant history."""

    def _tied_panel(self) -> DivergencePanel:
        """Horizon-3 history alternates exactly 2.0 / 4.0 (heavy ties)."""
        rows = []
        dates = pd.date_range("2020-01-01", periods=80, freq="B")
        for i, d in enumerate(dates):
            for h in [3, 6]:
                t = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
                if h == 3:
                    div = 2.0 if i % 2 == 0 else 4.0
                else:
                    div = 3.0
                rows.append(
                    {
                        "observation_date": d,
                        "target_period": t,
                        "fundamental_value": 100.0,
                        "forward_value": 100.0 - div,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": d,
                        "settlement_value": np.nan,
                    }
                )
        return DivergencePanel(pd.DataFrame(rows))

    def test_percentile_ties_use_midrank(self):
        """A tied LOW value (2.0) must not collapse to ~0th percentile (strict '<');
        midrank places it at the centre of its tie-block (~25th)."""
        panel = self._tied_panel()
        assessor = SignalAssessor(panel)
        late = panel.to_dataframe()["target_period"].max()
        ctx = assessor._compute_historical_context(2.0, 3, late)
        # n_below(==0) + 0.5 * n_equal(~half) over n => ~25%, strictly between 0 and 50.
        assert 15.0 < ctx.percentile < 35.0

    def test_percentile_ties_high_value(self):
        """A tied HIGH value (4.0) lands near the 75th percentile, not the 100th."""
        panel = self._tied_panel()
        assessor = SignalAssessor(panel)
        late = panel.to_dataframe()["target_period"].max()
        ctx = assessor._compute_historical_context(4.0, 3, late)
        assert 65.0 < ctx.percentile < 85.0

    def test_near_constant_history_defined_z(self):
        """Near-constant history must NOT produce an absurd z-score; z is 0.0 and
        dispersion is reported as 0.0."""
        rows = []
        dates = pd.date_range("2020-01-01", periods=80, freq="B")
        for d in dates:
            for h in [3, 6]:
                t = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
                rows.append(
                    {
                        "observation_date": d,
                        "target_period": t,
                        "fundamental_value": 100.0,
                        "forward_value": 95.0,
                        "divergence": 5.0,  # constant
                        "relative_horizon": h,
                        "data_vintage": d,
                        "settlement_value": np.nan,
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows))
        assessor = SignalAssessor(panel)
        late = panel.to_dataframe()["target_period"].max()
        # Even a tiny deviation off the constant must not explode the z-score.
        ctx = assessor._compute_historical_context(5.001, 3, late)
        assert ctx.z_score == 0.0
        assert ctx.dispersion == 0.0
        assert abs(ctx.z_score) < 1e6  # explicitly: no absurd value


# ---------------------------------------------------------------------------
# #25 Deprecated observation_date kwarg regression
# ---------------------------------------------------------------------------


class TestDeprecatedObservationDateKwarg:
    """#25: the deprecated observation_date kwarg path must still work and warn."""

    def test_observation_date_kwarg_still_works(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        with pytest.warns(DeprecationWarning, match="observation_date"):
            result = assess_signal(
                assessment_panel,
                row["target_period"],
                observation_date=row["observation_date"],
            )
        assert isinstance(result, AssessmentResult)
        assert result.observation_date == row["observation_date"]

    def test_observation_date_kwarg_equivalent_to_as_of(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        with pytest.warns(DeprecationWarning):
            res_dep = assess_signal(
                assessment_panel,
                row["target_period"],
                observation_date=row["observation_date"],
            )
        res_new = assess_signal(
            assessment_panel, row["target_period"], as_of=row["observation_date"]
        )
        assert res_dep.recommendation == res_new.recommendation
        assert res_dep.confidence == res_new.confidence
        assert res_dep.observation_date == res_new.observation_date


class TestSplitConvergenceThresholds:
    """relative vs absolute thresholds must stay on separate engines."""

    def test_assess_signal_records_split_thresholds(self, assessment_panel):
        df = assessment_panel.to_dataframe()
        row = df.iloc[100]
        result = assess_signal(
            assessment_panel,
            row["target_period"],
            as_of=row["observation_date"],
            relative_threshold=0.4,
            absolute_threshold=1.5,
        )
        assert result.relative_threshold == 0.4
        assert result.absolute_threshold == 1.5
        summary = result.summary()
        assert "relative threshold=0.4" in summary
        assert "absolute threshold=1.5" in summary
        assert "90% CI" in summary or "Convergence Probability" in summary

    def test_analyze_convergence_accepts_absolute_threshold(self):
        import inspect

        from py_signals.core.cohort import CohortCollection
        from py_signals.core.divergence_panel import DivergencePanel

        assert (
            "absolute_threshold"
            in inspect.signature(DivergencePanel.analyze_convergence).parameters
        )
        assert (
            "absolute_threshold"
            in inspect.signature(CohortCollection.analyze_convergence).parameters
        )
