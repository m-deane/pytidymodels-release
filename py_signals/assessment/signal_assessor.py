"""
Signal assessment with actionable recommendations.

Provides comprehensive analysis combining:
- Current divergence state
- Historical context
- Convergence patterns
- Confidence levels
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from py_signals.analysis.bayesian import (
    BetaPosterior,
    HierarchicalPosterior,
    calibration_report,
    collect_convergence_trials,
    hierarchical_convergence_probability,
    posterior_convergence_probability,
)
from py_signals.analysis.convergence import ConvergenceAnalysis
from py_signals.exceptions import InsufficientDataError

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SignalDirection(Enum):
    """Direction of divergence signal."""

    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class SignalStrength(Enum):
    """Strength classification of a signal."""

    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    NONE = "none"


class TradeAction(Enum):
    """Simplified trade action (practitioner shortcut)."""

    TRADE = "trade"
    NO_TRADE = "no_trade"
    WAIT = "wait"


class Recommendation(Enum):
    """Trading recommendation (9-value detailed API).

    For a simplified view use .trade_action (TradeAction) and
    .direction (SignalDirection).
    """

    STRONG_LONG = "strong_long"
    LONG = "long"
    WEAK_LONG = "weak_long"
    HOLD = "hold"
    WEAK_SHORT = "weak_short"
    SHORT = "short"
    STRONG_SHORT = "strong_short"
    WAIT = "wait"  # Conditions not favorable
    NO_TRADE = "no_trade"  # Explicit no-trade signal

    @property
    def trade_action(self) -> TradeAction:
        """Simplified trade action: TRADE, NO_TRADE, or WAIT."""
        if self in (
            Recommendation.STRONG_LONG,
            Recommendation.LONG,
            Recommendation.WEAK_LONG,
            Recommendation.STRONG_SHORT,
            Recommendation.SHORT,
            Recommendation.WEAK_SHORT,
        ):
            return TradeAction.TRADE
        if self == Recommendation.WAIT or self == Recommendation.HOLD:
            return TradeAction.WAIT
        return TradeAction.NO_TRADE

    @property
    def direction(self) -> SignalDirection:
        """Signal direction: LONG, SHORT, or NEUTRAL."""
        if self in (
            Recommendation.STRONG_LONG,
            Recommendation.LONG,
            Recommendation.WEAK_LONG,
        ):
            return SignalDirection.LONG
        if self in (
            Recommendation.STRONG_SHORT,
            Recommendation.SHORT,
            Recommendation.WEAK_SHORT,
        ):
            return SignalDirection.SHORT
        return SignalDirection.NEUTRAL


class Confidence(Enum):
    """Confidence level in assessment."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    INSUFFICIENT_DATA = "insufficient_data"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class HistoricalContext:
    """
    Historical context for current divergence.

    Attributes
    ----------
    percentile : float
        Current divergence percentile vs history (0-100)
    z_score : float
        Current z-score vs history
    similar_cohorts : int
        Number of distinct similar historical cohorts (settlement months)
    avg_convergence_rate : float
        Average convergence rate of similar cohorts
    pct_converged : float
        Percentage of similar cohorts that converged
    avg_days_to_convergence : float
        Average days until convergence
    dispersion : float, default 0.0
        Standard deviation of historical divergence at this horizon (the typical
        "noise" scale). Used to compute economic significance (effect size). 0.0
        when history is near-constant or insufficient.
    similar_observations : int, optional
        Number of similar historical panel rows (several rows can belong to one
        cohort). Data-sufficiency gates use this figure. Defaults to
        ``similar_cohorts`` when omitted.
    """

    percentile: float
    z_score: float
    similar_cohorts: int
    avg_convergence_rate: float
    pct_converged: float
    avg_days_to_convergence: float
    dispersion: float = 0.0
    similar_observations: int | None = None

    def __post_init__(self) -> None:
        # Callers that build a context by hand give only cohorts; the row count
        # then defaults to the same figure so data-sufficiency gates behave as
        # before.
        if self.similar_observations is None:
            self.similar_observations = self.similar_cohorts


@dataclass
class AssessmentResult:
    """
    Complete signal assessment result.

    Attributes
    ----------
    observation_date : pd.Timestamp
        Date of assessment
    target_period : str
        Target period assessed
    horizon : int
        Relative horizon
    current_divergence : float
        Current divergence value
    recommendation : Recommendation
        Trading recommendation
    confidence : Confidence
        Confidence level
    direction : SignalDirection
        Signal direction
    strength : SignalStrength
        Signal strength
    historical_context : HistoricalContext
        Historical comparison
    convergence_probability : float
        Estimated probability of convergence by settlement
    expected_return : float
        Expected return if signal is correct
    risk_reward_ratio : float
        Risk/reward ratio
    key_factors : list[str]
        Key factors driving assessment
    warnings : list[str]
        Risk warnings
    statistical_significance : float
        STATISTICAL significance — strength of the *evidence* that convergence is
        real, on a 0-1 scale. Derived from the convergence posterior (its mean and
        the width / lower bound of its credible interval, which sharpen with more
        historical cohorts). High when many cohorts consistently converged; low
        when the sample is small or the posterior is diffuse. This answers "is the
        convergence real?" and is INDEPENDENT of the trade magnitude. Illustrative
        heuristic — not a p-value.
    economic_significance : float
        ECONOMIC significance — whether the *expected magnitude* of the move is
        meaningful relative to its historical dispersion (a signal-to-noise /
        effect-size ratio: expected convergence size ÷ historical divergence std).
        High when the divergence is large relative to its typical scatter; low when
        the divergence is within ordinary noise even if convergence is statistically
        reliable. This answers "is the move big enough to matter?" and is INDEPENDENT
        of how certain we are. Illustrative heuristic — NOT a position size.
    regime_break_detected : bool
        Whether a recent CUSUM structural break was detected in the divergence
        series. When True, pre-break history is treated as less reliable and the
        confidence is downgraded.
    relative_threshold : float
        Bayesian (relative) convergence fraction used for the posterior.
    absolute_threshold : float
        Absolute settlement band used for historical ``pct_converged``.
    pooling : str
        ``"pooled"`` or ``"hierarchical"`` — which posterior produced
        ``convergence_probability``.
    calibration_ece : float or None
        Expected calibration error of a constant-p forecast equal to the
        posterior mean, or None when ECE could not be computed.
    """

    observation_date: pd.Timestamp
    target_period: str
    horizon: int
    current_divergence: float
    recommendation: Recommendation
    confidence: Confidence
    direction: SignalDirection
    strength: SignalStrength
    historical_context: HistoricalContext
    convergence_probability: float
    expected_return: float
    risk_reward_ratio: float
    key_factors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    convergence_posterior: BetaPosterior | HierarchicalPosterior | None = field(
        default=None, repr=False
    )
    statistical_significance: float = 0.0
    economic_significance: float = 0.0
    regime_break_detected: bool = False
    relative_threshold: float = 0.5
    absolute_threshold: float = 0.5
    pooling: str = "pooled"
    calibration_ece: float | None = None

    @property
    def convergence_credible_interval(self) -> tuple[float, float] | None:
        """90% credible interval for convergence probability, or None if no posterior.

        Matches the coverage used for conservative confidence thresholds.
        """
        if self.convergence_posterior is None:
            return None
        return self.convergence_posterior.credible_interval(0.90)

    @property
    def key_signals(self) -> list[str]:
        """Alias for key_factors (spec compatibility)."""
        return self.key_factors

    @property
    def risk_factors(self) -> list[str]:
        """Alias for warnings (spec compatibility)."""
        return self.warnings

    def __repr__(self) -> str:
        return (
            f"AssessmentResult({self.target_period} M+{self.horizon} "
            f"{self.recommendation.value}/{self.confidence.value} "
            f"conv_prob={self.convergence_probability:.2f})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "observation_date": self.observation_date,
            "target_period": self.target_period,
            "horizon": self.horizon,
            "current_divergence": self.current_divergence,
            "recommendation": self.recommendation.value,
            "confidence": self.confidence.value,
            "direction": self.direction.value,
            "strength": self.strength.value,
            "percentile": self.historical_context.percentile,
            "z_score": self.historical_context.z_score,
            "convergence_probability": self.convergence_probability,
            "expected_return": self.expected_return,
            "risk_reward_ratio": self.risk_reward_ratio,
            "statistical_significance": self.statistical_significance,
            "economic_significance": self.economic_significance,
            "regime_break_detected": self.regime_break_detected,
            "relative_threshold": self.relative_threshold,
            "absolute_threshold": self.absolute_threshold,
            "pooling": self.pooling,
            "calibration_ece": self.calibration_ece,
            "convergence_posterior_mean": (
                self.convergence_posterior.mean if self.convergence_posterior else None
            ),
            "convergence_ci_lower": (
                self.convergence_credible_interval[0]
                if self.convergence_credible_interval is not None
                else None
            ),
            "convergence_ci_upper": (
                self.convergence_credible_interval[1]
                if self.convergence_credible_interval is not None
                else None
            ),
        }

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "=" * 60,
            f"SIGNAL ASSESSMENT: {self.target_period}",
            "=" * 60,
            f"Date: {self.observation_date.date()}",
            f"Horizon: M+{self.horizon}",
            "",
            f"Current Divergence: {self.current_divergence:.2f}",
            f"Historical Percentile: {self.historical_context.percentile:.1f}%",
            f"Z-Score: {self.historical_context.z_score:.2f}",
            "",
            "-" * 60,
            "RECOMMENDATION",
            "-" * 60,
            f"Action: {self.recommendation.value.upper().replace('_', ' ')}",
            f"Direction: {self.direction.value.upper()}",
            f"Strength: {self.strength.value.upper()}",
            f"Confidence: {self.confidence.value.upper()}",
            "",
            "-" * 60,
            "ANALYSIS",
            "-" * 60,
            f"Convergence Probability: {self.convergence_probability:.1%}"
            + (
                f"  [90% CI: {self.convergence_credible_interval[0]:.1%}"
                f"–{self.convergence_credible_interval[1]:.1%}]"
                if self.convergence_credible_interval is not None
                else ""
            )
            + (f"  (relative threshold={self.relative_threshold:g})"),
            f"Expected Return (illustrative): {self.expected_return:.2%}",
            f"Risk/Reward Ratio (illustrative): {self.risk_reward_ratio:.2f}",
            f"Statistical Significance (evidence, 0-1): "
            f"{self.statistical_significance:.2f}",
            f"Economic Significance (effect size, 0-1): "
            f"{self.economic_significance:.2f}",
        ]

        if self.regime_break_detected:
            lines.append(
                "Regime: RECENT STRUCTURAL BREAK detected (history downweighted)"
            )

        lines.append(
            f"Similar Historical Cohorts: {self.historical_context.similar_cohorts}"
        )
        lines.append(
            f"Historical Convergence Rate: {self.historical_context.pct_converged:.1%}"
            f"  (absolute threshold={self.absolute_threshold:g})"
        )

        if self.key_factors:
            lines.append("")
            lines.append("Key Factors:")
            for factor in self.key_factors:
                lines.append(f"  + {factor}")

        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            for warning in self.warnings:
                lines.append(f"  ! {warning}")

        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Assessor
# ---------------------------------------------------------------------------


class SignalAssessor:
    """
    Comprehensive signal assessment combining multiple analyses.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with computed divergence
    relative_threshold : float, default 0.5
        **Relative** fraction in ``(0, 1)`` passed to
        :func:`~py_signals.analysis.bayesian.posterior_convergence_probability`.
        A cohort "converged" in the posterior when
        ``|div_settlement| <= relative_threshold * |div_entry|``.
    absolute_threshold : float, default 0.5
        **Absolute** settlement band in panel units passed to
        :meth:`~py_signals.core.cohort.CohortCollection.analyze_convergence`
        for the historical ``pct_converged`` rate.
    convergence_threshold : float, optional
        Deprecated alias for ``relative_threshold`` only. Emits
        :class:`DeprecationWarning`. Do not assume this is the absolute band.
    strong_signal_threshold : float, default 2.5
        Z-score threshold for strong signal
    moderate_signal_threshold : float, default 1.5
        Z-score threshold for moderate signal
    min_historical_cohorts : int, default 10
        Minimum historical cohorts for valid assessment
    capture_rate : float, optional
        Fraction of the current divergence assumed to be captured on
        convergence, used only for the *illustrative* ``expected_return``. If
        ``None`` (default), a horizon-based heuristic is used (0.9 for M+≤2,
        0.6 for M+≥5, 0.8 otherwise). Supply an empirically-derived value to
        override the heuristic. This is not a position-sizing parameter.
    risk_expansion : float, default 0.5
        Fraction of the current divergence assumed as downside if the divergence
        expands instead of converging, used only for the *illustrative*
        ``risk_reward_ratio``.
    regime_aware : bool, default True
        When True, the assessor runs a CUSUM structural-break test
        (:func:`~py_signals.analysis.convergence.detect_regime_breaks`) on the
        divergence series. If a break is detected within the most recent
        ``regime_recency`` observation dates *at or before* the assessment date,
        pre-break history is treated as less reliable: the assessment caps
        confidence one level lower (HIGH→MODERATE, MODERATE→LOW), flags
        ``regime_break_detected=True``, and adds a rationale warning. Detection is
        skipped silently when there are too few observation dates for the burn-in
        window — assessment behaviour is then identical to ``regime_aware=False``.
    regime_window : int, default 24
        Burn-in window passed to ``detect_regime_breaks`` (number of observation
        dates used to estimate the in-control mean/std).
    regime_threshold : float, default 4.0
        CUSUM decision threshold (in σ₀) passed to ``detect_regime_breaks``.
    regime_metric : str, default ``"mean_divergence"``
        Metric monitored for breaks: ``"mean_divergence"``, ``"compression_rate"``
        or ``"ic"``. ``"mean_divergence"`` is used by default because it is the most
        directly tied to the divergence the assessment is reading.
    regime_recency : int, default 6
        A break only downgrades the assessment if it occurred within this many of
        the most recent observation dates on or before the assessed date. Older,
        already-absorbed breaks do not penalise a fresh assessment.
    pooling : {'pooled', 'hierarchical'}, default ``"pooled"``
        Which posterior to use for ``convergence_probability``. Hierarchical
        is opt-in and never selected automatically.
    """

    def __init__(
        self,
        panel: DivergencePanel,
        convergence_threshold: float | None = None,
        strong_signal_threshold: float = 2.5,
        moderate_signal_threshold: float = 1.5,
        min_historical_cohorts: int = 10,
        reference_price: float | None = None,
        capture_rate: float | None = None,
        risk_expansion: float = 0.5,
        regime_aware: bool = True,
        regime_window: int = 24,
        regime_threshold: float = 4.0,
        regime_metric: str = "mean_divergence",
        regime_recency: int = 6,
        *,
        relative_threshold: float | None = None,
        absolute_threshold: float | None = None,
        pooling: Literal["pooled", "hierarchical"] = "pooled",
    ) -> None:
        if convergence_threshold is not None:
            warnings.warn(
                "SignalAssessor(convergence_threshold=...) is deprecated and "
                "applies only to the Bayesian *relative* rule. Use "
                "relative_threshold= and absolute_threshold= instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if relative_threshold is None:
                relative_threshold = convergence_threshold
        if relative_threshold is None:
            relative_threshold = 0.5
        if absolute_threshold is None:
            absolute_threshold = 0.5
        if pooling not in {"pooled", "hierarchical"}:
            raise ValueError(
                f"pooling must be 'pooled' or 'hierarchical', got {pooling!r}"
            )
        self._pooling = pooling
        self._panel = panel
        self._relative_threshold = relative_threshold
        self._absolute_threshold = absolute_threshold
        # Backward-compatible alias: tests and callers that read this attribute
        # get the relative (Bayesian) threshold.
        self._convergence_threshold = relative_threshold
        self._strong_threshold = strong_signal_threshold
        self._moderate_threshold = moderate_signal_threshold
        self._min_cohorts = min_historical_cohorts
        self._reference_price = reference_price
        # Caller-supplied value; when None the reference price is recomputed
        # point-in-time inside assess() so later rows cannot move it.
        self._user_reference_price = reference_price
        self._capture_rate = capture_rate
        self._risk_expansion = risk_expansion
        self._regime_aware = regime_aware
        self._regime_window = regime_window
        self._regime_threshold = regime_threshold
        self._regime_metric = regime_metric
        self._regime_recency = regime_recency

        # Get data and cohorts
        self._df = panel.to_dataframe()
        self._cohorts = panel.as_cohorts()
        self._complete_cohorts = self._cohorts.filter_complete()

        # Resolve reference price — default to median forward value
        if self._reference_price is None:
            self._reference_price = float(self._df["forward_value"].median())

        # Pre-compute convergence analysis if possible
        self._convergence_analysis: ConvergenceAnalysis | None = None
        if self._complete_cohorts.n_cohorts >= 3:
            try:
                self._convergence_analysis = self._complete_cohorts.analyze_convergence(
                    min_cohorts=3,
                    absolute_threshold=self._absolute_threshold,
                )
            except (InsufficientDataError, ValueError):
                pass

        # Cache of (horizon, pooling, as_of) → posterior computed on demand
        self._posteriors: dict[tuple, BetaPosterior | HierarchicalPosterior | None] = {}

        # Lazily-computed sorted list of CUSUM break dates (None until first use).
        # Sentinel "not yet computed" is distinguished from "computed, no breaks"
        # ([]) so detection runs at most once per assessor.
        self._break_dates: list[pd.Timestamp] | None = None
        self._break_detection_done = False

    def assess(
        self,
        observation_date: pd.Timestamp | str,
        target_period: str,
    ) -> AssessmentResult:
        """
        Assess signal for a specific observation.

        Parameters
        ----------
        observation_date : pd.Timestamp or str
            Date to assess
        target_period : str
            Target period to assess

        Returns
        -------
        AssessmentResult
            Comprehensive assessment with recommendation
        """
        if isinstance(observation_date, str):
            observation_date = pd.Timestamp(observation_date)

        # PIT: ignore rows observed after the assessment date (matches evolution).
        pit_df = self._df[self._df["observation_date"] <= observation_date]

        # Reference price: the caller's value, else the median forward value of
        # rows observable on the assessment date (never the whole panel).
        if self._user_reference_price is not None:
            self._reference_price = float(self._user_reference_price)
        elif len(pit_df) > 0:
            self._reference_price = float(pit_df["forward_value"].median())

        # Get current observation
        mask = (pit_df["observation_date"] == observation_date) & (
            pit_df["target_period"] == target_period
        )
        obs_df = pit_df[mask]

        if len(obs_df) == 0:
            avail = sorted(
                pit_df.loc[
                    pit_df["target_period"] == target_period, "observation_date"
                ].unique()
            )
            avail_str = [str(pd.Timestamp(d).date()) for d in avail[:10]]
            suffix = "..." if len(avail) > 10 else ""
            raise ValueError(
                f"No observation found for date={observation_date}, "
                f"target_period={target_period}. "
                f"Available observation dates for this target: {avail_str}{suffix}"
            )

        obs = obs_df.iloc[0]
        divergence = obs["divergence"]
        horizon = int(obs["relative_horizon"])

        # Compute historical context
        historical_context = self._compute_historical_context(
            divergence, horizon, target_period, observation_date=observation_date
        )

        # Determine direction and strength
        direction = self._classify_direction(divergence)
        strength = self._classify_strength(historical_context.z_score)

        # Compute convergence probability (Bayesian posterior when data allows)
        conv_prob, posterior, ece = self._estimate_convergence_probability(
            horizon, historical_context, as_of=observation_date
        )

        # Compute expected return (illustrative magnitude estimate)
        expected_return = self._estimate_expected_return(divergence, horizon, conv_prob)

        # Separate the two DISTINCT significance dimensions (bug #9 fix):
        #   - statistical: how strong is the EVIDENCE that convergence is real
        #     (from the posterior / sample size), independent of magnitude.
        #   - economic: how MEANINGFUL is the expected move relative to its noise
        #     (effect size), independent of the strength of the evidence.
        statistical_significance = self._statistical_significance(conv_prob, posterior)
        economic_significance = self._economic_significance(
            divergence, historical_context
        )

        # Risk/reward now reflects ECONOMIC magnitude (expected move vs downside
        # dispersion), NOT a fixed multiple of conv_prob.
        risk_reward = self._compute_risk_reward(
            divergence, expected_return, historical_context
        )

        # Detect a recent structural break in the divergence series, if enabled.
        regime_break = self._recent_regime_break(observation_date)

        # Generate recommendation — use posterior CI lower bound when available
        recommendation, confidence = self._generate_recommendation(
            direction=direction,
            strength=strength,
            historical_context=historical_context,
            conv_prob=conv_prob,
            posterior=posterior,
            risk_reward=risk_reward,
            horizon=horizon,
        )

        # Regime-conditioned downgrade: a fresh break makes pre-break history less
        # reliable, so cap confidence one level lower.
        if regime_break and confidence != Confidence.INSUFFICIENT_DATA:
            confidence = self._downgrade_confidence(confidence)

        # Identify key factors and warnings
        key_factors, warnings = self._identify_factors_and_warnings(
            divergence=divergence,
            historical_context=historical_context,
            horizon=horizon,
            conv_prob=conv_prob,
        )

        if regime_break:
            warnings.append(
                "Recent structural break (CUSUM) detected in divergence series — "
                "pre-break history is less reliable; confidence downgraded."
            )

        if self._pooling == "pooled":
            key_factors.append("Pooling: fully pooled Beta (cohorts treated as i.i.d.)")
        else:
            key_factors.append("Pooling: hierarchical (partial pooling)")
        if ece is not None and ece > 0.10:
            warnings.append(
                f"Pooled-constant forecast is poorly calibrated (ECE={ece:.2f})."
            )

        return AssessmentResult(
            observation_date=observation_date,
            target_period=target_period,
            horizon=horizon,
            current_divergence=divergence,
            recommendation=recommendation,
            confidence=confidence,
            direction=direction,
            strength=strength,
            historical_context=historical_context,
            convergence_probability=conv_prob,
            expected_return=expected_return,
            risk_reward_ratio=risk_reward,
            key_factors=key_factors,
            warnings=warnings,
            convergence_posterior=posterior,
            statistical_significance=statistical_significance,
            economic_significance=economic_significance,
            regime_break_detected=regime_break,
            relative_threshold=self._relative_threshold,
            absolute_threshold=self._absolute_threshold,
            pooling=self._pooling,
            calibration_ece=ece,
        )

    def _compute_historical_context(
        self,
        divergence: float,
        horizon: int,
        target_period: str,
        observation_date: pd.Timestamp | None = None,
    ) -> HistoricalContext:
        """Compute historical context for current divergence."""
        # Filter historical data at the same horizon, using the library's
        # format-aware parser for chronological comparison. pd.Period("Jan-25") would
        # silently collapse "Mon-YY" to year 1, so we map each period to a
        # year*12+month key via parse_period (handles "YYYY-MM", "Mon-YY", "YYYYMM").
        from py_signals.utils.horizon import parse_period

        def _period_key(p: object) -> int:
            year, month = parse_period(str(p))
            return year * 12 + month

        try:
            current_key = _period_key(target_period)
            keys = self._df["target_period"].map(_period_key)
            period_mask = keys < current_key
        except ValueError:
            # Fall back to lexicographic compare if any period is unparseable
            period_mask = self._df["target_period"].astype(str) < str(target_period)

        hist_df = self._df[(self._df["relative_horizon"] == horizon) & period_mask]
        if observation_date is not None:
            hist_df = hist_df[hist_df["observation_date"] <= observation_date]

        if len(hist_df) < 10:
            # Not enough data
            return HistoricalContext(
                percentile=50.0,
                z_score=0.0,
                similar_cohorts=0,
                avg_convergence_rate=0.0,
                pct_converged=0.5,
                avg_days_to_convergence=30.0,
                dispersion=0.0,
            )

        # Compute percentile and z-score
        hist_divs = hist_df["divergence"].values
        n_hist = len(hist_divs)

        # Percentile via the MIDRANK convention so ties are counted correctly:
        # value = (# strictly below + 0.5 * # equal) / n. A strict '<' systematically
        # undercounts when the current divergence coincides with historical values
        # (common with discretised / repeated readings); midrank places a tied value
        # at the centre of its tie-block rather than at its bottom.
        n_below = (hist_divs < divergence).sum()
        n_equal = (hist_divs == divergence).sum()
        percentile = (n_below + 0.5 * n_equal) / n_hist * 100

        # Dispersion. ``ddof=0`` matches the historical population-std behaviour.
        std = float(hist_divs.std())
        # Near-zero dispersion guard: the old code added 1e-10 to a ~0 std, which
        # turned tiny divergence differences into absurd (e.g. 1e8) z-scores for
        # near-constant history. Detect that regime explicitly and return a defined
        # z of 0.0 (no meaningful deviation can be measured when history barely
        # moves). A relative tolerance keeps the test scale-invariant.
        scale = max(abs(float(hist_divs.mean())), 1.0)
        if std <= 1e-8 * scale:
            z_score = 0.0
            std = 0.0
        else:
            z_score = (divergence - float(hist_divs.mean())) / std

        # Find similar cohorts (within 1 std of current divergence). When history is
        # near-constant (std == 0) every observation equal to the current value is
        # "similar"; np.abs(...) <= 0 already captures exact matches.
        similar_mask = np.abs(hist_divs - divergence) <= std
        # ``similar_cohorts`` counts distinct settlement months. The row count is
        # kept as ``similar_observations`` because the data-sufficiency gates
        # below have always been evaluated on rows; switching them to cohorts
        # would silently change recommendations and confidence levels.
        similar_count = hist_df.loc[similar_mask, "target_period"].nunique()
        similar_obs = int(similar_mask.sum())

        # Get convergence statistics
        avg_conv_rate = 0.0
        pct_converged = 0.5
        if self._convergence_analysis:
            try:
                horizon_metrics = self._convergence_analysis.get_horizon(horizon)
                if horizon_metrics:
                    avg_conv_rate = abs(horizon_metrics.compression_rate or 0)
                    pct_converged = (horizon_metrics.pct_converged or 50.0) / 100.0
            except (KeyError, AttributeError):
                pass

        # Estimate average days to convergence (rough approximation)
        avg_days = horizon * 21  # ~21 trading days per month

        return HistoricalContext(
            percentile=percentile,
            z_score=z_score,
            similar_cohorts=int(similar_count),
            similar_observations=similar_obs,
            avg_convergence_rate=avg_conv_rate,
            pct_converged=pct_converged,
            avg_days_to_convergence=avg_days,
            dispersion=std,
        )

    def _classify_direction(self, divergence: float) -> SignalDirection:
        """Classify signal direction from divergence."""
        if divergence > 0:
            return SignalDirection.LONG
        elif divergence < 0:
            return SignalDirection.SHORT
        return SignalDirection.NEUTRAL

    def _classify_strength(self, z_score: float) -> SignalStrength:
        """Classify signal strength from z-score."""
        abs_z = abs(z_score)
        if abs_z >= self._strong_threshold:
            return SignalStrength.STRONG
        elif abs_z >= self._moderate_threshold:
            return SignalStrength.MODERATE
        elif abs_z >= 1.0:
            return SignalStrength.WEAK
        return SignalStrength.NONE

    def _estimate_convergence_probability(
        self,
        horizon: int,
        historical_context: HistoricalContext,
        as_of: pd.Timestamp | None = None,
    ) -> tuple[float, BetaPosterior | HierarchicalPosterior | None, float | None]:
        """Estimate convergence probability using a Beta-Binomial posterior.

        Attempts to build a Bayesian posterior from complete historical cohorts
        observed on or before ``as_of``. Falls back to the empirical rate from
        HistoricalContext when insufficient data is available.

        Returns
        -------
        tuple
            ``(convergence_probability, posterior, ece)`` where posterior and
            ECE are None on fallback.
        """
        cache_key = (horizon, self._pooling, as_of)
        if cache_key not in self._posteriors:
            try:
                pit_panel = (
                    self._panel.as_of(as_of) if as_of is not None else self._panel
                )
                if self._pooling == "hierarchical":
                    trials = collect_convergence_trials(
                        pit_panel.as_cohorts().filter_complete(),
                        horizon,
                        self._relative_threshold,
                    )
                    usable = [t for t in trials if t.success is not None]
                    if len(usable) < 5:
                        raise InsufficientDataError(
                            "hierarchical pooling needs at least 5 settlement trials",
                            required=5,
                            actual=len(usable),
                        )
                    succ = [1 if t.success else 0 for t in usable]
                    n_j = [1] * len(usable)
                    labels = [t.target_period for t in usable]
                    self._posteriors[cache_key] = hierarchical_convergence_probability(
                        succ,
                        n_j,
                        cohort_labels=labels,
                        horizon=horizon,
                    )
                else:
                    self._posteriors[cache_key] = posterior_convergence_probability(
                        pit_panel,
                        horizon,
                        relative_threshold=self._relative_threshold,
                        min_observations=5,
                    )
            except InsufficientDataError:
                self._posteriors[cache_key] = None  # type: ignore[assignment]

        posterior = self._posteriors.get(cache_key)
        if posterior is None:
            base_prob = historical_context.pct_converged
            return max(0.1, min(0.95, base_prob)), None, None

        ece: float | None = None
        try:
            pit_panel = self._panel.as_of(as_of) if as_of is not None else self._panel
            trials = collect_convergence_trials(
                pit_panel.as_cohorts().filter_complete(),
                horizon,
                self._relative_threshold,
            )
            usable = [t for t in trials if t.success is not None]
            if len(usable) >= 5:
                outcomes = [1 if t.success else 0 for t in usable]
                predicted = [float(posterior.mean)] * len(outcomes)
                ece = float(
                    calibration_report(
                        predicted, outcomes, n_bins=min(5, len(outcomes))
                    ).expected_calibration_error
                )
        except Exception:
            ece = None

        return float(posterior.mean), posterior, ece

    def _estimate_expected_return(
        self,
        divergence: float,
        horizon: int,
        conv_prob: float,
    ) -> float:
        """Illustrative expected return if the signal is acted on.

        NOTE: this is a transparent heuristic for ranking/communication, **not**
        a calibrated return forecast or a position-sizing recommendation (both
        out of scope). It assumes a fraction (``capture_rate``) of the current
        divergence is captured on convergence, scaled by the convergence
        probability and normalised by the reference price. Pass ``capture_rate``
        to ``SignalAssessor`` to override the horizon heuristic with an
        empirically-derived value.
        """
        abs_div = abs(divergence)

        if self._capture_rate is not None:
            capture_rate = self._capture_rate
        elif horizon <= 2:
            capture_rate = 0.9
        elif horizon >= 5:
            capture_rate = 0.6
        else:
            capture_rate = 0.8

        expected = abs_div * capture_rate * conv_prob
        return expected / self._reference_price

    def _compute_risk_reward(
        self,
        divergence: float,
        expected_return: float,
        historical_context: HistoricalContext,
    ) -> float:
        """Illustrative risk/reward ratio (heuristic, not a sizing rule).

        Bug #9 fix — independence from convergence probability
        ------------------------------------------------------
        The previous formulation set downside = ``risk_expansion × |divergence|``
        and reward = ``expected_return ∝ |divergence| × capture × conv_prob``. The
        ``|divergence|`` term cancelled, collapsing the ratio to a fixed multiple of
        ``conv_prob`` (≈ ``2 × capture × conv_prob``) — it carried no independent
        information and was a trivial monotone transform of one input.

        Here the *reward* is the expected convergence magnitude (a fraction of the
        current divergence captured on convergence, in price units) and the *risk*
        is the **historical dispersion** of the divergence at this horizon — how
        far the gap typically swings against you. Because dispersion is an
        *independent* historical quantity (not proportional to the current
        divergence), the ratio now genuinely measures ECONOMIC effect size and
        varies across fixtures independently of ``conv_prob``. For ranking /
        communication only — not a position size.
        """
        abs_div = abs(divergence)

        # Reward: expected captured convergence in price units (capture fraction of
        # the current gap). Mirrors the capture-rate heuristic in expected_return but
        # is left un-discounted by conv_prob so the ratio is not a conv_prob multiple.
        if self._capture_rate is not None:
            capture = self._capture_rate
        else:
            capture = 0.8
        reward = abs_div * capture

        # Risk: typical adverse swing of the divergence at this horizon, taken as
        # ``risk_expansion`` × historical dispersion. Falls back to
        # ``risk_expansion`` × |divergence| only when dispersion is unavailable
        # (near-constant or insufficient history), preserving the old behaviour in
        # that degenerate case.
        dispersion = historical_context.dispersion
        if dispersion > 0:
            risk = dispersion * self._risk_expansion
        else:
            risk = abs_div * self._risk_expansion

        if risk > 0:
            return reward / risk
        # No measurable downside (constant history and zero divergence): neutral.
        return 1.0

    def _statistical_significance(
        self,
        conv_prob: float,
        posterior: BetaPosterior | None,
    ) -> float:
        """STATISTICAL significance — strength of the convergence *evidence* (0-1).

        Illustrative heuristic (NOT a p-value). Answers "is the convergence real /
        how strong is the evidence?", independent of trade magnitude.

        With a Bayesian posterior, combines two things that both grow with stronger
        evidence: how far the posterior mean sits above the 0.5 coin-flip line, and
        how *tight* the posterior is (narrow 90% credible interval = more data /
        more consistent cohorts). Without a posterior, falls back to the distance of
        the empirical convergence rate from 0.5, attenuated because a point estimate
        with no interval is weaker evidence.
        """
        # Distance of the central estimate above a coin flip, scaled to [0, 1].
        edge = max(0.0, (conv_prob - 0.5) / 0.5)

        if posterior is None:
            # No interval available — discount the point estimate.
            return float(min(1.0, edge * 0.7))

        # Sharpness from the credible-interval width: a 90% CI spanning the whole
        # [0,1] support is no evidence (sharpness 0); a near-degenerate interval is
        # full sharpness (1). credible_interval needs scipy; degrade gracefully.
        try:
            lo, hi = posterior.credible_interval(0.90)
            width = max(0.0, min(1.0, hi - lo))
            sharpness = 1.0 - width
        except ImportError:
            sharpness = 0.5

        # Geometric-style blend: evidence is strong only when BOTH the edge is
        # appreciable AND the posterior is sharp.
        return float(min(1.0, edge * (0.4 + 0.6 * sharpness)))

    def _economic_significance(
        self,
        divergence: float,
        historical_context: HistoricalContext,
    ) -> float:
        """ECONOMIC significance — effect size of the expected move (0-1).

        Illustrative heuristic (NOT a position size). Answers "is the move big
        enough to matter?", independent of how *certain* we are the convergence is
        real. Defined as a signal-to-noise ratio: the magnitude of the current
        divergence relative to its historical dispersion at this horizon, squashed
        into [0, 1]. A divergence of two historical std deviations or more is
        treated as economically large; a divergence within ordinary noise scores
        low even when convergence is statistically reliable.
        """
        abs_div = abs(divergence)
        dispersion = historical_context.dispersion

        if dispersion <= 0:
            # Near-constant history: no meaningful "noise" scale. If there is any
            # divergence at all relative to the reference price, treat it as
            # modestly significant; otherwise zero.
            rel = abs_div / max(abs(self._reference_price), 1e-9)
            return float(min(1.0, rel))

        # Effect size in std units; 2 std maps to ~1.0 (saturating).
        effect = abs_div / dispersion
        return float(min(1.0, effect / 2.0))

    def _downgrade_confidence(self, confidence: Confidence) -> Confidence:
        """Cap confidence one level lower (used on a detected regime break)."""
        order = {
            Confidence.HIGH: Confidence.MODERATE,
            Confidence.MODERATE: Confidence.LOW,
            Confidence.LOW: Confidence.LOW,
        }
        return order.get(confidence, confidence)

    def _compute_break_dates(self) -> list[pd.Timestamp]:
        """Run CUSUM break detection once and cache the sorted break dates.

        Returns an empty list (and is a no-op) when ``regime_aware`` is False or
        when there are too few observation dates for the burn-in window, so the
        assessment degrades gracefully to non-regime-aware behaviour.
        """
        if self._break_detection_done:
            return self._break_dates or []
        self._break_detection_done = True
        self._break_dates = []

        if not self._regime_aware:
            return self._break_dates

        from py_signals.analysis.convergence import detect_regime_breaks

        try:
            breaks = detect_regime_breaks(
                self._panel,
                window=self._regime_window,
                threshold=self._regime_threshold,
                metric=self._regime_metric,
            )
        except (InsufficientDataError, ValueError):
            # Not enough observation dates for the burn-in, or unusable metric —
            # behave exactly as if regime detection were disabled.
            return self._break_dates

        break_rows = breaks[breaks["is_break"]]
        self._break_dates = sorted(
            pd.to_datetime(break_rows["observation_date"]).tolist()
        )
        return self._break_dates

    def _recent_regime_break(self, observation_date: pd.Timestamp) -> bool:
        """Was there a CUSUM break within ``regime_recency`` recent dates ≤ as-of?

        A break only conditions the assessment if it is *recent* relative to the
        assessed date: it must fall within the most recent ``regime_recency``
        observation dates on or before ``observation_date``. Breaks that occurred
        and were absorbed long ago do not penalise a current assessment.
        """
        break_dates = self._compute_break_dates()
        if not break_dates:
            return False

        # Observation dates on or before the as-of date, most recent first.
        all_dates = sorted(
            pd.to_datetime(self._df["observation_date"].unique()).tolist()
        )
        prior_dates = [d for d in all_dates if d <= observation_date]
        if not prior_dates:
            return False
        # recency <= 0 means "no recent window" -> never penalise. Guard explicitly
        # because the Python slice ``prior_dates[-0:]`` is the WHOLE list (the
        # ``-0 == 0`` trap), which would otherwise make every historical break
        # trigger a downgrade — the opposite of the intended meaning.
        if self._regime_recency <= 0:
            return False
        recent_cutoff = prior_dates[-self._regime_recency :][0]

        for bd in break_dates:
            if recent_cutoff <= bd <= observation_date:
                return True
        return False

    def _generate_recommendation(
        self,
        direction: SignalDirection,
        strength: SignalStrength,
        historical_context: HistoricalContext,
        conv_prob: float,
        posterior: BetaPosterior | None,
        risk_reward: float,
        horizon: int,
    ) -> tuple[Recommendation, Confidence]:
        """Generate trading recommendation.

        When a Beta posterior is available, uses the lower bound of the 90%
        credible interval as a conservative probability for the confidence
        threshold check (guards against small-sample optimism).
        """
        # Conservative probability for confidence thresholds
        if posterior is not None:
            try:
                lower_90, _ = posterior.credible_interval(0.90)
                conservative_prob = lower_90
            except ImportError:
                conservative_prob = conv_prob
        else:
            conservative_prob = conv_prob

        # Determine confidence
        if historical_context.similar_observations < self._min_cohorts:
            confidence = Confidence.INSUFFICIENT_DATA
        elif conservative_prob >= 0.7 and risk_reward >= 1.5:
            confidence = Confidence.HIGH
        elif conservative_prob >= 0.5 and risk_reward >= 1.0:
            confidence = Confidence.MODERATE
        else:
            confidence = Confidence.LOW

        # Check for unfavorable conditions
        unfavorable = False
        if horizon <= 1:
            unfavorable = True  # Too close to settlement
        if strength == SignalStrength.NONE:
            unfavorable = True

        if unfavorable or confidence == Confidence.INSUFFICIENT_DATA:
            return Recommendation.NO_TRADE, confidence

        # Generate recommendation based on direction and strength
        if direction == SignalDirection.LONG:
            if strength == SignalStrength.STRONG:
                return Recommendation.STRONG_LONG, confidence
            elif strength == SignalStrength.MODERATE:
                return Recommendation.LONG, confidence
            else:
                return Recommendation.WEAK_LONG, confidence
        elif direction == SignalDirection.SHORT:
            if strength == SignalStrength.STRONG:
                return Recommendation.STRONG_SHORT, confidence
            elif strength == SignalStrength.MODERATE:
                return Recommendation.SHORT, confidence
            else:
                return Recommendation.WEAK_SHORT, confidence
        else:
            return Recommendation.HOLD, confidence

    def _identify_factors_and_warnings(
        self,
        divergence: float,
        historical_context: HistoricalContext,
        horizon: int,
        conv_prob: float,
    ) -> tuple[list[str], list[str]]:
        """Identify key factors and warnings."""
        factors = []
        warnings = []

        # Positive factors
        if historical_context.percentile >= 90:
            factors.append("Divergence in top 10% historically - extreme reading")
        elif historical_context.percentile <= 10:
            factors.append("Divergence in bottom 10% historically - extreme reading")

        if conv_prob >= 0.7:
            factors.append(f"High convergence probability ({conv_prob:.0%})")

        if historical_context.pct_converged >= 0.7:
            factors.append(
                f"Strong historical convergence ({historical_context.pct_converged:.0%})"
            )

        # Warnings
        if historical_context.similar_observations < self._min_cohorts:
            warnings.append(
                f"Limited historical data ({historical_context.similar_observations} similar observations, "
                f"{historical_context.similar_cohorts} cohorts)"
            )

        if horizon <= 1:
            warnings.append("Very close to settlement - limited time for convergence")

        if abs(historical_context.z_score) > 3:
            warnings.append("Extreme z-score - may indicate regime change")

        return factors, warnings


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def _select_group(panel: DivergencePanel, group: str | None) -> DivergencePanel:
    """Reduce ``panel`` to a single group, refusing ambiguous multi-group input.

    A panel without a ``group`` column is one group named ``"all"``. A single-group
    panel is returned unchanged (``group`` may be None or that group's name).
    """
    from py_signals.exceptions import ConfigurationError

    df = panel.to_dataframe()
    if "group" not in df.columns:
        groups = ["all"]
    else:
        groups = sorted(df["group"].dropna().astype(str).unique())

    if group is None:
        if len(groups) > 1:
            raise ConfigurationError(
                f"Panel has {len(groups)} groups {groups}; pass group=<name> to "
                "assess one series. Assessing stacked groups together would mix series."
            )
        return panel

    if str(group) not in groups:
        raise ConfigurationError(f"Unknown group {group!r}; available groups: {groups}")
    if "group" not in df.columns or len(groups) == 1:
        return panel
    return type(panel)(df[df["group"].astype(str) == str(group)].reset_index(drop=True))


def assess_signal(
    panel: DivergencePanel,
    target_period: str,
    *,
    as_of: pd.Timestamp | str | None = None,
    observation_date: pd.Timestamp | str | None = None,
    reference_price: float | None = None,
    regime_aware: bool = True,
    relative_threshold: float | None = None,
    absolute_threshold: float | None = None,
    convergence_threshold: float | None = None,
    pooling: Literal["pooled", "hierarchical"] = "pooled",
    group: str | None = None,
) -> AssessmentResult:
    """
    Assess signal for a specific observation.

    Convenience function that creates an assessor and assesses in one step.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with computed divergence
    target_period : str
        Target period to assess
    as_of : pd.Timestamp or str, optional
        Date to assess. Defaults to the latest observation_date in the panel.
    observation_date : pd.Timestamp or str, optional
        Deprecated alias for ``as_of``.
    reference_price : float, optional
        Reference price for normalising expected return and risk/reward.
        Defaults to the median forward_value in the panel.
    regime_aware : bool, default True
        When True, a recent CUSUM structural break in the divergence series
        downgrades the confidence one level and is flagged on the result
        (``regime_break_detected``) and in the warnings. Detection is skipped
        gracefully on panels too short for the burn-in window. Set to False to
        disable regime conditioning entirely. See :class:`SignalAssessor` for the
        underlying ``regime_*`` parameters.
    relative_threshold : float, optional
        Bayesian relative convergence fraction. Default 0.5.
    absolute_threshold : float, optional
        Absolute historical settlement band. Default 0.5.
    convergence_threshold : float, optional
        Deprecated alias for ``relative_threshold`` only.
    pooling : {'pooled', 'hierarchical'}, default ``"pooled"``
        Posterior used for convergence probability. Hierarchical is opt-in.
    group : str, optional
        Series to assess when the panel is stacked (has a ``group`` column with
        more than one distinct value). The panel is filtered to this group
        before any other step, so the ``as_of`` default, cohorts and assessor
        all see one series. A panel without a ``group`` column is a single
        group named ``"all"``. Required for a multi-group panel.

    Returns
    -------
    AssessmentResult
        Comprehensive assessment with recommendation

    Raises
    ------
    ConfigurationError
        If the panel has more than one group and ``group`` is None, or if
        ``group`` is not one of the panel's groups
    InsufficientDataError
        If the panel has fewer than 3 cohorts

    Examples
    --------
    >>> result = assess_signal(panel, "2024-03")
    >>> print(result.summary())
    >>> result = assess_signal(panel, "2024-03", as_of="2024-01-15")
    >>> result = assess_signal(panel, "2024-03", regime_aware=False)
    """
    import warnings as _warnings

    panel = _select_group(panel, group)

    # Resolve as_of — support deprecated observation_date kwarg
    if observation_date is not None and as_of is None:
        _warnings.warn(
            "The 'observation_date' parameter is deprecated; use 'as_of'.",
            DeprecationWarning,
            stacklevel=2,
        )
        as_of = observation_date

    # Default as_of to the latest observation *for this target_period* (not the
    # panel-wide max, which may have no row for this target and would raise a
    # confusing "no observation found" error).
    if as_of is None:
        _df = panel.to_dataframe()
        _target_df = _df[_df["target_period"] == target_period]
        if len(_target_df) == 0:
            available = sorted(_df["target_period"].unique())
            sample = available[:10]
            suffix = "..." if len(available) > 10 else ""
            raise InsufficientDataError(
                f"No data found for target_period='{target_period}'. "
                f"Available: {sample}{suffix}"
            )
        as_of = _target_df["observation_date"].max()

    cohorts = panel.as_cohorts()
    if len(cohorts) < 3:
        raise InsufficientDataError(
            f"assess_signal() requires at least 3 cohorts, got {len(cohorts)}. "
            "Extend the observation window or add more historical data."
        )
    assessor = SignalAssessor(
        panel,
        reference_price=reference_price,
        regime_aware=regime_aware,
        relative_threshold=relative_threshold,
        absolute_threshold=absolute_threshold,
        convergence_threshold=convergence_threshold,
        pooling=pooling,
    )
    return assessor.assess(as_of, target_period)


def assess_signal_evolution(
    panel: DivergencePanel,
    target_period: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    freq: str = "MS",
) -> pd.DataFrame:
    """
    Track signal assessment evolution over time for a fixed target.

    Generates point-in-time snapshots of ``assess_signal`` at regular
    intervals, showing how the recommendation, confidence, and key
    metrics change as the target period approaches settlement.

    Parameters
    ----------
    panel : DivergencePanel
        The full panel (not filtered by ``as_of``).
    target_period : str
        The delivery month to track (e.g., ``'2023-07'``).
    start_date : str or pd.Timestamp, optional
        Start of the tracking window.  Defaults to the earliest
        ``observation_date`` for *target_period*.
    end_date : str or pd.Timestamp, optional
        End of the tracking window.  Defaults to the latest
        ``observation_date`` for *target_period*.
    freq : str, default ``'MS'``
        Date frequency for snapshots (e.g., ``'MS'`` for month start,
        ``'W'`` for weekly).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ``observation_date``, ``recommendation``,
        ``direction``, ``confidence``, ``current_divergence``,
        ``convergence_probability``, ``strength``.

    Raises
    ------
    InsufficientDataError
        If no valid assessments could be produced across the date range.

    Examples
    --------
    >>> evolution = assess_signal_evolution(panel, "2024-06")
    >>> print(evolution[["observation_date", "recommendation", "confidence"]])
    """
    df = panel.to_dataframe()

    # Determine date bounds from data available for the target_period
    target_df = df[df["target_period"] == target_period]
    if len(target_df) == 0:
        available = sorted(df["target_period"].unique())
        sample = available[:10]
        suffix = "..." if len(available) > 10 else ""
        raise InsufficientDataError(
            f"No data found for target_period='{target_period}'. "
            f"Available: {sample}{suffix}"
        )

    if start_date is not None:
        start_ts = pd.Timestamp(start_date)
    else:
        start_ts = target_df["observation_date"].min()

    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
    else:
        end_ts = target_df["observation_date"].max()

    snapshot_dates = pd.date_range(start=start_ts, end=end_ts, freq=freq)

    records: list[dict] = []
    for snap_date in snapshot_dates:
        try:
            snapshot = panel.as_of(snap_date)
            result = assess_signal(snapshot, target_period, as_of=snap_date)
            records.append(
                {
                    "observation_date": snap_date,
                    "recommendation": result.recommendation.value,
                    "direction": result.direction.value,
                    "confidence": result.confidence.value,
                    "current_divergence": result.current_divergence,
                    "convergence_probability": result.convergence_probability,
                    "strength": result.strength.value,
                }
            )
        except (InsufficientDataError, ValueError, KeyError):
            # Not enough data at this snapshot — skip gracefully
            continue

    if not records:
        raise InsufficientDataError(
            f"No valid assessments could be produced for "
            f"target_period='{target_period}' between {start_ts} and {end_ts}."
        )

    return pd.DataFrame(records)
