"""
Signal reporting module for comprehensive one-call signal assessment.

Provides create_signal_report() which aggregates all assessment, validation,
convergence, and timing analyses into a single structured report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


@dataclass
class SignalReport:
    """
    Comprehensive signal assessment report.

    Aggregates results from assess_signal(), validate_signal(),
    analyze_convergence(), and optimal_timing() into a single object.

    Attributes
    ----------
    panel_summary : dict
        Basic panel statistics (n_observations, date_range, n_targets, etc.)
    assessment : Any
        Result from assess_signal() — AssessmentResult with Recommendation and
        Confidence. None if assessment could not be run.
    validation : Any
        Result from validate_signal() — ValidationResult with individual test
        results. None if validation was skipped or failed.
    convergence : Any
        Result from analyze_convergence() — ConvergenceAnalysis. None if
        convergence analysis was skipped or failed.
    timing : Any
        Result from optimal_timing() — TimingAnalysis. None if timing analysis
        was skipped or failed.
    overall_verdict : str
        Human-readable summary verdict:
        "STRONG_SIGNAL" | "MODERATE_SIGNAL" | "WEAK_SIGNAL" | "NO_SIGNAL"
    key_findings : list[str]
        Bullet-point key findings from all analyses.
    warnings : list[str]
        Data quality warnings or edge cases detected.
    metadata : dict
        Report generation metadata (timestamp, parameters used).
    """

    panel_summary: dict[str, Any]
    assessment: Any
    validation: Any
    convergence: Any
    timing: Any
    overall_verdict: str
    key_findings: list[str]
    warnings: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """
        Return a formatted text summary of the report.

        Returns
        -------
        str
            Multi-line formatted report summary.
        """
        recommendation_str = (
            self.assessment.recommendation.value
            if self.assessment is not None
            and hasattr(self.assessment, "recommendation")
            else "N/A"
        )
        confidence_str = (
            self.assessment.confidence.value
            if self.assessment is not None and hasattr(self.assessment, "confidence")
            else "N/A"
        )

        lines = [
            "=" * 60,
            "SIGNAL ASSESSMENT REPORT",
            "=" * 60,
            f"Overall Verdict: {self.overall_verdict}",
            f"Recommendation: {recommendation_str}",
            f"Confidence: {confidence_str}",
            "",
            "Panel Summary:",
            *[f"  {k}: {v}" for k, v in self.panel_summary.items()],
            "",
            "Key Findings:",
            *[f"  - {f}" for f in self.key_findings],
        ]
        if self.warnings:
            lines += ["", "Warnings:", *[f"  ! {w}" for w in self.warnings]]
        lines += ["=" * 60]
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export key metrics as a single-row DataFrame for logging/storage.

        Returns
        -------
        pd.DataFrame
            Single-row DataFrame with key metrics flattened.
        """
        row: dict[str, Any] = {
            "overall_verdict": self.overall_verdict,
            "recommendation": (
                self.assessment.recommendation.value
                if self.assessment is not None
                and hasattr(self.assessment, "recommendation")
                else None
            ),
            "confidence": (
                self.assessment.confidence.value
                if self.assessment is not None
                and hasattr(self.assessment, "confidence")
                else None
            ),
            "validation_passed": (
                len(self.validation.passed_tests)
                if self.validation is not None
                and hasattr(self.validation, "passed_tests")
                else None
            ),
            "validation_failed": (
                len(self.validation.failed_tests)
                if self.validation is not None
                and hasattr(self.validation, "failed_tests")
                else None
            ),
            "n_observations": self.panel_summary.get("n_observations"),
            "n_targets": self.panel_summary.get("n_targets"),
            "best_horizon": (
                self.timing.best_horizon
                if self.timing is not None and hasattr(self.timing, "best_horizon")
                else None
            ),
            **{f"meta_{k}": v for k, v in self.metadata.items()},
        }
        return pd.DataFrame([row])

    def __repr__(self) -> str:
        recommendation_str = (
            self.assessment.recommendation.value
            if self.assessment is not None
            and hasattr(self.assessment, "recommendation")
            else "N/A"
        )
        return (
            f"SignalReport(verdict={self.overall_verdict!r}, "
            f"recommendation={recommendation_str!r}, "
            f"findings={len(self.key_findings)})"
        )


def create_signal_report(
    panel: DivergencePanel,
    significance: float = 0.05,
    timing_objective: str = "convergence_ratio",
    n_quantiles: int = 4,
    include_convergence: bool = True,
    include_timing: bool = True,
    include_validation: bool = True,
) -> SignalReport:
    """
    Generate a comprehensive signal assessment report in a single call.

    Runs the full assessment pipeline: assess_signal(), validate_signal(),
    analyze_convergence(), and optimal_timing(), then synthesizes results
    into a structured report with an overall verdict.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with computed divergence data.
    significance : float, default 0.05
        Statistical significance threshold for validation tests.
    timing_objective : str, default "sharpe"
        Objective for optimal_timing(): "sharpe", "return", or "hit_rate".
    n_quantiles : int, default 4
        Number of quantile buckets (reserved for future convergence analysis
        extensions; not currently used internally).
    include_convergence : bool, default True
        Whether to run analyze_convergence().
    include_timing : bool, default True
        Whether to run optimal_timing().
    include_validation : bool, default True
        Whether to run validate_signal().

    Returns
    -------
    SignalReport
        Comprehensive report object with summary() and to_dataframe() methods.

    Raises
    ------
    InsufficientDataError
        If panel has insufficient data for any required analysis step.

    Examples
    --------
    >>> panel = align(fundamentals, forwards)
    >>> panel = panel.compute_divergence()
    >>> report = create_signal_report(panel)
    >>> print(report.summary())
    ============================================================
    SIGNAL ASSESSMENT REPORT
    ============================================================
    Overall Verdict: STRONG_SIGNAL
    Recommendation: long
    ...

    >>> df = report.to_dataframe()
    >>> df.to_csv("signal_log.csv", index=False)
    """
    from py_signals.analysis.convergence import analyze_convergence
    from py_signals.analysis.timing import optimal_timing
    from py_signals.analysis.validation import validate_signal
    from py_signals.assessment.signal_assessor import assess_signal

    warnings: list[str] = []

    # ------------------------------------------------------------------
    # 1. Build panel summary
    # ------------------------------------------------------------------
    df = panel.to_dataframe()
    n_observations = len(df)
    n_targets = (
        int(df["target_period"].nunique()) if "target_period" in df.columns else 0
    )

    date_min: str | None = None
    date_max: str | None = None
    if "observation_date" in df.columns and n_observations > 0:
        date_min = str(df["observation_date"].min())[:10]
        date_max = str(df["observation_date"].max())[:10]

    has_divergence = "divergence" in df.columns and bool(df["divergence"].notna().any())

    panel_summary: dict[str, Any] = {
        "n_observations": n_observations,
        "n_targets": n_targets,
        "date_range": f"{date_min} to {date_max}" if date_min else "N/A",
        "has_divergence": has_divergence,
    }

    # ------------------------------------------------------------------
    # 2. Run assess_signal() using the most recent observation
    # ------------------------------------------------------------------
    assessment_result: Any = None
    if has_divergence and "observation_date" in df.columns and n_observations > 0:
        try:
            latest_date = df["observation_date"].max()
            latest_df = df[df["observation_date"] == latest_date]
            # Pick the target with the smallest (nearest) horizon
            if "relative_horizon" in latest_df.columns:
                nearest_row = latest_df.loc[latest_df["relative_horizon"].idxmin()]
            else:
                nearest_row = latest_df.iloc[0]
            target = str(nearest_row["target_period"])
            assessment_result = assess_signal(panel, target, as_of=latest_date)
        except Exception as exc:
            warnings.append(f"assess_signal failed: {exc}")

    # ------------------------------------------------------------------
    # 3. Run validate_signal()
    # ------------------------------------------------------------------
    validation_result: Any = None
    if include_validation:
        try:
            validation_result = validate_signal(panel, significance=significance)
        except Exception as exc:
            warnings.append(f"validate_signal failed: {exc}")

    # ------------------------------------------------------------------
    # 4. Run analyze_convergence()
    # ------------------------------------------------------------------
    convergence_result: Any = None
    if include_convergence:
        try:
            cohorts = panel.as_cohorts()
            convergence_result = analyze_convergence(cohorts)
        except Exception as exc:
            warnings.append(f"analyze_convergence failed: {exc}")

    # ------------------------------------------------------------------
    # 5. Run optimal_timing()
    # ------------------------------------------------------------------
    timing_result: Any = None
    if include_timing:
        try:
            timing_result = optimal_timing(panel, objective=timing_objective)
        except Exception as exc:
            warnings.append(f"optimal_timing failed: {exc}")

    # ------------------------------------------------------------------
    # 6. Determine overall_verdict via scoring
    # ------------------------------------------------------------------
    score = 0

    # Assessment contribution
    if assessment_result is not None and hasattr(assessment_result, "recommendation"):
        rec_value = assessment_result.recommendation.value
        if rec_value in ("strong_long", "strong_short"):
            score += 2
        elif rec_value in ("long", "short"):
            score += 1
        elif rec_value in ("weak_long", "weak_short", "hold"):
            score += 0
        else:
            # no_trade, wait
            score -= 1

    # Validation contribution
    if validation_result is not None:
        n_passed = len(validation_result.passed_tests)
        n_failed = len(validation_result.failed_tests)
        score += n_passed - n_failed

    # Convergence contribution
    if convergence_result is not None and hasattr(
        convergence_result, "compression_rate"
    ):
        if convergence_result.compression_rate > 0.7:
            score += 1

    if score >= 3:
        overall_verdict = "STRONG_SIGNAL"
    elif score >= 1:
        overall_verdict = "MODERATE_SIGNAL"
    elif score >= 0:
        overall_verdict = "WEAK_SIGNAL"
    else:
        overall_verdict = "NO_SIGNAL"

    # ------------------------------------------------------------------
    # 7. Build key_findings (5-8 bullets)
    # ------------------------------------------------------------------
    key_findings: list[str] = []

    key_findings.append(
        f"Panel contains {n_observations} observations across {n_targets} target periods"
    )

    if assessment_result is not None and hasattr(assessment_result, "recommendation"):
        key_findings.append(
            f"Signal recommendation: {assessment_result.recommendation.value.upper().replace('_', ' ')} "
            f"(confidence: {assessment_result.confidence.value})"
        )

    if validation_result is not None:
        n_passed = len(validation_result.passed_tests)
        n_total = len(validation_result.test_results)
        key_findings.append(
            f"Statistical validation: {n_passed}/{n_total} tests passed "
            f"({validation_result.overall_verdict.value})"
        )

    if convergence_result is not None and hasattr(
        convergence_result, "compression_rate"
    ):
        key_findings.append(
            f"Mean compression rate: {convergence_result.compression_rate:.3f} "
            f"across {convergence_result.n_cohorts} cohorts"
        )
        if hasattr(convergence_result, "directional_consistency"):
            key_findings.append(
                f"Directional consistency: {convergence_result.directional_consistency:.1%}"
            )

    if timing_result is not None and hasattr(timing_result, "best_horizon"):
        best_h = timing_result.best_horizon
        best_metrics = timing_result.horizon_metrics.get(best_h)
        if best_metrics is not None:
            key_findings.append(
                f"Optimal entry horizon: M+{best_h} "
                f"(Sharpe: {best_metrics.sharpe_ratio:.2f}, "
                f"hit rate: {best_metrics.hit_rate:.1%})"
            )

    # ------------------------------------------------------------------
    # 8. Metadata
    # ------------------------------------------------------------------
    metadata: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "significance": significance,
        "timing_objective": timing_objective,
    }

    return SignalReport(
        panel_summary=panel_summary,
        assessment=assessment_result,
        validation=validation_result,
        convergence=convergence_result,
        timing=timing_result,
        overall_verdict=overall_verdict,
        key_findings=key_findings,
        warnings=warnings,
        metadata=metadata,
    )
