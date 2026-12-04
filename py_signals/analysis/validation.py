"""
Statistical validation for divergence signals.

Provides rigorous statistical tests to validate whether divergence signals
have predictive power for convergence.

Inference improvements (v0.6)
------------------------------
* ``test_predictive_power`` — the permutation null is *one-sided "less"*
  against the mechanical Galton baseline (``null_mean_beta ≈ 1``).  Because
  convergence ``|entry| - |exit|`` is regressed on ``|entry|``, genuine
  reversion — including partial reversion (true beta < 1) — pushes the slope
  *below* the baseline, so the predictive signal is a slope significantly less
  than the null mean (bug #4).  The permutation is block/cohort-aware: each
  cohort's exits are kept together as a block and the blocks are reassigned
  *across* cohorts, preserving within-cohort temporal correlation while
  breaking the cross-cohort link (bug #13).  ``details["inference"]`` is
  ``"cohort_aware_permutation_one_sided"``.

* ``walk_forward_test`` — the out-of-sample accuracy is now tested via the
  stationary block bootstrap (from ``inference.py``) rather than a Binomial
  test that treats overlapping cohort windows as i.i.d.  The block length
  defaults to the cube-root rule-of-thumb.  ``details["inference"]`` records
  the method and block length used (bug #7).

* ``signal_rank_autocorrelation`` — each per-lag mean autocorrelation is now
  accompanied by a HAC-derived p-value (two-sided H0: mean = 0), replacing the
  missing/implicit i.i.d. inference.  The output DataFrame gains a ``p_value``
  column (bug #14).

* ``signal_divergence_autocorrelation`` — the per-lag Pearson p-value is now
  replaced with a block-bootstrap p-value (two-sided, H0: autocorrelation = 0)
  that respects overlapping-window dependence.  The old i.i.d. Pearson p-value
  is retained as ``pearson_p_value`` for reference.  The ``significant`` column
  continues to be based on the block-bootstrap p-value (bug #14).

* ``validate_signal`` — Benjamini-Hochberg FDR correction is applied across
  **all** tests in the battery (not just inside ``predictive_power_by_horizon``).
  The returned ``ValidationResult.summary_stats`` contains
  ``"fdr_adjusted_pvalues"`` (dict mapping test_name → adjusted p-value) and
  the overall verdict now uses FDR-adjusted p-values for the PASS/FAIL decision
  of each individual test, making the battery-wide false-discovery rate
  controlled at the ``significance`` level (bug #5).

* ``rolling_predictive_power`` — the ``ConstantInputWarning`` from
  ``scipy.stats.spearmanr`` on constant inputs is suppressed by guarding the
  call: if either input is constant the IC is set to NaN (bug #26).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import InsufficientDataError
from py_signals.utils.validation import (
    _apply_as_of,
    _has_multiple_groups,
    _refuse_stacked_groups,
)


class ConclusionEnum(Enum):
    """Conclusion from a statistical test."""

    # Prevent pytest from treating TestConclusion (= this class) as a test class
    # when imported into test modules (R-T05 / PytestCollectionWarning).
    __test__ = False

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


# Backward compatibility alias (Test* name is collection-sensitive; see __test__)
TestConclusion = ConclusionEnum


class OverallVerdict(Enum):
    """Overall validation verdict."""

    VALID = "valid"  # All critical tests pass
    MARGINAL = "marginal"  # Some tests pass
    INVALID = "invalid"  # Critical tests fail


class ValidationConfidence(Enum):
    """Confidence level in validation."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


@dataclass(frozen=True)
class ValidationTestResult:
    """
    Result from a single statistical test.

    Parameters
    ----------
    test_name : str
        Name of the test
    statistic : float
        Test statistic value
    p_value : float
        P-value from the test
    conclusion : TestConclusion
        PASS, FAIL, or INCONCLUSIVE
    details : dict
        Additional test-specific details
    """

    test_name: str
    statistic: float
    p_value: float
    conclusion: TestConclusion
    details: dict = field(default_factory=dict)
    fdr_pvalue: float | None = None
    fdr_conclusion: TestConclusion | None = None
    raw_conclusion: TestConclusion | None = None
    family: str | None = None

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"ValidationTestResult({self.test_name}: {self.conclusion.value}, "
            f"p={self.p_value:.4f})"
        )


@dataclass
class ValidationResult:
    """
    Complete validation results.

    Parameters
    ----------
    test_results : list[ValidationTestResult]
        Results from all tests run
    overall_verdict : OverallVerdict
        VALID, MARGINAL, or INVALID
    confidence : ValidationConfidence
        HIGH, MODERATE, or LOW
    summary_stats : dict
        Summary statistics from validation.  When produced by
        :func:`validate_signal`, this dict contains the key
        ``"fdr_adjusted_pvalues"`` mapping each ``test_name`` to its
        Benjamini-Hochberg FDR-adjusted p-value across the battery.
    """

    test_results: list[ValidationTestResult]
    overall_verdict: OverallVerdict
    confidence: ValidationConfidence
    summary_stats: dict = field(default_factory=dict)

    def get_test(self, test_name: str) -> ValidationTestResult | None:
        """
        Get result for a specific test.

        Parameters
        ----------
        test_name : str
            Name of the test

        Returns
        -------
        ValidationTestResult or None
            Test result if found
        """
        for result in self.test_results:
            if result.test_name == test_name:
                return result
        return None

    @property
    def passed_tests(self) -> list[str]:
        """Get names of tests that passed."""
        return [
            r.test_name
            for r in self.test_results
            if (r.fdr_conclusion or r.conclusion) == TestConclusion.PASS
        ]

    @property
    def failed_tests(self) -> list[str]:
        """Get names of tests that failed."""
        return [
            r.test_name
            for r in self.test_results
            if (r.fdr_conclusion or r.conclusion) == TestConclusion.FAIL
        ]

    def summary(self) -> str:
        """
        Generate human-readable summary.

        Returns
        -------
        str
            Multi-line formatted summary
        """
        lines = [
            "Signal Validation Results",
            "=" * 60,
            f"Overall Verdict: {self.overall_verdict.value.upper()}",
            f"Confidence: {self.confidence.value}",
            "",
            "Individual Tests:",
        ]

        for result in self.test_results:
            status = "PASS" if result.conclusion == TestConclusion.PASS else "FAIL"
            if result.conclusion == TestConclusion.INCONCLUSIVE:
                status = "INCONCLUSIVE"
            lines.append(
                f"  {result.test_name:25} | {status:12} | "
                f"stat={result.statistic:+.3f} | p={result.p_value:.4f}"
            )

        if self.summary_stats:
            lines.append("")
            lines.append("Summary Statistics:")
            for key, value in self.summary_stats.items():
                if key == "fdr_adjusted_pvalues" and isinstance(value, dict):
                    lines.append(f"  {key}:")
                    for k, v in value.items():
                        lines.append(
                            f"    {k}: {v:.4f}"
                            if isinstance(v, float)
                            else f"    {k}: {v}"
                        )
                elif isinstance(value, float):
                    lines.append(f"  {key}: {value:.4f}")
                else:
                    lines.append(f"  {key}: {value}")

        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with test results. When FDR adjustment was applied,
            includes an ``adjusted_p_value`` column (Benjamini–Hochberg).
        """
        rows = []
        fdr_adj = self.fdr_adjusted_pvalues
        for r in self.test_results:
            row = {
                "test_name": r.test_name,
                "statistic": r.statistic,
                "p_value": r.p_value,
                "conclusion": r.conclusion.value,
                "fdr_conclusion": (
                    r.fdr_conclusion.value if r.fdr_conclusion is not None else None
                ),
                "family": r.family,
            }
            if fdr_adj:
                row["adjusted_p_value"] = fdr_adj.get(r.test_name, float("nan"))
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def fdr_adjusted_pvalues(self) -> dict[str, float]:
        """
        Benjamini–Hochberg FDR-adjusted p-values by test name.

        Returns
        -------
        dict[str, float]
            Mapping of ``test_name`` → adjusted p-value. Empty when validation
            did not record FDR adjustments in ``summary_stats``.
        """
        raw = self.summary_stats.get("fdr_adjusted_pvalues", {})
        if not isinstance(raw, dict):
            return {}
        return {str(k): float(v) for k, v in raw.items()}

    def __repr__(self) -> str:
        """Return string representation."""
        n_pass = len(self.passed_tests)
        n_total = len(self.test_results)
        return (
            f"ValidationResult({self.overall_verdict.value}, "
            f"{n_pass}/{n_total} tests passed)"
        )


def test_cointegration(
    panel: DivergencePanel,
    method: str = "engle_granger",
    significance: float = 0.05,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationTestResult:
    """
    Test for cointegration between fundamental and forward values.

    Uses the Engle-Granger two-step cointegration test when both
    fundamental_value and forward_value columns are present.
    Falls back to ADF on divergence when only divergence is available.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    method : str, default "engle_granger"
        Test method: "engle_granger" or "adf"
    significance : float, default 0.05
        Significance level for the test
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ValidationTestResult
        Cointegration test result

    Notes
    -----
    Engle-Granger: tests H0 of no cointegration between fundamental and
    forward price series. Rejecting H0 (low p-value) indicates the two
    series are cointegrated — their divergence is mean-reverting.

    ADF fallback: tests H0 that divergence has a unit root (non-stationary).
    Rejecting H0 suggests mean-reversion.
    """
    panel = _apply_as_of(panel, as_of)
    from statsmodels.tsa.stattools import adfuller, coint

    df = panel.to_dataframe()

    if "divergence" not in df.columns:
        return ValidationTestResult(
            test_name="cointegration",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": "No divergence column"},
        )

    _refuse_stacked_groups(
        df, action="filter to one series before test_cointegration()."
    )

    has_both_series = (
        "fundamental_value" in df.columns
        and "forward_value" in df.columns
        and method == "engle_granger"
    )

    if has_both_series:
        # Aggregate to daily mean series (one value per date)
        daily = (
            df.groupby("observation_date")[["fundamental_value", "forward_value"]]
            .mean()
            .dropna()
            .sort_index()
        )

        if len(daily) < 20:
            return ValidationTestResult(
                test_name="cointegration",
                statistic=0.0,
                p_value=1.0,
                conclusion=TestConclusion.INCONCLUSIVE,
                details={"error": f"Insufficient data: {len(daily)} observations"},
            )

        try:
            # I(1) pre-check: cointegration requires both series to have unit roots
            adf_fund = adfuller(daily["fundamental_value"].values, autolag="AIC")
            adf_fwd = adfuller(daily["forward_value"].values, autolag="AIC")
            fund_stationary = adf_fund[1] < significance  # rejects unit root → I(0)
            fwd_stationary = adf_fwd[1] < significance

            if fund_stationary and fwd_stationary:
                return ValidationTestResult(
                    test_name="cointegration",
                    statistic=0.0,
                    p_value=1.0,
                    conclusion=TestConclusion.INCONCLUSIVE,
                    details={
                        "reason": "Both series are stationary (I(0)) — cointegration test requires I(1) series. Consider testing the spread directly with ADF.",
                        "fundamental_adf_p": float(adf_fund[1]),
                        "forward_adf_p": float(adf_fwd[1]),
                    },
                )
            if fund_stationary != fwd_stationary:
                return ValidationTestResult(
                    test_name="cointegration",
                    statistic=0.0,
                    p_value=1.0,
                    conclusion=TestConclusion.INCONCLUSIVE,
                    details={
                        "reason": "Integration order mismatch — one series is I(0) and one is I(1). Cointegration is not applicable.",
                        "fundamental_stationary": bool(fund_stationary),
                        "forward_stationary": bool(fwd_stationary),
                    },
                )

            # Both are I(1) — proceed with Engle-Granger cointegration test
            eg_stat, p_value, crit_values = coint(
                daily["fundamental_value"].values,
                daily["forward_value"].values,
                autolag="AIC",
            )

            if p_value < significance:
                conclusion = (
                    TestConclusion.PASS
                )  # Cointegrated — divergence mean-reverts
            else:
                conclusion = TestConclusion.FAIL

            return ValidationTestResult(
                test_name="cointegration",
                statistic=float(eg_stat),
                p_value=float(p_value),
                conclusion=conclusion,
                details={
                    "method": "engle_granger",
                    "n_observations": len(daily),
                    "critical_1pct": float(crit_values[0]),
                    "critical_5pct": float(crit_values[1]),
                    "critical_10pct": float(crit_values[2]),
                },
            )
        except Exception as e:
            return ValidationTestResult(
                test_name="cointegration",
                statistic=0.0,
                p_value=1.0,
                conclusion=TestConclusion.INCONCLUSIVE,
                details={"error": str(e)},
            )

    # Fallback: ADF on aggregated divergence series
    divergence = (
        df.groupby("observation_date")["divergence"].mean().dropna().sort_index()
    )

    if len(divergence) < 20:
        return ValidationTestResult(
            test_name="cointegration",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": f"Insufficient data: {len(divergence)} observations"},
        )

    try:
        adf_result = adfuller(divergence.values, autolag="AIC")
        adf_stat = float(adf_result[0])
        p_value = float(adf_result[1])
        used_lag = int(adf_result[2])
        n_obs = int(adf_result[3])
        critical_values = adf_result[4]

        if p_value < significance:
            conclusion = TestConclusion.PASS  # Reject unit root -> stationary
        else:
            conclusion = TestConclusion.FAIL

        return ValidationTestResult(
            test_name="cointegration",
            statistic=adf_stat,
            p_value=p_value,
            conclusion=conclusion,
            details={
                "method": "adf_fallback",
                "used_lag": used_lag,
                "n_observations": n_obs,
                "critical_1pct": critical_values["1%"],
                "critical_5pct": critical_values["5%"],
                "critical_10pct": critical_values["10%"],
            },
        )

    except Exception as e:
        return ValidationTestResult(
            test_name="cointegration",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
        )


def test_predictive_power(
    panel: DivergencePanel,
    horizons: list[int] | None = None,
    significance: float = 0.05,
    adjust_for_horizon: bool = False,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationTestResult:
    """
    Test whether divergence predicts subsequent convergence.

    Fits OLS (convergence ~ entry divergence magnitude) and reports the slope
    and R², but bases the *significance verdict* on a permutation null rather
    than the OLS p-value.

    Why a permutation null? Convergence is defined as
    ``|entry divergence| - |exit divergence|``, so it mechanically contains the
    regressor (``|entry divergence|``). Regressing the two against each other
    therefore produces a positive slope **even when exit divergence is pure
    noise** (the Galton regression-to-the-mean artifact). The naive OLS p-value
    is consequently anti-conservative. To correct for this, the observed slope
    is compared against a null distribution generated by permuting the exit
    divergences *within cohort groups* relative to the entry divergences: this
    preserves both marginal distributions and within-cohort temporal correlation
    while destroying any *genuine* entry→convergence link across cohorts. A low
    permutation p-value means divergences revert *more (or differently) than
    the mechanical baseline*, which is the real predictive signal.

    One-sided test against the mechanical baseline (#4)
    ----------------------------------------------------
    Because convergence is ``|entry| - |exit|`` and the regressor is
    ``|entry|``, the slope satisfies
    ``beta = 1 - Cov(|entry|, |exit|) / Var(|entry|)``.  Under H0 (exit
    independent of entry) the covariance is ~0, so the mechanical baseline slope
    is ``null_mean_beta ≈ 1``.  *Genuine* reversion — including **partial**
    reversion with true beta in (0, 1) — makes exit covary positively with
    entry, pushing the observed slope *below* the null baseline.  The
    permutation p-value is therefore **one-sided "less"**: the fraction of null
    slopes at or below the observed slope.  This detects partial reversion, not
    only over-convergence, and the old two-sided framing (which a strong partial
    signal failed because its slope sat squarely at the null mean's lower tail)
    is replaced.  The verdict is PASS when this p-value is small and the
    mechanical baseline ``null_mean_beta`` is positive.

    Cohort-aware permutation (#13)
    --------------------------------
    Each cohort's exit divergences are kept together as a *block* and the blocks
    are reassigned *across* cohorts (same ``target_period`` groups).  This
    preserves within-cohort temporal correlation of the exit divergences while
    breaking the genuine cross-cohort entry→convergence link.  (Permuting
    *within* a cohort would be the identity for the common singleton-cohort case
    and could never break a per-cohort signal.)

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    horizons : list[int], optional
        Horizons to test (default: [2, 3, 4])
    significance : float, default 0.05
        Significance level
    adjust_for_horizon : bool, default False
        When True, demeaning divergence within each horizon group before running
        OLS. This removes the mechanical horizon-level trend (divergence tends to
        be larger at longer horizons), giving a cleaner within-horizon predictive
        test. The ``details`` dict will include ``"horizon_adjusted": True``.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ValidationTestResult
        Predictive power test result. ``p_value`` is the one-sided permutation
        p-value and ``statistic`` is the matching permutation z-score
        ``(beta - null_mean_beta) / std(null_betas)`` (negative = slope below the
        mechanical baseline = genuine reversion; 0.0 when the null is
        degenerate), so both come from the same test. ``details`` carries
        ``beta`` (OLS slope), ``r_squared``, the ``permutation_pvalue``, the
        OLS ``ols_hac_tstat`` / ``ols_hac_pvalue`` for slope = 0 (kept for
        reference only — the slope is mechanically ~1, so this t is large
        regardless of signal),
        ``null_mean_beta`` (the mechanical baseline slope), and ``inference``
        (a string describing the method used).

    Notes
    -----
    H0: the entry→convergence relationship is no stronger than the mechanical
    baseline. Rejecting H0 implies divergence has *genuine* predictive power for
    convergence beyond regression to the mean. The one-sided "less" test detects
    partial reversion (true beta < 1 but > 0), whose slope sits below the
    mechanical baseline of ~1.

    Examples
    --------
    >>> from py_signals.analysis.validation import test_predictive_power
    >>> result = test_predictive_power(panel)
    >>> result.details["inference"]
    'cohort_aware_permutation_one_sided'
    """
    panel = _apply_as_of(panel, as_of)
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    if horizons is None:
        horizons = [2, 3, 4]

    df = panel.to_dataframe()

    if "divergence" not in df.columns or "relative_horizon" not in df.columns:
        return ValidationTestResult(
            test_name="predictive_power",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": "Missing required columns"},
        )

    # Build predictive dataset
    # For each cohort: does entry divergence predict convergence amount?
    cohorts = panel.as_cohorts()

    entry_divs: list[float] = []
    convergence_amounts: list[float] = []
    horizon_labels: list[int] = []
    cohort_ids: list[str] = []  # track which cohort each observation belongs to

    for cohort in cohorts:
        # Use the cohort's settlement month (``target_period``) as a stable,
        # deterministic identity.  ``id(cohort)`` would change between calls and
        # break both reproducibility and the cohort-aware permutation grouping.
        cohort_label = str(getattr(cohort, "target_period", id(cohort)))
        for h in horizons:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue

            # Exit divergence at horizon 1
            exit_div = cohort.divergence_at_horizon(1)
            if exit_div is None:
                continue

            # Convergence is reduction in absolute divergence
            convergence = abs(entry_div) - abs(exit_div)
            entry_divs.append(abs(entry_div))
            convergence_amounts.append(convergence)
            horizon_labels.append(h)
            cohort_ids.append(cohort_label)

    if len(entry_divs) < 20:
        return ValidationTestResult(
            test_name="predictive_power",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": f"Insufficient data: {len(entry_divs)} observations"},
        )

    try:
        raw_entry = np.array(entry_divs, dtype=float)
        y = np.array(convergence_amounts, dtype=float)
        # |exit| = |entry| - convergence  (reconstructed for the permutation null)
        exit_arr = raw_entry - y

        x_arr = raw_entry.copy()
        if adjust_for_horizon:
            # Demean within each horizon group to remove mechanical horizon trend
            h_arr = np.array(horizon_labels)
            for h in horizons:
                mask = h_arr == h
                if mask.sum() > 0:
                    x_arr[mask] -= x_arr[mask].mean()

        X = add_constant(x_arr)

        hac_maxlags = max(1, int(len(X) ** (1 / 3)))
        model = OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_maxlags})

        # OLS slope / R² (descriptive — kept for reference, not used for the verdict)
        beta = float(model.params[1])
        t_stat = float(model.tvalues[1])
        ols_p = float(model.pvalues[1])
        r_squared = float(model.rsquared)

        # Cohort-aware permutation null: reassign whole *exit blocks* across
        # cohort groups (bug #13).  Each cohort's exit values are kept together
        # as a block — preserving within-cohort temporal correlation — but the
        # blocks are shuffled across cohorts so the genuine cross-cohort
        # entry→convergence link is destroyed while the marginal distribution
        # of exits is preserved exactly.  Permuting *within* a cohort would be
        # the identity for singleton cohorts (one observation per cohort, the
        # common case here) and could never break a genuine per-cohort signal;
        # block permutation across cohorts is the correct null.
        #
        # Direction of the alternative (#4).  Because convergence is
        # ``|entry| - |exit|`` and the regressor is ``|entry|``, the slope is
        # ``beta = 1 - Cov(|entry|, |exit|) / Var(|entry|)``.  Under H0 (exit
        # independent of entry) the covariance is ~0, so the mechanical
        # baseline slope is ``null_mean_beta ≈ 1`` (the Galton
        # regression-to-the-mean artefact).  *Genuine* reversion — including
        # partial reversion with true beta in (0, 1) — makes exit covary
        # positively with entry, which pushes the observed slope *below* the
        # null baseline.  The predictive signal is therefore a slope
        # significantly LESS than the null mean: a one-sided "less" test.
        x_var = float(np.var(x_arr))
        perm_z = 0.0
        if x_var <= 0:
            perm_p = 1.0
            null_mean_beta = float(beta)
        else:
            rng_perm = np.random.default_rng(0)
            n_perm = 1000

            # Group exit values into per-cohort blocks (preserves #13 structure).
            cohort_id_arr = np.array(cohort_ids)
            unique_cohorts = np.unique(cohort_id_arr)
            blocks = [exit_arr[cohort_id_arr == cid] for cid in unique_cohorts]
            # Positions (in the flattened observation order) each cohort owns.
            block_positions = [
                np.flatnonzero(cohort_id_arr == cid) for cid in unique_cohorts
            ]

            null_betas = np.empty(n_perm)
            for i in range(n_perm):
                # Shuffle the assignment of exit-blocks to cohort positions.
                order = rng_perm.permutation(len(blocks))
                exit_perm = exit_arr.copy()
                for dest_idx, src_block in enumerate(order):
                    dest_pos = block_positions[dest_idx]
                    src_vals = blocks[src_block]
                    # Block sizes can differ across cohorts; tile/trim the source
                    # block to fill the destination so every position is filled
                    # from a *different* cohort's exits.
                    if len(src_vals) == len(dest_pos):
                        exit_perm[dest_pos] = src_vals
                    else:
                        reps = int(np.ceil(len(dest_pos) / len(src_vals)))
                        exit_perm[dest_pos] = np.tile(src_vals, reps)[: len(dest_pos)]
                y_null = raw_entry - exit_perm
                null_betas[i] = np.cov(x_arr, y_null, ddof=0)[0, 1] / x_var

            null_mean_beta = float(np.mean(null_betas))

            # One-sided "less": fraction of null slopes at or below the observed
            # slope, with the (count + 1) / (B + 1) plus-one correction
            # (Davison & Hinkley 1997).  A small p means the observed slope is
            # below the mechanical baseline → genuine reversion.
            #
            # Degenerate-null guard: when every cohort is a singleton AND there
            # is no genuine signal, the across-cohort block permutation is a
            # genuine permutation, so this branch is non-degenerate.  But if the
            # null distribution has collapsed to a point (no variation possible,
            # e.g. only one cohort), snap a near-equal observed slope to the null
            # mean so p ≈ 1.0 rather than a spurious tail.
            null_std = float(np.std(null_betas))
            tol = max(1e-9 * abs(null_mean_beta), 1e-12)
            if null_std <= tol:
                perm_p = 1.0
            else:
                perm_p = float((np.sum(null_betas <= beta + tol) + 1) / (n_perm + 1))
                # Statistic consistent with perm_p: standardised distance of the
                # observed slope from the permutation null (negative = reversion).
                perm_z = float((beta - null_mean_beta) / null_std)

        # Verdict uses the one-sided permutation p-value (corrected for the
        # mechanical Galton bias).  PASS when the observed slope is
        # significantly below the mechanical baseline (genuine reversion); the
        # baseline itself must be positive (null_mean_beta > 0) so we are
        # genuinely below a convergent mechanical slope, not chasing noise.
        if perm_p < significance and null_mean_beta > 0:
            conclusion = TestConclusion.PASS
        elif perm_p >= significance:
            conclusion = TestConclusion.FAIL
        else:
            conclusion = TestConclusion.INCONCLUSIVE

        return ValidationTestResult(
            test_name="predictive_power",
            statistic=perm_z,
            p_value=perm_p,
            conclusion=conclusion,
            details={
                "beta": beta,
                "r_squared": r_squared,
                "n_observations": len(entry_divs),
                "horizons_tested": horizons,
                "horizon_adjusted": adjust_for_horizon,
                "permutation_pvalue": perm_p,
                "ols_hac_tstat": t_stat,
                "ols_hac_pvalue": ols_p,
                "null_mean_beta": null_mean_beta,
                "inference": "cohort_aware_permutation_one_sided",
            },
        )

    except (ValueError, np.linalg.LinAlgError) as e:
        return ValidationTestResult(
            test_name="predictive_power",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
        )


def test_stability(
    panel: DivergencePanel,
    window: int = 252,
    min_periods: int = 63,
    significance: float = 0.05,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationTestResult:
    """
    Test the divergence *level series* for structural breaks using a CUSUM test.

    Aggregates divergence to a daily mean series, fits ``divergence ~ time_index``
    by OLS, and applies the CUSUM-of-OLS-residuals test (Brown-Durbin-Evans) to
    that series. The p-value is the formal significance level from the CUSUM
    statistic.

    Scope note: this detects instability in the *divergence level/trend* over
    time — it is a regime-shift screen, **not** a test of whether the
    entry→convergence *predictive relationship* is stable. Use
    :func:`walk_forward_test` or :func:`rolling_predictive_power` for stability of
    the predictive relationship itself.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    window : int, default 252
        Rolling window size (trading days), used for fallback statistics only
    min_periods : int, default 63
        Minimum observations per window
    significance : float, default 0.05
        Significance level
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ValidationTestResult
        Stability test result with formal CUSUM p-value

    Notes
    -----
    Tests whether the convergence relationship is stable over time.
    Uses statsmodels breaks_cusumolsresid for formal structural break detection.
    H0: No structural break (stable relationship).
    Rejecting H0 (low p-value) indicates instability.
    A PASS conclusion means H0 is NOT rejected — the series is stable.
    """
    panel = _apply_as_of(panel, as_of)
    from statsmodels.regression.linear_model import OLS
    from statsmodels.stats.diagnostic import breaks_cusumolsresid
    from statsmodels.tools import add_constant

    df = panel.to_dataframe()

    if "divergence" not in df.columns:
        return ValidationTestResult(
            test_name="stability",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": "Missing divergence column"},
        )

    _refuse_stacked_groups(df, action="filter to one series before test_stability().")

    # Aggregate to daily mean divergence series
    daily_div = df.groupby("observation_date")["divergence"].mean().sort_index()

    if len(daily_div) < max(window, 30):
        return ValidationTestResult(
            test_name="stability",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": f"Insufficient data: {len(daily_div)} observations"},
        )

    try:
        # Fit OLS on divergence ~ time_index to get residuals for CUSUM
        y = daily_div.values
        X = add_constant(np.arange(len(y), dtype=float))
        ols_result = OLS(y, X).fit()

        # CUSUM test on OLS residuals
        # statsmodels returns (statistic, p-value, critical values) where the
        # critical values are a list of (percent, value) pairs. Index rather
        # than unpack by position so a change in the number of trailing values
        # cannot break the test.
        cusum_result = breaks_cusumolsresid(ols_result.resid, ddof=X.shape[1])
        cusum_stat, p_value = cusum_result[0], cusum_result[1]
        crit_values = {int(pct): float(val) for pct, val in cusum_result[2]}
        crit_10 = crit_values.get(10, float("nan"))
        crit_5 = crit_values.get(5, float("nan"))
        crit_1 = crit_values.get(1, float("nan"))

        # H0: no structural break (stable) — PASS if we cannot reject H0
        if p_value >= significance:
            conclusion = TestConclusion.PASS
        elif p_value >= 0.01:
            conclusion = TestConclusion.INCONCLUSIVE
        else:
            conclusion = TestConclusion.FAIL

        return ValidationTestResult(
            test_name="stability",
            statistic=float(cusum_stat),
            p_value=float(p_value),
            conclusion=conclusion,
            details={
                "test_method": "CUSUM (breaks_cusumolsresid)",
                "n_observations": len(y),
                "critical_10pct": float(crit_10),
                "critical_5pct": float(crit_5),
                "critical_1pct": float(crit_1),
                "window": window,
            },
        )

    except Exception as e:
        return ValidationTestResult(
            test_name="stability",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
        )


def walk_forward_test(
    panel: DivergencePanel,
    train_window: int = 756,
    test_window: int = 63,
    min_train_cohorts: int = 20,
    significance: float = 0.05,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationTestResult:
    """
    Walk-forward out-of-sample validation test.

    Tests whether the convergence relationship holds in true out-of-sample
    periods using rolling window methodology.

    In each training window, fits OLS: convergence ~ divergence_magnitude.
    Uses fitted coefficients to predict convergence in the subsequent test window.
    Evaluates predictions against actuals and scores directional accuracy.

    Inference improvement (#7)
    --------------------------
    The p-value is now computed via the **stationary block bootstrap** (Politis
    & Romano 1994) rather than a Binomial test that treats overlapping cohort
    windows as i.i.d.  Consecutive test-window hit indicators are autocorrelated
    because adjacent windows share many of the same cohort observations; the
    Binomial test was therefore anti-conservative.  The block bootstrap resamples
    the hit-rate time series in contiguous blocks, preserving this within-window
    autocorrelation, and computes a two-sided p-value for H0: hit_rate ≤ naive
    baseline.  The block length defaults to the cube-root rule-of-thumb
    (``max(1, round(n^(1/3)))``).  The details dict records
    ``inference="stationary_block_bootstrap"`` and ``block_length`` used.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    train_window : int, default 756
        Training window size (trading days, ~3 years)
    test_window : int, default 63
        Test window size (trading days, ~1 quarter)
    min_train_cohorts : int, default 20
        Minimum observations required in training window
    significance : float, default 0.05
        Significance level
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ValidationTestResult
        Walk-forward test result.  ``details["inference"]`` is
        ``"stationary_block_bootstrap"`` and ``details["block_length"]``
        records the block length used.

    Notes
    -----
    Simulates real-world usage by training OLS on rolling past data and testing
    predictions on future data in rolling windows.  The block bootstrap provides
    a more conservative and correct p-value than the old Binomial test.

    Examples
    --------
    >>> result = walk_forward_test(panel, train_window=200, test_window=50)
    >>> result.details["inference"]
    'stationary_block_bootstrap'
    """
    panel = _apply_as_of(panel, as_of)
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    from py_signals.analysis.inference import stationary_block_bootstrap

    df = panel.to_dataframe()

    if "observation_date" not in df.columns or "divergence" not in df.columns:
        return ValidationTestResult(
            test_name="walk_forward",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": "Missing required columns"},
        )

    if "relative_horizon" not in df.columns:
        return ValidationTestResult(
            test_name="walk_forward",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": "Missing relative_horizon column"},
        )

    _refuse_stacked_groups(
        df, action="filter to one series before walk_forward_test()."
    )

    # Get unique dates
    dates = pd.to_datetime(df["observation_date"]).sort_values().unique()

    if len(dates) < train_window + test_window:
        return ValidationTestResult(
            test_name="walk_forward",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": f"Insufficient dates: {len(dates)}"},
        )

    def _build_convergence_pairs(
        window_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (entry_divergence_magnitude, convergence_amount) pairs from window."""
        entry_divs: list[float] = []
        conv_amounts: list[float] = []
        for _period, grp in window_df.groupby("target_period"):
            grp_sorted = grp.sort_values("relative_horizon")
            if len(grp_sorted) < 2:
                continue
            # Entry: highest horizon row; exit: lowest horizon row
            entry_div = grp_sorted.iloc[-1]["divergence"]
            exit_div = grp_sorted.iloc[0]["divergence"]
            entry_divs.append(abs(float(entry_div)))
            conv_amounts.append(abs(float(entry_div)) - abs(float(exit_div)))
        return np.array(entry_divs), np.array(conv_amounts)

    try:
        # Collect per-test-window accuracy scores (one float per window)
        window_hit_rates: list[float] = []
        n_skipped_few_cohorts = 0
        max_train_cohorts_seen = 0
        n_periods = 0
        n_actual_pos = 0

        start_idx = train_window
        while start_idx + test_window <= len(dates):
            train_start = dates[start_idx - train_window]
            train_end = dates[start_idx - 1]
            test_start = dates[start_idx]
            test_end = dates[min(start_idx + test_window - 1, len(dates) - 1)]

            # Rolling training window
            obs_dt = pd.to_datetime(df["observation_date"])
            train_df = df[(obs_dt >= train_start) & (obs_dt <= train_end)]
            test_df = df[(obs_dt >= test_start) & (obs_dt <= test_end)]

            if len(test_df) == 0:
                start_idx += test_window
                continue

            X_train, y_train = _build_convergence_pairs(train_df)

            max_train_cohorts_seen = max(max_train_cohorts_seen, len(X_train))
            if len(X_train) < min_train_cohorts:
                n_skipped_few_cohorts += 1
                start_idx += test_window
                continue

            # Fit OLS in training window: convergence ~ entry_divergence
            X_train_const = add_constant(X_train)
            try:
                ols = OLS(y_train, X_train_const).fit()
                intercept, slope = ols.params[0], ols.params[1]
            except Exception:
                start_idx += test_window
                continue

            # Predict convergence in test window
            X_test, y_test = _build_convergence_pairs(test_df)
            if len(X_test) == 0:
                start_idx += test_window
                continue

            y_pred = intercept + slope * X_test

            # Score directional accuracy per test-window
            correct = int(np.sum(np.sign(y_pred) == np.sign(y_test)))
            total = len(y_test)
            n_periods += total
            n_actual_pos += int(np.sum(np.sign(y_test) > 0))
            # Store the per-window hit rate as the time-series to bootstrap
            window_hit_rates.append(correct / total)

            start_idx += test_window

        if n_skipped_few_cohorts:
            warnings.warn(
                f"walk_forward_test skipped {n_skipped_few_cohorts} window(s) whose "
                f"training span held fewer than min_train_cohorts={min_train_cohorts} "
                f"cohorts (largest training window had {max_train_cohorts_seen}). "
                "Use a longer train_window or lower min_train_cohorts.",
                UserWarning,
                stacklevel=2,
            )

        if n_periods < 4 or len(window_hit_rates) == 0:
            return ValidationTestResult(
                test_name="walk_forward",
                statistic=0.0,
                p_value=1.0,
                conclusion=TestConclusion.INCONCLUSIVE,
                details={
                    "error": f"Insufficient test observations: {n_periods}",
                    "windows_skipped_few_cohorts": n_skipped_few_cohorts,
                    "min_train_cohorts": min_train_cohorts,
                    "max_train_cohorts_seen": max_train_cohorts_seen,
                },
            )

        total_correct = int(
            round(
                sum(w * 1 for w in window_hit_rates) * n_periods / len(window_hit_rates)
            )
        )
        hit_rate = float(np.mean(window_hit_rates))

        # Naive baseline: always predict the majority sign of actual convergence.
        q_pos = n_actual_pos / n_periods
        naive_baseline = min(0.99, max(0.5, max(q_pos, 1.0 - q_pos)))

        # Block bootstrap p-value (#7): resample the hit-rate time series in
        # blocks to preserve the autocorrelation introduced by overlapping cohort
        # windows.  H0: mean hit_rate <= naive_baseline (no OOS skill).
        hr_arr = np.array(window_hit_rates, dtype=float)
        block_len = max(1, round(len(hr_arr) ** (1.0 / 3.0)))

        def _mean_excess(arr: np.ndarray) -> float:
            return float(np.mean(arr)) - naive_baseline

        try:
            boot_dist = stationary_block_bootstrap(
                hr_arr,
                _mean_excess,
                n_resamples=2000,
                block_length=block_len,
                rng=0,
            )
            observed_excess = _mean_excess(hr_arr)
            # Recentre on 0 (H0: mean excess = 0)
            recentred = boot_dist - float(np.mean(boot_dist))
            # One-sided: P(null >= observed_excess)
            p_value = float(
                (np.sum(recentred >= observed_excess) + 1) / (len(boot_dist) + 1)
            )
        except Exception:
            # Fallback to Binomial if bootstrap fails (too few windows)
            binom_result = stats.binomtest(
                int(round(hit_rate * n_periods)),
                n_periods,
                p=naive_baseline,
                alternative="greater",
            )
            p_value = float(binom_result.pvalue)
            block_len = 1

        if p_value < significance:
            conclusion = TestConclusion.PASS
        else:
            conclusion = TestConclusion.FAIL

        return ValidationTestResult(
            test_name="walk_forward",
            statistic=float(hit_rate),
            p_value=float(p_value),
            conclusion=conclusion,
            details={
                "hit_rate": float(hit_rate),
                "naive_baseline": float(naive_baseline),
                "base_rate_positive": float(q_pos),
                "n_observations": n_periods,
                "n_correct": total_correct,
                "n_test_periods": len(window_hit_rates),
                "train_window": train_window,
                "test_window": test_window,
                "inference": "stationary_block_bootstrap",
                "block_length": int(block_len),
            },
        )

    except Exception as e:
        return ValidationTestResult(
            test_name="walk_forward",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
        )


def rolling_predictive_power(
    panel: DivergencePanel,
    window: int = 12,
    horizons: list[int] | None = None,
    significance: float = 0.05,
    min_periods: int = 6,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Compute rolling Spearman IC (Information Coefficient) over time.

    At each observation_date, computes the Spearman rank correlation between
    divergence magnitude at entry horizons and subsequent convergence amount.
    This reveals whether predictive power is stable or regime-dependent.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    window : int, default 12
        Rolling window size in months
    horizons : list[int], optional
        Entry horizons to test (default: [2, 3, 4])
    significance : float, default 0.05
        Significance threshold for flagging significant periods
    min_periods : int, default 6
        Minimum observations required to compute a window
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - observation_date: datetime
        - ic: float (Spearman rank correlation, NaN if insufficient data)
        - ic_std: float (rolling std of IC over the window)
        - n_observations: int (observations in window)
        - exit_ic: float (non-mechanical Spearman(|entry|, |exit|), NaN if
          insufficient or constant data)
        - exit_slope: float (OLS slope of |exit| on |entry|; < 1 means
          reversion, NaN if insufficient data or constant entry)

    Notes
    -----
    ``exit_ic`` / ``exit_slope`` are the non-mechanical counterparts of ``ic``
    (as in :func:`predictive_power_by_horizon`): neither side contains the
    entry term. They are computed per window from the same point-in-time pair
    set as ``ic`` (so ``n_observations`` applies to both) and, like ``ic``,
    carry no p-value because overlapping windows violate iid.

    Rolling p-values are not reported because overlapping windows violate the
    iid assumption required by Spearman's test. Use walk_forward_test() for
    hypothesis testing on IC. ``ic_std`` quantifies IC stability instead.

    Caveat: IC here correlates entry magnitude with convergence
    (``|entry| - |exit|``), which mechanically contains the entry term, so the
    IC is biased upward (regression to the mean). Treat this as a descriptive
    *stability* diagnostic, not as evidence of predictive power on its own — use
    :func:`test_predictive_power` (permutation null) for the corrected verdict.

    Point-in-time: each (cohort, entry horizon) pair is dated by the most
    recent observation at the entry horizon (the same row
    ``Cohort.divergence_at_horizon`` reads), and it enters the window at
    date ``d`` only once its horizon-1 outcome row is observed
    (``exit_date <= d``). The IC dated ``d`` therefore uses no data observed
    after ``d``; expect a longer NaN warm-up than a naive window.

    Bug #26 fix: constant-input guard
    ----------------------------------
    When either the entry or convergence series within a window is constant,
    ``scipy.stats.spearmanr`` would emit a ``ConstantInputWarning``.  This
    function now guards that call: if either series has zero variance the IC
    is set to NaN rather than invoking the warning path.

    Examples
    --------
    >>> rolling_ic = rolling_predictive_power(panel, window=12)
    >>> rolling_ic.head()
       observation_date    ic  ic_std  n_observations  exit_ic  exit_slope
    """
    panel = _apply_as_of(panel, as_of)
    if horizons is None:
        horizons = [2, 3, 4]

    df = panel.to_dataframe()

    if "divergence" not in df.columns or "relative_horizon" not in df.columns:
        return pd.DataFrame(
            columns=[
                "observation_date",
                "ic",
                "ic_std",
                "n_observations",
                "exit_ic",
                "exit_slope",
            ]
        )

    # Build (observation_date, entry_div, convergence_amount) triples for each
    # cohort / horizon combination so we can do rolling windows by date.
    cohorts = panel.as_cohorts()

    records: list[dict] = []
    for cohort in cohorts:
        for h in horizons:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue
            exit_div = cohort.divergence_at_horizon(1)
            if exit_div is None:
                continue

            # Get the observation_date for this horizon within the cohort
            cohort_df = cohort.convergence_path
            mask = cohort_df["relative_horizon"] == h
            if not mask.any():
                continue
            # Date the entry from the SAME row that divergence_at_horizon() uses
            # for its value (the most recent row at that horizon, iloc[-1]).
            obs_date = pd.to_datetime(cohort_df.loc[mask, "observation_date"].iloc[-1])

            # The exit (horizon-1) observation is published after the entry
            # observation. Record its date so that the window at date d only
            # uses pairs whose outcome was already known at d (point-in-time).
            exit_mask = cohort_df["relative_horizon"] == 1
            if not exit_mask.any():
                continue
            exit_date = pd.to_datetime(
                cohort_df.loc[exit_mask, "observation_date"].iloc[-1]
            )

            records.append(
                {
                    "observation_date": obs_date,
                    "exit_date": exit_date,
                    "entry_div": abs(float(entry_div)),
                    "convergence": abs(float(entry_div)) - abs(float(exit_div)),
                    "exit_div": abs(float(exit_div)),
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "observation_date",
                "ic",
                "ic_std",
                "n_observations",
                "exit_ic",
                "exit_slope",
            ]
        )

    pairs_df = (
        pd.DataFrame(records).sort_values("observation_date").reset_index(drop=True)
    )

    # All unique observation dates across the panel (sorted)
    all_dates = sorted(pairs_df["observation_date"].unique())

    ic_history: list[float] = []  # running IC values for rolling std
    rows = []
    for d in all_dates:
        # Rolling window: last `window` months up to and including d
        window_start = d - pd.DateOffset(months=window)
        # Point-in-time: a pair enters the window at d only once its exit
        # observation (the outcome) is known, i.e. exit_date <= d.
        mask = (
            (pairs_df["observation_date"] >= window_start)
            & (pairs_df["observation_date"] <= d)
            & (pairs_df["exit_date"] <= d)
        )
        window_data = pairs_df[mask]

        n_obs = len(window_data)
        if n_obs < min_periods:
            ic_history.append(float("nan"))
            rows.append(
                {
                    "observation_date": d,
                    "ic": float("nan"),
                    "ic_std": float("nan"),
                    "n_observations": n_obs,
                    "exit_ic": float("nan"),
                    "exit_slope": float("nan"),
                }
            )
            continue

        # Bug #26 fix: guard constant input to avoid ConstantInputWarning
        entry_vals = window_data["entry_div"].values
        conv_vals = window_data["convergence"].values
        if np.ptp(entry_vals) == 0.0 or np.ptp(conv_vals) == 0.0:
            ic = float("nan")
        else:
            corr, _ = stats.spearmanr(entry_vals, conv_vals)
            ic = float(corr) if not np.isnan(corr) else float("nan")
        ic_history.append(ic)

        # Non-mechanical IC / slope on the same point-in-time window.
        exit_vals = window_data["exit_div"].values
        if np.ptp(entry_vals) == 0.0 or np.ptp(exit_vals) == 0.0:
            exit_ic = float("nan")
        else:
            exit_corr, _ = stats.spearmanr(entry_vals, exit_vals)
            exit_ic = float(exit_corr) if not np.isnan(exit_corr) else float("nan")
        if np.ptp(entry_vals) == 0.0:
            exit_slope = float("nan")
        else:
            exit_slope = float(np.polyfit(entry_vals, exit_vals, 1)[0])

        recent_ics = [v for v in ic_history[-window:] if not np.isnan(v)]
        ic_std = (
            float(np.std(recent_ics, ddof=1)) if len(recent_ics) > 1 else float("nan")
        )

        rows.append(
            {
                "observation_date": d,
                "ic": ic,
                "ic_std": ic_std,
                "n_observations": n_obs,
                "exit_ic": exit_ic,
                "exit_slope": exit_slope,
            }
        )

    result = pd.DataFrame(rows)
    result["observation_date"] = pd.to_datetime(result["observation_date"])
    return result


def _mechanical_ic_permutation_pvalue(
    entry: np.ndarray,
    exit_: np.ndarray,
    observed_ic: float,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """One-sided permutation p-value of the mechanical IC.

    Null: |exit| is unrelated to |entry|. Shuffling |exit| across cohorts keeps
    the mechanical ``|entry| - |exit|`` construction, so the null distribution
    of Spearman(|entry|, |entry| - |exit|) is centred well above zero; the
    observed IC is significant only if it exceeds that mechanical baseline.
    Returns ``(1 + #{null >= observed}) / (1 + n_valid)``; NaN if undefined.
    """
    if np.isnan(observed_ic) or np.ptp(entry) == 0.0:
        return float("nan")
    null_ics: list[float] = []
    for _ in range(n_permutations):
        conv = entry - rng.permutation(exit_)
        if np.ptp(conv) == 0.0:
            continue
        corr, _ = stats.spearmanr(entry, conv)
        if not np.isnan(corr):
            null_ics.append(float(corr))
    if not null_ics:
        return float("nan")
    null = np.asarray(null_ics)
    return float((1 + np.sum(null >= observed_ic)) / (1 + len(null)))


def predictive_power_by_horizon(
    panel: DivergencePanel,
    horizons: list[int] | None = None,
    significance: float = 0.05,
    permutation_null: bool = False,
    n_permutations: int = 1000,
    random_state: int | None = None,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Compute IC (Information Coefficient) decay by horizon.

    For each entry horizon h, computes the Spearman rank correlation between
    divergence at horizon h and subsequent convergence to settlement. This
    reveals at which horizon divergence is most predictive — analogous to
    IC decay in factor analysis.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    horizons : list[int], optional
        Entry horizons to test (default: [1, 2, 3, 4, 5, 6])
    significance : float, default 0.05
        Significance threshold
    permutation_null : bool, default False
        Opt-in. When True, also test the mechanical IC against a permutation
        null in which ``|exit|`` is shuffled across cohorts (breaking any
        entry/exit link while keeping the mechanical ``|entry| - |exit|``
        construction) and add ``perm_pvalue`` / ``perm_significant`` columns.
        Existing columns (``ic``, ``ic_pvalue``, ``significant``,
        ``conclusion``) are unchanged.
    n_permutations : int, default 1000
        Number of permutations when ``permutation_null=True``.
    random_state : int, optional
        Seed for the permutation null (reproducible p-values).
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - horizon: int
        - ic: float (Spearman(|entry|, |entry| - |exit|); the mechanical IC,
          unchanged for backward compatibility)
        - ic_pvalue: float (parametric Spearman p-value of ``ic``)
        - significant: bool (``ic_pvalue < significance``)
        - n_obs: int
        - conclusion: str ("PREDICTIVE" | "NOT_PREDICTIVE" | "INCONCLUSIVE")
        - mechanical_ic: float (identical to ``ic``; explicit name)
        - exit_ic: float (Spearman(|entry|, |exit|), the non-mechanical IC:
          negative means larger entries end with *smaller* exits)
        - exit_slope: float (OLS slope of |exit| on |entry|; < 1 means
          shrinkage, ~1 means divergence persists)
        - adjusted_p, fdr_significant: Benjamini-Hochberg across horizons
        - perm_pvalue, perm_significant: only when ``permutation_null=True``

    Notes
    -----
    IC correlates entry magnitude with convergence (``|entry| - |exit|``), which
    mechanically contains the entry term and is therefore biased upward
    (regression to the mean). This function is a descriptive *decay-shape*
    diagnostic; for a bias-corrected significance verdict use
    :func:`test_predictive_power`, which compares against a permutation null.
    Benjamini-Hochberg FDR correction is applied across horizons
    (``adjusted_p`` / ``fdr_significant`` columns) to control multiplicity.

    Examples
    --------
    >>> ic_decay = predictive_power_by_horizon(panel)
    >>> ic_decay[["horizon", "ic", "ic_pvalue", "significant", "n_obs", "conclusion"]]
       horizon    ic  ic_pvalue  significant  n_obs    conclusion
    0        1   NaN        NaN        False     48  INCONCLUSIVE
    1        2  0.28      0.015         True     45    PREDICTIVE

    At ``horizon == 1`` the entry *is* the exit, so convergence is identically
    zero and the IC is undefined (NaN, INCONCLUSIVE) by construction.
    """
    panel = _apply_as_of(panel, as_of)
    if horizons is None:
        horizons = [1, 2, 3, 4, 5, 6]
    if permutation_null and n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    rng = np.random.default_rng(random_state)
    cohorts = panel.as_cohorts()

    rows = []
    for h in horizons:
        entry_divs: list[float] = []
        exit_divs: list[float] = []
        convergence_amounts: list[float] = []

        for cohort in cohorts:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue
            exit_div = cohort.divergence_at_horizon(1)
            if exit_div is None:
                continue
            entry_divs.append(abs(float(entry_div)))
            exit_divs.append(abs(float(exit_div)))
            convergence_amounts.append(abs(float(entry_div)) - abs(float(exit_div)))

        n_obs = len(entry_divs)
        if n_obs < 3:
            row = {
                "horizon": h,
                "ic": float("nan"),
                "ic_pvalue": float("nan"),
                "significant": False,
                "n_obs": n_obs,
                "conclusion": "INCONCLUSIVE",
                "mechanical_ic": float("nan"),
                "exit_ic": float("nan"),
                "exit_slope": float("nan"),
            }
            if permutation_null:
                row["perm_pvalue"] = float("nan")
                row["perm_significant"] = False
            rows.append(row)
            continue

        entry_arr = np.asarray(entry_divs, dtype=float)
        exit_arr = np.asarray(exit_divs, dtype=float)
        # Non-mechanical IC: Spearman(|entry|, |exit|) and the OLS slope of
        # |exit| on |entry|. Neither contains the entry term on both sides.
        if np.ptp(entry_arr) == 0.0 or np.ptp(exit_arr) == 0.0:
            exit_ic = float("nan")
        else:
            exit_corr, _ = stats.spearmanr(entry_arr, exit_arr)
            exit_ic = float(exit_corr) if not np.isnan(exit_corr) else float("nan")
        if np.ptp(entry_arr) == 0.0:
            exit_slope = float("nan")
        else:
            exit_slope = float(np.polyfit(entry_arr, exit_arr, 1)[0])

        # Same constant-input guard as rolling_predictive_power: at horizon 1
        # the convergence series is identically 0, and scipy would emit a
        # ConstantInputWarning. Report NaN directly instead.
        if np.ptp(entry_divs) == 0.0 or np.ptp(convergence_amounts) == 0.0:
            corr, pval = float("nan"), float("nan")
        else:
            corr, pval = stats.spearmanr(entry_divs, convergence_amounts)
        ic = float(corr) if not np.isnan(corr) else float("nan")
        ic_pvalue = float(pval) if not np.isnan(pval) else float("nan")
        significant = (not np.isnan(ic_pvalue)) and (ic_pvalue < significance)

        if significant and not np.isnan(ic) and ic > 0:
            conclusion = "PREDICTIVE"
        elif significant and not np.isnan(ic) and ic <= 0:
            conclusion = "NOT_PREDICTIVE"
        else:
            conclusion = "INCONCLUSIVE"

        row = {
            "horizon": h,
            "ic": ic,
            "ic_pvalue": ic_pvalue,
            "significant": significant,
            "n_obs": n_obs,
            "conclusion": conclusion,
            "mechanical_ic": ic,
            "exit_ic": exit_ic,
            "exit_slope": exit_slope,
        }
        if permutation_null:
            perm_p = _mechanical_ic_permutation_pvalue(
                entry_arr, exit_arr, ic, n_permutations, rng
            )
            row["perm_pvalue"] = perm_p
            row["perm_significant"] = (not np.isnan(perm_p)) and (perm_p < significance)
        rows.append(row)

    df = pd.DataFrame(rows)

    # FDR correction (Benjamini-Hochberg) across horizons
    if len(df) > 0:
        from statsmodels.stats.multitest import multipletests

        raw_pvals = df["ic_pvalue"].values
        valid_mask = ~np.isnan(raw_pvals)
        adjusted = np.full(len(raw_pvals), float("nan"))
        fdr_sig = np.zeros(len(raw_pvals), dtype=bool)
        if valid_mask.sum() > 1:
            _, adj_p, _, _ = multipletests(raw_pvals[valid_mask], method="fdr_bh")
            adjusted[valid_mask] = adj_p
            fdr_sig[valid_mask] = adj_p < significance
        elif valid_mask.sum() == 1:
            adjusted[valid_mask] = raw_pvals[valid_mask]
            fdr_sig[valid_mask] = raw_pvals[valid_mask] < significance
        df["adjusted_p"] = adjusted
        df["fdr_significant"] = fdr_sig

        # Keep the historical column prefix; additive columns come last.
        legacy = [
            "horizon",
            "ic",
            "ic_pvalue",
            "significant",
            "n_obs",
            "conclusion",
            "adjusted_p",
            "fdr_significant",
        ]
        df = df[legacy + [c for c in df.columns if c not in legacy]]

    return df


def signal_rank_autocorrelation(
    panel: DivergencePanel,
    lags: list[int] | None = None,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Compute signal rank autocorrelation at specified lags.

    Measures how much the rank ordering of divergence across target periods
    persists from one observation period to the next. High autocorrelation
    means the signal is slow-moving (low turnover); low means the ranking
    changes rapidly.

    Inference improvement (#14)
    ---------------------------
    Each per-lag mean autocorrelation is now accompanied by a HAC-derived
    p-value (two-sided H0: mean Fisher-z autocorrelation = 0).  The p-value is
    based on an intercept-only regression of the per-pair Fisher-z correlations
    with Newey-West standard errors, which accounts for the autocorrelation
    induced by overlapping date pairs.  The Newey-West lag truncation uses
    :func:`~py_signals.analysis.inference.auto_maxlags`.  The output
    DataFrame gains a ``p_value`` column.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    lags : list[int], optional
        Lags to compute (default: [1, 2, 3, 6])
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - lag: int (lag in months)
        - autocorrelation: float (mean Spearman rank autocorrelation)
        - p_value: float (HAC two-sided p-value for H0: mean autocorrelation = 0)
        - n_pairs: int (number of date pairs used)
        - interpretation: str ("HIGH" | "MODERATE" | "LOW")

        A panel with more than one ``group`` returns those columns once per
        series, with ``group`` in front. One group, or no ``group`` column,
        keeps this shape.

    Notes
    -----
    Interpretation thresholds:
    - |autocorr| >= 0.7: "HIGH" — stable rankings, low turnover signal
    - 0.4 <= |autocorr| < 0.7: "MODERATE" — some persistence
    - |autocorr| < 0.4: "LOW" — rankings change rapidly

    Examples
    --------
    >>> autocorr = signal_rank_autocorrelation(panel, lags=[1, 2, 3])
    >>> autocorr
       lag  autocorrelation  p_value  n_pairs interpretation
    0    1             0.82    0.001       35           HIGH
    1    2             0.71    0.012       33           HIGH
    2    3             0.58    0.045       31       MODERATE
    """
    panel = _apply_as_of(panel, as_of)
    from py_signals.analysis.inference import auto_maxlags

    if lags is None:
        lags = [1, 2, 3, 6]

    df = panel.to_dataframe()

    if "divergence" not in df.columns or "target_period" not in df.columns:
        return pd.DataFrame(
            columns=["lag", "autocorrelation", "p_value", "n_pairs", "interpretation"]
        )

    if _has_multiple_groups(df):
        parts = []
        for group_name, sub in df.groupby("group", sort=True, dropna=False):
            part = signal_rank_autocorrelation(
                DivergencePanel(sub.reset_index(drop=True)), lags=lags
            )
            part.insert(0, "group", group_name)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    # Pivot: rows = observation_date, columns = target_period, values = divergence
    # Use mean divergence per (date, target_period) to handle duplicates
    pivot = (
        df.groupby(["observation_date", "target_period"])["divergence"]
        .mean()
        .unstack("target_period")
    )
    pivot.index = pd.to_datetime(pivot.index)
    pivot = pivot.sort_index()

    # Get sorted unique dates
    dates = pivot.index.tolist()

    rows = []
    for lag in lags:
        z_vals_list: list[float] = []
        n_pairs = 0

        for _i, d_t in enumerate(dates):
            # Find the date approximately `lag` months ahead
            target_date = d_t + pd.DateOffset(months=lag)
            # Find the closest date in our index within a tolerance window
            # (1 month tolerance to handle month-end / business day mismatches)
            tolerance = pd.Timedelta(days=31)
            candidates = [
                d
                for d in dates
                if abs((d - target_date).days) <= tolerance.days and d > d_t
            ]
            if not candidates:
                continue
            # Pick the closest candidate
            d_tl = min(candidates, key=lambda d: abs((d - target_date).days))

            row_t = pivot.loc[d_t].dropna()
            row_tl = pivot.loc[d_tl].dropna()

            # Intersect on common target_periods
            common = row_t.index.intersection(row_tl.index)
            if len(common) < 3:
                continue

            corr, _ = stats.spearmanr(
                row_t[common].values,
                row_tl[common].values,
            )
            if not np.isnan(corr):
                z_vals_list.append(float(np.arctanh(np.clip(corr, -0.9999, 0.9999))))
                n_pairs += 1

        if z_vals_list:
            z_arr = np.array(z_vals_list, dtype=float)
            # Fisher z → mean correlation
            autocorr = float(np.tanh(np.mean(z_arr)))
            # HAC p-value: intercept-only OLS of z-values on a constant (#14).
            # statsmodels OLS with a column of 1s (constant only) with HAC SE
            # gives a t-statistic and p-value for H0: mean(z) = 0, which is
            # H0: mean autocorrelation = 0 in Fisher-z space.
            try:
                import statsmodels.api as _sm

                X_const = np.ones((len(z_arr), 1), dtype=float)
                fit_int = _sm.OLS(z_arr, X_const).fit(
                    cov_type="HAC",
                    cov_kwds={
                        "maxlags": auto_maxlags(len(z_arr)),
                        "use_correction": True,
                    },
                )
                hac_p = float(fit_int.pvalues[0])
            except Exception:
                # Fallback: standard t-test on z-values (less conservative)
                _, hac_p = stats.ttest_1samp(z_arr, 0.0)
                hac_p = float(hac_p)
        else:
            autocorr = float("nan")
            hac_p = float("nan")

        abs_ac = abs(autocorr) if not np.isnan(autocorr) else 0.0
        if np.isnan(autocorr):
            interpretation = "LOW"
        elif abs_ac >= 0.7:
            interpretation = "HIGH"
        elif abs_ac >= 0.4:
            interpretation = "MODERATE"
        else:
            interpretation = "LOW"

        rows.append(
            {
                "lag": lag,
                "autocorrelation": autocorr,
                "p_value": hac_p,
                "n_pairs": n_pairs,
                "interpretation": interpretation,
            }
        )

    return pd.DataFrame(rows)


_PREDICTIVE_FAMILY = frozenset(
    {"cointegration", "predictive_power", "walk_forward", "hac_slope"}
)
_STABILITY_FAMILY = frozenset({"stability"})


def _test_family(name: str) -> str:
    return "stability" if name in _STABILITY_FAMILY else "predictive"


def test_hac_slope(
    panel: DivergencePanel,
    significance: float = 0.05,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationTestResult:
    """Overlapping-aware HAC slope test of |entry| vs subsequent convergence.

    Uses :func:`~py_signals.analysis.inference.hac_slope_test` on paired
    ``(|entry|, |entry| - |exit|)`` observations, one per complete cohort, where
    ``entry`` is the divergence at M+3 (M+2 when M+3 is absent) and ``exit`` the
    divergence at M+0. The standard errors are Newey-West, so serial
    correlation from overlapping cohorts is not treated as i.i.d.

    The regressor ``|entry|`` is part of the response, so the slope equals 1
    minus the slope of ``|exit|`` on ``|entry|``. When the exit gap is small and
    nearly constant that second slope is near 0 and the slope here is near 1
    whatever the signal does: a pass is largely mechanical. It does not regress
    the signed gap on the forward's later move; use ``signal_ic`` or
    ``test_predictive_power`` for that question.

    Parameters
    ----------
    panel : DivergencePanel
        Aligned panel.
    significance : float, default 0.05
        Significance level.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.
    """
    panel = _apply_as_of(panel, as_of)
    from py_signals.analysis.inference import hac_slope_test
    from py_signals.exceptions import ConfigurationError

    try:
        cohorts = panel.as_cohorts().filter_complete()
    except Exception as e:
        return ValidationTestResult(
            test_name="hac_slope",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
            family="predictive",
        )

    xs: list[float] = []
    ys: list[float] = []
    for cohort in cohorts:
        entry = cohort.divergence_at_horizon(3)
        if entry is None:
            entry = cohort.divergence_at_horizon(2)
        exit_div = cohort.divergence_at_horizon(0)
        if entry is None or exit_div is None:
            continue
        xs.append(abs(entry))
        ys.append(abs(entry) - abs(exit_div))

    if len(xs) < 8:
        return ValidationTestResult(
            test_name="hac_slope",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"n": len(xs), "error": "insufficient paired observations"},
            family="predictive",
        )

    try:
        hac = hac_slope_test(np.asarray(xs), np.asarray(ys))
    except (InsufficientDataError, ConfigurationError) as e:
        return ValidationTestResult(
            test_name="hac_slope",
            statistic=0.0,
            p_value=1.0,
            conclusion=TestConclusion.INCONCLUSIVE,
            details={"error": str(e)},
            family="predictive",
        )

    p_value = float(hac["p_value"])
    slope = float(hac["slope"])
    if p_value < significance and slope > 0:
        conclusion = TestConclusion.PASS
    elif p_value < significance:
        conclusion = TestConclusion.FAIL
    else:
        conclusion = TestConclusion.INCONCLUSIVE

    return ValidationTestResult(
        test_name="hac_slope",
        statistic=slope,
        p_value=p_value,
        conclusion=conclusion,
        details={
            "inference": "newey_west_hac",
            "hac_se": float(hac["hac_se"]),
            "t_stat": float(hac["t_stat"]),
            "maxlags": int(hac["maxlags"]),
            "n": int(hac["n"]),
        },
        family="predictive",
    )


test_hac_slope.__test__ = False  # source verb; alias on import in tests


def validate_signal(
    panel: DivergencePanel,
    tests: list[str] | None = None,
    significance: float = 0.05,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ValidationResult:
    """
    Run full validation suite on divergence signals.

    Executes a battery of statistical tests to validate whether
    divergence signals have genuine predictive power.

    FDR correction (#5)
    --------------------
    Benjamini-Hochberg FDR correction is applied **within hypothesis families**
    (predictive: cointegration / predictive_power / walk_forward / hac_slope;
    stability: the level-CUSUM test). Mixing opposite orientations in one
    FDR family is not valid.  The overall verdict uses the predictive family
    only.  Each ``ValidationTestResult`` stores ``fdr_pvalue``,
    ``fdr_conclusion``, ``raw_conclusion``, and ``family``.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    tests : list[str], optional
        Tests to run. Default: the four original tests.
        Options: "cointegration", "predictive_power", "stability",
        "walk_forward", "hac_slope"
    significance : float, default 0.05
        Significance level for all tests (applied to FDR-adjusted p-values)
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ValidationResult
        Complete validation results.  ``summary_stats["fdr_adjusted_pvalues"]``
        contains the BH-adjusted p-values keyed by test name.

    Examples
    --------
    >>> from py_signals.analysis import validate_signal
    >>> result = validate_signal(panel)
    >>> print(result.summary())
    >>> print(result.summary_stats["fdr_adjusted_pvalues"])
    >>> if result.overall_verdict == OverallVerdict.VALID:
    ...     print("Signal is statistically valid!")
    """
    panel = _apply_as_of(panel, as_of)
    from statsmodels.stats.multitest import multipletests

    from py_signals.core.divergence_panel import DivergencePanel

    if not isinstance(panel, DivergencePanel):
        raise TypeError(f"Expected DivergencePanel, got {type(panel).__name__}")

    # Default to all tests
    if tests is None:
        tests = ["cointegration", "predictive_power", "stability", "walk_forward"]

    # Run tests
    test_results: list[ValidationTestResult] = []

    for test_name in tests:
        if test_name == "cointegration":
            result = test_cointegration(panel, significance=significance)
        elif test_name == "predictive_power":
            result = test_predictive_power(panel, significance=significance)
        elif test_name == "stability":
            result = test_stability(panel, significance=significance)
        elif test_name == "walk_forward":
            result = walk_forward_test(panel, significance=significance)
        elif test_name == "hac_slope":
            result = test_hac_slope(panel, significance=significance)
        else:
            continue

        test_results.append(result)

    # FDR correction *within* hypothesis families. Stability (H0: no break)
    # must not share a BH family with the predictive tests (H0: no signal).
    fdr_adjusted = np.ones(len(test_results), dtype=float)
    families = [_test_family(r.test_name) for r in test_results]
    for family in set(families):
        idx = [i for i, f in enumerate(families) if f == family]
        pvals = []
        for i in idx:
            if test_results[i].conclusion == TestConclusion.INCONCLUSIVE:
                pvals.append(1.0)
            else:
                pvals.append(float(test_results[i].p_value))
        if len(pvals) > 1:
            _, adj_p, _, _ = multipletests(pvals, method="fdr_bh")
        else:
            adj_p = np.asarray(pvals, dtype=float)
        for j, i in enumerate(idx):
            fdr_adjusted[i] = float(adj_p[j])

    fdr_adj_dict = {
        r.test_name: float(fdr_adjusted[i]) for i, r in enumerate(test_results)
    }

    fdr_conclusions: list[TestConclusion] = []
    for i, r in enumerate(test_results):
        if r.conclusion == TestConclusion.INCONCLUSIVE:
            fdr_conclusions.append(TestConclusion.INCONCLUSIVE)
        else:
            adj = float(fdr_adjusted[i])
            if r.test_name == "stability":
                if adj >= significance:
                    fdr_conclusions.append(TestConclusion.PASS)
                elif adj >= 0.01:
                    fdr_conclusions.append(TestConclusion.INCONCLUSIVE)
                else:
                    fdr_conclusions.append(TestConclusion.FAIL)
            else:
                if adj < significance and r.statistic != 0.0:
                    if r.conclusion == TestConclusion.PASS:
                        fdr_conclusions.append(TestConclusion.PASS)
                    else:
                        fdr_conclusions.append(TestConclusion.FAIL)
                else:
                    fdr_conclusions.append(TestConclusion.FAIL)

    rewritten: list[ValidationTestResult] = []
    for i, r in enumerate(test_results):
        rewritten.append(
            ValidationTestResult(
                test_name=r.test_name,
                statistic=r.statistic,
                p_value=r.p_value,
                conclusion=r.conclusion,
                details=r.details,
                fdr_pvalue=float(fdr_adjusted[i]),
                fdr_conclusion=fdr_conclusions[i],
                raw_conclusion=r.conclusion,
                family=families[i],
            )
        )
    test_results = rewritten

    predictive = [
        (r, fdr_conclusions[i])
        for i, r in enumerate(test_results)
        if r.family == "predictive"
    ]
    stability_rows = [
        (r, fdr_conclusions[i])
        for i, r in enumerate(test_results)
        if r.family == "stability"
    ]

    pred_pass = sum(1 for _, c in predictive if c == TestConclusion.PASS)
    pred_total = len(predictive) if predictive else len(test_results)
    n_pass = pred_pass
    n_total = pred_total if pred_total else len(test_results)

    critical_pass = all(
        c == TestConclusion.PASS
        for r, c in predictive
        if r.test_name in ["cointegration", "predictive_power"]
    )
    if not predictive:
        critical_pass = False

    if n_total == 0:
        verdict = OverallVerdict.INVALID
        confidence = ValidationConfidence.LOW
    elif n_pass == n_total:
        verdict = OverallVerdict.VALID
        confidence = ValidationConfidence.HIGH
    elif critical_pass and n_pass >= n_total // 2:
        verdict = OverallVerdict.VALID
        confidence = ValidationConfidence.MODERATE
    elif n_pass >= n_total // 2:
        verdict = OverallVerdict.MARGINAL
        confidence = ValidationConfidence.MODERATE
    elif n_pass > 0:
        verdict = OverallVerdict.MARGINAL
        confidence = ValidationConfidence.LOW
    else:
        verdict = OverallVerdict.INVALID
        confidence = ValidationConfidence.LOW

    if stability_rows:
        stab_c = stability_rows[0][1]
        if stab_c == TestConclusion.PASS:
            stability_verdict = "stable"
        elif stab_c == TestConclusion.FAIL:
            stability_verdict = "break"
        else:
            stability_verdict = "inconclusive"
    else:
        stability_verdict = None

    summary_stats = {
        "tests_run": len(test_results),
        "tests_passed": sum(1 for c in fdr_conclusions if c == TestConclusion.PASS),
        "tests_failed": sum(1 for c in fdr_conclusions if c == TestConclusion.FAIL),
        "pass_rate": (
            sum(1 for c in fdr_conclusions if c == TestConclusion.PASS)
            / len(test_results)
            if test_results
            else 0.0
        ),
        "fdr_adjusted_pvalues": fdr_adj_dict,
        "fdr_families": {
            r.test_name: r.family for r in test_results if r.family is not None
        },
        "stability_verdict": stability_verdict,
        "predictive_verdict": verdict.value,
    }

    return ValidationResult(
        test_results=test_results,
        overall_verdict=verdict,
        confidence=confidence,
        summary_stats=summary_stats,
    )


def signal_divergence_autocorrelation(
    panel: DivergencePanel,
    lags: int = 6,
    horizon: int | None = None,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Measure time-series autocorrelation of divergence values.

    Computes autocorrelation of divergence at successive lags.  The
    significance p-value is now computed via the **stationary block bootstrap**
    rather than the naive Pearson i.i.d. p-value, which was anti-conservative
    for overlapping-window series (#14).  The old Pearson p-value is retained
    as ``pearson_p_value`` for reference.  Positive autocorrelation indicates
    momentum (divergence persists); negative indicates mean reversion.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence observations.
    lags : int, optional
        Number of lags to compute. Default 6.
    horizon : int or None, optional
        If provided, restrict analysis to this specific relative horizon.
        If None, uses all horizons pooled by observation date.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        Columns:
        - lag: int
        - autocorrelation: float (Pearson correlation)
        - p_value: float (block-bootstrap two-sided p-value, H0: autocorr = 0)
        - pearson_p_value: float (naive i.i.d. Pearson p-value, for reference)
        - significant: bool (p_value < 0.05 using block-bootstrap p-value)

        A panel with more than one ``group`` returns those columns once per
        series, with ``group`` in front. One group, or no ``group`` column,
        keeps this shape. The daily mean is taken inside the series.

    Raises
    ------
    InsufficientDataError
        If fewer than lags + 5 observations are available.

    Examples
    --------
    >>> ac = signal_divergence_autocorrelation(panel, lags=6)
    >>> print(ac)
       lag  autocorrelation  p_value  pearson_p_value  significant
    0    1         0.72       0.015            0.001         True
    1    2         0.51       0.048            0.012         True
    ...
    """
    panel = _apply_as_of(panel, as_of)
    from py_signals.analysis.inference import stationary_block_bootstrap

    df = panel.to_dataframe()

    if horizon is not None:
        df = df[df["relative_horizon"] == horizon]

    if _has_multiple_groups(df):
        parts = []
        for group_name, sub in df.groupby("group", sort=True, dropna=False):
            part = signal_divergence_autocorrelation(
                DivergencePanel(sub.reset_index(drop=True)),
                lags=lags,
                horizon=None,
            )
            part.insert(0, "group", group_name)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    # Aggregate by observation_date (mean divergence across horizons per date)
    series = df.groupby("observation_date")["divergence"].mean().sort_index()

    if len(series) < lags + 5:
        raise InsufficientDataError(
            f"Need at least {lags + 5} observation dates, got {len(series)}."
        )

    series_vals = series.values

    records = []
    for lag in range(1, lags + 1):
        x = series_vals[:-lag]
        y = series_vals[lag:]
        if len(x) < 3:
            continue

        corr, pearson_p = stats.pearsonr(x, y)
        corr = float(corr)
        pearson_p = float(pearson_p)

        # Block-bootstrap p-value (#14)
        # The x / y series are derived from overlapping windows of the same
        # divergence series; the naive Pearson p-value assumes i.i.d. and is
        # anti-conservative.  We bootstrap the full divergence series and
        # recompute the lag-k Pearson correlation to build a null distribution.
        try:
            n_full = len(series_vals)
            block_len = max(1, round(n_full ** (1.0 / 3.0)))
            # Capture `lag` in a closure-safe way
            _lag_k = lag

            def _lag_k_corr(arr: np.ndarray, _k: int = _lag_k) -> float:
                a = arr[:-_k]
                b = arr[_k:]
                if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
                    return 0.0
                return float(np.corrcoef(a, b)[0, 1])

            boot_dist = stationary_block_bootstrap(
                series_vals,
                _lag_k_corr,
                n_resamples=2000,
                block_length=block_len,
                rng=lag,  # seed varies by lag for reproducibility
            )
            observed = corr
            # Recentre on 0 (null: autocorr = 0)
            recentred = boot_dist - float(np.mean(boot_dist))
            boot_p = float(
                (np.sum(np.abs(recentred) >= abs(observed)) + 1) / (len(boot_dist) + 1)
            )
        except Exception:
            # Fallback to Pearson p-value on failure
            boot_p = pearson_p

        records.append(
            {
                "lag": lag,
                "autocorrelation": round(corr, 4),
                "p_value": round(boot_p, 4),
                "pearson_p_value": round(pearson_p, 4),
                "significant": boot_p < 0.05,
            }
        )

    return pd.DataFrame(records)


# These are statistical tests, not pytest tests: stop pytest collecting them
# when a test module imports them by name.
for _fn in (test_cointegration, test_predictive_power, test_stability, test_hac_slope):
    _fn.__test__ = False
del _fn
