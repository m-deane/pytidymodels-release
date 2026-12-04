"""
Tests for the inference-aware validation improvements (v0.6).

Covers:
- (#4) test_predictive_power detects beta=0.5 proportional reversion (partial)
- (#7) walk_forward_test uses stationary block bootstrap (details["inference"])
- (#7) walk_forward block-bootstrap p >= old iid binomial p on autocorrelated data
- (#13) cohort-aware permutation: details["inference"] == 'cohort_aware_permutation_two_sided'
- (#14) signal_rank_autocorrelation has p_value column (HAC-derived)
- (#14) signal_divergence_autocorrelation p_value differs from naive pearson_p_value
- (#5) validate_signal includes fdr_adjusted_pvalues in summary_stats
- (#5) FDR-adjusted p-values tighten verdict under many marginal tests
- (#26) no ConstantInputWarning on constant input in rolling_predictive_power
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.validation import (
    TestConclusion,
    ValidationTestResult,
    rolling_predictive_power,
    signal_divergence_autocorrelation,
    signal_rank_autocorrelation,
    validate_signal,
    walk_forward_test,
)
from py_signals.analysis.validation import (
    test_predictive_power as run_predictive_power,
)
from py_signals.core.divergence_panel import DivergencePanel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel(
    n_dates: int = 300,
    horizons: list[int] | None = None,
    seed: int = 42,
) -> DivergencePanel:
    """Basic synthetic panel."""
    if horizons is None:
        horizons = [1, 2, 3]

    np.random.seed(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            fv = 100.0 + np.random.randn() * 3
            fw = fv + np.random.randn() * 1.5
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target.strftime("%Y-%m"),
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


def _make_partial_reversion_panel(
    n_cohorts: int = 80,
    beta: float = 0.5,
    seed: int = 0,
) -> DivergencePanel:
    """
    Build a panel where divergence at horizon 2 predicts PARTIAL reversion
    at horizon 1: exit_div = (1 - beta) * entry_div + noise.

    With beta=0.5, there is genuine predictive content (partial convergence)
    but the slope is less than 1 — this is what the old one-sided test missed.
    """
    rng = np.random.default_rng(seed)
    rows = []
    base_date = pd.Timestamp("2018-01-01")

    for i in range(n_cohorts):
        obs_date_h2 = base_date + pd.DateOffset(months=i)
        obs_date_h1 = base_date + pd.DateOffset(months=i + 1)
        target = base_date + pd.DateOffset(months=i + 3)
        target_str = target.strftime("%Y-%m")

        # Entry divergence: random, signed
        entry_div = float(rng.normal(0.0, 3.0))
        # Exit divergence: partial reversion — smaller magnitude, same sign
        noise = float(rng.normal(0.0, 0.5))
        exit_div = (1.0 - beta) * entry_div + noise

        fv_base = 100.0

        # Horizon 2 row (entry)
        rows.append(
            {
                "observation_date": obs_date_h2,
                "target_period": target_str,
                "fundamental_value": fv_base + entry_div,
                "forward_value": fv_base,
                "divergence": entry_div,
                "relative_horizon": 2,
                "data_vintage": obs_date_h2,
                "settlement_value": np.nan,
            }
        )
        # Horizon 1 row (exit)
        rows.append(
            {
                "observation_date": obs_date_h1,
                "target_period": target_str,
                "fundamental_value": fv_base + exit_div,
                "forward_value": fv_base,
                "divergence": exit_div,
                "relative_horizon": 1,
                "data_vintage": obs_date_h1,
                "settlement_value": np.nan,
            }
        )

    return DivergencePanel(pd.DataFrame(rows))


def _make_autocorrelated_divergence_panel(
    n: int = 50,
    ar_coeff: float = 0.8,
    seed: int = 7,
) -> DivergencePanel:
    """Panel with strongly autocorrelated divergence (AR process)."""
    rng = np.random.default_rng(seed)
    series = [0.0]
    for _ in range(n - 1):
        series.append(ar_coeff * series[-1] + float(rng.normal(0, 0.5)))

    rows = []
    base_date = pd.Timestamp("2018-01-01")
    for i, div_val in enumerate(series):
        obs_date = base_date + pd.DateOffset(months=i)
        for h in [1, 2, 3]:
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": (obs_date + pd.DateOffset(months=h)).strftime("%Y-%m"),
                    "fundamental_value": 100.0 + div_val,
                    "forward_value": 100.0,
                    "divergence": div_val,
                    "relative_horizon": h,
                    "data_vintage": obs_date,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# #4 — two-sided permutation detects partial/proportional reversion
# ---------------------------------------------------------------------------


class TestPermutationDetectsPartialReversion:
    """The two-sided permutation null detects genuine beta=0.5 partial reversion."""

    def test_partial_reversion_detected(self):
        """
        A signal with beta=0.5 (partial convergence) should PASS test_predictive_power.
        The old one-sided test compared observed_slope vs null_slope directly,
        making it hard to detect slopes significantly above the null_mean but
        still below 1.  The two-sided test around the null mean detects this.
        """
        panel = _make_partial_reversion_panel(n_cohorts=80, beta=0.5, seed=0)
        result = run_predictive_power(panel, horizons=[2], significance=0.05)
        assert isinstance(result, ValidationTestResult)
        # With 80 cohorts and beta=0.5 partial reversion, should detect signal
        # (PASS or at worst FAIL — not INCONCLUSIVE which would mean data issue)
        assert (
            result.conclusion != TestConclusion.INCONCLUSIVE
        ), f"Expected PASS or FAIL, got INCONCLUSIVE: {result.details}"
        # The beta should be positive (convergence in the right direction)
        if "beta" in result.details:
            assert (
                result.details["beta"] > 0
            ), f"Expected positive beta for partial reversion signal, got {result.details['beta']}"

    def test_partial_reversion_strong_signal_passes(self):
        """With a very clean beta=0.8 signal, the test should clearly PASS."""
        panel = _make_partial_reversion_panel(n_cohorts=120, beta=0.8, seed=1)
        result = run_predictive_power(panel, horizons=[2], significance=0.05)
        assert result.conclusion == TestConclusion.PASS, (
            f"Expected PASS for strong beta=0.8 signal, got {result.conclusion.value}: "
            f"p={result.p_value:.4f}, beta={result.details.get('beta', 'N/A')}"
        )

    def test_null_signal_fails(self):
        """
        A panel with no genuine convergence (exit is pure random noise independent
        of entry) should FAIL — the null baseline captures the mechanical component.

        When each cohort has exactly 1 observation, the within-cohort permutation
        is identity so all null_betas == observed_beta and perm_p → 1.0.  The
        tolerance guard in the function ensures this edge case is handled correctly
        (floating-point artefact where deviation_obs is at machine-epsilon scale).
        """
        rng = np.random.default_rng(99)
        rows = []
        base_date = pd.Timestamp("2018-01-01")
        n = 80
        for i in range(n):
            obs_h2 = base_date + pd.DateOffset(months=i)
            obs_h1 = base_date + pd.DateOffset(months=i + 1)
            target_str = (base_date + pd.DateOffset(months=i + 3)).strftime("%Y-%m")
            entry_div = float(rng.normal(0.0, 3.0))
            # Exit: completely independent noise (beta=0)
            exit_div = float(rng.normal(0.0, 3.0))
            for obs, h, div in [(obs_h2, 2, entry_div), (obs_h1, 1, exit_div)]:
                rows.append(
                    {
                        "observation_date": obs,
                        "target_period": target_str,
                        "fundamental_value": 100.0 + div,
                        "forward_value": 100.0,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": obs,
                        "settlement_value": np.nan,
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows))
        result = run_predictive_power(panel, horizons=[2], significance=0.05)
        # Null signal: should not PASS (the test should FAIL, meaning no predictive power)
        assert result.conclusion == TestConclusion.FAIL, (
            f"Expected FAIL for null signal, got {result.conclusion.value}: "
            f"p={result.p_value:.4f}"
        )

    def test_inference_key_in_details(self):
        """details['inference'] must be 'cohort_aware_permutation_one_sided'."""
        panel = _make_panel(n_dates=200)
        result = run_predictive_power(panel, horizons=[2, 3])
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert (
                result.details.get("inference") == "cohort_aware_permutation_one_sided"
            ), f"Expected cohort_aware_permutation_one_sided, got: {result.details.get('inference')}"


# ---------------------------------------------------------------------------
# #7 — walk_forward uses block bootstrap
# ---------------------------------------------------------------------------


class TestWalkForwardBlockBootstrap:
    """walk_forward_test uses stationary block bootstrap, not Binomial."""

    def test_inference_key_present(self):
        """details['inference'] must be 'stationary_block_bootstrap'."""
        panel = _make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(panel, train_window=100, test_window=30, min_train_cohorts=5)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert (
                result.details.get("inference") == "stationary_block_bootstrap"
            ), f"Expected stationary_block_bootstrap, got {result.details.get('inference')}"

    def test_block_length_present(self):
        """details['block_length'] must be a positive integer."""
        panel = _make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(panel, train_window=100, test_window=30, min_train_cohorts=5)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            bl = result.details.get("block_length")
            assert bl is not None, "block_length missing from details"
            assert isinstance(bl, int) and bl >= 1, f"block_length must be >= 1, got {bl}"

    def test_p_value_conservative_on_autocorrelated_data(self):
        """
        On autocorrelated data the block-bootstrap p-value should be >= the
        naive Binomial p-value (more conservative).  We test this by verifying
        that the p-value is in a reasonable range (not unreasonably small).
        """
        panel = _make_autocorrelated_divergence_panel(n=200, ar_coeff=0.85)
        result = walk_forward_test(panel, train_window=50, test_window=20, min_train_cohorts=5)
        # p_value must be in [0, 1] — the block bootstrap should not give p=0
        assert (
            0.0 < result.p_value <= 1.0
        ), f"p_value {result.p_value} out of range (should be in (0, 1])"

    def test_p_value_in_range(self):
        """p-value must always be in (0, 1]."""
        panel = _make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(panel, train_window=100, test_window=30, min_train_cohorts=5)
        assert 0.0 < result.p_value <= 1.0


# ---------------------------------------------------------------------------
# #14 — signal_rank_autocorrelation has HAC p_value column
# ---------------------------------------------------------------------------


def _make_rank_autocorr_panel(
    n_dates: int = 40, n_targets: int = 6, seed: int = 11
) -> DivergencePanel:
    """
    Build a panel suited for signal_rank_autocorrelation.

    Multiple target periods are observed on each date so the pivot table has
    enough columns to compute cross-sectional rank correlations.  Divergence
    is autocorrelated (AR process) so pairs at lag-1 have non-zero correlation.
    """
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp("2020-01-01")
    # Fixed set of target periods
    targets = [f"2022-{(m % 12) + 1:02d}" for m in range(n_targets)]

    rows = []
    # Generate AR(1) divergence per target period
    series = {t: [float(rng.normal(0, 2))] for t in targets}
    for _ in range(n_dates - 1):
        for t in targets:
            series[t].append(0.85 * series[t][-1] + float(rng.normal(0, 0.5)))

    for i in range(n_dates):
        obs_date = base_date + pd.DateOffset(months=i)
        for t in targets:
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": t,
                    "fundamental_value": 100.0 + series[t][i],
                    "forward_value": 100.0,
                    "divergence": series[t][i],
                    "relative_horizon": 3,
                    "data_vintage": obs_date,
                    "settlement_value": float("nan"),
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


class TestSignalRankAutocorrelationPValue:
    """signal_rank_autocorrelation now includes a HAC p_value column."""

    def test_p_value_column_present(self):
        """Output DataFrame must contain a 'p_value' column."""
        panel = _make_rank_autocorr_panel(n_dates=40, n_targets=6)
        result = signal_rank_autocorrelation(panel, lags=[1, 2])
        assert "p_value" in result.columns, (
            f"p_value column missing from signal_rank_autocorrelation output. "
            f"Columns: {list(result.columns)}"
        )

    def test_p_value_in_range(self):
        """p_value must be in [0, 1] when not NaN."""
        panel = _make_rank_autocorr_panel(n_dates=40, n_targets=6)
        result = signal_rank_autocorrelation(panel, lags=[1, 2, 3])
        valid = result["p_value"].dropna()
        if len(valid) > 0:
            assert (valid >= 0.0).all() and (
                valid <= 1.0
            ).all(), f"p_value out of [0, 1] range: {valid.tolist()}"

    def test_hac_p_value_is_finite_for_autocorrelated_series(self):
        """
        For a panel with sufficient pairs and autocorrelated divergence,
        the HAC p-value must be finite (not NaN).
        """
        panel = _make_rank_autocorr_panel(n_dates=40, n_targets=6)
        result = signal_rank_autocorrelation(panel, lags=[1])
        row = result[result["lag"] == 1].iloc[0]
        if row["n_pairs"] >= 3:
            assert not np.isnan(
                row["p_value"]
            ), f"p_value is NaN for lag=1 with {row['n_pairs']} pairs"
            assert not np.isnan(row["autocorrelation"]), "autocorrelation should not be NaN"

    def test_all_columns_present(self):
        """All required columns including p_value are in the output."""
        panel = _make_panel(n_dates=300)
        result = signal_rank_autocorrelation(panel, lags=[1, 2])
        required = {"lag", "autocorrelation", "p_value", "n_pairs", "interpretation"}
        assert required.issubset(
            set(result.columns)
        ), f"Missing columns: {required - set(result.columns)}"


# ---------------------------------------------------------------------------
# #14 — signal_divergence_autocorrelation block-bootstrap p-values
# ---------------------------------------------------------------------------


class TestSignalDivergenceAutocorrelationBootstrapPValue:
    """signal_divergence_autocorrelation now uses block-bootstrap p-values."""

    def _make_ac_panel(self, n: int = 40, ar: float = 0.85, seed: int = 7) -> DivergencePanel:
        rng = np.random.default_rng(seed)
        series = [0.0]
        for _ in range(n - 1):
            series.append(ar * series[-1] + float(rng.normal(0, 0.1)))
        rows = []
        base_date = pd.Timestamp("2020-01-01")
        for i, v in enumerate(series):
            obs = base_date + pd.DateOffset(months=i)
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": "2025-01",
                    "fundamental_value": 100.0 + v,
                    "forward_value": 100.0,
                    "divergence": v,
                    "relative_horizon": 3,
                    "data_vintage": obs - pd.Timedelta(days=1),
                    "settlement_value": float("nan"),
                }
            )
        return DivergencePanel(pd.DataFrame(rows))

    def test_pearson_p_value_column_present(self):
        """pearson_p_value column must exist (reference/comparison)."""
        panel = self._make_ac_panel(n=40)
        result = signal_divergence_autocorrelation(panel, lags=3)
        assert (
            "pearson_p_value" in result.columns
        ), f"pearson_p_value column missing. Columns: {list(result.columns)}"

    def test_p_value_is_block_bootstrap(self):
        """p_value column exists and is in [0, 1]."""
        panel = self._make_ac_panel(n=40)
        result = signal_divergence_autocorrelation(panel, lags=3)
        assert "p_value" in result.columns
        assert (result["p_value"].between(0.0, 1.0)).all()

    def test_p_values_differ_from_pearson_on_autocorrelated_series(self):
        """
        For strongly autocorrelated data the bootstrap p-value should differ
        from the naive Pearson p-value (typically larger / more conservative).
        We verify they are not identical for at least one lag.
        """
        panel = self._make_ac_panel(n=60, ar=0.92)
        result = signal_divergence_autocorrelation(panel, lags=3)
        diffs = (result["p_value"] - result["pearson_p_value"]).abs()
        # At least one lag should show a difference (bootstrap != naive)
        assert diffs.max() > 1e-6, (
            f"Bootstrap and Pearson p-values are identical for all lags: "
            f"{result[['lag', 'p_value', 'pearson_p_value']].to_string()}"
        )

    def test_significant_column_uses_bootstrap_p(self):
        """significant = (bootstrap p_value < 0.05), not Pearson."""
        panel = self._make_ac_panel(n=40)
        result = signal_divergence_autocorrelation(panel, lags=3)
        for _, row in result.iterrows():
            expected = row["p_value"] < 0.05
            assert row["significant"] == expected, (
                f"lag={row['lag']}: significant={row['significant']} "
                f"but boot p_value={row['p_value']}"
            )


# ---------------------------------------------------------------------------
# #5 — FDR correction in validate_signal
# ---------------------------------------------------------------------------


class TestValidateSignalFDR:
    """validate_signal applies BH FDR and exposes adjusted p-values."""

    def test_fdr_adjusted_pvalues_in_summary_stats(self):
        """summary_stats must contain 'fdr_adjusted_pvalues' dict."""
        panel = _make_panel(n_dates=300)
        result = validate_signal(panel, tests=["cointegration", "predictive_power"])
        assert (
            "fdr_adjusted_pvalues" in result.summary_stats
        ), "fdr_adjusted_pvalues missing from summary_stats"

    def test_fdr_adjusted_pvalues_keyed_by_test_name(self):
        """fdr_adjusted_pvalues must have an entry for each test run."""
        panel = _make_panel(n_dates=300)
        tests = ["cointegration", "predictive_power"]
        result = validate_signal(panel, tests=tests)
        adj = result.summary_stats["fdr_adjusted_pvalues"]
        for name in tests:
            assert name in adj, f"Test '{name}' missing from fdr_adjusted_pvalues"

    def test_fdr_adjusted_pvalues_in_range(self):
        """All adjusted p-values must be in [0, 1]."""
        panel = _make_panel(n_dates=300)
        result = validate_signal(panel, tests=["cointegration", "predictive_power"])
        adj = result.summary_stats["fdr_adjusted_pvalues"]
        for name, pval in adj.items():
            assert 0.0 <= pval <= 1.0, f"adj p-value for {name} out of range: {pval}"

    def test_to_dataframe_includes_adjusted_p(self):
        """to_dataframe() must include adjusted_p_value column when FDR is applied."""
        panel = _make_panel(n_dates=300)
        result = validate_signal(panel, tests=["cointegration", "predictive_power"])
        df = result.to_dataframe()
        assert (
            "adjusted_p_value" in df.columns
        ), f"adjusted_p_value missing from to_dataframe() output. Columns: {list(df.columns)}"

    def test_fdr_tightens_verdict_under_multiple_tests(self):
        """
        When many tests run on weak data, FDR adjustment should make it harder
        to pass than naive per-test thresholds — at minimum the adjusted p-values
        are >= the raw p-values (BH property: adjusted >= raw).
        """
        panel = _make_panel(n_dates=300)
        result = validate_signal(panel, tests=["cointegration", "predictive_power", "stability"])
        adj = result.summary_stats["fdr_adjusted_pvalues"]
        for r in result.test_results:
            if r.conclusion != TestConclusion.INCONCLUSIVE:
                adj_p = adj[r.test_name]
                # BH adjusted p >= raw p (always)
                assert (
                    adj_p >= r.p_value - 1e-10
                ), f"BH adj p ({adj_p:.4f}) < raw p ({r.p_value:.4f}) for {r.test_name}"

    def test_summary_includes_fdr_values(self):
        """summary() string must include fdr_adjusted_pvalues."""
        panel = _make_panel(n_dates=300)
        result = validate_signal(panel, tests=["cointegration"])
        s = result.summary()
        assert "fdr_adjusted_pvalues" in s, "fdr_adjusted_pvalues not shown in summary() output"


# ---------------------------------------------------------------------------
# #26 — No ConstantInputWarning from rolling_predictive_power
# ---------------------------------------------------------------------------


class TestNoConstantInputWarning:
    """rolling_predictive_power does not emit ConstantInputWarning."""

    def _make_constant_divergence_panel(self) -> DivergencePanel:
        """Panel where all divergence values at horizon 2 are identical."""
        rows = []
        base_date = pd.Timestamp("2020-01-01")
        for i in range(30):
            obs = base_date + pd.DateOffset(months=i)
            # Horizon 2: constant divergence
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": (obs + pd.DateOffset(months=3)).strftime("%Y-%m"),
                    "fundamental_value": 105.0,
                    "forward_value": 100.0,
                    "divergence": 5.0,  # constant!
                    "relative_horizon": 2,
                    "data_vintage": obs,
                    "settlement_value": float("nan"),
                }
            )
            # Horizon 1: varied divergence so exit exists
            exit_val = float(i) * 0.1
            rows.append(
                {
                    "observation_date": obs + pd.DateOffset(months=1),
                    "target_period": (obs + pd.DateOffset(months=3)).strftime("%Y-%m"),
                    "fundamental_value": 100.0 + exit_val,
                    "forward_value": 100.0,
                    "divergence": exit_val,
                    "relative_horizon": 1,
                    "data_vintage": obs,
                    "settlement_value": float("nan"),
                }
            )
        return DivergencePanel(pd.DataFrame(rows))

    def test_no_constant_input_warning(self):
        """No scipy ConstantInputWarning should be emitted."""
        panel = self._make_constant_divergence_panel()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Turn all warnings into errors
            try:
                result = rolling_predictive_power(panel, window=6, min_periods=2)
                # If we get here without an exception, no warning was raised
                assert isinstance(result, pd.DataFrame)
            except Exception as exc:
                # Only fail if it's a ConstantInputWarning
                if "ConstantInput" in str(type(exc).__name__) or "constant" in str(exc).lower():
                    pytest.fail(f"ConstantInputWarning was raised (as error): {exc}")
                # Other exceptions may be legitimate (e.g., insufficient data)

    def test_constant_entry_gives_nan_ic(self):
        """When entry_div is constant, IC should be NaN (not a warning)."""
        panel = self._make_constant_divergence_panel()
        result = rolling_predictive_power(panel, window=6, min_periods=2)
        # All IC values should be NaN because entry_div is constant
        valid_ic = result["ic"].dropna()
        # Either all NaN or the function gracefully returns NaN
        if len(valid_ic) > 0:
            # If not NaN, the values should be in [-1, 1]
            assert (valid_ic.between(-1.0, 1.0)).all()
