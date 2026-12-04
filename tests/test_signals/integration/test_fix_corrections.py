"""
Regression tests for the v0.5.x review-fix batch.

Covers the behaviour-changing fixes from the whole-repository review:
- predictive_power now uses a permutation null (corrects the mechanical
  regression-to-the-mean bias) — verdict is driven by ``permutation_pvalue``.
- walk_forward now tests against a majority-class baseline rather than 0.5.
- align() guards against settlement fan-out on duplicate settlement_period.
- percentage/log divergence warn when ill-defined (spread/margin products).
- assess_signal defaults as_of to the target's own latest observation, and
  SignalAssessor exposes capture_rate / risk_expansion as documented knobs.
"""

import warnings as _warnings

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.validation import (
    test_predictive_power as run_predictive_power,
)
from py_signals.analysis.validation import (
    walk_forward_test,
)
from py_signals.core.alignment import align
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import (
    AlignmentError,
    ConfigurationError,
    InsufficientDataError,
    VintageIntegrityError,
)
from py_signals.utils.validation import warn_unsafe_divergence


def _panel(n_dates: int = 200, horizons=(1, 2, 3, 4), seed: int = 7) -> DivergencePanel:
    """Synthetic panel where divergence is mean-reverting noise (independent
    across horizons), i.e. NO predictive structure beyond the mechanical one."""
    np.random.seed(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 3
            fw = fv + np.random.randn() * 1.5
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


class TestPredictivePowerPermutationNull:
    def test_details_expose_permutation_inference(self):
        result = run_predictive_power(_panel())
        if result.conclusion.value != "inconclusive":
            assert "permutation_pvalue" in result.details
            assert "null_mean_beta" in result.details
            assert "ols_hac_pvalue" in result.details
            assert result.details["inference"] == "cohort_aware_permutation_one_sided"

    def test_pvalue_is_the_permutation_pvalue(self):
        result = run_predictive_power(_panel())
        assert 0.0 <= result.p_value <= 1.0
        if "permutation_pvalue" in result.details:
            assert result.p_value == result.details["permutation_pvalue"]

    def test_mechanical_only_data_is_not_spuriously_significant(self):
        # Divergence is independent noise across horizons, so the entry->convergence
        # relationship is purely mechanical. The permutation null must NOT flag this
        # as strongly significant (the old OLS-based test would have).
        result = run_predictive_power(_panel(seed=123))
        assert result.p_value > 0.01

    def test_seeded_permutation_is_deterministic(self):
        r1 = run_predictive_power(_panel())
        r2 = run_predictive_power(_panel())
        assert r1.p_value == r2.p_value


class TestWalkForwardBaseline:
    def test_details_expose_majority_class_baseline(self):
        result = walk_forward_test(
            _panel(n_dates=300, horizons=(1, 2, 3)),
            train_window=100,
            test_window=30,
            min_train_cohorts=5,
        )
        if result.conclusion.value != "inconclusive":
            assert "naive_baseline" in result.details
            assert "base_rate_positive" in result.details
            assert result.details["naive_baseline"] >= 0.5


class TestSettlementFanOutGuard:
    def _fund_fwd(self):
        fund = VintagedForecast.from_dataframe(
            pd.DataFrame(
                {
                    "observation_date": ["2025-01-15", "2025-01-15"],
                    "data_vintage": ["2025-01-10", "2025-01-10"],
                    "target_period": ["2025-03", "2025-04"],
                    "value": [45.2, 46.8],
                }
            )
        )
        fwd = ForwardCurve.from_dataframe(
            pd.DataFrame(
                {
                    "date": ["2025-01-15", "2025-01-15"],
                    "contract": ["2025-03", "2025-04"],
                    "price": [43.0, 44.5],
                }
            ),
            observation_date="date",
            target_period="contract",
            value_col="price",
        )
        return fund, fwd

    def test_duplicate_settlement_period_raises(self):
        fund, fwd = self._fund_fwd()
        # Raw constructor bypasses from_dataframe's dedup check, exercising the
        # defence-in-depth guard inside align().
        dup = Settlements(
            pd.DataFrame(
                {
                    "settlement_period": ["2025-03", "2025-03"],
                    "value": [42.5, 42.7],
                }
            )
        )
        with pytest.raises(AlignmentError, match="Duplicate settlement_period"):
            align(fund, fwd, dup)

    def test_unique_settlements_do_not_fan_out(self):
        fund, fwd = self._fund_fwd()
        ok = Settlements(
            pd.DataFrame(
                {
                    "settlement_period": ["2025-03", "2025-04"],
                    "value": [42.5, 43.1],
                }
            )
        )
        panel = align(fund, fwd, ok)
        assert panel.n_rows == 2

    def _grouped_fund_fwd(self):
        fund = VintagedForecast.from_dataframe(
            pd.DataFrame(
                {
                    "observation_date": ["2025-01-15"] * 4,
                    "data_vintage": ["2025-01-10"] * 4,
                    "target_period": ["2025-03", "2025-04", "2025-03", "2025-04"],
                    "value": [45.2, 46.8, 55.2, 56.8],
                    "hub": ["A", "A", "B", "B"],
                }
            ),
            group_col="hub",
        )
        fwd = ForwardCurve.from_dataframe(
            pd.DataFrame(
                {
                    "date": ["2025-01-15"] * 4,
                    "contract": ["2025-03", "2025-04", "2025-03", "2025-04"],
                    "price": [43.0, 44.5, 53.0, 54.5],
                    "hub": ["A", "A", "B", "B"],
                }
            ),
            observation_date="date",
            target_period="contract",
            value_col="price",
            group_col="hub",
        )
        return fund, fwd

    def test_grouped_duplicate_settlement_period_raises(self):
        fund, fwd = self._grouped_fund_fwd()
        # Same (group, period) twice. Ungrouped uniqueness would miss this
        # because 2025-03 also exists on hub B.
        dup = Settlements(
            pd.DataFrame(
                {
                    "group": ["A", "A", "B"],
                    "settlement_period": ["2025-03", "2025-03", "2025-04"],
                    "value": [42.5, 42.7, 53.1],
                }
            ),
            grouped=True,
        )
        with pytest.raises(AlignmentError, match="Duplicate settlement_period"):
            align(fund, fwd, dup)

    def test_same_period_in_different_groups_does_not_fan_out(self):
        fund, fwd = self._grouped_fund_fwd()
        ok = Settlements(
            pd.DataFrame(
                {
                    "group": ["A", "A", "B", "B"],
                    "settlement_period": ["2025-03", "2025-04", "2025-03", "2025-04"],
                    "value": [42.5, 43.1, 52.5, 53.1],
                }
            ),
            grouped=True,
        )
        panel = align(fund, fwd, ok)
        # Four fundamental rows, one per (hub, period). A missing group key
        # in settle_keys would treat A's and B's 2025-03 as duplicates.
        assert panel.n_rows == 4
        df = panel.to_dataframe()
        assert set(df["group"]) == {"A", "B"}
        assert set(df["target_period"]) == {"2025-03", "2025-04"}


class TestSpreadSafeDivergence:
    def test_percentage_warns_on_near_zero_forward(self):
        fund = pd.Series([1.0, 2.0, 3.0])
        fwd = pd.Series([5.0, 0.0, 4.0])
        with pytest.warns(UserWarning, match="percentage"):
            warn_unsafe_divergence("percentage", fund, fwd)

    def test_log_warns_on_non_positive_values(self):
        fund = pd.Series([1.0, -2.0, 3.0])
        fwd = pd.Series([5.0, 2.0, 4.0])
        with pytest.warns(UserWarning, match="log"):
            warn_unsafe_divergence("log", fund, fwd)

    def test_no_warning_for_safe_values(self):
        fund = pd.Series([1.0, 2.0, 3.0])
        fwd = pd.Series([5.0, 2.0, 4.0])
        with _warnings.catch_warnings():
            _warnings.simplefilter("error")
            warn_unsafe_divergence("percentage", fund, fwd)
            warn_unsafe_divergence("log", fund, fwd)

    def test_panel_compute_divergence_log_warns_on_negative(self):
        df = _panel().to_dataframe()
        df.loc[df.index[0], "forward_value"] = -1.0
        panel = DivergencePanel(df)
        with pytest.warns(UserWarning):
            panel.compute_divergence(method="log")


class TestAssessSignalUX:
    def test_unknown_target_lists_available(self):
        from py_signals.assessment import assess_signal

        with pytest.raises(InsufficientDataError, match="No data found for target_period"):
            assess_signal(_panel(), "1999-12")

    def test_default_as_of_uses_target_latest(self):
        from py_signals.assessment import assess_signal

        panel = _panel()
        df = panel.to_dataframe()
        target = df["target_period"].iloc[0]
        result = assess_signal(panel, target)
        target_dates = df.loc[df["target_period"] == target, "observation_date"]
        assert result.observation_date == target_dates.max()

    def test_capture_rate_scales_expected_return(self):
        from py_signals.assessment.signal_assessor import SignalAssessor

        panel = _panel()
        df = panel.to_dataframe()
        target = df["target_period"].iloc[0]
        as_of = df.loc[df["target_period"] == target, "observation_date"].max()
        low = SignalAssessor(panel, capture_rate=0.1).assess(as_of, target)
        high = SignalAssessor(panel, capture_rate=0.9).assess(as_of, target)
        assert high.expected_return >= low.expected_return


# ---------------------------------------------------------------------------
# Review fix batch #2 (post-ultra-review): horizon parse, 3-vintage integrity,
# tz-aware filter, compression-rate sign, exit-horizon guard.
# ---------------------------------------------------------------------------


def _fund_fwd(target="2025-03", fwd_target=None, fund_extra=None):
    fund_cols = {
        "observation_date": ["2025-01-15"],
        "data_vintage": ["2025-01-10"],
        "target_period": [target],
        "value": [45.2],
    }
    if fund_extra:
        fund_cols.update(fund_extra)
    fund = VintagedForecast.from_dataframe(pd.DataFrame(fund_cols))
    fwd = ForwardCurve.from_dataframe(
        pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": [fwd_target or target],
                "price": [43.0],
            }
        ),
        observation_date="date",
        target_period="contract",
        value_col="price",
    )
    return fund, fwd


class TestHorizonParseFix:
    def test_align_parses_mon_yy_target_period(self):
        # "Mar-25" must yield horizon 2 from a Jan-2025 observation, not the
        # mis-parsed -286 that pd.to_datetime("Mar-25-01")->2001-03-25 produced.
        fund, fwd = _fund_fwd(target="Mar-25")
        panel = align(fund, fwd)
        assert int(panel.to_dataframe()["relative_horizon"].iloc[0]) == 2

    def test_iso_format_horizon_unchanged(self):
        fund, fwd = _fund_fwd(target="2025-03")
        panel = align(fund, fwd)
        assert int(panel.to_dataframe()["relative_horizon"].iloc[0]) == 2


class TestThreeVintageIntegrity:
    def test_future_model_vintage_raises(self):
        with pytest.raises(VintageIntegrityError):
            VintagedForecast.from_dataframe(
                pd.DataFrame(
                    {
                        "observation_date": ["2025-01-15"],
                        "data_vintage": ["2025-01-10"],
                        "model_vintage": ["2025-02-01"],  # next month -> look-ahead
                        "target_period": ["2025-03"],
                        "value": [45.2],
                    }
                )
            )

    def test_future_forecast_timestamp_raises(self):
        with pytest.raises(VintageIntegrityError):
            VintagedForecast.from_dataframe(
                pd.DataFrame(
                    {
                        "observation_date": ["2025-01-15"],
                        "data_vintage": ["2025-01-10"],
                        "forecast_timestamp": ["2025-01-16 09:00"],  # next day
                        "target_period": ["2025-03"],
                        "value": [45.2],
                    }
                )
            )

    def test_same_day_intraday_forecast_timestamp_ok(self):
        # An intraday timestamp on the observation date is NOT look-ahead.
        vf = VintagedForecast.from_dataframe(
            pd.DataFrame(
                {
                    "observation_date": ["2025-01-15"],
                    "data_vintage": ["2025-01-10"],
                    "forecast_timestamp": ["2025-01-15 09:00"],
                    "target_period": ["2025-03"],
                    "value": [45.2],
                }
            )
        )
        assert vf.n_rows == 1


class TestFilterDatesTzAware:
    def test_tz_aware_column_does_not_crash(self):
        panel = _panel(n_dates=60, horizons=(1, 2))
        df = panel.to_dataframe()
        df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.tz_localize("UTC")
        df["data_vintage"] = pd.to_datetime(df["data_vintage"]).dt.tz_localize("UTC")
        tz_panel = DivergencePanel(df)
        out = tz_panel.filter_dates(start="2018-01-10")  # tz-naive bound
        assert 0 < out.n_rows <= tz_panel.n_rows


class TestCompressionRateSign:
    def test_positive_slope_for_converging_negative_cohort(self):
        # |divergence| shrinks 6 -> 2 toward settlement; signed values are negative.
        # Old signed-slope regression returned -1 (misread as diverging).
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2024-07-01", "2024-09-01", "2024-11-01"]),
                "target_period": ["2025-01", "2025-01", "2025-01"],
                "relative_horizon": [6, 4, 2],
                "fundamental_value": [0.0, 0.0, 0.0],
                "forward_value": [6.0, 4.0, 2.0],
                "divergence": [-6.0, -4.0, -2.0],
                "data_vintage": pd.to_datetime(["2024-07-01", "2024-09-01", "2024-11-01"]),
                "settlement_value": [float("nan")] * 3,
            }
        )
        cohort = DivergencePanel(df).get_cohort("2025-01")
        assert cohort.compression_rate() > 0


class TestExpectedConvergenceGuard:
    def test_exit_horizon_ge_entry_raises(self):
        from py_signals.analysis.timing import expected_convergence

        with pytest.raises(ConfigurationError):
            expected_convergence(_panel(), entry_horizon=2, exit_horizon=2)
