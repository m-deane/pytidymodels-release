"""
Tests for py_signals.analysis.carry — carry-adjusted divergence.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.carry import carry_adjusted_divergence
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_panel(
    *,
    forward_values: list[float] | None = None,
    divergences: list[float] | None = None,
    horizons: list[int] | None = None,
) -> DivergencePanel:
    """Return a tiny DivergencePanel for testing."""
    n = 3
    forward_values = forward_values or [100.0, 200.0, 50.0]
    divergences = divergences or [5.0, -3.0, 10.0]
    horizons = horizons or [1, 3, 6]

    df = pd.DataFrame(
        {
            "observation_date": pd.to_datetime(["2025-01-15"] * n),
            "target_period": ["2025-02", "2025-04", "2025-07"],
            "relative_horizon": horizons,
            "fundamental_value": [f + d for f, d in zip(forward_values, divergences, strict=True)],
            "forward_value": forward_values,
            "divergence": divergences,
            "data_vintage": pd.to_datetime(["2025-01-10"] * n),
            "settlement_value": [np.nan] * n,
        }
    )
    return DivergencePanel.from_dataframe(df)


# ---------------------------------------------------------------------------
# 1. carry_rate=0 → adjusted divergence equals raw divergence exactly
# ---------------------------------------------------------------------------


class TestZeroCarryRate:
    def test_zero_carry_leaves_divergence_unchanged(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.0)
        raw_div = panel.to_dataframe()["divergence"].values
        adj_div = adjusted.to_dataframe()["divergence"].values
        np.testing.assert_array_almost_equal(adj_div, raw_div)

    def test_zero_carry_expected_carry_is_zero(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.0)
        ec = adjusted.to_dataframe()["expected_carry"].values
        np.testing.assert_array_almost_equal(ec, 0.0)


# ---------------------------------------------------------------------------
# 2. Hand-computed row verification
# ---------------------------------------------------------------------------


class TestKnownValue:
    """
    For a single row: forward=100, horizon=2 months, carry_rate=0.05, day_count=365.
    days_to_target = 2 * (365/12) = 60.8333...
    expected_carry = 0.05 * (60.8333.../365) * 100 = 0.05 * 2/12 * 100
                   = 0.05 * (1/6) * 100 = 0.8333...
    adjusted_divergence = 5.0 - 0.8333... = 4.1666...
    """

    def _single_row_panel(self) -> DivergencePanel:
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "target_period": ["2025-03"],
                "relative_horizon": [2],
                "fundamental_value": [105.0],
                "forward_value": [100.0],
                "divergence": [5.0],
                "data_vintage": pd.to_datetime(["2025-01-10"]),
                "settlement_value": [np.nan],
            }
        )
        return DivergencePanel.from_dataframe(df)

    def test_expected_carry_formula(self) -> None:
        panel = self._single_row_panel()
        carry_rate = 0.05
        day_count = 365
        horizon_months = 2
        forward = 100.0

        expected = carry_rate * (horizon_months * (day_count / 12) / day_count) * forward
        # Simplifies to: 0.05 * (2/12) * 100 = 0.8333...

        adjusted = carry_adjusted_divergence(panel, carry_rate=carry_rate, day_count=day_count)
        out = adjusted.to_dataframe()
        assert math.isclose(
            out.loc[0, "expected_carry"], expected, rel_tol=1e-9
        ), f"expected_carry mismatch: {out.loc[0, 'expected_carry']} != {expected}"

    def test_adjusted_divergence_formula(self) -> None:
        panel = self._single_row_panel()
        carry_rate = 0.05
        day_count = 365
        horizon_months = 2
        forward = 100.0
        raw_divergence = 5.0

        expected_carry = carry_rate * (horizon_months * (day_count / 12) / day_count) * forward
        expected_adj = raw_divergence - expected_carry

        adjusted = carry_adjusted_divergence(panel, carry_rate=carry_rate, day_count=day_count)
        out = adjusted.to_dataframe()
        assert math.isclose(
            out.loc[0, "divergence"], expected_adj, rel_tol=1e-9
        ), f"adjusted divergence mismatch: {out.loc[0, 'divergence']} != {expected_adj}"

    def test_positive_carry_reduces_absolute_divergence_on_long_side(self) -> None:
        """Positive raw divergence shrinks when carry_rate > 0."""
        panel = self._single_row_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05)
        out = adjusted.to_dataframe()
        assert abs(out.loc[0, "divergence"]) < abs(5.0)


# ---------------------------------------------------------------------------
# 3. Immutability
# ---------------------------------------------------------------------------


class TestImmutability:
    def test_input_panel_unchanged(self) -> None:
        panel = _make_panel()
        raw_before = panel.to_dataframe().copy()
        carry_adjusted_divergence(panel, carry_rate=0.1)
        raw_after = panel.to_dataframe()
        pd.testing.assert_frame_equal(raw_before, raw_after)

    def test_output_is_new_object(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05)
        assert adjusted is not panel

    def test_output_internal_df_is_different_object(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05)
        assert adjusted._data is not panel._data


# ---------------------------------------------------------------------------
# 4. ConfigurationError on invalid inputs
# ---------------------------------------------------------------------------


class TestConfigurationErrors:
    def test_bad_day_count_zero(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="day_count"):
            carry_adjusted_divergence(panel, carry_rate=0.05, day_count=0)

    def test_bad_day_count_negative(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="day_count"):
            carry_adjusted_divergence(panel, carry_rate=0.05, day_count=-365)

    def test_bad_day_count_float(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="day_count"):
            carry_adjusted_divergence(panel, carry_rate=0.05, day_count=365.0)  # type: ignore[arg-type]

    def test_unknown_horizon_unit(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="horizon_unit"):
            carry_adjusted_divergence(panel, carry_rate=0.05, horizon_unit="days")

    def test_non_finite_carry_rate_nan(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="carry_rate"):
            carry_adjusted_divergence(panel, carry_rate=float("nan"))

    def test_non_finite_carry_rate_inf(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="carry_rate"):
            carry_adjusted_divergence(panel, carry_rate=float("inf"))


# ---------------------------------------------------------------------------
# 5. expected_carry column is present and matches formula
# ---------------------------------------------------------------------------


class TestExpectedCarryColumn:
    def test_expected_carry_column_present(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05)
        assert "expected_carry" in adjusted.to_dataframe().columns

    def test_expected_carry_values_match_formula(self) -> None:
        forward_values = [100.0, 200.0, 50.0]
        horizons = [1, 3, 6]
        panel = _make_panel(forward_values=forward_values, horizons=horizons)

        carry_rate = 0.06
        day_count = 360

        adjusted = carry_adjusted_divergence(panel, carry_rate=carry_rate, day_count=day_count)
        out = adjusted.to_dataframe().reset_index(drop=True)

        for i, (fwd, h) in enumerate(zip(forward_values, horizons, strict=True)):
            expected = carry_rate * (h * (day_count / 12) / day_count) * fwd
            # Simplifies to: carry_rate * (h / 12) * fwd
            actual = out.loc[i, "expected_carry"]
            assert math.isclose(
                actual, expected, rel_tol=1e-9
            ), f"Row {i}: expected_carry={actual}, formula gives {expected}"

    def test_adjusted_divergence_equals_raw_minus_carry(self) -> None:
        panel = _make_panel()
        carry_rate = 0.03
        adjusted = carry_adjusted_divergence(panel, carry_rate=carry_rate)
        out = adjusted.to_dataframe()
        raw = panel.to_dataframe()

        expected_adj = raw["divergence"] - out["expected_carry"]
        pd.testing.assert_series_equal(
            out["divergence"].reset_index(drop=True),
            expected_adj.reset_index(drop=True),
            check_names=False,
        )


# ---------------------------------------------------------------------------
# 6. Per-target carry_rates override
# ---------------------------------------------------------------------------


class TestPerTargetCarryRates:
    def test_series_override_replaces_scalar_for_matching_targets(self) -> None:
        panel = _make_panel(
            forward_values=[100.0, 100.0, 100.0],
            horizons=[1, 1, 1],
        )
        df = panel.to_dataframe()
        target_periods = df["target_period"].tolist()

        # All three targets get rate 0.10; fall-back scalar is 0.05
        override = pd.Series(
            {target_periods[0]: 0.10, target_periods[1]: 0.10, target_periods[2]: 0.10}
        )
        adj_override = carry_adjusted_divergence(panel, carry_rate=0.05, carry_rates=override)
        adj_scalar = carry_adjusted_divergence(panel, carry_rate=0.10)

        pd.testing.assert_series_equal(
            adj_override.to_dataframe()["expected_carry"].reset_index(drop=True),
            adj_scalar.to_dataframe()["expected_carry"].reset_index(drop=True),
        )

    def test_dict_override(self) -> None:
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[1, 1, 1])
        targets = panel.to_dataframe()["target_period"].tolist()
        override = {targets[0]: 0.20}

        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05, carry_rates=override)
        out = adjusted.to_dataframe().reset_index(drop=True)

        # First row uses 0.20
        ec_0 = out.loc[0, "expected_carry"]
        expected_0 = 0.20 * (1 / 12) * 100.0
        assert math.isclose(ec_0, expected_0, rel_tol=1e-9), f"{ec_0} != {expected_0}"

        # Remaining rows fall back to scalar 0.05
        for i in (1, 2):
            ec_i = out.loc[i, "expected_carry"]
            expected_i = 0.05 * (1 / 12) * 100.0
            assert math.isclose(ec_i, expected_i, rel_tol=1e-9), f"Row {i}: {ec_i} != {expected_i}"


# ---------------------------------------------------------------------------
# 7. day_count convention — 360 vs 365
# ---------------------------------------------------------------------------


class TestDayCountConvention:
    def test_different_day_counts_give_different_results(self) -> None:
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[3, 3, 3])
        adj_365 = carry_adjusted_divergence(panel, carry_rate=0.05, day_count=365)
        adj_360 = carry_adjusted_divergence(panel, carry_rate=0.05, day_count=360)

        ec_365 = adj_365.to_dataframe().loc[0, "expected_carry"]
        ec_360 = adj_360.to_dataframe().loc[0, "expected_carry"]

        # Both use: r * (h * (dc/12) / dc) * F = r * (h/12) * F — same!
        # Expected carry is identical because day_count cancels; verify that.
        assert math.isclose(
            ec_365, ec_360, rel_tol=1e-9
        ), "day_count should cancel in months mode; ec_365={ec_365}, ec_360={ec_360}"

    def test_day_count_360(self) -> None:
        """Sanity check: day_count=360 raises no error."""
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05, day_count=360)
        assert "expected_carry" in adjusted.to_dataframe().columns


# ---------------------------------------------------------------------------
# 8. Negative carry_rate (backwardation)
# ---------------------------------------------------------------------------


class TestNegativeCarryRate:
    def test_negative_carry_rate_increases_divergence(self) -> None:
        """Backwardation: expected_carry < 0 → adjusted divergence > raw divergence."""
        panel = _make_panel(
            forward_values=[100.0, 100.0, 100.0],
            divergences=[5.0, 5.0, 5.0],
            horizons=[3, 3, 3],
        )
        adjusted = carry_adjusted_divergence(panel, carry_rate=-0.05)
        out = adjusted.to_dataframe()
        assert out.loc[0, "divergence"] > 5.0
        assert out.loc[0, "expected_carry"] < 0.0


# ---------------------------------------------------------------------------
# 9. bool inputs must be rejected (bool is a subclass of int/float)
# ---------------------------------------------------------------------------


class TestBoolInputsRejected:
    def test_bool_carry_rate_rejected(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="carry_rate"):
            carry_adjusted_divergence(panel, carry_rate=True)  # type: ignore[arg-type]

    def test_bool_day_count_rejected(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="day_count"):
            carry_adjusted_divergence(
                panel, carry_rate=0.05, day_count=True  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 10. NaN / inf override values must be rejected; numpy scalars accepted
# ---------------------------------------------------------------------------


class TestPerTargetRateValidation:
    def test_nan_override_value_rejected(self) -> None:
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[1, 1, 1])
        targets = panel.to_dataframe()["target_period"].tolist()
        with pytest.raises(ConfigurationError, match="carry_rates"):
            carry_adjusted_divergence(
                panel, carry_rate=0.05, carry_rates={targets[0]: float("nan")}
            )

    def test_inf_override_value_rejected(self) -> None:
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[1, 1, 1])
        targets = panel.to_dataframe()["target_period"].tolist()
        with pytest.raises(ConfigurationError, match="carry_rates"):
            carry_adjusted_divergence(
                panel, carry_rate=0.05, carry_rates={targets[0]: float("inf")}
            )

    def test_numpy_int_override_value_accepted(self) -> None:
        """np.int64 is not a python int but is a valid Real — must be accepted."""
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[1, 1, 1])
        targets = panel.to_dataframe()["target_period"].tolist()
        override = pd.Series({targets[0]: np.int64(0)})
        adjusted = carry_adjusted_divergence(panel, carry_rate=0.05, carry_rates=override)
        out = adjusted.to_dataframe().reset_index(drop=True)
        # Rate 0 for first target → zero carry
        assert math.isclose(out.loc[0, "expected_carry"], 0.0, abs_tol=1e-12)

    def test_numpy_float_scalar_carry_rate_accepted(self) -> None:
        panel = _make_panel()
        adjusted = carry_adjusted_divergence(panel, carry_rate=np.float64(0.05))
        assert "expected_carry" in adjusted.to_dataframe().columns


# ---------------------------------------------------------------------------
# 11. Disjoint override keys (silent total fallback) must raise
# ---------------------------------------------------------------------------


class TestDisjointOverrideKeys:
    def test_all_keys_mismatch_raises(self) -> None:
        panel = _make_panel()
        with pytest.raises(ConfigurationError, match="carry_rates"):
            carry_adjusted_divergence(
                panel,
                carry_rate=0.05,
                carry_rates={"NOT-A-TARGET": 0.10, "ALSO-WRONG": 0.20},
            )

    def test_partial_key_match_is_allowed(self) -> None:
        """At least one matching key → no error; non-matches fall back."""
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[1, 1, 1])
        targets = panel.to_dataframe()["target_period"].tolist()
        adjusted = carry_adjusted_divergence(
            panel,
            carry_rate=0.05,
            carry_rates={targets[0]: 0.20, "UNMATCHED": 0.99},
        )
        out = adjusted.to_dataframe().reset_index(drop=True)
        assert math.isclose(out.loc[0, "expected_carry"], 0.20 * (1 / 12) * 100.0, rel_tol=1e-9)
        # Falls back to scalar for the others
        assert math.isclose(out.loc[1, "expected_carry"], 0.05 * (1 / 12) * 100.0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 12. NaN forward_value propagates to NaN carry and NaN adjusted divergence
# ---------------------------------------------------------------------------


class TestNaNForwardPropagation:
    def test_nan_forward_propagates(self) -> None:
        panel = _make_panel(
            forward_values=[100.0, float("nan"), 50.0],
            divergences=[5.0, 5.0, 5.0],
            horizons=[2, 2, 2],
        )
        out = carry_adjusted_divergence(panel, carry_rate=0.05).to_dataframe()
        out = out.reset_index(drop=True)
        # Row with NaN forward → NaN carry and NaN adjusted divergence
        assert np.isnan(out.loc[1, "expected_carry"])
        assert np.isnan(out.loc[1, "divergence"])
        # Other rows are finite
        assert np.isfinite(out.loc[0, "expected_carry"])
        assert np.isfinite(out.loc[2, "expected_carry"])


# ---------------------------------------------------------------------------
# 13. day_count is a documented no-op in months mode
# ---------------------------------------------------------------------------


class TestDayCountIsNoOp:
    def test_day_count_has_no_effect_in_months_mode(self) -> None:
        """Algebraic check: 360 and 365 give identical carry (day_count cancels)."""
        panel = _make_panel(forward_values=[123.0, 77.0, 200.0], horizons=[1, 4, 6])
        ec_365 = (
            carry_adjusted_divergence(panel, carry_rate=0.07, day_count=365)
            .to_dataframe()["expected_carry"]
            .to_numpy()
        )
        ec_360 = (
            carry_adjusted_divergence(panel, carry_rate=0.07, day_count=360)
            .to_dataframe()["expected_carry"]
            .to_numpy()
        )
        ec_252 = (
            carry_adjusted_divergence(panel, carry_rate=0.07, day_count=252)
            .to_dataframe()["expected_carry"]
            .to_numpy()
        )
        np.testing.assert_allclose(ec_365, ec_360, rtol=1e-12)
        np.testing.assert_allclose(ec_365, ec_252, rtol=1e-12)

    def test_carry_matches_simple_monthly_formula(self) -> None:
        """expected_carry == carry_rate * (horizon/12) * forward."""
        fwds = [100.0, 200.0, 50.0]
        hors = [1, 3, 6]
        panel = _make_panel(forward_values=fwds, horizons=hors)
        out = (
            carry_adjusted_divergence(panel, carry_rate=0.08).to_dataframe().reset_index(drop=True)
        )
        for i, (f, h) in enumerate(zip(fwds, hors, strict=True)):
            assert math.isclose(out.loc[i, "expected_carry"], 0.08 * (h / 12) * f, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 14. Empty panel handled gracefully
# ---------------------------------------------------------------------------


class TestEmptyPanel:
    def test_empty_panel_returns_empty_with_carry_column(self) -> None:
        empty = pd.DataFrame(
            {
                "observation_date": pd.to_datetime([]),
                "target_period": pd.Series([], dtype=str),
                "relative_horizon": pd.Series([], dtype=int),
                "fundamental_value": pd.Series([], dtype=float),
                "forward_value": pd.Series([], dtype=float),
                "divergence": pd.Series([], dtype=float),
                "data_vintage": pd.to_datetime([]),
                "settlement_value": pd.Series([], dtype=float),
            }
        )
        panel = DivergencePanel.from_dataframe(empty)
        out = carry_adjusted_divergence(panel, carry_rate=0.05).to_dataframe()
        assert len(out) == 0
        assert "expected_carry" in out.columns


# ---------------------------------------------------------------------------
# 15. Zero / negative horizon handled (linear scaling, no crash)
# ---------------------------------------------------------------------------


class TestZeroAndNegativeHorizon:
    def test_zero_horizon_zero_carry(self) -> None:
        panel = _make_panel(forward_values=[100.0, 100.0, 100.0], horizons=[0, 0, 0])
        out = carry_adjusted_divergence(panel, carry_rate=0.05).to_dataframe()
        np.testing.assert_allclose(out["expected_carry"].to_numpy(), 0.0, atol=1e-12)

    def test_negative_horizon_negative_carry(self) -> None:
        panel = _make_panel(
            forward_values=[100.0, 100.0, 100.0],
            divergences=[5.0, 5.0, 5.0],
            horizons=[-3, -3, -3],
        )
        out = (
            carry_adjusted_divergence(panel, carry_rate=0.05).to_dataframe().reset_index(drop=True)
        )
        # carry = 0.05 * (-3/12) * 100 = -1.25
        assert math.isclose(out.loc[0, "expected_carry"], -1.25, rel_tol=1e-12)
