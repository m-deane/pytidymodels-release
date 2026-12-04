"""
Tests for:
  - DivergencePanel.z_score(within=...)        (#12)
  - DivergencePanel.percentile_rank(within=...) (#12)
  - DivergencePanel.deseasonalize()             (#9)
  - DivergencePanel.seasonal_z_score()          (#9)

Backward-compat: default (within=None) behaviour must be unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall",
}


def _make_panel(
    n_dates: int = 120,
    seed: int = 42,
    level_shift: float = 0.0,
) -> DivergencePanel:
    """
    Build a synthetic panel with horizons [1, 3, 6] spanning ~6 months
    of target periods.  An optional ``level_shift`` is added to divergence
    for target months >= 7, enabling tests that check within-group vs pooled
    standardisation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in [1, 3, 6]:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 50.0 + rng.standard_normal() * 3
            div = rng.standard_normal() * 1.5
            # Apply level shift for high-month targets to create inter-period
            # level differences
            if target.month >= 7:
                div += level_shift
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


# ---------------------------------------------------------------------------
# z_score(within=...) tests
# ---------------------------------------------------------------------------


class TestZScoreWithin:
    """Tests for z_score grouped-standardisation parameter."""

    def test_default_within_is_month(self):
        """Default within='month' matches an explicit month grouping."""
        panel = _make_panel()
        z_default = panel.z_score(window=60)
        z_month = panel.z_score(window=60, within="month")
        pd.testing.assert_series_equal(
            z_default.to_dataframe()["divergence_zscore"],
            z_month.to_dataframe()["divergence_zscore"],
            check_names=False,
        )

    def test_within_relative_horizon_same_as_none(self):
        """within='relative_horizon' is an explicit alias for within=None."""
        panel = _make_panel()
        z_none = panel.z_score(window=60, within=None)
        z_rh = panel.z_score(window=60, within="relative_horizon")
        pd.testing.assert_series_equal(
            z_none.to_dataframe()["divergence_zscore"],
            z_rh.to_dataframe()["divergence_zscore"],
            check_names=False,
        )

    def test_within_target_period_differs_when_levels_differ(self):
        """within='target_period' standardises differently from pooled when
        target periods have different mean divergence levels."""
        panel = _make_panel(level_shift=10.0)
        df_pooled = panel.z_score(window=60, within=None).to_dataframe()
        df_tp = panel.z_score(window=60, within="target_period").to_dataframe()
        # Compare only rows where both have non-NaN values
        mask = df_pooled["divergence_zscore"].notna() & df_tp["divergence_zscore"].notna()
        assert mask.sum() > 0, "No overlapping non-NaN rows to compare"
        assert not np.allclose(
            df_pooled.loc[mask, "divergence_zscore"].values,
            df_tp.loc[mask, "divergence_zscore"].values,
        )

    def test_within_month_removes_calendar_level(self):
        """within='month' groups on calendar month of target_period."""
        panel = _make_panel(level_shift=8.0)
        df_none = panel.z_score(window=60, within=None).to_dataframe()
        df_month = panel.z_score(window=60, within="month").to_dataframe()
        mask = df_none["divergence_zscore"].notna() & df_month["divergence_zscore"].notna()
        assert mask.sum() > 0
        assert not np.allclose(
            df_none.loc[mask, "divergence_zscore"].values,
            df_month.loc[mask, "divergence_zscore"].values,
        )

    def test_z_score_returns_new_panel(self):
        """z_score must be immutable — original panel unchanged."""
        panel = _make_panel()
        before_cols = set(panel.to_dataframe().columns)
        panel.z_score(window=60, within="target_period")
        after_cols = set(panel.to_dataframe().columns)
        assert before_cols == after_cols

    def test_z_score_column_present(self):
        panel = _make_panel()
        result = panel.z_score(window=60, within="target_period")
        assert "divergence_zscore" in result.to_dataframe().columns

    def test_within_target_period_zscore_finite_where_data_sufficient(self):
        """Rows with sufficient history should produce finite z-scores."""
        panel = _make_panel(n_dates=200)
        result = panel.z_score(window=30, within="target_period")
        df = result.to_dataframe()
        # At least some non-NaN values expected
        assert df["divergence_zscore"].notna().sum() > 0

    def test_z_score_invalid_within_raises(self):
        panel = _make_panel()
        with pytest.raises(ConfigurationError):
            panel.z_score(within="invalid_group")

    def test_z_score_row_count_preserved(self):
        panel = _make_panel()
        result = panel.z_score(window=60, within="month")
        assert result.n_rows == panel.n_rows


# ---------------------------------------------------------------------------
# percentile_rank(within=...) tests
# ---------------------------------------------------------------------------


class TestPercentileRankWithin:
    """Tests for percentile_rank grouped-ranking parameter."""

    def test_default_within_none_unchanged(self):
        """within=None gives same result as legacy call without the param."""
        panel = _make_panel()
        p_legacy = panel.percentile_rank(window=60)
        p_none = panel.percentile_rank(window=60, within=None)
        pd.testing.assert_series_equal(
            p_legacy.to_dataframe()["divergence_percentile"],
            p_none.to_dataframe()["divergence_percentile"],
            check_names=False,
        )

    def test_within_relative_horizon_same_as_none(self):
        panel = _make_panel()
        p_none = panel.percentile_rank(window=60, within=None)
        p_rh = panel.percentile_rank(window=60, within="relative_horizon")
        pd.testing.assert_series_equal(
            p_none.to_dataframe()["divergence_percentile"],
            p_rh.to_dataframe()["divergence_percentile"],
            check_names=False,
        )

    def test_within_target_period_differs_when_levels_differ(self):
        panel = _make_panel(level_shift=10.0)
        df_pooled = panel.percentile_rank(window=60, within=None).to_dataframe()
        df_tp = panel.percentile_rank(window=60, within="target_period").to_dataframe()
        mask = df_pooled["divergence_percentile"].notna() & df_tp["divergence_percentile"].notna()
        assert mask.sum() > 0
        assert not np.allclose(
            df_pooled.loc[mask, "divergence_percentile"].values,
            df_tp.loc[mask, "divergence_percentile"].values,
        )

    def test_within_month_produces_different_ranks(self):
        panel = _make_panel(level_shift=8.0)
        df_none = panel.percentile_rank(window=60, within=None).to_dataframe()
        df_month = panel.percentile_rank(window=60, within="month").to_dataframe()
        mask = df_none["divergence_percentile"].notna() & df_month["divergence_percentile"].notna()
        assert mask.sum() > 0
        assert not np.allclose(
            df_none.loc[mask, "divergence_percentile"].values,
            df_month.loc[mask, "divergence_percentile"].values,
        )

    def test_percentile_rank_returns_new_panel(self):
        panel = _make_panel()
        before_cols = set(panel.to_dataframe().columns)
        panel.percentile_rank(window=60, within="target_period")
        after_cols = set(panel.to_dataframe().columns)
        assert before_cols == after_cols

    def test_percentile_column_present(self):
        panel = _make_panel()
        result = panel.percentile_rank(window=60, within="month")
        assert "divergence_percentile" in result.to_dataframe().columns

    def test_percentile_values_in_range(self):
        panel = _make_panel(n_dates=200)
        result = panel.percentile_rank(window=30, within="target_period")
        df = result.to_dataframe()
        valid = df["divergence_percentile"].dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_invalid_within_raises(self):
        panel = _make_panel()
        with pytest.raises(ConfigurationError):
            panel.percentile_rank(within="bad_value")

    def test_row_count_preserved(self):
        panel = _make_panel()
        result = panel.percentile_rank(window=60, within="month")
        assert result.n_rows == panel.n_rows


# ---------------------------------------------------------------------------
# deseasonalize() tests
# ---------------------------------------------------------------------------


def _make_seasonal_panel(seed: int = 7) -> DivergencePanel:
    """Panel with strong seasonal pattern: summer divergence +5, winter -5."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=200, freq="B")
    rows = []
    for d in dates:
        tp = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
        month = pd.Period(tp, freq="M").month
        seasonal_component = 5.0 if month in (6, 7, 8) else -5.0
        div = seasonal_component + rng.standard_normal() * 0.5
        fv = 50.0 + rng.standard_normal()
        fw = fv - div
        rows.append(
            {
                "observation_date": d,
                "target_period": tp,
                "fundamental_value": fv,
                "forward_value": fw,
                "divergence": div,
                "relative_horizon": 3,
                "data_vintage": d,
                "settlement_value": np.nan,
            }
        )
    return DivergencePanel(pd.DataFrame(rows))


class TestDeseasonalize:
    """Tests for DivergencePanel.deseasonalize()."""

    def test_returns_new_panel(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize()
        assert isinstance(result, DivergencePanel)
        assert result is not panel

    def test_immutable_original_unchanged(self):
        panel = _make_seasonal_panel()
        before_cols = set(panel.to_dataframe().columns)
        panel.deseasonalize()
        assert set(panel.to_dataframe().columns) == before_cols

    def test_output_column_present(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize()
        assert "divergence_deseasonalized" in result.to_dataframe().columns

    def test_custom_out_col(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize(out_col="div_ds")
        assert "div_ds" in result.to_dataframe().columns

    def test_row_count_preserved(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize()
        assert result.n_rows == panel.n_rows

    def test_seasonal_mean_removed(self):
        """The deseasonalized column should have near-zero group means."""
        panel = _make_seasonal_panel()
        result = panel.deseasonalize(freq="month")
        df = result.to_dataframe()
        # Extract calendar month from target_period
        df["_month"] = pd.PeriodIndex(df["target_period"], freq="M").month
        group_means = df.groupby("_month")["divergence_deseasonalized"].mean()
        # Original divergence has large seasonal effect; after removal, group
        # means should be substantially smaller in absolute value
        original_df = panel.to_dataframe()
        original_df["_month"] = pd.PeriodIndex(original_df["target_period"], freq="M").month
        orig_group_means = original_df.groupby("_month")["divergence"].mean()
        # The max absolute group mean should decrease materially
        assert group_means.abs().max() < orig_group_means.abs().max() * 0.5

    def test_reversible_ish(self):
        """deseasonalized + seasonal_mean ≈ original divergence."""
        panel = _make_seasonal_panel()
        metrics = panel.seasonal_metrics(freq="month")
        seasonal_mean = dict(zip(metrics["period"], metrics["mean"], strict=True))
        result = panel.deseasonalize(freq="month")
        df = result.to_dataframe()
        df["_month"] = pd.PeriodIndex(df["target_period"], freq="M").month
        reconstructed = df["divergence_deseasonalized"] + df["_month"].map(seasonal_mean)
        original = df["divergence"]
        np.testing.assert_allclose(reconstructed.values, original.values, rtol=1e-6)

    def test_invalid_freq_raises(self):
        panel = _make_seasonal_panel()
        with pytest.raises(ConfigurationError):
            panel.deseasonalize(freq="week")

    def test_invalid_value_col_raises(self):
        panel = _make_seasonal_panel()
        with pytest.raises(ConfigurationError):
            panel.deseasonalize(value_col="nonexistent")

    def test_quarter_freq(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize(freq="quarter")
        assert "divergence_deseasonalized" in result.to_dataframe().columns

    def test_season_freq(self):
        panel = _make_seasonal_panel()
        result = panel.deseasonalize(freq="season")
        assert "divergence_deseasonalized" in result.to_dataframe().columns


# ---------------------------------------------------------------------------
# seasonal_z_score() tests
# ---------------------------------------------------------------------------


class TestSeasonalZScore:
    """Tests for DivergencePanel.seasonal_z_score()."""

    def test_returns_new_panel(self):
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=30)
        assert isinstance(result, DivergencePanel)
        assert result is not panel

    def test_immutable_original_unchanged(self):
        panel = _make_seasonal_panel()
        before_cols = set(panel.to_dataframe().columns)
        panel.seasonal_z_score(window=30)
        assert set(panel.to_dataframe().columns) == before_cols

    def test_output_columns_present(self):
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=30)
        df = result.to_dataframe()
        assert "divergence_deseasonalized" in df.columns
        assert "divergence_seasonal_zscore" in df.columns

    def test_row_count_preserved(self):
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=30)
        assert result.n_rows == panel.n_rows

    def test_seasonal_zscore_differs_from_plain_zscore(self):
        """seasonal_z_score should differ from plain z_score when seasonality
        is strong."""
        panel = _make_seasonal_panel()
        plain_z = panel.z_score(window=30, within=None)
        seas_z = panel.seasonal_z_score(window=30)
        plain_vals = plain_z.to_dataframe()["divergence_zscore"].dropna()
        seas_vals = seas_z.to_dataframe()["divergence_seasonal_zscore"].dropna()
        assert not np.allclose(
            plain_vals.values[: len(seas_vals)], seas_vals.values[: len(plain_vals)]
        )

    def test_seasonal_zscore_has_finite_values(self):
        """After sufficient history, non-NaN values should be finite."""
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=20)
        df = result.to_dataframe()
        valid = df["divergence_seasonal_zscore"].dropna()
        assert len(valid) > 0
        assert np.isfinite(valid.values).all()

    def test_invalid_freq_raises(self):
        panel = _make_seasonal_panel()
        with pytest.raises(ConfigurationError):
            panel.seasonal_z_score(freq="week")

    def test_quarter_freq(self):
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=30, freq="quarter")
        assert "divergence_seasonal_zscore" in result.to_dataframe().columns

    def test_season_freq(self):
        panel = _make_seasonal_panel()
        result = panel.seasonal_z_score(window=30, freq="season")
        assert "divergence_seasonal_zscore" in result.to_dataframe().columns

    def test_backward_compat_plain_zscore_unchanged(self):
        """Plain z_score() default matches within='month'."""
        panel = _make_seasonal_panel()
        z1 = panel.z_score(window=30)
        z2 = panel.z_score(window=30, within="month")
        pd.testing.assert_series_equal(
            z1.to_dataframe()["divergence_zscore"],
            z2.to_dataframe()["divergence_zscore"],
            check_names=False,
        )
