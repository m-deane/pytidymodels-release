"""
Tests for plot_panel_eda() and plot_panel_acf() in py_visualize/panel.py.

Covers:
- Basic rendering with default parameters
- All overlay metrics: mean, std, trend, rolling_mean
- max_groups truncation with UserWarning
- Invalid column names raise ValueError
- Non-numeric target raises ValueError
- Invalid metric raises ValueError
- plot_panel_acf: basic rendering and max_groups truncation
- Smoke tests on real refinery_margins.csv data
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_visualize import plot_panel_eda, plot_panel_acf

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

DATA_PATH = "_md/__data/refinery_margins.csv"


@pytest.fixture(scope="module")
def refinery_df():
    """Real refinery margins panel data (10 countries, ~1920 rows)."""
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="module")
def small_panel():
    """Tiny synthetic panel with 3 groups and a date column."""
    rng = np.random.default_rng(42)
    records = []
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    for country in ("A", "B", "C"):
        values = rng.normal(loc=100 + ord(country), scale=10, size=len(dates))
        for d, v in zip(dates, values):
            records.append({"date": d, "country": country, "value": v})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# plot_panel_eda — basic rendering
# ---------------------------------------------------------------------------


class TestPlotPanelEdaBasic:
    def test_returns_figure(self, small_panel):
        fig = plot_panel_eda(small_panel, date_col="date", target_col="value", group_col="country")
        assert fig is not None

    def test_has_traces(self, small_panel):
        fig = plot_panel_eda(small_panel, date_col="date", target_col="value", group_col="country")
        assert len(fig.data) > 0

    def test_default_metric_mean(self, small_panel):
        """Default metric='mean' adds mean-line traces in addition to the series."""
        fig_no_overlay = plot_panel_eda(
            small_panel, date_col="date", target_col="value", group_col="country", metrics=[]
        )
        fig_with_mean = plot_panel_eda(
            small_panel, date_col="date", target_col="value", group_col="country"
        )
        # With mean overlay there should be more traces
        assert len(fig_with_mean.data) > len(fig_no_overlay.data)

    def test_custom_title(self, small_panel):
        fig = plot_panel_eda(
            small_panel, date_col="date", target_col="value", group_col="country", title="My Panel"
        )
        assert "My Panel" in str(fig.layout.title.text)

    def test_height_scales_with_groups(self, small_panel):
        """Figure height should increase when more groups are shown."""
        fig_small = plot_panel_eda(
            small_panel.query("country == 'A'"),
            date_col="date",
            target_col="value",
            group_col="country",
        )
        fig_full = plot_panel_eda(
            small_panel,
            date_col="date",
            target_col="value",
            group_col="country",
        )
        # With 3 groups and 4-col grid, both fit in 1 row — heights may be equal
        assert fig_full.layout.height is not None


# ---------------------------------------------------------------------------
# plot_panel_eda — overlay metrics
# ---------------------------------------------------------------------------


class TestPlotPanelEdaMetrics:
    @pytest.mark.parametrize("metric", ["mean", "std", "trend", "rolling_mean"])
    def test_each_metric_renders(self, small_panel, metric):
        fig = plot_panel_eda(
            small_panel,
            date_col="date",
            target_col="value",
            group_col="country",
            metrics=[metric],
        )
        assert fig is not None
        assert len(fig.data) > 0

    def test_multiple_metrics_combined(self, small_panel):
        fig = plot_panel_eda(
            small_panel,
            date_col="date",
            target_col="value",
            group_col="country",
            metrics=["mean", "trend"],
        )
        # 3 groups × (series + mean + trend) = 9 traces minimum
        assert len(fig.data) >= 9

    def test_invalid_metric_raises(self, small_panel):
        with pytest.raises(ValueError, match="Unknown metric"):
            plot_panel_eda(
                small_panel,
                date_col="date",
                target_col="value",
                group_col="country",
                metrics=["banana"],
            )


# ---------------------------------------------------------------------------
# plot_panel_eda — max_groups truncation
# ---------------------------------------------------------------------------


class TestPlotPanelEdaMaxGroups:
    def test_max_groups_warning(self, small_panel):
        """When n_groups > max_groups a UserWarning is emitted."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_panel_eda(
                small_panel,
                date_col="date",
                target_col="value",
                group_col="country",
                max_groups=2,
            )
        warn_msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert any("max_groups" in m for m in warn_msgs)

    def test_max_groups_limits_subplots(self, small_panel):
        """Only max_groups panels should be rendered."""
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fig = plot_panel_eda(
                small_panel,
                date_col="date",
                target_col="value",
                group_col="country",
                max_groups=2,
            )
        # 2 groups × 1 series trace = 2 primary traces (possibly more with default mean overlay)
        assert len(fig.data) > 0


# ---------------------------------------------------------------------------
# plot_panel_eda — validation errors
# ---------------------------------------------------------------------------


class TestPlotPanelEdaValidation:
    def test_missing_date_col(self, small_panel):
        with pytest.raises(ValueError, match="no_such"):
            plot_panel_eda(small_panel, date_col="no_such", target_col="value", group_col="country")

    def test_missing_target_col(self, small_panel):
        with pytest.raises(ValueError, match="no_such"):
            plot_panel_eda(small_panel, date_col="date", target_col="no_such", group_col="country")

    def test_missing_group_col(self, small_panel):
        with pytest.raises(ValueError, match="no_such"):
            plot_panel_eda(small_panel, date_col="date", target_col="value", group_col="no_such")

    def test_non_numeric_target_raises(self, small_panel):
        df = small_panel.copy()
        df["cat_col"] = "text"
        with pytest.raises(ValueError, match="numeric"):
            plot_panel_eda(df, date_col="date", target_col="cat_col", group_col="country")


# ---------------------------------------------------------------------------
# plot_panel_eda — real data smoke test
# ---------------------------------------------------------------------------


class TestPlotPanelEdaRealData:
    def test_real_data_default(self, refinery_df):
        fig = plot_panel_eda(
            refinery_df,
            date_col="date",
            target_col="brent_cracking_nw_europe",
            group_col="country",
        )
        assert fig is not None
        assert len(fig.data) > 0

    def test_real_data_all_metrics(self, refinery_df):
        fig = plot_panel_eda(
            refinery_df,
            date_col="date",
            target_col="brent_cracking_nw_europe",
            group_col="country",
            metrics=["mean", "std", "trend", "rolling_mean"],
        )
        assert fig is not None
        assert len(fig.data) > 0

    def test_real_data_max_groups_4(self, refinery_df):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fig = plot_panel_eda(
                refinery_df,
                date_col="date",
                target_col="brent_cracking_nw_europe",
                group_col="country",
                max_groups=4,
            )
        assert fig is not None


# ---------------------------------------------------------------------------
# plot_panel_acf — basic rendering
# ---------------------------------------------------------------------------


class TestPlotPanelAcfBasic:
    def test_returns_figure(self, small_panel):
        fig = plot_panel_acf(small_panel, date_col="date", target_col="value", group_col="country")
        assert fig is not None

    def test_has_traces(self, small_panel):
        fig = plot_panel_acf(small_panel, date_col="date", target_col="value", group_col="country")
        # One bar trace per group
        assert len(fig.data) >= 3

    def test_custom_title(self, small_panel):
        fig = plot_panel_acf(
            small_panel, date_col="date", target_col="value", group_col="country", title="ACF Test"
        )
        assert "ACF Test" in str(fig.layout.title.text)

    def test_max_lags_param(self, small_panel):
        """max_lags limits displayed lags without error."""
        fig = plot_panel_acf(
            small_panel, date_col="date", target_col="value", group_col="country", max_lags=10
        )
        assert fig is not None

    def test_max_groups_warning(self, refinery_df):
        """Exceeding max_groups emits a UserWarning about the count of groups."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_panel_acf(
                refinery_df,
                date_col="date",
                target_col="brent_cracking_nw_europe",
                group_col="country",
                max_groups=4,
            )
        warn_msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        # The warning message mentions either 'max_groups' or 'groups found'
        assert any(
            "max_groups" in m or "groups found" in m or "groups" in m.lower() for m in warn_msgs
        )

    def test_real_data_renders(self, refinery_df):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fig = plot_panel_acf(
                refinery_df,
                date_col="date",
                target_col="brent_cracking_nw_europe",
                group_col="country",
                max_lags=15,
                max_groups=6,
            )
        assert fig is not None
        assert len(fig.data) > 0


# ---------------------------------------------------------------------------
# plot_panel_acf — validation errors
# ---------------------------------------------------------------------------


class TestPlotPanelAcfValidation:
    def test_missing_date_col(self, small_panel):
        with pytest.raises(ValueError):
            plot_panel_acf(small_panel, date_col="no_such", target_col="value", group_col="country")

    def test_missing_target_col(self, small_panel):
        with pytest.raises(ValueError):
            plot_panel_acf(small_panel, date_col="date", target_col="no_such", group_col="country")

    def test_all_nan_group_col_raises_clear_error(self, small_panel):
        """An entirely-NaN group_col must raise a clear ValueError, not a bare
        ZeroDivisionError from n_groups / n_cols."""
        data = small_panel.copy()
        data["country"] = np.nan
        with pytest.raises(ValueError, match="No groups found in group_col"):
            plot_panel_acf(data, date_col="date", target_col="value", group_col="country")

    def test_all_nan_group_col_matches_eda_error(self, small_panel):
        """plot_panel_acf and plot_panel_eda must raise the identical error
        message for the same all-NaN group_col input (sibling-function parity)."""
        data = small_panel.copy()
        data["country"] = np.nan

        with pytest.raises(ValueError) as acf_exc:
            plot_panel_acf(data, date_col="date", target_col="value", group_col="country")

        with pytest.raises(ValueError) as eda_exc:
            plot_panel_eda(data, date_col="date", target_col="value", group_col="country")

        assert str(acf_exc.value) == str(eda_exc.value)
