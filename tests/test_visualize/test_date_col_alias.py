"""NB-F1 regression tests for `plot_decomposition` date_column alias."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_visualize.decomposition import plot_decomposition


def _seasonal_df(n_periods: int = 4, period: int = 12) -> pd.DataFrame:
    n = n_periods * period
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    t = np.arange(n)
    y = (
        10
        + 0.1 * t
        + 3 * np.sin(2 * np.pi * t / period)
        + np.random.default_rng(0).normal(0, 0.2, n)
    )
    return pd.DataFrame({"date": dates, "y": y})


class TestDateColumnAlias:
    def test_date_column_kwarg_works_without_warning(self):
        df = _seasonal_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_decomposition(
                data=df, value_col="y", date_column="date", period=12, method="stl"
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep, f"Unexpected DeprecationWarning(s): {[str(w.message) for w in dep]}"
        assert fig is not None

    def test_date_col_kwarg_still_works_with_deprecation_warning(self):
        df = _seasonal_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_decomposition(
                data=df, value_col="y", date_col="date", period=12, method="stl"
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep, "Expected a DeprecationWarning for `date_col=`"
        assert any("date_column" in str(w.message) for w in dep)
        assert fig is not None

    def test_both_omitted_still_works_via_index(self):
        """With neither kwarg, the function falls back to the DataFrame index.
        This is the pre-existing behaviour; we only want to confirm the alias
        shim does not break it."""
        df = _seasonal_df().set_index("date")
        fig = plot_decomposition(data=df, value_col="y", period=12, method="stl")
        assert fig is not None

    def test_both_supplied_raises(self):
        df = _seasonal_df()
        with pytest.raises(TypeError, match="both"):
            plot_decomposition(
                data=df,
                value_col="y",
                date_column="date",
                date_col="date",
                period=12,
                method="stl",
            )
