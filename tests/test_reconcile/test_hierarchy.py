"""Tests for HierarchySpec class."""

import numpy as np
import pandas as pd
import pytest

from py_reconcile.hierarchy import HierarchySpec


@pytest.fixture
def two_level_data():
    """DataFrame with region/store hierarchy."""
    return pd.DataFrame(
        {
            "region": ["East", "East", "West", "West"],
            "store": ["S1", "S2", "S3", "S4"],
            "sales": [100, 200, 150, 50],
        }
    )


@pytest.fixture
def three_level_data():
    """DataFrame with country/region/store hierarchy."""
    return pd.DataFrame(
        {
            "country": ["US", "US", "US", "UK", "UK"],
            "region": ["East", "East", "West", "London", "London"],
            "store": ["S1", "S2", "S3", "S4", "S5"],
            "sales": [100, 200, 150, 300, 250],
        }
    )


class TestHierarchyFromGroups:
    """Tests for HierarchySpec.from_groups()."""

    def test_two_levels(self, two_level_data):
        """Two-level hierarchy produces correct summing matrix."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        # 4 bottom series, 2 regions, 1 total = 7 total
        assert spec.n_bottom == 4
        assert spec.n_total == 7
        assert len(spec.names) == 7
        assert len(spec.bottom_names) == 4
        assert spec.levels == ("total", "region", "store")

        # First row of S is all 1s (total)
        np.testing.assert_array_equal(spec.S[0], np.ones(4))

        # Bottom rows are identity
        np.testing.assert_array_equal(spec.S[spec.n_total - spec.n_bottom :], np.eye(4))

    def test_three_levels(self, three_level_data):
        """Three-level hierarchy with country/region/store."""
        spec = HierarchySpec.from_groups(
            three_level_data,
            levels=["country", "region", "store"],
        )

        # 5 bottom series
        assert spec.n_bottom == 5
        # total=1, country=2, region=3, store=5 = 11
        assert spec.n_total == 11
        assert spec.levels == ("total", "country", "region", "store")

        # Total row sums to all
        np.testing.assert_array_equal(spec.S[0], np.ones(5))

        # Bottom rows are identity
        np.testing.assert_array_equal(spec.S[spec.n_total - spec.n_bottom :], np.eye(5))

    def test_summing_matrix_dimensions(self, two_level_data):
        """S matrix has correct shape (n_total, n_bottom)."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])
        assert spec.S.shape == (spec.n_total, spec.n_bottom)

    def test_summing_matrix_aggregation(self, two_level_data):
        """S correctly aggregates bottom-level to all levels."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        # Create bottom-level values
        y_bottom = np.array([10.0, 20.0, 30.0, 40.0])
        y_all = spec.S @ y_bottom

        # Total should be sum of all
        assert y_all[0] == 100.0

        # Bottom should be unchanged
        np.testing.assert_array_equal(y_all[spec.n_total - spec.n_bottom :], y_bottom)

    def test_coherence_check_passes(self, two_level_data):
        """Coherent forecasts pass the coherence check."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        # Create coherent forecasts from bottom-up
        y_bottom = np.array([10.0, 20.0, 30.0, 40.0])
        y_coherent = spec.S @ y_bottom

        assert spec.coherence_check(y_coherent) is True

    def test_coherence_check_fails(self, two_level_data):
        """Incoherent forecasts fail the coherence check."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        # Create incoherent forecasts (total doesn't match sum)
        y_incoherent = np.array([999.0, 30.0, 70.0, 10.0, 20.0, 30.0, 40.0])
        assert spec.coherence_check(y_incoherent) is False

    def test_get_level_names(self, two_level_data):
        """get_level_names returns correct series at each level."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        total_names = spec.get_level_names("total")
        assert total_names == ("Total",)

        region_names = spec.get_level_names("region")
        assert len(region_names) == 2

        store_names = spec.get_level_names("store")
        assert len(store_names) == 4

    def test_get_level_names_invalid(self, two_level_data):
        """get_level_names raises for unknown level."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])
        with pytest.raises(ValueError, match="not found"):
            spec.get_level_names("nonexistent")

    def test_invalid_level_column(self, two_level_data):
        """from_groups raises if level column not in data."""
        with pytest.raises(ValueError, match="not found"):
            HierarchySpec.from_groups(two_level_data, levels=["region", "nonexistent"])

    def test_custom_total_name(self, two_level_data):
        """Custom total name is used."""
        spec = HierarchySpec.from_groups(
            two_level_data,
            levels=["region", "store"],
            total_name="Grand Total",
        )
        assert spec.names[0] == "Grand Total"
        assert spec.get_level_names("total") == ("Grand Total",)

    def test_nan_group_row_sums_its_own_bottom_series(self):
        """A NaN-valued grouping column must not produce an all-zero S row.

        Regression test: `bottom_df[lev] == group_row[lev]` is False for
        every row when `group_row[lev]` is NaN (NaN != NaN), including the
        rows that produced that NaN group in the first place. That silently
        zeroed the S row for the 'nan' intermediate node, making its
        reconciled value 0 regardless of the true bottom-series values.
        """
        data = pd.DataFrame(
            {
                "region": ["East", "East", np.nan, np.nan],
                "store": ["S1", "S2", "S3", "S4"],
                "sales": [100, 200, 150, 50],
            }
        )
        spec = HierarchySpec.from_groups(data, levels=["region", "store"])

        idx = spec.names.index("nan")
        # S3 and S4 (indices 2, 3 in bottom_names) belong to the NaN region.
        assert spec.bottom_names[2:] == ("nan/S3", "nan/S4")
        np.testing.assert_array_equal(spec.S[idx], np.array([0.0, 0.0, 1.0, 1.0]))
        assert spec.S[idx].sum() == 2.0

        # The NaN group's reconciled value must equal the sum of its own
        # bottom series, not 0.
        y_bottom = np.array([10.0, 20.0, 30.0, 40.0])
        y_all = spec.S @ y_bottom
        assert y_all[idx] == 70.0

        # Total (sum of ALL bottom series) is unaffected by this bug but is
        # checked here too since it shares the same S-matrix construction.
        assert y_all[0] == 100.0


class TestHierarchyFromMatrix:
    """Tests for HierarchySpec.from_matrix()."""

    def test_from_matrix(self):
        """Build hierarchy from explicit matrix."""
        S = np.array(
            [
                [1, 1, 1],  # total
                [1, 1, 0],  # group A
                [0, 0, 1],  # group B
                [1, 0, 0],  # bottom 1
                [0, 1, 0],  # bottom 2
                [0, 0, 1],  # bottom 3
            ]
        )
        names = ["Total", "A", "B", "A1", "A2", "B1"]
        bottom_names = ["A1", "A2", "B1"]
        levels = ["total", "group", "item"]
        level_map = {
            "total": ["Total"],
            "group": ["A", "B"],
            "item": ["A1", "A2", "B1"],
        }

        spec = HierarchySpec.from_matrix(S, names, bottom_names, levels, level_map=level_map)

        assert spec.n_total == 6
        assert spec.n_bottom == 3
        assert spec.names == tuple(names)
        assert spec.bottom_names == tuple(bottom_names)
        np.testing.assert_array_equal(spec.S, S)

    def test_from_matrix_invalid_dimensions(self):
        """from_matrix raises on dimension mismatch."""
        S = np.eye(3)
        with pytest.raises(ValueError, match="rows"):
            HierarchySpec.from_matrix(
                S,
                names=["a", "b"],
                bottom_names=["a", "b", "c"],
                levels=["l1"],
            )

    def test_from_matrix_column_mismatch(self):
        """from_matrix raises when column count != len(bottom_names)."""
        S = np.eye(3)
        with pytest.raises(ValueError, match="columns"):
            HierarchySpec.from_matrix(
                S,
                names=["a", "b", "c"],
                bottom_names=["x", "y"],
                levels=["l1"],
            )

    def test_from_matrix_coherence(self):
        """Forecasts built from the matrix are coherent."""
        S = np.array(
            [
                [1, 1],
                [1, 0],
                [0, 1],
            ]
        )
        spec = HierarchySpec.from_matrix(
            S,
            names=["Total", "A", "B"],
            bottom_names=["A", "B"],
            levels=["total", "item"],
            level_map={"total": ["Total"], "item": ["A", "B"]},
        )

        y_bottom = np.array([5.0, 3.0])
        y_all = spec.S @ y_bottom
        assert spec.coherence_check(y_all) is True


class TestCoherenceCheckDataFrame:
    """Test coherence_check with DataFrame input."""

    def test_coherent_dataframe(self, two_level_data):
        """Coherence check works with DataFrame input."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])

        # Build coherent forecasts
        y_bottom = np.array([10.0, 20.0, 30.0, 40.0])
        y_all = spec.S @ y_bottom

        df = pd.DataFrame({name: [val] for name, val in zip(spec.names, y_all)})
        assert spec.coherence_check(df) is True

    def test_wrong_length_raises(self, two_level_data):
        """Coherence check raises for wrong-length array."""
        spec = HierarchySpec.from_groups(two_level_data, levels=["region", "store"])
        with pytest.raises(ValueError, match="Expected"):
            spec.coherence_check(np.array([1.0, 2.0]))
