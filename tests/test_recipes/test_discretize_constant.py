"""
Regression test: step_discretize() must not silently turn a constant
numeric column into all-NaN.

Bug: for a column whose values are all identical, np.quantile() returns the
same value for every requested quantile, np.unique(edges) collapses this to
a single-element array, n_bins = len(edges) - 1 == 0, and pd.cut() cannot
form any interval from a single edge -- every value in the column silently
becomes NaN (no exception, no warning). The same collapse happens for
method='width' since min == max collapses np.linspace() to one distinct
point too.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.recipe import recipe


class TestDiscretizeConstantColumn:
    """step_discretize on an all-identical-value column."""

    @pytest.fixture
    def constant_data(self):
        return pd.DataFrame({"x": [5.0] * 10, "other": range(10)})

    @pytest.mark.parametrize("method", ["quantile", "width"])
    def test_constant_column_not_all_nan(self, constant_data, method):
        """A constant column must not be destroyed to all-NaN bins."""
        rec = recipe().step_discretize(["x"], num_breaks=4, method=method)
        with pytest.warns(UserWarning, match="unique value"):
            fitted = rec.prep(constant_data)
        baked = fitted.bake(constant_data)

        assert baked["x"].isna().sum() == 0, f"Constant column became NaN: {baked['x'].tolist()}"

    @pytest.mark.parametrize("method", ["quantile", "width"])
    def test_constant_column_single_bin_label(self, constant_data, method):
        """All identical values should collapse to one consistent bin label."""
        rec = recipe().step_discretize(["x"], num_breaks=4, method=method)
        with pytest.warns(UserWarning):
            fitted = rec.prep(constant_data)
        baked = fitted.bake(constant_data)

        assert baked["x"].nunique() == 1
        assert baked["x"].iloc[0] == "bin_1"

    def test_constant_column_warns(self, constant_data):
        """A degenerate constant column should surface a UserWarning, not fail silently."""
        rec = recipe().step_discretize(["x"], num_breaks=4, method="quantile")
        with pytest.warns(UserWarning, match="single bin"):
            rec.prep(constant_data)

    def test_non_constant_column_unaffected(self):
        """Sanity check: normal variable columns are unaffected by the fix."""
        data = pd.DataFrame({"x": np.linspace(0, 100, 50)})
        rec = recipe().step_discretize(["x"], num_breaks=4, method="quantile")
        fitted = rec.prep(data)
        baked = fitted.bake(data)

        assert baked["x"].isna().sum() == 0
        assert baked["x"].nunique() == 4
