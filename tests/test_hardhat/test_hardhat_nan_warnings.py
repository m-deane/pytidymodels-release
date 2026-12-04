"""
Tests for NaN warning behavior in mold() and forge().

Verifies that:
- mold() warns when outcome rows are dropped due to NaN
- forge() warns when predictor rows are dropped due to NaN
- No spurious warnings on clean data
- Extras dict contains dropped index metadata
- Existing behavior (shapes, values) is preserved
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_hardhat import mold, forge

# ---------------------------------------------------------------------------
# mold() NaN outcome warnings
# ---------------------------------------------------------------------------


class TestMoldNanWarnings:

    def test_mold_warns_on_nan_outcome(self):
        """mold() should warn when outcome has NaN values that get dropped."""
        data = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, np.nan, 5.0],
                "x": [10, 20, 30, 40, 50],
            }
        )

        with pytest.warns(UserWarning, match=r"mold\(\) dropped 2 row\(s\)"):
            molded = mold("y ~ x", data)

        # Output should have 3 rows (the non-NaN ones)
        assert len(molded.outcomes) == 3
        assert len(molded.predictors) == 3

    def test_mold_no_warning_clean_data(self):
        """mold() should NOT warn when data has no NaN outcomes."""
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0],
                "x": [10, 20, 30],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            molded = mold("y ~ x", data)

        assert len(molded.outcomes) == 3

    def test_mold_dropped_count_accurate(self):
        """Warning message should contain the exact dropped row count."""
        data = pd.DataFrame(
            {
                "y": [1.0, np.nan, np.nan, np.nan, 5.0],
                "x": [10, 20, 30, 40, 50],
            }
        )

        with pytest.warns(
            UserWarning, match=r"dropped 3 row\(s\).*Input had 5 rows.*output has 2 rows"
        ):
            mold("y ~ x", data)

    def test_mold_extras_has_dropped_indices(self):
        """extras dict should contain dropped_nan_indices and nan_drop_count."""
        data = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, np.nan, 5.0],
                "x": [10, 20, 30, 40, 50],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molded = mold("y ~ x", data)

        assert "dropped_nan_indices" in molded.extras
        assert "nan_drop_count" in molded.extras
        assert molded.extras["nan_drop_count"] == 2
        # Indices 1 and 3 had NaN outcomes
        assert set(molded.extras["dropped_nan_indices"]) == {1, 3}

    def test_mold_extras_empty_when_clean(self):
        """extras dict should have no NaN keys when data is clean."""
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0],
                "x": [10, 20, 30],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            molded = mold("y ~ x", data)

        assert "dropped_nan_indices" not in molded.extras
        assert "nan_drop_count" not in molded.extras

    def test_mold_all_nan_outcome(self):
        """mold() should still warn when ALL outcome values are NaN."""
        data = pd.DataFrame(
            {
                "y": [np.nan, np.nan, np.nan],
                "x": [10, 20, 30],
            }
        )

        with pytest.warns(UserWarning, match=r"mold\(\) dropped 3 row\(s\)"):
            molded = mold("y ~ x", data)

        assert len(molded.outcomes) == 0
        assert molded.extras["nan_drop_count"] == 3

    def test_backward_compat_existing_behavior(self):
        """mold() should still return correct shapes and values for clean data."""
        data = pd.DataFrame(
            {
                "y": [10.0, 20.0, 30.0],
                "x1": [1, 2, 3],
                "x2": [4, 5, 6],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            molded = mold("y ~ x1 + x2", data)

        assert list(molded.outcomes.columns) == ["y"]
        assert "x1" in molded.predictors.columns
        assert "x2" in molded.predictors.columns
        assert len(molded.outcomes) == 3
        assert len(molded.predictors) == 3
        np.testing.assert_array_equal(molded.outcomes["y"].values, [10.0, 20.0, 30.0])


# ---------------------------------------------------------------------------
# forge() NaN predictor warnings
# ---------------------------------------------------------------------------


class TestForgeNanWarnings:

    def _get_blueprint(self):
        """Helper: create a blueprint from clean training data."""
        train = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0],
                "x1": [10.0, 20.0, 30.0, 40.0],
                "x2": [100.0, 200.0, 300.0, 400.0],
            }
        )
        molded = mold("y ~ x1 + x2", train)
        return molded.blueprint

    def test_forge_warns_on_nan_predictors(self):
        """forge() should warn when predictor NaN causes row drops."""
        bp = self._get_blueprint()

        new_data = pd.DataFrame(
            {
                "x1": [15.0, np.nan, 35.0],
                "x2": [150.0, 250.0, 350.0],
            }
        )

        with pytest.warns(UserWarning, match=r"forge\(\) dropped 1 row\(s\)"):
            forged = forge(new_data, bp)

        assert len(forged.predictors) == 2

    def test_forge_no_warning_clean_data(self):
        """forge() should NOT warn when new data has no NaN predictors."""
        bp = self._get_blueprint()

        new_data = pd.DataFrame(
            {
                "x1": [15.0, 25.0, 35.0],
                "x2": [150.0, 250.0, 350.0],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forged = forge(new_data, bp)

        assert len(forged.predictors) == 3

    def test_forge_extras_has_nan_drop_count(self):
        """forge() extras should contain nan_drop_count when rows are dropped."""
        bp = self._get_blueprint()

        new_data = pd.DataFrame(
            {
                "x1": [15.0, np.nan, np.nan],
                "x2": [150.0, 250.0, 350.0],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forged = forge(new_data, bp)

        assert forged.extras.get("nan_drop_count") == 2

    def test_forge_extras_empty_when_clean(self):
        """forge() extras should have no NaN keys when data is clean."""
        bp = self._get_blueprint()

        new_data = pd.DataFrame(
            {
                "x1": [15.0, 25.0],
                "x2": [150.0, 250.0],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forged = forge(new_data, bp)

        assert "nan_drop_count" not in forged.extras
