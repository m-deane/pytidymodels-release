"""Regression tests for HH-2 / HH-3 / HH-4 (ultra review 2026-06-10).

HH-2: mold()'s dropped-row bookkeeping assumed only outcome NaNs cause
formulaic row drops — predictor-NaN drops produced empty
``dropped_nan_indices`` / zero ``nan_drop_count``.

HH-3: transformed outcome (e.g. ``np.log(y)``) + NaN outcome row crashed with
a raw ``KeyError: 'np.log(y)'`` while building the same bookkeeping.

HH-4: forge(outcomes=True) forged outcomes and predictors with two independent
get_model_matrix calls that drop NaN rows independently — equal-length but
row-misaligned results passed the length-only check.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_hardhat import mold, forge


class TestMoldPredictorNanBookkeepingHH2:
    def test_predictor_nan_drop_recorded(self):
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0],
                "x1": [10.0, np.nan, 30.0, 40.0],
            }
        )
        with pytest.warns(UserWarning, match=r"mold\(\) dropped 1 row"):
            molded = mold("y ~ x1", data)

        assert len(molded.predictors) == 3
        assert molded.extras["nan_drop_count"] == 1
        assert molded.extras["dropped_nan_indices"] == [1]

    def test_mixed_outcome_and_predictor_nan_drops(self):
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, np.nan, 4.0, 5.0],
                "x1": [10.0, np.nan, 30.0, 40.0, 50.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molded = mold("y ~ x1", data)

        assert molded.extras["nan_drop_count"] == 2
        assert set(molded.extras["dropped_nan_indices"]) == {1, 2}

    def test_outcome_only_nan_unchanged(self):
        """Original outcome-NaN bookkeeping still correct (back-compat)."""
        data = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, np.nan, 5.0],
                "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molded = mold("y ~ x", data)

        assert molded.extras["nan_drop_count"] == 2
        assert set(molded.extras["dropped_nan_indices"]) == {1, 3}


class TestMoldTransformedOutcomeHH3:
    def test_log_outcome_with_nan_does_not_keyerror(self):
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, np.nan, 4.0],
                "x1": [10.0, 20.0, 30.0, 40.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molded = mold("np.log(y) ~ x1", data)  # raised KeyError pre-fix

        assert len(molded.outcomes) == 3
        assert molded.extras["nan_drop_count"] == 1
        assert molded.extras["dropped_nan_indices"] == [2]


class TestForgeOutcomeAlignmentHH4:
    def _blueprint(self):
        train = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "x1": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        return mold("y ~ x1", train).blueprint

    def test_disjoint_nan_rows_intersected(self):
        """NaN in outcome of row 1 and predictor of row 3: both rows must be
        dropped from BOTH matrices (pre-fix: equal-length misaligned frames)."""
        bp = self._blueprint()
        new_data = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, 4.0, 5.0],
                "x1": [10.0, 20.0, 30.0, np.nan, 50.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forged = forge(new_data, bp, outcomes=True)

        assert len(forged.outcomes) == len(forged.predictors) == 3
        assert list(forged.outcomes.index) == list(forged.predictors.index)
        # The surviving rows are 0, 2, 4 — values must pair correctly
        assert list(forged.outcomes["y"]) == [1.0, 3.0, 5.0]
        assert list(forged.predictors["x1"]) == [10.0, 30.0, 50.0]

    def test_clean_data_unchanged(self):
        bp = self._blueprint()
        new_data = pd.DataFrame(
            {
                "y": [6.0, 7.0],
                "x1": [60.0, 70.0],
            }
        )
        forged = forge(new_data, bp, outcomes=True)
        assert len(forged.outcomes) == len(forged.predictors) == 2
        assert list(forged.outcomes["y"]) == [6.0, 7.0]

    def test_predictors_only_path_unchanged(self):
        bp = self._blueprint()
        new_data = pd.DataFrame({"x1": [60.0, 70.0]})
        forged = forge(new_data, bp)
        assert forged.outcomes is None
        assert len(forged.predictors) == 2
