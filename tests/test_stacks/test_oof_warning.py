"""Tests for out-of-fold validation warning in py_stacks."""

import warnings
import pandas as pd
import numpy as np
import pytest

from py_stacks.stacks import stacks, Stacks


class TestOOFWarning:
    """Test that add_candidates warns about potential data leakage."""

    def test_raw_dataframe_without_config_warns(self):
        """Raw DataFrame without .config column should trigger warning."""
        df = pd.DataFrame({".pred": [1.0, 2.0, 3.0], "actual": [1.1, 2.1, 3.1]})

        stack = stacks()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            stack.add_candidates(df, name="test_model")

            oof_warnings = [x for x in w if "out-of-fold" in str(x.message)]
            assert len(oof_warnings) == 1
            assert "data leakage" in str(oof_warnings[0].message)

    def test_dataframe_with_config_no_warning(self):
        """DataFrame with .config column should not trigger warning."""
        df = pd.DataFrame(
            {
                ".pred": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "actual": [1.1, 2.1, 3.1, 4.1, 5.1, 6.1],
                ".config": ["fold1", "fold1", "fold1", "fold2", "fold2", "fold2"],
            }
        )

        stack = stacks()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            stack.add_candidates(df, name="test_model")

            oof_warnings = [x for x in w if "out-of-fold" in str(x.message)]
            assert len(oof_warnings) == 0

    def test_warning_mentions_fit_resamples(self):
        """Warning message should suggest fit_resamples()."""
        df = pd.DataFrame({".pred": [1.0, 2.0], "actual": [1.1, 2.1]})

        stack = stacks()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            stack.add_candidates(df, name="test")

            oof_warnings = [x for x in w if "out-of-fold" in str(x.message)]
            assert len(oof_warnings) == 1
            assert "fit_resamples()" in str(oof_warnings[0].message)

    def test_candidates_still_added_after_warning(self):
        """Candidates should still be added despite the warning."""
        df = pd.DataFrame({".pred": [1.0, 2.0, 3.0], "actual": [1.1, 2.1, 3.1]})

        stack = stacks()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            stack.add_candidates(df, name="test_model")

        assert len(stack.candidates) == 1
        assert stack.candidate_names == ["test_model"]
