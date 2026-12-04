"""
Regression tests for M-5 (ultra review 2026-06-10, report 02):
``Stacks._prepare_meta_features`` guards.

(a) Meta-target selection: when candidates have no 'actual'/'actuals'
    column, the fallback used to exclude only ['.pred', '.config', 'split']
    and silently picked ``possible_cols[0]`` -- so '.fold', '.row', 'model'
    or a date column could become the meta-learner target with no warning.
    Now ALL dot-prefixed/bookkeeping/date-like columns are excluded and an
    ambiguous target (multiple survivors) RAISES.

(b) Cross-candidate row alignment: ``meta_y`` is taken from the first
    candidate and per-candidate '.pred' arrays were stacked positionally
    with no check that candidates share rows/order. Now mismatched row
    counts and mismatched actuals raise a clear error before stacking.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_stacks import stacks


def _add_quietly(stack, df, name):
    """add_candidates while silencing the not-out-of-fold UserWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return stack.add_candidates(df, name=name)


def _prepare(stack):
    """Call _prepare_meta_features, silencing the OOF UserWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return stack._prepare_meta_features()


class TestMetaTargetSelection:
    """M-5(a): target fallback exclusions + ambiguity raise."""

    def test_actual_column_still_preferred(self):
        actual = np.arange(10, dtype=float)
        df = pd.DataFrame({".pred": actual + 0.1, "actual": actual})
        stack = _add_quietly(stacks(), df, "m1")

        meta_X, meta_y, names = _prepare(stack)
        np.testing.assert_allclose(meta_y.to_numpy(), actual)

    def test_bookkeeping_columns_never_chosen_as_target(self):
        """.fold/.row/model/split/date are excluded; the single real
        outcome column is picked."""
        n = 10
        outcome = np.arange(n, dtype=float) + 100
        df = pd.DataFrame(
            {
                ".pred": outcome + 0.1,
                ".fold": np.repeat([1, 2], n // 2),
                ".row": np.arange(n),
                "model": ["linear_reg"] * n,
                "split": ["train"] * n,
                "date": pd.date_range("2020-01-01", periods=n),
                "sales": outcome,
            }
        )
        stack = _add_quietly(stacks(), df, "m1")

        meta_X, meta_y, names = _prepare(stack)
        # Pre-fix, possible_cols[0] was '.fold' (only .pred/.config/split
        # were excluded) -- the meta-learner trained on fold IDs.
        np.testing.assert_allclose(meta_y.to_numpy(), outcome)

    def test_ambiguous_target_raises(self):
        n = 8
        df = pd.DataFrame(
            {
                ".pred": np.arange(n, dtype=float),
                "sales": np.arange(n, dtype=float),
                "price": np.arange(n, dtype=float) * 2,
            }
        )
        stack = _add_quietly(stacks(), df, "m1")

        with pytest.raises(ValueError, match="Ambiguous meta-learner target"):
            _prepare(stack)

    def test_no_target_at_all_still_raises(self):
        df = pd.DataFrame({".pred": np.arange(5, dtype=float)})
        stack = _add_quietly(stacks(), df, "m1")

        with pytest.raises(ValueError, match="Could not find actual values"):
            _prepare(stack)


class TestCrossCandidateAlignment:
    """M-5(b): row-count and actuals alignment verified before stacking."""

    def test_matching_candidates_stack_fine(self):
        actual = np.random.default_rng(0).normal(10, 2, 30)
        df1 = pd.DataFrame({".pred": actual + 0.5, "actual": actual})
        df2 = pd.DataFrame({".pred": actual - 0.3, "actual": actual})
        stack = _add_quietly(_add_quietly(stacks(), df1, "m1"), df2, "m2")

        meta_X, meta_y, names = _prepare(stack)
        assert list(meta_X.columns) == ["m1", "m2"]
        assert len(meta_X) == 30
        np.testing.assert_allclose(meta_y.to_numpy(), actual)

    def test_mismatched_row_counts_raise(self):
        a1 = np.arange(10, dtype=float)
        a2 = np.arange(8, dtype=float)
        df1 = pd.DataFrame({".pred": a1 + 0.1, "actual": a1})
        df2 = pd.DataFrame({".pred": a2 + 0.1, "actual": a2})
        stack = _add_quietly(_add_quietly(stacks(), df1, "m1"), df2, "m2")

        with pytest.raises(ValueError, match="mismatched row counts"):
            _prepare(stack)

    def test_misaligned_actuals_raise(self):
        """Same length but different row order -> loud error, not a silent
        blend of misaligned rows."""
        rng = np.random.default_rng(1)
        actual = rng.normal(10, 2, 20)
        shuffled = actual.copy()
        rng.shuffle(shuffled)
        assert not np.allclose(actual, shuffled)

        df1 = pd.DataFrame({".pred": actual + 0.1, "actual": actual})
        df2 = pd.DataFrame({".pred": shuffled + 0.1, "actual": shuffled})
        stack = _add_quietly(_add_quietly(stacks(), df1, "m1"), df2, "m2")

        with pytest.raises(ValueError, match="do not match"):
            _prepare(stack)

    def test_nan_actuals_allowed_when_identical(self):
        actual = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
        df1 = pd.DataFrame({".pred": np.arange(5, dtype=float), "actual": actual})
        df2 = pd.DataFrame({".pred": np.arange(5, dtype=float) + 1, "actual": actual})
        stack = _add_quietly(_add_quietly(stacks(), df1, "m1"), df2, "m2")

        meta_X, meta_y, names = _prepare(stack)
        assert len(meta_X) == 5

    def test_blend_predictions_end_to_end_still_works(self):
        rng = np.random.default_rng(42)
        actual = rng.normal(10, 2, 50)
        df1 = pd.DataFrame({".pred": actual + rng.normal(0, 0.5, 50), "actual": actual})
        df2 = pd.DataFrame({".pred": actual + rng.normal(0, 0.3, 50), "actual": actual})
        stack = _add_quietly(_add_quietly(stacks(), df1, "m1"), df2, "m2")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            blended = stack.blend_predictions(penalty=0.01)
        weights = blended.get_model_weights()
        assert len(weights) >= 1
