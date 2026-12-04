"""B4 regression: the stacking meta-learner target must be a genuine outcome,
never a decoy bookkeeping/diagnostic column.

``Stacks._prepare_meta_features`` prefers an 'actual'/'actuals' column. When
that is absent it falls back to "the one non-bookkeeping column that remains".
Previously that fallback excluded only a tiny list, so columns like '.fold',
'date', or 'residual' could silently become the meta-learner's TARGET --
training the blend to predict fold IDs or residuals instead of the outcome.

This file pins the B4 contract:

  * decoy '.fold' / 'date' columns are never chosen when a real outcome exists;
  * a 'residual'-type column is excluded (it carries no dot prefix, so it used
    to be picked when it was the sole survivor);
  * an ambiguous case (>1 plausible outcome) raises loudly;
  * a missing-outcome case (only decoys) raises loudly rather than guessing.

Mirrors ``tests/test_stacks/test_meta_feature_guards.py`` style.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_stacks import stacks


def _add_quietly(stack, df, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return stack.add_candidates(df, name=name)


def _prepare(stack):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return stack._prepare_meta_features()


def test_real_outcome_chosen_over_fold_and_date_decoys():
    """A frame with .fold + date decoys plus one real outcome must target the
    outcome, not the decoys."""
    n = 12
    outcome = np.linspace(50.0, 80.0, n)
    df = pd.DataFrame(
        {
            ".pred": outcome + 0.2,
            ".fold": np.repeat([1, 2, 3], n // 3),
            "date": pd.date_range("2021-01-01", periods=n),
            "sales": outcome,
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    _, meta_y, _ = _prepare(stack)
    np.testing.assert_allclose(meta_y.to_numpy(), outcome)


def test_residual_decoy_is_not_used_as_target():
    """B4 core: a 'residual' column (no dot prefix) must NOT become the target
    when it is the only non-pred column -- the absence of a real outcome must
    raise instead of silently training on residuals."""
    n = 8
    df = pd.DataFrame(
        {
            ".pred": np.arange(n, dtype=float),
            "residual": np.arange(n, dtype=float) * 0.05,
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    with pytest.raises(ValueError, match="Could not find actual values"):
        _prepare(stack)


def test_residual_decoy_excluded_when_real_outcome_present():
    """With both a 'residual' decoy and a real outcome, target the outcome."""
    n = 10
    outcome = np.arange(n, dtype=float) + 200.0
    df = pd.DataFrame(
        {
            ".pred": outcome + 0.3,
            "residual": np.full(n, 0.3),
            "y": outcome,
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    _, meta_y, _ = _prepare(stack)
    np.testing.assert_allclose(meta_y.to_numpy(), outcome)


def test_actual_column_always_wins():
    """An explicit 'actual' column is preferred even with decoys present."""
    n = 10
    actual = np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            ".pred": actual + 0.1,
            ".fold": np.repeat([1, 2], n // 2),
            "residual": np.full(n, 0.1),
            "actual": actual,
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    _, meta_y, _ = _prepare(stack)
    np.testing.assert_allclose(meta_y.to_numpy(), actual)


def test_ambiguous_two_real_columns_raises():
    """Two plausible outcome columns -> raise, never silently pick the first."""
    n = 8
    df = pd.DataFrame(
        {
            ".pred": np.arange(n, dtype=float),
            "sales": np.arange(n, dtype=float),
            "revenue": np.arange(n, dtype=float) * 1.5,
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    with pytest.raises(ValueError, match="Ambiguous meta-learner target"):
        _prepare(stack)


def test_only_decoys_raises_loudly():
    """A frame of pure decoys (.pred + .fold + date) has no outcome and must
    raise rather than coercing a bookkeeping column into the target."""
    n = 9
    df = pd.DataFrame(
        {
            ".pred": np.arange(n, dtype=float),
            ".fold": np.repeat([1, 2, 3], n // 3),
            "date": pd.date_range("2022-01-01", periods=n),
        }
    )
    stack = _add_quietly(stacks(), df, "m1")

    with pytest.raises(ValueError, match="Could not find actual values"):
        _prepare(stack)
