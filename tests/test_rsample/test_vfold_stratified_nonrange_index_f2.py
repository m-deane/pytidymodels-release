"""
Regression tests for finding F2 (ultra-review 2026-06-12).

Bug: the stratified branch of vfold_cv() built fold membership from pandas
index LABELS (`data[strata == value].index.tolist()`), but RSplit.training()/
.testing() consume in_id/out_id POSITIONALLY via `.iloc`. On any non-RangeIndex
frame (datetime index, filtered/shuffled rows) this produced an IndexError or,
worse, silently returned the wrong rows.

Fix: stratified fold assignment now uses positional indices
(`np.where(strata.values == value)[0]`), matching the `.iloc` consumer and the
already-safe group_vfold_cv path.

These tests verify CORRECT-ROW selection (matched by a sentinel column value,
not by position) and that strata proportions are preserved across folds, on both
a non-RangeIndex frame (the regression) and a RangeIndex frame (no regression).
"""

import pytest
import pandas as pd
import numpy as np

from py_rsample import vfold_cv, VFoldCV

# ============================================================================
# Fixtures
# ============================================================================

V = 5


def _make_stratified_frame(index):
    """Build a 100-row stratified frame with a unique sentinel per row.

    - `stratum`: balanced 2-class strata column (50 'A' / 50 'B').
    - `sentinel`: a globally unique integer per row, used to identify which
      actual rows a split returned, independent of position or index label.
    The supplied `index` is attached so we can vary RangeIndex vs non-RangeIndex.
    """
    n = 100
    df = pd.DataFrame(
        {
            "stratum": (["A"] * 50) + (["B"] * 50),
            "sentinel": np.arange(n),
            "value": np.arange(n) * 1.5,
        },
        index=index,
    )
    return df


@pytest.fixture
def rangeindex_frame():
    """Default RangeIndex frame (control / no-regression case)."""
    return _make_stratified_frame(pd.RangeIndex(100))


@pytest.fixture
def datetime_index_frame():
    """Non-RangeIndex frame: a DatetimeIndex (the original bug trigger)."""
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    return _make_stratified_frame(idx)


@pytest.fixture
def shuffled_label_frame():
    """Non-RangeIndex frame: integer labels shuffled so label != position."""
    rng = np.random.default_rng(0)
    labels = rng.permutation(100) + 1000  # offset so labels never equal positions
    return _make_stratified_frame(pd.Index(labels))


# ============================================================================
# Helpers
# ============================================================================


def _all_splits_correct(folds: VFoldCV, source: pd.DataFrame):
    """Assert every split's rows are the CORRECT rows by sentinel value.

    For each fold, the union of train+test sentinels must equal the full set,
    train and test sentinels must be disjoint, and every returned sentinel must
    actually exist in the source frame (catches label/position confusion that
    would otherwise return wrong rows or raise).
    """
    full_sentinels = set(source["sentinel"].tolist())
    # Map sentinel -> expected value, to confirm row integrity (not just membership)
    expected_value = dict(zip(source["sentinel"], source["value"]))

    for split in folds:
        train = split.training()
        test = split.testing()

        train_sent = set(train["sentinel"].tolist())
        test_sent = set(test["sentinel"].tolist())

        # No leakage: train/test partition the data exactly
        assert train_sent.isdisjoint(test_sent), "train/test overlap (leakage)"
        assert train_sent | test_sent == full_sentinels, "fold is not a partition"

        # Every returned row is a real, correctly-paired row (value matches sentinel)
        for sub in (train, test):
            for sent, val in zip(sub["sentinel"], sub["value"]):
                assert sent in expected_value, f"sentinel {sent} not in source"
                assert val == expected_value[sent], "row contents corrupted (wrong row)"


def _strata_proportions_preserved(folds: VFoldCV, source: pd.DataFrame, tol_count=1):
    """Each test fold should preserve the global strata proportions.

    With 50/50 balanced strata and v=5, each test fold (~20 rows) should hold
    ~10 'A' and ~10 'B'; round-robin assignment keeps this within +/-1.
    """
    for split in folds:
        test = split.testing()
        counts = test["stratum"].value_counts()
        a = counts.get("A", 0)
        b = counts.get("B", 0)
        assert abs(a - b) <= tol_count, f"strata imbalance in fold: A={a}, B={b}"


# ============================================================================
# F2 regression: non-RangeIndex frames
# ============================================================================


def test_stratified_datetime_index_correct_rows(datetime_index_frame):
    """Stratified vfold on a DatetimeIndex returns the CORRECT rows (F2)."""
    folds = vfold_cv(datetime_index_frame, v=V, strata="stratum", seed=42)
    _all_splits_correct(folds, datetime_index_frame)


def test_stratified_datetime_index_proportions(datetime_index_frame):
    """Strata proportions preserved across folds on a DatetimeIndex (F2)."""
    folds = vfold_cv(datetime_index_frame, v=V, strata="stratum", seed=42)
    _strata_proportions_preserved(folds, datetime_index_frame)


def test_stratified_shuffled_labels_correct_rows(shuffled_label_frame):
    """Stratified vfold on a shuffled-label index returns CORRECT rows (F2).

    With label != position, the old label-based code would silently select the
    wrong rows; sentinel/value pairing detects any such corruption.
    """
    folds = vfold_cv(shuffled_label_frame, v=V, strata="stratum", seed=7)
    _all_splits_correct(folds, shuffled_label_frame)


def test_stratified_shuffled_labels_proportions(shuffled_label_frame):
    """Strata proportions preserved on a shuffled-label index (F2)."""
    folds = vfold_cv(shuffled_label_frame, v=V, strata="stratum", seed=7)
    _strata_proportions_preserved(folds, shuffled_label_frame)


def test_stratified_filtered_frame_no_indexerror():
    """A filtered frame (gaps in the index) must not raise and must be correct.

    Filtering leaves a non-contiguous index whose max label exceeds the row
    count, which is exactly what triggered IndexError under the label-based bug.
    """
    base = _make_stratified_frame(pd.RangeIndex(100))
    # Keep every other row -> 50 rows, labels {0,2,4,...,98}, positions {0..49}
    filtered = base.iloc[::2].copy()
    folds = vfold_cv(filtered, v=V, strata="stratum", seed=1)
    _all_splits_correct(folds, filtered)
    _strata_proportions_preserved(folds, filtered)


# ============================================================================
# No-regression: RangeIndex frame (the previously-working case)
# ============================================================================


def test_stratified_rangeindex_correct_rows(rangeindex_frame):
    """Default RangeIndex stratified vfold still returns correct rows."""
    folds = vfold_cv(rangeindex_frame, v=V, strata="stratum", seed=42)
    _all_splits_correct(folds, rangeindex_frame)


def test_stratified_rangeindex_proportions(rangeindex_frame):
    """Default RangeIndex stratified vfold still preserves proportions."""
    folds = vfold_cv(rangeindex_frame, v=V, strata="stratum", seed=42)
    _strata_proportions_preserved(folds, rangeindex_frame)
