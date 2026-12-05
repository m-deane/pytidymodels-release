"""Review fix #10: ``vfold_cv(strata=)`` must not produce empty folds.

Before the fix every stratum restarted its round-robin at fold 0 and numeric
strata were never binned, so 100 continuous values with ``v=5`` gave test
sizes ``[100, 0, 0, 0, 0]`` and 10 strata of 3 rows gave ``[10, 10, 10, 0, 0]``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_rsample import vfold_cv
from py_rsample.vfold_cv import _stratified_fold_assignment


def _sizes(folds):
    return [len(s.testing()) for s in folds], [len(s.training()) for s in folds]


def test_continuous_strata_balanced_folds():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"y": rng.normal(size=100), "x": rng.normal(size=100)})
    folds = vfold_cv(data, v=5, strata="y", seed=1)
    test_sizes, train_sizes = _sizes(folds)
    assert test_sizes == [20, 20, 20, 20, 20]
    assert train_sizes == [80, 80, 80, 80, 80]
    # Every fold sees the outcome's range: each holds rows from all 4 quartile bins.
    bins = pd.qcut(data["y"], 4, labels=False)
    for split in folds:
        assert set(bins.iloc[split._split.out_id]) == {0, 1, 2, 3}


def test_small_strata_rotate_across_folds():
    data = pd.DataFrame({"g": np.repeat(list("abcdefghij"), 3), "x": np.arange(30)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        folds = vfold_cv(data, v=5, strata="g", seed=1)
    test_sizes, _ = _sizes(folds)
    assert test_sizes == [6, 6, 6, 6, 6]


def test_folds_partition_rows():
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"y": rng.gamma(2.0, size=57), "x": np.arange(57)})
    folds = vfold_cv(data, v=4, strata="y", seed=3)
    out = np.concatenate([s._split.out_id for s in folds])
    assert sorted(out.tolist()) == list(range(57))
    assert min(len(s._split.out_id) for s in folds) >= 14


def test_categorical_strata_proportions_kept():
    data = pd.DataFrame({"g": np.repeat(["a", "b"], [60, 40]), "x": np.arange(100)})
    folds = vfold_cv(data, v=5, strata="g", seed=1)
    for split in folds:
        test = split.testing()
        assert len(test) == 20
        assert (test["g"] == "a").sum() == 12


def test_missing_strata_rows_are_assessed():
    rng = np.random.default_rng(5)
    values = rng.normal(size=20)
    values[[2, 7, 11, 15]] = np.nan
    data = pd.DataFrame({"s": values, "x": np.arange(20)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        folds = vfold_cv(data, v=4, strata="s", seed=5)
    out = np.concatenate([s._split.out_id for s in folds])
    assert sorted(out.tolist()) == list(range(20))


def test_split_args_record_breaks_and_pool():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"y": rng.normal(size=60)})
    folds = vfold_cv(data, v=3, strata="y", seed=1, breaks=3, pool=0.05)
    assert folds[0].split_args["breaks"] == 3
    assert folds[0].split_args["pool"] == 0.05


def test_empty_fold_guard_raises():
    data = pd.DataFrame({"g": ["a", "a", "b"]})
    with pytest.raises(ValueError, match="empty"):
        _stratified_fold_assignment(data, "g", v=5, rng=np.random.default_rng(0))


def test_unstratified_assignment_unchanged_for_seed():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"y": rng.normal(size=100), "x": np.arange(100)})
    folds = vfold_cv(data, v=5, seed=7)
    # Recorded on the code before the stratification fix.
    assert [sorted(s.testing()["x"])[:4] for s in folds] == [
        [1, 2, 4, 10],
        [6, 7, 12, 16],
        [0, 8, 14, 20],
        [3, 9, 13, 27],
        [5, 11, 15, 18],
    ]
