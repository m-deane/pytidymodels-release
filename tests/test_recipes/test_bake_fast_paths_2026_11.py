"""step_normalize and step_naomit bake fast paths give the same frames as before.

Both steps now do their arithmetic on one 2-D numpy array when every column is a
plain numpy number and the names are unique. These tests compare each step with
the pandas code it used before, which is reproduced here as the reference.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.naomit import _any_inf_rows
from py_recipes.steps.normalize import _apply_affine


def _frame(kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 40
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": rng.normal(size=n),
            "a": rng.normal(10, 3, n),
            "b": rng.integers(0, 50, n),
            "c": rng.random(n) > 0.5,
            "g": rng.choice(["x", "y"], n),
        }
    )
    if kind == "extension":
        df["e"] = pd.array(rng.choice([1.5, 2.5, None], n), dtype="Float64")
    if kind == "constant":
        df["k"] = 3.0
    df.attrs["outcome"] = "y"
    return df


@pytest.mark.parametrize("kind", ["plain", "extension", "constant"])
@pytest.mark.parametrize("method", ["zscore", "minmax"])
def test_normalize_bake_matches_pandas_assignment(kind, method):
    train = _frame(kind)
    test = _frame(kind).iloc[5:30]
    prepped = recipe(train, "y ~ .").step_normalize(method=method).prep(train)
    step = prepped.prepared_steps[-1]
    baked = step.bake(test)

    cols = [c for c in step.columns if c in test.columns]
    idx = [step.columns.index(c) for c in cols]
    expected = test.copy()
    if method == "zscore":
        expected[cols] = (expected[cols] - step.scaler.mean_[idx]) / step.scaler.scale_[idx]
    else:
        rng_ = step.scaler.data_range_[idx].copy()
        rng_[rng_ == 0] = 1.0
        expected[cols] = (expected[cols] - step.scaler.data_min_[idx]) / rng_
    pd.testing.assert_frame_equal(baked, expected, check_exact=True)
    assert baked.attrs == test.attrs
    assert baked is not test


def test_apply_affine_falls_back_for_duplicate_names():
    df = pd.DataFrame(np.arange(12.0).reshape(4, 3), columns=["a", "a", "b"])
    out = _apply_affine(df, df.copy(), ["b"], np.array([1.0]), np.array([2.0]))
    expected = df.copy()
    expected[["b"]] = (expected[["b"]] - 1.0) / 2.0
    pd.testing.assert_frame_equal(out, expected, check_exact=True)


def _old_inf_mask(frame, cols):
    return frame[cols].apply(lambda col: np.isinf(col)).any(axis=1)


@pytest.mark.parametrize("case", ["float", "mixed", "extension", "duplicate", "index"])
def test_inf_mask_matches_per_column_apply(case):
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(size=(30, 4)), columns=["a", "b", "c", "d"])
    df.iloc[2, 1] = np.inf
    df.iloc[17, 3] = -np.inf
    cols = ["a", "b", "c", "d"]
    if case == "mixed":
        df["i"] = rng.integers(0, 3, 30)
        df["t"] = rng.random(30) > 0.5
        cols += ["i", "t"]
    elif case == "extension":
        df["e"] = pd.array([1.0, None] * 15, dtype="Float64")
        cols += ["e"]
    elif case == "duplicate":
        df.columns = ["a", "a", "c", "d"]
        cols = ["a", "c", "d"]
    elif case == "index":
        df.index = pd.date_range("2021", periods=30, freq="W")
    pd.testing.assert_series_equal(_any_inf_rows(df, cols), _old_inf_mask(df, cols))


def test_naomit_drops_the_same_rows():
    df = _frame("plain")
    df.loc[4, "a"] = np.inf
    df.loc[9, "a"] = np.nan
    df.loc[12, "b"] = 7
    rec = recipe(df, "y ~ .").step_naomit().prep(df)
    baked = rec.bake(df)
    assert list(baked.index) == [i for i in df.index if i not in (4, 9)]
