"""frame_records builds exactly the ``to_dict("records")`` rows, column by column."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import frame_records  # noqa: E402


def _same_cell(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    if a is pd.NaT or a is pd.NA or a is None:
        return a is b
    return a == b


def _assert_identical(frame: pd.DataFrame) -> None:
    expected = frame.to_dict("records")
    got = frame_records(frame)
    assert len(got) == len(expected)
    for row_got, row_exp in zip(got, expected):
        assert list(row_got) == list(row_exp)
        for key in row_exp:
            assert _same_cell(row_got[key], row_exp[key]), (key, row_got[key], row_exp[key])


def _mixed(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "tz": pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC"),
            "i": rng.integers(0, 10, n),
            "u": rng.integers(0, 10, n).astype(np.uint8),
            "f": rng.normal(size=n),
            "f32": rng.normal(size=n).astype(np.float32),
            "b": rng.random(n) > 0.5,
            "s": rng.choice(["a", "b", None], n),
            "string": pd.array(rng.choice(["p", None], n), dtype="string"),
            "cat": pd.Categorical(rng.choice(["x", "y"], n)),
            "I": pd.array(rng.choice([1, 2, None], n), dtype="Int64"),
            "F": pd.array(rng.choice([1.5, None], n), dtype="Float64"),
            "boolean": pd.array(rng.choice([True, None], n), dtype="boolean"),
            "td": pd.to_timedelta(rng.integers(0, 5, n), unit="D"),
            "obj_numpy": pd.Series(
                [np.float64(1.0), np.int64(3), None, np.nan] * (n // 4), dtype=object
            ),
            "obj_ts": pd.Series([pd.Timestamp("2021-01-01"), "x", None] * (n // 3), dtype=object),
        }
    )
    frame.loc[::7, "f"] = np.nan
    frame.loc[::11, "date"] = pd.NaT
    return frame


@pytest.mark.parametrize(
    "select",
    [None, ["i"], ["s", "cat"], ["obj_numpy"], ["date", "f", "s"], ["string", "I", "F", "boolean"]],
)
def test_matches_to_dict_records(select):
    frame = _mixed()
    _assert_identical(frame if select is None else frame[select])


def test_edge_shapes():
    frame = _mixed()
    _assert_identical(frame.iloc[:0])
    _assert_identical(frame.iloc[:, :0])
    _assert_identical(frame.set_index("date"))
    dup = frame[["i", "f", "s"]].copy()
    dup.columns = ["a", "a", "s"]
    with pytest.warns(UserWarning):
        expected = dup.to_dict("records")
    with pytest.warns(UserWarning):
        got = frame_records(dup)
    assert len(got) == len(expected)
    for row_got, row_exp in zip(got, expected):
        assert list(row_got) == list(row_exp)
        assert all(_same_cell(row_got[k], row_exp[k]) for k in row_exp)
