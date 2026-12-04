"""drop_na_target warns only when passed explicitly without target=."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    initial_time_split,
    time_series_cv,
    time_series_nested_cv,
    time_series_global_cv,
    vfold_cv,
)
from py_rsample.purged_cv import purged_cv
from py_rsample.vfold_cv import group_vfold_cv


def _df(n=60, groups=False):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "y": rng.normal(size=n)}
    )
    if groups:
        d["g"] = np.where(np.arange(n) % 2 == 0, "a", "b")
    return d


CALLS = {
    "initial_time_split": lambda d, **k: initial_time_split(d, date_column="date", **k),
    "time_series_cv": lambda d, **k: time_series_cv(
        d, date_column="date", initial=30, assess=10, skip=10, **k
    ),
    "vfold_cv": lambda d, **k: vfold_cv(d, v=3, **k),
    "purged": lambda d, **k: purged_cv(d, date_column="date", v=3, **k),
    "group_vfold_cv": lambda d, **k: group_vfold_cv(
        d.assign(g=np.arange(len(d)) % 6), group_col="g", v=3, **k
    ),
}


def _msgs(w):
    return [x for x in w if "drop_na_target" in str(x.message) and "no effect" in str(x.message)]


@pytest.mark.parametrize("name", list(CALLS))
def test_explicit_without_target_warns_once(name):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CALLS[name](_df(), drop_na_target=True)
    assert len(_msgs(w)) == 1


@pytest.mark.parametrize("name", list(CALLS))
def test_default_does_not_warn(name):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CALLS[name](_df())
    assert not _msgs(w)


@pytest.mark.parametrize("name", list(CALLS))
def test_explicit_with_target_does_not_warn_and_still_drops(name):
    d = _df()
    d.loc[3, "y"] = np.nan
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CALLS[name](d, target="y", drop_na_target=True)
    assert not _msgs(w)
    assert any("Dropped 1 row" in str(x.message) for x in w)


def test_global_and_nested_warn_once():
    d = _df(120, groups=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        time_series_global_cv(
            d,
            group_col="g",
            date_column="date",
            initial=30,
            assess=10,
            skip=10,
            drop_na_target=False,
        )
    assert len(_msgs(w)) == 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        time_series_nested_cv(
            d,
            group_col="g",
            date_column="date",
            initial=20,
            assess=5,
            skip=5,
            drop_na_target=False,
        )
    assert len(_msgs(w)) == 1
