"""Combinatorial purged CV: C(N, k) splits, path map, and qs-omega parity.

The reference functions are a verbatim excerpt of ``cpcv_groups``, ``cpcv_splits``,
``cpcv_path_map`` and ``n_cpcv_paths`` from qs-omega
``main/strategy_lab/validation.py`` at 7350089cd82f9da3490eb61881c696f9ee5112c6.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    CPCVSplit,
    RSplit,
    audit_resamples,
    combinatorial_purged_cv,
    cpcv_groups,
    cpcv_path_map,
    cpcv_splits,
    n_cpcv_paths,
)


def _qs_n_cpcv_paths(n_groups: int, k_test: int) -> int:
    return comb(n_groups - 1, k_test - 1)


def _qs_cpcv_groups(dates: pd.DatetimeIndex, n_groups: int) -> list:
    dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    if n_groups < 2 or len(dates) < n_groups:
        raise ValueError(
            f"need >= 2 groups and >= n_groups dates (got N={n_groups}, {len(dates)} dates)"
        )
    return [dates[idx] for idx in np.array_split(np.arange(len(dates)), n_groups)]


def _qs_cpcv_splits(dates, n_groups, k_test, horizon, embargo) -> list:
    if not 1 <= k_test < n_groups:
        raise ValueError(f"k_test must be in [1, n_groups) (got k={k_test}, N={n_groups})")
    dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    groups = _qs_cpcv_groups(dates, n_groups)
    pos = {g: (dates.get_loc(grp[0]), dates.get_loc(grp[-1])) for g, grp in enumerate(groups)}
    n = len(dates)
    splits = []
    for i, test in enumerate(combinations(range(n_groups), k_test)):
        blocked = np.zeros(n, dtype=bool)
        for g in test:
            s, e = pos[g]
            blocked[max(0, s - horizon) : min(n, e + embargo + 1)] = True
        test_dates = pd.DatetimeIndex(np.concatenate([groups[g].values for g in test]))
        splits.append((i, tuple(test), dates[~blocked], test_dates))
    return splits


def _qs_cpcv_path_map(n_groups: int, k_test: int) -> list:
    splits = list(combinations(range(n_groups), k_test))
    by_group = {g: [] for g in range(n_groups)}
    for i, test in enumerate(splits):
        for g in test:
            by_group[g].append(i)
    phi = _qs_n_cpcv_paths(n_groups, k_test)
    return [{g: by_group[g][p] for g in range(n_groups)} for p in range(phi)]


def _dates(n=12):
    return pd.date_range("2020-01-01", periods=n, freq="D")


def _frame(n=12, symbols=("A",)):
    dates = _dates(n)
    rows = []
    for sym in symbols:
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "y": float(i)})
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _codes(audit):
    return {f.code for f in audit.findings}


def _min_blocked_gap(cv) -> int:
    gaps = []
    for fold in cv:
        inn = np.asarray(fold.split.in_id)
        out = np.asarray(fold.split.out_id)
        ordered = np.sort(np.unique(out))
        cuts = np.flatnonzero(np.diff(ordered) > 1) + 1
        for part in np.split(ordered, cuts):
            lo, hi = int(part[0]), int(part[-1])
            before = inn[inn < lo]
            after = inn[inn > hi]
            if len(before):
                gaps.append(lo - int(before.max()) - 1)
            if len(after):
                gaps.append(int(after.min()) - hi - 1)
    assert gaps
    return min(gaps)


def test_hand_example_12_dates():
    """12 dates, N=4, k=2, horizon=1, embargo=1. Worked by hand from the purge slice."""
    dates = _dates(12)
    splits = cpcv_splits(dates, 4, 2, 1, 1)
    assert len(splits) == comb(4, 2) == 6
    by_groups = {sp.test_groups: sp for sp in splits}
    assert list(by_groups[(0, 1)].train_dates) == list(dates[[7, 8, 9, 10, 11]])
    assert list(by_groups[(0, 1)].test_dates) == list(dates[0:6])
    assert list(by_groups[(0, 2)].train_dates) == list(dates[[4, 10, 11]])
    assert list(by_groups[(0, 2)].test_dates) == list(dates[[0, 1, 2, 6, 7, 8]])
    assert by_groups[(1, 3)].test_groups == (1, 3)


def test_parity_with_qs_omega_reference():
    cases = [
        (12, 4, 2, 1, 1),
        (50, 6, 2, 5, 5),
        (31, 5, 1, 0, 3),
        (40, 5, 3, 2, 4),
        (17, 3, 2, 4, 0),
    ]
    for n, groups, k, horizon, embargo in cases:
        dates = _dates(n)
        ours = cpcv_splits(dates, groups, k, horizon, embargo)
        ref = _qs_cpcv_splits(dates, groups, k, horizon, embargo)
        assert len(ours) == len(ref) == comb(groups, k)
        for got, expected in zip(ours, ref):
            assert isinstance(got, CPCVSplit)
            assert (got.index, got.test_groups) == (expected[0], expected[1])
            assert list(got.train_dates) == list(expected[2])
            assert list(got.test_dates) == list(expected[3])
        assert cpcv_path_map(groups, k) == _qs_cpcv_path_map(groups, k)
        assert n_cpcv_paths(groups, k) == _qs_n_cpcv_paths(groups, k)
        assert [list(g) for g in cpcv_groups(dates, groups)] == [
            list(g) for g in _qs_cpcv_groups(dates, groups)
        ]


def test_path_map_uses_every_test_group_once():
    for n, k in [(4, 2), (6, 2), (5, 1), (5, 3), (7, 3)]:
        paths = cpcv_path_map(n, k)
        assert len(paths) == comb(n - 1, k - 1) == n_cpcv_paths(n, k)
        splits = list(combinations(range(n), k))
        used = {}
        for path in paths:
            assert set(path) == set(range(n))
            for g, split_index in path.items():
                assert g in splits[split_index]
                used[(split_index, g)] = used.get((split_index, g), 0) + 1
        for i, test in enumerate(splits):
            for g in test:
                assert used[(i, g)] == 1


def test_frame_splits_match_calendar_and_keep_whole_dates():
    df = _frame(12, symbols=("A", "B"))
    cv = combinatorial_purged_cv(df, "date", n_groups=4, k_test=2, horizon=1, embargo=1)
    assert len(cv) == 6
    assert cv.path_map == cpcv_path_map(4, 2)
    assert cv.test_groups[0] == (0, 1)
    calendar = cpcv_splits(df["date"], 4, 2, 1, 1)
    counts = df.groupby("date").size()
    for fold, spec in zip(cv, calendar):
        assert isinstance(fold, RSplit)
        train_dates = set(fold.training()["date"])
        test_dates = set(fold.testing()["date"])
        assert train_dates == set(spec.train_dates)
        assert test_dates == set(spec.test_dates)
        assert train_dates.isdisjoint(test_dates)
        assert fold.testing().groupby("date").size().eq(counts.loc[sorted(test_dates)]).all()
        held = set(df["date"]) - train_dates - test_dates
        assert held.isdisjoint(train_dates | test_dates)


def test_audit_clean_at_the_stated_horizon_and_warns_past_it():
    df = _frame(12)
    cv = combinatorial_purged_cv(df, "date", n_groups=4, k_test=2, horizon=1, embargo=1)
    clean = audit_resamples(cv, date_column="date", target_horizon=1)
    assert clean.scheme == "blocked"
    assert clean.ok
    assert "insufficient_gap" not in _codes(clean)
    assert clean.findings == []
    # Every purged or embargoed boundary in this example is exactly one date.
    assert _min_blocked_gap(cv) == 1
    tight = audit_resamples(cv, date_column="date", target_horizon=2)
    assert "insufficient_gap" in _codes(tight)
    assert tight.ok


def test_panel_audit_horizon_is_at_least_the_date_horizon():
    df = _frame(12, symbols=("A", "B", "C"))
    horizon = 1
    cv = combinatorial_purged_cv(df, "date", n_groups=4, k_test=2, horizon=horizon, embargo=horizon)
    gap = _min_blocked_gap(cv)
    assert gap >= horizon
    clean = audit_resamples(cv, date_column="date", target_horizon=horizon)
    assert clean.ok and "insufficient_gap" not in _codes(clean)
    # State the actual row gap as well: one purged date has one row per symbol.
    assert gap == horizon * 3
    wider = audit_resamples(cv, date_column="date", target_horizon=gap)
    assert "insufficient_gap" not in _codes(wider)
    assert "insufficient_gap" in _codes(
        audit_resamples(cv, date_column="date", target_horizon=gap + 1)
    )


def test_zero_horizon_covers_every_row():
    df = _frame(20)
    cv = combinatorial_purged_cv(df, "date", n_groups=5, k_test=2, horizon=0, embargo=0)
    for fold in cv:
        inn = set(fold.split.in_id)
        out = set(fold.split.out_id)
        assert inn.isdisjoint(out)
        assert inn | out == set(range(len(df)))


def test_validation_errors():
    df = _frame(12)
    with pytest.raises(ValueError, match="k_test"):
        combinatorial_purged_cv(df, "date", n_groups=4, k_test=4)
    with pytest.raises(ValueError, match="n_groups"):
        cpcv_splits(_dates(5), n_groups=1, k_test=1, horizon=0, embargo=0)
    with pytest.raises(ValueError, match="n_groups dates"):
        cpcv_groups(_dates(3), 5)
    with pytest.raises(ValueError, match="horizon"):
        combinatorial_purged_cv(df, "date", horizon=-1)
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    with pytest.raises(ValueError, match="not sorted"):
        combinatorial_purged_cv(shuffled, "date", n_groups=4, k_test=2)
    with pytest.raises(ValueError, match="not found"):
        combinatorial_purged_cv(df, "missing")
    with pytest.raises(ValueError, match="datetime"):
        combinatorial_purged_cv(df.assign(date=df["date"].astype(str)), "date")


def test_drop_na_target_removes_the_row_before_grouping():
    df = _frame(12)
    df.loc[0, "y"] = np.nan
    with pytest.warns(UserWarning, match="Dropped 1"):
        cv = combinatorial_purged_cv(
            df, "date", n_groups=4, k_test=2, horizon=1, embargo=1, target="y"
        )
    assert len(cv[0].split.data) == len(df) - 1
    assert cv[0].split.data["y"].notna().all()
