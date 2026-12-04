"""Expanding walk-forward on symbol×date panels, plus the time_series_cv date check.

``time_series_cv`` counts rows, so a repeated date can land in both sides of a
fold. ``VintageCV`` raises on that panel when ``group_by`` is missing (the
panel-collapse guard). ``walk_forward_cv`` scores one full cross-section per
rebalance date instead.

Calendar rebalance dates and the ``date <= anchor - embargo`` training rule are
checked against qs-omega ``engine._rebalance_dates`` / ``_run_walk_forward``
at 7350089cd82f9da3490eb61881c696f9ee5112c6. The splitter does not apply
Strategy Lab's 100-row fit floor; that is a model concern, not a split.
"""

import numpy as np
import pandas as pd
import pytest

from py_backtest.vintage_cv import VintageCV
from py_rsample import RSplit, audit_resamples, time_series_cv, walk_forward_cv


def _qs_rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> list:
    s = pd.Series(dates, index=dates)
    if freq == "weekly":
        key = s.index.to_period("W")
    elif freq == "quarterly":
        key = s.index.to_period("Q")
    else:
        key = s.index.to_period("M")
    last = s.groupby(key).max()
    return list(pd.DatetimeIndex(last.values))


def _panel(n_dates=40, symbols=("A", "B", "C"), freq="D"):
    dates = pd.date_range("2020-01-01", periods=n_dates, freq=freq)
    rows = []
    for sym in symbols:
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "y": float(i), "x": float(i) * 0.1})
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _codes(audit):
    return {f.code for f in audit.findings}


def _forward_gaps(cv) -> list:
    gaps = []
    for fold in cv:
        inn = np.asarray(fold.split.in_id)
        out = np.asarray(fold.split.out_id)
        gaps.append(int(out.min()) - int(inn.max()) - 1)
    return gaps


def test_time_series_cv_splits_a_duplicate_date_and_vintage_cv_refuses_the_panel():
    """#338 guard: VintageCV will not collapse a panel; time_series_cv still counts rows."""
    panel = _panel(12, symbols=("A", "B", "C"))
    cv = time_series_cv(panel, "date", initial=10, assess=5, lag=0)
    train, test = cv[0].training(), cv[0].testing()
    shared = set(train["date"]) & set(test["date"])
    assert len(shared) == 1
    shared_date = shared.pop()
    assert (train["date"] == shared_date).sum() < (panel["date"] == shared_date).sum()
    assert (test["date"] == shared_date).sum() >= 1
    audit = audit_resamples(cv, date_column="date", scheme="forward")
    assert "test_not_after_train" in _codes(audit)

    vintage = panel.copy()
    vintage["as_of"] = vintage["date"]
    with pytest.raises(ValueError, match="group_by"):
        VintageCV(vintage, as_of_col="as_of", date_column="date", initial=4, assess=2)

    # Several revisions of one series are vintage history, not a panel, and do not raise.
    one = panel.loc[panel["symbol"] == "A", ["date", "y"]].copy()
    revised = one.copy()
    revised["as_of"] = revised["date"] + pd.Timedelta(days=1)
    one["as_of"] = one["date"]
    history = pd.concat([one, revised], ignore_index=True).sort_values(["date", "as_of"])
    VintageCV(history, as_of_col="as_of", date_column="date", initial=4, assess=2)


def test_walk_forward_scores_one_cross_section_and_passes_the_stated_horizon():
    panel = _panel(40, symbols=("A", "B"))
    embargo = 2
    cv = walk_forward_cv(panel, "date", rebalance=5, embargo=embargo, retrain_every=1, min_train=0)
    assert len(cv) > 0
    assert all(isinstance(f, RSplit) for f in cv)
    symbols = {"A", "B"}
    counts = panel.groupby("date").size()
    for fold, rebalance_date, anchor in zip(cv, cv.rebalance_dates, cv.anchors):
        test = fold.testing()
        train = fold.training()
        assert test["date"].nunique() == 1
        assert test["date"].iloc[0] == rebalance_date
        assert set(test["symbol"]) == symbols
        assert len(test) == int(counts.loc[rebalance_date])
        assert set(train["date"]).isdisjoint(set(test["date"]))
        assert anchor == rebalance_date
        inn = np.asarray(fold.split.in_id)
        out = np.asarray(fold.split.out_id)
        assert list(inn) == list(range(int(inn.max()) + 1))
        assert list(out) == list(range(int(out.min()), int(out.max()) + 1))
        assert out.min() > inn.max()

    gap = min(_forward_gaps(cv))
    assert gap == embargo * 2  # two symbols on each held-out date
    assert cv.embargo_dates == embargo
    clean = audit_resamples(cv, date_column="date", target_horizon=embargo)
    assert clean.scheme == "forward"
    assert clean.ok
    assert clean.findings == []
    assert "insufficient_gap" not in _codes(clean)
    warned = audit_resamples(cv, date_column="date", target_horizon=gap + 1)
    assert "insufficient_gap" in _codes(warned)


def test_retrain_cadence_freezes_the_expanding_cutoff():
    panel = _panel(40, symbols=("A",))
    cv = walk_forward_cv(panel, "date", rebalance=5, embargo=2, retrain_every=2, min_train=4)
    assert cv.retrain_every == 2
    # Eligible dates are far enough that the first scored rebalance has >= 4 train dates.
    assert all(len(set(cv[i].training()["date"])) >= 4 for i in range(0, len(cv), 2))
    for i in range(0, len(cv) - 1, 2):
        assert cv.anchors[i] == cv.anchors[i + 1]
        assert cv[i].training()["date"].max() == cv[i + 1].training()["date"].max()
        assert cv.rebalance_dates[i + 1] > cv.rebalance_dates[i]
        # The later cross-section does not extend training.
        assert cv[i + 1].testing()["date"].iloc[0] > cv[i].training()["date"].max()
    if len(cv) >= 3:
        assert cv[2].training()["date"].max() > cv[0].training()["date"].max()
        assert set(cv[0].training()["date"]) < set(cv[2].training()["date"])


def test_calendar_embargo_and_rebalance_match_qs_walk_forward():
    dates = pd.date_range("2020-01-01", periods=180, freq="D")
    frame = pd.DataFrame({"date": dates, "symbol": "A", "y": np.arange(len(dates), dtype=float)})
    embargo = pd.Timedelta(days=5)
    min_train = pd.Timedelta(days=40)
    for freq in ("weekly", "monthly", "quarterly"):
        cv = walk_forward_cv(
            frame,
            "date",
            rebalance=freq,
            embargo=embargo,
            retrain_every=3,
            min_train=min_train,
        )
        rebals = [d for d in _qs_rebalance_dates(dates, freq) if d >= dates[0] + min_train]
        assert cv.rebalance_dates == rebals
        unique = pd.DatetimeIndex(dates)
        for i, (fold, t) in enumerate(zip(cv, rebals)):
            anchor = rebals[i - (i % 3)]
            assert cv.anchors[i] == anchor
            expected = unique[(unique <= anchor - embargo) & (unique < t)]
            assert list(fold.training()["date"]) == list(expected)
            assert list(fold.testing()["date"]) == [t]
        # On a daily calendar, 5 calendar days of embargo leave 4 dates between
        # a retrain date and its own test date. That is the audit horizon.
        retrain_gaps = [_forward_gaps(cv)[i] for i in range(0, len(cv), 3)]
        assert min(retrain_gaps) == 4
        audit = audit_resamples(cv, date_column="date", target_horizon=4)
        assert audit.ok and "insufficient_gap" not in _codes(audit)


def test_integer_embargo_holds_out_that_many_unique_dates():
    frame = _panel(30, symbols=("A",))
    embargo = 3
    cv = walk_forward_cv(frame, "date", rebalance=1, embargo=embargo, retrain_every=1)
    unique = pd.DatetimeIndex(pd.unique(frame["date"]))
    pos = {d: i for i, d in enumerate(unique)}
    for fold in cv:
        t = fold.testing()["date"].iloc[0]
        last = fold.training()["date"].max()
        assert pos[t] - pos[last] - 1 == embargo
    assert min(_forward_gaps(cv)) == embargo
    assert "insufficient_gap" not in _codes(
        audit_resamples(cv, date_column="date", target_horizon=embargo)
    )


def test_symbol_major_panel_is_rejected():
    panel = _panel(8, symbols=("A", "B")).sort_values(["symbol", "date"]).reset_index(drop=True)
    with pytest.raises(ValueError, match="not sorted"):
        walk_forward_cv(panel, "date", rebalance=4, embargo=1)


def test_validation_and_short_sample():
    frame = _panel(10, symbols=("A",))
    with pytest.raises(ValueError, match="rebalance"):
        walk_forward_cv(frame, "date", rebalance="daily")
    with pytest.raises(ValueError, match="rebalance"):
        walk_forward_cv(frame, "date", rebalance=0)
    with pytest.raises(ValueError, match="retrain_every"):
        walk_forward_cv(frame, "date", retrain_every=0)
    with pytest.raises(ValueError, match="embargo"):
        walk_forward_cv(frame, "date", embargo=-1)
    with pytest.raises(ValueError, match="Not enough data"):
        walk_forward_cv(frame, "date", rebalance=5, embargo=50)
    with pytest.raises(ValueError, match="datetime"):
        walk_forward_cv(frame.assign(date=np.arange(len(frame))), "date")
    with pytest.warns(UserWarning, match="Dropped"):
        dropped = frame.copy()
        dropped.loc[0, "y"] = np.nan
        cv = walk_forward_cv(dropped, "date", rebalance=4, embargo=1, target="y")
    assert len(cv[0].split.data) == len(frame) - 1
