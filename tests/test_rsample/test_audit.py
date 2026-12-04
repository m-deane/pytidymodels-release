"""Tests for py_rsample.audit_resamples (real folds from the real splitters)."""

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    RSplit,
    Split,
    audit_resamples,
    group_vfold_cv,
    purged_cv,
    time_series_cv,
    vfold_cv,
)


@pytest.fixture
def daily():
    n = 120
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "y": rng.normal(size=n),
            "g": np.repeat(["a", "b", "c", "d", "e", "f"], n // 6),
        }
    )


def _codes(audit):
    return {f.code for f in audit.findings}


def test_clean_time_series_cv_is_ok(daily):
    cv = time_series_cv(daily, "date", initial=60, assess=10, skip=10, lag=3)
    audit = audit_resamples(cv, date_column="date", target_horizon=3)
    assert audit.scheme == "forward"
    assert audit.n_folds == len(cv)
    assert audit.ok
    assert audit.findings == []


def test_insufficient_gap_warns_when_lag_smaller_than_horizon(daily):
    cv = time_series_cv(daily, "date", initial=60, assess=10, skip=10, lag=0)
    audit = audit_resamples(cv, date_column="date", target_horizon=5)
    assert audit.ok  # a warning, not an error
    assert "insufficient_gap" in _codes(audit)
    assert all(f.severity == "warning" for f in audit.findings)


def test_overlap_is_an_error(daily):
    sp = Split(
        data=daily,
        in_id=np.arange(0, 50),
        out_id=np.arange(45, 60),
        id="Bad01",
    )
    audit = audit_resamples([RSplit(sp)], date_column="date", scheme="forward")
    assert not audit.ok
    assert "train_test_overlap" in _codes(audit)
    assert "test_not_after_train" in _codes(audit)


def test_test_before_train_is_look_ahead(daily):
    sp = Split(data=daily, in_id=np.arange(60, 100), out_id=np.arange(0, 20), id="Rev01")
    audit = audit_resamples([RSplit(sp)], date_column="date", scheme="forward")
    assert not audit.ok
    assert "test_not_after_train" in _codes(audit)


def test_unsorted_dates_flagged(daily):
    shuffled = daily.sample(frac=1.0, random_state=1).reset_index(drop=True)
    sp = Split(data=shuffled, in_id=np.arange(0, 60), out_id=np.arange(60, 80), id="S01")
    audit = audit_resamples([RSplit(sp)], date_column="date", scheme="forward")
    assert "unsorted_dates" in _codes(audit)
    assert not audit.ok


def test_purged_cv_with_enough_purge_is_clean(daily):
    cv = purged_cv(daily, date_column="date", v=4, purge=5, embargo=5)
    audit = audit_resamples(cv, date_column="date", target_horizon=5)
    assert audit.scheme == "blocked"
    assert audit.ok
    assert "insufficient_gap" not in _codes(audit)


def test_purged_cv_without_purge_warns(daily):
    cv = purged_cv(daily, date_column="date", v=4, purge=0, embargo=0)
    audit = audit_resamples(cv, date_column="date", target_horizon=5)
    assert "insufficient_gap" in _codes(audit)


def test_blocked_audit_checks_each_contiguous_test_run(daily):
    """A hole inside the test span is a real gap, not covered by the outer envelope.

    Outer purge/embargo are 5 rows. The train rows sitting between the two test
    runs leave only 1 row after the first run, which the envelope (min/max of
    every test row) would not see.
    """
    test_a = np.arange(20, 25)
    test_b = np.arange(40, 45)
    train = np.concatenate([np.arange(0, 15), np.arange(26, 28), np.arange(50, 60)])
    sp = Split(data=daily, in_id=train, out_id=np.concatenate([test_a, test_b]), id="Hole01")
    audit = audit_resamples([RSplit(sp)], date_column="date", target_horizon=5, scheme="blocked")
    assert "insufficient_gap" in _codes(audit)
    assert audit.ok


def test_group_vfold_has_no_group_leakage(daily):
    cv = group_vfold_cv(daily, group_col="g", v=3, seed=1)
    audit = audit_resamples(cv, scheme="grouped", group_column="g")
    assert audit.ok


def test_plain_vfold_flagged_when_audited_as_grouped(daily):
    cv = vfold_cv(daily, v=3, seed=1)
    audit = audit_resamples(cv, scheme="grouped", group_column="g")
    assert not audit.ok
    assert "group_leakage" in _codes(audit)


def test_non_monotonic_folds_warn(daily):
    later = Split(data=daily, in_id=np.arange(0, 70), out_id=np.arange(70, 80), id="F1")
    earlier = Split(data=daily, in_id=np.arange(0, 40), out_id=np.arange(40, 50), id="F2")
    audit = audit_resamples([RSplit(later), RSplit(earlier)], date_column="date", scheme="forward")
    assert "non_monotonic_folds" in _codes(audit)


def test_empty_object_and_bad_arguments(daily):
    assert not audit_resamples([], scheme="forward").ok
    cv = time_series_cv(daily, "date", initial=60, assess=10, skip=10)
    with pytest.raises(ValueError, match="scheme"):
        audit_resamples(cv, scheme="nope")
    with pytest.raises(ValueError, match="target_horizon"):
        audit_resamples(cv, target_horizon=-1)
    with pytest.raises(ValueError, match="not found"):
        audit_resamples(cv, date_column="missing")


def test_to_dict_and_dataframe_shape(daily):
    cv = time_series_cv(daily, "date", initial=60, assess=10, skip=10, lag=0)
    audit = audit_resamples(cv, date_column="date", target_horizon=5)
    d = audit.to_dict()
    assert set(d) == {"ok", "scheme", "n_folds", "counts", "findings"}
    assert d["counts"]["warning"] == len(audit.findings)
    df = audit.to_dataframe()
    assert list(df.columns) == ["severity", "code", "fold", "message"]
    assert len(df) == len(audit.findings)
