"""Tests for purged and embargoed time-series cross-validation (L-14)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_rsample import RSplit, purged_cv, PurgedCV

DATA_CSV = Path(__file__).resolve().parents[2] / "_md/__data/european_gas_demand_weather_data.csv"


def _frame(n=20):
    return pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "y": np.arange(n, dtype=float)}
    )


def _ids(fold):
    s = fold.split
    return list(s.in_id), list(s.out_id)


def test_known_answer_20_rows():
    cv = purged_cv(_frame(), "date", v=4, purge=2, embargo=1)
    assert isinstance(cv, PurgedCV) and len(cv) == 4
    assert all(isinstance(f, RSplit) for f in cv)
    exp = [
        (list(range(6, 20)), list(range(0, 5))),
        (list(range(0, 3)) + list(range(11, 20)), list(range(5, 10))),
        (list(range(0, 8)) + list(range(16, 20)), list(range(10, 15))),
        (list(range(0, 13)), list(range(15, 20))),
    ]
    for fold, (tr, te) in zip(cv, exp):
        assert _ids(fold) == (tr, te)
    assert cv[0].split.id == "Fold01"


def test_property_no_train_within_purge_or_embargo():
    for n, v, purge, emb in [(50, 5, 3, 2), (47, 4, 0, 4), (30, 6, 5, 0), (100, 10, 7, 7)]:
        cv = purged_cv(_frame(n), "date", v=v, purge=purge, embargo=emb)
        for f in cv:
            tr, te = map(np.asarray, _ids(f))
            assert len(set(tr) & set(te)) == 0
            lo, hi = te.min(), te.max()
            assert not np.any((tr >= lo - purge) & (tr < lo))
            assert not np.any((tr > hi) & (tr <= hi + emb))
            assert not np.any((tr >= lo) & (tr <= hi))


def test_zero_purge_embargo_is_blocked_kfold():
    cv = purged_cv(_frame(20), "date", v=4, purge=0, embargo=0)
    for i, f in enumerate(cv):
        tr, te = _ids(f)
        assert te == list(range(5 * i, 5 * i + 5))
        assert tr == [j for j in range(20) if j not in te]


def test_period_string_purge():
    cv = purged_cv(_frame(20), "date", v=4, purge="2 days", embargo="1 day")
    ref = purged_cv(_frame(20), "date", v=4, purge=2, embargo=1)
    for a, b in zip(cv, ref):
        assert _ids(a) == _ids(b)


def test_drop_na_target_and_validation():
    d = _frame(20)
    d.loc[3, "y"] = np.nan
    with pytest.warns(UserWarning):
        cv = purged_cv(d, "date", v=3, target="y")
    assert sum(len(f.split.out_id) for f in cv) == 19
    with pytest.raises(ValueError):
        purged_cv(_frame(5), "date", v=10)
    with pytest.raises(ValueError):
        purged_cv(_frame(20), "date", v=4, purge=-1)
    with pytest.raises(ValueError):
        purged_cv(_frame(20), "nope", v=4)


def test_real_data_fit_resamples():
    if not DATA_CSV.is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    from py_parsnip import linear_reg
    from py_workflows import workflow
    from py_tune import fit_resamples

    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    df = df[df["country"] == "Germany"].sort_values("date").reset_index(drop=True)
    df = df[["date", "temperature", "wind_speed", "gas_demand"]].dropna().reset_index(drop=True)
    cv = purged_cv(df, "date", v=4, purge=7, embargo=7, target="gas_demand")
    wf = workflow().add_formula("gas_demand ~ temperature + wind_speed").add_model(linear_reg())
    res = fit_resamples(wf, cv)
    metrics = res.collect_metrics()
    assert len(metrics) > 0 and "rmse" in set(metrics["metric"])
