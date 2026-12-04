import numpy as np
import pytest
from scipy import stats

from py_yardstick import dm_test
from ._gas import germany, ols_errors


def ref_dm(e1, e2, h):  # reference from frontier.md Proof 2
    d = e1**2 - e2**2
    n = len(d)
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    s = dbar / np.sqrt(v)
    s *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * (1 - stats.t.cdf(abs(s), n - 1))


def _get(df, m):
    return float(df.loc[df["metric"] == m, "value"].iloc[0])


def test_known_answer_h1_no_hln():
    # d = e1^2 - e2^2 = [3, 3, 1, 1] -> dbar=2, var0=1, v=1/4, stat=4 (no HLN, h=1)
    e1 = np.array([2.0, 2.0, 1.0, 1.0]) * np.array([1, -1, 1, -1])
    e2 = np.array([1.0, 1.0, 0.0, 0.0])
    r = dm_test(e1, e2, h=1, hln=False)
    assert _get(r, "dm_statistic") == pytest.approx(4.0)
    assert _get(r, "p_value") == pytest.approx(2 * (1 - stats.norm.cdf(4.0)))
    assert list(r.columns) == ["metric", "value"]


def test_antisymmetry_and_identical():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=60), rng.normal(size=60) * 1.5
    s1 = _get(dm_test(a, b, h=3), "dm_statistic")
    s2 = _get(dm_test(b, a, h=3), "dm_statistic")
    assert s1 == pytest.approx(-s2)
    assert np.isnan(_get(dm_test(a, a, h=1), "dm_statistic"))


def test_validation():
    with pytest.raises(ValueError):
        dm_test([1, 2, 3], [1, 2], h=1)
    with pytest.raises(ValueError):
        dm_test([1, 2, 3], [1, 2, 3], h=0)


def test_real_data_matches_reference_1e6():
    df = germany()
    y, p1 = ols_errors(df, ["temperature", "lag7"])
    _, p2 = ols_errors(df, ["hdd", "lag7"])
    e1, e2 = y - p1, y - p2
    s, p = ref_dm(e1, e2, 7)
    r = dm_test(e1, e2, h=7)
    assert _get(r, "dm_statistic") == pytest.approx(s, abs=1e-6)
    assert _get(r, "p_value") == pytest.approx(p, abs=1e-6)
    assert 0 <= p <= 1
