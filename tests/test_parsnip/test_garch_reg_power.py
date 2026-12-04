"""garch_reg ``power``: spec validation, arch pass-through, simulated multi-step forecasts."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from py_parsnip import garch_reg

needs_arch = pytest.mark.skipif(
    importlib.util.find_spec("arch") is None, reason="arch is not installed"
)


def test_power_default_and_signature_position():
    assert garch_reg().args["power"] == 2.0
    import inspect

    names = list(inspect.signature(garch_reg).parameters)
    assert names.index("power") == names.index("vol") + 1
    assert names[-1] == "engine" and names.index("ma_order") == names.index("power") + 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vol": "egarch", "power": 1.5},
        {"vol": "aparch", "power": 1.0},
        {"vol": "harch", "power": 1.5},
        {"power": 0.0},
        {"power": -1.0},
    ],
)
def test_invalid_power_raises(kwargs):
    with pytest.raises(ValueError):
        garch_reg(**kwargs)


@pytest.mark.parametrize("vol", ["garch", "gjr", "figarch"])
def test_power_accepted_for_power_families(vol):
    assert garch_reg(vol=vol, power=1.0).args["power"] == 1.0


def test_vol_kwargs_pass_power_only_where_arch_takes_it():
    from py_parsnip.engines.arch_garch import _vol_kwargs

    for vol in ("garch", "gjr", "figarch"):
        assert _vol_kwargs(vol, {"power": 1.0, "o": 1})["power"] == 1.0
    for vol in ("egarch", "aparch", "harch"):
        assert "power" not in _vol_kwargs(vol, {})


def test_persistence_is_none_off_power_two():
    from py_parsnip.engines.arch_garch import _persistence

    params = pd.Series({"alpha[1]": 0.1, "beta[1]": 0.8, "gamma[1]": 0.1})
    assert _persistence("gjr", params, 2.0) == pytest.approx(0.95)
    assert _persistence("gjr", params, 1.0) is None


def _sim(n=2000, seed=3):
    rng = np.random.default_rng(seed)
    h, r = 0.5, np.empty(n)
    for t in range(n):
        e = np.sqrt(h) * rng.standard_normal()
        r[t] = e
        h = 0.05 + 0.05 * e**2 + 0.85 * h
    return pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=n), "r": r})


@needs_arch
def test_power_one_matches_direct_arch_and_forecasts_deterministically():
    from arch import arch_model

    df = _sim()
    fit = garch_reg(vol="gjr", o=1, power=1.0, mean="zero").fit(df, "r ~ date")
    ref = arch_model(
        df["r"].to_numpy() * fit.fit_data["scale"],
        mean="Zero",
        vol="GARCH",
        p=1,
        o=1,
        q=1,
        power=1.0,
        rescale=False,
    ).fit(disp="off", show_warning=False)
    np.testing.assert_allclose(
        fit.fit_data["result"].params.values, ref.params.values, rtol=1e-6, atol=1e-8
    )
    fut = pd.DataFrame(
        {"date": pd.bdate_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=4)}
    )
    p1, p2 = fit.predict(fut), fit.predict(fut)
    assert len(p1) == 4 and (p1[".pred_variance"] > 0).all()
    pd.testing.assert_frame_equal(p1, p2)
    assert fit.fit_data["power"] == 1.0
