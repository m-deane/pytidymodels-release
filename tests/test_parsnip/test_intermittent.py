"""L-3: ADI/CV^2 classification and the TSB method on croston_reg."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import croston_reg
from py_parsnip.utils.intermittent import adi_cv2_classify

DATA = Path(__file__).resolve().parents[2] / "_md" / "__data"


# ---------------------------------------------------------------- classifier
def test_classify_known_answers():
    smooth = adi_cv2_classify([10, 11, 9, 10, 12, 10])
    assert smooth["category"] == "smooth" and smooth["adi"] == 1.0
    erratic = adi_cv2_classify([1, 30, 2, 40, 1, 25])
    assert erratic["category"] == "erratic" and erratic["cv2"] > 0.49
    # ADI = 8/2 = 4; sizes 10,10 -> CV2 = 0
    inter = adi_cv2_classify([0, 0, 10, 0, 0, 0, 10, 0])
    assert inter["category"] == "intermittent"
    assert inter["adi"] == pytest.approx(4.0) and inter["cv2"] == pytest.approx(0.0)
    # sizes 1 and 9 -> mean 5, std 4, CV2 = 0.64
    lumpy = adi_cv2_classify([0, 0, 1, 0, 0, 0, 9, 0])
    assert lumpy["category"] == "lumpy" and lumpy["cv2"] == pytest.approx(0.64)


def test_classify_cutoffs_and_edge_cases():
    # ADI exactly 1.32 is NOT smooth (cut-off is strict <)
    y = np.r_[np.ones(25), np.zeros(8)]  # 33/25 = 1.32
    assert adi_cv2_classify(y)["adi"] == pytest.approx(1.32)
    assert adi_cv2_classify(y)["category"] == "intermittent"
    assert adi_cv2_classify(np.zeros(5))["category"] == "no_demand"
    with pytest.raises(ValueError):
        adi_cv2_classify([])


# ---------------------------------------------------------------- TSB engine
def test_tsb_is_a_valid_method_and_unknown_still_rejected():
    assert croston_reg(method="tsb").args["method"] == "tsb"
    with pytest.raises(ValueError):
        croston_reg(method="nope")


def _tsb_reference(y, alpha_d, alpha_p):
    """Analytic TSB recursion: p_t smoothed every period, z_t only on demand."""
    y = np.asarray(y, float)
    nz = y[y != 0]
    p = (y != 0).astype(float)
    # statsforecast initialises both SES states at the first observation
    pf, zf = p[0], nz[0]
    for v in p[1:]:
        pf = alpha_p * v + (1 - alpha_p) * pf
    for v in nz[1:]:
        zf = alpha_d * v + (1 - alpha_d) * zf
    return pf * zf


def test_tsb_matches_analytic_recursion_and_decays_through_zeros():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(120) < 0.3, rng.integers(1, 9, 120), 0).astype(float)
    y[0] = 5.0
    dates = pd.date_range("2020-01-05", periods=120, freq="W")
    df = pd.DataFrame({"date": dates, "y": y})
    fut = pd.DataFrame(
        {"date": pd.date_range(dates[-1] + pd.Timedelta(weeks=1), periods=4, freq="W")}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = croston_reg(method="tsb", alpha=0.2).fit(df, "y ~ date")
        pred = fit.predict(fut)[".pred"].to_numpy()
    assert pred == pytest.approx(np.full(4, _tsb_reference(y, 0.2, 0.2)), rel=1e-9)
    # a long zero tail shrinks TSB (probability decays) but barely moves Croston
    tail = pd.DataFrame(
        {"date": pd.date_range("2020-01-05", periods=170, freq="W"), "y": np.r_[y, np.zeros(50)]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = croston_reg(method="tsb", alpha=0.2).fit(tail, "y ~ date").predict(fut)[".pred"].iloc[0]
        c = (
            croston_reg(method="classic", alpha=0.2)
            .fit(tail, "y ~ date")
            .predict(fut)[".pred"]
            .iloc[0]
        )
    assert t < 0.2 * pred[0] and t < c


# ------------------------------------------------- documented behaviour (real data)
@pytest.fixture(scope="module")
def silver_weekly():
    f = DATA / "all_commodities_futures_collection.csv"
    if not f.exists():
        pytest.skip("commodities data not available")
    d = pd.read_csv(f, parse_dates=["date"])
    s = d[d.commodity == "Silver"].set_index("date").sort_index()
    w = (s.close.pct_change().abs() > 0.035).resample("W").sum().astype(float)
    return w.rename("y").reset_index()


def test_silver_series_is_intermittent(silver_weekly):
    c = adi_cv2_classify(silver_weekly["y"].to_numpy())
    assert c["category"] == "intermittent"
    assert c["adi"] == pytest.approx(3.77, abs=0.01) and c["cv2"] == pytest.approx(0.22, abs=0.01)
    assert c["zero_share"] == pytest.approx(0.735, abs=0.005)


def test_zero_forecast_wins_mae_mase_tsb_wins_rmse(silver_weekly):
    """One-step-ahead forecasts over the last 374 weeks (frontier.md Proof 5)."""
    df = silver_weekly
    k = len(df) - 374
    y_all = df["y"].to_numpy()
    y = y_all[k:]
    scale_mae = np.mean(np.abs(np.diff(y_all[:k])))
    scale_rmse = np.sqrt(np.mean(np.diff(y_all[:k]) ** 2))
    fc = {"zero": np.zeros(len(y)), "naive": y_all[k - 1 : -1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in ("classic", "sba", "tsb"):
            # fitted[t] is the forecast of y[t] made from y[:t]
            fc[m] = croston_reg(method=m).fit(df, "y ~ date").fit_data["fitted"][k:]
    mae = {m: np.mean(np.abs(y - f)) for m, f in fc.items()}
    rmse = {m: np.sqrt(np.mean((y - f) ** 2)) for m, f in fc.items()}
    mase = {m: v / scale_mae for m, v in mae.items()}  # constant rescale: same order
    rmsse = {m: v / scale_rmse for m, v in rmse.items()}
    assert min(mae, key=mae.get) == "zero" and min(mase, key=mase.get) == "zero"
    assert min(rmse, key=rmse.get) == "tsb" and min(rmsse, key=rmsse.get) == "tsb"
    # documented numbers
    assert mae["zero"] == pytest.approx(0.324, abs=0.002)
    assert rmse["tsb"] == pytest.approx(0.597, abs=0.002)
    assert mae["tsb"] == pytest.approx(0.386, abs=0.002)
