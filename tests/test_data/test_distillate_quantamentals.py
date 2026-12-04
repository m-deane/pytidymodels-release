"""
Tests for ``_md/__data/generate_distillate_quantamentals.py``.

The generator is run in ``--fast`` mode into a temporary directory (module-scoped
fixture) so the tests never depend on the committed CSVs. A second run with the same
seed checks byte-level determinism. The simulation is monthly internally; every
published table is MONTHLY (date = first of the month).
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "_md" / "__data" / "generate_distillate_quantamentals.py"
ANCHORS = REPO / "_md" / "__data" / "distillates" / "anchors.json"
END_DATE = "2026-09-18"
CSVS = [
    "distillate_quantamentals_monthly_SYNTHETIC.csv",
    "distillate_quantamentals_vintages_SYNTHETIC.csv",
    "distillate_quantamentals_vintages_wide_SYNTHETIC.csv",
    "distillate_quantamentals_posterior_bands_SYNTHETIC.csv",
]
TARGETS = ["gasoil_spread_m2_m3", "jet_vs_diesel_crack_spread"]
LAST_MONTH = "2026-08-01"  # last complete month before END_DATE

pytestmark = pytest.mark.slow


def _run(out_dir: Path, seed: int = 42):
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--fast",
        "--seed",
        str(seed),
        "--end-date",
        END_DATE,
        "--out-dir",
        str(out_dir),
        "--anchors",
        str(ANCHORS),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=3600)
    assert res.returncode == 0, f"generator failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    return out_dir


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("distillates_run1"))


@pytest.fixture(scope="module")
def monthly(run_dir):
    return pd.read_csv(run_dir / CSVS[0], parse_dates=["date"])


@pytest.fixture(scope="module")
def vint(run_dir):
    return pd.read_csv(run_dir / CSVS[1], parse_dates=["as_of_date", "date", "publication_date"])


@pytest.fixture(scope="module")
def wide(run_dir):
    return pd.read_csv(run_dir / CSVS[2], parse_dates=["as_of_date", "date"])


@pytest.fixture(scope="module")
def manifest(run_dir):
    return json.loads((run_dir / "MANIFEST.json").read_text(encoding="utf-8"))


def _sha256_lf(path: Path) -> str:
    """SHA-256 of committed LF bytes.

    Windows checkouts with ``core.autocrlf=true`` rewrite the published CSVs
    to CRLF, so a raw ``read_bytes()`` digest no longer matches MANIFEST.json.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_sha256_lf_matches_across_newlines(tmp_path):
    lf = tmp_path / "lf.csv"
    crlf = tmp_path / "crlf.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    assert _sha256_lf(lf) == _sha256_lf(crlf)


def _sel(df, a, b):
    return df[(df["date"] >= pd.Timestamp(a)) & (df["date"] <= pd.Timestamp(b))]


# ----------------------------------------------------------------- criterion 1
def test_files_written(run_dir):
    for f in CSVS + ["MANIFEST.json"]:
        assert (run_dir / f).exists() and (run_dir / f).stat().st_size > 0, f


def test_monthly_span_month_starts_no_nan(monthly):
    assert monthly["date"].iloc[0] == pd.Timestamp("2018-01-01")
    assert monthly["date"].iloc[-1] == pd.Timestamp(LAST_MONTH)
    assert (monthly["date"].dt.day == 1).all()
    per = monthly["date"].dt.to_period("M")
    assert ((per - per.shift(1)).dropna().map(lambda d: d.n) == 1).all()
    assert len(monthly) == 104
    assert monthly[TARGETS].notna().all().all()
    expected = {
        "oecd_eur_middist_stocks_mb",
        "oecd_eur_gasoil_diesel_stocks_mb",
        "oecd_eur_jet_kero_stocks_mb",
        "ara_gasoil_stocks_kt",
        "ara_jet_stocks_kt",
        "ara_fueloil_stocks_kt",
        "ara_gasoline_stocks_kt",
        "ara_naphtha_stocks_kt",
        "float_storage_eur_diesel_gasoil_mb",
        "float_storage_eur_jet_mb",
        "brent_m1_usd_bbl",
        "ice_gasoil_m1_usd_t",
        "nwe_diesel_crack_usd_bbl",
        "nwe_jet_crack_usd_bbl",
        "gasoil_spread_m1_m2",
        "combined_distillate_stock_dev_mb",
        "combined_distillate_stock_dev_z",
        "oecd_eur_middist_days_cover",
    }
    assert expected.issubset(monthly.columns)
    assert not any(c.endswith("_wow") for c in monthly.columns)
    assert monthly.drop(columns="date").notna().all().all()


def test_identities(monthly):
    regrade = monthly["nwe_jet_crack_usd_bbl"] - monthly["nwe_diesel_crack_usd_bbl"]
    np.testing.assert_allclose(regrade, monthly["jet_vs_diesel_crack_spread"], atol=2e-3)
    md = monthly["oecd_eur_gasoil_diesel_stocks_mb"] + monthly["oecd_eur_jet_kero_stocks_mb"]
    np.testing.assert_allclose(md, monthly["oecd_eur_middist_stocks_mb"], atol=2e-3)
    # ICE gasoil ~ (Brent + ICE gasoil crack) x 7.45; the ICE crack sits within a
    # basis of the NWE diesel crack (month means of an exact weekly identity)
    implied_crack = monthly["ice_gasoil_m1_usd_t"] / 7.45 - monthly["brent_m1_usd_bbl"]
    basis = monthly["nwe_diesel_crack_usd_bbl"] - implied_crack
    assert basis.abs().median() < 10
    # month-on-month changes are differences of the end-of-month levels
    for lvl, mom in (
        ("ara_gasoil_stocks_kt", "ara_gasoil_stocks_kt_mom"),
        ("ara_jet_stocks_kt", "ara_jet_stocks_kt_mom"),
    ):
        np.testing.assert_allclose(monthly[lvl].diff().iloc[1:], monthly[mom].iloc[1:], atol=2e-3)
    ft = monthly["float_storage_eur_diesel_gasoil_mb"] + monthly["float_storage_eur_jet_mb"]
    np.testing.assert_allclose(
        ft.diff().iloc[1:], monthly["float_storage_eur_total_mb_mom"].iloc[1:], atol=3e-3
    )
    # days cover = OECD MD / forward demand: ~35-45 days normally, higher when the
    # COVID demand collapse shrank the denominator (Q2-2020)
    dc = monthly.set_index("date")["oecd_eur_middist_days_cover"]
    assert dc.between(25, 100).all()
    assert dc["2020-04-01":"2020-06-30"].max() > dc["2018-01-01":"2019-12-31"].max()


# ----------------------------------------------------------------- criterion 2
def test_episodes(monthly):
    """Episode checks on MONTHLY data (month means of the weekly spreads)."""
    m23 = monthly.set_index("date")["gasoil_spread_m2_m3"]
    assert _sel(monthly, "2020-04-01", "2020-06-30")["gasoil_spread_m2_m3"].median() < 0
    base_max = _sel(monthly, "2018-01-01", "2019-12-31")["gasoil_spread_m2_m3"].max()
    y22 = _sel(monthly, "2022-03-01", "2022-11-30")["gasoil_spread_m2_m3"]
    assert y22.max() > base_max + 15 and y22.max() > 1.5 * base_max
    # local max: the 2022 peak exceeds everything in the surrounding 2021 and 2023-24
    assert y22.max() > m23["2021-01-01":"2021-12-31"].max()
    assert y22.max() > m23["2023-03-01":"2024-12-31"].max()
    m12 = monthly.set_index("date")["gasoil_spread_m1_m2"]
    assert m12.idxmax() >= pd.Timestamp("2026-02-28")

    rg = monthly.set_index("date")["jet_vs_diesel_crack_spread"]
    base_med = rg["2018-01-01":"2019-12-31"].median()
    assert rg["2020-04-01":"2020-04-30"].mean() < base_med
    assert rg["2022-10-01":"2022-10-31"].mean() < -10
    assert rg["2026-03-01":"2026-03-31"].mean() > 10

    ft = monthly["float_storage_eur_diesel_gasoil_mb"] + monthly["float_storage_eur_jet_mb"]
    peak = monthly["date"].iloc[int(ft.values.argmax())]
    assert pd.Timestamp("2020-01-01") <= peak <= pd.Timestamp("2020-06-30")


# ----------------------------------------------------------------- criterion 3
def _quintile_means(monthly):
    dev, sp = monthly["combined_distillate_stock_dev_z"], monthly["gasoil_spread_m2_m3"]
    rho = stats.spearmanr(dev, sp)[0]
    q = pd.qcut(dev, 5, labels=False)
    return rho, sp.groupby(q).mean().sort_index().values


def test_storage_link(monthly):
    """Fast run (one draw from a 150-draw posterior): negative, monotone link. The
    convexity step comparison is a property of the published seed-42 dataset
    (``test_published_storage_link_convex``); for a single fast draw the two outer
    steps are close enough that it flips on sampling noise."""
    rho, means = _quintile_means(monthly)
    assert rho < -0.4, rho
    assert (np.diff(means) < 0).all(), means


# ----------------------------------------------------------------- criterion 4
def test_high_confidence_anchor_rate(manifest):
    rows = [a for a in manifest["anchors"] if a["confidence"] == "high" and a["hit"] is not None]
    rate = sum(a["hit"] for a in rows) / len(rows)
    assert rate == pytest.approx(manifest["high_confidence_non_unsourced_hit_rate"], abs=1e-4)
    assert rate >= 0.70, (rate, [a["id"] for a in rows if not a["hit"]])
    for key in (
        "seed",
        "run_date",
        "end_date",
        "method",
        "anchors",
        "anchor_hit_rates",
        "prior_predictive_check",
        "posterior_predictive_check",
        "assumptions",
        "unsourced",
        "files",
    ):
        assert key in manifest


def test_manifest_matches_monthly_table(manifest, monthly, run_dir):
    """The weekly truth is internal (anchors are evaluated on it), so the MANIFEST's
    truth-draw episode statistics are recomputed from the published MONTHLY table and
    must match (guards against the table and MANIFEST describing different paths).
    The truth column of the posterior-bands file must equal the table as well."""
    ep = manifest["truth_episode_stats"]
    d = monthly.set_index("date")
    m23, rg = d["gasoil_spread_m2_m3"], d["jet_vs_diesel_crack_spread"]
    recomputed = {
        "q2_2020_median_m2_m3": m23["2020-04-01":"2020-06-30"].median(),
        "max_2022_m2_m3": m23["2022-03-01":"2022-11-30"].max(),
        "max_2018_19_m2_m3": m23["2018-01-01":"2019-12-31"].max(),
        "regrade_apr2020_mean": rg["2020-04-01":"2020-04-30"].mean(),
        "regrade_2018_19_median": rg["2018-01-01":"2019-12-31"].median(),
        "regrade_oct2022_mean": rg["2022-10-01":"2022-10-31"].mean(),
        "regrade_mar2026_mean": rg["2026-03-01":"2026-03-31"].mean(),
        "spearman_dev_m2_m3": stats.spearmanr(d["combined_distillate_stock_dev_z"], m23)[0],
    }
    for k, v in recomputed.items():
        assert ep[k] == pytest.approx(v, abs=2e-3), k
    assert ep["m1_m2_global_max_in_2026"] == bool(
        d["gasoil_spread_m1_m2"].idxmax() >= pd.Timestamp("2026-02-28")
    )
    assert manifest["frequency"] == "monthly"
    assert manifest["files"]["monthly"]["rows"] == len(monthly)
    assert manifest["grid"]["table_start"] == "2018-01-01"
    assert manifest["grid"]["table_end"] == LAST_MONTH
    bands = pd.read_csv(run_dir / CSVS[3], parse_dates=["date"])
    for v, sub in bands.groupby("variable"):
        t = monthly.set_index("date").loc[sub["date"], v].values
        np.testing.assert_allclose(sub["truth"].values, t, atol=2e-3, err_msg=v)
        assert (sub["p10"] <= sub["p50"] + 1e-9).all() and (sub["p50"] <= sub["p90"] + 1e-9).all()
    assert set(bands["date"]) == set(monthly["date"])


# ----------------------------------------------------------------- criterion 5
def test_vintage_as_of_dates_and_horizons(vint):
    as_of = pd.date_range("2018-01-01", "2026-09-01", freq="MS")
    assert len(as_of) == 105
    assert set(vint["as_of_date"].unique()) == set(as_of)
    assert set(vint["value_type"]) == {"vintage_actual", "forward_curve", "fundamental_forecast"}
    fwd = vint[vint["value_type"] != "vintage_actual"]
    assert set(fwd["horizon"]) == set(range(1, 7))
    assert (fwd.groupby(["as_of_date", "variable"])["horizon"].nunique() == 6).all()
    # h1 = the as_of month itself, h6 = as_of + 5 months
    months_ahead = (
        (fwd["date"].dt.year - fwd["as_of_date"].dt.year) * 12
        + fwd["date"].dt.month
        - fwd["as_of_date"].dt.month
    )
    assert (months_ahead == fwd["horizon"] - 1).all()
    assert (fwd["date"].dt.day == 1).all()
    act = vint[vint["value_type"] == "vintage_actual"]
    assert (act["date"].dt.day == 1).all() and (act["horizon"] == 0).all()
    assert set(TARGETS).issubset(fwd.loc[fwd["value_type"] == "forward_curve", "variable"])
    for a in as_of:  # every as_of has actuals and forward rows
        sub = vint[vint["as_of_date"] == a]
        assert (sub["value_type"] == "vintage_actual").any()
        assert (sub["value_type"] != "vintage_actual").any()
    assert vint["is_synthetic"].all()


def test_no_look_ahead(vint):
    act = vint[vint["value_type"] == "vintage_actual"]
    assert (act["publication_date"] < act["as_of_date"]).all()
    assert (act["date"] < act["as_of_date"]).all()  # a month is never known on its 1st
    # independent re-derivation of the publication calendar: the last input to a
    # month is its last Friday (prices: that Friday; ARA: the Thursday before; floating
    # storage: the Thursday after); OECD: the OMR on the 15th of reference month + 2
    fam = act["variable"].map(
        lambda v: (
            "ara"
            if v.startswith("ara_")
            else "float" if v.startswith("float_") else "oecd" if v.startswith("oecd_") else "price"
        )
    )
    month_end = act["date"] + pd.offsets.MonthEnd(0)
    last_fri = month_end - pd.to_timedelta((month_end.dt.dayofweek - 4) % 7, unit="D")
    assert (last_fri.dt.dayofweek == 4).all() and (last_fri.dt.month == act["date"].dt.month).all()
    pub = last_fri.copy()
    pub[fam == "ara"] = last_fri[fam == "ara"] - pd.Timedelta(days=1)
    pub[fam == "float"] = last_fri[fam == "float"] + pd.Timedelta(days=6)
    o = fam == "oecd"
    pub[o] = (act.loc[o, "date"].dt.to_period("M") + 2).dt.to_timestamp() + pd.Timedelta(days=14)
    assert (pub == act["publication_date"]).all()
    assert (pub < act["as_of_date"]).all()


def test_forward_quantiles_ordered(vint):
    fwd = vint[vint["value_type"] != "vintage_actual"]
    assert fwd[["p10", "p50", "p90"]].notna().all().all()
    assert (fwd["p10"] <= fwd["p50"] + 1e-9).all() and (fwd["p50"] <= fwd["p90"] + 1e-9).all()
    assert np.allclose(fwd["value"], fwd["p50"])
    assert (fwd["p90"] - fwd["p10"] > 0).mean() > 0.99


def test_revisions_decay_and_final_equals_truth(vint, monthly):
    act = vint[(vint["value_type"] == "vintage_actual") & (vint["date"] >= "2018-01-01")]
    truth = monthly.melt(id_vars="date", var_name="variable", value_name="truth")
    m = act.merge(truth, on=["date", "variable"], how="inner")
    m["abs_err"] = (m["value"] - m["truth"]).abs()
    age = (m["as_of_date"] - m["publication_date"]).dt.days
    buckets = pd.cut(age, [-1, 28, 91, 182, 10_000], labels=["0-4w", "1-3m", "3-6m", "6m+"])
    mae = m.groupby(buckets, observed=True)["abs_err"].mean()
    assert mae["0-4w"] > mae["1-3m"] > mae["3-6m"] >= mae["6m+"], mae
    assert mae["6m+"] < 2e-3
    # revisions are real: the first print differs from the final for revised families
    first = m[age < 7]
    assert (first.loc[first["variable"].str.startswith("float_"), "abs_err"] > 0).mean() > 0.9
    # last vintage: every value old enough is exactly final (36-month window x 17
    # variables, monthly)
    last = m[(m["as_of_date"] == m["as_of_date"].max()) & (age > 120)]
    assert len(last) > 450
    assert last["abs_err"].max() < 2e-3


# ----------------------------------------------------------------- criterion 6
def test_vintage_cv_and_workflow(wide):
    from py_backtest.vintage_cv import VintageCV
    from py_backtest.vintage_utils import validate_vintage_data
    from py_parsnip import linear_reg
    from py_workflows import workflow

    validate_vintage_data(wide, "as_of_date", date_column="date")
    assert wide.drop(columns=["as_of_date", "date"]).notna().all().all()
    assert (wide["date"].dt.day == 1).all()
    assert (wide["date"] < wide["as_of_date"]).all()
    # wide months start 36 months before the first as_of (2015-01); VintageCV uses the
    # training-end month as the vintage, so initial must reach past 2018-01
    cv = VintageCV(
        data=wide,
        as_of_col="as_of_date",
        date_column="date",
        initial="4 years",
        assess="6 months",
        skip="6 months",
        outcome_col="gasoil_spread_m2_m3",
        future_predictors="first_release",
    )
    assert len(cv) >= 1
    split = cv[0]
    train, test = split.training(), split.testing()
    assert len(train) >= 30 and len(test) > 0
    assert train["date"].max() < test["date"].min()
    fit = (
        workflow()
        .add_formula("gasoil_spread_m2_m3 ~ ara_gasoil_stocks_kt + oecd_eur_middist_stocks_mb")
        .add_model(linear_reg())
        .fit(train)
    )
    pred = fit.predict(test)
    assert len(pred) == len(test) and np.isfinite(pred.iloc[:, 0]).all()


# ----------------------------------------------------------------- criterion 7
def test_determinism(run_dir, tmp_path_factory):
    run2 = _run(tmp_path_factory.mktemp("distillates_run2"))
    for f in CSVS:
        h1 = hashlib.sha256((run_dir / f).read_bytes()).hexdigest()
        h2 = hashlib.sha256((run2 / f).read_bytes()).hexdigest()
        assert h1 == h2, f


# ------------------------------------------------ published seed-42 dataset (committed)
PUBLISHED = REPO / "_md" / "__data" / "distillates"
_FILE_KEYS = {
    "monthly": CSVS[0],
    "vintages_long": CSVS[1],
    "vintages_wide": CSVS[2],
    "posterior_bands": CSVS[3],
}


@pytest.fixture(scope="module")
def published_manifest():
    path = PUBLISHED / "MANIFEST.json"
    if not path.exists():
        pytest.skip("published dataset not generated")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def published_monthly(published_manifest):
    return pd.read_csv(PUBLISHED / CSVS[0], parse_dates=["date"])


def test_published_files_match_manifest(published_manifest):
    """The committed CSVs are exactly the files the recorded full run wrote."""
    assert published_manifest["seed"] == 42
    assert not published_manifest["settings"]["fast"]
    for key, fname in _FILE_KEYS.items():
        rec = published_manifest["files"][key]
        assert rec["file"] == fname
        digest = _sha256_lf(PUBLISHED / fname)
        assert digest == rec["sha256"], fname


def test_published_storage_link_convex(published_monthly):
    rho, means = _quintile_means(published_monthly)
    assert rho < -0.4, rho
    assert (np.diff(means) < 0).all(), means
    assert (means[0] - means[1]) > (means[3] - means[4]), means


def test_published_high_confidence_anchor_rate(published_manifest):
    rows = [
        a
        for a in published_manifest["anchors"]
        if a["confidence"] == "high" and a["hit"] is not None
    ]
    rate = sum(a["hit"] for a in rows) / len(rows)
    assert rate >= 0.80, (rate, [a["id"] for a in rows if not a["hit"]])


def test_published_episodes(published_monthly):
    test_episodes(published_monthly)
