#!/usr/bin/env python3
"""
Seeded generator for a SYNTHETIC, Bayesian-calibrated European middle-distillate
"quantamentals" dataset (fundamentals -> price), 2018-01 .. the last complete month
before end-date, published at MONTHLY frequency (date = first of the month).

Everything here is SYNTHETIC. The numbers are posterior draws of a generative model
whose priors come from ``distillates/anchors.json`` (researched public anchors). They
are NOT market data and must never be presented as such.

Model (see ``distillates/PRIORS.md`` -> "Generator assumptions" for the full list)
---------------------------------------------------------------------------------
The simulation runs on an internal WEEKLY (Friday) grid starting at ``GRID_START``
(2012-07-06) so trailing 5-year same-week averages and the first vintages (as_of
2018-01-01) have history; the 2012-2017 burn-in is prior-only (no anchors). Anchors are
weekly/daily and the Bayesian calibration is conditioned at weekly resolution; anchor
evaluation in MANIFEST therefore stays on the weekly internal path. Only the OUTPUT
stage aggregates to months (``monthly_variables``; the same rules are applied per
posterior draw for the bands file and per vintage for the vintage files):

* prices, cracks, spreads, regrade and both targets: calendar-month MEAN of the weekly
  (Friday) values;
* stock levels (ARA weekly stocks, floating storage) and stock-derived quantities
  (5y deviations, D_mb, D_z, relative jet-vs-gasoil deviation): END-OF-MONTH value =
  the last Friday observation in the month (consistent with OECD end-month stocks);
* OECD monthly series: their own monthly value;
* identities re-imposed after rounding: jet crack = diesel crack + regrade, OECD MD =
  gasoil/diesel + jet/kero; days cover = OECD MD / month-mean forward demand;
  ``*_mom`` = month-on-month change of the end-of-month level.

A month is published only when complete (its last calendar day <= end-date).

1. Fundamentals block (joint linear-Gaussian field over 8 stacked weekly series):
   OECD Europe gasoil/diesel + jet/kero stocks (their sum = middle distillates),
   ARA gasoil (coverage-adjusted "fundamental" and published), ARA jet, fuel oil,
   gasoline, naphtha. Prior = mean (level + Fourier seasonality from the
   seasonality evidence + event shapes) + sum of Gaussian components (level
   uncertainty, Fourier-coefficient uncertainty, per-series stationary AR(1), a
   shared "European distillate tightness" AR(1) factor, shared event amplitudes and
   an ARA-gasoil coverage-break level shift). Anchors are linear functionals of the
   stacked path (means over Friday sets, points, sums across series, a 5-year average
   of October months, days-of-cover with a deterministic demand path) observed with
   Gaussian noise sd = tolerance x confidence multiplier. Conditioning is EXACT
   Gaussian conditioning; posterior draws use Matheron's rule
   ``x_post = x_prior + C A' (A C A' + R)^-1 (y + e - A x_prior)`` with
   ``C A'`` assembled from the component factors (C is never formed).
2. Structural link (theory of storage), estimated in PyMC against anchor-paired
   periods: M1-M2 = -carry + A*exp(-b * D) + sum(event shocks) where D is the
   combined distillate stock deviation vs the trailing 5-year same-week average
   (mb). Regrade = r0 - a_rel * (jet-vs-gasoil relative stock deviation, %) + summer
   seasonality + event shocks. Student-t likelihood with extra scatter tau.
3. Spread block (per posterior draw): M1-M2 = structural mean (draw's link
   parameters and stock path) + event-amplitude deviations + heteroscedastic
   AR(1) Student-t residual (Gaussian scale mixture => conditionally Gaussian),
   conditioned exactly on the M1-M2 anchors and the curve anchors (mapped through a
   geometric term-structure assumption), then a smooth floor at -(carry + floating
   premium). M2-M3 = rho(M1-M2) * M1-M2 + AR(1) noise, conditioned on the curve
   anchors; rho = 0.6-0.85 in backwardation, 0.8-1.0 in contango.
4. Price block (joint, vectorised over draws): Brent, NWE diesel crack, ICE-vs-
   physical basis, regrade; diesel crack mean rises with M1-M2, regrade mean is the
   PyMC link. Identities: jet crack = diesel crack + regrade (exact); ICE gasoil M1 =
   (Brent + ICE gasoil crack) x 7.45 with ICE gasoil crack = diesel crack - basis.
5. Floating storage (nonlinear, prior-predictive only - every Europe anchor is
   UNSOURCED): base + K * EMA(softplus(-(M1-M2) - threshold)).
6. Truth = ONE designated posterior draw (the most anchor-consistent draw); p10/p50/
   p90 bands from all posterior draws (aggregated to months per draw first) are
   written to a separate file so the truth table keeps realistic volatility (a
   pointwise median over-smooths).
7. Vintages: point-in-time weekly publication (prices Friday, ARA Thursday, floating
   storage next Thursday, IEA OMR mid-month with a 2-month reference lag) with seeded
   coherent revision paths that reach exactly zero once "final". A month's vintage
   value is the monthly aggregation of the weekly VINTAGE values known at as_of and
   appears only when every input to it was published before as_of
   (publication_date = publication of the last input). Forward rows h = 1..6 are the
   months as_of_date .. as_of_date + 5 months (h1 = the as_of month itself, unknown
   on its 1st day), built ONLY from data published before each as_of_date.

Usage
-----
    python _md/__data/generate_distillate_quantamentals.py --seed 42
    python _md/__data/generate_distillate_quantamentals.py --fast --out-dir /tmp/x
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

# Single-threaded BLAS: bitwise-reproducible matrix products (same seed -> same bytes).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd
from scipy import linalg, stats
from scipy.signal import lfilter  # noqa: E402
from scipy.special import expit

GENERATOR_VERSION = "1.0.0"
GRID_START = pd.Timestamp("2012-07-06")  # a Friday; 5.5y burn-in before the table
TABLE_START = pd.Timestamp("2018-01-05")  # first Friday of 2018
AS_OF_START = pd.Timestamp("2018-01-01")
ARA_COVERAGE_BREAK = pd.Timestamp("2021-01-01")
BBL_PER_T_GASOIL = 7.45
BBL_PER_T_JET = 7.88
DAYS_PER_YEAR = 365.25
DEFAULT_ANCHORS = Path(__file__).resolve().parent / "distillates" / "anchors.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "distillates"

CONF_MULT = {"high": 1.0, "medium": 1.5, "low": 3.0, "UNSOURCED": 4.0}
PRIORS_BEGIN = "<!-- GENERATOR-ASSUMPTIONS:BEGIN -->"
PRIORS_END = "<!-- GENERATOR-ASSUMPTIONS:END -->"

FILE_MONTHLY = "distillate_quantamentals_monthly_SYNTHETIC.csv"
FILE_VINT = "distillate_quantamentals_vintages_SYNTHETIC.csv"
FILE_WIDE = "distillate_quantamentals_vintages_wide_SYNTHETIC.csv"
FILE_BANDS = "distillate_quantamentals_posterior_bands_SYNTHETIC.csv"
FILE_MANIFEST = "MANIFEST.json"

# --------------------------------------------------------------------------- #
# Variable catalogue
# --------------------------------------------------------------------------- #
TARGETS = ["gasoil_spread_m2_m3", "jet_vs_diesel_crack_spread"]
OECD_VARS = [
    "oecd_eur_middist_stocks_mb",
    "oecd_eur_gasoil_diesel_stocks_mb",
    "oecd_eur_jet_kero_stocks_mb",
]
ARA_VARS = [
    "ara_gasoil_stocks_kt",
    "ara_jet_stocks_kt",
    "ara_fueloil_stocks_kt",
    "ara_gasoline_stocks_kt",
    "ara_naphtha_stocks_kt",
]
FLOAT_VARS = ["float_storage_eur_diesel_gasoil_mb", "float_storage_eur_jet_mb"]
PRICE_VARS = [
    "brent_m1_usd_bbl",
    "ice_gasoil_m1_usd_t",
    "nwe_diesel_crack_usd_bbl",
    "nwe_jet_crack_usd_bbl",
    "gasoil_spread_m1_m2",
]
BASE_VARS = TARGETS + OECD_VARS + ARA_VARS + FLOAT_VARS + PRICE_VARS
FAMILY = {v: "price" for v in TARGETS + PRICE_VARS}
FAMILY.update({v: "oecd" for v in OECD_VARS})
FAMILY.update({v: "ara" for v in ARA_VARS})
FAMILY.update({v: "float" for v in FLOAT_VARS})
UNITS = {
    "gasoil_spread_m2_m3": "USD/t",
    "gasoil_spread_m1_m2": "USD/t",
    "jet_vs_diesel_crack_spread": "USD/bbl",
    "brent_m1_usd_bbl": "USD/bbl",
    "ice_gasoil_m1_usd_t": "USD/t",
    "nwe_diesel_crack_usd_bbl": "USD/bbl",
    "nwe_jet_crack_usd_bbl": "USD/bbl",
}
UNITS.update({v: "mb" for v in OECD_VARS + FLOAT_VARS})
UNITS.update({v: "kt" for v in ARA_VARS})

# Anchor series that have no counterpart in this dataset (reported, never faked).
NOT_MODELLED = {
    "oecd_europe_total_days_cover": "OECD Europe TOTAL industry stocks (crude + all "
    "products) are not represented in this dataset",
    "floating_storage_crude_global_mb": "global crude floating storage is not represented",
    "floating_storage_products_global_mb": "global all-product floating storage (mostly "
    "Asia/Middle East) is not represented; only Europe distillate floating storage is",
}
STOCK_SERIES = {
    "oecd_europe_md_stocks_mb",
    "oecd_europe_md_5yavg_mb",
    "oecd_europe_md_days_cover",
    "oecd_europe_jet_days_cover",
    "ara_gasoil_kt",
    "ara_jet_kt",
    "ara_fueloil_kt",
    "ara_gasoline_kt",
    "ara_naphtha_kt",
    "ara_total_kt",
}
PRICE_SERIES = {
    "brent_usd_bbl",
    "nwe_diesel_crack_vs_dated",
    "ice_gasoil_crack_vs_ice_brent",
    "nwe_jet_crack_vs_dated",
    "nwe_jet_diesel_regrade",
    "ice_gasoil_m1_usd_t",
    "nwe_jet_cif_diff_vs_ice_gasoil",
}
SPREAD_SERIES = {"ice_gasoil_m1_m2_spread", "ice_gasoil_other_curve_spread"}
FLOAT_SERIES = {
    "floating_storage_distillates_europe_med_mb",
    "floating_storage_clean_products_global_mb",
}
# Conditioning date for max/min anchors whose window spans several Fridays
# (taken from the source note; otherwise the Friday nearest the window midpoint).
DESIGNATED_DATES = {
    "JD-2020-04": "2020-04-03",  # Platts article of 6-Apr-2020: "this week"
    "ARA-JET-2020-03": "2020-03-06",  # "early Mar-2020"
    "SPR-2020-Q2": "2020-04-24",  # deepest COVID contango (judgement)
    "ARA-GO-2022-10": "2022-10-21",  # French strikes trough (judgement)
    "SPR-2022-peak": "2022-10-21",
}
# Anchors whose VALUE is itself an intraday extreme (read from the source notes);
# a weekly Friday value cannot reproduce these, so they are evaluated only.
INTRADAY_IDS = {"JD-2026-03-04-intraday", "RG-2026-03-peak"}

# Linear maps: anchor series -> {block series: coefficient}
PRICE_MAPS = {
    "brent_usd_bbl": {"brent": 1.0},
    "nwe_diesel_crack_vs_dated": {"diesel": 1.0},
    "ice_gasoil_crack_vs_ice_brent": {"diesel": 1.0, "basis": -1.0},
    "nwe_jet_crack_vs_dated": {"diesel": 1.0, "regrade": 1.0},
    "nwe_jet_diesel_regrade": {"regrade": 1.0},
    "ice_gasoil_m1_usd_t": {
        "brent": BBL_PER_T_GASOIL,
        "diesel": BBL_PER_T_GASOIL,
        "basis": -BBL_PER_T_GASOIL,
    },
    # jet CIF ($/t) - ICE LSGO M1 ($/t)
    "nwe_jet_cif_diff_vs_ice_gasoil": {
        "brent": BBL_PER_T_JET - BBL_PER_T_GASOIL,
        "diesel": BBL_PER_T_JET - BBL_PER_T_GASOIL,
        "regrade": BBL_PER_T_JET,
        "basis": BBL_PER_T_GASOIL,
    },
}
ARA_PUB = {
    "ara_gasoil_kt": ["ara_gasoil_pub"],
    "ara_jet_kt": ["ara_jet"],
    "ara_fueloil_kt": ["ara_fo"],
    "ara_gasoline_kt": ["ara_gl"],
    "ara_naphtha_kt": ["ara_nap"],
    "ara_total_kt": ["ara_gasoil_pub", "ara_jet", "ara_fo", "ara_gl", "ara_nap"],
}
STOCK_BLOCK_SERIES = [
    "oecd_gd",
    "oecd_jet",
    "ara_gasoil_fund",
    "ara_gasoil_pub",
    "ara_jet",
    "ara_fo",
    "ara_gl",
    "ara_nap",
]
PRICE_BLOCK_SERIES = ["brent", "diesel", "basis", "regrade"]

# Structural-link priors (the PyMC model and the prior-predictive check share them).
LINK_PRIORS = {
    "carry": (20.0, 3.0),  # full carry, $/t/month (contango floor ~ -15 to -25)
    "A_log": (np.log(22.0), 0.4),
    "b_log": (np.log(0.8), 0.5),  # per unit of the z-composite stock deviation
    "tau": 8.0,
    "r0": (-1.0, 2.0),
    "a_rel": (0.15, 0.10),  # $/bbl per % relative (jet - gasoil) stock deviation
    "seas": (1.0, 1.0),  # jet summer premium amplitude, $/bbl
    "tau_r": 3.0,
}
# Scale constants of the equal-weight z-composite stock deviation (the link driver):
# OECD Europe MD deviation (mb), coverage-adjusted ARA gasoil (kt) and ARA jet (kt).
Z_SCALE = {"md": 25.0, "ara_gasoil": 250.0, "ara_jet": 120.0}
RHO_PRIORS = {"rho_b": (0.72, 0.06, 0.60, 0.85), "rho_c": (0.90, 0.05, 0.80, 1.00)}


# --------------------------------------------------------------------------- #
# Settings and small helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    seed: int
    end_date: pd.Timestamp
    out_dir: Path
    anchors_path: Path
    draws: int
    fast: bool
    pymc_draws: int
    pymc_tune: int
    pymc_chains: int
    prior_draws: int
    fc_draws: int
    link_backend: str = "pymc"
    vintage_window_months: int = 36


def last_completed_friday(today: dt.date) -> pd.Timestamp:
    """Last Friday strictly before ``today``."""
    d = pd.Timestamp(today) - pd.Timedelta(days=1)
    while d.dayofweek != 4:
        d -= pd.Timedelta(days=1)
    return d.normalize()


def rng_for(seed: int, *tags) -> np.random.Generator:
    """Independent, reproducible stream per (seed, tag...) - order independent."""
    words = [int(seed)]
    for t in tags:
        if isinstance(t, (int, np.integer)):
            words.append(int(t))
        else:
            words.append(int(hashlib.sha256(str(t).encode()).hexdigest()[:8], 16))
    return np.random.default_rng(np.random.SeedSequence(words))


def softplus(x):
    return np.logaddexp(0.0, x)


def piecewise(dates: pd.DatetimeIndex, knots, before=1.0, after=None) -> np.ndarray:
    """Piecewise-linear path through (date, value) knots."""
    kx = np.array([pd.Timestamp(d).value for d, _ in knots], dtype=float)
    ky = np.array([v for _, v in knots], dtype=float)
    x = dates.asi8.astype(float)
    out = np.interp(x, kx, ky)
    out[x < kx[0]] = before
    out[x > kx[-1]] = ky[-1] if after is None else after
    return out


class Grid:
    """Weekly Friday grid with the averaging / point operators used everywhere."""

    def __init__(self, start: pd.Timestamp, end: pd.Timestamp):
        self.dates = pd.date_range(start, end, freq="W-FRI")
        self.T = len(self.dates)
        self.start, self.end = self.dates[0], self.dates[-1]
        self.doy = self.dates.dayofyear.values.astype(float)
        self.month = self.dates.to_period("M")
        codes, uniques = pd.factorize(self.month)
        self.month_code, self.months = codes, uniques
        self.table_mask = self.dates >= TABLE_START
        # monthly output grid: month starts, last Friday of each month, completeness
        self.mdates = self.months.to_timestamp()
        self.month_last_idx = np.array(
            [np.where(self.month_code == k)[0].max() for k in range(len(self.months))])
        self.month_count = np.bincount(self.month_code, minlength=len(self.months))
        self.month_complete = np.asarray(self.months.to_timestamp(how="end").normalize()
                                         <= self.end)
        self.mtab = np.asarray(self.mdates >= TABLE_START.to_period("M").to_timestamp()) \
            & self.month_complete
        i = np.arange(self.T)
        self._diff = i[:, None] - i[None, :]
        self._pcache: dict[float, np.ndarray] = {}

    def nearest(self, d) -> int:
        d = pd.Timestamp(d)
        k = int(np.searchsorted(self.dates.values, d.to_datetime64()))
        cands = [c for c in (k - 1, k) if 0 <= c < self.T]
        return min(cands, key=lambda c: (abs((self.dates[c] - d).days), -c))

    def period_mask(self, start, end) -> np.ndarray:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        m = (self.dates >= s) & (self.dates <= e)
        if not m.any():
            m = np.zeros(self.T, dtype=bool)
            m[self.nearest(s + (e - s) / 2)] = True
        return np.asarray(m)

    def weeks_since(self, d) -> np.ndarray:
        return (self.dates - pd.Timestamp(d)).days.values / 7.0

    def fourier(self, harmonics: int = 2) -> np.ndarray:
        cols = []
        for k in range(1, harmonics + 1):
            ang = 2 * np.pi * k * self.doy / DAYS_PER_YEAR
            cols += [np.cos(ang), np.sin(ang)]
        return np.column_stack(cols)

    def seasonal(self, amp: float, peak_doy: float) -> np.ndarray:
        return amp * np.cos(2 * np.pi * (self.doy - peak_doy) / DAYS_PER_YEAR)

    def ar1_factor(self, phi: float, innov_sd) -> np.ndarray:
        """Lower-triangular factor L of a (possibly heteroscedastic) AR(1):
        x_t = phi x_{t-1} + c_t e_t with a stationary start."""
        P = self._pcache.get(phi)
        if P is None:
            P = np.where(self._diff >= 0, phi ** np.clip(self._diff, 0, None), 0.0)
            self._pcache[phi] = P
        c = np.array(np.broadcast_to(innov_sd, (self.T,)), dtype=float)
        c[0] = c[0] / np.sqrt(1.0 - phi**2)
        return P * c[None, :]

    def ar1_stationary(self, phi: float, stat_sd: float) -> np.ndarray:
        return self.ar1_factor(phi, stat_sd * np.sqrt(1.0 - phi**2))

    def month_mean_step(self, x: np.ndarray) -> np.ndarray:
        """Replace each Friday's value by the mean over Fridays of its calendar
        month (x: (T,) or (T, n))."""
        x2 = x.reshape(self.T, -1)
        nm = len(self.months)
        sums = np.zeros((nm, x2.shape[1]))
        np.add.at(sums, self.month_code, x2)
        cnt = np.bincount(self.month_code, minlength=nm)[:, None]
        return (sums / cnt)[self.month_code].reshape(x.shape)

    def month_mean(self, x: np.ndarray) -> np.ndarray:
        """Calendar-month mean over Fridays: (T, ...) -> (M, ...). NaN propagates, so a
        month with any unpublished Friday is NaN."""
        x2 = x.reshape(self.T, -1)
        sums = np.zeros((len(self.months), x2.shape[1]))
        np.add.at(sums, self.month_code, x2)
        return (sums / self.month_count[:, None]).reshape((len(self.months),) + x.shape[1:])

    def month_last(self, x: np.ndarray) -> np.ndarray:
        """End-of-month value = last Friday of the month: (T, ...) -> (M, ...)."""
        return x[self.month_last_idx]

    def trailing_5y(self, x: np.ndarray) -> np.ndarray:
        """Trailing 5-year same-week average (lags 52k +/- 1 week, k=1..5, over
        whatever years exist; zero-history rows fall back to the value itself)."""
        x2 = x.reshape(self.T, -1)
        acc = np.zeros_like(x2)
        cnt = np.zeros((self.T, 1))
        for k in range(1, 6):
            for off in (-1, 0, 1):
                lag = 52 * k + off
                if lag >= self.T:
                    continue
                acc[lag:] += x2[:-lag]
                cnt[lag:] += 1
        out = np.where(cnt > 0, acc / np.maximum(cnt, 1), x2)
        return out.reshape(x.shape)


def box_profile(grid: Grid, start, end, ramp_weeks: float = 2.0) -> np.ndarray:
    a = grid.weeks_since(start)
    b = (pd.Timestamp(end) - grid.dates).days.values / 7.0
    return expit(a / (ramp_weeks / 4.0) + 2.0) * expit(b / (ramp_weeks / 4.0) + 2.0)


def spike_profile(grid: Grid, start, half_life_weeks: float) -> np.ndarray:
    w = grid.weeks_since(start)
    return np.where(w >= 0, 0.5 ** (np.clip(w, 0, None) / half_life_weeks), 0.0)


def gamma_profile(grid: Grid, start, tau_weeks: float) -> np.ndarray:
    """Rise-then-decay shock: (w/tau) exp(1 - w/tau), peak 1 at w = tau weeks."""
    w = np.clip(grid.weeks_since(start), 0, None) / tau_weeks
    return np.where(grid.weeks_since(start) >= 0, w * np.exp(1.0 - w), 0.0)


def crisis_profile(grid: Grid) -> np.ndarray:
    """0-1 indicator of acute market stress (price-volatility regime)."""
    spread_ev, _ = event_specs(grid)
    keep = ("russia_invasion", "french_strikes", "iran_war_hormuz", "summer_2026_reescalation",
            "rosneft_lukoil_sanctions")
    return np.clip(np.max([e[1] for e in spread_ev if e[0] in keep], axis=0), 0, 1)


def demand_paths(grid: Grid) -> dict:
    """Deterministic OECD Europe demand assumptions (mb/d) and COVID multipliers."""
    aviation = piecewise(
        grid.dates,
        [
            ("2020-02-28", 1.0),
            ("2020-04-10", 0.30),
            ("2020-07-31", 0.45),
            ("2020-12-31", 0.40),
            ("2021-06-30", 0.55),
            ("2021-12-31", 0.75),
            ("2022-06-30", 0.88),
            ("2023-06-30", 0.95),
            ("2024-06-30", 1.0),
        ],
    )
    road = piecewise(
        grid.dates,
        [
            ("2020-02-28", 1.0),
            ("2020-04-17", 0.78),
            ("2020-07-31", 0.95),
            ("2020-12-31", 0.92),
            ("2021-06-30", 0.98),
            ("2022-01-01", 1.0),
        ],
    )
    jet_norm = 1.50 * (1 + 0.10 * np.cos(2 * np.pi * (grid.doy - 205) / DAYS_PER_YEAR))
    gd_norm = 5.00 * (1 + 0.06 * np.cos(2 * np.pi * (grid.doy - 15) / DAYS_PER_YEAR))

    def fwd(x):  # forward (next ~month) demand: 2 weeks ahead, edge-held
        return np.concatenate([x[2:], np.repeat(x[-1], 2)])

    jet = jet_norm * aviation
    gd = gd_norm * road
    return {
        "aviation": aviation,
        "jet_norm": jet_norm,
        "jet_fwd": fwd(jet),
        "gd_fwd": fwd(gd),
        "md_fwd": fwd(jet + gd),
        "covid_av": 1.0 - aviation,
    }


# --------------------------------------------------------------------------- #
# Linear-Gaussian block with exact conditioning (Matheron's rule)
# --------------------------------------------------------------------------- #
class GaussianBlock:
    """x = mean + sum_c Phi_c eps_c, eps_c ~ N(0, I); observations A x + e = y.

    Components are stored per series as factors Phi_{c,s} (T x d_c); the prior
    covariance C = sum_c Phi_c Phi_c' is never formed. For K observations,
    U_c = A Phi_c (K x d_c), A C A' = sum_c U_c U_c', C A' = sum_c Phi_c U_c'."""

    def __init__(self, series, T):
        self.series = list(series)
        self.si = {s: i for i, s in enumerate(self.series)}
        self.T = T
        self.mean = np.zeros((len(self.series), T))
        self.comps: list[tuple[str, int, dict]] = []
        self.obs: list[dict] = []

    def add_mean(self, s, v):
        self.mean[self.si[s]] += v

    def add_comp(self, name, loadings: dict):
        loadings = {s: np.asarray(v, dtype=float) for s, v in loadings.items()}
        loadings = {s: (v[:, None] if v.ndim == 1 else v) for s, v in loadings.items()}
        d = next(iter(loadings.values())).shape[1]
        self.comps.append((name, d, loadings))

    def add_obs(self, key, row: dict, value, sd):
        self.obs.append({"key": key, "row": row, "value": value, "sd": float(sd)})

    def _A(self):
        A = np.zeros((len(self.obs), len(self.series), self.T))
        for k, o in enumerate(self.obs):
            for s, w in o["row"].items():
                A[k, self.si[s]] += w
        return A

    def sample(self, rng, n, mean=None, condition=True):
        mean = self.mean if mean is None else mean
        x = np.array(np.broadcast_to(mean[..., None] if mean.ndim == 2 else mean,
                                     (len(self.series), self.T, n)))
        eps = []
        for _, d, load in self.comps:
            e = rng.standard_normal((d, n))
            eps.append(e)
            for s, Phi in load.items():
                x[self.si[s]] += Phi @ e
        if not condition or not self.obs:
            return x, {c[0]: e for c, e in zip(self.comps, eps)}
        A = self._A()
        K = A.shape[0]
        sd = np.array([o["sd"] for o in self.obs])
        y = np.column_stack(
            [np.broadcast_to(np.asarray(o["value"], dtype=float), (n,)) for o in self.obs]
        ).T  # (K, n)
        U = []
        S = np.diag(sd**2)
        for _, d, load in self.comps:
            u = np.zeros((K, d))
            for s, Phi in load.items():
                u += A[:, self.si[s], :] @ Phi
            U.append(u)
            S += u @ u.T
        Ax = np.einsum("kst,stn->kn", A, x)
        resid = y + sd[:, None] * rng.standard_normal((K, n)) - Ax
        W = linalg.cho_solve(linalg.cho_factor(S, lower=True), resid)
        post_eps = {}
        for (name, d, load), u, e in zip(self.comps, U, eps):
            z = u.T @ W
            post_eps[name] = e + z
            for s, Phi in load.items():
                x[self.si[s]] += Phi @ z
        return x, post_eps


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Note-derived anchors: sourced monthly/point values quoted in the anchors'
# own source notes (same public sources). They are conditioned like anchors but
# reported separately; a formal anchor whose value is exactly the mean of the
# components added here is evaluated only (avoids double counting evidence).
# A value that is an exact linear combination of other conditioned values
# (e.g. a regrade month whose jet and diesel cracks are both present) is skipped.
# --------------------------------------------------------------------------- #
NOTE_SPECS = {
    # parent id: (series, confidence, tolerance, [(YYYY-MM month mean | date, value), ...])
    "MD-2018-11": ("oecd_europe_md_stocks_mb", "high", 4.0, [
        ("2018-06", 250.2), ("2018-08", 270.9), ("2018-12", 256.5), ("2019-01", 256.4),
        ("2019-10", 267.0), ("2019-12", 277.0)]),
    "MD-2020-09": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2020-07", 334.1), ("2020-10", 334.0)]),
    "MD-2021-12": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2021-10", 251.2)]),
    "MD-2022-09": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2022-10", 238.4), ("2022-11", 239.7)]),
    "MD-2024-06": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2024-10", 254.3), ("2024-12", 263.8)]),
    "MD-2025-06": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2025-08", 263.7), ("2025-11", 245.9)]),
    "MD-2026-04": ("oecd_europe_md_stocks_mb", "high", 4.0, [("2026-02", 257.6), ("2026-03", 259.0)]),
    "DC-2018-Q4": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2018-09", 14.07), ("2018-10", 16.06), ("2018-11", 21.69)]),
    "DC-2021-Q2": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2021-03", 4.37), ("2021-04", 4.99), ("2021-05", 5.99)]),
    "DC-2021-Q4": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2021-09", 9.95), ("2021-10", 13.38), ("2021-11", 11.46)]),
    "DC-2022-04": ("nwe_diesel_crack_vs_dated", "high", 2.0, [("2022-03", 37.22), ("2022-05", 38.76)]),
    "DC-2022-10": ("nwe_diesel_crack_vs_dated", "high", 2.0, [("2022-09", 49.44), ("2022-11", 43.66)]),
    "DC-2023": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2023-01", 41.87), ("2023-02", 27.39), ("2023-03", 28.69), ("2023-04", 16.13),
        ("2023-05", 16.03), ("2023-06", 21.61), ("2023-07", 25.15), ("2023-08", 36.33),
        ("2023-09", 37.77), ("2023-10", 31.15), ("2023-11", 31.78)]),
    "DC-2024": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2024-01", 27.19), ("2024-02", 32.17), ("2024-03", 26.53), ("2024-04", 18.95),
        ("2024-05", 18.69), ("2024-09", 15.33), ("2024-10", 16.16), ("2024-11", 18.07)]),
    "DC-2025": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2025-05", 19.08), ("2025-06", 21.50), ("2025-07", 28.94), ("2025-09", 27.80),
        ("2025-10", 27.80), ("2025-11", 37.41), ("2025-12", 24.07)]),
    "DC-2026-03": ("nwe_diesel_crack_vs_dated", "high", 2.0, [
        ("2026-02", 23.00), ("2026-04", 53.22), ("2026-05", 49.71)]),
    "JC-2018-Q4": ("nwe_jet_crack_vs_dated", "high", 2.0, [
        ("2018-09", 13.02), ("2018-10", 15.64), ("2018-11", 19.67)]),
    "JC-2022-05": ("nwe_jet_crack_vs_dated", "high", 2.0, [("2022-03", 32.77), ("2022-04", 50.84)]),
    "JC-2022-10": ("nwe_jet_crack_vs_dated", "high", 2.0, [("2022-09", 45.06), ("2022-11", 40.97)]),
    "JC-2024": ("nwe_jet_crack_vs_dated", "high", 2.0, [
        ("2024-01", 31.30), ("2024-02", 30.42), ("2024-03", 23.62), ("2024-04", 18.12),
        ("2024-05", 20.97), ("2024-09", 14.12), ("2024-10", 15.64), ("2024-11", 17.33)]),
    "JC-2026-03": ("nwe_jet_crack_vs_dated", "high", 2.0, [("2026-04", 74.04), ("2026-05", 53.52)]),
    "RG-2023-01": ("nwe_jet_diesel_regrade", "high", 1.5, [("2022-12", 0.55), ("2023-02", 2.4)]),
    "RG-2023-H2": ("nwe_jet_diesel_regrade", "high", 1.5, [
        ("2023-06", -1.7), ("2023-07", 0.9), ("2023-08", 1.8), ("2023-09", -0.3),
        ("2023-10", 1.25), ("2023-11", 2.3)]),
    "RG-2025-07": ("nwe_jet_diesel_regrade", "high", 1.5, [("2025-05", 0.5), ("2025-06", -1.3)]),
    "RG-2026-02": ("nwe_jet_diesel_regrade", "high", 1.5, [("2025-12", 2.6), ("2026-01", 3.4)]),
    "GOC-2019": ("ice_gasoil_crack_vs_ice_brent", "high", 1.0, [
        ("2019-04", 12.84), ("2019-05", 14.40), ("2019-06", 13.26)]),
    "GOC-2020-11": ("ice_gasoil_crack_vs_ice_brent", "high", 1.0, [("2021-01", 4.83)]),
    "GOC-2022-10": ("ice_gasoil_crack_vs_ice_brent", "high", 1.0, [
        ("2022-09", 46.24), ("2022-11", 41.78)]),
    "BR-2026-ytd": ("brent_usd_bbl", "high", 1.0, [
        ("2026-01", 66.60), ("2026-02", 70.89), ("2026-03", 103.13), ("2026-05", 107.14),
        ("2026-06", 85.40), ("2026-07", 83.76), ("2026-08", 91.08)]),
    # ICE Brent M1 monthly means from the IEA futures tables quoted in the GO-* notes
    "GO-2018-11": ("brent_usd_bbl", "high", 1.0, [("2018-11", 65.95)]),
    "GO-2024-03": ("brent_usd_bbl", "high", 1.0, [("2024-03", 84.67)]),
    "GO-2024-11": ("brent_usd_bbl", "high", 1.0, [("2024-11", 73.40)]),
    "GO-2025-07": ("brent_usd_bbl", "high", 1.0, [("2025-07", 69.55)]),
    "GO-2025-11": ("brent_usd_bbl", "high", 1.0, [("2025-11", 63.66)]),
    "ARA-GO-2019-06": ("ara_gasoil_kt", "medium", 60.0, [("2019-05-31", 2807), ("2019-07-11", 2811)]),
    "ARA-GO-2020-06": ("ara_gasoil_kt", "medium", 30.0, [("2020-05-28", 2611), ("2020-07-09", 2679)]),
    "ARA-GO-2026-09": ("ara_gasoil_kt", "medium", 20.0, [("2026-09-10", 1680)]),
    "ARA-JET-2019": ("ara_jet_kt", "medium", 40.0, [
        ("2019-05-31", 751), ("2019-06-06", 744), ("2019-06-13", 832), ("2019-07-11", 796)]),
    "ARA-JET-2026-04": ("ara_jet_kt", "medium", 15.0, [("2026-04-15", 597)]),
    "ARA-JET-2026-09": ("ara_jet_kt", "medium", 10.0, [("2026-09-16", 543)]),
    "ARA-GO-2024-08": ("ara_jet_kt", "medium", 30.0, [("2024-08-08", 882)]),
    "ARA-GO-2024-Q4": ("ara_jet_kt", "medium", 40.0, [("2024-12-10", 921)]),
    "ARA-FO-2026-05": ("ara_fueloil_kt", "medium", 15.0, [("2026-09-10", 872)]),
    "ARA-GO-2024-06": ("ara_total_kt", "medium", 50.0, [("2024-06-20", 6114)]),
    "ARA-NAP-2026-04": ("ara_naphtha_kt", "medium", 15.0, [("2024-06-20", 375)]),
}
# Formal anchors whose value is (by their own note) the mean of components added
# above: conditioned through the components, evaluated only as themselves.
SUPERSEDED = {"DC-2018-Q4", "DC-2021-Q2", "DC-2021-Q4", "DC-2023", "DC-2024", "DC-2025",
              "JC-2018-Q4", "JC-2024", "RG-2023-H2", "GOC-2019", "BR-2026-ytd", "ARA-JET-2019"}


def note_anchors(anchors: list[dict]) -> list[dict]:
    by_id = {a["id"]: a for a in anchors}
    out = []
    for parent, (series, conf, tol, items) in NOTE_SPECS.items():
        par = by_id[parent]
        for per, val in items:
            if len(per) == 7:
                s = pd.Timestamp(per + "-01")
                e = s + pd.offsets.MonthEnd(0)
                stat = "mean"
            else:
                s = e = pd.Timestamp(per)
                stat = "level"
            out.append({
                "id": f"NOTE-{parent}-{per}", "series": series,
                "period_start": str(s.date()), "period_end": str(e.date()),
                "statistic": stat, "value": float(val), "units": par["units"],
                "tolerance": tol, "confidence": conf, "source_url": par["source_url"],
                "source_note": f"value quoted in the source note of {parent}",
                "is_note": True, "parent": parent,
            })
    return out


# "Since"/"record"/"high"/"low" statements in the notes: evaluated (not enforced).
NOTE_CHECKS = [
    ("MD-2026-01", "Jan-2026 OECD Europe MD is the lowest January in the grid (note: since 2005)"),
    ("MD-2021-01", "Jan-2021 is the 2018-2026 peak of OECD Europe MD (tolerance 4 mb)"),
    ("MD-2022-09", "Sep-2022 (235.5) is the 2022 low of OECD Europe MD (tolerance 4 mb)"),
    ("ARA-JET-2026-04", "ARA jet 29-Apr-2026 (552 kt) lowest since Mar-2020 (tolerance 15 kt)"),
    ("ARA-TOT-2026-05", "ARA total 27-May-2026 lowest since Nov-2014 (tolerance 30 kt)"),
    ("DC-2022-10-18", "18-Oct-2022 diesel crack is a record until Mar-2026 (tolerance 1 $/bbl)"),
]


def evaluate_note_checks(V: dict, grid: Grid, j: int) -> list[dict]:
    d = grid.dates
    md = grid.month_mean_step(V["oecd_gd"][:, j] + V["oecd_jet"][:, j])
    mm = pd.Series(md, index=d).groupby(grid.month).first()
    res = []
    for cid, text in NOTE_CHECKS:
        if cid == "MD-2026-01":
            if pd.Period("2026-01") not in mm.index:
                continue
            jan = mm[[p for p in mm.index if p.month == 1]]
            ok = bool(jan[pd.Period("2026-01")] <= jan.min() + 1e-9)
        elif cid == "MD-2021-01":
            ok = bool(mm[pd.Period("2021-01")] >= mm[mm.index >= pd.Period("2018-01")].max() - 4.0)
        elif cid == "MD-2022-09":
            ok = bool(mm[[p for p in mm.index if p.year == 2022]].min() >= 235.5 - 4.0)
        elif cid == "ARA-JET-2026-04":
            m = np.asarray((d >= "2020-04-01") & (d < "2026-04-24"))
            ok = bool(V["ara_jet"][m, j].min() >= 552 - 15)
        elif cid == "ARA-TOT-2026-05":
            tot = sum(V[x][:, j] for x in ARA_PUB["ara_total_kt"])
            m = np.asarray((d >= "2014-12-01") & (d < "2026-05-22"))
            ok = bool(tot[m].min() >= 4420 - 30)
        else:  # DC-2022-10-18
            m = np.asarray((d >= "2018-01-01") & (d < "2026-03-01"))
            ok = bool(V["diesel"][m, j].max() <= 70.1 + 1.0)
        res.append({"id": cid, "check": text, "pass": ok})
    return res


def plan_anchors(anchors: list[dict], grid: Grid) -> list[dict]:
    """Decide, per anchor, how it enters the model and how it is evaluated."""
    plans = []
    for a in anchors:
        p = dict(a)
        note = (a.get("source_note") or "").lower()
        series, stat = a["series"], a["statistic"]
        s, e = pd.Timestamp(a["period_start"]), pd.Timestamp(a["period_end"])
        p["mode"], p["reason"] = "condition", ""
        if a["value"] is None or a.get("tolerance") is None:
            p["mode"], p["reason"] = "not_modelled", "no numeric value/tolerance in anchor"
        elif series in NOT_MODELLED:
            p["mode"], p["reason"] = "not_modelled", NOT_MODELLED[series]
        elif e < grid.start or s > grid.end:
            p["mode"], p["reason"] = "not_modelled", "period outside the generated grid"
        if p["mode"] == "not_modelled":
            plans.append(p)
            continue
        mask = grid.period_mask(s, e)
        month_period = s.day == 1 and e == (s + pd.offsets.MonthEnd(0)) and s.month == e.month
        monthly_value = month_period and (series.startswith("oecd") or "monthly" in note)
        eval_stat, cond_w = "mean", mask / mask.sum()
        if stat in ("range_low", "range_high"):
            eval_stat = "q05" if stat == "range_low" else "q95"
            p["mode"], p["reason"] = "check", "range statistic: evaluated, informs priors"
        elif stat in ("max", "min") and not monthly_value and mask.sum() > 1:
            eval_stat = stat
            dd = DESIGNATED_DATES.get(a["id"])
            k = grid.nearest(dd) if dd else grid.nearest(s + (e - s) / 2)
            cond_w = np.zeros(grid.T)
            cond_w[k] = 1.0
        if "lower bound" in note:
            eval_stat, p["mode"] = "lower_bound", "check"
            p["reason"] = "lower bound only (per source note): evaluated as max >= value - tol"
        elif a["id"] in INTRADAY_IDS:
            p["mode"] = "check"
            p["reason"] = "intraday extreme, not representable by a weekly Friday value"
        elif "not representative" in note:
            p["mode"] = "check"
            p["reason"] = "expiry-day print, not representative of weekly Friday settles"
        elif a["id"] in SUPERSEDED:
            p["mode"] = "check"
            p["reason"] = ("superseded by its source-note components (conditioned as NOTE-* "
                           "anchors; avoids double counting the same evidence)")
        elif (series == "floating_storage_clean_products_global_mb"
              and a["confidence"] in ("high", "medium")):
            p["mode"] = "rejection"
            p["reason"] = ("floating-storage parameters drawn by rejection so the implied "
                           "global clean-product floating storage matches this anchor")
        elif series in FLOAT_SERIES:
            p["mode"] = "check"
            p["reason"] = (
                "floating storage is nonlinear in contango and every Europe anchor is "
                "UNSOURCED: prior-predictive, evaluated only"
            )
        elif series == "oecd_europe_jet_days_cover":
            p["mode"] = "check"
        if p["mode"] == "condition" and a["confidence"] == "UNSOURCED":
            p["mode"], p["reason"] = "weak", "UNSOURCED: weak observation, sd = 4 x tolerance"
        p["eval_stat"], p["mask"], p["cond_w"] = eval_stat, mask, cond_w
        p["obs_sd"] = float(a["tolerance"]) * CONF_MULT[a["confidence"]]
        plans.append(p)
    return plans


def eval_stat(plan: dict, path: np.ndarray) -> np.ndarray:
    """Statistic of a (T,) or (T, n) path over the anchor window."""
    p2 = path.reshape(path.shape[0], -1)
    m = plan["mask"]
    st = plan["eval_stat"]
    if st == "mean":
        out = (plan["mask"] / plan["mask"].sum()) @ p2
    elif st in ("max", "lower_bound"):
        out = p2[m].max(axis=0)
    elif st == "min":
        out = p2[m].min(axis=0)
    elif st == "q05":
        out = np.quantile(p2[m], 0.05, axis=0)
    else:
        out = np.quantile(p2[m], 0.95, axis=0)
    return out if path.ndim == 2 else out[0]


def anchor_hit(plan, sim) -> np.ndarray:
    v, tol = float(plan["value"]), float(plan["tolerance"])
    if plan["eval_stat"] == "lower_bound":
        return sim >= v - tol
    return np.abs(sim - v) <= tol


# --------------------------------------------------------------------------- #
# Term structure helpers (M1-M2 / M2-M3 / other curve spreads)
# --------------------------------------------------------------------------- #
def curve_legs(plan: dict) -> tuple[int, int]:
    """Leg indices (i, j) of an 'Mi minus Mj' curve anchor from its units string,
    using the ICE LSGO expiry rule (front month rolls ~2 business days before the
    14th of the delivery month -> front = current month on/before the 11th)."""
    units = plan["units"]
    inner = units[units.index("(") + 1: units.index(")")]
    left, right = [x.strip() for x in inner.split("minus")]
    d = pd.Timestamp(plan["period_start"])
    front = d.to_period("M") if d.day <= 11 else (d + pd.offsets.MonthBegin(1)).to_period("M")

    def leg(tok):
        per = pd.Period(pd.Timestamp("01 " + tok[:3] + " 20" + tok[3:]), "M")
        return (per - front).n + 1

    return leg(left), leg(right)


def curve_sum(i: int, j: int, rho) -> np.ndarray:
    """sum_{k=i}^{j-1} rho^(k-1): Mi-Mj = s1 * curve_sum under geometric decay."""
    rho = np.asarray(rho, dtype=float)
    return sum(rho ** (k - 1) for k in range(i, j))


def rho_of(s1, rho_b, rho_c):
    """M2-M3 / M1-M2 ratio: rho_b in backwardation, rho_c in contango."""
    return rho_c + (rho_b - rho_c) * expit(np.asarray(s1) / 8.0)


def solve_rho(i, j, s1, value) -> float:
    """rho such that s1 * curve_sum(i, j, rho) == value (clipped to [0.3, 1.2])."""
    if abs(s1) < 1e-6:
        return 0.8
    grid = np.linspace(0.3, 1.2, 901)
    err = np.abs(s1 * curve_sum(i, j, grid) - value)
    return float(grid[np.argmin(err)])


# --------------------------------------------------------------------------- #
# Stage 1: fundamentals block
# --------------------------------------------------------------------------- #
def build_stock_block(grid: Grid, plans, dem: dict) -> GaussianBlock:
    B = GaussianBlock(STOCK_BLOCK_SERIES, grid.T)
    T = grid.T
    days_jet = 33.75 + 3.75 * np.cos(2 * np.pi * (grid.doy - 15) / DAYS_PER_YEAR)
    base = {
        "oecd_gd": 220.0 + grid.seasonal(11.0, 250)
        + piecewise(grid.dates, [("2017-01-01", 10.0), ("2018-01-01", 0.0)], before=10.0,
                    after=0.0),
        "oecd_jet": days_jet * dem["jet_norm"],
        "ara_gasoil_fund": 2050.0 + grid.seasonal(150.0, 165),
        "ara_jet": 780.0 + grid.seasonal(60.0, 60),
        "ara_fo": np.full(T, 1100.0),
        "ara_gl": 1050.0 + grid.seasonal(80.0, 75),
        "ara_nap": np.full(T, 280.0),
    }
    base["ara_gasoil_pub"] = base["ara_gasoil_fund"].copy()
    for s, v in base.items():
        B.add_mean(s, v)

    def both(sname):  # ARA gasoil fundamental & published share every component
        return ["ara_gasoil_fund", "ara_gasoil_pub"] if sname == "ara_gasoil" else [sname]

    level_sd = {"oecd_gd": 15, "oecd_jet": 3, "ara_gasoil": 200, "ara_jet": 100,
                "ara_fo": 200, "ara_gl": 120, "ara_nap": 80}
    four_sd = {"oecd_gd": 5, "oecd_jet": 2, "ara_gasoil": 60, "ara_jet": 30,
               "ara_fo": 40, "ara_gl": 40, "ara_nap": 25}
    ar = {"oecd_gd": (0.965, 10.0), "oecd_jet": (0.96, 2.5), "ara_gasoil": (0.93, 170.0),
          "ara_jet": (0.92, 80.0), "ara_fo": (0.94, 170.0), "ara_gl": (0.90, 110.0),
          "ara_nap": (0.96, 70.0)}
    F = grid.fourier(2)
    for s in level_sd:
        B.add_comp(f"level_{s}", {x: np.full((T, 1), level_sd[s]) for x in both(s)})
        B.add_comp(f"fourier_{s}", {x: F * four_sd[s] for x in both(s)})
        L = grid.ar1_stationary(*ar[s])
        B.add_comp(f"ar1_{s}", {x: L for x in both(s)})
    Lf = grid.ar1_stationary(0.985, 1.0)
    load_f = {"oecd_gd": 12.0, "oecd_jet": 2.0, "ara_gasoil_fund": 140.0,
              "ara_gasoil_pub": 140.0, "ara_jet": 45.0}
    B.add_comp("tightness_factor", {s: Lf * w for s, w in load_f.items()})

    events = [
        ("covid_glut", box_profile(grid, "2020-03-20", "2021-03-31", 3), 0.35,
         {"oecd_gd": 45, "oecd_jet": 10, "ara_gasoil": 350, "ara_jet": 150, "ara_fo": 450,
          "ara_gl": 250, "ara_nap": 220}),
        ("pre_embargo_build", box_profile(grid, "2022-12-01", "2023-03-15", 2), 0.5,
         {"oecd_gd": 20, "ara_gasoil": 250}),
        ("hormuz_draw", box_profile(grid, "2026-03-01", grid.end + pd.Timedelta(days=60), 2),
         0.4, {"oecd_gd": -5, "oecd_jet": -6, "ara_gasoil": -150, "ara_jet": -220,
               "ara_fo": -250, "ara_gl": -50}),
    ]
    for name, prof, sd_rel, loads in events:
        comp = {}
        for s, w in loads.items():
            for x in both(s):
                B.add_mean(x, w * prof)
                comp[x] = prof * w * sd_rel
        B.add_comp(f"event_{name}", comp)
    pre_break = (grid.dates < ARA_COVERAGE_BREAK).astype(float)
    B.add_mean("ara_gasoil_pub", 550.0 * pre_break)
    B.add_comp("ara_coverage_shift", {"ara_gasoil_pub": pre_break * 250.0})

    for p in plans:
        if p["series"] not in STOCK_SERIES or p["mode"] not in ("condition", "weak"):
            continue
        w = p["cond_w"]
        ser = p["series"]
        if ser == "oecd_europe_md_stocks_mb":
            row = {"oecd_gd": w, "oecd_jet": w}
        elif ser == "oecd_europe_md_days_cover":
            row = {"oecd_gd": w / dem["md_fwd"], "oecd_jet": w / dem["md_fwd"]}
        elif ser == "oecd_europe_md_5yavg_mb":
            ref = pd.Timestamp(p["period_start"])
            ww = np.zeros(T)
            for y in range(1, 6):
                m = grid.month == (ref - pd.DateOffset(years=y)).to_period("M")
                ww[np.asarray(m)] += 1.0 / (5 * m.sum())
            row = {"oecd_gd": ww, "oecd_jet": ww}
        elif ser in ARA_PUB:
            row = {x: w for x in ARA_PUB[ser]}
        else:
            continue
        B.add_obs(p["id"], row, p["value"], p["obs_sd"])
    return B


def stock_derived(grid: Grid, X: np.ndarray, dem: dict) -> dict:
    """Derived fundamentals for every draw. X: (8, T, n) stock block draws."""
    g = {s: X[i] for i, s in enumerate(STOCK_BLOCK_SERIES)}
    gd_m = grid.month_mean_step(g["oecd_gd"])
    jet_m = grid.month_mean_step(g["oecd_jet"])
    md_m = gd_m + jet_m
    md_dev = md_m - grid.trailing_5y(md_m)
    ga_dev = g["ara_gasoil_fund"] - grid.trailing_5y(g["ara_gasoil_fund"])
    aj_dev = g["ara_jet"] - grid.trailing_5y(g["ara_jet"])
    # physical sum (mb) and the equal-weight z-composite that drives the price links
    D_mb = md_dev + (ga_dev * BBL_PER_T_GASOIL + aj_dev * BBL_PER_T_JET) / 1e3
    D = (md_dev / Z_SCALE["md"] + ga_dev / Z_SCALE["ara_gasoil"]
         + aj_dev / Z_SCALE["ara_jet"]) / 3.0
    jet_tot = jet_m + g["ara_jet"] * BBL_PER_T_JET / 1e3
    gd_tot = gd_m + g["ara_gasoil_fund"] * BBL_PER_T_GASOIL / 1e3
    jet_avg, gd_avg = grid.trailing_5y(jet_tot), grid.trailing_5y(gd_tot)
    rel = 100 * ((jet_tot - jet_avg) / jet_avg - (gd_tot - gd_avg) / gd_avg)
    return {
        **g,
        "gd_month": gd_m,
        "jet_month": jet_m,
        "md_month": md_m,
        "md_dev": md_dev,
        "ara_gasoil_dev": ga_dev,
        "ara_jet_dev": aj_dev,
        "D": D,
        "D_mb": D_mb,
        "rel": rel,
        "md_days": g["oecd_gd"] / dem["md_fwd"][:, None] + g["oecd_jet"] / dem["md_fwd"][:, None],
        "jet_days": g["oecd_jet"] / dem["jet_fwd"][:, None],
    }


# --------------------------------------------------------------------------- #
# Stage 2: structural link in PyMC
# --------------------------------------------------------------------------- #
def event_specs(grid: Grid):
    far = grid.end + pd.Timedelta(days=90)
    spread = [
        ("covid_demand", box_profile(grid, "2020-03-06", "2020-05-31", 2), -12.0, 6.0),
        ("russia_invasion", box_profile(grid, "2022-02-24", "2022-12-15", 1), 25.0, 20.0),
        ("french_strikes", box_profile(grid, "2022-09-27", "2022-11-10", 1), 20.0, 15.0),
        ("eu_embargo_prebuild", box_profile(grid, "2022-11-20", "2023-02-20", 1), -8.0, 8.0),
        ("red_sea", box_profile(grid, "2023-11-19", "2025-12-31", 3), 3.0, 4.0),
        ("rosneft_lukoil_sanctions", box_profile(grid, "2025-10-22", "2025-12-31", 1), 15.0, 10.0),
        ("iran_war_hormuz", spike_profile(grid, "2026-02-28", 16.0), 80.0, 50.0),
        ("summer_2026_reescalation", box_profile(grid, "2026-07-08", "2026-08-31", 1), 30.0, 20.0),
    ]
    regrade = [
        ("aviation_collapse", demand_paths(grid)["covid_av"] / 0.7, -6.0, 3.0),
        ("russia_invasion_jet", box_profile(grid, "2022-03-15", "2022-07-31", 2), 5.0, 5.0),
        ("french_strikes_diesel_squeeze", box_profile(grid, "2022-09-27", "2022-11-10", 1),
         -15.0, 10.0),
        ("iran_war_jet_spike", gamma_profile(grid, "2026-02-28", 3.0), 35.0, 20.0),
    ]
    return spread, regrade


def link_data(grid, plans, deriv):
    Dbar = np.nanmean(deriv["D"], axis=1)
    relbar = np.nanmean(deriv["rel"], axis=1)
    sp = [p for p in plans if p["series"] == "ice_gasoil_m1_m2_spread" and p["mode"] == "condition"]
    rg = [p for p in plans if p["series"] == "nwe_jet_diesel_regrade" and p["mode"] == "condition"]
    return {
        "Dbar": Dbar,
        "relbar": relbar,
        "sp_W": np.array([p["cond_w"] for p in sp]),
        "sp_y": np.array([p["value"] for p in sp], dtype=float),
        "sp_sd": np.array([p["obs_sd"] for p in sp]),
        "sp_ids": [p["id"] for p in sp],
        "rg_W": np.array([p["cond_w"] for p in rg]),
        "rg_y": np.array([p["value"] for p in rg], dtype=float),
        "rg_sd": np.array([p["obs_sd"] for p in rg]),
        "rg_ids": [p["id"] for p in rg],
    }


def fit_link_pymc(grid, ld, settings: Settings, log):
    import pymc as pm  # heavy import kept local
    import pytensor.tensor as pt

    spread_ev, regrade_ev = event_specs(grid)
    Ps = np.column_stack([e[1] for e in spread_ev])
    Pr = np.column_stack([e[1] for e in regrade_ev])
    cosj = np.cos(2 * np.pi * (grid.doy - 196) / DAYS_PER_YEAR)
    LP = LINK_PRIORS
    with pm.Model():
        carry = pm.TruncatedNormal("carry", mu=LP["carry"][0], sigma=LP["carry"][1],
                                   lower=10, upper=30)
        A = pm.LogNormal("A", mu=LP["A_log"][0], sigma=LP["A_log"][1])
        b = pm.LogNormal("b", mu=LP["b_log"][0], sigma=LP["b_log"][1])
        gs = pm.Normal("gamma_spread", mu=np.array([e[2] for e in spread_ev]),
                       sigma=np.array([e[3] for e in spread_ev]))
        tau = pm.HalfNormal("tau", sigma=LP["tau"])
        expo = pt.exp(pt.clip(-b * ld["Dbar"], -10.0, 4.0))
        mu = -carry + A * pt.dot(ld["sp_W"], expo) + pt.dot(ld["sp_W"] @ Ps, gs)
        pm.StudentT("y_spread", nu=4, mu=mu, sigma=pt.sqrt(ld["sp_sd"] ** 2 + tau**2),
                    observed=ld["sp_y"])
        r0 = pm.Normal("r0", mu=LP["r0"][0], sigma=LP["r0"][1])
        a_rel = pm.Normal("a_rel", mu=LP["a_rel"][0], sigma=LP["a_rel"][1])
        seas = pm.Normal("seas", mu=LP["seas"][0], sigma=LP["seas"][1])
        gr = pm.Normal("gamma_regrade", mu=np.array([e[2] for e in regrade_ev]),
                       sigma=np.array([e[3] for e in regrade_ev]))
        tau_r = pm.HalfNormal("tau_r", sigma=LP["tau_r"])
        mu_r = (r0 - a_rel * (ld["rg_W"] @ ld["relbar"]) + seas * (ld["rg_W"] @ cosj)
                + pt.dot(ld["rg_W"] @ Pr, gr))
        pm.StudentT("y_regrade", nu=4, mu=mu_r, sigma=pt.sqrt(ld["rg_sd"] ** 2 + tau_r**2),
                    observed=ld["rg_y"])
        import pytensor

        # No C compiler configured (e.g. cxx='' in ~/.pytensorrc) -> pure-Python NUTS is
        # ~30x slower; use the Numba backend instead (process-local, config untouched).
        mode = None if pytensor.config.cxx else "NUMBA"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            idata = pm.sample(draws=settings.pymc_draws, tune=settings.pymc_tune,
                              chains=settings.pymc_chains, cores=1, random_seed=settings.seed,
                              progressbar=False, target_accept=0.9,
                              compute_convergence_checks=False,
                              compile_kwargs={"mode": mode} if mode else None)
    post = idata.posterior
    flat = {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}
    summary = {}
    try:
        import arviz as az

        s = az.summary(idata, round_to=4)
        summary = {
            k: {"mean": float(r["mean"]), "sd": float(r["sd"]), "r_hat": float(r["r_hat"])}
            for k, r in s.iterrows()
        }
    except Exception as exc:  # pragma: no cover - arviz is a pymc dependency
        log(f"arviz summary failed: {exc}")
    div = int(idata.sample_stats["diverging"].values.sum())
    return flat, {"summary": summary, "divergences": div, "sampler": "pymc_nuts",
                  "pytensor_mode": mode or "default (C)",
                  "spread_events": [e[0] for e in spread_ev],
                  "regrade_events": [e[0] for e in regrade_ev],
                  "n_spread_anchors": len(ld["sp_y"]), "n_regrade_anchors": len(ld["rg_y"]),
                  "spread_anchor_ids": ld["sp_ids"], "regrade_anchor_ids": ld["rg_ids"]}


def fit_link_smc(grid, ld, settings: Settings, log, n_particles=None):
    """Adaptive tempered SMC (vectorised NumPy) targeting EXACTLY the same posterior as
    ``fit_link_pymc`` (same priors, Student-t(4) likelihoods). Used when PyTensor has no
    C compiler (pure-Python NUTS is prohibitively slow) and as a cross-check."""
    spread_ev, regrade_ev = event_specs(grid)
    Ps = np.column_stack([e[1] for e in spread_ev])
    Pr = np.column_stack([e[1] for e in regrade_ev])
    cosj = np.cos(2 * np.pi * (grid.doy - 196) / DAYS_PER_YEAR)
    LP = LINK_PRIORS
    Es, Er = len(spread_ev), len(regrade_ev)
    gs_mu, gs_sd = np.array([e[2] for e in spread_ev]), np.array([e[3] for e in spread_ev])
    gr_mu, gr_sd = np.array([e[2] for e in regrade_ev]), np.array([e[3] for e in regrade_ev])
    WPs, WPr = ld["sp_W"] @ Ps, ld["rg_W"] @ Pr
    rel_k, cos_k = ld["rg_W"] @ ld["relbar"], ld["rg_W"] @ cosj
    # unconstrained layout: carry, logA, logb, gs(Es), logtau, r0, a_rel, seas, gr(Er), logtau_r
    i_c, i_A, i_b = 0, 1, 2
    i_gs = slice(3, 3 + Es)
    i_t = 3 + Es
    i_r0, i_ar, i_se = i_t + 1, i_t + 2, i_t + 3
    i_gr = slice(i_t + 4, i_t + 4 + Er)
    i_tr = i_t + 4 + Er
    dim = i_tr + 1
    rng = rng_for(settings.seed, "link_smc")
    P = n_particles or (2000 if settings.fast else 4000)

    def log_prior(u):
        c = u[:, i_c]
        lp = np.where((c > 10) & (c < 30), stats.norm.logpdf(c, *LP["carry"]), -np.inf)
        lp = lp + stats.norm.logpdf(u[:, i_A], *LP["A_log"]) + stats.norm.logpdf(u[:, i_b], *LP["b_log"])
        lp = lp + stats.norm.logpdf(u[:, i_gs], gs_mu, gs_sd).sum(1)
        for i, s in ((i_t, LP["tau"]), (i_tr, LP["tau_r"])):  # HalfNormal on exp(u) + Jacobian
            lp = lp + stats.halfnorm.logpdf(np.exp(u[:, i]), scale=s) + u[:, i]
        lp = lp + stats.norm.logpdf(u[:, i_r0], *LP["r0"]) + stats.norm.logpdf(u[:, i_ar], *LP["a_rel"])
        lp = lp + stats.norm.logpdf(u[:, i_se], *LP["seas"]) + stats.norm.logpdf(u[:, i_gr], gr_mu, gr_sd).sum(1)
        return lp

    def log_lik(u):
        b = np.exp(u[:, i_b])
        expo = np.exp(np.clip(-b[:, None] * ld["Dbar"][None, :], -10.0, 4.0))
        mu = -u[:, [i_c]] + np.exp(u[:, [i_A]]) * (expo @ ld["sp_W"].T) + u[:, i_gs] @ WPs.T
        sig = np.sqrt(ld["sp_sd"][None, :] ** 2 + np.exp(u[:, [i_t]]) ** 2)
        ll = stats.t.logpdf(ld["sp_y"][None, :], 4, loc=mu, scale=sig).sum(1)
        mu_r = (u[:, [i_r0]] - u[:, [i_ar]] * rel_k[None, :] + u[:, [i_se]] * cos_k[None, :]
                + u[:, i_gr] @ WPr.T)
        sig_r = np.sqrt(ld["rg_sd"][None, :] ** 2 + np.exp(u[:, [i_tr]]) ** 2)
        return ll + stats.t.logpdf(ld["rg_y"][None, :], 4, loc=mu_r, scale=sig_r).sum(1)

    # initial particles from the prior
    u = np.zeros((P, dim))
    u[:, i_c] = stats.truncnorm.rvs((10 - LP["carry"][0]) / LP["carry"][1],
                                    (30 - LP["carry"][0]) / LP["carry"][1], loc=LP["carry"][0],
                                    scale=LP["carry"][1], size=P, random_state=rng)
    u[:, i_A] = rng.normal(*LP["A_log"], P)
    u[:, i_b] = rng.normal(*LP["b_log"], P)
    u[:, i_gs] = rng.normal(gs_mu, gs_sd, (P, Es))
    u[:, i_t] = np.log(np.abs(rng.normal(0, LP["tau"], P)) + 1e-9)
    u[:, i_r0] = rng.normal(*LP["r0"], P)
    u[:, i_ar] = rng.normal(*LP["a_rel"], P)
    u[:, i_se] = rng.normal(*LP["seas"], P)
    u[:, i_gr] = rng.normal(gr_mu, gr_sd, (P, Er))
    u[:, i_tr] = np.log(np.abs(rng.normal(0, LP["tau_r"], P)) + 1e-9)
    lp, ll = log_prior(u), log_lik(u)
    beta, stages, acc_hist = 0.0, 0, []
    while beta < 1.0:
        lo, hi = 0.0, 1.0 - beta
        for _ in range(50):  # bisection for ESS = P/2
            mid = (lo + hi) / 2
            w = mid * ll
            w = np.exp(w - w.max())
            ess = w.sum() ** 2 / (w**2).sum()
            lo, hi = (mid, hi) if ess > P / 2 else (lo, mid)
        d_beta = max(hi if beta + hi < 1.0 else 1.0 - beta, 1e-6)
        w = d_beta * ll
        w = np.exp(w - w.max())
        w /= w.sum()
        beta = min(1.0, beta + d_beta)
        pos = (rng.random() + np.arange(P)) / P  # systematic resampling
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), P - 1)
        u, lp, ll = u[idx], lp[idx], ll[idx]
        cov = np.cov(u.T) + 1e-9 * np.eye(dim)
        Lc = np.linalg.cholesky(cov) * (2.38 / np.sqrt(dim))
        acc = []
        for _ in range(12 if settings.fast else 20):
            prop = u + rng.standard_normal((P, dim)) @ Lc.T
            lp2 = log_prior(prop)
            ll2 = np.where(np.isfinite(lp2), log_lik(np.where(np.isfinite(lp2)[:, None], prop, u)), -np.inf)
            a = np.log(rng.random(P)) < (lp2 + beta * ll2 - lp - beta * ll)
            u[a], lp[a], ll[a] = prop[a], lp2[a], ll2[a]
            acc.append(a.mean())
        acc_hist.append(float(np.mean(acc)))
        stages += 1
    flat = {
        "carry": u[:, i_c], "A": np.exp(u[:, i_A]), "b": np.exp(u[:, i_b]),
        "gamma_spread": u[:, i_gs], "tau": np.exp(u[:, i_t]), "r0": u[:, i_r0],
        "a_rel": u[:, i_ar], "seas": u[:, i_se], "gamma_regrade": u[:, i_gr],
        "tau_r": np.exp(u[:, i_tr]),
    }
    summary = {}
    for k, v in flat.items():
        v2 = v.reshape(len(v), -1)
        names = [k] if v2.shape[1] == 1 else [f"{k}[{i}]" for i in range(v2.shape[1])]
        for i, nm in enumerate(names):
            summary[nm] = {"mean": round(float(v2[:, i].mean()), 4),
                           "sd": round(float(v2[:, i].std()), 4)}
    log(f"SMC link fit: {stages} tempering stages, mean MH acceptance "
        f"{np.mean(acc_hist):.2f}, {P} particles")
    return flat, {"summary": summary, "sampler": "numpy_tempered_smc", "stages": stages,
                  "particles": P, "mh_acceptance_by_stage": [round(a, 3) for a in acc_hist],
                  "spread_events": [e[0] for e in spread_ev],
                  "regrade_events": [e[0] for e in regrade_ev],
                  "n_spread_anchors": len(ld["sp_y"]), "n_regrade_anchors": len(ld["rg_y"]),
                  "spread_anchor_ids": ld["sp_ids"], "regrade_anchor_ids": ld["rg_ids"]}


def prior_link_draws(grid, n, rng):
    spread_ev, regrade_ev = event_specs(grid)
    LP = LINK_PRIORS
    carry = stats.truncnorm.rvs((10 - LP["carry"][0]) / LP["carry"][1],
                                (30 - LP["carry"][0]) / LP["carry"][1],
                                loc=LP["carry"][0], scale=LP["carry"][1], size=n,
                                random_state=rng)
    return {
        "carry": carry,
        "A": np.exp(rng.normal(*LP["A_log"], n)),
        "b": np.exp(rng.normal(*LP["b_log"], n)),
        "gamma_spread": np.column_stack([rng.normal(e[2], e[3], n) for e in spread_ev]),
        "r0": rng.normal(*LP["r0"], n),
        "a_rel": rng.normal(*LP["a_rel"], n),
        "seas": rng.normal(*LP["seas"], n),
        "gamma_regrade": np.column_stack([rng.normal(e[2], e[3], n) for e in regrade_ev]),
    }


def select_draws(flat: dict, n: int) -> dict:
    """Deterministic evenly spaced thinning of the PyMC posterior to n draws."""
    m = len(flat["carry"])
    idx = np.linspace(0, m - 1, n).round().astype(int)
    return {k: v[idx] for k, v in flat.items()}


# --------------------------------------------------------------------------- #
# Stage 3-5: spread, curve, prices, floating storage (per draw)
# --------------------------------------------------------------------------- #
def _ema(x: np.ndarray, k: float) -> np.ndarray:
    """y_t = y_{t-1} + (x_t - y_{t-1}) / k along axis 0, y_0 = x_0."""
    a = 1.0 - 1.0 / k
    return lfilter([1.0 / k], [1.0, -a], x, axis=0, zi=a * x[:1])[0]


def _ar1_paths(rng, T, m, phi, stat_sd) -> np.ndarray:
    e = rng.standard_normal((T, m)) * stat_sd * np.sqrt(1 - phi**2)
    e[0] = e[0] / np.sqrt(1 - phi**2)
    return lfilter([1.0], [1.0, -phi], e, axis=0)


def simulate_float(grid, S1, plans, seed, tag, condition, tries=64):
    """Europe distillate floating storage = base + K * EMA_3w(softplus(contango beyond a
    threshold)). With ``condition`` the parameters are drawn by rejection so that the
    implied global clean-product floating storage (Europe / share_eu) satisfies the
    sourced (non-UNSOURCED, non-low) global clean-product anchors within tolerance."""
    T, n = S1.shape
    rej = [p for p in plans if p["series"] == "floating_storage_clean_products_global_mb"
           and p["mode"] == "rejection"] if condition else []
    covid = box_profile(grid, "2020-03-15", "2021-03-31", 3)[:, None]
    out = {k: np.zeros((T, n)) for k in ("float_dg", "float_jet", "float_total",
                                          "float_global_clean")}
    n_fail = 0
    for j in range(n):
        r = rng_for(seed, "float", tag, j)
        thr = r.normal(12.0, 3.0, tries)
        K = np.exp(r.normal(np.log(0.8), 0.3, tries))
        b0 = np.exp(r.normal(np.log(2.5), 0.3, tries))
        share_dg = r.beta(30, 10, tries)  # ~0.75 diesel/gasoil
        share_eu = r.beta(12, 28, tries)  # ~0.30 Europe share of global clean (UNSOURCED)
        on = 3.0 * softplus((-S1[:, j, None] - thr[None, :]) / 3.0)
        base = b0[None, :] * np.exp(_ar1_paths(r, T, tries, 0.9, 0.25) - 0.5 * 0.25**2)
        ftot = base + K[None, :] * _ema(on, 3.0)
        glob = ftot / share_eu[None, :]
        k = 0
        if rej:
            viol = np.zeros(tries)
            for p in rej:
                st = eval_stat(p, glob)
                viol = np.maximum(viol, np.abs(st - float(p["value"])) / float(p["tolerance"]))
            ok = np.where(viol <= 1.0)[0]
            k = int(ok[0]) if len(ok) else int(np.argmin(viol))
            n_fail += int(len(ok) == 0)
        sdg = np.clip(share_dg[k] - 0.12 * covid[:, 0], 0.4, 0.95)
        out["float_total"][:, j] = ftot[:, k]
        out["float_dg"][:, j] = ftot[:, k] * sdg
        out["float_jet"][:, j] = ftot[:, k] * (1 - sdg)
        out["float_global_clean"][:, j] = glob[:, k]
    out["float_rejection_failures"] = np.full(n, n_fail)
    return out


def simulate_market(grid, plans, deriv, theta, dem, seed, condition, tag):
    """Given stock draws (deriv) and link-parameter draws (theta) of equal length n,
    return all market variables for every draw."""
    n = deriv["D"].shape[1]
    T = grid.T
    spread_ev, regrade_ev = event_specs(grid)
    Ps = np.column_stack([e[1] for e in spread_ev])
    Pr = np.column_stack([e[1] for e in regrade_ev])
    ev_sd_s = np.array([e[3] for e in spread_ev]) * 0.75
    rng = rng_for(seed, "market", tag)
    rb = np.clip(rng.normal(RHO_PRIORS["rho_b"][0], RHO_PRIORS["rho_b"][1], n), *RHO_PRIORS["rho_b"][2:])
    rc = np.clip(rng.normal(RHO_PRIORS["rho_c"][0], RHO_PRIORS["rho_c"][1], n), *RHO_PRIORS["rho_c"][2:])
    sp_plans = [p for p in plans if p["series"] == "ice_gasoil_m1_m2_spread"
                and p["mode"] in ("condition", "weak")]
    cv_plans = [p for p in plans if p["series"] == "ice_gasoil_other_curve_spread"
                and p["mode"] in ("condition", "weak")]
    for p in cv_plans:
        p["legs"] = curve_legs(p)
    S1 = np.zeros((T, n))
    M23 = np.zeros((T, n))
    for j in range(n):
        D = np.nan_to_num(deriv["D"][:, j])
        mean = (-theta["carry"][j] + theta["A"][j] * np.exp(np.clip(-theta["b"][j] * D, -10, 4))
                + Ps @ theta["gamma_spread"][j])
        B = GaussianBlock(["s1"], T)
        B.add_mean("s1", mean)
        lam = 1.0 / rng.gamma(3.0, 1.0 / 3.0, T)  # InvGamma(nu/2, nu/2), nu = 6
        innov = 3.0 * (1 + np.clip(mean, 0, None) / 30.0) * np.sqrt(lam)
        B.add_comp("ar1_t", {"s1": grid.ar1_factor(0.8, innov * np.sqrt(1 - 0.8**2))})
        B.add_comp("events", {"s1": Ps * ev_sd_s})
        B.add_comp("level", {"s1": np.full((T, 1), 5.0)})
        if condition:
            for p in sp_plans:
                B.add_obs(p["id"], {"s1": p["cond_w"]}, p["value"], p["obs_sd"])
            for p in cv_plans:
                i, k = p["legs"]
                fac = float(curve_sum(i, k, rb[j]))
                B.add_obs(p["id"], {"s1": p["cond_w"]}, p["value"] / fac, p["obs_sd"] / fac)
        x, _ = B.sample(rng_for(seed, "spread", tag, j), 1, condition=condition)
        s = x[0, :, 0]
        F = theta["carry"][j] + 15.0
        S1[:, j] = -F + 3.0 * softplus((s + F) / 3.0)
    # M2-M3 = rho(s1) s1 + n, n ~ AR(1) conditioned on curve anchors (vectorised)
    base23 = rho_of(S1, rb[None, :], rc[None, :]) * S1
    B = GaussianBlock(["n"], T)
    B.add_comp("ar1", {"n": grid.ar1_stationary(0.7, 1.5)})
    if condition:
        for p in cv_plans:
            i, k = p["legs"]
            kk = int(np.argmax(p["cond_w"]))
            tgt = np.empty(n)
            for j in range(n):
                r = solve_rho(i, k, S1[kk, j], p["value"])
                tgt[j] = r * S1[kk, j] - base23[kk, j]
            B.add_obs(p["id"], {"n": p["cond_w"]}, tgt, 1.5 * CONF_MULT[p["confidence"]])
    xn, _ = B.sample(rng_for(seed, "m23", tag), n, mean=np.zeros((1, T)), condition=condition)
    M23 = base23 + xn[0]

    # ---- price block (vectorised: per-draw means, shared covariance)
    cosj = np.cos(2 * np.pi * (grid.doy - 196) / DAYS_PER_YEAR)
    mean = np.zeros((4, T, n))
    mean[0] = 68.0
    mean[1] = 12.0 + 0.30 * S1 + grid.seasonal(1.5, 20)[:, None]
    mean[2] = 0.8
    mean[3] = (theta["r0"][None, :] - theta["a_rel"][None, :] * np.nan_to_num(deriv["rel"])
               + theta["seas"][None, :] * cosj[:, None] + Pr @ theta["gamma_regrade"].T)
    B = GaussianBlock(PRICE_BLOCK_SERIES, T)
    B.add_comp("ar1_brent", {"brent": grid.ar1_stationary(0.99, 22.0)})
    B.add_comp("level_brent", {"brent": np.full((T, 1), 10.0)})
    vol = 1.0 + 2.0 * crisis_profile(grid)  # crisis-regime volatility multiplier

    def het_ar1(phi, stat_sd):
        return grid.ar1_factor(phi, stat_sd * np.sqrt(1 - phi**2) * vol)

    B.add_comp("ar1_diesel", {"diesel": het_ar1(0.93, 7.0)})
    B.add_comp("level_diesel", {"diesel": np.full((T, 1), 3.0)})
    B.add_comp("ar1_basis", {"basis": het_ar1(0.90, 5.0)})
    B.add_comp("ar1_regrade", {"regrade": het_ar1(0.85, 2.5)})
    B.add_comp("level_regrade", {"regrade": np.full((T, 1), 1.0)})
    B.add_comp("events_regrade", {"regrade": Pr * (np.array([e[3] for e in regrade_ev]) * 0.3)})
    if condition:
        for p in plans:
            if p["series"] in PRICE_MAPS and p["mode"] in ("condition", "weak"):
                row = {s: c * p["cond_w"] for s, c in PRICE_MAPS[p["series"]].items()}
                B.add_obs(p["id"], row, p["value"], p["obs_sd"])
    xp, _ = B.sample(rng_for(seed, "prices", tag), n, mean=mean, condition=condition)
    brent, diesel, basis, regrade = xp

    # ---- floating storage (nonlinear in contango)
    fl = simulate_float(grid, S1, plans, seed, tag, condition)
    return {
        "s1": S1,
        "m23": M23,
        "brent": brent,
        "diesel": diesel,
        "basis": basis,
        "regrade": regrade,
        **fl,
        "rho_b": rb,
        "rho_c": rc,
        "carry": np.asarray(theta["carry"]),
    }


def anchor_path(series: str, V: dict) -> np.ndarray | None:
    """Weekly path (T, n) on which an anchor's statistic is evaluated."""
    if series == "oecd_europe_md_stocks_mb":
        return V["oecd_gd"] + V["oecd_jet"]
    if series == "oecd_europe_md_days_cover":
        return V["md_days"]
    if series == "oecd_europe_jet_days_cover":
        return V["jet_days"]
    if series in ARA_PUB:
        return sum(V[x] for x in ARA_PUB[series])
    if series in PRICE_MAPS:
        return sum(c * V[s] for s, c in PRICE_MAPS[series].items())
    if series == "ice_gasoil_m1_m2_spread":
        return V["s1"]
    if series == "floating_storage_distillates_europe_med_mb":
        return V["float_total"]
    if series == "floating_storage_clean_products_global_mb":
        return V["float_global_clean"]
    return None


def evaluate_anchors(plans, V: dict, grid: Grid) -> dict:
    """{anchor_id: (n,) simulated statistic} for every evaluable anchor."""
    out = {}
    for p in plans:
        if p["mode"] == "not_modelled":
            continue
        ser = p["series"]
        if ser == "oecd_europe_md_5yavg_mb":
            md = V["oecd_gd"] + V["oecd_jet"]
            ref = pd.Timestamp(p["period_start"])
            vals = []
            for y in range(1, 6):
                m = np.asarray(grid.month == (ref - pd.DateOffset(years=y)).to_period("M"))
                vals.append(md[m].mean(axis=0))
            out[p["id"]] = np.mean(vals, axis=0)
        elif ser == "ice_gasoil_other_curve_spread":
            i, k = curve_legs(p)
            kk = int(np.argmax(p["cond_w"]))
            s1, m23 = V["s1"][kk], V["m23"][kk]
            rho = np.clip(m23 / np.where(np.abs(s1) < 1e-6, 1e-6, s1), 0.0, 1.5)
            out[p["id"]] = s1 * curve_sum(i, k, rho)
        else:
            path = anchor_path(ser, V)
            if path is not None:
                out[p["id"]] = eval_stat(p, path)
    return out


# --------------------------------------------------------------------------- #
# Full generative pass
# --------------------------------------------------------------------------- #
def generative_pass(grid, plans, dem, settings, theta_fn, n, condition, tag, log):
    """Stocks -> link parameters -> market. theta_fn(deriv, n) supplies link draws."""
    Bst = build_stock_block(grid, plans, dem)
    t0 = time.time()
    X, eps = Bst.sample(rng_for(settings.seed, "stocks", tag), n, condition=condition)
    deriv = stock_derived(grid, X, dem)
    log(f"[{tag}] stock block: {len(Bst.obs)} observations, {n} draws, {time.time()-t0:.1f}s")
    theta, link_info = theta_fn(deriv, n)
    t0 = time.time()
    mk = simulate_market(grid, plans, deriv, theta, dem, settings.seed, condition, tag)
    log(f"[{tag}] market blocks: {time.time()-t0:.1f}s")
    V = {**deriv, **mk}
    V["ara_shift"] = eps["ara_coverage_shift"][0] * 250.0 + 550.0
    return V, theta, link_info


def valid_draws(V, grid) -> np.ndarray:
    ok = np.ones(V["s1"].shape[1], dtype=bool)
    for k in ("oecd_gd", "oecd_jet", "ara_gasoil_pub", "ara_gasoil_fund", "ara_jet", "ara_fo",
              "ara_gl", "ara_nap"):
        ok &= (V[k] > 0).all(axis=0)
    ok &= (V["brent"] > 5).all(axis=0)
    gasoil = BBL_PER_T_GASOIL * (V["brent"] + V["diesel"] - V["basis"])
    ok &= (gasoil > 50).all(axis=0)
    ok &= np.isfinite(V["s1"]).all(axis=0) & np.isfinite(V["m23"]).all(axis=0)
    return ok


def take(V: dict, idx) -> dict:
    out = {}
    for k, v in V.items():
        v = np.asarray(v)
        if v.ndim == 2:
            out[k] = v[:, idx]
        elif v.ndim == 1 and v.shape[0] >= np.max(idx) + 1 and k in ("rho_b", "rho_c", "carry", "float_rejection_failures",
                                                                      "ara_shift"):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Weekly truth table
# --------------------------------------------------------------------------- #
def weekly_variables(V: dict, grid: Grid, dem: dict) -> dict:
    """All published weekly variables (T, n) with identities enforced after rounding."""
    r3 = lambda a: np.round(a, 3)  # noqa: E731
    gd = r3(grid.month_mean_step(V["oecd_gd"]))
    jet = r3(grid.month_mean_step(V["oecd_jet"]))
    diesel = r3(V["diesel"])
    regrade = r3(V["regrade"])
    out = {
        "gasoil_spread_m2_m3": r3(V["m23"]),
        "jet_vs_diesel_crack_spread": regrade,
        "oecd_eur_middist_stocks_mb": gd + jet,
        "oecd_eur_gasoil_diesel_stocks_mb": gd,
        "oecd_eur_jet_kero_stocks_mb": jet,
        "ara_gasoil_stocks_kt": r3(V["ara_gasoil_pub"]),
        "ara_jet_stocks_kt": r3(V["ara_jet"]),
        "ara_fueloil_stocks_kt": r3(V["ara_fo"]),
        "ara_gasoline_stocks_kt": r3(V["ara_gl"]),
        "ara_naphtha_stocks_kt": r3(V["ara_nap"]),
        "float_storage_eur_diesel_gasoil_mb": r3(V["float_dg"]),
        "float_storage_eur_jet_mb": r3(V["float_jet"]),
        "brent_m1_usd_bbl": r3(V["brent"]),
        "ice_gasoil_m1_usd_t": r3(BBL_PER_T_GASOIL * (V["brent"] + V["diesel"] - V["basis"])),
        "nwe_diesel_crack_usd_bbl": diesel,
        "nwe_jet_crack_usd_bbl": diesel + regrade,
        "gasoil_spread_m1_m2": r3(V["s1"]),
    }
    out["ara_gasoil_stocks_kt_coverage_adj"] = r3(V["ara_gasoil_fund"])
    out["oecd_eur_middist_stocks_dev_5y_mb"] = r3(V["md_dev"])
    out["ara_gasoil_stocks_dev_5y_kt"] = r3(V["ara_gasoil_dev"])
    out["ara_jet_stocks_dev_5y_kt"] = r3(V["ara_jet_dev"])
    out["combined_distillate_stock_dev_mb"] = r3(V["D_mb"])
    out["combined_distillate_stock_dev_z"] = r3(V["D"])
    out["jet_vs_gasoil_rel_stock_dev_pct"] = r3(V["rel"])
    out["oecd_eur_middist_days_cover"] = r3((gd + jet) / dem["md_fwd"][:, None])
    for v in ("ara_gasoil_stocks_kt", "ara_jet_stocks_kt"):
        w = np.zeros_like(out[v])
        w[1:] = out[v][1:] - out[v][:-1]
        out[v + "_wow"] = r3(w)
    ft = out["float_storage_eur_diesel_gasoil_mb"] + out["float_storage_eur_jet_mb"]
    w = np.zeros_like(ft)
    w[1:] = ft[1:] - ft[:-1]
    out["float_storage_eur_total_mb_wow"] = r3(w)
    return out


# Monthly aggregation rules (output stage; the simulation itself is weekly).
MONTH_MEAN_VARS = TARGETS + PRICE_VARS  # prices, cracks, spreads, regrade: month mean
MONTH_EOM_VARS = ARA_VARS + FLOAT_VARS + [  # stocks and stock-derived: last Friday
    "ara_gasoil_stocks_kt_coverage_adj", "oecd_eur_middist_stocks_dev_5y_mb",
    "ara_gasoil_stocks_dev_5y_kt", "ara_jet_stocks_dev_5y_kt",
    "combined_distillate_stock_dev_mb", "combined_distillate_stock_dev_z",
    "jet_vs_gasoil_rel_stock_dev_pct"]
AGGREGATION_RULES = {
    "frequency": "monthly (date = first of the month; complete months only)",
    "month_mean": "calendar-month mean of the weekly Friday values: "
    + ", ".join(MONTH_MEAN_VARS),
    "end_of_month": "last weekly (Friday) observation in the month: "
    + ", ".join(MONTH_EOM_VARS),
    "oecd_monthly": "own monthly value: " + ", ".join(OECD_VARS),
    "identities": "after rounding: nwe_jet_crack_usd_bbl = nwe_diesel_crack_usd_bbl + "
    "jet_vs_diesel_crack_spread; oecd_eur_middist_stocks_mb = gasoil_diesel + jet_kero",
    "oecd_eur_middist_days_cover": "oecd_eur_middist_stocks_mb / month-mean forward "
    "middle-distillate demand (mb/d)",
    "_mom": "month-on-month change of the end-of-month level",
    "posterior_bands": "the same rules applied per posterior draw before p10/p50/p90",
    "vintages": "the same rules applied to the weekly vintage values known at as_of; a "
    "month appears only once every input to it was published before as_of",
}


def monthly_variables(W: dict, grid: Grid, dem: dict) -> dict:
    """Monthly (M, n) published variables from the weekly (T, n) ones (full grid,
    incl. burn-in and any incomplete last month; callers mask with ``grid.mtab``)."""
    r3 = lambda a: np.round(a, 3)  # noqa: E731
    out = {}
    for v in MONTH_MEAN_VARS:
        out[v] = r3(grid.month_mean(W[v]))
    for v in MONTH_EOM_VARS:
        out[v] = grid.month_last(W[v])
    for v in ("oecd_eur_gasoil_diesel_stocks_mb", "oecd_eur_jet_kero_stocks_mb"):
        out[v] = grid.month_last(W[v])  # constant within its reference month
    out["nwe_jet_crack_usd_bbl"] = out["nwe_diesel_crack_usd_bbl"] + out["jet_vs_diesel_crack_spread"]
    out["oecd_eur_middist_stocks_mb"] = (out["oecd_eur_gasoil_diesel_stocks_mb"]
                                         + out["oecd_eur_jet_kero_stocks_mb"])
    dem_m = grid.month_mean(dem["md_fwd"])
    out["oecd_eur_middist_days_cover"] = r3(out["oecd_eur_middist_stocks_mb"] / dem_m[:, None])
    for v in ("ara_gasoil_stocks_kt", "ara_jet_stocks_kt"):
        w = np.zeros_like(out[v])
        w[1:] = out[v][1:] - out[v][:-1]
        out[v + "_mom"] = r3(w)
    ft = out["float_storage_eur_diesel_gasoil_mb"] + out["float_storage_eur_jet_mb"]
    w = np.zeros_like(ft)
    w[1:] = ft[1:] - ft[:-1]
    out["float_storage_eur_total_mb_mom"] = r3(w)
    order = BASE_VARS + [k for k in out if k not in BASE_VARS]
    return {k: out[k] for k in order}


# --------------------------------------------------------------------------- #
# Vintages
# --------------------------------------------------------------------------- #
class VintageEngine:
    """Point-in-time publication + coherent seeded revision paths."""

    OECD_SD = {"oecd_eur_gasoil_diesel_stocks_mb": (1.6, 1.0, 0.7),
               "oecd_eur_jet_kero_stocks_mb": (0.6, 0.4, 0.25)}
    FLOAT_REL_SD = (0.12, 0.10, 0.07, 0.05)
    ARA_REL_SD = 0.004

    def __init__(self, grid: Grid, final: dict, seed: int):
        self.grid, self.final, self.seed = grid, final, seed
        d = grid.dates
        self.pub = {}
        for v in BASE_VARS:
            fam = FAMILY[v]
            if fam == "price":
                self.pub[v] = d
            elif fam == "ara":
                self.pub[v] = d - pd.Timedelta(days=1)
            elif fam == "float":
                self.pub[v] = d + pd.Timedelta(days=6)
            else:  # IEA OMR mid-month of reference month + 2
                self.pub[v] = self.omr_date(grid.month, 2)
        self.err = {}
        for v in ARA_VARS:
            self.err[v] = rng_for(seed, "rev", v).normal(0, self.ARA_REL_SD, grid.T) * final[v]
        for v in FLOAT_VARS:
            u = rng_for(seed, "rev", v).normal(0, 1, (grid.T, 4)) * np.array(self.FLOAT_REL_SD)
            self.err[v] = u * final[v][:, None]
        nm = len(grid.months)
        for v, sds in self.OECD_SD.items():
            u = rng_for(seed, "rev", v).normal(0, 1, (nm, 3)) * np.array(sds)
            self.err[v] = u  # per reference month, revision increments

    @staticmethod
    def omr_date(months: pd.PeriodIndex, k: int) -> pd.DatetimeIndex:
        return (months + k).to_timestamp() + pd.Timedelta(days=14)

    def values_at(self, a: pd.Timestamp) -> tuple[dict, dict]:
        """(values, publication dates) as known strictly before as_of ``a``;
        unpublished entries are NaN."""
        g = self.grid
        vals, pubs = {}, {}
        for v in BASE_VARS:
            fam = FAMILY[v]
            pub = self.pub[v]
            avail = np.asarray(pub < a)
            x = self.final[v].astype(float).copy()
            if fam == "ara":
                k = np.floor((a - pub).days.values / 7.0)
                x = x + np.where(k < 1, self.err[v], 0.0)
            elif fam == "float":
                k = np.floor((a - pub).days.values / 7.0).astype(int)
                e = np.zeros(g.T)
                for i in range(4):
                    e += np.where(k <= i, self.err[v][:, i], 0.0)
                x = np.maximum(x + e, 0.0)
            elif fam == "oecd" and v != "oecd_eur_middist_stocks_mb":
                x = x + self._oecd_err(v, a)
            vals[v] = np.where(avail, x, np.nan)
            pubs[v] = pub
        vals["oecd_eur_middist_stocks_mb"] = (vals["oecd_eur_gasoil_diesel_stocks_mb"]
                                              + vals["oecd_eur_jet_kero_stocks_mb"])
        return vals, pubs

    def _oecd_err(self, v, a):
        g = self.grid
        u = self.err[v]  # (nm, 3)
        nrev = np.zeros(len(g.months), dtype=int)
        for r in (3, 4, 5):
            nrev += np.asarray(self.omr_date(g.months, r) < a).astype(int)
        e_month = np.zeros(len(g.months))
        for i in range(3):
            e_month += np.where(nrev <= i, u[:, i], 0.0)
        return e_month[g.month_code]


def assert_point_in_time(vals: dict, pubs: dict, a: pd.Timestamp):
    for v, x in vals.items():
        fin = np.isfinite(x)
        if fin.any():
            assert (pubs[v][fin] < a).all(), f"look-ahead in {v} at {a.date()}"


def _ar1_fit(dev: np.ndarray, lo=0.3, hi=0.995):
    d = dev[np.isfinite(dev)]
    if len(d) < 10:
        return 0.9, float(np.nanstd(d) if len(d) else 1.0) or 1.0
    x0, x1 = d[:-1], d[1:]
    phi = float(np.clip(np.dot(x0, x1) / max(np.dot(x0, x0), 1e-9), lo, hi))
    sig = float(np.std(x1 - phi * x0)) or 1e-3
    return phi, sig


def delivery_months(a: pd.Timestamp) -> list[pd.Timestamp]:
    """Forward horizons h = 1..6: the as_of month itself (unknown on its 1st day) up to
    as_of + 5 months (date = first of the month)."""
    return [a + pd.DateOffset(months=h) for h in range(0, 6)]


def month_fridays(m: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="W-FRI")


def forecast_eom_fundamental(x, last, grid, a, rng, n, clip0=True):
    """Weekly seasonal-naive (trailing 5y same-week mean) + mean-reverting AR(1)
    deviation fitted on the vintage; returns the END-OF-MONTH (last Friday) value of
    each delivery month, matching the monthly aggregation rule for stocks."""
    fut_idx = [int(round((month_fridays(m)[-1] - grid.start).days / 7)) for m in delivery_months(a)]
    lags = [52 * k for k in range(1, 6)]
    H = max(fut_idx) - last

    def seas(t):
        vals = [x[t - L] for L in lags if 0 <= t - L <= last and np.isfinite(x[t - L])]
        return np.mean(vals) if vals else x[last]

    hist = np.arange(max(0, last - 260), last + 1)
    dev = np.array([x[t] - seas(t) for t in hist])
    phi, sig = _ar1_fit(dev)
    d = np.full(n, x[last] - seas(last))
    paths = np.zeros((H + 1, n))
    for h in range(1, H + 1):
        d = phi * d + sig * rng.standard_normal(n)
        paths[h] = d
    out = []
    for t in fut_idx:
        v = seas(t) + paths[t - last]
        out.append(np.maximum(v, 0) if clip0 else v)
    return out


def forecast_monthly_oecd(xm_hist: np.ndarray, rng, n, n_ahead):
    """xm_hist: monthly vintage values (NaN beyond last published). Returns
    (n_ahead, n) simulated values for months after the last published one."""
    last = int(np.where(np.isfinite(xm_hist))[0].max())
    lags = [12 * k for k in range(1, 6)]

    def seas(t):
        vals = [xm_hist[t - L] for L in lags if 0 <= t - L <= last and np.isfinite(xm_hist[t - L])]
        return np.mean(vals) if vals else xm_hist[last]

    hist = np.arange(max(0, last - 60), last + 1)
    dev = np.array([xm_hist[t] - seas(t) for t in hist])
    phi, sig = _ar1_fit(dev, 0.3, 0.97)
    d = np.full(n, xm_hist[last] - seas(last))
    out = np.zeros((n_ahead, n))
    for h in range(1, n_ahead + 1):
        d = phi * d + sig * rng.standard_normal(n)
        out[h - 1] = seas(last + h) + d
    return last, out


def conj_linreg_draws(X, y, n, rng):
    """Normal-inverse-gamma conjugate regression; returns beta draws (n, p) and the
    OLS residual AR(1) parameters."""
    p = X.shape[1]
    V0inv = np.eye(p) / 100.0**2
    Vn = np.linalg.inv(V0inv + X.T @ X)
    bn = Vn @ X.T @ y
    a0, b0 = 2.0, float(np.var(y)) + 1e-6
    an = a0 + len(y) / 2
    bn_ = b0 + 0.5 * float(y @ y - bn @ (V0inv + X.T @ X) @ bn)
    sig2 = bn_ / rng.gamma(an, 1.0, n)
    Lc = np.linalg.cholesky(Vn + 1e-12 * np.eye(p))
    beta = bn[None, :] + np.sqrt(sig2)[:, None] * (rng.standard_normal((n, p)) @ Lc.T)
    phi, sig = _ar1_fit(y - X @ bn, 0.0, 0.98)
    return beta, bn, phi, sig


def vintage_monthly(grid: Grid, vals: dict, pubs: dict) -> tuple[dict, dict]:
    """Monthly vintage values from weekly vintage values (NaN = unpublished), using the
    output aggregation rules. A month is NaN unless every input to it is published
    (month mean: every Friday; end-of-month / OECD: the last Friday) and the month is
    complete. publication_date = publication of the last input (the last Friday's)."""
    r3 = lambda a: np.round(a, 3)  # noqa: E731
    mv, mp = {}, {}
    for v in BASE_VARS:
        x = grid.month_mean(vals[v]) if v in MONTH_MEAN_VARS else grid.month_last(vals[v])
        mv[v] = np.where(grid.month_complete, r3(x), np.nan)
        mp[v] = pubs[v][grid.month_last_idx]
    for v in ("oecd_eur_gasoil_diesel_stocks_mb", "oecd_eur_jet_kero_stocks_mb"):
        mv[v] = np.where(grid.month_complete, grid.month_last(vals[v]), np.nan)
    mv["nwe_jet_crack_usd_bbl"] = mv["nwe_diesel_crack_usd_bbl"] + mv["jet_vs_diesel_crack_spread"]
    mv["oecd_eur_middist_stocks_mb"] = (mv["oecd_eur_gasoil_diesel_stocks_mb"]
                                        + mv["oecd_eur_jet_kero_stocks_mb"])
    return mv, mp


def build_vintages(grid, final, dem, settings, log):
    eng = VintageEngine(grid, final, settings.seed)
    as_ofs = pd.date_range(AS_OF_START, settings.end_date, freq="MS")
    long_rows, wide_frames = [], []
    b_prior = float(np.exp(LINK_PRIORS["b_log"][0])) / Z_SCALE["md"]  # per mb, OECD only
    cosd = np.cos(2 * np.pi * grid.doy / DAYS_PER_YEAR)
    sind = np.sin(2 * np.pi * grid.doy / DAYS_PER_YEAR)
    for ai, a in enumerate(as_ofs):
        vals, pubs = eng.values_at(a)
        assert_point_in_time(vals, pubs, a)  # nothing published on/after as_of
        mv, mp = vintage_monthly(grid, vals, pubs)
        assert_point_in_time(mv, mp, a)
        lo = a - pd.DateOffset(months=settings.vintage_window_months)
        win = np.asarray((grid.mdates >= lo) & (grid.mdates < a))
        for v in BASE_VARS:
            m = win & np.isfinite(mv[v])
            if not m.any():
                continue
            long_rows.append(pd.DataFrame({
                "as_of_date": a, "date": grid.mdates[m], "horizon": 0, "variable": v,
                "value": mv[v][m], "p10": np.nan, "p50": np.nan, "p90": np.nan,
                "value_type": "vintage_actual", "units": UNITS[v], "is_synthetic": True,
                "publication_date": mp[v][m],
            }))
        # wide: months where the target is published; ragged edge carried forward
        wm = win & np.isfinite(mv["gasoil_spread_m2_m3"])
        wdf = pd.DataFrame({v: mv[v] for v in BASE_VARS}, index=grid.mdates)
        wdf = wdf.loc[: grid.mdates[wm].max()].ffill().loc[grid.mdates[wm]]
        wdf.insert(0, "date", wdf.index)
        wdf.insert(0, "as_of_date", a)
        wide_frames.append(wdf.reset_index(drop=True))

        # ---------------- forward rows (point-in-time) ----------------
        rng = rng_for(settings.seed, "forecast", ai)
        n = settings.fc_draws
        months = delivery_months(a)
        fc = {}
        last_price = int(np.where(np.isfinite(vals["gasoil_spread_m2_m3"]))[0].max())
        for v in ARA_VARS + FLOAT_VARS:
            lastv = int(np.where(np.isfinite(vals[v]))[0].max())
            fc[v] = forecast_eom_fundamental(vals[v], lastv, grid, a, rng, n)
        # OECD monthly (gd, jet simulated; MD = gd + jet per simulation)
        month_of = {}
        for v in ("oecd_eur_gasoil_diesel_stocks_mb", "oecd_eur_jet_kero_stocks_mb"):
            xm = np.full(len(grid.months), np.nan)
            fin = np.isfinite(vals[v])
            xm[grid.month_code[fin]] = vals[v][fin]
            last_m = int(np.where(np.isfinite(xm))[0].max())
            last_period = grid.months[last_m]
            n_ahead = (months[-1].to_period("M") - last_period).n
            _, sims = forecast_monthly_oecd(xm, rng, n, n_ahead)
            month_of[v] = (last_period, sims)
        for v in ("oecd_eur_gasoil_diesel_stocks_mb", "oecd_eur_jet_kero_stocks_mb"):
            lp, sims = month_of[v]
            fc[v] = [sims[(m.to_period("M") - lp).n - 1] for m in months]
        fc["oecd_eur_middist_stocks_mb"] = [
            fc["oecd_eur_gasoil_diesel_stocks_mb"][h] + fc["oecd_eur_jet_kero_stocks_mb"][h]
            for h in range(6)
        ]
        # price martingales
        for v in ("brent_m1_usd_bbl", "ice_gasoil_m1_usd_t", "nwe_diesel_crack_usd_bbl",
                  "nwe_jet_crack_usd_bbl"):
            x = vals[v][: last_price + 1]
            recent = x[-53:]
            fcv = []
            for m in months:
                tau = max((m + pd.Timedelta(days=14) - grid.dates[last_price]).days / 7.0, 1.0)
                if v in ("brent_m1_usd_bbl", "ice_gasoil_m1_usd_t"):
                    sig = float(np.std(np.diff(np.log(recent))))
                    fcv.append(x[-1] * np.exp(sig * np.sqrt(tau) * rng.standard_normal(n)))
                else:
                    sig = float(np.std(np.diff(recent)))
                    fcv.append(x[-1] + sig * np.sqrt(tau) * rng.standard_normal(n))
            fc[v] = fcv
        # structural targets: Bayesian (conjugate) link + OU residual, point-in-time
        md_v = vals["oecd_eur_middist_stocks_mb"].copy()
        md_ff = pd.Series(md_v).ffill().values
        md_avg = grid.trailing_5y(np.nan_to_num(md_ff, nan=np.nanmean(md_ff)))
        D_v = md_ff - md_avg
        gd_ff = pd.Series(vals["oecd_eur_gasoil_diesel_stocks_mb"]).ffill().values
        jt_ff = pd.Series(vals["oecd_eur_jet_kero_stocks_mb"]).ffill().values
        gd_a = grid.trailing_5y(np.nan_to_num(gd_ff, nan=np.nanmean(gd_ff)))
        jt_a = grid.trailing_5y(np.nan_to_num(jt_ff, nan=np.nanmean(jt_ff)))
        rel_v = 100 * ((jt_ff - jt_a) / jt_a - (gd_ff - gd_a) / gd_a)
        hist = np.arange(max(0, last_price - 260), last_price + 1)
        hist = hist[np.isfinite(D_v[hist])]
        md_fc_mean = np.array([np.mean(fc["oecd_eur_middist_stocks_mb"][h]) for h in range(6)])
        for v in ("gasoil_spread_m2_m3", "gasoil_spread_m1_m2", "jet_vs_diesel_crack_spread"):
            y = vals[v][hist]
            if v == "jet_vs_diesel_crack_spread":
                X = np.column_stack([np.ones(len(hist)), cosd[hist], sind[hist], rel_v[hist]])
            else:
                X = np.column_stack([np.ones(len(hist)), np.exp(np.clip(-b_prior * D_v[hist], -8, 4))])
            beta, bhat, phi, sig = conj_linreg_draws(X, y, n, rng)
            u_last = y[-1] - X[-1] @ bhat
            fcv = []
            for h, m in enumerate(months):
                fr = month_fridays(m)
                taus = np.array([(f - grid.dates[last_price]).days / 7.0 for f in fr])
                doy = fr.dayofyear.values.astype(float)
                if v == "jet_vs_diesel_crack_spread":
                    rel_f = rel_v[last_price] * 0.9 ** (h + 1)
                    Xf = np.column_stack([np.ones(len(fr)), np.cos(2 * np.pi * doy / DAYS_PER_YEAR),
                                          np.sin(2 * np.pi * doy / DAYS_PER_YEAR),
                                          np.full(len(fr), rel_f)])
                else:
                    seas5 = md_avg[min(grid.T - 1, last_price)]  # 5y average level at as_of
                    Dm = md_fc_mean[h] - seas5
                    Xf = np.column_stack([np.ones(len(fr)),
                                          np.full(len(fr), np.exp(np.clip(-b_prior * Dm, -8, 4)))])
                struct = beta @ Xf.T  # (n, weeks)
                resid = np.array([u_last * phi**t for t in taus])[None, :]
                var_t = np.array([sig**2 * (1 - phi ** (2 * t)) / max(1 - phi**2, 1e-6)
                                  for t in taus])
                noise = rng.standard_normal((n, len(fr))) * np.sqrt(var_t)[None, :]
                fcv.append((struct + resid + noise).mean(axis=1))
            fc[v] = fcv
        for v, sims in fc.items():
            vt = "fundamental_forecast" if FAMILY[v] in ("oecd", "ara", "float") else "forward_curve"
            q = np.array([np.quantile(s, [0.1, 0.5, 0.9]) for s in sims])
            long_rows.append(pd.DataFrame({
                "as_of_date": a, "date": months, "horizon": np.arange(1, 7), "variable": v,
                "value": q[:, 1], "p10": q[:, 0], "p50": q[:, 1], "p90": q[:, 2],
                "value_type": vt, "units": UNITS[v], "is_synthetic": True,
                "publication_date": pd.NaT,
            }))
        if ai % 24 == 0:
            log(f"vintage {a.date()} done")
    long_df = pd.concat(long_rows, ignore_index=True)
    long_df["value_type"] = pd.Categorical(
        long_df["value_type"], ["vintage_actual", "forward_curve", "fundamental_forecast"])
    long_df = long_df.sort_values(["as_of_date", "value_type", "variable", "date"],
                                  kind="mergesort").reset_index(drop=True)
    long_df["value_type"] = long_df["value_type"].astype(str)
    wide = pd.concat(wide_frames, ignore_index=True)[["as_of_date", "date"] + BASE_VARS]
    return long_df, wide, as_ofs


# --------------------------------------------------------------------------- #
# Checks (prior / posterior predictive) and episode statistics
# --------------------------------------------------------------------------- #
def episode_stats(W: dict, dates: pd.DatetimeIndex) -> dict:
    """Episode statistics on the MONTHLY published variables (table months only)."""
    d = dates
    m23, m12, rg = W["gasoil_spread_m2_m3"], W["gasoil_spread_m1_m2"], W["jet_vs_diesel_crack_spread"]
    ft = W["float_storage_eur_diesel_gasoil_mb"] + W["float_storage_eur_jet_mb"]
    dev = W["combined_distillate_stock_dev_z"]

    def sel(a, b):
        return np.asarray((d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b)))

    q2 = sel("2020-04-01", "2020-06-30")
    base = sel("2018-01-01", "2019-12-31")
    y22 = sel("2022-03-01", "2022-11-30")
    tab = sel("2018-01-01", "2100-01-01")
    n = m23.shape[1]
    sp = np.array([stats.spearmanr(dev[tab, j], m23[tab, j])[0] for j in range(n)])
    return {
        "q2_2020_median_m2_m3": np.median(m23[q2], axis=0),
        "max_2022_m2_m3": m23[y22].max(axis=0),
        "max_2018_19_m2_m3": m23[base].max(axis=0),
        "m1_m2_global_max_in_2026": np.array([d[tab][np.argmax(m12[tab, j])] >= pd.Timestamp("2026-02-28")
                                              for j in range(n)]),
        "regrade_apr2020_mean": rg[sel("2020-04-01", "2020-04-30")].mean(axis=0),
        "regrade_2018_19_median": np.median(rg[base], axis=0),
        "regrade_oct2022_mean": rg[sel("2022-10-01", "2022-10-31")].mean(axis=0),
        "regrade_mar2026_mean": rg[sel("2026-03-01", "2026-03-31")].mean(axis=0),
        "float_peak_in_2020_h1": np.array([pd.Timestamp("2020-01-01") <= d[tab][np.argmax(ft[tab, j])]
                                           <= pd.Timestamp("2020-06-30") for j in range(n)]),
        "spearman_dev_m2_m3": sp,
    }


def summarise(arr) -> dict:
    a = np.asarray(arr, dtype=float)
    if a.dtype == bool or set(np.unique(a)).issubset({0.0, 1.0}):
        return {"share_true": float(np.mean(a))}
    q = np.quantile(a, [0.05, 0.5, 0.95])
    return {"p05": round(float(q[0]), 3), "p50": round(float(q[1]), 3), "p95": round(float(q[2]), 3)}


def predictive_check(plans, sims: dict, Mo: dict, grid: Grid) -> dict:
    """Coverage of anchors by the 90% predictive interval (weekly internal path, where
    the calibration happens) + episode summaries on the monthly published variables."""
    cov, inside = [], {}
    for p in plans:
        if p["id"] not in sims or p["mode"] == "not_modelled":
            continue
        s = sims[p["id"]]
        lo, hi = np.quantile(s, [0.05, 0.95])
        v, tol = float(p["value"]), float(p["tolerance"])
        ok = (lo - tol) <= v <= (hi + tol)
        inside[p["id"]] = bool(ok)
        cov.append(ok)
    tabM = {k: v[grid.mtab] for k, v in Mo.items()}
    ep = episode_stats(tabM, grid.mdates[grid.mtab])
    return {
        "n_anchors": len(cov),
        "anchor_coverage_90pct_interval_plus_tol": round(float(np.mean(cov)), 4),
        "episode_stats": {k: summarise(v) for k, v in ep.items()},
    }


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def write_csv(df: pd.DataFrame, path: Path, float_format="%.3f"):
    df.to_csv(path, index=False, float_format=float_format, date_format="%Y-%m-%d",
              lineterminator="\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


ASSUMPTIONS = [
    "Weekly grid = Fridays; a 'week' value is the Friday settle / end-of-week level. Point "
    "anchors map to the nearest Friday; period anchors to the mean over Fridays in the "
    "period (nearest Friday to the midpoint when a period contains no Friday).",
    "Grid starts 2012-07-06; 2012-2017 is a prior-only burn-in (no anchors) used for 5-year "
    "same-week averages and early vintages. The simulation (and all anchor conditioning / "
    "evaluation) is weekly; only the published outputs are monthly.",
    "Monthly aggregation (output stage): prices, cracks, spreads, regrade and both targets "
    "(gasoil_spread_m2_m3, jet_vs_diesel_crack_spread, gasoil_spread_m1_m2, Brent, ICE "
    "gasoil, NWE cracks) = calendar-month MEAN of the weekly Friday values; stock levels "
    "(ARA weekly stocks, coverage-adjusted ARA gasoil, floating storage) and stock-derived "
    "columns (5y deviations, combined deviation in mb and z, jet-vs-gasoil relative "
    "deviation) = END-OF-MONTH value, i.e. the last Friday observation in the month "
    "(consistent with OECD end-month stocks); OECD series = their own monthly value. "
    "Identities are re-imposed after rounding (jet crack = diesel crack + regrade; OECD MD "
    "= gasoil/diesel + jet/kero); days cover = OECD MD / month-mean forward demand; *_mom "
    "= month-on-month change of the end-of-month level. The monthly table runs from "
    "2018-01-01 to the last COMPLETE month (last calendar day <= end date); posterior "
    "bands apply the same rules per draw before taking p10/p50/p90.",
    "Anchor observation sd = tolerance x {high 1, medium 1.5, low 3}; UNSOURCED anchors "
    "enter as weak observations with sd = 4 x tolerance (floating-storage UNSOURCED anchors "
    "only shape priors, because floating storage is nonlinear in contango).",
    "max/min anchors: single-date -> point; single calendar month of a monthly series (OECD, "
    "EIA monthly Brent) -> monthly mean; multi-week windows -> conditioned at a designated "
    "Friday (source-note date or window midpoint) and evaluated as the window max/min.",
    "range_low/range_high anchors are not conditioned (they inform the priors) and are "
    "evaluated as the 5th/95th percentile of weekly values over the period.",
    "Anchors whose value is an intraday extreme (JD-2026-03-04-intraday, RG-2026-03-peak), "
    "'lower bound only' anchors (SPR-2022-peak: hit = max >= value - tol) and prints the note "
    "calls 'not representative' (SPR-2025-07 expiry-day squeeze) are evaluated only; a "
    "weekly Friday value cannot reproduce intraday or expiry-day extremes.",
    "Structural-link fit backend: the full run samples the PyMC model with NUTS (Numba "
    "backend when PyTensor has no C compiler configured) and cross-checks the posterior "
    "means with a vectorised NumPy tempered-SMC sampler of the identical model; --fast uses "
    "the SMC sampler only (same priors and likelihood) to keep test runtime low.",
    "OECD Europe gasoil/diesel vs jet/kero split (UNSOURCED): jet/kero stocks prior mean = "
    "days-of-cover seasonality (37.5 days in Jan -> 30 days mid-year, IEA Apr-2026 box) x "
    "a normal jet demand of 1.5 mb/d (+/-10% summer peak); gasoil/diesel = 220 mb + "
    "seasonality peaking early Sep. Middle distillates = gasoil/diesel + jet/kero exactly.",
    "Demand paths (days-of-cover denominators) are deterministic assumptions: gasoil/diesel "
    "5.0 mb/d (+/-6% winter peak) and jet 1.5 mb/d, with COVID multipliers (aviation trough "
    "0.30 in Apr-2020 recovering to 1.0 by mid-2024; road trough 0.78).",
    "ARA gasoil coverage break modelled as a level shift: published = coverage-adjusted "
    "fundamental + shift for dates before 2021-01-01 (prior N(550, 250^2) kt, posterior "
    "reported in MANIFEST). The break date sits between the last high-coverage anchor "
    "(Jul-2020) and the first low-coverage anchor (Feb-2022); the stock deviation driving "
    "prices uses the coverage-adjusted series. Conflict: IG's 'lowest since Apr-2014' "
    "(Feb-2022) is not reconcilable with a pre-2021 coverage uplift; the prior-only burn-in "
    "is not calibrated to it.",
    "Combined distillate stock deviation (link driver) D_z = equal-weight z-composite of "
    "three deviations from their trailing 5y same-week averages: OECD Europe MD (scale 25 "
    "mb), coverage-adjusted ARA gasoil (250 kt) and ARA jet (120 kt). Equal weights give the "
    "ARA delivery hub of ICE LSGO a voice: in 2026 OECD MD sat near its 5y average (emergency "
    "releases) while ARA hit multi-year lows. The physical sum in mb (OECD MD dev + ARA dev "
    "x 7.45/7.88 bbl/t) is also published. Trailing averages use whatever years exist "
    "before 2017; the 2012-2016 burn-in OECD gasoil/diesel prior mean is +10 mb (fading to 0 "
    "over 2017; UNSOURCED, product-glut era) so 2018-19 deviations are not biased high.",
    "Theory-of-storage link: M1-M2 = -carry + A exp(-b D_z) + event shocks; priors carry "
    "N(20,3) truncated [10,30], A logN(log 22, 0.4), b logN(log 0.8, 0.5) per unit z; "
    "Student-t(4) likelihood with extra scatter tau. Fitted to anchor-paired periods using "
    "the posterior-mean D_z path (errors-in-variables ignored).",
    "Note-derived anchors: ~100 sourced monthly/point values quoted inside the anchors' own "
    "source notes (IEA monthly MD stocks and NWE cracks, ICE Brent M1 monthly means from the "
    "IEA futures tables, EIA monthly Brent 2026, Insights Global weekly prints) are "
    "conditioned like anchors (IEA/EIA tables 'high', press prints 'medium') and reported "
    "separately in MANIFEST.note_anchors. Values that are exact linear combinations of other "
    "conditioned values are skipped; formal anchors that are exactly the mean of added "
    "components (DC-2018-Q4, DC-2021-Q2/Q4, DC-2023/2024/2025, JC-2018-Q4, JC-2024, "
    "RG-2023-H2, GOC-2019, BR-2026-ytd, ARA-JET-2019) are evaluated rather than conditioned "
    "a second time. 'Lowest since'/'record' statements are evaluated (MANIFEST.note_checks), "
    "not enforced.",
    "Weekly M1-M2 residual: AR(1) phi=0.8 with Student-t(6) innovations (InvGamma scale "
    "mixture) of scale 3 x (1 + max(structural mean, 0)/30) $/t, plus event-amplitude "
    "deviations (sd 0.75 x the event prior sd) and a level offset (sd 5); hard smooth floor "
    "at -(carry + 15 $/t floating-storage premium). Spread events: COVID demand collapse "
    "(-12 +/- 6), Russian invasion, French strikes, EU-embargo pre-build contango, Red Sea, "
    "Rosneft/Lukoil sanctions, Iran war / Hormuz (spike decaying with a 16-week half-life "
    "from 28-Feb-2026) and a Jul-Aug 2026 re-escalation box.",
    "Curve shape (assumption): M2-M3 = rho x M1-M2 + AR(1) noise (sd 1.5), rho = 0.60-0.85 "
    "(prior N(0.72, 0.06)) in backwardation and 0.80-1.00 (N(0.90, 0.05)) in contango, "
    "logistic switch with scale 8 $/t. Other curve anchors (e.g. Jun26-Dec26) are mapped "
    "with geometric decay of consecutive monthly spreads; front month = current month on "
    "or before the 11th (ICE LSGO expiry ~2 business days before the 14th).",
    "Regrade link: regrade = r0 - a_rel x (jet minus gasoil relative stock deviation, %) + "
    "summer seasonality (peak mid-Jul) + events (aviation collapse, 2022 spring jet "
    "tightness, Oct-2022 diesel squeeze, 2026 Hormuz jet spike rising to a peak 3 weeks after "
    "28-Feb-2026 then decaying).",
    "Price block: Brent AR(1) (phi 0.99, sd 22) around 68 $/bbl; NWE diesel crack mean = 12 + "
    "0.30 x M1-M2 + winter seasonality (AR(1) sd 7); ICE-vs-physical basis mean 0.8 (AR(1) "
    "sd 5); regrade AR(1) sd 2.5; diesel, basis and regrade innovations are x3 in acute-"
    "stress weeks (2022 invasion/strikes, late-2025 sanctions, 2026 war). Jet crack = diesel "
    "crack + regrade (exact); ICE gasoil M1 = (Brent + diesel crack - basis) x 7.45 (exact). "
    "Dated vs ICE Brent and Rotterdam barge vs NWE cargo differences are ignored.",
    "Europe distillate floating storage (UNSOURCED): base ~2.5 mb (lognormal AR(1)) + K x "
    "EMA_3w(softplus(-(M1-M2) - threshold)), threshold N(12,3) $/t, K logN(log 0.8, 0.3) "
    "mb per $/t; diesel/gasoil share Beta(30,10) (jet share +12pp during COVID); Europe "
    "share of global clean-product floating storage Beta(12,28) (~0.30) used only to check "
    "the global anchors. The float parameters (threshold, K, base, shares) are drawn by "
    "rejection per posterior draw (64 candidates) so that the implied global clean-product "
    "floating storage over 15-Apr..15-Jun-2020 matches FS-2020-clean / FS-2020-clean-lo "
    "(medium) within tolerance - a soft inequality handled by rejection; draws with no "
    "accepted candidate keep the least-violating one and are counted in the MANIFEST.",
    "Truth = ONE posterior draw: the draw with the most confidence-weighted anchor hits "
    "(high 1, medium 0.3, low 0.1; note-derived x0.3; ties by clipped z^2) - the most "
    "anchor-consistent "
    "draw. Every candidate is an exact posterior sample; a single coherent draw keeps "
    "realistic volatility; a pointwise median over-smooths. p10/p50/p90 bands over all "
    "posterior draws are written to the posterior-bands file (kept out of the truth table "
    "so formulas like 'y ~ .' cannot pick up anchor-conditioned information).",
    "Monthly truth table holds reference-period FINAL values (no publication lag). "
    "Publication timing lives only in the vintage tables.",
    "Publication: prices on the Friday itself; ARA (Insights Global) Thursday before the "
    "Friday; floating storage the following Thursday (Friday + 6 days); IEA OMR on the 15th "
    "of reference month + 2 (so at as_of = 1st of month M the latest reference month is "
    "M-3). A weekly value is in a vintage only if published strictly before as_of_date; "
    "a MONTH is in a vintage only if every input to its aggregate was (month mean: every "
    "Friday; end-of-month / OECD: the last Friday), and its value is the aggregation of "
    "the weekly vintage values known at as_of_date. publication_date = publication of "
    "the last input (last Friday's price / ARA print / floating-storage print; the OMR "
    "for OECD). Floating-storage end-of-month values are therefore usually first "
    "published after the following as_of_date.",
    "Revisions: prices none; ARA first print N(0, 0.4%) then final after one week; floating "
    "storage relative revisions with sds (12, 10, 7, 5)% that vanish one by one over the "
    "first 4 weeks (first print ~19% sd); OECD gasoil/diesel (1.6, 1.0, 0.7) mb and jet "
    "(0.6, 0.4, 0.25) mb revision increments removed at the next three OMRs (final after "
    "3 revisions); OECD MD vintage = gd + jet vintage. Revision paths are seeded per "
    "(variable, date) so one date's value evolves coherently across as_of_dates.",
    "Vintage long file: monthly vintage_actual rows restricted to the trailing 36 months "
    "before each as_of_date (older months remain available from earlier as_of_dates), "
    "horizon = 0, with a publication_date column. Wide file: one row per (as_of_date, "
    "month) where the target month is published; the ragged edge (OECD reference-month "
    "lag, floating storage lag) is filled with the latest published value as known at "
    "as_of_date.",
    "Forward rows: horizon h = 1..6 is the calendar month starting as_of_date + (h-1) "
    "months, i.e. h1 = the as_of month itself (none of it is known on its 1st day) and "
    "h6 = as_of + 5 months (date = first of the month); value = p50 of the monthly "
    "aggregate under the same rules as the table (month mean for prices/spreads, "
    "end-of-month for ARA and floating storage, monthly value for OECD). Fundamentals: "
    "seasonal-naive (trailing 5y same-week/month mean from the vintage) + AR(1) deviation "
    "fitted on the weekly vintage. Prices: martingale with trailing 52-week vol. "
    "M1-M2, M2-M3: conjugate Bayesian regression on exp(-b D) with b fixed at its PRIOR "
    "mean and D from the OECD vintage only (the ARA coverage break is not knowable in real "
    "time) + OU residual decay; regrade: regression on seasonality and OECD relative stock "
    "deviation + OU residual. Only data published before as_of_date are used (asserted).",
]


def update_priors_md(path: Path, manifest: dict):
    if not path.exists():
        return False
    text = path.read_text()
    hr = manifest["anchor_hit_rates"]
    lines = [
        PRIORS_BEGIN,
        "",
        "## Generator assumptions",
        "",
        "Appended by `_md/__data/generate_distillate_quantamentals.py` "
        f"(v{GENERATOR_VERSION}); the researcher's content above is unchanged. Machine-readable "
        "results (anchor hit/miss, predictive checks) are in `MANIFEST.json`.",
        "",
        f"- Seed {manifest['seed']}, end date {manifest['end_date']}, "
        f"{manifest['settings']['draws']} posterior draws; truth = draw "
        f"#{manifest['truth_draw']['index']}.",
        "- Anchor hit rate (within tolerance, truth draw): "
        + ", ".join(f"{k} {v['hit']}/{v['n']}" for k, v in hr.items() if v["n"]),
        "",
    ]
    lines += [f"- {a}" for a in ASSUMPTIONS]
    lines += ["", PRIORS_END, ""]
    block = "\n".join(lines)
    if PRIORS_BEGIN in text and PRIORS_END in text:
        pre = text[: text.index(PRIORS_BEGIN)]
        post = text[text.index(PRIORS_END) + len(PRIORS_END):].lstrip("\n")
        text = pre + block + post
    else:
        text = text.rstrip("\n") + "\n\n" + block
    path.write_text(text)
    return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(settings: Settings, log=print) -> dict:
    t_start = time.time()
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(settings.anchors_path.read_text())
    grid = Grid(GRID_START, settings.end_date)
    dem = demand_paths(grid)
    plans = plan_anchors(meta["anchors"] + note_anchors(meta["anchors"]), grid)
    log(f"grid {grid.start.date()}..{grid.end.date()} T={grid.T}; anchors {len(plans)}")

    # ---------------- prior predictive (no conditioning, link params from priors)
    def prior_theta(deriv, n):
        return prior_link_draws(grid, n, rng_for(settings.seed, "prior_theta")), {}

    Vp, _, _ = generative_pass(grid, plans, dem, settings, prior_theta, settings.prior_draws,
                               False, "prior", log)
    Mp = monthly_variables(weekly_variables(Vp, grid, dem), grid, dem)
    prior_check = predictive_check(plans, evaluate_anchors(plans, Vp, grid), Mp, grid)

    # ---------------- posterior
    n_total = int(np.ceil(settings.draws * 1.25)) + 4
    link_store = {}

    def post_theta(deriv, n):
        ld = link_data(grid, plans, deriv)
        t0 = time.time()
        if settings.link_backend == "pymc":
            flat, info = fit_link_pymc(grid, ld, settings, log)
            info["seconds"] = round(time.time() - t0, 1)
            log(f"PyMC link fit: {info['seconds']}s, divergences={info['divergences']}")
            # independent cross-check of the same posterior with the NumPy SMC
            flat_smc, info_smc = fit_link_smc(grid, ld, settings, log)
            info["smc_cross_check"] = {
                k: {"pymc_mean": round(float(np.mean(flat[k])), 4),
                    "smc_mean": round(float(np.mean(flat_smc[k])), 4),
                    "pymc_sd": round(float(np.std(flat[k])), 4)}
                for k in ("carry", "A", "b", "tau", "r0", "a_rel", "seas", "tau_r")
            }
        else:
            flat, info = fit_link_smc(grid, ld, settings, log)
            info["seconds"] = round(time.time() - t0, 1)
        link_store["flat"] = flat
        return select_draws(flat, n), info

    V, theta, link_info = generative_pass(grid, plans, dem, settings, post_theta, n_total, True,
                                          "post", log)
    ok = valid_draws(V, grid)
    idx = np.where(ok)[0][: settings.draws]
    if len(idx) < settings.draws:
        warnings.warn(f"only {len(idx)} valid posterior draws of {settings.draws} requested")
    V = take(V, idx)
    W = weekly_variables(V, grid, dem)
    Mo = monthly_variables(W, grid, dem)
    sims = evaluate_anchors(plans, V, grid)
    post_check = predictive_check(plans, sims, Mo, grid)

    # ---------------- truth draw: most anchor-consistent posterior draw
    wconf = {"high": 1.0, "medium": 0.3, "low": 0.1}
    score = np.zeros(len(idx))
    for p in plans:
        if p["id"] in sims and p["confidence"] in wconf:
            z = (sims[p["id"]] - float(p["value"])) / float(p["tolerance"])
            wk = wconf[p["confidence"]] * (0.3 if p.get("is_note") else 1.0)
            score -= wk * anchor_hit(p, sims[p["id"]])
            score += 0.01 * wk * np.minimum(z**2, 9.0)
    j = int(np.argmin(score))
    log(f"truth draw {j} (score {score[j]:.1f}; median {np.median(score):.1f})")

    # ---------------- anchor report on the truth draw
    report, hr, notes = [], {}, []
    for p in plans:
        row = {k: p.get(k) for k in ("id", "series", "statistic", "period_start", "period_end",
                                     "value", "tolerance", "confidence", "mode", "reason")}
        if p["id"] in sims:
            s = sims[p["id"]]
            sim = float(s[j])
            if p.get("is_note"):
                notes.append({"id": p["id"], "value": p["value"], "simulated": round(sim, 3),
                              "tolerance": p["tolerance"],
                              "hit": bool(anchor_hit(p, np.array([sim]))[0])})
                continue
            row.update({
                "eval_stat": p["eval_stat"],
                "simulated": round(sim, 3),
                "posterior_p05": round(float(np.quantile(s, 0.05)), 3),
                "posterior_p50": round(float(np.quantile(s, 0.5)), 3),
                "posterior_p95": round(float(np.quantile(s, 0.95)), 3),
                "abs_error": round(abs(sim - float(p["value"])), 3),
                "hit": bool(anchor_hit(p, np.array([sim]))[0]),
                "posterior_hit_rate": round(float(np.mean(anchor_hit(p, s))), 3),
            })
            c = p["confidence"]
            hr.setdefault(c, {"n": 0, "hit": 0})
            hr[c]["n"] += 1
            hr[c]["hit"] += int(row["hit"])
        else:
            row["hit"] = None
        report.append(row)
    for c in hr.values():
        c["rate"] = round(c["hit"] / c["n"], 4) if c["n"] else None
    hc = [r for r in report if r["confidence"] == "high" and r["hit"] is not None]
    high_rate = sum(r["hit"] for r in hc) / max(len(hc), 1)

    # ---------------- tables
    mt = grid.mtab
    monthly = pd.DataFrame({"date": grid.mdates[mt]})
    for k, v in Mo.items():
        monthly[k] = v[mt, j]
    final_full = {k: W[k][:, j] for k in BASE_VARS}  # weekly: the vintage engine is weekly
    bands = []
    for v in ("gasoil_spread_m2_m3", "jet_vs_diesel_crack_spread", "gasoil_spread_m1_m2",
              "combined_distillate_stock_dev_z", "oecd_eur_middist_stocks_mb",
              "ara_gasoil_stocks_kt", "float_storage_eur_diesel_gasoil_mb"):
        q = np.quantile(Mo[v][mt], [0.1, 0.5, 0.9], axis=1)
        bands.append(pd.DataFrame({"date": grid.mdates[mt], "variable": v, "truth": Mo[v][mt, j],
                                   "p10": q[0], "p50": q[1], "p90": q[2]}))
    bands = pd.concat(bands, ignore_index=True)

    t0 = time.time()
    long_df, wide_df, as_ofs = build_vintages(grid, final_full, dem, settings, log)
    log(f"vintages: {len(long_df)} long rows, {len(wide_df)} wide rows, {time.time()-t0:.1f}s")

    out = settings.out_dir
    paths = {"monthly": out / FILE_MONTHLY, "vintages_long": out / FILE_VINT,
             "vintages_wide": out / FILE_WIDE, "posterior_bands": out / FILE_BANDS}
    write_csv(monthly, paths["monthly"])
    write_csv(long_df, paths["vintages_long"])
    write_csv(wide_df, paths["vintages_wide"])
    write_csv(bands, paths["posterior_bands"])

    ep_truth = episode_stats({k: v[mt][:, [j]] for k, v in Mo.items()}, grid.mdates[mt])
    manifest = {
        "dataset": "SYNTHETIC European middle-distillate quantamentals (NOT market data)",
        "generator": "_md/__data/generate_distillate_quantamentals.py",
        "generator_version": GENERATOR_VERSION,
        "seed": settings.seed,
        "run_date": dt.datetime.now().isoformat(timespec="seconds"),
        "end_date": str(settings.end_date.date()),
        "frequency": "monthly",
        "aggregation_rules": AGGREGATION_RULES,
        "anchor_evaluation": "anchors are conditioned and evaluated on the WEEKLY internal "
        "simulation path (anchors are weekly/daily); the published monthly table is the "
        "documented aggregation of that path",
        "grid": {"internal_frequency": "weekly (Friday)", "start": str(grid.start.date()),
                 "n_weeks_grid": grid.T,
                 "table_start": str(grid.mdates[mt][0].date()),
                 "table_end": str(grid.mdates[mt][-1].date()),
                 "n_months_table": int(mt.sum())},
        "settings": {"draws": int(len(idx)), "fast": settings.fast,
                     "link_backend": settings.link_backend,
                     "pymc_draws": settings.pymc_draws, "pymc_tune": settings.pymc_tune,
                     "pymc_chains": settings.pymc_chains, "prior_draws": settings.prior_draws,
                     "forecast_draws": settings.fc_draws,
                     "vintage_window_months": settings.vintage_window_months},
        "method": (
            "Linear-Gaussian state-space fields (AR(1)/Fourier/event/level components) "
            "conditioned exactly on anchors via Matheron's rule; theory-of-storage and "
            "regrade links estimated in PyMC (NUTS) on anchor-paired periods; per-draw "
            "Student-t (scale-mixture) spread residuals conditioned on spread and curve "
            "anchors; truth = most anchor-consistent posterior draw; point-in-time vintages "
            "with coherent seeded revisions; forward rows from vintage-only models."
        ),
        "truth_draw": {"index": j, "score": round(float(score[j]), 3),
                       "score_median_all_draws": round(float(np.median(score)), 3),
                       "selection": "max confidence-weighted anchor hits (high 1, medium 0.3, "
                                    "low 0.1; note-derived anchors x0.3); ties by 0.01 x "
                                    "weighted clipped z^2",
                       "float_rejection_failures_all_draws": int(V["float_rejection_failures"][0]),
                       "rho_b": round(float(V["rho_b"][j]), 4),
                       "rho_c": round(float(V["rho_c"][j]), 4),
                       "carry": round(float(V["carry"][j]), 3),
                       "ara_coverage_shift_kt": round(float(V["ara_shift"][j]), 1)},
        "ara_coverage_shift_kt_posterior": summarise(V["ara_shift"]),
        "link_fit": link_info,
        "anchor_hit_rates": hr,
        "note_anchors": {
            "description": "sourced values quoted in the anchors' source notes, conditioned "
            "like anchors and reported separately (not in anchor_hit_rates)",
            "n": len(notes), "hit": int(sum(x["hit"] for x in notes)),
            "rate": round(sum(x["hit"] for x in notes) / max(len(notes), 1), 4),
            "items": notes},
        "note_checks": evaluate_note_checks(V, grid, j),
        "high_confidence_non_unsourced_hit_rate": round(high_rate, 4),
        "anchors": report,
        "missed_anchors": [r["id"] for r in report if r["hit"] is False],
        "prior_predictive_check": prior_check,
        "posterior_predictive_check": post_check,
        "truth_episode_stats": {k: (bool(v[0]) if np.asarray(v).dtype == bool else round(float(v[0]), 3))
                                for k, v in ep_truth.items()},
        "assumptions": ASSUMPTIONS,
        "unsourced": [
            {"id": p["id"], "series": p["series"], "value": p["value"],
             "tolerance": p["tolerance"], "treatment": p["mode"], "note": p["source_note"]}
            for p in plans if p["confidence"] == "UNSOURCED"
        ] + [
            {"id": "ASSUMPTION-OECD-SPLIT", "note": "OECD Europe gasoil/diesel vs jet/kero split"},
            {"id": "ASSUMPTION-FLOAT-EUROPE", "note": "Europe distillate floating storage level and "
             "its share of global clean-product floating storage"},
            {"id": "ASSUMPTION-ARA-BREAK", "note": "ARA gasoil coverage break date and size"},
            {"id": "ASSUMPTION-CURVE-SHAPE", "note": "M2-M3 / M1-M2 ratio and geometric decay"},
            {"id": "ASSUMPTION-PUBLICATION", "note": "floating-storage revision behaviour; ICE "
             "expiry rule"},
        ],
        "files": {},
        "runtime_seconds": None,
    }
    for k, pth in paths.items():
        nrows = {"monthly": len(monthly), "vintages_long": len(long_df),
                 "vintages_wide": len(wide_df), "posterior_bands": len(bands)}[k]
        manifest["files"][k] = {"file": pth.name, "rows": nrows, "bytes": pth.stat().st_size,
                                "sha256": sha256(pth)}
    manifest["n_as_of_dates"] = len(as_ofs)
    manifest["runtime_seconds"] = round(time.time() - t_start, 1)
    (out / FILE_MANIFEST).write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    if update_priors_md(out / "PRIORS.md", manifest):
        log("PRIORS.md: 'Generator assumptions' section written")
    log(f"done in {manifest['runtime_seconds']}s; high-confidence hit rate {high_rate:.3f}")
    return manifest


def parse_args(argv=None) -> Settings:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--end-date", default=None,
                    help="last Friday of the dataset (default: last completed Friday before today)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--anchors", default=str(DEFAULT_ANCHORS))
    ap.add_argument("--draws", type=int, default=None, help="posterior draws (default 200; 40 fast)")
    ap.add_argument("--fast", action="store_true", help="small settings for tests")
    ap.add_argument("--link-backend", choices=["auto", "pymc", "smc"], default="auto",
                    help="posterior sampler for the structural link: PyMC NUTS or the "
                    "vectorised NumPy tempered SMC of the same model (auto: smc if --fast)")
    a = ap.parse_args(argv)
    end = (last_completed_friday(dt.date.today()) if a.end_date is None
           else pd.Timestamp(a.end_date))
    if end.dayofweek != 4:
        raise SystemExit(f"--end-date must be a Friday, got {end.date()} ({end.day_name()})")
    if end < pd.Timestamp("2019-01-04"):
        raise SystemExit("--end-date must be on/after 2019-01-04")
    fast = a.fast
    return Settings(
        seed=a.seed,
        end_date=end,
        out_dir=Path(a.out_dir),
        anchors_path=Path(a.anchors),
        draws=a.draws or (150 if fast else 300),
        fast=fast,
        pymc_draws=250 if fast else 1000,
        pymc_tune=250 if fast else 1000,
        pymc_chains=2,
        prior_draws=30 if fast else 150,
        fc_draws=100 if fast else 300,
        link_backend=(("smc" if fast else "pymc") if a.link_backend == "auto" else a.link_backend),
    )


def main(argv=None):
    settings = parse_args(argv)
    run(settings, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
