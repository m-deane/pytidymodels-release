#!/usr/bin/env python3
"""Figures added in the second textbook review for the signals chapters (group g08).

    python textbook/scripts/generate_review2_g08_signals_figures.py

Every plotted quantity comes from py_signals run on seeded synthetic markets
(the same generators the chapters print). Writes:
  ch193_cohort_fair_vs_forward.png   chapter 193
  ch195_scenario_ic_and_hit.png      chapter 195
  ch198_ic_vs_cohort_count.png       chapter 198
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

from py_signals import ForwardCurve, Settlements, VintagedForecast, align  # noqa: E402
from py_signals.tidymodels import convergence_hit_rate, signal_ic  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
C1, C2, C3, C4 = "#59c2ff", "#ffb454", "#aad94c", "#f07178"


def save(fig, name):
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert path.exists(), path
    print("wrote", path.name)


# ---------------------------------------------------------------- chapter 193
def make_market(seed=7, k=3.0):
    """Chapter 193 generator: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs))
    spot = np.empty(len(obs))
    spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p),
                                forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2),
                                 target_period=str(p),
                                 fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p),
                               settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)


def fig193():
    fair, fwd, settle = make_market()
    panel = align(
        VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period",
                                        value_col="fair_value", data_vintage="data_vintage"),
        ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period",
                                    value_col="forward_value"),
        Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))
    d = panel.to_dataframe().query("target_period == '2024-03'").sort_values("observation_date")
    settle_val = float(settle.set_index("settlement_period").loc["2024-03", "settlement_value"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    a.plot(d.observation_date, d.fundamental_value, color=C1, lw=1.8, label="fair value")
    a.plot(d.observation_date, d.forward_value, color=C2, lw=1.8, label="forward")
    a.axhline(settle_val, color=C3, ls="--", lw=1.2, label=f"settlement {settle_val:.1f}")
    a.set_title("Delivery month 2024-03, one cohort")
    a.set_ylabel("price")
    a.legend()
    a.tick_params(axis="x", rotation=30)
    b.fill_between(d.observation_date, 0, d.divergence, where=d.divergence >= 0, color=C1, alpha=0.7, step="mid")
    b.fill_between(d.observation_date, 0, d.divergence, where=d.divergence < 0, color=C4, alpha=0.7, step="mid")
    b.axhline(0, color=ay.AYU_BORDER, lw=1)
    b.set_ylabel("divergence (fair - forward)")
    b.set_title("Divergence at each weekly observation")
    b.tick_params(axis="x", rotation=30)
    save(fig, "ch193_cohort_fair_vs_forward.png")


# ---------------------------------------------------------------- chapters 195 / 198
def make_panel(skill, carry=0.0, fwd_noise=0.3, seed=21, n_months=102):
    """Chapter 195 generator: monthly market with a persistent latent view."""
    rng = np.random.default_rng(seed)
    obs = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    months = [d.to_period("M") for d in obs]
    view = np.zeros(n_months)
    spot = np.empty(n_months)
    spot[0] = 50.0
    for i in range(1, n_months):
        view[i] = 0.8 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.0)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for h in range(0, 7):
            p = str(months[i] + h)
            fwd.append(dict(observation_date=d, target_period=p,
                            forward_value=spot[i] + carry * h + rng.normal(0, fwd_noise)))
            fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=p,
                             fair_value=spot[i] + skill * view[i] + rng.normal(0, 0.4)))
    settle = [dict(settlement_period=str(m), settlement_value=spot[i] + rng.normal(0, 0.2))
              for i, m in enumerate(months)]
    return align(
        VintagedForecast.from_dataframe(pd.DataFrame(fair), observation_date="observation_date",
                                        target_period="target_period", value_col="fair_value",
                                        data_vintage="data_vintage"),
        ForwardCurve.from_dataframe(pd.DataFrame(fwd), observation_date="observation_date",
                                    target_period="target_period", value_col="forward_value"),
        Settlements.from_dataframe(pd.DataFrame(settle), settlement_period="settlement_period",
                                   value_col="settlement_value"))


def fig195():
    scenarios = {
        "informative\nfair values": dict(skill=3.0),
        "no skill,\nclean forwards": dict(skill=0.0, fwd_noise=0.0),
        "no skill,\nnoisy forwards": dict(skill=0.0),
        "no skill,\n0.3 carry": dict(skill=0.0, carry=0.3, fwd_noise=0.0),
    }
    rows = []
    for name, kw in scenarios.items():
        panel = make_panel(**kw)
        ic = signal_ic(panel, horizon=2, inference=True).iloc[0]
        hr = convergence_hit_rate(panel, horizon=2, inference=True).iloc[0]
        rows.append(dict(name=name, ic=ic.value, lo=ic.conf_low, hi=ic.conf_high,
                         hit=hr.value, hlo=hr.conf_low, hhi=hr.conf_high))
    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.errorbar(x, df.ic, yerr=[df.ic - df.lo, df.hi - df.ic], fmt="o", color=C1, capsize=5, ms=7)
    a.axhline(0, color=ay.AYU_BORDER, lw=1)
    a.set_xticks(x, df.name)
    a.set_ylabel("rank IC at M+2")
    a.set_title("signal_ic with block-bootstrap interval")
    b.errorbar(x, df.hit, yerr=[df.hit - df.hlo, df.hhi - df.hit], fmt="s", color=C2, capsize=5, ms=7)
    b.axhline(0.5, color=C4, ls="--", lw=1.2, label="chance")
    b.set_xticks(x, df.name)
    b.set_ylabel("hit rate at M+2")
    b.set_title("convergence_hit_rate with interval")
    b.legend(loc="lower right")
    save(fig, "ch195_scenario_ic_and_hit.png")


def fig198():
    sizes = [6, 8, 12, 24, 48, 102]
    seeds = range(40)
    data = {}
    for n in sizes:
        vals = []
        for s in seeds:
            panel = make_panel(skill=0.0, fwd_noise=0.0, seed=s, n_months=n)
            try:
                r = signal_ic(panel, horizon=2).iloc[0]
                vals.append(float(r.value))
            except Exception:
                pass
        data[n] = vals
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.boxplot([data[n] for n in sizes], positions=range(len(sizes)), widths=0.5,
               boxprops=dict(color=C1), medianprops=dict(color=C2), whiskerprops=dict(color=C1),
               capprops=dict(color=C1), flierprops=dict(markeredgecolor=C4, markersize=3))
    ax.axhline(0, color=ay.AYU_BORDER, lw=1)
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlabel("months of data in the panel")
    ax.set_ylabel("rank IC at M+2")
    ax.set_title("Null market: the IC of a signal with no skill, 40 seeds per size")
    save(fig, "ch198_ic_vs_cohort_count.png")
    print({n: (len(v), round(float(np.std(v)), 3)) for n, v in data.items()})


if __name__ == "__main__":
    fig193()
    fig195()
    fig198()
