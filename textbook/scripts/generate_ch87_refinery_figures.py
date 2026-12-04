#!/usr/bin/env python3
"""Regenerate the Chapter 87 figures (optimising a refinery over a horizon).

    python textbook/scripts/generate_ch87_refinery_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is computed from the
chapter's own seeded SYNTHETIC history: a linear_reg margin model is fitted
with py_workflows, then py_optimize.optimize_path searches the 2026 plan. The
setup below is the same code as the chapter's python blocks.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from py_optimize import optimize_path  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
C_PLAN, C_BASE, C_LIMIT, C_OUT = "#2a7f62", "#7a7a7a", "#c0582b", "#3b5b92"
DPI = 150


def build():
    rng = np.random.default_rng(87)
    n = 72
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    month = dates.month.to_numpy()
    s1, c1 = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    crack = 17 + 4 * np.sin(2 * np.pi * (month - 3) / 12) + rng.normal(0, 1.2, n)
    diff = 6 + 1.5 * np.sin(2 * np.pi * (month + 1) / 12) + rng.normal(0, 0.8, n)
    throughput = rng.uniform(130, 240, n)
    light = rng.uniform(0.20, 0.40, n)
    heavy = rng.uniform(0.10, 0.55, n)
    margin = (
        0.03 * throughput * (-13.5 + 0.95 * crack)
        + 6.0 * heavy * (3.0 * diff - 0.9 * crack)
        + 4.0 * light
        + rng.normal(0, 1.5, n)
    )
    history = pd.DataFrame(
        {
            "date": dates, "margin": margin, "crack": crack, "diff": diff, "s1": s1, "c1": c1,
            "throughput": throughput, "heavy_share": heavy, "light_share": light,
        }
    )
    formula = (
        "margin ~ light_share + throughput + heavy_share + crack + diff + s1 + c1"
        " + throughput:crack + heavy_share:crack + heavy_share:diff"
    )
    wf = workflow().add_formula(formula).add_model(linear_reg()).fit(history)

    horizon = 12
    fdates = pd.date_range("2026-01-01", periods=horizon, freq="MS")
    fm = fdates.month.to_numpy()
    future = pd.DataFrame(
        {
            "date": fdates,
            "crack": 17 + 4 * np.sin(2 * np.pi * (fm - 3) / 12),
            "diff": 6 + 1.5 * np.sin(2 * np.pi * (fm + 1) / 12),
            "s1": np.sin(2 * np.pi * fm / 12),
            "c1": np.cos(2 * np.pi * fm / 12),
            "light_share": 0.25,
        }
    )

    def horizon_frame(ramp=60.0, turnaround=3, start=200.0, cap=140.0):
        f = future.copy()
        f["rate_cap"], f["rate_floor"] = 240.0, 130.0
        if turnaround is not None:
            f.loc[turnaround, ["rate_cap", "rate_floor"]] = cap
        f.loc[0, "rate_floor"] = max(f.loc[0, "rate_floor"], start - ramp)
        f["throughput"] = np.clip(start, f["rate_floor"], f["rate_cap"])
        f["heavy_share"] = 0.30
        return f

    dv = {"throughput": (130.0, 240.0), "heavy_share": (0.10, 0.55)}
    slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
    cap = {"coef": {"throughput": 1.0, "rate_cap": -1.0}, "ub": 0.0}
    floor = {"coef": {"throughput": 1.0, "rate_floor": -1.0}, "lb": 0.0}

    def run(ramp=60.0, turnaround=3):
        spec = {"type": "ramp", "column": "throughput", "max_delta": float(ramp)}
        frame = horizon_frame(ramp=ramp, turnaround=turnaround)
        res = optimize_path(wf, frame, dv, seed=1, constraints=[slate, cap, floor, spec])
        return res, frame

    return wf, horizon_frame, run, fdates, coefs_of(wf)


def coefs_of(wf):
    return wf.extract_outputs()[1].set_index("variable")["coefficient"]


def _month_axis(ax, fdates):
    ax.set_xticks(range(len(fdates)))
    ax.set_xticklabels([d.strftime("%b") for d in fdates])
    ax.set_xlabel("2026 planning month")


def fig_throughput(res, frame, fdates, out, ramp=60.0):
    x = np.arange(len(fdates))
    plan = res.best_path["throughput"].to_numpy()
    flat = frame["throughput"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.step(x, frame["rate_cap"], where="mid", color=C_LIMIT, ls="--", lw=1.4,
            label="Unit ceiling (240; 140 in the April turnaround)")
    ax.axhline(130, color=C_LIMIT, ls=":", lw=1.2, label="Minimum stable rate (130)")
    ax.step(x, flat, where="mid", color=C_BASE, lw=2, label="Flat plan (200)")
    ax.plot(x, plan, color=C_PLAN, lw=2.4, marker="o", label="Optimised plan")
    steps = np.abs(np.diff(plan))
    for i in np.where(np.isclose(steps, ramp))[0]:
        ax.plot(x[i : i + 2], plan[i : i + 2], color=C_OUT, lw=5, alpha=0.35, solid_capstyle="round")
    ax.plot([], [], color=C_OUT, lw=5, alpha=0.35, label=f"Month-to-month change at the ramp limit ({ramp:.0f} kb/d)")
    ax.annotate("April turnaround", xy=(3, 140), xytext=(5.0, 152), ha="center", color=C_LIMIT,
                arrowprops={"arrowstyle": "->", "color": C_LIMIT})
    ax.set_ylim(115, 275)
    _month_axis(ax, fdates)
    ax.set_ylabel("Crude throughput (kb/d)")
    ax.set_title("Optimised throughput path against the flat plan")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_heavy(res, frame, coefs, fdates, out):
    x = np.arange(len(fdates))
    heavy = res.best_path["heavy_share"].to_numpy()
    slope = (
        coefs["heavy_share"]
        + coefs["heavy_share:crack"] * frame["crack"].to_numpy()
        + coefs["heavy_share:diff"] * frame["diff"].to_numpy()
    )
    fig, (top, bot) = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1.4]})
    top.step(x, np.full(len(x), 0.30), where="mid", color=C_BASE, lw=2, label="Flat plan (30%)")
    top.step(x, heavy, where="mid", color=C_PLAN, lw=2.6, label="Optimised heavy share")
    top.axhline(0.45, color=C_LIMIT, ls="--", lw=1.4, label="Slate limit: 70% - 25% light = 45%")
    top.axhline(0.10, color=C_LIMIT, ls=":", lw=1.2, label="Lower bound (10%)")
    top.set_ylim(0.05, 0.62)
    top.set_ylabel("Heavy crude, share of intake")
    top.set_title("Heavy-crude share follows its monthly marginal value")
    top.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    colors = [C_PLAN if s > 0 else C_LIMIT for s in slope]
    bot.bar(x, slope, color=colors, width=0.6)
    bot.axhline(0, color="black", lw=0.8)
    bot.set_ylabel("Margin per 100 pts\nof heavy share ($M)")
    _month_axis(bot, fdates)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_margin(wf, res, frame, fdates, out):
    x = np.arange(len(fdates))
    flat = wf.predict(frame)[".pred"].to_numpy()
    plan = wf.predict(res.best_path)[".pred"].to_numpy()
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(x - w / 2, flat, w, color=C_BASE, label=f"Flat plan, total {flat.sum():.1f} $M")
    ax.bar(x + w / 2, plan, w, color=C_PLAN, label=f"Optimised plan, total {plan.sum():.1f} $M")
    ax.annotate("Turnaround", xy=(3, 29), xytext=(3, 44), ha="center", color=C_LIMIT,
                arrowprops={"arrowstyle": "->", "color": C_LIMIT})
    _month_axis(ax, fdates)
    ax.set_ylabel("Predicted monthly margin ($M)")
    ax.set_title(f"Monthly margin: uplift {plan.sum() - flat.sum():.1f} $M over the year")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_ramp(run, out):
    limits = [20, 30, 40, 60, 80, 100, 300]
    uplift = []
    for lim in limits:
        res, _ = run(ramp=lim)
        uplift.append(res.improvement)
    pos = np.arange(len(limits))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.axvspan(-0.5, 2.5, color=C_LIMIT, alpha=0.10)
    ax.text(1, max(uplift) * 0.97, "Flat plan itself breaks\nthe limit (April drop of 60)",
            ha="center", va="top", fontsize=8, color=C_LIMIT)
    ax.plot(pos, uplift, color=C_PLAN, lw=2.4, marker="o")
    for p, u in zip(pos, uplift):
        ax.annotate(f"{u:.1f}", (p, u), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(v) if v < 300 else "no limit" for v in limits])
    ax.set_xlabel("Ramp limit (kb/d per month)")
    ax.set_ylabel("Uplift over the flat plan ($M per year)")
    ax.set_title("What a tighter ramp limit costs")
    ax.set_ylim(40, 105)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return limits, uplift


def fig_outage(run, fdates, out):
    base, _ = run(turnaround=None)
    cost = []
    for k in range(len(fdates)):
        res, _ = run(turnaround=k)
        cost.append(base.predicted - res.predicted)
    x = np.arange(len(fdates))
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    colors = [C_LIMIT if c == max(cost) else C_OUT for c in cost]
    ax.bar(x, cost, color=colors, width=0.62)
    for xi, c in zip(x, cost):
        ax.annotate(f"{c:.1f}", (xi, c), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    _month_axis(ax, fdates)
    ax.set_ylabel("Margin lost to a 140 kb/d turnaround ($M)")
    ax.set_title("The same outage costs far more in a high-crack month")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return cost


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wf, horizon_frame, run, fdates, coefs = build()
    res, frame = run()
    print(f"base case: flat {res.baseline_predicted:.2f}, plan {res.predicted:.2f}, "
          f"uplift {res.improvement:.2f}, method {res.method}")
    fig_throughput(res, frame, fdates, out_dir / "ch87_throughput_path.png")
    fig_heavy(res, frame, coefs, fdates, out_dir / "ch87_heavy_share_path.png")
    fig_margin(wf, res, frame, fdates, out_dir / "ch87_monthly_margin.png")
    limits, uplift = fig_ramp(run, out_dir / "ch87_ramp_uplift.png")
    print("ramp sweep:", dict(zip(limits, np.round(uplift, 2))))
    cost = fig_outage(run, fdates, out_dir / "ch87_outage_cost_by_month.png")
    print("outage cost by month:", np.round(cost, 2).tolist())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
