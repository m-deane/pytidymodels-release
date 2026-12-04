#!/usr/bin/env python3
"""Regenerate the Chapter 89 figures (gas storage injection and withdrawal).

    python textbook/scripts/generate_ch89_gas_storage_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is computed from the
chapter's own seeded SYNTHETIC price history: a linear_reg price model gives the
forward curve, linear_reg margin / carry models are fitted with py_workflows, and
py_optimize.optimize_path searches the 2026 storage plan. The setup below is the
same code as the chapter's python blocks.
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
C_STOCK, C_FLOW, C_NAIVE, C_LIMIT, C_PRICE = "#2a7f62", "#c0582b", "#7a7a7a", "#3b5b92", "#8a6d1d"
DPI = 150
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
S, CAP, MINI, RATE, H = 25.0, 55.0, 10.0, 15.0, 12


def calendar(d, t0):
    m = d.month.to_numpy()
    return pd.DataFrame({"date": d, "s1": np.sin(2 * np.pi * m / 12), "c1": np.cos(2 * np.pi * m / 12),
                         "s2": np.sin(4 * np.pi * m / 12), "c2": np.cos(4 * np.pi * m / 12),
                         "t": np.arange(t0, t0 + len(d))})


def build():
    rng = np.random.default_rng(89)
    n = 120
    dates = pd.date_range("2016-01-01", periods=n, freq="MS")
    month = dates.month.to_numpy()
    t = np.arange(n)
    seasonal = 3.3 + 0.95 * np.cos(2 * np.pi * (month - 1) / 12) + 0.25 * np.cos(4 * np.pi * (month - 1) / 12)
    price = seasonal + 0.004 * t + rng.normal(0, 0.22, n)
    hist = calendar(dates, 0).assign(price=price)
    price_fit = workflow().add_formula("price ~ s1 + c1 + s2 + c2 + t").add_model(linear_reg()).fit(hist)
    fdates = pd.date_range("2026-01-01", periods=H, freq="MS")
    fut = calendar(fdates, n)
    fut["price"] = price_fit.predict(fut)[".pred"].to_numpy()

    inj_hist = rng.uniform(-18, 14, n)
    margin = -inj_hist * price + rng.normal(0, 1.0, n)
    flow = hist.assign(injection=inj_hist, margin=margin)
    flow_fit = workflow().add_formula("margin ~ injection + price + injection:price").add_model(
        linear_reg()).fit(flow)

    plan_a = fut.assign(injection=0.0)
    ramp_a = {"type": "ramp", "column": "injection", "max_delta": 10.0}
    end_a = {"type": "cumulative", "column": "injection", "lb": 0.0, "ub": 0.0}
    res_a = optimize_path(flow_fit, plan_a, {"injection": (-RATE, RATE)}, constraints=[ramp_a, end_a], seed=1)
    x_a = res_a.best_path["injection"].to_numpy()

    mean_price = fut["price"].to_numpy()
    carry_hist = np.r_[price[1:], price[-1]] - price
    inv_hist = rng.uniform(10, 55, n)
    carry = inv_hist * carry_hist + rng.normal(0, 0.5, n)
    carry_df = pd.DataFrame({"carry": carry, "inventory": inv_hist, "spread": carry_hist})
    carry_fit = workflow().add_formula("carry ~ inventory + spread + inventory:spread").add_model(
        linear_reg()).fit(carry_df)

    def stock_frame(cap=CAP, floor=MINI, start=S, end=S, rate=RATE):
        f = fut[["date"]].copy()
        f["spread"] = np.r_[mean_price[1:] - mean_price[:-1], -mean_price[-1]]
        f["inv_lo"], f["inv_hi"] = floor, cap
        f.loc[0, "inv_lo"], f.loc[0, "inv_hi"] = max(floor, start - rate), min(cap, start + rate)
        f.loc[H - 1, ["inv_lo", "inv_hi"]] = end
        f["inventory"] = np.clip(start, f["inv_lo"], f["inv_hi"])
        return f

    above = {"coef": {"inventory": 1.0, "inv_hi": -1.0}, "ub": 0.0}
    below = {"coef": {"inventory": 1.0, "inv_lo": -1.0}, "lb": 0.0}
    zero = flow_fit.predict(plan_a)[".pred"].sum()

    def margin_of(x):
        return float(flow_fit.predict(plan_a.assign(injection=x))[".pred"].sum() - zero)

    def solve_stock(frame, cap, rate):
        ramp = {"type": "ramp", "column": "inventory", "max_delta": float(rate)}
        r = optimize_path(carry_fit, frame, {"inventory": (MINI, float(cap))},
                          constraints=[above, below, ramp], seed=1)
        inv = r.best_path["inventory"].to_numpy()
        return np.diff(np.r_[S, inv]), inv

    x_b, inv_b = solve_stock(stock_frame(), CAP, RATE)
    naive_x = np.where(fut["date"].dt.month.between(4, 10), 3.0, -4.2)
    caps = [30, 40, 55, 70, 85, 100, 130]
    cap_rows = []
    for cap in caps:
        x, inv = solve_stock(stock_frame(cap=cap), cap, RATE)
        cap_rows.append((cap, margin_of(x), float(inv.max())))
    return {"hist": hist, "fut": fut, "x_a": x_a, "x_b": x_b, "inv_b": inv_b, "naive_x": naive_x,
            "cap_rows": cap_rows, "margin_of": margin_of}


def _style(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_forward_curve(out, d):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    h = d["hist"]
    for yr, g in h.groupby(h["date"].dt.year):
        ax.plot(g["date"].dt.month, g["price"], color=C_NAIVE, alpha=0.30, lw=1.0,
                label="2016-2025 history (one line per year)" if yr == 2016 else None)
    ax.plot(range(1, 13), d["fut"]["price"], color=C_PRICE, lw=2.8, marker="o", label="2026 forward curve (fitted)")
    ax.annotate("buy here: cheap summer gas", (7, d["fut"]["price"].iloc[6]), (4.2, 2.55),
                arrowprops={"arrowstyle": "->", "color": C_STOCK}, color=C_STOCK)
    ax.annotate("sell here: dear winter gas", (1, d["fut"]["price"].iloc[0]), (2.3, 5.55),
                arrowprops={"arrowstyle": "->", "color": C_FLOW}, color=C_FLOW)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_xlabel("Delivery month")
    ax.set_ylabel("Gas price ($/MMBtu)")
    ax.set_title("Synthetic gas prices: the 2026 forward curve against ten years of history")
    ax.set_ylim(2.3, 5.9)
    ax.legend(loc="upper right", frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "ch89_forward_curve.png", dpi=DPI)
    plt.close(fig)


def fig_injection(out, d):
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    w, xs = 0.27, np.arange(12)
    ax.bar(xs - w, d["naive_x"], w, color=C_NAIVE, label="naive plan (3 in, 4.2 out)")
    ax.bar(xs, d["x_b"], w, color=C_STOCK, label="stock lever: bounds honoured")
    ax.bar(xs + w, d["x_a"], w, color=C_FLOW, label="flow lever: bounds not enforceable")
    ax.axhline(RATE, color=C_LIMIT, ls="--", lw=1.2, label="rate limit, 15 TBtu a month")
    ax.axhline(-RATE, color=C_LIMIT, ls="--", lw=1.2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs, MONTHS)
    ax.set_xlabel("Month of 2026")
    ax.set_ylabel("Net injection (TBtu; negative = withdrawal)")
    ax.set_title("Net injection by month: naive plan against two optimised plans")
    ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.36))
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "ch89_injection_path.png", dpi=DPI)
    plt.close(fig)


def fig_inventory(out, d):
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    xs = np.arange(1, 13)
    inv = {"naive": S + np.cumsum(d["naive_x"]), "b": d["inv_b"], "a": S + np.cumsum(d["x_a"])}
    ax.axhspan(-14, MINI, color=C_LIMIT, alpha=0.10)
    ax.axhspan(CAP, 64, color=C_LIMIT, alpha=0.10)
    ax.axhline(CAP, color=C_LIMIT, ls="--", lw=1.5, label="working-gas capacity, 55 TBtu")
    ax.axhline(MINI, color=C_LIMIT, ls="-.", lw=1.5, label="minimum stock, 10 TBtu")
    ax.plot(xs, inv["naive"], color=C_NAIVE, lw=2, marker="o", ms=4, label="naive plan")
    ax.plot(xs, inv["a"], color=C_FLOW, lw=2.4, marker="s", ms=4, label="flow lever (breaks both bounds)")
    ax.plot(xs, inv["b"], color=C_STOCK, lw=2.8, marker="o", ms=4, zorder=5,
            label="stock lever (rides both bounds)")
    ax.annotate("goes to -10: gas that is not there", (3, inv["a"][2]), (4.6, -8),
                arrowprops={"arrowstyle": "->", "color": C_FLOW}, color=C_FLOW)
    ax.set_xticks(xs, MONTHS)
    ax.set_xlabel("Month-end of 2026")
    ax.set_ylabel("Gas in store (TBtu)")
    ax.set_title("Inventory path: only the stock lever stays inside the shaded bounds")
    ax.set_ylim(-14, 64)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.17))
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "ch89_inventory_bounds.png", dpi=DPI)
    plt.close(fig)


def fig_capacity(out, d):
    caps, margins, peaks = zip(*d["cap_rows"])
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.plot(caps, margins, color=C_STOCK, lw=2.6, marker="o")
    for c, m, p in d["cap_rows"]:
        ax.annotate(f"peak {p:.0f}", (c, m), textcoords="offset points", xytext=(8, -15),
                    ha="left", fontsize=8.5, color=C_LIMIT)
    ax.axvline(CAP, color=C_LIMIT, ls="--", lw=1.2)
    ax.text(CAP + 1.5, min(margins) + 2, "chapter case: 55", color=C_LIMIT, fontsize=9)
    ax.set_xlabel("Working-gas capacity (TBtu)")
    ax.set_ylabel("Cash margin from the 2026 plan ($M)")
    ax.set_title("Margin against working-gas capacity: it flattens at 70 TBtu")
    ax.set_ylim(min(margins) - 8, max(margins) + 8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "ch89_capacity_margin.png", dpi=DPI)
    plt.close(fig)


def main(argv):
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    d = build()
    for fn in (fig_forward_curve, fig_injection, fig_inventory, fig_capacity):
        fn(out, d)
    print("wrote 4 figures to", out)


if __name__ == "__main__":
    main(sys.argv)
