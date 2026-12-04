#!/usr/bin/env python3
"""Regenerate the figures for Chapter 88 (gas pipeline location spreads).

    python textbook/scripts/generate_ch88_pipeline_spreads_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Runs the chapter's code end to end (seeded:
default_rng(88), optimizer seed 1) on the SYNTHETIC two-route pipeline scenario and draws
five figures from the resulting objects. Expect roughly ten minutes: three of the
optimisations are differential-evolution searches over 14 levers.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# The chapter's code, in chapter order.
# ---------------------------------------------------------------------------
# --- chapter block 1
import numpy as np, pandas as pd
from scipy.optimize import minimize
from py_parsnip import linear_reg, quantile_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_path, optimize_shared

rng = np.random.default_rng(88)
n = 600
dates = pd.date_range("2025-01-01", periods=n, freq="D")
season = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 15) / 365.25)
hdd_a = np.clip(14 + 12 * season + rng.normal(0, 3, n), 0, None)   # market A heating degree days
hdd_b = np.clip(12 + 11 * season + rng.normal(0, 3, n), 0, None)   # market B heating degree days
flow_a = rng.uniform(10, 130, n)                                    # kMMBtu/d nominated on route A
flow_b = rng.uniform(10, 100, n)                                    # kMMBtu/d nominated on route B
NOISE = 0.12                                                        # $/MMBtu, day-to-day spread noise
spread_a = 0.55 + 0.030 * hdd_a - 0.0040 * flow_a + rng.normal(0, NOISE, n)   # $/MMBtu, market A minus supply hub
spread_b = 0.42 + 0.035 * hdd_b - 0.0055 * flow_b + rng.normal(0, NOISE, n)
TARIFF_A, TARIFF_B = 0.12, 0.10                                     # $/MMBtu usage charge plus fuel
hist = pd.DataFrame({"date": dates, "hdd_a": hdd_a, "hdd_b": hdd_b, "flow_a": flow_a,
                     "flow_b": flow_b, "spread_a": spread_a, "spread_b": spread_b})
hist["capture"] = flow_a * (spread_a - TARIFF_A) + flow_b * (spread_b - TARIFF_B)   # $k/d

print(hist.shape)
print(hist[["hdd_a", "hdd_b", "flow_a", "flow_b", "spread_a", "spread_b", "capture"]]
      .describe().loc[["min", "mean", "max"]].round(2))

# --- chapter block 2
spread_a_fit = workflow().add_formula("spread_a ~ flow_a + hdd_a").add_model(linear_reg()).fit(hist)
spread_b_fit = workflow().add_formula("spread_b ~ flow_b + hdd_b").add_model(linear_reg()).fit(hist)
for name, sfit in [("A", spread_a_fit), ("B", spread_b_fit)]:
    coefs = sfit.extract_outputs()[1].set_index("variable")
    print(name, coefs.loc[:, ["coefficient", "std_error", "p_value"]].round(4).to_string())

widest = optimize_inputs(spread_a_fit, {"flow_a": 65.0, "hdd_a": 21.0}, {"flow_a": (10, 130)},
                         expected_signs={"flow_a": -1})
print(widest.method, widest.best_inputs, round(widest.predicted, 3), round(widest.baseline_predicted, 3))
print(widest.sign_check.round(2).to_string())

# --- chapter block 3
formula = ("capture ~ flow_a + I(flow_a**2) + flow_b + I(flow_b**2)"
           " + I(flow_a*hdd_a) + I(flow_b*hdd_b)")
capture_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(hist)
print(capture_fit.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_string())

H = 7
t = np.arange(H)
cold_snap = 8 + 16 * np.exp(-0.5 * ((t - 3) / 1.6) ** 2)
template = pd.DataFrame({
    "date": pd.date_range("2026-09-01", periods=H),
    "hdd_a": cold_snap + rng.normal(0, 0.8, H),          # weather forecast, market A
    "hdd_b": 0.9 * cold_snap + rng.normal(0, 0.8, H),    # weather forecast, market B
    "flow_a": 65.0, "flow_b": 50.0})                     # the flat nominations we start from
print(template.round(1).to_string(index=False))

def weekly_value(fa, fb, model=None):
    """Predicted value of a plan: the model's .pred summed over the horizon."""
    plan = template.assign(flow_a=np.asarray(fa, float), flow_b=np.asarray(fb, float))
    return float((model or capture_fit).predict(plan)[".pred"].sum())

FIRM_A, FIRM_B, RECEIPT = 130.0, 100.0, 170.0     # kMMBtu/d: firm capacity per route, shared receipt point

def curve(route, hdd, grid):
    """Predicted daily capture as one route's flow moves along `grid`, the other route held."""
    if route == "A":
        day = pd.DataFrame({"flow_a": grid, "flow_b": 50.0, "hdd_a": hdd, "hdd_b": 15.0})
    else:
        day = pd.DataFrame({"flow_a": 65.0, "flow_b": grid, "hdd_a": 15.0, "hdd_b": hdd})
    return capture_fit.predict(day)[".pred"].to_numpy()

rows = []
for route, firm in (("A", FIRM_A), ("B", FIRM_B)):
    grid = np.arange(10.0, firm + 0.5, 1.0)
    for hdd in (10.0, 16.0, 22.0):
        value = curve(route, hdd, grid)
        k = int(np.argmax(value))
        rows.append({"route": route, "hdd": hdd, "peak_flow": grid[k],
                     "gain_over_10": value[k] - value[0], "loss_at_firm": value[k] - value[-1]})
print(pd.DataFrame(rows).round(1).to_string(index=False))

# --- chapter block 4
levers = {"flow_a": (10, FIRM_A), "flow_b": (10, FIRM_B)}
shared_cap = [{"coef": {"flow_a": 1.0, "flow_b": 1.0}, "ub": RECEIPT}]
BUDGET = dict(seed=1, n_starts=15, max_evals=14 * 15 * 57)

pro_rata = (FIRM_A * RECEIPT / (FIRM_A + FIRM_B), FIRM_B * RECEIPT / (FIRM_A + FIRM_B))
print("flat 65/50      ", round(weekly_value(65.0, 50.0), 1))
print("full capacity   ", [round(v, 1) for v in pro_rata], round(weekly_value(pro_rata[0], pro_rata[1]), 1))

point = optimize_path(capture_fit, template, levers, constraints=shared_cap,
                      expected_signs={"flow_a": 1, "flow_b": 1}, **BUDGET)
plan = point.best_path[["date", "hdd_a", "hdd_b", "flow_a", "flow_b"]].copy()
plan["total"] = plan["flow_a"] + plan["flow_b"]
print(plan.round(1).to_string(index=False))
print(point.method, "converged:", point.converged, "evals:", point.n_evals)
print("predicted", round(point.predicted, 1), "baseline", round(point.baseline_predicted, 1),
      "improvement", round(point.improvement, 1))
print(point.sign_check.round(1).to_string(index=False))

# --- chapter block 5
def reference_plan(model, ramp_a=None, ramp_b=None):
    """SLSQP on the same fitted model, as an independent check on the heuristic search."""
    def frame(x):
        return template.assign(flow_a=x[:H], flow_b=x[H:])
    cons = [{"type": "ineq", "fun": lambda x: RECEIPT - x[:H] - x[H:]}]
    for limit, lo in ((ramp_a, 0), (ramp_b, H)):
        if limit is not None:
            for i in range(1, H):
                cons.append({"type": "ineq", "fun": lambda x, i=i, lo=lo: limit - (x[lo + i] - x[lo + i - 1])})
                cons.append({"type": "ineq", "fun": lambda x, i=i, lo=lo: limit + (x[lo + i] - x[lo + i - 1])})
    out = minimize(lambda x: -model.predict(frame(x))[".pred"].sum(), np.r_[np.full(H, 65.0), np.full(H, 50.0)],
                   method="SLSQP", bounds=[(10, FIRM_A)] * H + [(10, FIRM_B)] * H, constraints=cons)
    return out.x[:H], out.x[H:], -out.fun

ref_a, ref_b, ref_value = reference_plan(capture_fit)
print("SLSQP reference   ", round(ref_value, 1))
print("optimize_path     ", round(point.predicted, 1), f"({100 * point.predicted / ref_value:.2f}% of reference)")
print("reference flow_a  ", ref_a.round(1))
print("path flow_a       ", point.best_path["flow_a"].to_numpy().round(1))
print("reference flow_b  ", ref_b.round(1))
print("path flow_b       ", point.best_path["flow_b"].to_numpy().round(1))

# --- chapter block 6
RAMP_A, RAMP_B = 8.0, 5.0       # kMMBtu/d the nomination may change between consecutive gas days
ramp_rules = [{"type": "ramp", "column": "flow_a", "max_delta": RAMP_A},
              {"type": "ramp", "column": "flow_b", "max_delta": RAMP_B}]
ramped = optimize_path(capture_fit, template, levers, constraints=shared_cap + ramp_rules, **BUDGET)
print(ramped.best_path[["date", "flow_a", "flow_b"]].round(1).to_string(index=False))
print("largest day-to-day change:", ramped.best_path[["flow_a", "flow_b"]].diff().abs().max().round(2).to_dict())
print("unramped plan, largest change:", point.best_path[["flow_a", "flow_b"]].diff().abs().max().round(2).to_dict())
print("predicted", round(ramped.predicted, 1), "unramped", round(point.predicted, 1))
ref_ra, ref_rb, ref_rvalue = reference_plan(capture_fit, RAMP_A, RAMP_B)
print("SLSQP reference, no ramp", round(ref_value, 1), "with ramp", round(ref_rvalue, 1))

# --- chapter block 7
try:
    optimize_path(capture_fit, template, levers, objective="quantile", quantile=0.1,
                  constraints=shared_cap, max_evals=200)
except ValueError as err:
    print(str(err).split("ValueError: ")[-1])

tail = optimize_path(capture_fit, template, levers, objective="cvar", alpha=0.3,
                     constraints=shared_cap, seed=1, n_starts=4, max_evals=14 * 4 * 10)
print(tail.best_path[["flow_a", "flow_b"]].agg(["min", "max"]).round(1).to_string())
print("cvar predicted", round(tail.predicted, 1), "baseline", round(tail.baseline_predicted, 1),
      "improvement", round(tail.improvement, 1))
print("mean-model value of that plan", round(weekly_value(tail.best_path["flow_a"], tail.best_path["flow_b"]), 1))

# --- chapter block 8
q10_fit = (workflow().add_formula(formula).add_model(quantile_reg(quantile=0.1)).fit(hist))
cautious = optimize_path(q10_fit, template, levers, constraints=shared_cap, **BUDGET)

def replay(fa, fb, draws=20000, seed=5):
    """Replay the synthetic process: realised weekly capture for a plan, with spread noise."""
    gen = np.random.default_rng(seed)
    fa, fb = np.asarray(fa, float), np.asarray(fb, float)
    mean = (fa * (0.55 + 0.030 * template.hdd_a - 0.0040 * fa - TARIFF_A)
            + fb * (0.42 + 0.035 * template.hdd_b - 0.0055 * fb - TARIFF_B)).sum()
    noise = (gen.normal(0, NOISE, (draws, H)) * fa).sum(1) + (gen.normal(0, NOISE, (draws, H)) * fb).sum(1)
    return mean + noise

rows = []
for label, res in [("point plan", point), ("risk-aware plan", cautious)]:
    fa, fb = res.best_path["flow_a"], res.best_path["flow_b"]
    sim = replay(fa, fb)
    rows.append({"plan": label, "flow_a_total": fa.sum(), "flow_b_total": fb.sum(),
                 "mean_model": weekly_value(fa, fb), "q10_model": weekly_value(fa, fb, q10_fit),
                 "replay_mean": sim.mean(), "replay_p10": np.percentile(sim, 10)})
print(pd.DataFrame(rows).set_index("plan").round(1).T.to_string())

# --- chapter block 9
long = pd.concat([
    pd.DataFrame({"date": hist.date, "route": "A", "flow": hist.flow_a, "hdd": hist.hdd_a,
                  "capture": hist.flow_a * (hist.spread_a - TARIFF_A)}),
    pd.DataFrame({"date": hist.date, "route": "B", "flow": hist.flow_b, "hdd": hist.hdd_b,
                  "capture": hist.flow_b * (hist.spread_b - TARIFF_B)})], ignore_index=True)
route_fit = (workflow().add_formula("capture ~ flow + I(flow**2) + I(flow*hdd)")
             .add_model(linear_reg()).fit_nested(long, group_col="route"))
print(sorted(route_fit.group_fits))

cold_day = {"flow": 65.0, "hdd": 21.0}      # one baseline row: both routes see this weather
split = optimize_shared(route_fit, cold_day, {"flow": (10, 130)},
                        shared_constraints=[{"coef": {"flow": 1.0}, "ub": RECEIPT}], seed=1)
print(split.by_group[["group", "variable", "value", "predicted", "baseline_predicted"]].round(1).to_string(index=False))
print(split.method, "converged:", split.converged, "sum of flows:", round(split.by_group["value"].sum(), 1))


# ---------------------------------------------------------------------------
# Figures (matplotlib, Agg, dpi=150). Everything below reads the objects built above.
# ---------------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme


OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
OUT.mkdir(parents=True, exist_ok=True)
C_A, C_B, C_GREY, C_RED = "#1f6f8b", "#e08a1e", "#7a7a7a", "#c0392b"
DAYS = template["date"].dt.strftime("%d %b")


def _finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


# Figure 1: the spread forecast per route at three nomination levels
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
levels = [("10 kMMBtu/d", 10.0, 10.0, "#9bbfcf"), ("nominated 65 / 50", 65.0, 50.0, C_A),
          ("full firm capacity", FIRM_A, FIRM_B, "#0b3c4d")]
for ax, route, sfit, hcol, fcol, tariff in [
        (axes[0], "A", spread_a_fit, "hdd_a", "flow_a", TARIFF_A),
        (axes[1], "B", spread_b_fit, "hdd_b", "flow_b", TARIFF_B)]:
    for label, fa, fb, color in levels:
        flow = fa if route == "A" else fb
        pred = sfit.predict(pd.DataFrame({fcol: flow, hcol: template[hcol].to_numpy()}))[".pred"]
        ax.plot(DAYS, pred, marker="o", color=color, label=f"{label} (flow {flow:g})")
    ax.axhline(tariff, color=C_RED, ls="--", lw=1.2, label=f"tariff + fuel {tariff:.2f}")
    ax.set_title(f"Route {route}: predicted spread by nomination level")
    ax.set_ylim(0, 1.75)
    ax.set_xlabel("gas day")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("spread, market hub minus supply hub ($/MMBtu)")
_finish(fig, "ch88_spread_forecast.png")

# Figure 2: the concave capture curve
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, route, firm, color in [(axes[0], "A", FIRM_A, C_A), (axes[1], "B", FIRM_B, C_B)]:
    grid = np.arange(10.0, firm + 0.5, 1.0)
    for hdd, alpha in ((10.0, 0.45), (16.0, 0.75), (22.0, 1.0)):
        value = curve(route, hdd, grid)
        k = int(np.argmax(value))
        ax.plot(grid, value, color=color, alpha=alpha, lw=2, label=f"{hdd:g} HDD")
        ax.plot(grid[k], value[k], marker="o", color="black", ms=5)
    ax.axvline(firm, color=C_RED, ls="--", lw=1.2, label=f"firm capacity {firm:g}")
    ax.set_title(f"Route {route}: capture rises, peaks, then falls")
    ax.set_ylim(ax.get_ylim()[0] - 0.22 * (ax.get_ylim()[1] - ax.get_ylim()[0]), ax.get_ylim()[1] + 2)
    ax.set_xlabel("nominated flow (kMMBtu/d)")
    ax.set_ylabel("predicted daily capture ($k/d)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
_finish(fig, "ch88_capture_curve.png")

# Figure 3: the optimised flow path, stacked against capacity
fig, ax = plt.subplots(figsize=(9, 4.5))
bp = point.best_path
ax.bar(DAYS, bp["flow_a"], color=C_A, label="route A")
ax.bar(DAYS, bp["flow_b"], bottom=bp["flow_a"], color=C_B, label="route B")
ax.axhline(RECEIPT, color=C_RED, ls="--", lw=1.5, label=f"shared receipt point {RECEIPT:g}")
ax.axhline(FIRM_A + FIRM_B, color=C_GREY, ls=":", lw=1.5, label=f"sum of firm capacities {FIRM_A + FIRM_B:g}")
ax.plot(DAYS, template["flow_a"] + template["flow_b"], color="black", marker="s", ms=4, lw=1,
        label="flat nominations (65 + 50)")
ax.set_ylim(0, 300)
ax.set_title("Optimised nominations: the receipt point binds on the cold days")
ax.set_xlabel("gas day")
ax.set_ylabel("total nominated flow (kMMBtu/d)")
ax.legend(fontsize=8, ncol=2, loc="upper left")
ax.grid(alpha=0.3, axis="y")
_finish(fig, "ch88_flow_path.png")

# Figure 4: the ramp limit shaping each route
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col, color, ramp in [(axes[0], "flow_a", C_A, RAMP_A), (axes[1], "flow_b", C_B, RAMP_B)]:
    ax.plot(DAYS, point.best_path[col], marker="o", color=color, alpha=0.45, label="no ramp limit")
    ax.plot(DAYS, ramped.best_path[col], marker="o", color=color, lw=2.2, label=f"ramp <= {ramp:g} per day")
    ax.axhline(template[col].iloc[0], color=C_GREY, ls=":", label="flat nomination")
    ax.set_title(f"Route {col[-1].upper()}: nominations with and without a ramp limit")
    ax.set_xlabel("gas day")
    ax.set_ylabel("nominated flow (kMMBtu/d)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
_finish(fig, "ch88_ramp_limit.png")

# Figure 5: point plan against risk-aware plan
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for res, ls, tag in [(point, "-", "point"), (cautious, "--", "risk-aware")]:
    ax.plot(DAYS, res.best_path["flow_a"], ls=ls, marker="o", color=C_A, label=f"route A, {tag}")
    ax.plot(DAYS, res.best_path["flow_b"], ls=ls, marker="s", color=C_B, label=f"route B, {tag}")
ax.set_title("Nominations: point plan against risk-aware plan")
ax.set_ylim(40, 135)
ax.set_xlabel("gas day")
ax.set_ylabel("nominated flow (kMMBtu/d)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=2, loc="upper center")
ax = axes[1]
for res, color, tag in [(point, C_A, "point plan"), (cautious, C_B, "risk-aware plan")]:
    sim = replay(res.best_path["flow_a"], res.best_path["flow_b"])
    ax.hist(sim, bins=60, alpha=0.5, color=color, label=tag, density=True)
    ax.axvline(np.percentile(sim, 10), color=color, lw=2, ls="--")
ax.set_title("Replayed weekly capture (dashed = 10th percentile)")
ax.set_xlabel("realised weekly capture ($k)")
ax.set_ylabel("density")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
_finish(fig, "ch88_point_vs_risk.png")
