#!/usr/bin/env python3
"""Figures for the refinery-margins optimisation chapters (199, 200, 201, 203).

    python textbook/scripts/generate_review2_g10_optim_b_figures.py

Every plotted quantity comes from the same fitted workflows the chapters build
(linear_reg on refinery_margins.csv, split by date at month 153), scored with
py-tidymodels. Run from any directory.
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

from py_optimize import optimize_inputs, optimize_path  # noqa: E402
from py_parsnip import linear_reg, rand_forest  # noqa: E402
from py_workflows import workflow  # noqa: E402
from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
C = ay.CYCLE

raw = pd.read_csv(REPO / "react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]].reset_index(drop=True)
test = raw[raw["date"] >= dates[153]].reset_index(drop=True)
OUT = "brent_cracking_nw_europe"
PRED = ["brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
formula = OUT + " ~ " + " + ".join(PRED)
fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
baseline = train[PRED].median().to_dict()
bounds = {c: (float(train[c].min()), float(train[c].max())) for c in PRED}


def save(fig, name):
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.name)


def predict_row(f, row):
    return float(f.predict(pd.DataFrame([row]))[".pred"].iloc[0])


# --- ch199: the one-lever fitted line and where each search ends -------------
lever = {"urals_cracking_nw_europe": bounds["urals_cracking_nw_europe"]}
lo, hi = lever["urals_cracking_nw_europe"]
grid = np.linspace(lo, hi, 60)
curve = [predict_row(fit, {**baseline, "urals_cracking_nw_europe": g}) for g in grid]
best_max = optimize_inputs(fit, baseline, lever, seed=1)
best_min = optimize_inputs(fit, baseline, lever, objective="minimize", seed=1)
best_t6 = optimize_inputs(fit, baseline, lever, objective="target", target=6.0, seed=1)
best_t20 = optimize_inputs(fit, baseline, lever, objective="target", target=20.0, seed=1)

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(grid, curve, color=C[0], lw=2, label="fitted margin, other four inputs at baseline")
ax.axhline(train[OUT].max(), color=C[4], ls=":", lw=1.2)
ax.text(lo + 0.1, train[OUT].max() + 0.25, "largest margin in training data", color=C[4], fontsize=9)
ax.axhline(6.0, color=C[1], ls="--", lw=1)
ax.axhline(20.0, color=C[2], ls="--", lw=1)
pts = [
    (baseline["urals_cracking_nw_europe"], best_max.baseline_predicted, "baseline", C[3]),
    (best_max.best_inputs["urals_cracking_nw_europe"], best_max.predicted,
     "maximise, and the unreachable target 20.0: upper bound", C[5]),
    (best_min.best_inputs["urals_cracking_nw_europe"], best_min.predicted, "minimise: lower bound", C[4]),
    (best_t6.best_inputs["urals_cracking_nw_europe"], best_t6.predicted, "target 6.0: interior point", C[1]),
]
for x, y, lab, col in pts:
    ax.scatter([x], [y], s=70, color=col, zorder=5, edgecolor=ay.AYU_BG)
    right = x > hi - 1
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(-8 if right else 8, 10 if right else -14),
                fontsize=9, color=col, ha="right" if right else "left")
ax.text(hi, 20.3, "target 20.0 (search returns the best point it saw, converged False)",
        color=C[2], fontsize=9, ha="right")
ax.text(hi, 6.25, "target 6.0", color=C[1], fontsize=9, ha="right")
ax.set_xlabel("urals_cracking_nw_europe (decision variable, observed range)")
ax.set_ylabel("predicted brent_cracking_nw_europe")
ax.set_title("One lever on a linear fit: every objective lands on a bound or on the target")
save(fig, "ch199_one_lever_surface.png")

# --- ch200: support check and the sign flip ---------------------------------
cols = ["brent", "dubai", "wti"]
Z = train[cols].to_numpy()
mu = Z.mean(axis=0)
inv_cov = np.linalg.inv(np.cov(Z, rowvar=False))


def mahal(points):
    d = np.atleast_2d(points) - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv_cov, d))


corner = three = optimize_inputs(fit, baseline, {c: bounds[c] for c in cols}, seed=1).best_inputs
d_train = mahal(Z)
d_corner = float(mahal(np.array([corner[c] for c in cols]))[0])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axs[0]
ax.scatter(train["brent"], train["dubai"], s=6, alpha=0.35, color=C[3], label="training rows")
ax.scatter([corner["brent"]], [corner["dubai"]], s=110, marker="*", color=C[4], zorder=5,
           label="three-price search corner")
ax.set_xlabel("brent")
ax.set_ylabel("dubai")
ax.set_title("The data lie on a line; the corner is far off it")
ax.legend(loc="lower right", fontsize=9)
ax = axs[1]
ax.hist(d_train, bins=40, color=C[1], alpha=0.85, label="training rows")
ax.axvline(d_corner, color=C[4], lw=2, label=f"search corner ({d_corner:.0f})")
ax.set_xscale("symlog", linthresh=5)
ax.set_xlabel("Mahalanobis distance from the training mean (brent, dubai, wti)")
ax.set_ylabel("rows")
ax.set_title(f"Largest training distance {d_train.max():.1f}")
ax.legend(fontsize=9)
save(fig, "ch200_support_check.png")

tail = " + es_sider_cracking_med + urals_cracking_nw_europe"
variants = {
    "all three crude\nprices": formula,
    "Brent only": OUT + " ~ brent" + tail,
    "Dubai only": OUT + " ~ dubai" + tail,
    "WTI only": OUT + " ~ wti" + tail,
}
coef = {}
for name, f in variants.items():
    m = workflow().add_formula(f).add_model(linear_reg()).fit(train)
    coef[name] = m.extract_outputs()[1].set_index("variable")["coefficient"]
fig, ax = plt.subplots(figsize=(8, 4.4))
width = 0.2
for i, c in enumerate(cols):
    sd = float(train[c].std())
    vals = [coef[n].get(c, np.nan) * sd for n in variants]
    xpos = np.arange(len(variants)) + (i - 1) * width
    ax.bar(xpos, vals, width, color=C[i], label=c)
    for xp, v in zip(xpos, vals):
        if not np.isnan(v):
            ax.text(xp, v + (0.05 if v >= 0 else -0.05), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=ay.AYU_TEXT)
ax.axhline(0, color=ay.AYU_MUTED, lw=0.8)
ax.set_xticks(np.arange(len(variants)))
ax.set_xticklabels(list(variants))
ax.set_ylabel("margin change for a one-sd rise in the price")
ax.set_title("Near-duplicate crude prices take opposing effects only when fitted together")
ax.legend(title="predictor", fontsize=9)
save(fig, "ch200_collinear_coefficients.png")

# --- ch201: where the answer sits against the data, two models ---------------
forest = (workflow().add_formula(formula)
          .add_model(rand_forest(trees=100, min_n=5).set_mode("regression")).fit(train))
corner_row = {**baseline, **corner}
vals = {
    "linear, baseline": predict_row(fit, baseline),
    "linear, corner": predict_row(fit, corner_row),
    "forest, baseline": predict_row(forest, baseline),
    "forest, corner": predict_row(forest, corner_row),
}
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.hist(train[OUT], bins=40, color=C[3], alpha=0.6, label="training outcomes")
ax.hist(test[OUT], bins=25, color=C[5], alpha=0.6, label="held-out outcomes")
cols_ = {"linear, baseline": C[1], "linear, corner": C[4], "forest, baseline": C[2], "forest, corner": C[0]}
ymax = ax.get_ylim()[1]
for i, (k, v) in enumerate(vals.items()):
    ax.axvline(v, color=cols_[k], lw=2, ls="-" if "corner" in k else "--", label=f"{k}: {v:.2f}")
ax.set_xlabel("brent_cracking_nw_europe")
ax.set_ylabel("rows")
ax.set_title("The linear corner lies beyond every observed margin; the forest does not follow it")
ax.legend(loc="upper right", fontsize=9)
save(fig, "ch201_answer_vs_data.png")

# --- ch203: desirability surface and the budgeted path ----------------------
from py_optimize import optimize_desirability  # noqa: E402

tail3 = " ~ dubai + es_sider_cracking_med + urals_cracking_nw_europe"
crack = workflow().add_formula(OUT + tail3).add_model(linear_reg()).fit(train)
hydro = (workflow().add_formula("brent_hydroskimming_nw_europe" + tail3)
         .add_model(linear_reg()).fit(train))
b3 = {"dubai": float(train["dubai"].median()),
      "es_sider_cracking_med": float(train["es_sider_cracking_med"].median()),
      "urals_cracking_nw_europe": float(train["urals_cracking_nw_europe"].median())}
lv = {c: (float(train[c].min()), float(train[c].max()))
      for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}
des = {"crack": {"goal": "maximize", "low": 1.0, "high": 8.0},
       "hydro": {"goal": "minimize", "low": -3.0, "high": 3.0}}
res = optimize_desirability({"crack": crack, "hydro": hydro}, des, b3, lv, seed=1, max_evals=200)

xs = np.linspace(*lv["es_sider_cracking_med"], 60)
ys = np.linspace(*lv["urals_cracking_nw_europe"], 60)
XX, YY = np.meshgrid(xs, ys)
grid_df = pd.DataFrame({"dubai": b3["dubai"], "es_sider_cracking_med": XX.ravel(),
                        "urals_cracking_nw_europe": YY.ravel()})
pc = crack.predict(grid_df)[".pred"].to_numpy()
ph = hydro.predict(grid_df)[".pred"].to_numpy()
dc = np.clip((pc - 1.0) / 7.0, 0, 1)
dh = np.clip((3.0 - ph) / 6.0, 0, 1)
comp = np.sqrt(dc * dh).reshape(XX.shape)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axs[0]
r = np.linspace(-4, 9, 200)
ax.plot(r, np.clip((r - 1.0) / 7.0, 0, 1), color=C[0], lw=2, label="crack: maximise, 1 to 8")
ax.plot(r, np.clip((3.0 - r) / 6.0, 0, 1), color=C[1], lw=2, label="hydro: minimise, -3 to 3")
for k, col in (("crack", C[0]), ("hydro", C[1])):
    ax.scatter([res.responses[k]], [np.clip((res.responses[k] - 1) / 7, 0, 1) if k == "crack"
                                    else np.clip((3 - res.responses[k]) / 6, 0, 1)],
               color=col, s=70, zorder=5, edgecolor=ay.AYU_BG)
ax.set_xlabel("response value")
ax.set_ylabel("desirability")
ax.set_title("Each response is mapped to 0 to 1")
ax.legend(fontsize=9)
ax = axs[1]
cs = ax.contourf(XX, YY, comp, levels=15, cmap=ay.AYU_HEAT)
fig.colorbar(cs, ax=ax, label="composite desirability")
ax.scatter([b3["es_sider_cracking_med"]], [b3["urals_cracking_nw_europe"]], color=C[3], s=70,
           edgecolor=ay.AYU_BG, label="baseline", zorder=5)
ax.scatter([res.best_inputs["es_sider_cracking_med"]], [res.best_inputs["urals_cracking_nw_europe"]],
           color=C[4], marker="*", s=160, edgecolor=ay.AYU_BG, label="optimize_desirability", zorder=5)
ax.set_xlabel("es_sider_cracking_med")
ax.set_ylabel("urals_cracking_nw_europe")
ax.set_ylim(lv["urals_cracking_nw_europe"][0] - 0.3, lv["urals_cracking_nw_europe"][1] + 0.6)
ax.set_title("Composite desirability over the two levers")
ax.legend(fontsize=9, loc="lower left")
save(fig, "ch203_desirability_surface.png")

algeria = test[test["country"] == "Algeria"].reset_index(drop=True)
plever = {"urals_cracking_nw_europe": lv["urals_cracking_nw_europe"]}
plan = optimize_path(crack, algeria, plever, seed=1)
budget = {"type": "cumulative", "column": "urals_cracking_nw_europe", "ub": 234.0}
capped = optimize_path(crack, algeria, plever, constraints=[budget], seed=1)
pt, ct = plan.path_table(), capped.path_table()
x = np.arange(len(pt))
fig, axs = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
axs[0].step(x, pt["urals_cracking_nw_europe"], where="mid", color=C[0], lw=2, label="no budget")
axs[0].step(x, ct["urals_cracking_nw_europe"], where="mid", color=C[1], lw=2,
            label="total capped at 234 (mean 6)")
axs[0].axhline(6.0, color=C[3], ls="--", lw=1, label="even split, 6.0 a month")
axs[0].set_ylabel("lever value")
axs[0].set_title("Algeria, 39 held-out months: the budget is packed into some months, left out of others")
axs[0].set_ylim(0, 17)
axs[0].legend(fontsize=9, ncol=3, loc="upper center")
axs[1].plot(x, np.cumsum(ct["urals_cracking_nw_europe"]), color=C[1], lw=2, label="budgeted plan")
axs[1].plot(x, np.cumsum(np.full(len(x), 6.0)), color=C[3], ls="--", lw=1, label="even split")
axs[1].axhline(234.0, color=C[4], ls=":", lw=1.2)
axs[1].text(0.5, 238, "cumulative cap 234", color=C[4], fontsize=9)
axs[1].set_xlabel("step (month of the held-out frame)")
axs[1].set_ylabel("cumulative lever")
axs[1].legend(fontsize=9, loc="lower right")
save(fig, "ch203_budget_path.png")
