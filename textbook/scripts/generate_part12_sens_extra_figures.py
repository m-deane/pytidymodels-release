#!/usr/bin/env python3
"""Regenerate the chapter 63-65 sensitivity figures that had no generator.

    python textbook/scripts/generate_part12_sens_extra_figures.py [OUT_DIR]

Written 2026-12-03 for the ayu-dark book refresh. Each figure re-runs the code
fences printed in its chapter on the shared gasoil-crack scenario
(``generate_part12_sens_figures.build_scenario``) and redraws the PNG that was
committed without a script, at the same path, title and meaning.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_part12_sens_figures as base  # noqa: E402  (applies ayu_dark)
from generate_part12_sens_figures import (  # noqa: E402
    BLUE, GREY, ORANGE, _save, _style, build_scenario, plt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from py_sensitivity import heatmap_2d  # noqa: E402

LIGHT_BLUE, MID_BLUE = "#9ecbff", "#4a93d9"


def build_ch63(S, out, written):
    gbm, lin, test = S["gbm_fit"], S["lin_fit"], S["test"]
    tt = test.reset_index(drop=True)

    pdp_lin = lin.sensitivity(test, method="pdp", variables=["stocks", "temp"], grid_resolution=6, perturb="baked")
    pdp_gbm = gbm.sensitivity(test, method="pdp", variables=["stocks", "temp"], grid_resolution=6, perturb="baked")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    titles = {"stocks": "Stocks: boosted curve bends at tight stocks",
              "temp": "Temp: boosted curve drops in a step near 6-9 deg C"}
    xl = {"stocks": "stocks (days of cover)", "temp": "air temperature (deg C)"}
    for ax, f in zip(axes, ["stocks", "temp"]):
        for r, col, lab in [(pdp_lin, BLUE, "linear"), (pdp_gbm, ORANGE, "boosted")]:
            c = r.curves[r.curves["feature"] == f]
            ax.plot(c["feature_value"], c["effect"], "o-", color=col, label=lab)
        ax.axhline(0, color=GREY, lw=0.8)
        _style(ax, xl[f], "centred effect on crack ($/bbl)", titles[f])
        ax.legend(fontsize=8)
    _save(fig, out, "ch63_pdp_linear_vs_boosted.png", written)

    ice = gbm.sensitivity(test, method="ice", variables=["stocks"], sample_size=len(test),
                          grid_resolution=10, perturb="baked")
    cold = (tt["temp"] < 5).to_numpy()
    span = ice.curves.groupby("observation_id")["effect"].agg(lambda e: e.max() - e.min())
    span = span.reindex(range(len(tt))).to_numpy()
    lo, hi = ice.curves["feature_value"].min(), ice.curves["feature_value"].max()
    true_span = (0.20 * (hi - lo) + 0.08 * max(34 - lo, 0) * np.clip(12 - tt["temp"], 0, None)).to_numpy()
    r = np.corrcoef(span, true_span)[0, 1]
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.scatter(true_span[~cold], span[~cold], color=ORANGE, s=22, label=f"warmer than 5 deg C ({(~cold).sum()} weeks)")
    ax.scatter(true_span[cold], span[cold], color=BLUE, s=22, label=f"colder than 5 deg C ({cold.sum()} weeks)")
    m = max(true_span.max(), span.max()) * 1.05
    ax.plot([0, m], [0, m], ls="--", color=GREY, lw=1, label="model = generator")
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    _style(ax, "generator's swing across the stocks grid ($/bbl)", "boosted fit's swing ($/bbl)",
           f"Model swings track the truth (r = {r:.3f}), a bit low")
    ax.legend(fontsize=8)
    _save(fig, out, "ch63_ice_span_vs_truth.png", written)

    pfi = gbm.sensitivity(test, method="pfi", target="crack", n_repeats=5)
    ale = gbm.sensitivity(test, method="ale", variables=["demand", "stocks"], n_bins=6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    s = pfi.scores.sort_values("importance")
    axes[0].barh(s["feature"], s["importance"], color=base.GREEN)
    _style(axes[0], "importance (rise in error when shuffled)", "", "pfi: plot_sensitivity picks the importance bar")
    c = ale.curves[ale.curves["feature"] == "demand"]
    axes[1].plot(c["feature_value"], c["effect"], "o-", color=base.GREEN)
    axes[1].axhline(0, color=GREY, lw=0.8)
    _style(axes[1], "demand (kb/d)", "centred effect ($/bbl)", "ale: plot_sensitivity picks the curve line")
    _save(fig, out, "ch63_plot_sensitivity_dispatch.png", written)

    pdp2 = gbm.sensitivity(test, method="pdp_2d", pairs=[("stocks", "temp")], grid_resolution=8)
    z = heatmap_2d(pdp2).data[0]
    zz = np.asarray(z.z, dtype=float)
    vmax = float(np.nanmax(np.abs(zz)))
    fig, ax = plt.subplots(figsize=(7.2, 5))
    im = ax.pcolormesh(np.asarray(z.x, float), np.asarray(z.y, float), zz, cmap="RdBu", vmin=-vmax, vmax=vmax,
                       shading="nearest")
    fig.colorbar(im, ax=ax, label="effect ($/bbl)")
    ax.set_xlabel("stocks (days of cover)")
    ax.set_ylabel("temp (deg C)")
    ax.set_title("Tight stocks lift the crack in cold weeks and cut it in warm ones", fontsize=10)
    _save(fig, out, "ch63_heatmap_stocks_temp.png", written)


def build_ch64(S, out, written):
    gbm, lin, test = S["gbm_fit"], S["lin_fit"], S["test"]
    order = ["stocks", "demand", "brent", "freight", "temp"]
    y = np.arange(len(order))

    vals = {}
    for pct in [0.01, 0.05, 0.10]:
        r = gbm.sensitivity(test, method="elasticity", shock_pct=pct, perturb="baked")
        vals[pct] = r.scores.set_index("feature")["sign_elasticity"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (pct, col) in enumerate(zip(vals, [LIGHT_BLUE, MID_BLUE, BLUE])):
        ax.barh(y + (i - 1) * 0.26, vals[pct].reindex(order), height=0.26, color=col, label=f"shock {int(pct * 100)}%")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.8)
    _style(ax, "elasticity on the boosted fit", "", "Brent and stocks move most as the shock widens")
    ax.legend(fontsize=9)
    _save(fig, out, "ch64_elasticity_shock_size.png", written)

    el = {n: f.sensitivity(test, method="elasticity", perturb="baked").scores.set_index("feature")["sign_elasticity"]
          for n, f in [("linear", lin), ("boosted", gbm)]}
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y - 0.2, el["linear"].reindex(order), height=0.4, color=BLUE, label="linear")
    ax.barh(y + 0.2, el["boosted"].reindex(order), height=0.4, color=ORANGE, label="boosted")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.8)
    _style(ax, "elasticity (% change in crack per 1% change in input)", "",
           "Stocks lead on both fits; stocks and temp are negative")
    ax.legend(fontsize=9)
    _save(fig, out, "ch64_elasticity_two_fits.png", written)

    wide = [-0.3, -0.15, 0.0, 0.15, 0.3]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    eff = {}
    for name, f, col in [("linear", lin, BLUE), ("boosted", gbm, ORANGE)]:
        r = f.sensitivity(test, method="oat", variables=["stocks"], shock_grid=wide, perturb="baked")
        eff[name] = r.curves["effect"].to_numpy()
        ax.plot(np.array(wide) * 100, eff[name], "o-", color=col, label=name)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    _style(ax, "shock to stocks (%)", "change in mean predicted crack ($/bbl)",
           f"Boosted fit: a 30% draw adds {eff['boosted'][0]:.1f}, a 30% build takes {abs(eff['boosted'][-1]):.1f}")
    ax.legend(fontsize=9)
    _save(fig, out, "ch64_stocks_wide_sweep.png", written)

    winter = test[test["temp"] < 4]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    draw = []
    for ax, data, lab in [(axes[0], test, f"All {len(test)} test weeks"), (axes[1], winter, f"{len(winter)} winter weeks")]:
        tor = gbm.sensitivity(data, method="tornado", perturb="baked")
        p = tor.curves.pivot(index="feature", columns="feature_value", values="effect").loc[["stocks", "demand", "temp"]]
        cols = sorted(p.columns)
        draw.append(float(p.loc["stocks", cols[0]]))
        yy = np.arange(3)
        ax.barh(yy, p[cols[0]], color=BLUE, label="10% cut")
        ax.barh(yy, p[cols[-1]], color=ORANGE, label="10% rise")
        ax.set_yticks(yy, p.index)
        ax.invert_yaxis()
        ax.axvline(0, color=GREY, lw=0.8)
        _style(ax, "change in mean predicted crack ($/bbl)", "", lab)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Boosted fit: a 10% stock draw adds {draw[1]:.2f} $/bbl in winter against "
                 f"{draw[0]:.2f} over all weeks", fontsize=10)
    _save(fig, out, "ch64_winter_tornado.png", written)


def build_ch65(S, out, written):
    gbm, lin, test, train = S["gbm_fit"], S["lin_fit"], S["test"], S["train"]
    names = ["temp", "demand", "stocks", "freight", "brent"]

    from SALib.sample import morris as morris_sample
    problem = {"num_vars": 5, "names": names,
               "bounds": [[float(test[c].min()), float(test[c].max())] for c in names]}
    pts = pd.DataFrame(morris_sample.sample(problem, N=10, num_levels=4, seed=42), columns=names)
    pts["near"] = [int((((train["temp"] - p.temp).abs() <= 3) & ((train["demand"] - p.demand).abs() <= 50)).sum())
                   for p in pts.itertuples()]
    cells = (pts.assign(temp=pts["temp"].round(1), demand=pts["demand"].round(1))
             .groupby(["temp", "demand"]).agg(points=("near", "size"), near=("near", "max")).reset_index())
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(train["demand"], train["temp"], color=GREY, s=10, alpha=0.6, label=f"training weeks ({len(train)})")
    for sub, col, lab in [(cells[cells["near"] > 0], BLUE, "Morris design cell, training weeks nearby"),
                          (cells[cells["near"] == 0], ORANGE, "Morris design cell, none nearby")]:
        ax.scatter(sub["demand"], sub["temp"], s=60 + 25 * sub["points"], facecolors="none", edgecolors=col, lw=1.6,
                   label=lab)
    _style(ax, "demand (kb/d)", "air temperature (deg C)",
           f"{int((pts['near'] == 0).sum())} of {len(pts)} Morris points land where no training week sits")
    ax.legend(fontsize=8)
    _save(fig, out, "ch65_morris_design_coverage.png", written)

    m_gbm = gbm.sensitivity(test, method="morris", perturb="baked")
    inner = {c: (float(test[c].quantile(0.2)), float(test[c].quantile(0.8))) for c in names}
    m_in = gbm.sensitivity(test, method="morris", perturb="baked", bounds=inner)
    a = m_gbm.scores.set_index("feature")["mu_star"]
    b = m_in.scores.set_index("feature")["mu_star"]
    order = a.sort_values(ascending=False).index.tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y - 0.2, a.reindex(order), height=0.4, color=BLUE,
            label=f"full min-to-max box ({m_gbm.metadata['unsupported_share']:.0%} unsupported points)")
    ax.barh(y + 0.2, b.reindex(order), height=0.4, color=ORANGE,
            label=f"20th-80th percentile box ({m_in.metadata['unsupported_share']:.0%} unsupported)")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    _style(ax, "mu* ($/bbl)", "", "Narrowing the box cuts every score; stocks drops below temp")
    ax.legend(fontsize=8)
    _save(fig, out, "ch65_morris_inner_bounds.png", written)

    rows = {}
    for levels in [2, 4, 6, 8]:
        res = gbm.sensitivity(test, method="morris", perturb="baked", morris_levels=levels)
        rows[levels] = res.scores.set_index("feature")["mu_star"]
    lv = pd.DataFrame(rows).T
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for f in ["demand", "stocks", "temp", "freight", "brent"]:
        ax.plot(lv.index, lv[f], "o-", color=base.FEAT_COL[f], label=f)
    ax.set_xticks([2, 4, 6, 8])
    _style(ax, "morris_levels", "mu* ($/bbl)", "Stocks and demand move with the grid; temp holds near 4")
    ax.legend(fontsize=9)
    _save(fig, out, "ch65_morris_levels.png", written)

    winter = test[test["temp"] < 4]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    order = ["demand", "stocks", "temp", "freight", "brent"]
    x = np.arange(len(order))
    for ax, f, lab in [(axes[0], gbm, "Boosted fit"), (axes[1], lin, "Linear fit")]:
        full = f.sensitivity(test, method="morris", perturb="baked").scores.set_index("feature")["mu_star"]
        w = f.sensitivity(winter, method="morris", perturb="baked").scores.set_index("feature")["mu_star"]
        ax.bar(x - 0.2, full.reindex(order), width=0.4, color=BLUE, label=f"all {len(test)} test weeks")
        ax.bar(x + 0.2, w.reindex(order), width=0.4, color=ORANGE, label=f"{len(winter)} winter weeks (temp < 4)")
        ax.set_xticks(x, order)
        _style(ax, "", "Morris mu* ($/bbl)", lab)
    axes[0].legend(fontsize=8)
    _save(fig, out, "ch65_morris_winter_box.png", written)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else base.DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    S = build_scenario()
    written: list[str] = []
    for build in (build_ch63, build_ch64, build_ch65):
        build(S, out, written)
    for w in written:
        print("wrote", out / w)


if __name__ == "__main__":
    main()
