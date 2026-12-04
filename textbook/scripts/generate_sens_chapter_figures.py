#!/usr/bin/env python3
"""Regenerate the chapter 34 and 66-69 sensitivity figures that had no generator.

    python textbook/scripts/generate_sens_chapter_figures.py [OUT_DIR]

Written 2026-12-03 for the ayu-dark book refresh. The script runs each
chapter's printed ``python`` code fences in order, exactly as a reader would,
and when it reaches a figure reference it draws that figure from the values the
fences just computed. Nothing is typed in by hand: the numbers in titles and
labels come from the same objects the chapter prints.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import generate_part12_sens_figures as base  # noqa: E402  (applies ayu_dark)
from generate_part12_sens_figures import BLUE, GREEN, GREY, ORANGE, RED, _save, _style, plt  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"
FEATS5 = ["demand", "stocks", "temp", "freight", "brent"]
DRAW: dict = {}


def figure(name):
    def deco(fn):
        DRAW[name] = fn
        return fn
    return deco


def _bar_labels(ax, bars, fmt="{:.2f}", horizontal=False):
    for b in bars:
        if horizontal:
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(b.get_width()),
                    va="center", fontsize=9)
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()),
                    ha="center", va="bottom", fontsize=8)


# ---------------------------------------------------------------- chapter 34
@figure("ch34_temp_demand_collinear.png")
def _(ns):
    g = ns["gasoil"]
    r = g["temp"].corr(g["demand"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(g["temp"], g["demand"], s=12, color=BLUE, alpha=0.7)
    k, c = np.polyfit(g["temp"], g["demand"], 1)
    xs = np.linspace(g["temp"].min(), g["temp"].max(), 50)
    ax.plot(xs, k * xs + c, color=ORANGE, lw=1.5)
    _style(ax, "air temperature (deg C)", "gasoil demand (kb/d)", f"temp and demand, all {len(g)} rows: r = {r:.3f}")
    return fig


@figure("ch34_fit_quality_coefficients.png")
def _(ns):
    from py_yardstick.metrics import r_squared, rmse
    test = ns["test"]
    truth = test["crack"].reset_index(drop=True)
    _, coefs, _ = ns["lin_fit"].extract_outputs()
    co = coefs[coefs["variable"].isin(FEATS5)].set_index("variable").reindex(FEATS5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    y = np.arange(len(co))
    ax.errorbar(co["coefficient"], y, xerr=1.96 * co["std_error"], fmt="o", color=BLUE, capsize=3)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    ax.set_yticks(y, co.index)
    ax.invert_yaxis()
    _style(ax, "coefficient ($/bbl per unit of the input), with 95% band", "",
           f"Linear fit: temp is {co.loc['temp', 'coefficient']:.2f}, band crosses 0")
    ax = axes[1]
    vals = []
    for name, f in [("linear", ns["lin_fit"]), ("boosted", ns["gbm_fit"])]:
        pred = f.predict(test)[".pred"].reset_index(drop=True)
        vals.append((name, rmse(truth, pred)["value"].iloc[0], r_squared(truth, pred)["value"].iloc[0]))
    bars = ax.bar([v[0] for v in vals], [v[1] for v in vals], color=[BLUE, ORANGE], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v[1]:.2f}\nR$^2$ {v[2]:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(v[1] for v in vals) * 1.25)
    _style(ax, "", "test RMSE ($/bbl)", f"Boosted fit misses by {vals[1][1]:.1f} vs {vals[0][1]:.1f}")
    return fig


@figure("ch34_pfi_linear_vs_boosted.png")
def _(ns):
    a = ns["lin_pfi"].scores.set_index("feature").reindex(FEATS5)
    b = ns["gbm_pfi"].scores.set_index("feature").reindex(FEATS5)
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.2, a["importance"], 0.4, yerr=a["importance_std"], capsize=3, color=BLUE, label="linear")
    ax.bar(x + 0.2, b["importance"], 0.4, yerr=b["importance_std"], capsize=3, color=ORANGE, label="boosted")
    ax.set_xticks(x, FEATS5)
    _style(ax, "", "PFI: mean drop in R squared (test)", f"Permutation importance on {len(ns['test'])} held-out weeks")
    ax.legend()
    return fig


@figure("ch34_pfi_in_dollars.png")
def _(ns):
    test, lin_fit = ns["test"], ns["lin_fit"]
    truth = test["crack"].to_numpy()
    base_pred = lin_fit.predict(test)[".pred"].to_numpy()
    var_y = truth.var()
    rmse0 = np.sqrt(((truth - base_pred) ** 2).mean())
    s = ns["lin_pfi"].scores.set_index("feature").reindex(FEATS5)
    vals = np.sqrt(rmse0 ** 2 + s["importance"].clip(lower=0) * var_y)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(FEATS5, vals, color=BLUE)
    _bar_labels(ax, bars)
    ax.axhline(rmse0, color=GREY, ls="--", lw=1)
    ax.text(4.45, rmse0, f"unshuffled {rmse0:.2f}", ha="right", va="bottom", fontsize=8)
    _style(ax, "", "test RMSE after shuffling one column ($/bbl)", "Linear fit: what each shuffle costs in $/bbl")
    return fig


@figure("ch34_survival_pfi_cindex.png")
def _(ns):
    s = ns["res"].scores.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cols = [GREY if f == "noise" else GREEN for f in s["feature"]]
    bars = ax.barh(s["feature"], s["importance"], xerr=s["importance_std"], color=cols, capsize=3)
    for b, v, e in zip(bars, s["importance"], s["importance_std"]):
        ax.text(v + e, b.get_y() + b.get_height() / 2, f"  {v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, (s["importance"] + s["importance_std"]).max() * 1.3)
    _style(ax, "Drop in concordance index when the column is shuffled (bars: sd over 10 shuffles)", "",
           "Age and prior convictions carry the survival model; fin sits within noise")
    return fig


# ---------------------------------------------------------------- chapter 66
@figure("ch66_hand_check_corners.png")
def _(ns):
    cm, test = ns["corner_mean"], ns["test"]
    vals = {n: [cm(f, 26, 2) - cm(f, 36, 2), cm(f, 26, 14) - cm(f, 36, 14)]
            for n, f in [("linear", ns["lin_fit"]), ("boosted", ns["gbm_fit"])]}
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for off, (n, col) in zip([-0.2, 0.2], [("linear", GREY), ("boosted", BLUE)]):
        _bar_labels(ax, ax.bar(x + off, vals[n], 0.4, color=col, label=n))
    ax.set_xticks(x, ["Cold week (2 deg C)", "Warm week (14 deg C)"])
    _style(ax, "", "Crack lift from tight stocks (26 vs 36 days), $/bbl",
           "Only the boosted fit thinks tight stocks matter more in the cold")
    ax.legend()
    return fig


@figure("ch66_ale2d_bin_count.png")
def _(ns):
    d = pd.DataFrame(ns["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(d["n_bins"], d["stocks:temp"], "o-", color=BLUE, label="stocks:temp")
    axes[0].plot(d["n_bins"], d["freight:brent"], "s--", color=RED, label="freight:brent (null)")
    _style(axes[0], "n_bins", "ale_2d importance ($/bbl)", "Score depends on bin count")
    axes[0].legend(fontsize=8)
    axes[1].plot(d["n_bins"], d["ratio"], "o-", color=ORANGE)
    axes[1].axhline(1, color=GREY, ls="--", lw=0.8)
    axes[1].set_ylim(0, d["ratio"].max() * 1.15)
    _style(axes[1], "n_bins", "stocks:temp / freight:brent", "Ratio to the null pair stays above 2")
    return fig


@figure("ch66_null_pair_floor.png")
def _(ns):
    f = ns["floor"].copy()
    f["tool"] = f["tool"].str.replace(" importance (", " (", regex=False)
    f = f.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cols = [RED if t == "H squared" else BLUE for t in f["tool"]]
    bars = ax.barh(f["tool"], f["ratio"], color=cols)
    _bar_labels(ax, bars, "{:.1f}x", horizontal=True)
    ax.axvline(1, color=GREY, ls="--", lw=1)
    ax.text(1, len(f) - 0.45, " null pair = 1", fontsize=8)
    ax.set_xlim(0, f["ratio"].max() * 1.2)
    _style(ax, "stocks:temp score divided by freight:brent score", "",
           "H squared cannot tell the real pair from the null pair")
    return fig


@figure("ch66_pdp_pair_scan.png")
def _(ns):
    s = ns["scan_pdp"].scores.sort_values("importance")
    floor = float(s.set_index("feature").loc["freight:brent", "importance"])
    above = int((s["importance"] > floor).sum())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(s["feature"], s["importance"], color=[RED if f == "freight:brent" else BLUE for f in s["feature"]])
    ax.axvline(floor, color=RED, ls="--", lw=1)
    ax.text(floor, 0, "  null pair floor", color=RED, fontsize=8, va="center")
    _style(ax, "pdp_2d importance (mean |interaction|, $/bbl), 4-point grid", "",
           f"Only {'four' if above == 4 else above} pairs rise above the freight:brent floor in the PDP scan")
    return fig


# ---------------------------------------------------------------- chapter 67
@figure("ch67_seed_repeat_spread.png")
def _(ns):
    gbm, test = ns["gbm_fit"], ns["test"]
    runs = [("42 (10 rep.)", gbm.sensitivity(test, method="pfi"))]
    runs += [(str(s), gbm.sensitivity(test, method="pfi", random_state=s)) for s in range(1, 7)]
    runs.append(("1 (30 rep.)", ns["pfi_30"]))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, (lab, r) in enumerate(runs):
        ci = r.confidence_intervals().set_index("feature")
        st = ci.loc["stocks"]
        ax.errorbar(i, st["importance"], yerr=[[st["importance"] - st["ci_lower"]], [st["ci_upper"] - st["importance"]]],
                    fmt="o", color=BLUE, capsize=3, label="stocks, 95% interval" if i == 0 else None)
        ax.plot(i + 0.15, ci.loc["demand", "importance"], "s", color=ORANGE,
                label="demand, estimate" if i == 0 else None)
    ax.set_xticks(range(len(runs)), [r[0] for r in runs], rotation=30)
    _style(ax, "random_state (repeats)", "PFI importance (drop in R squared)",
           "Stocks leads in every seed; 30 repeats tighten the interval")
    ax.legend(fontsize=9)
    return fig


@figure("ch67_pfi_by_hub.png")
def _(ns):
    gbm, test = ns["gbm_fit"], ns["test"]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, (h, col) in enumerate(zip(["nwe", "med", "usgc"], [BLUE, ORANGE, GREY])):
        s = gbm.sensitivity(test[test["hub"] == h], method="pfi").scores.set_index("feature").reindex(
            ["stocks", "demand", "temp", "freight", "brent"])
        ax.bar(x + (i - 1) * 0.27, s["importance"], 0.27, color=col, label=h)
    n = int((test["hub"] == "nwe").sum())
    ax.set_xticks(x, ["stocks", "demand", "temp", "freight", "brent"])
    _style(ax, "", "PFI importance (drop in R squared)", "The same boosted fit ranks demand above stocks at med only")
    ax.legend(title=f"hub ({n} test weeks each)", fontsize=9)
    return fig


@figure("ch67_weather_group.png")
def _(ns):
    s = ns["lin_fit"].sensitivity(ns["test"], method="pfi").scores.set_index("feature")["importance"]
    g = ns["grp_lin"].confidence_intervals().set_index("feature").loc["weather"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.bar(0, s["demand"], 0.6, color=ORANGE, label="demand alone")
    ax.bar(0, s["temp"], 0.6, bottom=s["demand"], color=GREY, label="temp alone")
    ax.bar(1, g["importance"], 0.6, color=BLUE, label="shuffled together",
           yerr=[[g["importance"] - g["ci_lower"]], [g["ci_upper"] - g["importance"]]], capsize=4)
    tot = s["demand"] + s["temp"]
    ax.text(0, tot, f"{tot:.3f}", ha="center", va="bottom")
    ax.text(1, g["ci_upper"], f"{g['importance']:.3f}", ha="center", va="bottom")
    ax.set_xticks([0, 1], ["Sum of the two single scores", "Weather group score"])
    _style(ax, "", "PFI importance (drop in R squared), linear fit",
           "Shuffling temp and demand together costs more than the sum")
    ax.legend(fontsize=9)
    return fig


@figure("ch67_pfi_vs_lofo_windows.png")
def _(ns):
    order = ["stocks", "demand", "temp", "freight", "brent"]
    mats = [ns[k].detail.pivot(index="split_id", columns="variable", values="importance").reindex(columns=order)
            for k in ("stab_lin", "stab_lofo")]
    vmax = max(float(np.nanmax(np.abs(m.to_numpy()))) for m in mats)
    fig, (a1, a2, cax) = plt.subplots(1, 3, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 0.04]})
    for ax, m, t in zip((a1, a2), mats, ["PFI (fitted model, one column shuffled)", "LOFO (refit without the column)"]):
        im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(5), order)
        ax.set_yticks(range(len(m)), [f"window {i + 1}" for i in range(len(m))])
        ax.set_title(t, fontsize=9)
    fig.colorbar(im, cax=cax, label="drop in R squared")
    fig.suptitle("Linear fit, nwe hub: LOFO scores temp and demand low where PFI scores demand high", fontsize=10)
    return fig


@figure("ch67_shap_contributions.png")
def _(ns):
    s = ns["stab_shap"].summary
    mcol, scol = "mean", "sd"
    s = s.sort_values(mcol)
    n = ns["stab_shap"].detail["split_id"].nunique()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(s["variable"], s[mcol], xerr=s[scol], color=BLUE, capsize=3)
    _style(ax, "Mean absolute contribution ($/bbl of predicted crack)", "",
           f"Linear contribution per input; bars show sd across {n} windows")
    return fig


# ---------------------------------------------------------------- chapter 68
@figure("ch68_aggregate_rules.png")
def _(ns):
    from py_sensitivity import compare_sensitivity
    cmp = ns["cmp"].scores
    mx = compare_sensitivity(ns["fits"], ns["test"], method="pfi", aggregate="max").scores
    order = ["stocks", "demand", "temp", "freight", "brent"]
    series = [("linear", cmp[cmp["model_id"] == "linear"], GREY),
              ("boosted", cmp[cmp["model_id"] == "boosted"], ORANGE),
              ("aggregate = mean", cmp[cmp["model_id"] == "__aggregate__"], BLUE),
              ("aggregate = max", mx[mx["model_id"] == "__aggregate__"], RED)]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (lab, d, col) in enumerate(series):
        ax.bar(x + (i - 1.5) * 0.2, d.set_index("feature").reindex(order)["importance"], 0.2, color=col, label=lab)
    ax.set_xticks(x, order)
    _style(ax, "", "PFI importance (drop in R squared)", "Mean and max both rank stocks first, with different margins")
    ax.legend(fontsize=9)
    return fig


@figure("ch68_elasticity_two_fits.png")
def _(ns):
    p = ns["el"].scores.pivot(index="feature", columns="model_id", values="sign_elasticity").reindex(
        ["stocks", "demand", "temp", "freight", "brent"])
    y = np.arange(5)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(y - 0.2, p["linear"], 0.4, color=GREY, label="linear")
    ax.barh(y + 0.2, p["boosted"], 0.4, color=ORANGE, label="boosted")
    ax.set_yticks(y, p.index)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.8)
    _style(ax, "Signed elasticity (% change in mean crack per 1% change in input)", "",
           "Both fits agree on signs; they differ on freight and Brent")
    ax.legend()
    return fig


@figure("ch68_elasticity_per_hub.png")
def _(ns):
    p = ns["hub_el"].scores.pivot(index="feature", columns="group", values="sign_elasticity")
    p = p.reindex(index=["stocks", "demand", "temp", "freight", "brent"],
                  columns=[c for c in ["nwe", "med", "usgc"] if c in p.columns])
    vmax = float(np.abs(p.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(p.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(p.to_numpy()):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(p.shape[1]), p.columns)
    ax.set_yticks(range(5), p.index)
    ax.set_xlabel("Hub (linear fit per hub)")
    ax.set_title("Demand matters less at usgc, where temp takes some weather signal", fontsize=10)
    fig.colorbar(im, ax=ax, label="Elasticity")
    return fig


# ---------------------------------------------------------------- chapter 69
@figure("ch69_pfi_baked_vs_raw.png")
def _(ns):
    b = ns["pfi_baked"].scores.set_index("feature")
    r = ns["pfi_raw"].scores.set_index("feature")
    order = b["importance"].sort_values(ascending=False).index.tolist()
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.2, b.reindex(order)["importance"], 0.4, color=ORANGE,
           label=f"baked ({int(b['n_samples_used'].iloc[0])} weeks)")
    ax.bar(x + 0.2, r.reindex(order)["importance"], 0.4, color=BLUE,
           label=f"raw ({int(r['n_samples_used'].iloc[0])} weeks)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, order)
    _style(ax, "", "PFI importance (drop in R squared)", "Baked and raw PFI give the same order on the lag recipe")
    ax.legend()
    return fig


@figure("ch69_pdp_raw_vs_baked.png")
def _(ns):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for p, col, mk in [("raw", BLUE, "o-"), ("baked", ORANGE, "s-")]:
        r = ns["rfit"].sensitivity(ns["nwe_test"], method="pdp", variables=["stocks"], grid_resolution=6, perturb=p)
        c = r.curves
        ax.plot(c["feature_value"], c["effect"], mk, color=col, label=f"{p} perturbation")
    _style(ax, "stocks (days of cover)", "partial dependence of crack ($/bbl)",
           "Lag recipe: raw moves the lags with stocks, baked does not")
    ax.legend()
    return fig


@figure("ch69_recipe_tornado.png")
def _(ns):
    s = ns["tor"].scores.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.barh(s["feature"], s["importance"], color=BLUE)
    _bar_labels(ax, bars, "{:.3f}", horizontal=True)
    ax.set_xlim(0, s["importance"].max() * 1.15)
    _style(ax, "Gap between low and high 10% shock ($/bbl)", "",
           "A 10% shock to demand or stocks moves the forecast most")
    return fig


@figure("ch69_arima_eight_methods.png")
def _(ns):
    d = pd.DataFrame(ns["rows"])
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, r in zip(axes.ravel(), d.itertuples()):
        bars = ax.bar(["demand", "stocks"], [r.demand, r.stocks], color=[BLUE, ORANGE], width=0.6)
        _bar_labels(ax, bars)
        ax.set_ylim(0, max(r.demand, r.stocks) * 1.22)
        ax.set_title(r.method, fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle("ARIMA with exogenous demand and stocks: 8 methods, raw perturbation (units differ by panel)",
                 fontsize=10)
    return fig


def run_chapter(md: Path, out: Path, written: list, only=None):
    text = md.read_text()
    ns: dict = {"__name__": "__chapter__"}
    for m in re.finditer(r"```python\n(.*?)```|\(\.\./images/([\w\-]+\.png)\)", text, re.S):
        img = m.group(2)
        if img:
            if img in DRAW and (only is None or img in only):
                fig = DRAW[img](ns)
                _save(fig, out, img, written)
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(m.group(1), str(md), "exec"), ns)
    plt.close("all")


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else base.DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    import os
    os.chdir(REPO)
    written: list[str] = []
    for stem in ["34-sensitivity-analysis", "66-sensitivity-interactions", "67-sensitivity-stability",
                 "68-sensitivity-comparing-models", "69-sensitivity-recipes-time-series-limits"]:
        run_chapter(CHAPTERS / f"{stem}.md", out, written)
    for w in written:
        print("wrote", out / w)
    missing = sorted(set(DRAW) - set(written))
    if missing:
        raise SystemExit(f"not drawn: {missing}")


if __name__ == "__main__":
    main()
