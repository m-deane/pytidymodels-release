#!/usr/bin/env python3
"""Regenerate the figures for the Part XIII stacking and storytelling chapters (70-75).

    python textbook/scripts/generate_part13_story_figures.py [OUT_DIR] [chapter ...]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
py_stacks / py_story / py_sensitivity / py_parsnip calls on the seeded 260-week
gasoline scenario that opens each chapter (seed 1307). Nothing is invented: stack
weights and bands come from BlendedStack / SimpleEnsemble, importances and curves from
ModelStory and StorySet, residual tables from DiagnosticAnalyzer's input frame.
Matplotlib with the Agg backend, dpi=150. Where the library returns a plotly figure
(compare_relationships, plot_importance) the same traces are redrawn in matplotlib
from fig.data[i].x / .y.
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

import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402

from py_parsnip import boost_tree, linear_reg, rand_forest  # noqa: E402
from py_rsample import time_series_cv, vfold_cv  # noqa: E402
from py_stacks import SimpleEnsemble, stacks  # noqa: E402
from py_stacks.stacks import _conformal_abs_quantile  # noqa: E402
from py_tune import fit_resamples  # noqa: E402
from py_workflows import workflow  # noqa: E402
from py_workflowsets import WorkflowSet  # noqa: E402
from py_yardstick import interval_coverage, rmse  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = (
    "#1f6feb", "#e8710a", "#1a8f4c", "#c62828", "#6b7280", "#7b3fb5")
MODEL_COL = {"linear": BLUE, "forest": GREEN, "boost": ORANGE, "stack": PURPLE, "mean": GREY}
FEAT_COL = {"crack": ORANGE, "brent": BLUE, "stocks": GREEN, "util": GREY, "demand": RED}


def build_scenario() -> dict:
    """The scenario block that opens each chapter of Part XIII."""
    rng = np.random.default_rng(1307)
    n = 260
    week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
    season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)
    brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)
    crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)
    stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)
    util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)
    demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)
    retail = (95.0 + 2.38 * brent + 1.9 * crack - 0.35 * (stocks - 232.0)
              + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5
              - 1.2 * (util - 90.0) + rng.normal(0, 4.0, n))
    gasoline = pd.DataFrame({"week": week, "retail": retail, "brent": brent, "crack": crack,
                             "stocks": stocks, "util": util, "demand": demand})
    units = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%",
             "demand": "million b/d", "retail": "cents/gal"}
    train, test = gasoline.iloc[:208].copy(), gasoline.iloc[208:].copy()
    formula = "retail ~ brent + crack + stocks + util + demand"
    specs = {"linear": linear_reg(),
             "forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
             "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression")}
    fits = {name: workflow().add_formula(formula).add_model(spec).fit(train)
            for name, spec in specs.items()}
    folds = vfold_cv(train, v=5, seed=1307)
    wf_set = WorkflowSet.from_cross(formulas=[formula], models=specs)
    return dict(gasoline=gasoline, train=train, test=test, formula=formula, specs=specs,
                fits=fits, folds=folds, wf_set=wf_set, units=units)


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)


def _save(fig, out: Path, name: str, written: list):
    fig.tight_layout()
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    written.append(name)


def _cand(d):
    return pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["retail"].to_numpy(),
                         ".fold": d[".resample"].to_numpy()})


def build_stack(S) -> dict:
    """Chapter 70/71 stack: out-of-fold candidates, default blend, held-out predictions."""
    if "stack" in S:
        return S["stack"]
    formula, specs, fits, folds = S["formula"], S["specs"], S["fits"], S["folds"]
    train, test = S["train"], S["test"]
    oof = {n: fit_resamples(workflow().add_formula(formula).add_model(s), resamples=folds,
                            control={"save_pred": True}).collect_predictions()
           for n, s in specs.items()}
    cands = {n: _cand(d) for n, d in oof.items()}
    st = stacks()
    for n in ["linear", "forest", "boost"]:
        st = st.add_candidates(cands[n], name=n, fitted_models={n: fits[n]})
    blended = st.blend_predictions()
    y_test = test["retail"].to_numpy()
    preds = {n: f.predict(test)[".pred"].to_numpy() for n, f in fits.items()}
    preds["mean"] = SimpleEnsemble(models=fits).predict(test)[".pred"].to_numpy()
    preds["stack"] = blended.predict(test)[".pred"].to_numpy()
    S["stack"] = dict(oof=oof, cands=cands, st=st, blended=blended, preds=preds, y_test=y_test)
    return S["stack"]


def _w(blended):
    w = blended.get_model_weights().set_index("model")["weight"]
    return [float(w[k]) for k in ["linear", "forest", "boost"]], float(w["(Intercept)"])


def _rm(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# --------------------------------------------------------------------------
# Chapter 70
# --------------------------------------------------------------------------
def build_ch70(S, out, written):
    K = build_stack(S)
    formula, specs, fits = S["formula"], S["specs"], S["fits"]
    train, test = S["train"], S["test"]
    cands, st, blended, preds, y_test = K["cands"], K["st"], K["blended"], K["preds"], K["y_test"]
    names = ["linear", "forest", "boost"]

    # in-sample stack (exercise-2 recipe): fitted-model predictions on train
    ins = stacks()
    for n in names:
        ins = ins.add_candidates(
            pd.DataFrame({".pred": fits[n].predict(train)[".pred"].to_numpy(),
                          "actual": train["retail"].to_numpy(), ".fold": "in_sample"}),
            name=n, fitted_models={n: fits[n]})
    ins_b = ins.blend_predictions()
    # time-ordered stack
    tscv = time_series_cv(train, date_column="week", initial=104, assess=26)
    ts = stacks()
    for n, spec in specs.items():
        d = fit_resamples(workflow().add_formula(formula).add_model(spec), resamples=tscv,
                          control={"save_pred": True}).collect_predictions()
        ts = ts.add_candidates(_cand(d), name=n, fitted_models={n: fits[n]})
    ts_b = ts.blend_predictions()

    stacks_ = {"shuffled folds\n(out of fold)": blended, "time-ordered folds\n(out of fold)": ts_b,
               "in-sample\npredictions": ins_b}
    rows = {}
    for lab, b in stacks_.items():
        w, icpt = _w(b)
        rows[lab] = dict(w=w, icpt=icpt, rmse=_rm(y_test, b.predict(test)[".pred"].to_numpy()))
    boost_rmse = _rm(y_test, preds["boost"])
    print("ch70 stack weights / held-out rmse:")
    for lab, r in rows.items():
        print("  ", lab.replace("\n", " "), [round(x, 3) for x in r["w"]], round(r["icpt"], 2),
              round(r["rmse"], 3))
    print("   boost alone", round(boost_rmse, 3))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(rows))
    for j, n in enumerate(names):
        vals = [r["w"][j] for r in rows.values()]
        bars = ax.bar(x + (j - 1) * 0.26, vals, 0.26, color=MODEL_COL[n], label=n)
        for xi, v in zip(x + (j - 1) * 0.26, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(rows))
    ax.set_ylim(0, max(max(r["w"]) for r in rows.values()) * 1.15)
    _style(ax, "where the stack's training predictions came from",
           "meta-learner weight on the member's prediction", "Stack weights depend on the predictions it learns from")
    ax.legend(fontsize=8, title="member", title_fontsize=8)
    ax = axes[1]
    labs = list(rows)
    vals = [rows[l]["rmse"] for l in labs]
    ax.bar(range(len(labs)), vals, color=PURPLE, width=0.55)
    ax.axhline(boost_rmse, color=ORANGE, ls="--", lw=1.4)
    ax.text(0.98, 0.97, f"dashed line: boost alone, RMSE {boost_rmse:.2f}", color=ORANGE,
            ha="right", va="top", fontsize=8, transform=ax.transAxes)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylim(0, max(vals) * 1.35)
    _style(ax, "", "held-out RMSE (cents/gal, 52 weeks)", "Held-out error of each stack")
    _save(fig, out, "ch70_stack_weights_by_source.png", written)

    # residual scatter: why linear earns weight
    c = cands
    res = pd.DataFrame({k: c[k]["actual"] - c[k][".pred"] for k in names})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, other in zip(axes, ["forest", "linear"]):
        ax.scatter(res["boost"], res[other], s=16, alpha=0.65, color=MODEL_COL[other])
        ax.axhline(0, color=GREY, lw=0.7)
        ax.axvline(0, color=GREY, lw=0.7)
        r = res["boost"].corr(res[other])
        _style(ax, "boost out-of-fold residual (cents/gal)", f"{other} out-of-fold residual (cents/gal)",
               f"{other} vs boost: correlation {r:.3f}")
    _save(fig, out, "ch70_oof_residual_correlation.png", written)

    # held-out predictions
    fig, ax = plt.subplots(figsize=(10, 4.2))
    wk = test["week"].to_numpy()
    ax.plot(wk, y_test, color="black", lw=2, label="actual retail")
    for n in ["linear", "forest", "boost", "stack"]:
        ax.plot(wk, preds[n], lw=1.3 if n != "stack" else 2.0, color=MODEL_COL[n],
                label=f"{n} (RMSE {_rm(y_test, preds[n]):.2f})")
    _style(ax, "week (held-out year)", "retail gasoline (cents/gal)",
           "Held-out weeks: the stack lands between its members, boost stays closest")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, out, "ch70_heldout_predictions.png", written)


# --------------------------------------------------------------------------
# Chapter 71
# --------------------------------------------------------------------------
def build_ch71(S, out, written):
    K = build_stack(S)
    formula, specs, fits = S["formula"], S["specs"], S["fits"]
    train, test = S["train"], S["test"]
    cands, st, blended, preds, y_test = K["cands"], K["st"], K["blended"], K["preds"], K["y_test"]
    names = ["linear", "forest", "boost"]
    truth = cands["linear"]["actual"].to_numpy()
    fold = cands["linear"][".fold"].to_numpy()
    X = pd.DataFrame({n: cands[n][".pred"].values for n in blended.meta_columns})
    stack_oof = np.empty(len(truth))
    for f in np.unique(fold):
        meta = clone(blended.meta_learner).fit(X[fold != f], truth[fold != f])
        stack_oof[fold == f] = meta.predict(X[fold == f])
    board = blended.compare_to_candidates().set_index("model")["rmse"]
    in_sample = float(board["Ensemble"])
    oof_stack = _rm(truth, stack_oof)
    print("ch71 in-sample", round(in_sample, 3), "nested oof", round(oof_stack, 3),
          "boost oof", round(_rm(truth, X["boost"]), 3))

    # A: three levels of evidence
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    lab = ["stack\nscored on rows\nit was fitted to", "stack\nmeta-learner\nout of fold", "boost\nout of fold",
           "forest\nout of fold", "linear\nout of fold"]
    val = [in_sample, oof_stack, _rm(truth, X["boost"]), _rm(truth, X["forest"]), _rm(truth, X["linear"])]
    cols = [RED, PURPLE, ORANGE, GREEN, BLUE]
    ax.bar(range(5), val, color=cols, width=0.65)
    for i, v in enumerate(val):
        ax.text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(lab, fontsize=7)
    ax.set_ylim(0, 10.5)
    _style(ax, "", "RMSE on the 208 training weeks (cents/gal)", "Training era: only the red bar is in-sample")
    ax = axes[1]
    held = {n: _rm(y_test, p) for n, p in preds.items()}
    order = sorted(held, key=held.get)
    ax.barh(range(len(order)), [held[n] for n in order], color=[MODEL_COL[n] for n in order], height=0.6)
    for i, n in enumerate(order):
        ax.text(held[n] + 0.1, i, f"{held[n]:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(0, 14.5)
    _style(ax, "RMSE on the 52 held-out weeks (cents/gal)", "", "Held-out year: boost beats the stack")
    _save(fig, out, "ch71_scorecard_vs_heldout.png", written)

    # B: which weeks decide it
    err = {n: y_test - preds[n] for n in ["boost", "stack", "mean"]}
    wk = test["week"].to_numpy()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for n in ["boost", "stack", "mean"]:
        a1.plot(wk, np.abs(err[n]), lw=1.6, color=MODEL_COL[n], label=n)
    sq = pd.Timestamp("2024-06-17")
    a1.annotate("2024-06-17: stocks 206.9,\nbelow every training week", xy=(sq, 46.4), xytext=(pd.Timestamp("2024-08-10"), 40),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=8)
    _style(a1, "", "absolute error (cents/gal)", "The squeeze weeks decide the ranking")
    a1.legend(fontsize=8)
    a2.plot(wk, test["stocks"].to_numpy(), color=GREEN, lw=1.6)
    a2.axhline(222, color=RED, ls="--", lw=1)
    a2.text(wk[0], 222.8, "premium starts below 222", color=RED, fontsize=8)
    a2.axhline(float(train["stocks"].min()), color=GREY, ls=":", lw=1)
    a2.text(wk[-1], float(train["stocks"].min()) - 3.2, "training minimum 209.26", color=GREY, fontsize=8, ha="right")
    _style(a2, "week (held-out year)", "US gasoline stocks\n(million bbl)")
    _save(fig, out, "ch71_squeeze_week_errors.png", written)

    # C: penalty sweep
    pens = [0.0001, 0.01, 1.0, 10.0, 100.0, 1000.0]
    rows = []
    for pen in pens:
        b = st.blend_predictions(penalty=pen)
        w, icpt = _w(b)
        rows.append(w + [icpt, _rm(y_test, b.predict(test)[".pred"].to_numpy())])
    R = np.array(rows)
    print("ch71 sweep rows", np.round(R, 3).tolist())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for j, n in enumerate(names):
        ax.plot(pens, R[:, j], "o-", color=MODEL_COL[n], label=n)
    ax.set_xscale("log")
    _style(ax, "penalty (log scale)", "meta-learner weight", "Weights shrink to zero as the penalty grows")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(pens, R[:, 4], "o-", color=PURPLE, label="stack")
    ax.axhline(held["boost"], color=ORANGE, ls="--", label=f"boost alone ({held['boost']:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _style(ax, "penalty (log scale)", "held-out RMSE (cents/gal, log scale)", "No penalty beats boost alone")
    ax.legend(fontsize=8)
    _save(fig, out, "ch71_penalty_sweep.png", written)

    # D: conformal bands and coverage
    ens = SimpleEnsemble(models=fits)
    early, calib = train.iloc[:156], train.iloc[156:]
    early_fits = {n: workflow().add_formula(formula).add_model(s).fit(early) for n, s in specs.items()}
    ens_cal = SimpleEnsemble(models=early_fits).calibrate(calib)
    y_s = test["retail"].reset_index(drop=True)
    levels = [0.05, 0.1, 0.2, 0.5]
    cov_in, cov_cal = [], []
    for a in levels:
        i_ = ens.predict(test, type="pred_int", alpha=a)
        c_ = ens_cal.predict(test, type="pred_int", alpha=a)
        cov_in.append(float(interval_coverage(y_s, i_[".pred_lower"], i_[".pred_upper"])["value"].iloc[0]))
        cov_cal.append(float(interval_coverage(y_s, c_[".pred_lower"], c_[".pred_upper"])["value"].iloc[0]))
    print("ch71 coverage in-sample", np.round(cov_in, 3), "calibrated", np.round(cov_cal, 3))
    pi_in = ens.predict(test, type="pred_int", alpha=0.1)
    pi_cal = ens_cal.predict(test, type="pred_int", alpha=0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    ax.fill_between(wk, pi_cal[".pred_lower"], pi_cal[".pred_upper"], color=BLUE, alpha=0.2,
                    label="90% band, calibrated on 52 held-back weeks")
    ax.fill_between(wk, pi_in[".pred_lower"], pi_in[".pred_upper"], color=ORANGE, alpha=0.35,
                    label="90% band, in-sample residuals")
    ax.plot(wk, pi_in[".pred"], color=GREY, lw=1, label="ensemble mean")
    inside = ((y_s >= pi_cal[".pred_lower"]) & (y_s <= pi_cal[".pred_upper"])).to_numpy()
    ax.scatter(wk[inside], y_s[inside], s=14, color="black", zorder=3, label="actual, inside calibrated band")
    ax.scatter(wk[~inside], y_s[~inside], s=24, color=RED, zorder=3, label="actual, outside calibrated band")
    _style(ax, "week (held-out year)", "retail gasoline (cents/gal)", "Held-out weeks against the two 90% bands")
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    tgt = [1 - a for a in levels]
    ax.plot([0.4, 1], [0.4, 1], color=GREY, ls=":", label="perfect calibration")
    ax.plot(tgt, cov_in, "o-", color=ORANGE, label="in-sample residuals")
    ax.plot(tgt, cov_cal, "s-", color=BLUE, label="calibrated residuals")
    _style(ax, "target coverage", "coverage on the 52 held-out weeks", "Coverage against target")
    ax.legend(fontsize=8)
    _save(fig, out, "ch71_coverage_bands.png", written)


# --------------------------------------------------------------------------
# Chapter 72
# --------------------------------------------------------------------------
def _story_imports():
    from py_story import ModelStory  # noqa: F401
    return ModelStory


def build_ch72(S, out, written):
    ModelStory = _story_imports()
    fits, train, test, units, formula = S["fits"], S["train"], S["test"], S["units"], S["formula"]
    story = ModelStory(fits["boost"], train, "retail", feature_units=units)
    imp_train = story.analyze_importance()
    imp_test = ModelStory(fits["boost"], test, "retail", feature_units=units).analyze_importance()
    feats = ["crack", "brent", "stocks", "util", "demand"]
    a = imp_train.set_index("feature")["importance"].reindex(feats)
    b = imp_test.set_index("feature")["importance"].reindex(feats)
    print("ch72 importance train", a.round(3).to_dict(), "test", b.round(3).to_dict())
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(feats))
    ax.bar(x - 0.2, a.values, 0.4, color=BLUE, label="scored on the 208 training weeks")
    ax.bar(x + 0.2, b.values, 0.4, color=ORANGE, label="scored on the 52 held-out weeks")
    for xi, v in zip(x - 0.2, a.values):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + 0.2, b.values):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(feats)
    _style(ax, "input", "permutation importance (drop in R$^2$)",
           "Boosted model: same fit, importance on two sets of weeks")
    ax.legend(fontsize=8)
    _save(fig, out, "ch72_importance_train_vs_test.png", written)

    # units: raw vs standardised coefficient, linear model
    lin_story = ModelStory(fits["linear"], train, "retail", feature_units=units)
    ci = lin_story.analyze_importance(method="coefficients").set_index("feature")
    order = ["brent", "crack", "stocks", "util", "demand"]
    raw = ci["coefficient_abs"].reindex(order)
    std = ci["importance"].reindex(order)
    print("ch72 raw", raw.round(3).to_dict(), "std", std.round(3).to_dict())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, vals, ttl, yl in [(axes[0], raw, "Raw |coefficient|: demand looks large",
                               "|coefficient| (cents/gal per input unit)"),
                              (axes[1], std, "Standardised |coefficient| x sd: demand is last",
                               "cents/gal per standard deviation of the input")]:
        ax.bar(order, vals.values, color=[FEAT_COL[f] for f in order])
        for i, v in enumerate(vals.values):
            ax.text(i, v + vals.max() * 0.01, f"{v:.2f}", ha="center", fontsize=8)
        _style(ax, "input (linear model)", yl, ttl)
    _save(fig, out, "ch72_raw_vs_standardised_coefficients.png", written)

    # curves: brent from plot_relationships traces, stocks PDP / ICE / ALE vs generator
    pdp = story.analyze_relationships(features=["stocks", "brent"])
    fig_rel = story.plot_relationships(features=["stocks", "brent"])
    traces = {t.name or str(i): (np.asarray(t.x, float), np.asarray(t.y, float))
              for i, t in enumerate(fig_rel.data)}
    print("ch72 plot_relationships traces", [(k, len(v[0])) for k, v in traces.items()])
    ice = story.analyze_relationships(features=["stocks"], method="ice", grid_resolution=20)["stocks"]
    ale = story.analyze_relationships(features=["stocks"], method="ale", grid_resolution=8)["stocks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    bx, by = pdp["brent"]["feature_value"].to_numpy(), pdp["brent"]["effect"].to_numpy()
    ax.plot(bx, by, color=BLUE, lw=2.2, label="boosted model PDP (redrawn from plot_relationships)")
    gen_b = 2.38 * (bx - bx.mean())
    ax.plot(bx, gen_b, color=GREY, ls="--", label="generator: slope 2.38")
    _style(ax, "Brent ($/bbl)", "centred effect on retail (cents/gal)", "Brent: a line, slope close to 2.38")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    for c in ice.filter(like="obs_").columns:
        ax.plot(ice["feature_value"], ice[c], color=GREEN, alpha=0.12, lw=0.8)
    sx, sy = pdp["stocks"]["feature_value"].to_numpy(), pdp["stocks"]["effect"].to_numpy()
    ax.plot(sx, sy, color=BLUE, lw=2.4, label="PDP (50-point grid)")
    ax.plot(ale["feature_value"], ale["effect"], "s-", color=ORANGE, lw=1.6, label="ALE (8 bins)")
    ax.plot(ice["feature_value"], ice["average"], color=GREEN, lw=1.6, ls=":", label="ICE average (20 points)")
    gx = np.linspace(sx.min(), sx.max(), 200)
    gen = -0.35 * (gx - 232.0) + 1.4 * np.clip(222.0 - gx, 0, None) ** 1.5
    gen_c = gen - (-0.35 * (sx - 232.0) + 1.4 * np.clip(222.0 - sx, 0, None) ** 1.5).mean()
    ax.plot(gx, gen_c, color="black", ls="--", lw=1.4, label="generator (centred on the PDP grid)")
    ax.axvline(222, color=RED, ls=":", lw=1)
    ax.text(222.3, ax.get_ylim()[1] * 0.8, "222: premium starts", color=RED, fontsize=8)
    _style(ax, "US gasoline stocks (million bbl)", "centred effect on retail (cents/gal)",
           "Stocks: three curves, one bend (faint lines: 50 ICE weeks)")
    ax.legend(fontsize=7.5, loc="upper right")
    _save(fig, out, "ch72_effect_curves_vs_generator.png", written)


# --------------------------------------------------------------------------
# Chapter 73
# --------------------------------------------------------------------------
def build_ch73(S, out, written):
    from py_story.analysis import analyze_time_varying_importance
    from py_story.analysis.time_varying import _compute_permutation_importance, _create_rolling_windows
    fits, train, test, gasoline = S["fits"], S["train"], S["test"], S["gasoline"]
    lin = fits["linear"].evaluate(test, inplace=False)
    outputs, coefficients, _ = lin.extract_outputs()
    tr = outputs[outputs["split"] == "train"].reset_index(drop=True)
    te = outputs[outputs["split"] == "test"].reset_index(drop=True)
    print("ch73 skew train", round(tr["residuals"].skew(), 4), "test", round(te["residuals"].skew(), 4))
    bins = pd.cut(train["stocks"].values, [200, 215, 222, 230, 240, 260])
    means = tr.groupby(bins, observed=True)["residuals"].mean()
    print("ch73 bin means", means.round(2).tolist())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.scatter(train["stocks"], tr["residuals"], s=16, alpha=0.7, color=BLUE, label="training weeks")
    edges = [200, 215, 222, 230, 240, 260]
    for lo, hi, m in zip(edges[:-1], edges[1:], means.values):
        ax.hlines(m, max(lo, train["stocks"].min()), min(hi, train["stocks"].max()), color=RED, lw=2.6)
    ax.plot([], [], color=RED, lw=2.6, label="bin mean residual")
    ax.axhline(0, color=GREY, lw=0.8)
    _style(ax, "US gasoline stocks (million bbl)", "linear model residual (cents/gal)",
           "Linear model: misses pile up where stocks are tight")
    ax.legend(fontsize=8)
    ax = axes[1]
    bins_h = np.linspace(-30, 80, 45)
    ax.hist(tr["residuals"], bins=bins_h, alpha=0.65, color=BLUE, density=True,
            label=f"train (n=208, skew {tr['residuals'].skew():.2f})")
    ax.hist(te["residuals"], bins=bins_h, alpha=0.55, color=ORANGE, density=True,
            label=f"test (n=52, skew {te['residuals'].skew():.2f})")
    _style(ax, "linear model residual (cents/gal)", "density", "A long right tail on both splits")
    ax.legend(fontsize=8)
    _save(fig, out, "ch73_linear_residuals_by_stocks.png", written)

    # counterfactual grid
    week_row = test.iloc[[10]]
    w = week_row.iloc[0]
    xs = np.arange(205.0, 250.01, 0.5)
    grid = week_row.drop(columns="stocks").merge(pd.DataFrame({"stocks": xs}), how="cross")
    boost_p = fits["boost"].predict(grid)[".pred"].astype(float).to_numpy()
    lin_p = fits["linear"].predict(grid)[".pred"].astype(float).to_numpy()
    gen = (95.0 + 2.38 * w["brent"] + 1.9 * w["crack"] - 0.35 * (xs - 232.0)
           + 1.4 * np.clip(222.0 - xs, 0, None) ** 1.5 - 1.2 * (w["util"] - 90.0))
    crossing = xs[boost_p >= 300.0].max()
    print("ch73 boost crossing", crossing, "linear@230", lin_p[xs == 230.0], "gen@210", gen[xs == 210.0])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(xs, gen, color="black", ls="--", lw=1.6, label="generator (noise-free truth)")
    ax.plot(xs, lin_p, color=BLUE, lw=2, label="linear model predict()")
    ax.plot(xs, boost_p, color=ORANGE, lw=2, label="boosted model predict()")
    ax.axhline(300, color=GREY, lw=1)
    ax.text(249.5, 302, "target 300", ha="right", color=GREY, fontsize=8)
    ax.axvline(float(train["stocks"].min()), color=RED, ls=":", lw=1.2)
    ax.text(float(train["stocks"].min()) + 0.4, 420, "training minimum 209.3:\nleft of here the models guess",
            color=RED, fontsize=8, va="top")
    ax.axvline(crossing, color=ORANGE, ls=":", lw=1)
    ax.text(crossing + 0.4, 280, f"boosted model reaches 300\nat {crossing:.1f}", color=ORANGE, fontsize=8)
    ax.set_ylim(270, 430)
    _style(ax, "US gasoline stocks set on the 2024-03-11 week (million bbl)", "predicted retail (cents/gal)",
           "What stocks would it take for the price to reach 300? A predict() grid answers it")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    _save(fig, out, "ch73_counterfactual_grid.png", written)

    # time-varying importance with seed spread
    windows = _create_rolling_windows(gasoline, "week", "12 months")
    tv = analyze_time_varying_importance(fits["linear"], gasoline, date_col="week", target_col="retail",
                                         window_size="12 months", method="permutation")
    piv = tv.pivot(index="date", columns="feature", values="importance")
    runs = []
    for seed in range(5):
        for end, rows in windows:
            sc = _compute_permutation_importance(fits["linear"], rows, "retail", exclude=["week"], random_state=seed)
            runs.extend({"date": end, "feature": f, "importance": v} for f, v in sc.items())
    runs = pd.DataFrame(runs)
    beta = coefficients.set_index("variable")["coefficient"]
    resid = gasoline["retail"] - fits["linear"].predict(gasoline)[".pred"].values
    exp = {}
    for end, rows in windows:
        e = resid.loc[rows.index]
        exp[end] = {f: 2 * beta[f] ** 2 * rows[f].var(ddof=0)
                    + 2 * beta[f] * np.cov(e, rows[f], ddof=0)[0, 1] for f in ["crack", "stocks"]}
    exp = pd.DataFrame(exp).T
    print("ch73 stocks library", piv["stocks"].round(1).tolist(), "formula", exp["stocks"].round(1).tolist())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    dates = list(piv.index)
    for ax, f in zip(axes, ["crack", "stocks"]):
        g = runs[runs["feature"] == f].groupby("date")["importance"].agg(["mean", "std"]).reindex(dates)
        ax.errorbar(range(len(dates)), g["mean"], yerr=g["std"], fmt="o", color=FEAT_COL[f], capsize=3,
                    label="mean +/- 1 sd over 5 seeds")
        ax.plot(range(len(dates)), piv[f].values, "k^", ms=6, label="library table (seed 42)")
        ax.plot(range(len(dates)), exp[f].values, "--", color=GREY, label="closed-form expectation")
        ax.set_xticks(range(len(dates)))
        ax.set_xticklabels([d.strftime("%Y-%m") for d in dates], rotation=45, ha="right")
        _style(ax, "window end", "permutation importance (rise in MSE, (cents/gal)$^2$)", f"{f}: 8 rolling 12-month windows")
        ax.legend(fontsize=7.5)
    _save(fig, out, "ch73_time_varying_seed_spread.png", written)


# --------------------------------------------------------------------------
# Chapter 74
# --------------------------------------------------------------------------
def build_ch74(S, out, written):
    from py_story import ModelStory, StorySet
    fits, train, test, units = S["fits"], S["train"], S["test"], S["units"]
    held = {}
    for name, f in fits.items():
        s = ModelStory(f.evaluate(test, inplace=False), train, "retail", feature_units=units)
        s.analyze_importance()
        held[name] = s
    hs = StorySet.from_stories(held, target_col="retail")
    grid = hs.compare_importance()
    print("ch74 grid\n", grid.round(3).to_string())
    models = ["boost", "forest", "linear"]
    feats = list(grid.index)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(feats))
    for j, m in enumerate(models):
        ax.bar(x + (j - 1) * 0.26, grid[m].values, 0.26, color=MODEL_COL[m], label=m)
    ax.axhline(0.5, color=RED, ls="--", lw=1.2)
    ax.text(len(feats) - 0.5, 0.52, "default threshold 0.5", color=RED, ha="right", fontsize=8)
    ax.axhline(0.4, color=GREY, ls=":", lw=1.2)
    ax.text(len(feats) - 0.5, 0.35, "threshold 0.4", color=GREY, ha="right", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(feats)
    _style(ax, "input", "importance scaled so each model's top feature is 1",
           "compare_importance(): stocks sits just under the default bar in two of three models")
    ax.legend(fontsize=8)
    _save(fig, out, "ch74_importance_agreement.png", written)

    # in-sample vs held-out R2 and RMSE
    rows = {}
    for name, s in held.items():
        st = s.fit.extract_outputs()[2]
        rows[name] = {sp: st[(st["metric"] == "r_squared") & (st["split"] == sp)]["value"].iloc[0]
                      for sp in ["train", "test"]}
    print("ch74 r2", {k: {a: round(b, 3) for a, b in v.items()} for k, v in rows.items()})
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    ax.bar(x - 0.2, [rows[m]["train"] for m in models], 0.4, color=GREY, label="train split (in-sample)")
    ax.bar(x + 0.2, [rows[m]["test"] for m in models], 0.4, color=PURPLE, label="test split (52 held-out weeks)")
    for xi, m in zip(x, models):
        ax.text(xi - 0.2, rows[m]["train"] + 0.01, f"{rows[m]['train']:.3f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, rows[m]["test"] + 0.01, f"{rows[m]['test']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.12)
    _style(ax, "model", "R$^2$", "The consensus table's headline depends on the split it reads")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, out, "ch74_r2_train_vs_test.png", written)

    # overlaid curves redrawn from compare_relationships traces
    fig_c = hs.compare_relationships(features=["brent", "stocks"])
    gen_s = lambda s: -0.35 * (s - 232.0) + 1.4 * np.clip(222.0 - s, 0, None) ** 1.5  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    seen = {"brent": 0, "stocks": 0}
    for tr in fig_c.data:
        x_, y_ = np.asarray(tr.x, float), np.asarray(tr.y, float)
        feat = "brent" if x_.max() < 100 else "stocks"
        axes[0 if feat == "brent" else 1].plot(x_, y_, lw=2, color=MODEL_COL[tr.name], label=tr.name)
        seen[feat] += 1
    print("ch74 traces per feature", seen)
    xb = np.asarray(fig_c.data[0].x, float)
    axes[0].plot(xb, 2.38 * (xb - xb.mean()), "k--", lw=1.3, label="generator: slope 2.38")
    xs = np.asarray(fig_c.data[3].x, float)
    axes[1].plot(xs, gen_s(xs) - gen_s(xs).mean(), "k--", lw=1.3, label="generator (centred on grid)")
    axes[1].axvline(222, color=RED, ls=":", lw=1)
    _style(axes[0], "Brent ($/bbl)", "centred effect on retail (cents/gal)", "Brent: all three agree on direction")
    _style(axes[1], "US gasoline stocks (million bbl)", "centred effect on retail (cents/gal)",
           "Stocks: only the trees bend toward the premium")
    for a in axes:
        a.legend(fontsize=8)
    _save(fig, out, "ch74_compare_relationships.png", written)


# --------------------------------------------------------------------------
# Chapter 75
# --------------------------------------------------------------------------
def build_ch75(S, out, written):
    from py_story import ModelStory
    fits, train, test, units = S["fits"], S["train"], S["test"], S["units"]
    boost = fits["boost"].evaluate(test, inplace=False)
    story = ModelStory(boost, train, "retail", feature_units=units)
    story.analyze_importance()
    desk = ModelStory(boost, train, "retail", feature_units=units,
                      domain_knowledge={"stocks": "Inventory cover sets the prompt premium (desk view)"})
    desk.analyze_importance()
    c0, c1 = story.distinguish_causal_predictive(), desk.distinguish_causal_predictive()
    print("ch75", c0[["feature", "causal_evidence"]].values.tolist(), c1[["feature", "causal_evidence", "causal_strength"]].values.tolist())
    col = {"none": GREY, "moderate": ORANGE, "strong": GREEN}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, c, ttl in [(axes[0], c0, "Story with no domain_knowledge"),
                       (axes[1], c1, "Same fit, one line of domain_knowledge for stocks")]:
        c = c.set_index("feature").loc[story.analyze_importance()["feature"]]
        imp = story.analyze_importance().set_index("feature")["importance"].reindex(c.index)
        ax.barh(range(len(c)), imp.values, color=[col[e] for e in c["causal_evidence"]])
        for i, (f, e) in enumerate(zip(c.index, c["causal_evidence"])):
            ax.text(imp.iloc[i] + 0.01, i, f"{imp.iloc[i]:.2f}  ({e})", va="center", fontsize=8)
        ax.set_yticks(range(len(c)))
        ax.set_yticklabels(c.index)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.95)
        _style(ax, "permutation importance", "", ttl)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in ["none", "moderate"]]
    axes[1].legend(handles, ["causal_evidence: none (predictor only)", "causal_evidence: moderate (label typed in)"],
                   fontsize=8, loc="upper right")
    _save(fig, out, "ch75_causal_label_same_bars.png", written)


BUILDERS = {"70": build_ch70, "71": build_ch71, "72": build_ch72, "73": build_ch73,
            "74": build_ch74, "75": build_ch75}


def build_all(out_dir: Path = DEFAULT_OUT, chapters=None) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    import matplotlib.ticker  # noqa: F401
    S = build_scenario()
    written: list[str] = []
    for ch in (chapters or list(BUILDERS)):
        BUILDERS[ch](S, out_dir, written)
    return written


if __name__ == "__main__":
    args = sys.argv[1:]
    out = Path(args[0]) if args and not args[0].isdigit() else DEFAULT_OUT
    chs = [a for a in args if a.isdigit()] or None
    for name in build_all(out, chs):
        print("wrote", name)
