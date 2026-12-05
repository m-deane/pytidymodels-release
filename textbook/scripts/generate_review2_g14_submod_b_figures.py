#!/usr/bin/env python3
"""Figures for chapters 181-192 (submodule deep dives, second batch).

    python textbook/scripts/generate_review2_g14_submod_b_figures.py

Every plotted quantity is computed by the py-tidymodels library from seeded
synthetic data (or the bundled refinery margins file), using the same set-ups as
the chapters' printed code.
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

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
C = ay.CYCLE


def save(fig, name):
    fig.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- ch181 story
def ch181():
    from py_parsnip import rand_forest, linear_reg
    from py_workflows import workflow
    from py_story import ModelStory, StorySet

    rng = np.random.default_rng(181)
    n = 300
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                       "temperature": rng.normal(15, 5, n),
                       "promotion": rng.integers(0, 2, n).astype(float),
                       "noise": rng.normal(size=n)})
    df["sales"] = 100 + 4 * df["temperature"] + 25 * df["promotion"] + rng.normal(0, 8, n)
    train, test = df.iloc[:240], df.iloc[240:]
    stories = {}
    for name, spec in {"forest": rand_forest(trees=60, min_n=5).set_engine("sklearn").set_mode("regression"),
                       "linear": linear_reg().set_engine("sklearn")}.items():
        fit = workflow().add_formula("sales ~ temperature + promotion + noise").add_model(spec).fit(train).evaluate(test, inplace=True)
        s = ModelStory(fit, train, target_col="sales")
        s.analyze_importance()
        stories[name] = s
    comp = StorySet.from_stories(stories, target_col="sales").compare_importance()
    feats = list(comp.index)
    x = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, comp["forest"], 0.4, label="random forest", color=C[0])
    ax.bar(x + 0.2, comp["linear"], 0.4, label="linear regression", color=C[1])
    ax.set_xticks(x, feats)
    ax.set_ylabel("importance (scaled to the top feature)")
    ax.set_title("Importance by model: StorySet.compare_importance()")
    ax.legend()
    save(fig, "ch181_story_importance_by_model.png")


# ---------------------------------------------------------------- ch182 mlflow
def ch182():
    import py_mlflow as pm

    rng = np.random.default_rng(182)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    train, test = df.iloc[:150], df.iloc[150:]
    shifted = test.assign(x1=lambda t: t["x1"] + 1.5)
    r = pm.detect_data_drift(train, shifted)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col in zip(axes, ["x1", "x2"]):
        bins = np.linspace(-4, 5, 25)
        ax.hist(train[col], bins=bins, alpha=0.7, color=C[1], label="training", density=True)
        ax.hist(shifted[col], bins=bins, alpha=0.7, color=C[0], label="new data", density=True)
        p = r["drift_scores"][col]["score"]
        flag = "drifted" if col in r["drifted_features"] else "no drift"
        ax.set_title(f"{col}: KS p = {p:.4f} ({flag})")
        ax.set_xlabel(col)
    axes[0].set_ylabel("density")
    axes[0].legend()
    fig.suptitle("detect_data_drift: x1 shifted by +1.5 in the new data", y=1.02)
    fig.tight_layout()
    save(fig, "ch182_drift_histograms.png")


# ---------------------------------------------------------------- ch184 stacks
def ch184():
    from py_parsnip import linear_reg, rand_forest
    from py_rsample import vfold_cv
    from py_workflows import workflow
    from py_tune import fit_resamples
    from py_stacks import stacks

    rng = np.random.default_rng(184)
    n = 240
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] + 2 * np.sin(3 * df["x2"]) + rng.normal(0, 0.7, n)
    train, test = df.iloc[:180], df.iloc[180:]
    formula = "y ~ x1 + x2 + x3"
    specs = {"linear": linear_reg().set_engine("sklearn"),
             "forest": rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")}
    fits = {k: workflow().add_formula(formula).add_model(s).fit(train) for k, s in specs.items()}
    folds = vfold_cv(train, v=5, seed=184)
    oof = {k: fit_resamples(workflow().add_formula(formula).add_model(s), resamples=folds,
                            control={"save_pred": True}).collect_predictions() for k, s in specs.items()}
    st = stacks()
    for k, d in oof.items():
        cand = pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["y"].to_numpy(), ".fold": d[".resample"].to_numpy()})
        st = st.add_candidates(cand, name=k, fitted_models={k: fits[k]})
    blend = st.blend_predictions()
    rm = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
    rows = {k: rm(test["y"], f.predict(test)[".pred"]) for k, f in fits.items()}
    rows["stack"] = rm(test["y"], blend.predict(test)[".pred"])
    pi = blend.predict(test, type="pred_int", alpha=0.1)
    order = np.argsort(pi[".pred"].to_numpy())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.6]})
    a1.bar(list(rows), list(rows.values()), color=[C[1], C[0], C[2]])
    for i, v in enumerate(rows.values()):
        a1.text(i, v + 0.02, f"{v:.3f}", ha="center")
    a1.set_ylabel("held-out RMSE (60 rows)")
    a1.set_title("Members and stack")
    xs = np.arange(len(order))
    a2.fill_between(xs, pi[".pred_lower"].to_numpy()[order], pi[".pred_upper"].to_numpy()[order],
                    color=C[2], alpha=0.3, label="90% interval")
    a2.plot(xs, pi[".pred"].to_numpy()[order], color=C[2], label="stack prediction")
    a2.scatter(xs, test["y"].to_numpy()[order], s=14, color=C[0], label="actual", zorder=3)
    a2.set_xlabel("test rows, sorted by stack prediction")
    a2.set_ylabel("y")
    a2.set_title("Constant-width conformal band on the stack")
    a2.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "ch184_stack_rmse_interval.png")


# ---------------------------------------------------------------- ch185 reconcile
def ch185():
    from py_parsnip import exp_smoothing
    from py_workflows import workflow
    from py_reconcile import HierarchySpec, BottomUp, MinTrace, reconcile

    rng = np.random.default_rng(185)
    T, H = 60, 6
    stores = {"E1": "East", "E2": "East", "W1": "West", "W2": "West"}
    data = pd.DataFrame({"region": list(stores.values()), "store": list(stores), "sales": 1.0})
    spec = HierarchySpec.from_groups(data, levels=["region", "store"])
    dates = pd.date_range("2018-01-01", periods=T + H, freq="MS")
    t = np.arange(T + H)
    bottom = pd.DataFrame({s: 100 + 20 * i + 0.5 * (i + 1) * t + 8 * np.sin(2 * np.pi * t / 12 + i) + rng.normal(0, 4, T + H)
                           for i, s in enumerate(spec.bottom_names)}, index=dates)
    full = pd.DataFrame((spec.S @ bottom.values.T).T, columns=spec.names, index=dates)
    train, test = full.iloc[:T], full.iloc[T:]
    base, resid = {}, {}
    for c in spec.names:
        d = pd.DataFrame({"date": train.index, "y": train[c].values})
        fit = workflow().add_formula("y ~ date").add_model(
            exp_smoothing(seasonal_period=12, trend="additive", season="additive").set_engine("statsmodels")).fit(d)
        base[c] = fit.predict(pd.DataFrame({"date": test.index, "y": test[c].values}))[".pred"].values
        out = fit.extract_outputs()[0]
        resid[c] = out.loc[out["split"] == "train", "residuals"].values
    base, resid = pd.DataFrame(base, index=test.index), pd.DataFrame(resid)
    plan = {"bottom-up": (BottomUp(), None), "MinT wls": (MinTrace("wls"), resid), "MinT shrink": (MinTrace("mint_shrink"), resid)}
    res = {k: reconcile(base, spec, m, residuals=r) for k, (m, r) in plan.items()}

    def level_rmse(f):
        return [float(np.sqrt(((f[list(spec.get_level_names(l))].values - test[list(spec.get_level_names(l))].values) ** 2).mean()))
                for l in spec.levels]

    tab = {"base": level_rmse(base)}
    tab.update({k: level_rmse(r.forecasts) for k, r in res.items()})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    regions = list(spec.get_level_names("region"))
    a1.plot(base.index, base["Total"] - base[regions].sum(axis=1), "o-", color=C[4])
    a1.axhline(0, color=ay.AYU_MUTED, lw=1)
    a1.set_title("Base forecasts: Total minus (East + West)")
    a1.set_ylabel("incoherence gap")
    a1.tick_params(axis="x", rotation=30)
    w = 0.2
    for j, (k, v) in enumerate(tab.items()):
        a2.bar(np.arange(len(spec.levels)) + (j - 1.5) * w, v, w, label=k, color=C[j])
    a2.set_xticks(np.arange(len(spec.levels)), spec.levels)
    a2.set_ylabel("held-out RMSE (6 months)")
    a2.set_title("Error by hierarchy level")
    a2.legend()
    fig.tight_layout()
    save(fig, "ch185_reconcile_gap_rmse.png")


# ---------------------------------------------------------------- ch187 causal
def ch187():
    import py_causal

    rng = np.random.default_rng(0)
    n = 1500
    x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
    y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
    df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
    cov = ["x1", "x2", "x3"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    names, ates, los, his = [], [], [], []
    for m in ["t-learner", "s-learner", "x-learner", "r-learner"]:
        e = py_causal.estimate_ate(df, "y", "t", cov, method=m)
        names.append(m); ates.append(e.ate); los.append(e.ate - e.ate_ci[0]); his.append(e.ate_ci[1] - e.ate)
    a = py_causal.aipw_ate(df, "y", "t", cov)
    names.append("AIPW"); ates.append(a.ate); los.append(a.ate - a.ate_ci[0]); his.append(a.ate_ci[1] - a.ate)
    a1.errorbar(ates, np.arange(len(names)), xerr=[los, his], fmt="o", color=C[0], capsize=4)
    a1.axvline(2.5, color=C[1], ls="--", label="true ATE (2.5)")
    a1.set_yticks(np.arange(len(names)), names)
    a1.set_xlabel("estimated ATE with 95% interval")
    a1.set_title("Five estimators, one data set")
    a1.legend()
    est = py_causal.estimate_cate(df, "y", "t", cov, method="x-learner")
    pos = (x3 > 0)
    bins = np.linspace(est.cate.min(), est.cate.max(), 30)
    a2.hist(est.cate[~pos], bins=bins, alpha=0.7, color=C[1], label="x3 <= 0 (true CATE 2)")
    a2.hist(est.cate[pos], bins=bins, alpha=0.7, color=C[0], label="x3 > 0 (true CATE 3)")
    a2.axvline(2, color=C[1], ls="--"); a2.axvline(3, color=C[0], ls="--")
    a2.set_xlabel("estimated CATE (x-learner)")
    a2.set_title("Estimated effects separate the two true groups")
    a2.legend()
    fig.tight_layout()
    save(fig, "ch187_causal_ate_cate.png")


# ---------------------------------------------------------------- ch188 sensitivity
def ch188():
    import py_parsnip as pp
    from py_workflows import workflow
    import py_sensitivity as ps

    rm = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv", parse_dates=["date"])
    cols = ["brent_cracking_nw_europe", "brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
    df = rm[cols + ["date"]].dropna().sort_values("date").reset_index(drop=True)
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    f = "brent_cracking_nw_europe ~ brent + dubai + wti + es_sider_cracking_med + urals_cracking_nw_europe"
    fit = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)
    pfi = ps.sensitivity(fit, test, method="pfi", n_repeats=5, random_state=0).scores.sort_values("importance")
    pdp = fit.sensitivity(test, method="pdp", variables=["brent"], grid_resolution=20).curves
    ale = ps.sensitivity(fit, test, method="ale", variables=["brent"], grid_resolution=8).curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.barh(pfi["feature"], pfi["importance"], xerr=pfi["importance_std"], color=C[0], ecolor=ay.AYU_MUTED)
    a1.set_xlabel("permutation importance (rise in error)")
    a1.set_title("PFI on the held-out rows")
    a2.plot(pdp["feature_value"], pdp["effect"], color=C[1], label="partial dependence")
    a2.plot(ale["feature_value"], ale["effect"], "o-", color=C[2], label="ALE (centred)")
    a2.set_xlabel("brent")
    a2.set_ylabel("effect on the prediction")
    a2.set_title("Effect curve for brent")
    a2.legend()
    fig.tight_layout()
    save(fig, "ch188_sensitivity_pfi_pdp.png")


# ---------------------------------------------------------------- ch189 optimize
def ch189():
    import py_parsnip as pp
    from py_workflows import workflow
    import py_optimize as po

    rm = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv", parse_dates=["date"])
    alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
    train = alg.iloc[:-6]
    f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
    lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
    base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
    levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}
    r1 = po.optimize_inputs(lin, base, levers, seed=1)
    cap = {"coef": {"es_sider_cracking_med": 1.0, "urals_cracking_nw_europe": 1.0}, "ub": 15.0}
    r2 = po.optimize_inputs(lin, base, levers, constraints=cap, seed=1)
    r3 = po.optimize_inputs(lin, base, levers, objective="minimize", seed=1)
    runs = {"maximise": r1, "maximise, capped sum": r2, "minimise": r3}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, v in zip(axes, levers):
        lo, hi = levers[v]
        ax.axhspan(lo, hi, color=ay.AYU_PANEL_HI, alpha=0.8, label="allowed range")
        ax.axhline(base[v], color=C[3], ls="--", label="baseline")
        ax.scatter(list(runs), [r.best_inputs[v] for r in runs.values()], s=70, color=C[0], zorder=3, label="recommended")
        ax.set_title(v)
        ax.set_ylabel("input value")
        ax.tick_params(axis="x", rotation=15)
    axes[0].legend(loc="center right")
    fig.suptitle("optimize_inputs on a linear model: where each run puts the two levers", y=1.02)
    fig.tight_layout()
    save(fig, "ch189_optimize_levers.png")


if __name__ == "__main__":
    for fn in (ch181, ch182, ch184, ch185, ch187, ch188, ch189):
        fn()
