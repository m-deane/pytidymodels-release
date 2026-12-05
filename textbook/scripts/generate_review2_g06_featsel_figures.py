#!/usr/bin/env python3
"""Figures for the feature selection chapters (review 2, group g06_featsel).

    python textbook/scripts/generate_review2_g06_featsel_figures.py

Every plotted quantity is computed by the py-tidymodels library on seeded
synthetic data; nothing is typed in. Output goes to textbook/textbook/images.
"""
from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
CYC = ay.CYCLE
WRITTEN: list[str] = []


def save(fig, name: str) -> None:
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 0, name
    WRITTEN.append(name)
    print("wrote", name)


def shared_frame() -> pd.DataFrame:
    """The x1..x6 frame used by Chapters 153 to 157 (seed 0, n=300)."""
    rng = np.random.default_rng(0)
    n = 300
    x1, x2, x4, x5, x6 = rng.normal(size=(5, n))
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x1 + rng.normal(scale=0.1, size=n),
                       "x4": x4, "x5": x5, "x6": x6})
    df["y"] = 2 * x1 - 1.5 * x2 + 0.4 * x6 + rng.normal(scale=0.5, size=n)
    return df


def kept(prepped, df) -> list[str]:
    return [c for c in prepped.bake(df).columns if c not in ("y", "date")]


# --------------------------------------------------------------------------- ch25
def fig_ch25_vif():
    from py_recipes import recipe

    rng = np.random.default_rng(42)
    n = 400
    temperature = rng.normal(15, 8, n)
    humidity = rng.uniform(30, 90, n)
    wind_speed = rng.gamma(2.0, 2.0, n)
    price = rng.normal(10, 2, n)
    data = pd.DataFrame({
        "temperature": temperature, "humidity": humidity, "wind_speed": wind_speed,
        "price": price,
        "wind_chill": temperature - 0.7 * wind_speed + rng.normal(scale=0.2, size=n),
        "heat_index": temperature + 0.05 * humidity + rng.normal(scale=0.2, size=n),
        "noise": rng.normal(size=n),
    })
    data["sales"] = (100 + 2.0 * data["temperature"] - 4.0 * data["price"]
                     + 0.3 * data["humidity"] + rng.normal(scale=3.0, size=n))
    prepped = recipe(data, "sales ~ .").step_vif(threshold=5.0, outcome="sales").prep(data)
    step = prepped.prepared_steps[-1]
    scores = pd.Series(step._vif_scores).sort_values()
    removed = set(step._removed_features)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = [ay.AYU_CORAL if c in removed else ay.AYU_TEAL for c in scores.index]
    ax.barh(scores.index, scores.values, color=colors)
    ax.set_xscale("log")
    ax.axvline(5.0, color=ay.AYU_AMBER, lw=1.5, ls="--")
    ax.text(5.4, 0.1, "threshold 5", color=ay.AYU_AMBER, fontsize=9)
    ax.set_xlabel("VIF (log scale)")
    ax.set_title("step_vif: the collinear columns carry the large VIFs")
    save(fig, "ch25_vif_scores.png")


# --------------------------------------------------------------------------- ch33
def fig_ch33_pareto():
    from py_parsnip.models.linear_reg import linear_reg
    from py_recipes.recipe import recipe

    rng = np.random.default_rng(42)
    n = 400
    data = pd.DataFrame(rng.normal(size=(n, 24)), columns=[f"x{i}" for i in range(1, 25)])
    data["x24"] = 0.9 * data["x1"] + rng.normal(scale=0.3, size=n)
    data["price"] = (3 * data["x1"] - 2 * data["x2"] + 1.5 * data["x3"] + data["x4"]
                     + rng.normal(scale=1.0, size=n))
    train = data.iloc[:320]
    rec = recipe(train, "price ~ .").step_select_genetic_algorithm(
        outcome="price", model=linear_reg(), metric="r_squared", maximize=True,
        use_nsga2=True, nsga2_objectives=["performance", "sparsity"],
        population_size=100, generations=200, random_state=42)
    step = rec.prep(train).steps[-1]
    front = np.unique(np.asarray(step._pareto_objectives), axis=0)
    front = front[np.argsort(front[:, 1])]
    r2, nfeat = -front[:, 0], front[:, 1]
    knee = len(step._selected_features)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.step(nfeat, r2, where="post", color=ay.AYU_TEAL, lw=2)
    ax.scatter(nfeat, r2, color=ay.AYU_TEAL, zorder=3)
    k = np.where(nfeat == knee)[0]
    if len(k):
        ax.scatter(nfeat[k], r2[k], s=160, marker="*", color=ay.AYU_AMBER, zorder=4,
                   label=f"knee point ({knee} features)")
    ax.set_xlabel("number of selected features")
    ax.set_ylabel("cross-validated R squared")
    ax.set_title("NSGA-II Pareto front: accuracy against sparsity")
    ax.legend(loc="lower right")
    save(fig, "ch33_nsga2_pareto.png")


# --------------------------------------------------------------------------- ch150
def fig_ch150_families():
    from services.feature_selection_catalogue import load_feature_selection_catalogue

    rows = load_feature_selection_catalogue()
    counts = Counter(r["group"] for r in rows)
    names = list(counts)
    vals = [counts[k] for k in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.barh(names[::-1], vals[::-1], color=CYC[: len(names)][::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.2, i, str(v), va="center", color=ay.AYU_TEXT)
    ax.set_xlabel("selection steps in the family")
    ax.set_title(f"The {sum(vals)} selection steps by dashboard family")
    save(fig, "ch150_family_counts.png")


# --------------------------------------------------------------------------- ch151
def fig_ch151_unsupervised():
    from py_recipes import recipe

    rng = np.random.default_rng(0)
    n = 300
    x1, x2, x4 = rng.normal(size=(3, n))
    df = pd.DataFrame({
        "x1": x1, "x2": x2, "x3": x1 + rng.normal(scale=0.1, size=n), "x4": x4,
        "const": 1.0, "almost_const": (rng.random(n) < 0.01) * 1.0, "x2_twice": 2 * x2,
        "sparse": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),
    })
    df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)
    cols = [c for c in df.columns if c != "y"]
    steps = {
        "step_zv": lambda r: r.step_zv(),
        "step_nzv": lambda r: r.step_nzv(),
        "step_lincomb": lambda r: r.step_lincomb(),
        "step_filter_missing": lambda r: r.step_filter_missing(),
        "step_vif": lambda r: r.step_vif(threshold=5.0, outcome="y"),
    }
    M = np.zeros((len(steps), len(cols)))
    for i, (name, build) in enumerate(steps.items()):
        try:
            k = kept(build(recipe(df.fillna(df.median()) if name == "step_vif" else df, "y ~ .")).prep(
                df.fillna(df.median()) if name == "step_vif" else df), df)
        except Exception as exc:  # report, do not hide
            print("step failed", name, exc)
            k = cols
        M[i] = [1.0 if c in k else 0.0 for c in cols]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    from matplotlib.colors import ListedColormap
    ax.imshow(M, cmap=ListedColormap([ay.AYU_CORAL, ay.AYU_TEAL]), aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(steps)), list(steps))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "kept" if M[i, j] else "dropped", ha="center", va="center",
                    color="white", fontsize=8)
    ax.grid(False)
    ax.set_title("What each unsupervised filter keeps on the Chapter 70 frame")
    save(fig, "ch151_unsupervised_kept.png")


# --------------------------------------------------------------------------- ch152
def fig_ch152_scores():
    from py_recipes.filter_scores import compute_filter_scores

    df = shared_frame()
    names = ["cor_pearson", "aov_fstat", "mutual_info", "imp_rf"]
    table = compute_filter_scores(df, "y", names, options={"imp_rf": {"trees": 200}})
    scaled = table[names].abs() / table[names].abs().max()
    x = np.arange(len(scaled))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for i, nm in enumerate(names):
        ax.bar(x + (i - 1.5) * w, scaled[nm].values, w, label=nm, color=CYC[i])
    ax.set_xticks(x, scaled.index)
    ax.set_ylabel("score as a fraction of the column maximum")
    ax.set_ylim(0, 1.3)
    ax.set_title("Four supervised filters on the shared frame (x3 is a copy of x1)")
    ax.legend(ncol=4, loc="upper right", fontsize=8)
    save(fig, "ch152_filter_scores.png")


# --------------------------------------------------------------------------- ch153
def fig_ch153_importance():
    from py_recipes import recipe

    df = shared_frame()
    runs = {
        "lofo": lambda r: r.step_select_lofo(outcome="y", threshold=0.05, cv_folds=3, random_state=0),
        "block permutation": lambda r: r.step_select_block_permutation(
            outcome="y", n_features_to_select=3, n_repeats=10, random_state=0),
        "fold-aware": lambda r: r.step_select_fold_aware_importance(
            outcome="y", n_features_to_select=3, random_state=0),
    }
    imp = {}
    for name, build in runs.items():
        step = build(recipe(df, "y ~ .")).prep(df).prepared_steps[-1]
        s = pd.Series({k: float(v) for k, v in step._importances.items()})
        imp[name] = s / s.abs().max()
    T = pd.DataFrame(imp)
    x = np.arange(len(T))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for i, nm in enumerate(T.columns):
        ax.bar(x + (i - 1) * w, T[nm].values, w, label=nm, color=CYC[i])
    ax.axhline(0, color=ay.AYU_BORDER, lw=1)
    ax.set_xticks(x, T.index)
    ax.set_ylabel("importance as a fraction of the column maximum")
    ax.set_title("Three importance steps on the shared frame")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "ch153_importance_compare.png")


# --------------------------------------------------------------------------- ch154
def fig_ch154_lasso_path():
    from py_recipes import recipe

    df = shared_frame()
    alphas = np.logspace(-3, 0.5, 40)
    feats = [c for c in df.columns if c != "y"]
    path = []
    for a in alphas:
        step = recipe(df, "y ~ .").step_select_lasso(outcome="y", alpha=float(a)).prep(df).prepared_steps[-1]
        co = dict(zip(step._candidate_columns, step._fitted_model.coef_))
        path.append([co[f] for f in feats])
    path = np.array(path)
    cv_step = recipe(df, "y ~ .").step_select_lasso(outcome="y").prep(df).prepared_steps[-1]
    chosen = getattr(cv_step._fitted_model, "alpha_", None)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for j, f in enumerate(feats):
        ax.plot(alphas, path[:, j], lw=2, label=f, color=CYC[j % len(CYC)])
    ax.set_xscale("log")
    if chosen is not None:
        ax.axvline(chosen, color=ay.AYU_AMBER, ls="--", lw=1.5)
        ax.text(chosen * 1.05, ax.get_ylim()[1] * 0.9, "cross-validated alpha", color=ay.AYU_AMBER, fontsize=9)
    ax.set_xlabel("penalty alpha (log scale)")
    ax.set_ylabel("lasso coefficient")
    ax.set_title("step_select_lasso: coefficients shrink to zero as the penalty grows")
    ax.legend(ncol=3, fontsize=8)
    save(fig, "ch154_lasso_path.png")


# --------------------------------------------------------------------------- ch155
def fig_ch155_lead_lag():
    from py_recipes import recipe

    rng = np.random.default_rng(0)
    n = 240
    driver = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
    df = pd.DataFrame({
        "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
        "driver": driver, "noise": rng.normal(size=n),
        "trend": np.cumsum(rng.normal(size=n)),
        "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
        "y": y,
    })
    lags = np.arange(0, 9)
    ccf = {c: [np.corrcoef(df[c].shift(k).iloc[8:], df["y"].iloc[8:])[0, 1] for k in lags]
           for c in ["driver", "noise", "season"]}
    step = recipe(df, "y ~ .").step_select_granger(outcome="y", max_lag=4).prep(df).prepared_steps[-1]
    pv = pd.Series({k: float(v) for k, v in step._pvalues.items()})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for i, (c, v) in enumerate(ccf.items()):
        axes[0].plot(lags, v, marker="o", lw=2, label=c, color=CYC[i])
    axes[0].axhline(0, color=ay.AYU_BORDER, lw=1)
    axes[0].set_xlabel("lag k (months the column leads y)")
    axes[0].set_ylabel("corr(column[t-k], y[t])")
    axes[0].set_title("Lead-lag correlation: driver peaks at k = 2")
    axes[0].legend(fontsize=8)
    order = pv.sort_values()
    axes[1].barh(order.index[::-1], -np.log10(order.values[::-1].clip(1e-300)), color=CYC[3])
    axes[1].axvline(-np.log10(0.05), color=ay.AYU_AMBER, ls="--", lw=1.5)
    axes[1].set_xlabel("-log10 Granger p-value (dashed: 0.05)")
    axes[1].set_title("step_select_granger(max_lag=4)")
    save(fig, "ch155_lead_lag_granger.png")


# --------------------------------------------------------------------------- ch156
def fig_ch156_sir_hstat():
    from py_recipes import recipe

    df = shared_frame()
    sir = recipe(df, "y ~ .").step_sir(outcome="y").prep(df).prepared_steps[-1]
    P = np.asarray(sir._projection_matrix)
    feats = list(sir._original_columns)
    if P.shape[0] != len(feats):
        P = P.T
    hs = recipe(df, "y ~ .").step_h_stat(outcome="y", top_n=5, random_state=0).prep(df).prepared_steps[-1]
    h = pd.Series({" x ".join(k) if isinstance(k, tuple) else str(k): float(v)
                   for k, v in hs._h_statistics.items()}).sort_values().tail(8)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1, 1.3],
                                                                     "wspace": 0.55})
    vmax = np.abs(P).max()
    im = axes[0].imshow(P, cmap=ay.AYU_DIV, vmin=-vmax, vmax=vmax, aspect="auto")
    axes[0].set_yticks(range(len(feats)), feats)
    axes[0].set_xticks(range(P.shape[1]), [f"SIR_{i + 1}" for i in range(P.shape[1])])
    axes[0].grid(False)
    axes[0].set_title("step_sir: loadings of each direction")
    fig.colorbar(im, ax=axes[0], fraction=0.08)
    axes[1].barh(h.index, h.values, color=CYC[0])
    axes[1].set_xlabel("Friedman H statistic")
    axes[1].set_title("step_h_stat: eight strongest pairs")
    save(fig, "ch156_sir_hstat.png")


# --------------------------------------------------------------------------- ch157
def fig_ch157_votes():
    from py_recipes import recipe
    from py_recipes.steps.filter_supervised import StepFilterAnova, StepFilterRfImportance
    from py_recipes.steps.lasso_selection import StepSelectLasso

    df = shared_frame()
    lasso = StepSelectLasso(outcome="y").prep(df)
    rf = StepFilterRfImportance(outcome="y", top_n=3, random_state=0).prep(df)
    anova = StepFilterAnova(outcome="y", top_n=3).prep(df)
    agg = recipe(df, "y ~ .").step_select_aggregator(
        outcome="y", steps=[lasso, rf, anova], aggregation="voting", min_votes=2).prep(df)
    feats = [c for c in df.columns if c != "y"]
    voters = {"lasso": lasso, "rf importance": rf, "anova": anova}
    M = np.array([[1.0 if c in kept_cols else 0.0 for c in feats]
                  for kept_cols in (set(v.bake(df).columns) for v in voters.values())])
    votes = M.sum(axis=0)
    final = set(kept(agg, df))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.6), gridspec_kw={"height_ratios": [3, 2]},
                                 sharex=True)
    from matplotlib.colors import ListedColormap
    a1.imshow(M, cmap=ListedColormap([ay.AYU_PANEL_HI, ay.AYU_TEAL]), aspect="auto", vmin=0, vmax=1)
    a1.set_yticks(range(len(voters)), list(voters))
    a1.grid(False)
    a1.set_title("step_select_aggregator: each voter's keep, then the vote total")
    a2.bar(feats, votes, color=[ay.AYU_AMBER if f in final else ay.AYU_MUTED for f in feats])
    a2.axhline(2, color=ay.AYU_CORAL, ls="--", lw=1.2)
    a2.set_ylabel("votes (min_votes = 2)")
    save(fig, "ch157_vote_matrix.png")


# --------------------------------------------------------------------------- ch209
def fig_ch209_history():
    from py_parsnip import linear_reg
    from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL
    from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 13)})
    df["y"] = 2.0 * df["x1"] - 1.5 * df["x2"] + 1.0 * df["x3"] + rng.normal(scale=0.5, size=n)

    def cfg(seed):
        return dict(outcome="y", model=linear_reg(), population_size=16, generations=8,
                    cv_folds=3, cv_type="kfold", random_state=seed)

    plain = StepSelectGeneticAlgorithm(**cfg(0)).prep(df)
    rl = StepSelectGeneticRL(ga_config=cfg(0), rl_offline_epochs=5).prep(df)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    hp = [float(v) for v in plain._ga_history]
    ax.plot(range(1, len(hp) + 1), hp, marker="o", lw=2, color=CYC[0], label="plain GA")
    hr = rl._ga_step._ga_history if getattr(rl, "_ga_step", None) is not None else None
    if hr is not None:
        hr = [float(v) for v in hr]
        ax.plot(range(1, len(hr) + 1), hr, marker="s", lw=2, color=CYC[1], label="GA + learned mutation")
    ax.set_xlabel("generation")
    ax.set_ylabel("best fitness (negative RMSE)")
    ax.set_title("Best fitness per generation, plain GA against GA with the policy")
    ax.legend()
    save(fig, "ch209_ga_history.png")


def main() -> None:
    for fn in (fig_ch25_vif, fig_ch33_pareto, fig_ch150_families, fig_ch151_unsupervised,
               fig_ch152_scores, fig_ch153_importance, fig_ch154_lasso_path,
               fig_ch155_lead_lag, fig_ch156_sir_hstat, fig_ch157_votes, fig_ch209_history):
        fn()
    print("done:", len(WRITTEN), "files")


if __name__ == "__main__":
    main()
