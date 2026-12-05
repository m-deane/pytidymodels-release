#!/usr/bin/env python3
"""Figures added in the second textbook review, group g01_foundations.

    python textbook/scripts/generate_review2_g01_foundations_figures.py

Chapters covered (file numbers): 04, 05, 06, 16, 17, 46, 98. Every figure is
drawn from seeded synthetic data or the bundled gas-demand CSV, and the plotted
quantities come from the py-tidymodels library wherever the technique is a
library feature (splits, recipes, workflows, fitted models).
"""
from __future__ import annotations

import itertools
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
GAS_CSV = REPO / "_md" / "__data" / "european_gas_demand_weather_data.csv"
BLUE, AMBER, TEAL, CORAL, GREEN, PURPLE = (
    ay.AYU_BLUE, ay.AYU_AMBER, ay.AYU_TEAL, ay.AYU_CORAL, ay.AYU_GREEN, ay.AYU_PURPLE,
)
CREATED: list[str] = []


def save(fig, name: str) -> None:
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 0, name
    CREATED.append(name)
    print("wrote", name)


def load_gas() -> pd.DataFrame:
    return pd.read_csv(GAS_CSV, parse_dates=["date"])


def germany() -> pd.DataFrame:
    gas = load_gas()
    return gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- ch04
def ch04_figures() -> None:
    from py_rsample.initial_split import initial_time_split

    gas = load_gas()
    de = germany()
    split = initial_time_split(de, prop=0.8)
    cut = split.testing()["date"].min()

    # 1. Daily series, rolling mean and the chronological test window
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(de["date"], de["gas_demand"], color=BLUE, lw=0.5, alpha=0.6, label="daily demand")
    ax.plot(de["date"], de["gas_demand"].rolling(30, center=True).mean(), color=AMBER, lw=1.6,
            label="30-day mean")
    ax.axvspan(cut, de["date"].max(), color=CORAL, alpha=0.15, label="test window (last 20%)")
    ax.set_ylabel("gas demand")
    ax.set_title("Germany, daily gas demand")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    save(fig, "ch04_germany_demand_series.png")

    # 2. Month profile
    de = de.assign(month=de["date"].dt.month)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    data = [g["gas_demand"].values for _, g in de.groupby("month")]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, medianprops=dict(color=AMBER))
    for box in bp["boxes"]:
        box.set(facecolor=ay.AYU_PANEL_HI, edgecolor=BLUE)
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlabel("month")
    ax.set_ylabel("gas demand")
    ax.set_title("Demand by calendar month, Germany")
    save(fig, "ch04_demand_by_month.png")

    # 3. Demand against temperature with binned means
    bins = pd.cut(de["temperature"], [-20, 0, 5, 10, 15, 20, 25, 40])
    binned = de.groupby(bins, observed=True).agg(t=("temperature", "mean"), d=("gas_demand", "mean"))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.scatter(de["temperature"], de["gas_demand"], s=4, color=BLUE, alpha=0.3)
    ax.plot(binned["t"], binned["d"], color=AMBER, lw=2, marker="o", label="mean per temperature bin")
    ax.set_xlabel("temperature")
    ax.set_ylabel("gas demand")
    ax.set_title("Demand falls with temperature, then flattens")
    ax.legend(fontsize=8)
    save(fig, "ch04_demand_vs_temperature.png")

    # 4. Raw vs log distribution
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    raw, logd = de["gas_demand"], np.log(de["gas_demand"])
    axes[0].hist(raw, bins=50, color=BLUE, alpha=0.85)
    axes[0].set_title(f"gas_demand, skew {raw.skew():.2f}")
    axes[1].hist(logd, bins=50, color=TEAL, alpha=0.85)
    axes[1].set_title(f"log(gas_demand), skew {logd.skew():.2f}")
    for ax in axes:
        ax.set_ylabel("days")
    save(fig, "ch04_demand_distribution.png")

    # 5. Per-country temperature / demand correlation
    corr = gas.groupby("country").apply(
        lambda g: g["temperature"].corr(g["gas_demand"]), include_groups=False).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = [CORAL if c == "Germany" else BLUE for c in corr.index]
    ax.barh(corr.index, corr.values, color=colors)
    ax.set_xlabel("correlation of temperature with gas demand")
    ax.set_title("Same sign in every country, very different strength")
    save(fig, "ch04_country_temperature_correlation.png")


# --------------------------------------------------------------------------- ch05
def ch05_figures() -> None:
    from py_rsample import time_series_cv, vfold_cv

    de = germany()
    de = de[de["date"] < "2017-01-01"].reset_index(drop=True)  # 4 years keep the picture readable
    n = len(de)
    pos = pd.Series(np.arange(n), index=de["date"])  # row position of each date
    ts = time_series_cv(de, date_column="date", initial="730 days", assess="90 days",
                        skip="120 days", cumulative=True)
    vf = vfold_cv(de, v=5, seed=42)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, folds, title in ((axes[0], ts.splits, "time_series_cv: rolling origin"),
                             (axes[1], vf.splits, "vfold_cv: shuffled folds")):
        for i, s in enumerate(folds):
            a_idx = pos.loc[s.analysis()["date"]].to_numpy()
            b_idx = pos.loc[s.assessment()["date"]].to_numpy()
            ax.scatter(a_idx, np.full(len(a_idx), i), s=60, marker="|", color=BLUE, linewidths=0.6)
            ax.scatter(b_idx, np.full(len(b_idx), i), s=60, marker="|", color=AMBER, linewidths=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("row in time order")
        ax.set_yticks(range(len(folds)))
        ax.set_yticklabels([f"fold {i + 1}" for i in range(len(folds))])
        ax.invert_yaxis()
    axes[0].set_xlim(0, n)
    handles = [plt.Line2D([], [], color=BLUE, marker="|", ls="", label="analysis (fit)"),
               plt.Line2D([], [], color=AMBER, marker="|", ls="", label="assessment (score)")]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8)
    save(fig, "ch05_resampling_fold_layout.png")


# --------------------------------------------------------------------------- ch06
def ch06_figures() -> None:
    from py_parsnip.models.boost_tree import boost_tree
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.null_model import null_model
    from py_parsnip.models.rand_forest import rand_forest
    from py_rsample.initial_split import initial_time_split

    de = germany()
    de["month"] = de["date"].dt.month.astype(int)
    split = initial_time_split(de, prop=0.8)
    train, test = split.training(), split.testing()
    formula = "gas_demand ~ temperature + wind_speed + month"

    specs = {
        "null_model": null_model(),
        "linear_reg": linear_reg(),
        "ridge (0.1)": linear_reg(penalty=0.1, mixture=0.0),
        "rand_forest": rand_forest(trees=100),
        "boost_tree": boost_tree(trees=100),
    }
    rows = []
    for name, spec in specs.items():
        fit = spec.fit(train, formula).evaluate(test)
        stats = fit.extract_outputs()[2]
        val = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]["value"].iloc[0]
        rows.append((name, float(val)))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names, vals = zip(*rows)
    ax.bar(names, vals, color=[ay.AYU_MUTED, BLUE, BLUE, TEAL, AMBER])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("test RMSE (lower is better)")
    ax.set_title("Same formula, same split, five specs")
    plt.setp(ax.get_xticklabels(), rotation=15)
    save(fig, "ch06_gas_model_comparison.png")

    # Regularisation paths: standardised features, penalty grid, three mixtures
    feat = de.copy()
    doy = feat["date"].dt.dayofyear
    feat["temp_sq"] = feat["temperature"] ** 2
    feat["temp_x_wind"] = feat["temperature"] * feat["wind_speed"]
    feat["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feat["noise_a"] = np.random.default_rng(42).normal(size=len(feat))
    feat["noise_b"] = np.random.default_rng(43).normal(size=len(feat))
    cols = ["temperature", "wind_speed", "temp_sq", "temp_x_wind", "season_sin", "season_cos",
            "noise_a", "noise_b"]
    tr = feat.iloc[: len(train)].copy()
    mu, sd = tr[cols].mean(), tr[cols].std()
    tr[cols] = (tr[cols] - mu) / sd
    tr["gas_demand"] = tr["gas_demand"] / 1000.0
    f = "gas_demand ~ " + " + ".join(cols)
    penalties = np.logspace(-2, 4, 16)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    palette = ay.CYCLE + [ay.AYU_MUTED, ay.AYU_TEXT]
    for ax, (mix, title) in zip(axes, ((0.0, "Ridge (mixture 0)"), (0.5, "ElasticNet (mixture 0.5)"),
                                       (1.0, "Lasso (mixture 1)"))):
        paths = {c: [] for c in cols}
        for p in penalties:
            coef = linear_reg(penalty=float(p), mixture=mix).fit(tr, f).extract_outputs()[1]
            coef = coef.set_index("variable")["coefficient"]
            for c in cols:
                paths[c].append(float(coef.get(c, 0.0)))
        for color, c in zip(palette, cols):
            ax.plot(penalties, paths[c], color=color, lw=1.6, label=c)
        ax.set_xscale("log")
        ax.set_xlabel("penalty")
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color=ay.AYU_BORDER, lw=0.8)
    axes[0].set_ylabel("coefficient (standardised features)")
    axes[2].legend(fontsize=7, loc="upper right")
    save(fig, "ch06_gas_regularization_paths.png")


# --------------------------------------------------------------------------- ch16
def ch16_figures() -> None:
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.rand_forest import rand_forest
    from py_recipes.recipe import recipe
    from py_recipes.selectors import all_numeric_predictors
    from py_rsample.vfold_cv import vfold_cv
    from py_workflowsets.workflowset import WorkflowSet
    from py_yardstick.metrics import metric_set, rmse

    rng = np.random.default_rng(42)
    n = 400
    latent = rng.normal(size=(n, 3))
    load = rng.normal(size=(3, 8))
    X = latent @ load + rng.normal(scale=0.5, size=(n, 8))
    data = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 9)])
    data["y"] = 3 * latent[:, 0] - 2 * latent[:, 1] + rng.normal(scale=1.0, size=n)

    def rec_for(step):
        r = recipe(data, "y ~ .")
        if step is None:
            return r
        r = r.step_normalize(all_numeric_predictors())
        return step(r)

    recs = {
        "raw": rec_for(None),
        "pca": rec_for(lambda r: r.step_pca(all_numeric_predictors(), num_comp=5)),
        "pls": rec_for(lambda r: r.step_pls(all_numeric_predictors(), outcome="y", num_comp=5)),
        "ica": rec_for(lambda r: r.step_ica(all_numeric_predictors(), num_comp=5)),
    }
    wf_set = WorkflowSet.from_cross(recipes=recs, models={"lr": linear_reg(), "rf": rand_forest()})
    folds = vfold_cv(data, v=5, seed=42)
    res = wf_set.fit_resamples(folds, metrics=metric_set(rmse))
    ranked = res.rank_results("rmse")
    ranked["prep"] = ranked["wflow_id"].str.split("_").str[0]
    ranked["model"] = ranked["wflow_id"].str.split("_").str[1]
    print(ranked[["wflow_id", "rmse_mean", "rmse_std"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    preps = ["raw", "pca", "pls", "ica"]
    x = np.arange(len(preps))
    for k, (model, color) in enumerate((("lr", BLUE), ("rf", AMBER))):
        sub = ranked[ranked["model"] == model].set_index("prep").loc[preps]
        ax.bar(x + (k - 0.5) * 0.38, sub["rmse_mean"], 0.38, yerr=sub["rmse_std"], color=color,
               label={"lr": "linear_reg", "rf": "rand_forest"}[model], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(preps)
    ax.set_ylabel("5-fold RMSE (mean, error bar = std)")
    ax.set_title("Reduction method by model, synthetic 8-predictor frame")
    ax.legend(fontsize=8)
    save(fig, "ch16_real_method_rmse.png")


# --------------------------------------------------------------------------- ch17
def ch17_figures() -> None:
    from py_recipes.recipe import recipe

    rng = np.random.default_rng(42)
    n = 200
    # the same draws, in the same order, as the chapter's `data` frame
    rng.choice(["red", "blue", "green"], n)
    rng.choice(["small", "medium", "large"], n)
    rng.normal(65, 12, n)
    rng.normal(0, 3, n)
    cities = ["NYC", "LA", "Chicago", "Boston", "Austin"] + [f"Town{i:02d}" for i in range(15)]
    p = np.array([0.30, 0.25, 0.20, 0.10, 0.04] + [0.11 / 15] * 15)
    p /= p.sum()
    shops = pd.DataFrame({
        "city": rng.choice(cities, n, p=p),
        "product_type": rng.choice(["A", "B", "C"], n),
        "region": rng.choice(["north", "south", "east", "west"], n),
    })
    shops["y"] = 20 + rng.normal(0, 5, n)

    baked = recipe(shops, "y ~ city + product_type").step_other(["city"], threshold=0.05).prep(shops).bake(shops)
    kept = set(baked["city"].unique()) - {"other"}
    freq = shops["city"].value_counts(normalize=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    colors = [BLUE if c in kept else CORAL for c in freq.index]
    ax.bar(freq.index, freq.values, color=colors)
    ax.axhline(0.05, color=AMBER, ls="--", lw=1.4, label="threshold = 0.05")
    ax.set_ylabel("share of rows")
    ax.set_title("City levels: blue stay, red are pooled into 'other' by step_other")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    save(fig, "ch17_step_other_collapse.png")


# --------------------------------------------------------------------------- ch46
def ch46_figures() -> None:
    from py_parsnip import rand_forest
    from py_rsample import initial_split, testing, training, vfold_cv
    from py_workflows import workflow
    from py_yardstick.metrics import f_meas

    np.random.seed(3)
    n = 200
    x1 = np.random.uniform(0, 10, n)
    x2 = np.random.uniform(-5, 5, n)
    prob = 1 / (1 + np.exp(-(0.8 * x1 - 1.2 * x2 - 4)))
    label = np.where(np.random.rand(n) < prob, "churn", "stay")
    df = pd.DataFrame({"label": label, "x1": x1, "x2": x2})
    split = initial_split(df, prop=0.8)
    train, _ = training(split), testing(split)

    folds = vfold_cv(train, v=5, seed=42)
    trees_grid, min_n_grid = [50, 150, 300], [2, 10, 20]
    scores = np.zeros((len(min_n_grid), len(trees_grid)))
    for (j, trees), (i, min_n) in itertools.product(enumerate(trees_grid), enumerate(min_n_grid)):
        spec = rand_forest(trees=trees, min_n=min_n).set_mode("classification")
        wf = workflow().add_formula("label ~ x1 + x2").add_model(spec)
        vals = []
        for s in folds.splits:
            fit = wf.fit(s.analysis())
            held = s.assessment()
            pred = fit.predict(held, type="class")[".pred_class"]
            vals.append(f_meas(held["label"], pred, positive_class="churn")["value"].iloc[0])
        scores[i, j] = np.mean(vals)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    im = ax.imshow(scores, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(trees_grid)))
    ax.set_xticklabels(trees_grid)
    ax.set_yticks(range(len(min_n_grid)))
    ax.set_yticklabels(min_n_grid)
    ax.set_xlabel("trees")
    ax.set_ylabel("min_n")
    ax.set_title("Mean f_meas over 5 folds")
    for i, j in itertools.product(range(len(min_n_grid)), range(len(trees_grid))):
        ax.text(j, i, f"{scores[i, j]:.3f}", ha="center", va="center", color="white", fontsize=9)
    best = np.unravel_index(scores.argmax(), scores.shape)
    ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, ec=AMBER, lw=2.5))
    fig.colorbar(im, ax=ax, label="f_meas")
    save(fig, "ch46_f_meas_grid.png")


# --------------------------------------------------------------------------- ch98
def ch98_figures() -> None:
    from py_recipes import recipe

    block_rng = np.random.default_rng(7)
    n = 300
    f1, f2 = block_rng.normal(size=n), block_rng.normal(size=n)
    blocks = pd.DataFrame(
        {f"a{i}": f1 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
        | {f"b{i}": f2 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
    )
    blocks["y"] = 2 * f1 - f2 + block_rng.normal(scale=0.5, size=n)
    sparse_step = recipe("y ~ .").step_pca_sparse(num_comp=2).prep(blocks).prepared_steps[0]
    dense_step = recipe("y ~ .").step_pca(num_comp=2).prep(blocks).prepared_steps[0]
    load = pd.DataFrame(
        np.vstack([sparse_step.pca.components_, dense_step.pca.components_]).T,
        index=sparse_step.columns, columns=["SPC1", "SPC2", "PC1", "PC2"])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    im = ax.imshow(load.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(load.columns)
    ax.set_yticks(range(len(load)))
    ax.set_yticklabels(load.index)
    for i, j in itertools.product(range(len(load)), range(4)):
        ax.text(j, i, f"{load.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="black" if abs(load.values[i, j]) < 0.45 else "white")
    ax.axvline(1.5, color=ay.AYU_TEXT, lw=1.2)
    ax.set_title("Loadings: sparse PCA (left) vs PCA (right)")
    fig.colorbar(im, ax=ax, label="loading")
    save(fig, "ch98_sparse_vs_dense_loadings.png")


if __name__ == "__main__":
    for fn in (ch04_figures, ch05_figures, ch06_figures, ch16_figures, ch17_figures,
               ch46_figures, ch98_figures):
        fn()
    print(f"done: {len(CREATED)} figures")
