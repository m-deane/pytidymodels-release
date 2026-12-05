#!/usr/bin/env python3
"""Figures for the explain chapters (144, 130, 147).

    python textbook/scripts/generate_review2_g05_explain_figures.py

Every plotted number comes from the py-tidymodels library on seeded synthetic data.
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
FEATURES = ["x1", "x2", "x3", "x4"]


def simulated():
    rng = np.random.default_rng(7)
    n = 1200
    x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
    y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
    return df.iloc[:900], df.iloc[900:]


def fig_ch144_four_ways():
    from py_parsnip import linear_reg, rand_forest

    train, test = simulated()
    formula = "y ~ x1 + x2 + x3 + x4"
    lin = linear_reg().fit(train, formula).evaluate(test)
    rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, formula).evaluate(test)
    coefs = lin.extract_outputs()[1].set_index("variable")["coefficient"]
    std_coef = (coefs.drop("Intercept") * train[FEATURES].std()).abs()
    native = rf.extract_outputs()[1].set_index("variable")["coefficient"]
    pfi = rf.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1).scores.set_index("feature")["importance"]
    shap = rf.explain(test).groupby("variable")["abs_shap"].mean()
    table = pd.DataFrame(
        {
            "linear: |slope| x sd": std_coef,
            "forest: native impurity": native,
            "forest: permutation": pfi.clip(lower=0),
            "forest: mean |SHAP|": shap,
        }
    ).loc[FEATURES]
    share = table / table.sum()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.2
    for i, col in enumerate(share.columns):
        ax.bar(np.arange(4) + (i - 1.5) * w, share[col], w, label=col, color=ay.CYCLE[i])
    ax.set_xticks(range(4), FEATURES)
    ax.set_ylabel("share of the method's total")
    ax.set_title("Four importance scores, each scaled to sum to 1")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(IMAGES / "ch144_importance_four_ways.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ch130_signed_shap():
    from py_parsnip import decision_tree
    from py_interpret.shap_engine import ShapEngine

    rng = np.random.default_rng(1)
    x1 = rng.normal(size=60)
    x2 = rng.normal(size=60)
    df = pd.DataFrame({"y": ((x1 + 0.2 * x2) > 0).astype(int), "x1": x1, "x2": x2})
    fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, "y ~ x1 + x2")
    sdf = ShapEngine.explain(fit, df)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, var, c in zip(axes, ["x1", "x2"], [ay.CYCLE[0], ay.CYCLE[1]]):
        d = sdf[sdf["variable"] == var]
        ax.scatter(d["feature_value"], d["shap_value"], s=22, color=c)
        ax.axhline(0, color=ay.AYU_MUTED, lw=1, ls="--")
        ax.set_xlabel(f"{var} value")
        ax.set_title(f"SHAP of {var}")
    axes[0].set_ylabel("SHAP value (change in P(y = 1))")
    fig.savefig(IMAGES / "ch130_tree_signed_shap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ch147_story_curves():
    from py_parsnip import rand_forest
    from py_story import ModelStory

    train, test = simulated()
    fit = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4").evaluate(test)
    story = ModelStory(fit, test, target_col="y")
    story.analyze_importance()
    story.analyze_relationships(method="pdp", grid_resolution=20)
    rel = story.relationships_to_dataframe()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, var, c in zip(axes, FEATURES, ay.CYCLE):
        d = rel[rel["feature"] == var].sort_values("feature_value")
        ax.plot(d["feature_value"], d["effect"], color=c, lw=2)
        ax.axhline(0, color=ay.AYU_MUTED, lw=0.8, ls="--")
        ax.set_title(f"{var}: {d['relationship_type'].iloc[0]}", fontsize=10)
        ax.set_xlabel(var)
    axes[0].set_ylabel("centred partial effect on y")
    fig.savefig(IMAGES / "ch147_story_relationship_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_ch144_four_ways()
    fig_ch130_signed_shap()
    fig_ch147_story_curves()
    for n in ["ch144_importance_four_ways.png", "ch130_tree_signed_shap.png", "ch147_story_relationship_curves.png"]:
        assert (IMAGES / n).exists(), n
        print("wrote", n)
