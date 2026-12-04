#!/usr/bin/env python3
"""Regenerate the Chapter 85 figures (diagnostic plots and residual tests).

    python textbook/scripts/generate_ch85_diagnostics_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is computed from the
chapter's own seeded data with the real py_visualize / py_parsnip code. The
py_visualize functions return plotly figures and kaleido is not required here:
each one is redrawn in matplotlib from the figure's own trace data
(fig.data[i].x / .y).
"""

from __future__ import annotations

import sys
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

from py_parsnip import glm, linear_reg  # noqa: E402
from py_parsnip.utils.heteroscedasticity import heteroscedasticity_tests  # noqa: E402
from py_parsnip.utils.influence import influence_outliers  # noqa: E402
from py_visualize.parity_plots import (  # noqa: E402
    plot_prediction,
    plot_residual_boxplot,
    plot_residual_density,
    plot_residual_lag1,
)

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
C_HOMO, C_HET, C_REF = "#2a7f62", "#c0582b", "#555555"
DPI = 150


def make_data():
    rng = np.random.default_rng(85)
    n = 160
    x = np.sort(rng.uniform(1, 10, n))
    e = rng.normal(size=n)
    homo = pd.DataFrame({"x": x, "y": 3 + 2 * x + 1.8 * e})
    hetero = pd.DataFrame({"x": x, "y": 3 + 2 * x + 0.5 * x * e})
    fits = {
        "homoscedastic": linear_reg().set_engine("statsmodels").fit(homo, "y ~ x"),
        "heteroscedastic": linear_reg().set_engine("statsmodels").fit(hetero, "y ~ x"),
    }
    return homo, hetero, fits


COLORS = {"homoscedastic": C_HOMO, "heteroscedastic": C_HET}


def fig_parity_lag1(fits):
    fig, ax = plt.subplots(2, 2, figsize=(10, 8.4))
    for j, (name, f) in enumerate(fits.items()):
        p = plot_prediction(f)
        pts, ref = p.data[0], p.data[1]
        a = ax[0, j]
        a.scatter(pts.x, pts.y, s=14, color=COLORS[name], alpha=0.75, label=pts.name)
        a.plot(ref.x, ref.y, "--", color=C_REF, label=ref.name)
        a.set_title(f"plot_prediction: {name}")
        a.set_xlabel("Observed y")
        a.set_ylabel("Predicted y")
        a.legend(loc="upper left")
        a.grid(alpha=0.25)
        q = plot_residual_lag1(f)
        pts, line = q.data[0], q.data[1]
        a = ax[1, j]
        a.scatter(pts.x, pts.y, s=14, color=COLORS[name], alpha=0.75, label=pts.name)
        a.plot(line.x, line.y, "--", color=C_REF, label=line.name)
        a.set_title(f"plot_residual_lag1: {name}\n({q.layout.title.text.split('(')[-1].rstrip(')')})")
        a.set_xlabel("Residual at t-1 (y units)")
        a.set_ylabel("Residual at t (y units)")
        a.legend(loc="upper left")
        a.grid(alpha=0.25)
    fig.suptitle("Same slope, different scatter: parity and lag-1 residual plots", y=0.995)
    fig.tight_layout()
    return fig


def fig_box_density(fits):
    bx = plot_residual_boxplot(fits)
    kd = plot_residual_density(fits)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    data = [t.y for t in bx.data]
    names = [t.name for t in bx.data]
    bp = a.boxplot(data, tick_labels=names, showmeans=True, patch_artist=True)
    for patch, nm in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS[nm])
        patch.set_alpha(0.6)
    a.set_title("plot_residual_boxplot: absolute residuals")
    a.set_xlabel("Model")
    a.set_ylabel("|Residual| (y units)")
    a.grid(alpha=0.25, axis="y")
    for t in kd.data:
        b.plot(t.x, t.y, color=COLORS[t.name], label=t.name)
        b.fill_between(t.x, 0, t.y, color=COLORS[t.name], alpha=0.35)
    b.set_title("plot_residual_density: residuals")
    b.set_xlabel("Residual (y units)")
    b.set_ylabel("Density")
    b.legend()
    b.grid(alpha=0.25)
    fig.suptitle("Same fitted line, different residual spread", y=1.0)
    fig.tight_layout()
    return fig


def fig_tests(homo, hetero, fits):
    n = len(homo)
    tests = {}
    for name, d in [("homoscedastic", homo), ("heteroscedastic", hetero)]:
        res = fits[name].extract_outputs()[0]["residuals"].to_numpy()
        X = np.column_stack([np.ones(n), d["x"]])
        tests[name] = heteroscedasticity_tests(res, X, endog=d["y"])
    perm = np.random.default_rng(1).permutation(n)
    shuf = hetero.iloc[perm].reset_index(drop=True)
    r2 = linear_reg().set_engine("statsmodels").fit(shuf, "y ~ x").extract_outputs()[0]
    gq_shuf = heteroscedasticity_tests(
        r2["residuals"].to_numpy(),
        np.column_stack([np.ones(n), shuf["x"]]),
        endog=shuf["y"],
        tests=["goldfeld_quandt"],
    )

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7))
    a = ax[0]
    for name, d in [("homoscedastic", homo), ("heteroscedastic", hetero)]:
        r = np.abs(fits[name].extract_outputs()[0]["residuals"].to_numpy())
        a.scatter(d["x"], r, s=12, color=COLORS[name], alpha=0.7, label=name)
        s, i = np.polyfit(d["x"], r, 1)
        a.plot(d["x"], i + s * d["x"], color=COLORS[name], lw=2)
    a.set_title("What the tests look for: |residual| against x")
    a.set_xlabel("x (predictor units)")
    a.set_ylabel("|Residual| (y units)")
    a.legend()
    a.grid(alpha=0.25)

    a = ax[1]
    names = ["breusch_pagan", "white", "goldfeld_quandt"]
    w = 0.38
    xs = np.arange(3)
    for k, name in enumerate(["homoscedastic", "heteroscedastic"]):
        p = tests[name].set_index("test").loc[names, "p_value"].to_numpy()
        a.bar(xs + (k - 0.5) * w, -np.log10(p), w, color=COLORS[name], label=name)
    a.axhline(-np.log10(0.05), color=C_REF, ls="--", label="p = 0.05")
    a.set_xticks(xs)
    a.set_xticklabels(["Breusch-Pagan", "White", "Goldfeld-Quandt"])
    a.set_ylabel("-log10(p-value)  (higher = stronger evidence)")
    a.set_title("heteroscedasticity_tests: three tests, two fits")
    a.legend()
    a.grid(alpha=0.25, axis="y")

    a = ax[2]
    ps = [
        float(tests["heteroscedastic"].set_index("test").loc["goldfeld_quandt", "p_value"]),
        float(gq_shuf["p_value"].iloc[0]),
    ]
    a.bar([0, 1], -np.log10(ps), 0.55, color=[C_HET, "#b9a79b"])
    a.axhline(-np.log10(0.05), color=C_REF, ls="--", label="p = 0.05")
    a.set_xticks([0, 1])
    a.set_xticklabels(["rows sorted by x", "rows shuffled"])
    a.set_ylabel("-log10(p-value)")
    a.set_title("Goldfeld-Quandt reads rows in the order given")
    a.legend()
    a.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    return fig


def fig_influence(hetero):
    g = glm(family="gaussian").set_engine("statsmodels").fit(hetero, "y ~ x")
    o = g.extract_outputs()[0]
    n = len(o)
    flagged = influence_outliers(g)
    fl = np.zeros(n, dtype=bool)
    fl[flagged.index.to_numpy()] = True
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7))
    a = ax[0]
    x = hetero["x"].to_numpy()
    a.scatter(x[~fl], o["student_resid"][~fl], s=14, color=C_HOMO, alpha=0.7, label="not flagged")
    a.scatter(x[fl], o["student_resid"][fl], s=14 + 900 * o["cooks_d"][fl], color=C_HET,
              alpha=0.8, label="flagged (size = Cook's D)")
    a.axhline(3, color=C_REF, ls="--")
    a.axhline(-3, color=C_REF, ls="--", label="|student_resid| = 3")
    a.set_title("glm (gaussian): studentized residual against x")
    a.set_xlabel("x (predictor units)")
    a.set_ylabel("Externally studentized residual")
    a.legend(loc="lower left")
    a.grid(alpha=0.25)
    a = ax[1]
    a.vlines(np.arange(n), 0, o["cooks_d"], color=C_HOMO, lw=1)
    a.vlines(np.where(fl)[0], 0, o["cooks_d"][fl], color=C_HET, lw=1.6)
    a.axhline(4 / n, color=C_REF, ls="--", label="4/n = 0.025")
    a.set_title("Cook's distance by training row")
    a.set_xlabel("Training row (sorted by x)")
    a.set_ylabel("Cook's distance")
    a.legend(loc="upper left")
    a.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build(out_dir: Path = DEFAULT_OUT) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    homo, hetero, fits = make_data()
    figs = {
        "ch85_parity_and_lag1": fig_parity_lag1(fits),
        "ch85_residual_box_density": fig_box_density(fits),
        "ch85_heteroscedasticity_tests": fig_tests(homo, hetero, fits),
        "ch85_glm_influence": fig_influence(hetero),
    }
    paths = {}
    for name, fig in figs.items():
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        paths[name] = path
    return paths


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    for k, v in build(target).items():
        print(k, v)
