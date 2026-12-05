#!/usr/bin/env python3
"""Figures added to the Part XII (sensitivity analysis) chapters in the second review.

    python textbook/scripts/generate_review2_g11_sensitivity_figures.py

Writes three PNGs to textbook/textbook/images/:

- ch34_pfi_shuffle_demand.png     (chapter 34: what one permutation does to the linear fit)
- ch113_sample_size_spread.png    (chapter 113: why ``small_sample`` fires below 100 rows)
- ch114_vintage_fold_layout.png   (chapter 114: the folds whose fits ``keep_fits=True`` stores)

All data are seeded and synthetic. Every plotted number comes from py-tidymodels
(``fit.predict``, ``fit.sensitivity``, ``sensitivity_caveats``, ``VintageCV``).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
BLUE, ORANGE, GREY = "#59C2FF", "#FFB454", "#8a9199"


def _save(fig, name: str) -> None:
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 0, path
    print("wrote", path.relative_to(REPO))


def fig_ch34_shuffle() -> None:
    """Actual vs predicted on the test weeks, before and after shuffling demand."""
    from generate_part12_sens_figures import build_scenario
    from py_yardstick import r_squared

    state = build_scenario()
    fit, test = state["lin_fit"], state["test"].reset_index(drop=True)
    rng = np.random.default_rng(3412)
    shuffled = test.assign(demand=rng.permutation(test["demand"].to_numpy()))
    pred = fit.predict(test)[".pred"].to_numpy()
    pred_sh = fit.predict(shuffled)[".pred"].to_numpy()
    truth = test["crack"]
    r2 = float(r_squared(truth, pd.Series(pred)).iloc[0]["value"])
    r2_sh = float(r_squared(truth, pd.Series(pred_sh)).iloc[0]["value"])
    pfi = fit.sensitivity(test, method="pfi", variables=["demand"])
    lib = float(pfi.scores.set_index("feature").loc["demand", "importance"])

    lo = float(min(truth.min(), pred.min(), pred_sh.min())) - 1
    hi = float(max(truth.max(), pred.max(), pred_sh.max())) + 1
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True, sharey=True)
    for ax, p, colour, title, score in (
        (axes[0], pred, BLUE, "Test weeks as observed", r2),
        (axes[1], pred_sh, ORANGE, "Same weeks, demand shuffled", r2_sh),
    ):
        ax.scatter(truth, p, s=14, color=colour, alpha=0.8)
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color=GREY)
        ax.set_title(f"{title}\nR squared = {score:.3f}")
        ax.set_xlabel("actual crack ($/bbl)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    axes[0].set_ylabel("linear-fit prediction ($/bbl)")
    fig.suptitle(
        f"One permutation of demand costs {r2 - r2_sh:.3f} of R squared "
        f"(library PFI over 10 shuffles: {lib:.3f})",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, "ch34_pfi_shuffle_demand.png")


def fig_ch113_sample_size() -> None:
    """PFI score for x1 across random test subsets of growing size."""
    from py_parsnip import linear_reg
    from py_sensitivity import sensitivity_caveats
    from py_workflows import workflow

    rng = np.random.default_rng(0)
    n = 1200
    x1 = rng.normal(size=n)
    x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
    y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
    data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    train, pool = data.iloc[:200], data.iloc[200:].reset_index(drop=True)
    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)

    sizes = [10, 20, 40, 80, 100, 200, 400]
    draws = 40
    mean, sd, lo, hi, flagged = [], [], [], [], []
    for m in sizes:
        vals = []
        for _ in range(draws):
            idx = rng.choice(len(pool), size=m, replace=False)
            sub = pool.iloc[idx]
            res = fit.sensitivity(sub, method="pfi", n_repeats=3, caveats=False, variables=["x1"])
            vals.append(float(res.scores["importance"].iloc[0]))
        vals = np.asarray(vals)
        mean.append(vals.mean())
        sd.append(vals.std(ddof=1))
        lo.append(np.percentile(vals, 5))
        hi.append(np.percentile(vals, 95))
        codes = [c["code"] for c in sensitivity_caveats("pfi", pool.iloc[:m], target="y")]
        flagged.append("small_sample" in codes)
    assert flagged == [m < 100 for m in sizes], flagged
    for m, mu, s, a5, a95, fl in zip(sizes, mean, sd, lo, hi, flagged):
        print(f"n={m:4d} mean={mu:.3f} sd={s:.3f} p5={a5:.3f} p95={a95:.3f} small_sample={fl}")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.fill_between(sizes, lo, hi, color=BLUE, alpha=0.25, label="5th to 95th percentile of 40 subsets")
    ax.plot(sizes, mean, marker="o", color=BLUE, label="mean PFI score for x1")
    ax.axvline(100, ls="--", color=ORANGE, lw=1.2)
    ax.text(105, ax.get_ylim()[0] + 0.05 * np.ptp(ax.get_ylim()), "min_rows = 100", color=ORANGE, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("rows in the test frame")
    ax.set_ylabel("permutation importance of x1 (R squared drop)")
    ax.set_title("The PFI score settles as the test frame grows")
    ax.legend(loc="upper right")
    _save(fig, "ch113_sample_size_spread.png")


def fig_ch114_fold_layout() -> None:
    """Train and test windows of the four vintage folds whose fits keep_fits=True stores."""
    from py_backtest import VintageCV, create_vintage_data

    rng = np.random.default_rng(1)
    n = 60
    x1 = rng.normal(size=n) * 5 + 50
    x2 = rng.normal(size=n) * 5 + 50
    base = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
        "x1": x1, "x2": x2, "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
    })
    vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
    cv = VintageCV(vd, "as_of_date", "date", initial="24 months", assess="3 months",
                   skip="6 months", future_predictors="first_release", outcome_col="y")
    infos = [s.get_vintage_info() for s in cv.splits]

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for i, info in enumerate(infos):
        t0, t1 = info["training_start"], info["training_end"] + pd.offsets.MonthEnd(0)
        s0, s1 = info["test_start"], info["test_end"] + pd.offsets.MonthEnd(0)
        ax.barh(i, (t1 - t0).days, left=t0, color=BLUE, alpha=0.75, height=0.5,
                label="training window" if i == 0 else None)
        ax.barh(i, (s1 - s0).days, left=s0, color=ORANGE, height=0.5,
                label="test window (scored by sensitivity)" if i == 0 else None)
        ax.plot([info["vintage_date"]] * 2, [i - 0.4, i + 0.4], color="white", lw=1.5)
    ax.set_yticks(range(len(infos)))
    ax.set_yticklabels([f"fold {i}" for i in range(len(infos))])
    ax.invert_yaxis()
    ax.set_xlabel("observation month (white tick: the vintage date)")
    ax.set_title("Four vintage folds: each stores a fit and its 3-month test frame")
    ax.legend(loc="lower left")
    _save(fig, "ch114_vintage_fold_layout.png")


if __name__ == "__main__":
    fig_ch34_shuffle()
    fig_ch113_sample_size()
    fig_ch114_fold_layout()
