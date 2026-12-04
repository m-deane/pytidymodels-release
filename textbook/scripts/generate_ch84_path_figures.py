#!/usr/bin/env python3
"""Regenerate the figures for Chapter 84 (optimising a decision path and sharing a budget).

    python textbook/scripts/generate_ch84_path_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
``py_optimize`` calls on the chapter's seeded, synthetic refinery data; nothing is
typed in by hand. matplotlib (Agg) at 150 dpi; fixed seeds, so a rerun gives the
same PNGs. The same numbers are printed to stdout, labelled by chapter section, so
the chapter's output blocks can be checked against a run.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from py_optimize import optimize_inputs, optimize_path, optimize_shared  # noqa: E402
from py_optimize.roll_forward import make_roll_forward_score_fn  # noqa: E402
from py_optimize.predict import prediction_path  # noqa: E402
from py_parsnip import linear_reg, quantile_reg  # noqa: E402
from py_recipes.steps.timeseries import PreparedStepLag  # noqa: E402
from py_workflows import workflow  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
GREY, GREEN, ORANGE, BLUE, RED = "#7a7a7a", "#0b7a5a", "#d9822b", "#2f6fb0", "#b5412f"
HORIZON = 8


def _section(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


# --------------------------------------------------------------------------- data
def build_panel():
    """Weekly margin for three refineries (synthetic, seeded)."""
    rng = np.random.default_rng(84)
    weeks = 104
    gains = {"north": 5.0, "coast": 7.0, "inland": 2.5}  # heavy-crude payoff by site
    frames = []
    for site, gain in gains.items():
        t = np.arange(weeks)
        crack = 18.0 + 3.0 * np.sin(2 * np.pi * t / 26) + rng.normal(0, 1.0, weeks)
        thr = rng.uniform(170.0, 240.0, weeks)
        heavy = rng.uniform(0.05, 0.50, weeks)
        margin = (
            4.0 + 0.40 * crack + 0.05 * (thr - 200.0) - 0.0012 * (thr - 200.0) ** 2
            + 0.004 * (crack - 18.0) * (thr - 200.0)
            + gain * heavy - 6.0 * heavy**2 - 0.35 * (crack - 18.0) * heavy
            + rng.normal(0, 0.4, weeks)
        )
        frames.append(pd.DataFrame({"site": site, "margin": margin, "crack": crack,
                                    "throughput": thr, "heavy_share": heavy}))
    data = pd.concat(frames, ignore_index=True)
    formula = ("margin ~ crack + throughput + I(throughput**2) + I(crack*throughput)"
               " + heavy_share + I(heavy_share**2) + I(crack*heavy_share)")
    nested = (workflow().add_formula(formula).add_model(linear_reg())
              .fit_nested(data, group_col="site", per_group_prep=False))
    crack_fc = 18.0 + 3.0 * np.sin(2 * np.pi * (weeks + np.arange(HORIZON)) / 26)
    horizon = pd.DataFrame({"crack": crack_fc, "throughput": 200.0, "heavy_share": 0.30})
    return data, nested, horizon


# ------------------------------------------------------------------------ figure 1
def figure_lever_path(nested, horizon, out):
    _section("lever path: reduce sum / mean / last")
    dv = {"throughput": (170.0, 240.0)}
    runs = {}
    for red in ("sum", "mean", "last"):
        r = optimize_path(nested, horizon, dv, group="north", reduce=red, seed=1)
        runs[red] = r
        print(red, r.method, round(r.predicted, 3), round(r.baseline_predicted, 3),
              round(r.improvement, 3), r.converged, r.n_evals,
              r.best_path["throughput"].round(1).tolist())
    weeks = np.arange(1, HORIZON + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    a.plot(weeks, horizon["throughput"], color=GREY, lw=2, ls="--", marker="o",
           label="baseline path (flat 200 kb/d)")
    a.plot(weeks, runs["sum"].best_path["throughput"], color=GREEN, lw=2.4, marker="o",
           label='optimised, reduce="sum"')
    a.set_xlabel("week of horizon")
    a.set_ylabel("crude throughput (kb/d)")
    a.set_title("North refinery: optimised throughput path vs baseline")
    a2 = a.twinx()
    a2.plot(weeks, horizon["crack"], color=ORANGE, lw=1.4, alpha=0.9, label="crack spread forecast (right)")
    a2.set_ylabel("3-2-1 crack spread ($/bbl)")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
    a.grid(alpha=0.25)

    b.plot(weeks, runs["sum"].best_path["throughput"], color=GREEN, lw=2.4, marker="o",
           label='reduce="sum"')
    b.plot(weeks, runs["mean"].best_path["throughput"], color=BLUE, lw=1.4, ls=":", marker="s",
           label='reduce="mean" (same path)')
    b.plot(weeks, runs["last"].best_path["throughput"], color=RED, lw=1.6, marker="^",
           label='reduce="last" (only week 8 scored)')
    b.set_xlabel("week of horizon")
    b.set_ylabel("crude throughput (kb/d)")
    b.set_title("What the reduction scores decides which weeks matter")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
    b.grid(alpha=0.25)
    path = out / "ch84_lever_path_vs_baseline.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ figure 2
class LagAware:
    """Tell ``optimize_path`` that ``margin_lag_1`` is a lag of the outcome.

    Wraps a real fitted workflow. ``roll_forward`` reads ``pre.prepared_steps`` to learn
    that the outcome is lagged; a plain formula fit declares no such step.
    """

    def __init__(self, inner, outcome="margin"):
        self.inner = inner
        self.formula = f"{outcome} ~ ."
        self.pre = type("Pre", (), {"prepared_steps": [PreparedStepLag(columns=[outcome], lags=[1])]})()

    def predict(self, frame):
        return self.inner.predict(frame)


def build_lag_fit():
    rng = np.random.default_rng(7)
    n = 104
    t = np.arange(n)
    crack = 18 + 3 * np.sin(2 * np.pi * t / 26) + rng.normal(0, 1, n)
    thr = rng.uniform(170, 240, n)
    m = np.zeros(n)
    m[0] = 20.0
    for i in range(1, n):
        m[i] = (3.5 + 0.55 * m[i - 1] + 0.18 * crack[i] + 0.045 * (thr[i] - 200)
                - 0.0010 * (thr[i] - 200) ** 2 + rng.normal(0, 0.4))
    ar = pd.DataFrame({"margin": m, "crack": crack, "throughput": thr})
    ar["margin_lag_1"] = ar["margin"].shift(1)
    ar = ar.dropna().reset_index(drop=True)
    fit = (workflow().add_formula("margin ~ crack + throughput + I(throughput**2) + margin_lag_1")
           .add_model(linear_reg()).fit(ar))
    cr = 18 + 3 * np.sin(2 * np.pi * (n + np.arange(HORIZON)) / 26)
    template = pd.DataFrame({"crack": cr, "throughput": 200.0, "margin": np.nan,
                             "margin_lag_1": m[-1]})
    return fit, template, float(m[-1])


def figure_roll_forward(out):
    _section("roll_forward")
    fit, template, last_margin = build_lag_fit()
    print("coefficients", fit.extract_outputs()[1].set_index("variable")["coefficient"].round(4).to_dict())
    print("last observed margin", round(last_margin, 3))
    dv = {"throughput": (170.0, 240.0)}
    cap = [{"type": "cumulative", "column": "throughput", "ub": 1500.0}]
    plain_free = optimize_path(fit, template, dv, seed=1)
    plain_roll = optimize_path(fit, template, dv, seed=1, roll_forward=True)
    print("plain fit, no roll", round(plain_free.predicted, 3), plain_free.best_path["throughput"].round(1).tolist())
    print("plain fit, roll", round(plain_roll.predicted, 3), plain_roll.best_path["throughput"].round(1).tolist())
    aware = LagAware(fit)
    free = optimize_path(aware, template, dv, seed=1)
    rolled = optimize_path(aware, template, dv, seed=1, roll_forward=True)
    print("aware free no roll", round(free.predicted, 3), round(free.baseline_predicted, 3))
    print("aware free roll", round(rolled.predicted, 3), round(rolled.baseline_predicted, 3))
    no_roll = optimize_path(aware, template, dv, seed=1, constraints=cap, max_evals=300)
    with_roll = optimize_path(aware, template, dv, seed=1, constraints=cap, max_evals=300,
                              roll_forward=True)
    for name, r in (("capped, no roll", no_roll), ("capped, roll", with_roll)):
        print(name, r.method, round(r.predicted, 3), round(r.baseline_predicted, 3), r.n_evals,
              r.best_path["throughput"].round(1).tolist(), round(float(r.best_path["throughput"].sum()), 1))
    try:
        optimize_path(aware, template, {"margin_lag_1": (10.0, 25.0)}, roll_forward=True)
    except ValueError as exc:
        print("lever refusal:", exc)

    # Predicted weekly margin for the two plans under the two scorers.
    score_roll = make_roll_forward_score_fn(aware, template, reduce="sum")
    rows = {}
    for name, r in (("no-roll plan", no_roll), ("roll plan", with_roll)):
        plan = r.best_path[["throughput"]]
        rolled_resp = score_roll(plan).frame[".pred"].to_numpy()
        held = template.copy()
        held["throughput"] = plan["throughput"].to_numpy()
        held_resp = prediction_path(aware.predict(held))[".pred"].to_numpy()
        rows[name] = (rolled_resp, held_resp)
        print(name, "rolled total", round(float(rolled_resp.sum()), 3),
              "held-lag total", round(float(held_resp.sum()), 3))
    weeks = np.arange(1, HORIZON + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    a.plot(weeks, no_roll.best_path["throughput"], color=BLUE, lw=2, marker="o",
           label="plan found without roll_forward")
    a.plot(weeks, with_roll.best_path["throughput"], color=GREEN, lw=2.4, marker="s",
           label="plan found with roll_forward=True")
    a.axhline(1500.0 / HORIZON, color=GREY, ls="--", lw=1, label="cap average (1,500 / 8 = 187.5)")
    a.set_xlabel("week of horizon")
    a.set_ylabel("crude throughput (kb/d)")
    a.set_title("Same weekly-total cap, different plan")
    a.legend(fontsize=8, loc="lower left")
    a.grid(alpha=0.25)
    resp_roll, resp_held = rows["roll plan"]
    b.plot(weeks, resp_roll, color=GREEN, lw=2.4, marker="s",
           label="roll plan, lag fed forward (roll_forward=True)")
    b.plot(weeks, resp_held, color=RED, lw=1.8, ls="--", marker="o",
           label="same plan, lag held at last observed margin")
    b.set_xlabel("week of horizon")
    b.set_ylabel("predicted margin ($/bbl)")
    b.set_title("Predicted response to the same plan, two scorers")
    b.legend(fontsize=8, loc="best")
    b.grid(alpha=0.25)
    path = out / "ch84_roll_forward_response.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ figure 3
class QuantileBundle:
    """Combine four ``quantile_reg`` fits into one ``predict()`` with ``.pred_q<NN>`` columns."""

    def __init__(self, fits, formula):
        self.fits = fits
        self.formula = formula

    def predict(self, frame):
        out = pd.DataFrame({".pred": self.fits[0.5].predict(frame)[".pred"].to_numpy()})
        for q, f in self.fits.items():
            out[f".pred_q{int(round(q * 100)):02d}"] = f.predict(frame)[".pred"].to_numpy()
        return out


def build_quantile_bundle():
    rng = np.random.default_rng(84)
    n = 1500
    crack = rng.normal(18, 3, n)
    thr = rng.uniform(170, 240, n)
    sd = 0.25 + 0.035 * (thr - 170)  # the spread of margin grows with throughput
    margin = (4 + 0.40 * crack + 0.05 * (thr - 200) - 0.0012 * (thr - 200) ** 2
              + rng.normal(0, 1, n) * sd)
    risk = pd.DataFrame({"margin": margin, "crack": crack, "throughput": thr})
    formula = "margin ~ crack + throughput + I((throughput - 200)**2 / 100)"
    fits = {q: workflow().add_formula(formula).add_model(quantile_reg(quantile=q, penalty=0.0)).fit(risk)
            for q in (0.05, 0.10, 0.25, 0.50)}
    return QuantileBundle(fits, formula)


def figure_risk(out):
    _section("risk objectives")
    bundle = build_quantile_bundle()
    grid = pd.DataFrame({"crack": 18.0, "throughput": np.linspace(170, 240, 71)})
    curves = bundle.predict(grid)
    probe = pd.DataFrame({"crack": 18.0, "throughput": np.linspace(170, 240, 8)})
    print(bundle.predict(probe).round(2).to_string())
    future = pd.DataFrame({"crack": [18.0] * 4, "throughput": 200.0})
    dv = {"throughput": (170.0, 240.0)}
    settings = {
        "maximize (median)": {},
        "quantile=0.25": dict(objective="quantile", quantile=0.25),
        "quantile=0.10": dict(objective="quantile", quantile=0.10),
        "quantile=0.05": dict(objective="quantile", quantile=0.05),
        "cvar alpha=0.10": dict(objective="cvar", alpha=0.10),
    }
    res = {}
    for name, kw in settings.items():
        r = optimize_path(bundle, future, dv, seed=1, reduce="mean", **kw)
        res[name] = r
        print(name, r.method, round(r.predicted, 3), round(r.baseline_predicted, 3),
              round(r.improvement, 3), r.n_evals, r.best_path["throughput"].round(1).tolist())
    cols = {"q05": ORANGE, "q10": RED, "q25": BLUE, "q50": GREEN}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for key, colour in cols.items():
        a.plot(grid["throughput"], curves[f".pred_{key}"], color=colour, lw=2,
               label=f"{int(key[1:])}th percentile of margin")
    marks = {"maximize (median)": (GREEN, "q50"), "quantile=0.25": (BLUE, "q25"),
             "quantile=0.10": (RED, "q10"), "quantile=0.05": (ORANGE, "q05")}
    for name, (colour, key) in marks.items():
        x = float(res[name].best_path["throughput"].iloc[0])
        y = float(np.interp(x, grid["throughput"], curves[f".pred_{key}"]))
        a.plot([x], [y], marker="*", ms=14, color=colour, mec="black", zorder=5)
    a.set_xlabel("crude throughput (kb/d)")
    a.set_ylabel("predicted weekly margin ($/bbl), crack = 18")
    a.set_title("Stars: where optimize_path lands for each setting")
    a.legend(fontsize=8, loc="lower center")
    a.grid(alpha=0.25)

    levels = [0.50, 0.25, 0.10, 0.05]
    names = ["maximize (median)", "quantile=0.25", "quantile=0.10", "quantile=0.05"]
    xs = [float(res[n].best_path["throughput"].iloc[0]) for n in names]
    pos = np.arange(len(levels))
    b.plot(pos, xs, color=GREEN, lw=2.4, marker="o", label="objective='quantile'")
    cv = float(res["cvar alpha=0.10"].best_path["throughput"].iloc[0])
    b.plot([2], [cv], marker="X", ms=12, color=RED, ls="none",
           label="objective='cvar', alpha=0.10 (see text)")
    b.set_xticks(pos)
    b.set_xticklabels([str(v) for v in levels])
    b.set_xlabel("quantile level protected (0.5 = median; deeper tail to the right)")
    b.set_ylabel("recommended throughput (kb/d)")
    b.set_title("Plan moves down as the tail you protect gets deeper")
    b.legend(fontsize=8, loc="lower left")
    b.grid(alpha=0.25)
    path = out / "ch84_risk_quantile_plan.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ figure 4
def figure_shared(nested, out):
    _section("optimize_shared")
    base = {"crack": 18.0, "throughput": 215.0, "heavy_share": 0.30}
    dv = {"heavy_share": (0.05, 0.50)}
    sites = list(nested.group_names)
    free = optimize_inputs(nested, base, dv, seed=1)
    print("independent", free.by_group[["group", "value", "predicted"]].round(3).to_dict("records"))
    split = {"each site alone": {g: float(free.by_group.set_index("group").loc[g, "value"]) for g in sites}}
    summary = {}
    for ub in (0.9, 0.6):
        s = optimize_shared(nested, base, dv, shared_constraints=[{"coef": {"heavy_share": 1.0}, "ub": ub}],
                            seed=1)
        summary[ub] = s
        print("ub", ub, s.method, s.converged, s.n_evals, round(s.predicted, 3),
              round(s.baseline_predicted, 3), round(s.improvement, 3))
        print(s.by_group.round(3).to_string())
        split[f"shared cap {ub:g}"] = {g: float(s.best_inputs[g]["heavy_share"]) for g in sites}
    cap = [{"coef": {"heavy_share": 1.0}, "ub": 0.9}]
    for tgt in (12.5, 12.7, 12.9):
        t = optimize_shared(nested, base, dv, shared_constraints=cap, objective="target", target=tgt, seed=1)
        print("target", tgt, t.converged, round(t.predicted, 6),
              {g: round(v["heavy_share"], 3) for g, v in t.best_inputs.items()})
    mx = optimize_shared(nested, base, dv, shared_constraints=cap, seed=1)
    print("maximize converged", mx.converged)
    fig, a = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    labels = list(split)
    colours = [GREY, GREEN, ORANGE]
    width = 0.26
    x = np.arange(len(sites))
    for i, lab in enumerate(labels):
        vals = [split[lab][g] for g in sites]
        bars = a.bar(x + (i - 1) * width, vals, width, color=colours[i], label=lab)
        for rect, v in zip(bars, vals):
            a.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(x)
    a.set_xticklabels(sites)
    a.set_ylabel("heavy-crude share of intake")
    a.set_xlabel("refinery")
    a.set_title("Heavy-crude share per refinery: alone vs under a shared cap on the sum")
    a.set_ylim(0, 0.6)
    a.legend(fontsize=8, loc="upper right")
    a.grid(axis="y", alpha=0.25)
    path = out / "ch84_shared_budget_split.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    data, nested, horizon = build_panel()
    print("panel", data.shape, list(nested.group_names))
    return {
        "lever_path": figure_lever_path(nested, horizon, out),
        "roll_forward": figure_roll_forward(out),
        "risk": figure_risk(out),
        "shared": figure_shared(nested, out),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    for key, p in build(out).items():
        print("wrote", key, p)


if __name__ == "__main__":
    main()
