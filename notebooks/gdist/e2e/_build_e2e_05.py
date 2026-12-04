"""Build notebooks/gdist/e2e/e2e-05-signal-backtest-and-evolution.ipynb with nbformat.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_05.py
Execute:     GDIST_NB_ONLY=e2e-05 GDIST_NB_TIMEOUT=7200 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-05-signal-backtest-and-evolution.ipynb"

cells: list = []
labels: dict[str, int] = {}


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str, label: str | None = None) -> None:
    if label is not None:
        labels[label] = len(cells)
    cells.append(new_code_cell(text.strip("\n")))


# =========================================================================== intro
md(
    """
# E2E Part 5 — Signal backtest and signal evolution

Parts 1–4 asked whether a fundamentals model can forecast the gasoil spread. This part
asks a different question: **is the gap between a fundamentals fair value and the
forward price a usable trading signal?** A fair value only earns money if, when it
disagrees with the forward, the forward later moves toward it before settlement.

For each plant group (`GOE_NW`, `GOE_MED`) and each of two model families
(`linear_reg`, `boost_tree`) we:

1. build the forward curve and settlements from the repository's synthetic generator;
2. refit the fair-value model at every monthly forecast date on point-in-time
   (as-published) data, using the features Part 3 selected;
3. align fair values with forwards and settlements into a divergence panel;
4. split the forecast dates into a **tuning** slice (first 75%) and a **holdout** slice;
5. measure the signal (information coefficient, hit rate) at M+1, M+2 and M+3, with
   Holm-adjusted p-values across the three horizons;
6. run the py_signals diagnostics (assessment, mean reversion, timing, quantiles, regime
   breaks, convergence failures, Bayesian convergence probabilities, calibration, HAC and
   bootstrap inference);
7. trade the signal on the holdout with rules frozen on the tuning slice, and compare
   the result with random entries;
8. study how the signal evolves through time (the longest section).

> **These numbers are computed directly from `py_signals`.** They are not produced by
> the React dashboard's Signals tab and are not required to match it: the dashboard
> builds its panel through its own service layer with its own defaults.

## Hypotheses tested here

- **The M+1 signal is real on unseen data.** What we expect and why: in the generator,
  the forward is mispriced by an amount proportional to months-to-settlement, and the
  mispricing closes by settlement. A fair value that tracks the monthly expectation
  should therefore point the right way. At M+1 the planted mispricing is only one sixth
  of its M+6 size, so this is the hardest horizon; we expect a positive information
  coefficient, but we do not know whether it is large enough to survive a Holm
  correction on a holdout of a few months.
- **Trading the signal beats random entries on the holdout.** What we expect and why:
  if the divergence carries information, entering only when it is large and in its
  direction should earn more, after costs, than the same number of randomly chosen
  entries with random direction under identical exit rules.

Significance claims use only holdout-slice Holm-adjusted p-values. Everything computed
on the tuning slice is in-sample: the tuning slice was used to choose horizons and
thresholds, and its forecast dates overlap the window Part 3 used to select features.
"""
)

code(
    """
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import importlib.util
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import (
    GENERATOR,
    STATE,
    TARGET,
    TARGET_RAW,
    ensure_vintage,
    load_gdist,
    record_belief,
    save_plotly,
)
from py_parsnip import boost_tree, linear_reg
from py_workflows import workflow
from py_signals import (
    DivergencePanel,
    assess_signal,
    assess_signal_evolution,
    default_trade_params,
    random_entry_baseline,
    simulate_trades,
    split_as_of_dates,
)
from py_signals.tidymodels import convergence_hit_rate, signal_ic, signals_from_workflow
from py_signals.analysis import (
    block_bootstrap_ci,
    calibration_report,
    convergence_by_quantile,
    detect_convergence_failures,
    detect_regime_breaks,
    estimate_half_life,
    hac_slope_test,
    hierarchical_convergence_probability,
    optimal_timing,
    posterior_convergence_probability,
)
from py_signals.exceptions import InsufficientDataError

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

NOTEBOOK = "e2e-05-signal-backtest-and-evolution.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
MODELS = ["linear_reg", "boost_tree"]
HORIZONS = [1, 2, 3]
MAX_FV_H = 3              # fair values are produced for M+0..M+3
MIN_TRAIN_MONTHS = 18     # first forecast date needs 18 published months
TUNING_FRACTION = 0.75
ALPHA = 0.05
SEED = 42
T0 = time.time()
print("python", sys.version.split()[0], "| root", ROOT)
"""
)

# =========================================================================== step 1
md(
    """
## Step 1 — Selected features from Part 3

Part 3 ran the nine-method selection battery on point-in-time data as of its vintage
date and saved a consensus per group. The fair-value models here use exactly that
consensus, so this part inherits Part 3's choices rather than re-selecting.
"""
)

code(
    """
SEL = json.loads((STATE / "e2e_selected.json").read_text(encoding="utf-8"))
SELECTION_VINTAGE = pd.Timestamp(SEL["vintage_date"])
FEATURES = {g: list(SEL[g]) for g in GROUPS}
for g in GROUPS:
    print(f"{g}: {FEATURES[g]}")
print("Part 3 selection vintage date:", SELECTION_VINTAGE.date())
"""
)

md(
    """
### What this tells us

Each group's fair value is a regression on the printed feature list. Part 3's consensus
leans on calendar-driven variables (seasonal and winter terms, temperature) plus the
diesel crack. Those calendar variables matter here for a practical reason: their future
values can be anticipated from the calendar, so a fair value for a month that has not
happened yet is not just a guess of every input.
"""
)

# =========================================================================== step 2
md(
    """
## Step 2 — Forward curve and settlements from the generator

The synthetic data generator (`_md/__data/generate_gdist_fvm_synthetic.py`) exposes
`generate_forward_settlement`, which builds a forward price for every
(group, target month, as-of month) and a settlement for every target month from the same
daily panel the models use. We call it with its defaults (`variant="planted"`,
`planted_strength=1.0`, `random_seed=42`, horizons up to M+6) and only rename columns to
the names `py_signals` expects. Its `expectation` column is the generator's true monthly
mean; it is an audit column and is dropped before anything touches a model.

Two checks follow: the forward at M+0 must equal the settlement, and the average gap
between forward and settlement should shrink as settlement approaches.
"""
)

code(
    """
spec = importlib.util.spec_from_file_location("gdist_generator", GENERATOR)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

daily = load_gdist()   # final daily panel: outcome renamed to `target`


def generator_curves(variant):
    fwd, sett = gen.generate_forward_settlement(daily, variant, target_col=TARGET, random_seed=SEED)
    fwd = fwd.rename(columns={"forward_price": "forward_value"})
    sett = sett.rename(columns={"settlement": "settlement_value", "target_period": "settlement_period"})
    return fwd, sett


FWD, SETT = generator_curves("planted")
print("forward rows:", len(FWD), "| settlement rows:", len(SETT))
print(FWD.drop(columns="expectation").head(8).to_string(index=False))

m0 = FWD[FWD.relative_horizon == 0].merge(
    SETT, left_on=["group", "target_period"], right_on=["group", "settlement_period"])
print("\\nforward at M+0 equals settlement:", bool(np.allclose(m0.forward_value, m0.settlement_value)))

gap = FWD.merge(SETT[["group", "settlement_period", "settlement_value"]],
                left_on=["group", "target_period"], right_on=["group", "settlement_period"])
gap["abs_gap"] = (gap.settlement_value - gap.forward_value).abs()
gap_table = gap.pivot_table(index="relative_horizon", columns="group", values="abs_gap", aggfunc="mean")
print("\\nmean |settlement - forward| by months to settlement")
print(gap_table.round(3).to_string())
"""
)

md(
    """
### What this tells us

The equality check confirms the forward and settlement tables are consistent: at the
settlement month the forward is the settlement. The gap table shows how wrong the forward
is, on average, at each distance from settlement. It grows with the horizon because the
generator adds both unrevealed news and a planted mispricing that scales with months to
settlement. Only the mispricing part is predictable; news that arrives after the forecast
date is not. So any signal we find should be strongest at longer horizons and weakest at
M+1.
"""
)

# =========================================================================== step 3
md(
    """
## Step 3 — Point-in-time training and prediction frames

The fair value at forecast date `v` (a month start) may only use data published by `v`.

- **Training frame:** from the seeded vintage history (`ensure_vintage()`), keep rows
  published on or before `v`, take the latest release of each day, drop days in `v`'s own
  month (incomplete), and average to months. `publication_date` is the latest release
  date actually used.
- **Prediction frame:** one row per target month `v, v+1, v+2, v+3`. The inputs for
  those months are not published yet, so they are forecast from published history:
  calendar-driven inputs (`seasonal_factor`, `winter_indicator`, `temperature`) take the
  value of the same calendar month in the latest published year; other inputs take the
  mean of the last 12 published months. This is an assumption, stated here so the
  results can be read with it in mind.

`py_signals.tidymodels.vintaged_forecast_from_predictions` (called inside
`signals_from_workflow`) refuses any frame with a row published after its forecast date,
so look-ahead would raise an error rather than pass silently.
"""
)

code(
    """
VINT = ensure_vintage()
VINT = VINT.drop(columns=[c for c in (TARGET_RAW,) if c in VINT.columns])
CALENDAR = ["seasonal_factor", "winter_indicator", "temperature"]
NUMERIC = [c for c in VINT.columns if c not in ("date", "as_of_date", "group")]


def pit_train(group, v):
    d = VINT[(VINT.group == group) & (VINT.as_of_date <= v)]
    d = d.sort_values("as_of_date").groupby("date").tail(1)
    d = d[d.date < v]
    d = d.assign(month=d.date.dt.to_period("M").dt.to_timestamp())
    agg = {c: "mean" for c in NUMERIC}
    agg["as_of_date"] = "max"
    m = d.groupby("month").agg(agg).reset_index()
    m = m.rename(columns={"month": "date", "as_of_date": "publication_date"})
    m["group"] = group
    return m


def pit_predict(group, v, fit_frame, predictors):
    months = pd.date_range(v, periods=MAX_FV_H + 1, freq="MS")
    hist = fit_frame.sort_values("date")
    rows = pd.DataFrame({"date": months, "group": group,
                         "publication_date": hist.publication_date.max()})
    for c in predictors:
        if c in CALENDAR:
            rows[c] = [hist.loc[hist.date.dt.month == m.month, c].iloc[-1] for m in months]
        else:
            rows[c] = hist[c].tail(12).mean()
    rows[TARGET] = np.nan
    return rows


first_v = pd.Timestamp("2021-07-01")
ff = pit_train("GOE_NW", first_v)
pf = pit_predict("GOE_NW", first_v, ff, FEATURES["GOE_NW"])
print(f"training months at {first_v.date()}: {len(ff)} ({ff.date.min().date()} .. {ff.date.max().date()})")
print("latest publication used:", ff.publication_date.max().date(), "<= forecast date:",
      bool(ff.publication_date.max() <= first_v))
print(ff[["date", "publication_date", TARGET] + FEATURES["GOE_NW"]].tail(3).round(3).to_string(index=False))
print("\\nprediction frame (inputs forecast from published history):")
print(pf[["date", "publication_date"] + FEATURES["GOE_NW"]].round(3).to_string(index=False))
"""
)

md(
    """
### What this tells us

The first forecast date has exactly the minimum training history, and the latest release
it uses is no later than the forecast date. The prediction frame shows the four target
months and the input values assumed for them: calendar inputs follow the seasonal
pattern, the remaining input is flat at its recent average. The fair value can only be as
good as these input forecasts, which is the first reason to expect a modest signal.
"""
)

# =========================================================================== step 4
md(
    """
## Step 4 — Forecast-date grid and the tuning / holdout split

Forecast dates are month starts from the first month with 18 published months to the
last month of data. `split_as_of_dates` puts the first 75% of distinct dates in the
tuning slice and the rest in the holdout. Each slice gets its own divergence panel, so a
holdout cohort is entered and settled entirely inside the holdout, and a tuning cohort
whose settlement would fall in the holdout is left incomplete (and is not counted).
"""
)

code(
    """
ASOF = list(pd.date_range("2021-07-01", daily.date.max().to_period("M").to_timestamp(), freq="MS"))
CUTOFF, _mask = split_as_of_dates(pd.DataFrame({"observation_date": ASOF}), TUNING_FRACTION)
CUTOFF = pd.Timestamp(CUTOFF)
TUNE_ASOF = [d for d in ASOF if d <= CUTOFF]
HOLD_ASOF = [d for d in ASOF if d > CUTOFF]
print(f"{len(ASOF)} forecast dates: {ASOF[0].date()} .. {ASOF[-1].date()}")
print(f"tuning:  {len(TUNE_ASOF)} dates, {TUNE_ASOF[0].date()} .. {TUNE_ASOF[-1].date()}")
print(f"holdout: {len(HOLD_ASOF)} dates, {HOLD_ASOF[0].date()} .. {HOLD_ASOF[-1].date()}")
print("holdout starts after Part 3's selection vintage:", HOLD_ASOF[0] > SELECTION_VINTAGE)
n_tune_before_sel = sum(d <= SELECTION_VINTAGE for d in TUNE_ASOF)
print(f"tuning dates on or before the selection vintage: {n_tune_before_sel} of {len(TUNE_ASOF)}")
"""
)

md(
    """
### What this tells us

The holdout begins after the date Part 3 used to choose features, so holdout results
are not contaminated by feature selection. Most tuning dates fall before that date: the
features were chosen using data those forecast dates could not have seen, which is one
more reason to read tuning-slice numbers as in-sample. With only a handful of holdout
months, holdout statistics will rest on few cohorts per group.
"""
)

# =========================================================================== step 5
md(
    """
## Step 5 — Fair values with `signals_from_workflow`

For each group and model, `signals_from_workflow` refits the workflow at every forecast
date on that date's training frame, predicts M+0..M+3, builds a `VintagedForecast`,
aligns it with the forward curve and settlements, and returns a `DivergencePanel`.
Divergence is fair value minus forward. Fits are cached under
`notebooks/gdist/_state/e2e_signal_panels.pkl`; the cache is reused only if its
features, dates and model settings match.

- `linear_reg()` — ordinary least squares.
- `boost_tree(trees=200, tree_depth=2, learn_rate=0.05, seed=42)` — shallow XGBoost.
"""
)

code(
    """
MODEL_SPECS = {
    "linear_reg": lambda: linear_reg(),
    "boost_tree": lambda: boost_tree(trees=200, tree_depth=2, learn_rate=0.05, seed=SEED).set_mode("regression"),
}
CACHE = STATE / "e2e_signal_panels.pkl"
CACHE_META = {
    "features": FEATURES, "asof": [str(d.date()) for d in ASOF], "max_fv_h": MAX_FV_H,
    "models": {"linear_reg": "linear_reg()", "boost_tree": "boost_tree(200,2,0.05,seed=42)"},
    "calendar": CALENDAR, "generator_seed": SEED,
}


def make_wf(model, feats):
    return workflow().add_formula(f"{TARGET} ~ " + " + ".join(feats)).add_model(MODEL_SPECS[model]())


def build_panel(model, group, fwd, sett):
    feats = FEATURES[group]

    def frames_for(v):
        fit_frame = pit_train(group, v)
        return fit_frame, pit_predict(group, v, fit_frame, feats)

    f = fwd[fwd.group == group][["observation_date", "target_period", "forward_value"]]
    s = sett[sett.group == group][["settlement_period", "settlement_value"]]
    res = signals_from_workflow(
        make_wf(model, feats), ASOF, frames_for, f, s,
        predictors=feats, outcome=TARGET, product_type="spread",
        restrict_forwards=True, assess=False,
    )
    return res.panel.to_dataframe().assign(group=group, model=model)


def load_or_build(variant, fwd, sett):
    cached = {}
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            blob = pickle.load(fh)
        if blob.get("meta") == CACHE_META:
            cached = blob["panels"]
    built = 0
    for model in MODELS:
        for group in GROUPS:
            key = (variant, model, group)
            if key not in cached:
                cached[key] = build_panel(model, group, fwd, sett)
                built += 1
    if built:
        with open(CACHE, "wb") as fh:
            pickle.dump({"meta": CACHE_META, "panels": cached}, fh)
    return {k[1:]: v for k, v in cached.items() if k[0] == variant}, built


t0 = time.time()
PANELS, n_built = load_or_build("planted", FWD, SETT)
print(f"panels ready ({n_built} built, {4 - n_built} from cache) in {time.time() - t0:.1f}s")
for (model, group), p in PANELS.items():
    print(f"{model:10s} {group:7s} rows={len(p):4d} forecast dates={p.observation_date.nunique()} "
          f"horizons={sorted(p.relative_horizon.unique().tolist())}")
PANELS[("linear_reg", "GOE_NW")].head(6)
"""
)

md(
    """
### What this tells us

Every model–group pair produced a panel covering all forecast dates and horizons M+0 to
M+3. Rows exist only where the generator has a forward for that target month, so the
last forecast dates have fewer horizons (their later target months are past the end of
the data).
"""
)

md(
    """
## Step 6 — Is the fair value closer to settlement than the forward?

A signal needs the fair value to know something the forward does not. As a first check,
compare the error of each against the eventual settlement, by horizon and slice.
"""
)

code(
    """
SETT_KEY = SETT.set_index(["group", "settlement_period"])["settlement_value"]
rows = []
for (model, group), p in PANELS.items():
    d = p.copy()
    d["settle"] = [SETT_KEY.get((group, tp), np.nan) for tp in d.target_period]
    d["slice"] = np.where(d.observation_date <= CUTOFF, "tuning", "holdout")
    for (sl, h), x in d.groupby(["slice", "relative_horizon"]):
        rows.append({"model": model, "group": group, "slice": sl, "h": h, "n": len(x),
                     "rmse_fair": float(np.sqrt(((x.fundamental_value - x.settle) ** 2).mean())),
                     "rmse_forward": float(np.sqrt(((x.forward_value - x.settle) ** 2).mean()))})
ACC = pd.DataFrame(rows)
ACC["fair_better"] = ACC.rmse_fair < ACC.rmse_forward
print(ACC[ACC.h > 0].round(3).to_string(index=False))
share = ACC[ACC.h > 0].groupby("slice").fair_better.mean()
print("\\nshare of (model, group, horizon) cells where the fair value beats the forward:")
print(share.round(3).to_string())
"""
)

md(
    """
### What this tells us

Where `fair_better` is true, the fair value is a better predictor of settlement than the
forward at that horizon, which is the precondition for a profitable divergence. Where it
is false, the forward already contains more information than the model, and the signal
can still work only if the *disagreement* is informative about the direction of the
forward's later move. The next step measures that directly.
"""
)

# =========================================================================== step 7
md(
    """
## Step 7 — Signal IC and hit rate at M+1..M+3, with Holm correction

For each cohort (target month) entered at M+h:

- **IC** (`signal_ic`) is the Spearman correlation between the divergence at entry and the
  forward's subsequent move to settlement. Positive means forwards moved toward fair value.
- **Hit rate** (`convergence_hit_rate`) is the share of cohorts whose forward moved in the
  direction of the divergence.

p-values test IC > 0 (one-sided, because only a positive IC supports the signal). With 9
or fewer cohorts the p-value is an exact permutation p-value over every ordering of the
moves (the usual large-sample approximation would report p = 0 for a perfect ranking of
five points, when the exact value is 1/120); with more cohorts the standard Spearman
approximation is used. Within each model, group and slice the three horizon p-values are Holm-adjusted.
A pooled row per model stacks both groups' cohorts (computed with the same pairing rule,
and checked against `signal_ic(..., pooled=True)` on a two-group panel, which returns one row
per group plus a `(pooled)` row). Only the holdout rows support significance
claims.
"""
)

code(
    """
def slice_panel(p, sl):
    keep = p.observation_date <= CUTOFF if sl == "tuning" else p.observation_date > CUTOFF
    return p[keep].drop(columns=["group", "model"]).reset_index(drop=True)


def pairs(pdf, h):
    \"\"\"Entry (M+h) divergence and forward move to M+0, per target month (same rule as signal_ic).\"\"\"
    e = pdf[pdf.relative_horizon == h].set_index("target_period")
    x = pdf[pdf.relative_horizon == 0].set_index("target_period")
    idx = e.index.intersection(x.index)
    out = pd.DataFrame({"target_period": idx, "entry_date": e.loc[idx, "observation_date"].values,
                        "div": e.loc[idx, "divergence"].astype(float).values,
                        "move": (x.loc[idx, "forward_value"] - e.loc[idx, "forward_value"]).values})
    return out.dropna(subset=["div", "move"]).sort_values("entry_date").reset_index(drop=True)


EXACT_MAX_N = 9   # exact permutation p-values up to 9 cohorts (9! = 362,880 orderings)


def exact_spearman_p(div, move):
    \"\"\"One-sided exact p-value: share of all orderings of the moves with rank correlation >= observed.\"\"\"
    from itertools import permutations
    rx = stats.rankdata(div)
    ry = stats.rankdata(move)
    rx = rx - rx.mean()
    perms = np.array(list(permutations(range(len(ry)))))
    ryp = ry[perms]
    ryp = ryp - ryp.mean(axis=1, keepdims=True)
    rhos = (ryp @ rx) / (np.sqrt((ryp ** 2).sum(axis=1)) * np.sqrt((rx ** 2).sum()))
    obs = float(stats.spearmanr(div, move).statistic)
    return float(np.mean(rhos >= obs - 1e-12))


def ic_p(div, move):
    if len(div) < 3 or np.unique(div).size < 2 or np.unique(move).size < 2:
        return np.nan, np.nan
    rho = float(stats.spearmanr(div, move).statistic)
    if len(div) <= EXACT_MAX_N:
        return rho, exact_spearman_p(div, move)
    return rho, float(stats.spearmanr(div, move, alternative="greater").pvalue)


def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def signal_table(panels):
    rows = []
    for (model, group), p in panels.items():
        for sl in ("tuning", "holdout"):
            sp = slice_panel(p, sl)
            dp = DivergencePanel(sp)
            for h in HORIZONS:
                ic_lib = signal_ic(dp, h)
                hr_lib = convergence_hit_rate(dp, h)
                pr = pairs(sp, h)
                ic, pv = ic_p(pr["div"].values, pr["move"].values)
                if not np.isnan(ic):
                    assert abs(ic - float(ic_lib.value.iloc[0])) < 1e-9
                rows.append({"model": model, "group": group, "slice": sl, "h": h,
                             "n": int(ic_lib.n.iloc[0]), "ic": float(ic_lib.value.iloc[0]),
                             "hit_rate": float(hr_lib.value.iloc[0]), "n_hit": int(hr_lib.n.iloc[0]),
                             "p_one_sided": pv})
    for model in MODELS:
        for sl in ("tuning", "holdout"):
            for h in HORIZONS:
                pr = pd.concat([pairs(slice_panel(panels[(model, g)], sl), h) for g in GROUPS])
                ic, pv = ic_p(pr["div"].values, pr["move"].values)
                valid = (pr["div"] != 0) & (pr["move"] != 0)
                hit = float((np.sign(pr["div"][valid]) == np.sign(pr["move"][valid])).mean())
                two = DivergencePanel(pd.concat([slice_panel(panels[(model, g)], sl).assign(group=g) for g in GROUPS]))
                ic_pool = signal_ic(two, h, pooled=True).set_index("group").loc["(pooled)"]
                hr_pool = convergence_hit_rate(two, h, pooled=True).set_index("group").loc["(pooled)"]
                assert int(ic_pool.n) == len(pr) and int(hr_pool.n) == int(valid.sum())
                if not np.isnan(ic):
                    assert abs(ic - float(ic_pool.value)) < 1e-9
                assert abs(hit - float(hr_pool.value)) < 1e-9
                rows.append({"model": model, "group": "pooled", "slice": sl, "h": h, "n": len(pr),
                             "ic": ic, "hit_rate": hit, "n_hit": int(valid.sum()), "p_one_sided": pv})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["model", "group", "slice"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p_one_sided"].values)
    t["significant"] = t.p_holm < ALPHA
    return t


SIG = signal_table(PANELS)
print("library signal_ic matches the scipy Spearman statistic on every per-group cell and on the pooled row")
for sl in ("tuning", "holdout"):
    print(f"\\n=== {sl} slice{' (in-sample)' if sl == 'tuning' else ''}")
    print(SIG[SIG.slice == sl].drop(columns="slice").round(4).to_string(index=False))
"""
, label="sig")

code(
    """
P5 = SIG[(SIG.slice == "holdout") & (SIG.h == 1)].copy()
print("M+1 on the holdout slice (the hypothesis test):")
print(P5[["model", "group", "n", "ic", "hit_rate", "p_one_sided", "p_holm", "significant"]].round(4).to_string(index=False))
n_sig = int(P5.significant.sum())
print(f"\\nReading: {n_sig} of {len(P5)} model/group rows have a Holm-adjusted M+1 holdout p-value below {ALPHA}; "
      f"holdout M+1 IC ranges from {P5.ic.min():.3f} to {P5.ic.max():.3f} on {int(P5.n.min())}-{int(P5.n.max())} cohorts.")
tune1 = SIG[(SIG.slice == "tuning") & (SIG.group == "pooled")].pivot(index="model", columns="h", values="ic")
print("pooled tuning IC by horizon (in-sample):")
print(tune1.round(3).to_string())
"""
, label="p5")

md(
    """
### What this tells us

The holdout M+1 rows are the test of the first hypothesis. Read the `n` column first:
with only a few holdout months, each group contributes a handful of cohorts at M+1, and a
Spearman correlation on that few points needs to be very large to clear a Holm-adjusted
5% bar. The printed reading line states how many rows passed. The tuning rows show the
same quantities in-sample, over more cohorts; they indicate which horizons carry the most
signal (we use them later to choose the trading horizon) but they are not evidence of
out-of-sample skill.
"""
)

# =========================================================================== step 8
md(
    """
## Step 8 — HAC slope test and block-bootstrap interval

Two further views of the same relationship:

- `hac_slope_test` regresses the forward's move on the entry divergence with Newey–West
  standard errors. A positive slope means larger divergences precede larger moves toward
  fair value. HAC coverage is unreliable below about 30 observations, so holdout values
  are indicative only.
- `block_bootstrap_ci` gives a 95% stationary-block-bootstrap interval for the hit rate
  (cohorts ordered by entry date, both groups pooled).
"""
)

code(
    """
rows = []
for model in MODELS:
    for sl in ("tuning", "holdout"):
        for h in HORIZONS:
            pr = pd.concat([pairs(slice_panel(PANELS[(model, g)], sl), h) for g in GROUPS]).sort_values("entry_date")
            hac = hac_slope_test(pr["div"].values, pr["move"].values)
            hits = (np.sign(pr["div"]) == np.sign(pr["move"])).astype(float).values
            lo, hi = block_bootstrap_ci(hits, np.mean, alpha=0.05, n_resamples=2000, rng=SEED + h)
            rows.append({"model": model, "slice": sl, "h": h, "n": hac["n"], "slope": hac["slope"],
                         "hac_se": hac["hac_se"], "hac_p": hac["p_value"], "hit_rate": hits.mean(),
                         "boot_lo": lo, "boot_hi": hi})
INF = pd.DataFrame(rows)
print(INF.round(4).to_string(index=False))
hold = INF[INF.slice == "holdout"]
print(f"\\nReading: holdout slopes are positive in {int((hold.slope > 0).sum())} of {len(hold)} cells; "
      f"the hit-rate bootstrap interval lies wholly above 0.5 in {int((hold.boot_lo > 0.5).sum())} holdout cells "
      f"and {int((INF[INF.slice == 'tuning'].boot_lo > 0.5).sum())} tuning cells.")
"""
, label="hac")

md(
    """
### What this tells us

The slope and the IC answer slightly different questions: the IC uses ranks, the slope
uses magnitudes, so a few large divergences can move the slope without moving the IC. The
bootstrap interval for the hit rate is the honest width of our uncertainty about the
directional accuracy; on the holdout it is wide because there are few cohorts. A hit-rate
interval that straddles 0.5 means the data cannot distinguish the signal from a coin.
"""
)

# =========================================================================== step 9
md(
    """
## Step 9 — Point-in-time assessment of one live cohort

`assess_signal` is the per-trade view: given everything known on a date, should we trade
this target month? We assess the last holdout target month that has an M+1 entry, on the
date of that entry, and then show what actually happened. `assess_signal_evolution` repeats
the assessment at each month as that target approaches settlement.
"""
)

code(
    """
hold_targets = sorted(PANELS[("linear_reg", "GOE_NW")].query("relative_horizon == 1 and observation_date > @CUTOFF").target_period)
hold_settled = [tp for tp in hold_targets if tp <= f"{daily.date.max():%Y-%m}"]
TP_ASSESS = hold_settled[-1]
AS_OF_ASSESS = (pd.Period(TP_ASSESS, "M") - 1).to_timestamp()
rows = []
for (model, group), p in PANELS.items():
    dp = DivergencePanel(p.drop(columns=["group", "model"]))
    a = assess_signal(dp, TP_ASSESS, as_of=AS_OF_ASSESS)
    pr = pairs(p.drop(columns=["group", "model"]), 1).set_index("target_period").loc[TP_ASSESS]
    rows.append({"model": model, "group": group, "target": TP_ASSESS, "as_of": AS_OF_ASSESS.date(),
                 "recommendation": a.recommendation.value, "direction": a.direction.value,
                 "confidence": a.confidence.value, "strength": a.strength.value,
                 "divergence": float(a.current_divergence), "conv_prob": float(a.convergence_probability),
                 "realised_move": float(pr["move"]),
                 "moved_toward_fair": bool(np.sign(pr["move"]) == np.sign(pr["div"]))})
ASSESS = pd.DataFrame(rows)
print(ASSESS.round(3).to_string(index=False))
"""
, label="assess")

md(
    """
### What this tells us

The assessment combines the size of the current divergence relative to its history with a
Beta posterior of how often past cohorts converged. `realised_move` and
`moved_toward_fair` show, after the fact, whether that one cohort's forward moved toward
the fair value. One cohort is an anecdote, not evidence; the table is here to show what a
desk would have seen on that date.
"""
)

code(
    """
TP_EVOLVE = next(tp for tp in hold_targets
                 if (pd.Period(tp, "M") - MAX_FV_H).to_timestamp() > CUTOFF)
evo_rows = []
for (model, group), p in PANELS.items():
    ev = assess_signal_evolution(DivergencePanel(p.drop(columns=["group", "model"])), TP_EVOLVE)
    evo_rows.append(ev.assign(model=model, group=group))
EVO = pd.concat(evo_rows, ignore_index=True)
print(f"evolution of the assessment for target month {TP_EVOLVE} (all its forecast dates are in the holdout)")
print(EVO[["model", "group", "observation_date", "recommendation", "direction", "confidence",
           "current_divergence", "convergence_probability", "strength"]].round(3).to_string(index=False))
"""
, label="evolve")

md(
    """
### What this tells us

As settlement approaches, the remaining room for convergence shrinks, so the convergence
probability and the recommendation usually weaken even if the divergence stays the same
size. Differences between models for the same group come from different fair values;
differences between groups come from different data.
"""
)

# =========================================================================== step 10
md(
    """
## Step 10 — Mean reversion: half-life of the divergence

`estimate_half_life` fits an AR(1) to a divergence series and converts the coefficient
into a half-life (in months). We apply it to the divergence at a fixed horizon, ordered by
forecast date, over the whole sample. This is a descriptive diagnostic of persistence:
does a large divergence this month tend to be followed by a large divergence next month?
"""
)

code(
    """
rows = []
for (model, group), p in PANELS.items():
    for h in HORIZONS:
        s = p[p.relative_horizon == h].sort_values("observation_date")["divergence"].astype(float).values
        hl = estimate_half_life(s, method="ar1", ci=True, rng=SEED)
        rows.append({"model": model, "group": group, "h": h, "n": hl.n, "phi": hl.phi,
                     "half_life": hl.half_life, "mean_reverting": hl.is_mean_reverting,
                     "ci": None if hl.ci is None else tuple(round(x, 2) for x in hl.ci)})
HL = pd.DataFrame(rows)
print(HL.round(3).to_string(index=False))
print(f"\\nReading: {int(HL.mean_reverting.sum())} of {len(HL)} series are classed mean-reverting; "
      f"AR(1) coefficient ranges {HL.phi.min():.2f} to {HL.phi.max():.2f}.")
"""
, label="halflife")

md(
    """
### What this tells us

A coefficient near zero (or negative) means the divergence at a given horizon has little
month-to-month memory: each forecast date's disagreement is mostly new. That is
consistent with the generator, where each target month draws its own mispricing. A
half-life is only reported when the coefficient lies between 0 and 1; otherwise the
series is not persistent enough for the concept to apply.
"""
)

# =========================================================================== step 11
md(
    """
## Step 11 — Optimal entry timing (tuning slice)

`optimal_timing` ranks entry horizons M+1..M+3 by a convergence ratio (mean convergence
divided by its dispersion), holding each position to settlement. It runs on the tuning
slice only, because its answer is a choice we will carry into the holdout.
"""
)

code(
    """
rows, curves = [], []
for (model, group), p in PANELS.items():
    ta = optimal_timing(DivergencePanel(slice_panel(p, "tuning")), entry_horizons=HORIZONS,
                        exit_horizons=["settlement"], min_observations=5)
    curves.append(ta.timing_curve.assign(model=model, group=group))
    rows.append({"model": model, "group": group, "best_horizon": ta.best_horizon,
                 "ranking": ta.horizon_rankings})
TIMING = pd.DataFrame(rows)
TIMING_CURVE = pd.concat(curves, ignore_index=True)
print(TIMING.to_string(index=False))
print()
print(TIMING_CURVE[["model", "group", "horizon", "convergence_ratio", "hit_rate"]].round(3).to_string(index=False))
"""
, label="timing")

md(
    """
### What this tells us

The best horizon is the entry point with the most reliable convergence on the tuning
slice. If it is the longest horizon, that matches the generator's design (mispricing grows
with distance to settlement). `optimal_timing` uses its own convergence definition, so its
hit rates differ from the direction hit rates in Step 7.
"""
)

# =========================================================================== step 12
md(
    """
## Step 12 — Convergence by divergence size (tuning slice)

`convergence_by_quantile` buckets cohorts by the size of their entry divergence and reports
how much of the divergence closed by settlement. If the signal is real, large divergences
should close more (in absolute terms) than small ones. The convergence threshold is an
absolute amount; we set it to half the tuning-slice standard deviation of divergence for
each panel, so it scales with the data.
"""
)

code(
    """
rows = []
for (model, group), p in PANELS.items():
    tp_ = slice_panel(p, "tuning")
    thr = 0.5 * float(tp_.divergence.std(ddof=1))
    q = convergence_by_quantile(DivergencePanel(tp_), n_quantiles=3, horizons=HORIZONS, convergence_threshold=thr)
    rows.append(q.assign(model=model, group=group, threshold=thr))
CBQ = pd.concat(rows, ignore_index=True)
print(CBQ[["model", "group", "horizon", "quantile_label", "n_cohorts", "mean_entry_divergence",
           "mean_convergence", "convergence_rate"]].round(3).to_string(index=False))
top = CBQ[CBQ["quantile"] == CBQ["quantile"].max()].groupby("horizon").mean_convergence.mean()
bot = CBQ[CBQ["quantile"] == 1].groupby("horizon").mean_convergence.mean()
print("\\nReading: mean convergence, largest vs smallest divergence tercile, averaged over panels:")
print(pd.DataFrame({"largest": top, "smallest": bot}).round(3).to_string())
"""
, label="cbq")

md(
    """
### What this tells us

`mean_convergence` is the average reduction in absolute divergence from entry to
settlement. A small entry divergence has little room to shrink and can easily grow, so the
smallest tercile often shows negative convergence; the question is whether the largest
tercile shows clearly positive convergence. `convergence_rate` is a different quantity:
the share of cohorts whose divergence at settlement ends inside the absolute threshold.
That end-point is the fair value's own error, so the rate says little about size and is
often lowest in the top tercile, where the entry divergence started far from the
threshold; read size effects from `mean_convergence`. Each cell holds roughly a third of
the tuning cohorts, so the cell estimates are noisy.
"""
)

# =========================================================================== step 13
md(
    """
## Step 13 — Regime breaks and convergence failures

`detect_regime_breaks` runs a two-sided CUSUM on a rolling signal metric. The first 12
forecast dates set the in-control mean (the default of 24 would leave almost nothing to
monitor). We monitor the cohort compression rate and the rolling IC.
`detect_convergence_failures` flags cohorts whose absolute divergence was larger at the
nearest horizon than at the furthest one.
"""
)

code(
    """
rows = []
BREAKS = {}
for (model, group), p in PANELS.items():
    dp = DivergencePanel(p.drop(columns=["group", "model"]))
    for metric in ("compression_rate", "ic"):
        rb = detect_regime_breaks(dp, window=12, metric=metric)
        BREAKS[(model, group, metric)] = rb
        br = rb[rb.is_break]
        rows.append({"model": model, "group": group, "metric": metric, "dates_monitored": int(rb.cusum_pos.notna().sum()),
                     "n_break_dates": len(br), "first_break": None if br.empty else br.observation_date.min().date(),
                     "first_break_in": None if br.empty else ("tuning" if br.observation_date.min() <= CUTOFF else "holdout")})
RB = pd.DataFrame(rows)
print(RB.to_string(index=False))

rows = []
for (model, group), p in PANELS.items():
    for sl in ("tuning", "holdout"):
        cf = detect_convergence_failures(DivergencePanel(slice_panel(p, sl)))
        rows.append({"model": model, "group": group, "slice": sl, "cohorts": len(cf),
                     "failed": int(cf.failed.sum()), "failure_share": float(cf.failed.mean()),
                     "mean_failure_magnitude": float(cf.loc[cf.failed, "failure_magnitude"].mean()) if cf.failed.any() else 0.0})
CF = pd.DataFrame(rows)
print()
print(CF.round(3).to_string(index=False))
"""
, label="regime")

md(
    """
### What this tells us

A CUSUM break means the monitored metric drifted persistently away from its level in the
first year of forecasts. A break that appears during a period when fair values were still
learning (short training history) is expected; a break in the holdout would warn that the
signal's behaviour changed after tuning. The failure share is the fraction of cohorts
whose disagreement with the forward widened into settlement; if fair values were
uninformative, roughly half would widen.
"""
)

# =========================================================================== step 14
md(
    """
## Step 14 — Bayesian convergence probabilities and their calibration

`posterior_convergence_probability` treats each tuning cohort as one trial: did the
absolute divergence fall to half its entry size or less by settlement? With a uniform prior
this gives a Beta posterior per model, group and horizon.
`hierarchical_convergence_probability` then treats the two groups as exchangeable cohorts
of a common population (partial pooling), which widens the interval if the groups differ.
Finally `calibration_report` checks whether the tuning posterior means are calibrated
against what happened to the holdout cohorts.
"""
)

code(
    """
def converged(pdf, h, rel=0.5):
    e = pdf[pdf.relative_horizon == h].set_index("target_period")["divergence"].astype(float)
    x = pdf[pdf.relative_horizon == 0].set_index("target_period")["divergence"].astype(float)
    idx = e.index.intersection(x.index)
    e, x = e.loc[idx], x.loc[idx]
    ok = e.notna() & x.notna() & (e != 0)
    return (x[ok].abs() <= rel * e[ok].abs()).astype(int)


rows = []
for (model, group), p in PANELS.items():
    for sl in ("tuning", "holdout"):
        sp = slice_panel(p, sl)
        for h in HORIZONS:
            post = posterior_convergence_probability(DivergencePanel(sp), h, convergence_threshold=0.5, min_observations=3)
            lo, hi = post.credible_interval(0.95)
            mine = converged(sp, h)
            rows.append({"model": model, "group": group, "slice": sl, "h": h, "n": post.n_observations,
                         "successes": int(round(post.alpha - 1)), "post_mean": post.mean,
                         "ci_lo": lo, "ci_hi": hi, "check_successes": int(mine.sum()), "check_n": len(mine)})
POST = pd.DataFrame(rows)
POST["check_ok"] = (POST.successes == POST.check_successes) & (POST.n == POST.check_n)
print(POST.round(3).to_string(index=False))
print("\\nindependent recount matches the posterior's successes and trials in every cell:", bool(POST.check_ok.all()))
"""
, label="posterior")

code(
    """
rows = []
for model in MODELS:
    for h in HORIZONS:
        t = POST[(POST.model == model) & (POST.slice == "tuning") & (POST.h == h)].set_index("group").loc[GROUPS]
        hp = hierarchical_convergence_probability(t.successes.values, t.n.values, cohort_labels=GROUPS,
                                                  horizon=h, method="moments")
        hlo, hhi = hp.credible_interval(0.95)
        hm = hierarchical_convergence_probability(t.successes.values, t.n.values, cohort_labels=GROUPS,
                                                  horizon=h, method="mle")
        mlo, mhi = hm.credible_interval(0.95)
        s, n = int(t.successes.sum()), int(t.n.sum())
        plo, phi_ = stats.beta(1 + s, 1 + n - s).interval(0.95)
        rows.append({"model": model, "h": h, "successes": s, "trials": n,
                     "pooled_mean": (1 + s) / (2 + n), "pooled_lo": plo, "pooled_hi": phi_,
                     "hier_mean": hp.population_mean, "hier_lo": hlo, "hier_hi": hhi,
                     "concentration": hp.concentration, "mle_lo": mlo, "mle_hi": mhi,
                     **{f"shrunk_{g}": cp.mean for g, cp in zip(GROUPS, hp.cohort_posteriors)}})
HIER = pd.DataFrame(rows)
print(HIER.round(3).to_string(index=False))
HIER["hier_width"] = HIER.hier_hi - HIER.hier_lo
HIER["pooled_width"] = HIER.pooled_hi - HIER.pooled_lo
narrow = HIER[HIER.hier_width < 0.5 * HIER.pooled_width]
print(f"\\nReading: in {len(narrow)} of {len(HIER)} rows the hierarchical interval is less than half the width of "
      f"the pooled interval; those rows have estimated concentration {narrow.concentration.min():.0f} or more "
      f"(two groups with nearly equal observed rates)." if len(narrow) else
      "\\nReading: the hierarchical interval is at least half the pooled width in every row.")
"""
, label="hier")

code(
    """
rows = []
CAL = {}
for model in MODELS:
    preds, outs = [], []
    for group in GROUPS:
        for h in HORIZONS:
            q = float(POST[(POST.model == model) & (POST.group == group) & (POST.slice == "tuning") & (POST.h == h)].post_mean.iloc[0])
            o = converged(slice_panel(PANELS[(model, group)], "holdout"), h)
            preds += [q] * len(o)
            outs += o.tolist()
    rep = calibration_report(np.array(preds), np.array(outs), n_bins=5)
    CAL[model] = rep
    rows.append({"model": model, "holdout_cohort_trials": rep.n_observations, "mean_predicted": float(np.mean(preds)),
                 "realised_rate": float(np.mean(outs)), "brier": rep.brier_score,
                 "ece": rep.expected_calibration_error})
CALIB = pd.DataFrame(rows)
print(CALIB.round(4).to_string(index=False))
for model in MODELS:
    print(f"\\nreliability table, {model}")
    print(CAL[model].to_frame().round(3).to_string(index=False))
"""
, label="calib")

md(
    """
### What this tells us

The posterior table gives, per horizon, how often divergences halved by settlement and
how uncertain that rate is; the independent recount confirms the library's success count.
The hierarchical estimate needs care here. With only two groups, the between-group
variance is estimated from two numbers. When the two observed rates are nearly equal the
estimator concludes there is no between-group variance, sets a very large concentration,
and returns an interval much narrower than the pooled one (the reading line counts those
rows). That narrowness reflects the estimator's response to two near-identical groups, not
real certainty: the pooled interval is the more honest summary of uncertainty here.
Where the two groups differ, the hierarchical and pooled intervals are similar. In the calibration table, an expected calibration error near zero means
the tuning-slice convergence rates carried over to the holdout; a large gap between
`mean_predicted` and `realised_rate` means the convergence behaviour shifted. With few
holdout trials the reliability bins are thin.
"""
)

# =========================================================================== step 15
md(
    """
## Step 15 — Trading the signal: holdout versus random entries

Rules are chosen on the tuning slice and frozen before the holdout is scored:

1. **Entry horizon** — the horizon with the highest pooled tuning IC for that model.
2. **Default parameters** — `default_trade_params` computed on the tuning slice: entry
   threshold one standard deviation of divergence, cost 5% of the settlement standard
   deviation, exit when half the entry divergence has closed, stop at twice the entry
   divergence, no slippage. These are assumptions, not market estimates.
3. **Threshold multiplier** — 0.5, 1.0 or 1.5 times the default threshold, whichever gives
   the highest tuning net PnL (ties go to the smaller multiplier).

Both groups trade in one book (one position per group and target month). The holdout is
then simulated once with `simulate_trades` and compared with `random_entry_baseline`
(1,000 random draws of the same number of trades from the same candidate cohorts, random
direction, identical exits and costs). The model with the higher pooled tuning IC at its
chosen horizon is named the primary model before the holdout is scored.
"""
)

code(
    """
THRESH_GRID = (0.5, 1.0, 1.5)
TUNE_RANGE = (pd.Timestamp(TUNE_ASOF[0]), CUTOFF)
HOLD_RANGE = (CUTOFF + pd.Timedelta(days=1), pd.Timestamp(HOLD_ASOF[-1]))


def stacked(panels, model):
    return pd.concat([panels[(model, g)].drop(columns="model") for g in GROUPS], ignore_index=True)


def trade_study(panels, sig, model, n_sims=1000):
    tune_ic = sig[(sig.model == model) & (sig.group == "pooled") & (sig.slice == "tuning")].set_index("h").ic
    h_star = int(tune_ic.idxmax())
    full = stacked(panels, model)
    params = default_trade_params(full, TUNING_FRACTION, entry_horizon=h_star)
    assert pd.Timestamp(params["tuning_cutoff"]) == CUTOFF
    kw = {k: params[k] for k in ("cost_per_trade", "exit_fraction", "stop_multiple", "slippage_frac")}
    trials = []
    for mult in THRESH_GRID:
        r = simulate_trades(full, h_star, mult * params["entry_threshold"], entry_date_range=TUNE_RANGE, **kw)
        trials.append({"mult": mult, "threshold": mult * params["entry_threshold"], "n_trades": r.metrics["n_trades"],
                       "total_pnl": r.metrics["total_pnl"], "hit_rate": r.metrics["hit_rate"]})
    trials = pd.DataFrame(trials)
    best = trials.sort_values(["total_pnl", "mult"], ascending=[False, True]).iloc[0]
    thr = float(best.threshold)
    tune_res = simulate_trades(full, h_star, thr, entry_date_range=TUNE_RANGE, **kw)
    hold_res = simulate_trades(full, h_star, thr, entry_date_range=HOLD_RANGE, **kw)
    return {"model": model, "h_star": h_star, "tune_ic": float(tune_ic.max()), "params": params,
            "trials": trials, "mult": float(best.mult), "threshold": thr, "tune": tune_res, "hold": hold_res,
            "tune_base": random_entry_baseline(tune_res, n_sims=n_sims, seed=0),
            "hold_base": random_entry_baseline(hold_res, n_sims=n_sims, seed=0)}


STUDY = {m: trade_study(PANELS, SIG, m) for m in MODELS}
PRIMARY = max(MODELS, key=lambda m: STUDY[m]["tune_ic"])
for m in MODELS:
    s = STUDY[m]
    print(f"{m}: entry M+{s['h_star']} (pooled tuning IC {s['tune_ic']:.3f}), threshold x{s['mult']} = {s['threshold']:.3f}, "
          f"cost/trade {s['params']['cost_per_trade']:.3f}")
    print(s["trials"].round(3).to_string(index=False))
print("\\nprimary model (chosen on tuning IC before scoring the holdout):", PRIMARY)
print("assumptions:", "; ".join(STUDY[PRIMARY]["params"]["assumptions"]))
"""
, label="tradesetup")

code(
    """
rows = []
for m in MODELS:
    s = STUDY[m]
    for sl, res, base in (("tuning", s["tune"], s["tune_base"]), ("holdout", s["hold"], s["hold_base"])):
        rows.append({"model": m, "primary": m == PRIMARY, "slice": sl, "entry_h": s["h_star"],
                     "n_trades": res.metrics["n_trades"], "candidates": res.n_candidates,
                     "net_pnl": res.metrics["total_pnl"], "hit_rate": res.metrics["hit_rate"],
                     "max_drawdown": res.metrics["max_drawdown"], "random_mean": base["baseline_mean"],
                     "random_sd": base["baseline_std"], "percentile": base["percentile"], "p_value": base["p_value"]})
TRADE = pd.DataFrame(rows)
TRADE["beats_random_mean"] = TRADE.net_pnl > TRADE.random_mean
print(TRADE.round(3).to_string(index=False))
ph = TRADE[(TRADE.model == PRIMARY) & (TRADE.slice == "holdout")].iloc[0]
print(f"\\nReading: primary model {PRIMARY} on the holdout made {int(ph.n_trades)} trades, net PnL {ph.net_pnl:.3f} "
      f"versus a random-entry mean of {ph.random_mean:.3f} (percentile {ph.percentile:.3f}, p = {ph.p_value:.3f}).")
"""
, label="trade")

code(
    """
led = STUDY[PRIMARY]["hold"].ledger
print(f"holdout ledger, {PRIMARY}")
print(led[["group", "target_period", "entry_date", "exit_date", "direction", "entry_divergence", "entry_price",
           "exit_price", "exit_reason", "gross_pnl", "cost", "net_pnl"]].round(3).to_string(index=False))
"""
, label="ledger")

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=("Cumulative net PnL (tuning then holdout)",
                                                    "Holdout net PnL vs random entries (mean ± 1 sd)"))
colors = {"linear_reg": "#1f6f8b", "boost_tree": "#c0611b"}
for m in MODELS:
    s = STUDY[m]
    l = pd.concat([s["tune"].ledger, s["hold"].ledger]).sort_values(["exit_date", "entry_date"])
    if len(l):
        fig.add_trace(go.Scatter(x=l.exit_date, y=l.net_pnl.cumsum(), mode="lines+markers", line_shape="hv",
                                 name=f"{m} equity", line=dict(color=colors[m])), row=1, col=1)
    hb = s["hold_base"]
    fig.add_trace(go.Bar(x=[f"{m} random"], y=[hb["baseline_mean"]],
                         error_y=dict(type="data", array=[hb["baseline_std"] if np.isfinite(hb["baseline_std"]) else 0]),
                         marker_color="#9a9a9a", name=f"{m} random"), row=1, col=2)
    fig.add_trace(go.Bar(x=[f"{m} signal"], y=[s["hold"].metrics["total_pnl"]], marker_color=colors[m],
                         name=f"{m} signal"), row=1, col=2)
fig.add_vline(x=CUTOFF, line_dash="dash", line_color="red", row=1, col=1)
fig.update_layout(height=430, width=1050, showlegend=True)
print(save_plotly(fig, "e2e-05-equity-and-baseline"))
fig.show()
"""
, label="equity")

md(
    """
### What this tells us

The trade table is the test of the second hypothesis. `percentile` is the share of random
books that earned less than the signal book; `p_value` is the share that earned at least as
much. A signal book that beats the random mean but sits near the middle of the random
distribution has not shown skill: with few holdout trades, random books scatter widely. The
equity curve shows when the profit or loss accrued, and the ledger lists every holdout
trade so each number can be traced. The cost assumption matters: at 5% of the settlement
standard deviation per trade it is small relative to typical divergences, so a negative
net PnL here would come from the direction calls, not from costs.
"""
)

# =========================================================================== EDA
md(
    """
# Signal evolution — exploratory analysis

The tests above compress the signal into a few numbers per slice. This section looks at
how the signal behaves through time: whether its strength drifts, how divergence is
distributed at each forecast date, how individual cohorts converge, whether some regimes
carry more signal than others, and how the tuning and holdout slices compare. Plots here
use the full sample (both slices) unless labelled otherwise; they describe, they do not
test.
"""
)

md(
    """
## E1 — Rolling information coefficient

For each model, group and horizon, cohorts are ordered by entry date and a Spearman IC is
computed over a trailing window of 8 cohorts. The red line marks the tuning / holdout
cutoff.
"""
)

code(
    """
WIN = 8


def full_pairs(model, group, h):
    return pairs(PANELS[(model, group)].drop(columns=["group", "model"]), h)


roll_rows = []
for model in MODELS:
    for group in GROUPS:
        for h in HORIZONS:
            pr = full_pairs(model, group, h)
            for i in range(WIN, len(pr) + 1):
                w = pr.iloc[i - WIN:i]
                hit = float((np.sign(w["div"]) == np.sign(w["move"])).mean())
                ic = float(stats.spearmanr(w["div"], w["move"]).statistic)
                roll_rows.append({"model": model, "group": group, "h": h, "entry_date": w.entry_date.iloc[-1],
                                  "rolling_ic": ic, "rolling_hit": hit})
ROLL = pd.DataFrame(roll_rows)

fig = make_subplots(rows=2, cols=2, shared_yaxes=True,
                    subplot_titles=[f"{m} — {g}" for m in MODELS for g in GROUPS])
hcol = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3"}
for i, m in enumerate(MODELS, start=1):
    for j, g in enumerate(GROUPS, start=1):
        for h in HORIZONS:
            d = ROLL[(ROLL.model == m) & (ROLL.group == g) & (ROLL.h == h)]
            fig.add_trace(go.Scatter(x=d.entry_date, y=d.rolling_ic, mode="lines", name=f"M+{h}",
                                     line=dict(color=hcol[h]), showlegend=(i == 1 and j == 1)), row=i, col=j)
        fig.add_hline(y=0, line_color="black", line_width=1, row=i, col=j)
        fig.add_vline(x=CUTOFF, line_dash="dash", line_color="red", row=i, col=j)
fig.update_layout(height=650, width=1050, title=f"Rolling {WIN}-cohort IC by entry date")
print(save_plotly(fig, "e2e-05-rolling-ic"))
fig.show()
summ = ROLL.assign(slice=np.where(ROLL.entry_date <= CUTOFF, "tuning", "holdout")).groupby(["model", "h", "slice"]).rolling_ic.agg(["mean", "min", "max"])
print(summ.round(3).to_string())
"""
, label="rollic")

md(
    """
### What this tells us

The rolling IC shows whether the signal is steady or comes in bursts. An 8-cohort window
is short, so swings of ±0.5 are within what noise alone produces; what matters is whether
a horizon's line stays mostly above zero. Windows ending after the cutoff mix late tuning
cohorts with holdout cohorts, so the right-hand end of each line is a blend, not a pure
holdout estimate.
"""
)

md(
    """
## E2 — Rolling hit rate

Same windows, now counting the share of cohorts whose forward moved toward the fair value.
"""
)

code(
    """
fig = make_subplots(rows=2, cols=2, shared_yaxes=True,
                    subplot_titles=[f"{m} — {g}" for m in MODELS for g in GROUPS])
for i, m in enumerate(MODELS, start=1):
    for j, g in enumerate(GROUPS, start=1):
        for h in HORIZONS:
            d = ROLL[(ROLL.model == m) & (ROLL.group == g) & (ROLL.h == h)]
            fig.add_trace(go.Scatter(x=d.entry_date, y=d.rolling_hit, mode="lines", name=f"M+{h}",
                                     line=dict(color=hcol[h]), showlegend=(i == 1 and j == 1)), row=i, col=j)
        fig.add_hline(y=0.5, line_color="black", line_width=1, line_dash="dot", row=i, col=j)
        fig.add_vline(x=CUTOFF, line_dash="dash", line_color="red", row=i, col=j)
fig.update_layout(height=650, width=1050, title=f"Rolling {WIN}-cohort hit rate by entry date")
print(save_plotly(fig, "e2e-05-rolling-hit-rate"))
fig.show()
above = ROLL.groupby(["model", "h"]).rolling_hit.apply(lambda s: float((s > 0.5).mean()))
print("share of rolling windows with hit rate above 0.5:")
print(above.unstack().round(3).to_string())
"""
, label="rollhit")

md(
    """
### What this tells us

With 8 cohorts per window the hit rate moves in steps of 0.125, so a window at 0.625 is
five hits out of eight, and a fair coin produces five or more hits out of eight about 36%
of the time (93 of 256 sequences). The printed
share tells us how often each horizon spent above a coin flip; a horizon whose share is
well above one half is consistently pointing the right way.
"""
)

md(
    """
## E3 — Divergence distribution by forecast date

Box plots of divergence (fair value minus forward, all horizons M+0..M+3) at each
forecast date, for the primary model. A stable signal should have a distribution centred
near zero with a roughly constant spread; drift in the centre would mean the fair value
is systematically above or below the forward.
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=GROUPS)
for j, g in enumerate(GROUPS, start=1):
    p = PANELS[(PRIMARY, g)]
    for v, d in p.groupby("observation_date"):
        fig.add_trace(go.Box(y=d.divergence, x=[v] * len(d), name=str(v.date()), marker_color="#1f6f8b" if v <= CUTOFF else "#c0611b",
                             showlegend=False, boxpoints="all", jitter=0.2), row=1, col=j)
    fig.add_vline(x=CUTOFF, line_dash="dash", line_color="red", row=1, col=j)
fig.update_layout(height=430, width=1100, title=f"Divergence by forecast date ({PRIMARY}; blue tuning, orange holdout)")
print(save_plotly(fig, "e2e-05-divergence-by-asof"))
fig.show()
DIST = pd.concat([PANELS[(PRIMARY, g)].assign(slice=lambda d: np.where(d.observation_date <= CUTOFF, "tuning", "holdout"))
                  for g in GROUPS])
print(DIST.groupby(["group", "slice"]).divergence.describe().round(3).to_string())
by_date = DIST.groupby(["group", "observation_date"]).divergence.median()
drift = {g: float(stats.spearmanr(np.arange(len(by_date[g])), by_date[g].values).statistic) for g in GROUPS}
print("\\nrank correlation of the median divergence with time:", {g: round(v, 3) for g, v in drift.items()})
"""
, label="divdist")

md(
    """
### What this tells us

The summary table gives the centre and spread of divergence in each slice. A mean far from
zero would indicate a level bias in the fair value (for example, from the 12-month-average
assumption for non-calendar inputs). The rank correlation of the median divergence with
time measures drift: values near zero mean no trend, values near ±1 mean the fair value
moved steadily away from the forward.
"""
)

md(
    """
## E4 — Cohort paths

Each line is one target month: its divergence at M+3, M+2, M+1 and at settlement (M+0),
for the primary model. Tuning cohorts are blue, holdout cohorts orange. Converging cohorts
slope toward zero; the right panel shows the share of cohorts whose absolute divergence at
settlement is smaller than at entry, by entry horizon and slice.
"""
)

code(
    """
fig = make_subplots(rows=1, cols=3, subplot_titles=GROUPS + ["Share with |div| smaller at settlement"])
for j, g in enumerate(GROUPS, start=1):
    p = PANELS[(PRIMARY, g)]
    for tp, c in p.groupby("target_period"):
        c = c.sort_values("relative_horizon", ascending=False)
        if len(c) < 2:
            continue
        entry = c.observation_date.min()
        fig.add_trace(go.Scatter(x=-c.relative_horizon, y=c.divergence, mode="lines+markers",
                                 line=dict(color="#1f6f8b" if entry <= CUTOFF else "#c0611b", width=1),
                                 opacity=0.6, showlegend=False, name=tp), row=1, col=j)
    fig.add_hline(y=0, line_color="black", line_width=1, row=1, col=j)
rows = []
for g in GROUPS:
    for sl in ("tuning", "holdout"):
        sp = slice_panel(PANELS[(PRIMARY, g)], sl)
        x = sp[sp.relative_horizon == 0].set_index("target_period").divergence.abs()
        for h in HORIZONS:
            e = sp[sp.relative_horizon == h].set_index("target_period").divergence.abs()
            idx = e.index.intersection(x.index)
            rows.append({"group": g, "slice": sl, "h": h, "n": len(idx),
                         "share_shrunk": float((x.loc[idx] < e.loc[idx]).mean()) if len(idx) else np.nan})
SHRINK = pd.DataFrame(rows)
for sl, col in (("tuning", "#1f6f8b"), ("holdout", "#c0611b")):
    d = SHRINK[SHRINK.slice == sl].groupby("h").apply(lambda x: np.average(x.share_shrunk, weights=x.n), include_groups=False)
    fig.add_trace(go.Bar(x=[f"M+{h}" for h in d.index], y=d.values, name=sl, marker_color=col), row=1, col=3)
fig.update_xaxes(title_text="months to settlement (negative)", row=1, col=1)
fig.update_layout(height=430, width=1150, title=f"Cohort divergence paths ({PRIMARY})")
print(save_plotly(fig, "e2e-05-cohort-paths"))
fig.show()
print(SHRINK.round(3).to_string(index=False))
"""
, label="cohorts")

md(
    """
### What this tells us

At settlement the forward equals the settlement, so the M+0 divergence is just the fair
value's own error. A cohort's absolute divergence shrinks only if the fair value is closer
to settlement than the forward was at entry. The share table makes this concrete: shares
above one half mean most cohorts converged toward the fair value, shares near or below one
half mean the forward was as often right as the model.
"""
)

md(
    """
## E5 — Signal strength by regime

Three ways to split the cohorts, each defined without looking at outcomes:

- **Season:** winter target months (December–March, from the calendar) versus the rest.
- **Entry divergence size:** above versus below the tuning-slice median absolute divergence
  for that model, group and horizon.
- **CUSUM regime:** before versus after the first compression-rate break found in Step 13
  for that model and group (if one was found).

Also shown: the `strength` label that `assess_signal_evolution` assigns at M+1 entry, cross
tabulated against whether the forward then moved toward fair value.
"""
)

code(
    """
WINTER_MONTHS = {12, 1, 2, 3}
rows = []
for model in MODELS:
    for group in GROUPS:
        brk = BREAKS[(model, group, "compression_rate")]
        first_break = brk[brk.is_break].observation_date.min() if brk.is_break.any() else pd.NaT
        tune = slice_panel(PANELS[(model, group)], "tuning")
        for h in HORIZONS:
            pr = full_pairs(model, group, h)
            med = float(pairs(tune, h)["div"].abs().median())
            pr["season"] = np.where(pd.PeriodIndex(pr.target_period, freq="M").month.isin(WINTER_MONTHS), "winter", "other")
            pr["size"] = np.where(pr["div"].abs() > med, "large", "small")
            pr["cusum"] = ("no break" if pd.isna(first_break) else
                           np.where(pr.entry_date < first_break, "pre-break", "post-break"))
            pr["hit"] = (np.sign(pr["div"]) == np.sign(pr["move"])).astype(int)
            pr["model"], pr["group"], pr["h"] = model, group, h
            rows.append(pr)
REG = pd.concat(rows, ignore_index=True)


def regime_stats(col):
    out = []
    for (model, h, lvl), d in REG.groupby(["model", "h", col]):
        ic = float(stats.spearmanr(d["div"], d["move"]).statistic) if len(d) > 2 else np.nan
        out.append({"model": model, "h": h, "regime": f"{col}={lvl}", "n": len(d), "ic": ic, "hit_rate": d.hit.mean()})
    return pd.DataFrame(out)


REGIME = pd.concat([regime_stats(c) for c in ("season", "size", "cusum")], ignore_index=True)
print(REGIME.round(3).to_string(index=False))

fig = make_subplots(rows=1, cols=2, subplot_titles=[f"IC by regime — {m} (groups pooled)" for m in MODELS], shared_yaxes=True)
for j, m in enumerate(MODELS, start=1):
    d = REGIME[REGIME.model == m]
    for h in HORIZONS:
        x = d[d.h == h]
        fig.add_trace(go.Bar(x=x.regime, y=x.ic, name=f"M+{h}", marker_color=hcol[h], showlegend=(j == 1)), row=1, col=j)
fig.update_layout(barmode="group", height=450, width=1150)
print(save_plotly(fig, "e2e-05-ic-by-regime"))
fig.show()
"""
, label="regimes")

code(
    """
ev_rows = []
n_skipped = 0
for model in MODELS:
    for group in GROUPS:
        p = PANELS[(model, group)].drop(columns=["group", "model"])
        dp = DivergencePanel(p)
        hit = pairs(p, 1).set_index("target_period")
        for tp in hit.index:
            try:
                ev = assess_signal_evolution(dp, tp)
            except InsufficientDataError:
                n_skipped += 1
                continue
            entry = (pd.Period(tp, "M") - 1).to_timestamp()
            row = ev[ev.observation_date == entry]
            if row.empty:
                n_skipped += 1
                continue
            ev_rows.append({"model": model, "group": group, "target_period": tp, "strength": row.strength.iloc[0],
                            "recommendation": row.recommendation.iloc[0],
                            "hit": int(np.sign(hit.loc[tp, "div"]) == np.sign(hit.loc[tp, "move"])),
                            "slice": "tuning" if entry <= CUTOFF else "holdout"})
STRENGTH = pd.DataFrame(ev_rows)
print(f"M+1 entries assessed: {len(STRENGTH)} (skipped for insufficient history: {n_skipped})")
print(STRENGTH.groupby(["model", "strength"]).hit.agg(["count", "mean"]).round(3).to_string())
print()
print(STRENGTH.groupby(["model", "recommendation"]).hit.agg(["count", "mean"]).round(3).to_string())
"""
, label="strength")

md(
    """
### What this tells us

If the signal were stronger in one regime, its IC and hit rate there would be visibly
higher across horizons and for both models. Regime cells hold far fewer cohorts than the
full sample, so a difference has to be large and consistent before it means anything.
The size split is the most direct check of the signal's logic: large divergences should
carry more information than small ones. The strength cross-tab asks whether the
library's own strength label sorts cohorts by their realised hit rate; if hit rates do not
rise with strength, the label is not adding information on this data.
"""
)

md(
    """
## E6 — Tuning versus holdout

The same statistics side by side for the two slices: IC and hit rate per horizon (groups
pooled) and the distribution of absolute entry divergence. A signal that is real and
stable should look similar in both slices; a much weaker holdout would suggest the tuning
numbers were flattered by noise or by in-sample choices.
"""
)

code(
    """
pooled = SIG[SIG.group == "pooled"]
fig = make_subplots(rows=1, cols=3, subplot_titles=("IC by horizon (groups pooled)", "Hit rate by horizon",
                                                    f"|entry divergence| by slice ({PRIMARY})"))
for m, dash in zip(MODELS, ("solid", "dot")):
    for sl, col in (("tuning", "#1f6f8b"), ("holdout", "#c0611b")):
        d = pooled[(pooled.model == m) & (pooled.slice == sl)]
        fig.add_trace(go.Scatter(x=d.h, y=d.ic, mode="lines+markers", name=f"{m} {sl}",
                                 line=dict(color=col, dash=dash)), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.h, y=d.hit_rate, mode="lines+markers", name=f"{m} {sl}",
                                 line=dict(color=col, dash=dash), showlegend=False), row=1, col=2)
for sl, col in (("tuning", "#1f6f8b"), ("holdout", "#c0611b")):
    vals = pd.concat([pairs(slice_panel(PANELS[(PRIMARY, g)], sl), h)["div"].abs() for g in GROUPS for h in HORIZONS])
    fig.add_trace(go.Box(y=vals, name=sl, marker_color=col, showlegend=False), row=1, col=3)
fig.add_hline(y=0, line_color="black", line_width=1, row=1, col=1)
fig.add_hline(y=0.5, line_color="black", line_width=1, line_dash="dot", row=1, col=2)
fig.update_layout(height=430, width=1150)
print(save_plotly(fig, "e2e-05-tuning-vs-holdout"))
fig.show()
cmp_ = pooled.pivot_table(index=["model", "h"], columns="slice", values=["ic", "hit_rate", "n"])
print(cmp_.round(3).to_string())
n_up = int((cmp_[("ic", "holdout")] > cmp_[("ic", "tuning")]).sum())
print(f"\\nReading: the holdout IC is above the tuning IC in {n_up} of {len(cmp_)} model/horizon cells.")
"""
, label="tvh")

md(
    """
### What this tells us

The reading line counts how often the holdout IC exceeds the tuning IC. A holdout that is
weaker everywhere would be the usual sign that tuning-slice choices flattered the
in-sample numbers; a holdout that is as strong or stronger says the signal did not decay
after tuning. Either way, holdout points rest on far fewer cohorts (column `n`), so a
single cohort can swing them noticeably, and the M+1 holdout IC stays small in both
slices. The box plot checks a simpler thing: whether the
holdout simply had smaller divergences to work with.
"""
)

# =========================================================================== control
md(
    """
## Control — the same pipeline against an efficient forward

The generator also offers `variant="null"`: identical random draws, but no planted
mispricing, so the forward is an unbiased (martingale) forecast of settlement and no
fair value should be able to predict its move. Running the same pipeline on it shows what
our statistics look like when there is nothing to find. Fair values are refit (cached) and
the trade rules are re-chosen on the tuning slice by the same procedure.
"""
)

code(
    """
FWD_N, SETT_N = generator_curves("null")
PANELS_N, n_built_n = load_or_build("null", FWD_N, SETT_N)
SIG_N = signal_table(PANELS_N)
STUDY_N = {m: trade_study(PANELS_N, SIG_N, m) for m in MODELS}
print(f"null panels: {n_built_n} built")
print("holdout, efficient forward:")
print(SIG_N[(SIG_N.slice == "holdout")][["model", "group", "h", "n", "ic", "hit_rate", "p_holm", "significant"]]
      .round(4).to_string(index=False))
ctrl = pd.DataFrame([{"model": m, "forward": lab, "holdout_trades": st[m]["hold"].metrics["n_trades"],
                      "holdout_net_pnl": st[m]["hold"].metrics["total_pnl"],
                      "random_mean": st[m]["hold_base"]["baseline_mean"],
                      "percentile": st[m]["hold_base"]["percentile"]}
                     for lab, st in (("planted", STUDY), ("efficient", STUDY_N)) for m in MODELS])
print()
print(ctrl.round(3).to_string(index=False))
print(f"\\nReading: significant holdout rows, planted forward {int(SIG[SIG.slice == 'holdout'].significant.sum())}, "
      f"efficient forward {int(SIG_N[SIG_N.slice == 'holdout'].significant.sum())}.")
"""
, label="control")

md(
    """
### What this tells us

Against the efficient forward, any significant row is a false positive and any profitable
book is luck. Comparing the two runs separates what the planted mispricing contributes from
what noise produces with this sample size. If the two runs look alike, the sample is too
small for these tests to tell a real signal from none.
"""
)

# =========================================================================== summary
md(
    """
## What the evidence showed

The cell below assembles the headline numbers from the tables above and writes the
evidence record for this notebook.
"""
)

code(
    """
CELLS = __CELLS__
evidence = []
for _, r in SIG[(SIG.slice == "holdout") & (SIG.h == 1)].iterrows():
    evidence.append({"prior": "P5", "group": r.group,
                     "claim": f"{r.model} {r.group} M+1 holdout IC (n={r.n}); Holm p across M+1..M+3 < 0.05?",
                     "value": f"IC={r.ic:.4f}, p_holm={r.p_holm:.4f}, significant={bool(r.significant)}",
                     "grade": "A", "cell": f"cell {CELLS['p5']} (Step 7)"})
for _, r in SIG[(SIG.slice == "tuning") & (SIG.h == 1) & (SIG.group == "pooled")].iterrows():
    evidence.append({"prior": "P5", "group": "pooled",
                     "claim": f"{r.model} pooled M+1 tuning IC (in-sample, n={r.n})",
                     "value": f"IC={r.ic:.4f}, p_holm={r.p_holm:.4f}",
                     "grade": "B", "cell": f"cell {CELLS['sig']} (Step 7)"})
for _, r in INF[(INF.slice == "holdout") & (INF.h == 1)].iterrows():
    evidence.append({"prior": "P5", "group": "pooled",
                     "claim": f"{r.model} M+1 holdout HAC slope / hit-rate 95% bootstrap CI (n={r.n})",
                     "value": f"slope={r.slope:.4f}, hac_p={r.hac_p:.4f}, hit={r.hit_rate:.3f} [{r.boot_lo:.3f}, {r.boot_hi:.3f}]",
                     "grade": "A", "cell": f"cell {CELLS['hac']} (Step 8)"})
for _, r in TRADE[TRADE.slice == "holdout"].iterrows():
    evidence.append({"prior": "P6", "group": "both (one book)",
                     "claim": f"{r.model}{' (primary)' if r.primary else ''} holdout net PnL vs random-entry baseline, entry M+{r.entry_h}",
                     "value": f"trades={r.n_trades}, net_pnl={r.net_pnl:.4f}, random_mean={r.random_mean:.4f}, "
                              f"percentile={r.percentile:.3f}, p={r.p_value:.3f}, beats_mean={bool(r.beats_random_mean)}",
                     "grade": "A", "cell": f"cell {CELLS['trade']} (Step 15)"})
for _, r in TRADE[TRADE.slice == "tuning"].iterrows():
    evidence.append({"prior": "P6", "group": "both (one book)",
                     "claim": f"{r.model} tuning net PnL vs random-entry baseline (in-sample)",
                     "value": f"trades={r.n_trades}, net_pnl={r.net_pnl:.4f}, random_mean={r.random_mean:.4f}, percentile={r.percentile:.3f}",
                     "grade": "B", "cell": f"cell {CELLS['trade']} (Step 15)"})
for _, r in ctrl[ctrl.forward == "efficient"].iterrows():
    evidence.append({"prior": "P6", "group": "both (one book)",
                     "claim": f"{r.model} control: holdout net PnL against the efficient (null) forward",
                     "value": f"trades={r.holdout_trades}, net_pnl={r.holdout_net_pnl:.4f}, percentile={r.percentile:.3f}",
                     "grade": "A", "cell": f"cell {CELLS['control']} (Control)"})
evidence.append({"prior": "P6", "group": "both", "claim": "equity curve and holdout-vs-random bar chart",
                 "value": "see figure e2e-05-equity-and-baseline", "grade": "C", "cell": f"cell {CELLS['equity']} (Step 15)"})

p5_rows = SIG[(SIG.slice == "holdout") & (SIG.h == 1)]
ph = TRADE[(TRADE.model == PRIMARY) & (TRADE.slice == "holdout")].iloc[0]
summary = pd.DataFrame([
    {"question": "M+1 holdout IC survives Holm (any model/group row)", "answer": bool(p5_rows.significant.any()),
     "detail": f"{int(p5_rows.significant.sum())}/{len(p5_rows)} rows; IC {p5_rows.ic.min():.3f}..{p5_rows.ic.max():.3f}"},
    {"question": f"Primary model ({PRIMARY}) holdout book beats random-entry mean", "answer": bool(ph.beats_random_mean),
     "detail": f"net {ph.net_pnl:.3f} vs {ph.random_mean:.3f}, percentile {ph.percentile:.3f}, p {ph.p_value:.3f}, {int(ph.n_trades)} trades"},
    {"question": "Primary holdout book in the top 5% of random books", "answer": bool(ph.percentile >= 0.95),
     "detail": f"percentile {ph.percentile:.3f}"},
    {"question": "Any significant holdout row against the efficient forward (false positive)",
     "answer": bool(SIG_N[SIG_N.slice == "holdout"].significant.any()), "detail": "control"},
])
print(summary.to_string(index=False))

payload = {
    "priors_tested": ["P5", "P6"],
    "evidence": evidence,
    "information_set": "asof",
    "groups": GROUPS,
    "models": MODELS,
    "features": FEATURES,
    "forward_source": "generate_forward_settlement(variant='planted', seed=42); control variant='null'",
    "tuning_cutoff": str(CUTOFF.date()),
    "n_tuning_dates": len(TUNE_ASOF),
    "n_holdout_dates": len(HOLD_ASOF),
    "primary_model": PRIMARY,
    "entry_horizon": {m: STUDY[m]["h_star"] for m in MODELS},
    "threshold_multiplier": {m: STUDY[m]["mult"] for m in MODELS},
    "artifacts": [str(CACHE.relative_to(ROOT))],
}
path = record_belief("e2e", NOTEBOOK, payload)
print("\\nbelief written", path)
print(json.dumps(evidence, indent=2, default=str))
print(f"total runtime {time.time() - T0:.0f}s")
"""
, label="belief")

md(
    """
### Reading the summary

- The first row answers the M+1 hypothesis on unseen months. Whatever its value, the
  holdout carries few cohorts per group, so a failure to reach significance is weak evidence
  against a signal, and a pass is evidence that clears a deliberately strict bar.
- The trade rows answer the trading hypothesis. Beating the random mean is the minimum;
  sitting in the top 5% of random books is the stronger claim.
- The control row shows how often this pipeline finds "significance" when the forward is
  efficient by construction.
- Caveats: the signal is planted by the generator; fair values depend on an input-forecast
  assumption for future months; trading costs and exit rules are assumptions; and the
  tuning slice overlaps the window Part 3 used to pick features.
"""
)

# --------------------------------------------------------------------------- write
final_src = cells[labels["belief"]].source.replace("__CELLS__", repr(labels))
cells[labels["belief"]].source = final_src
nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
