"""Build notebooks/gdist/e2e/e2e-04-asof-horizon-performance.ipynb with nbformat.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_04.py
Execute:     GDIST_NB_ONLY=e2e-04 GDIST_NB_TIMEOUT=7200 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-04-asof-horizon-performance.ipynb"

cells: list = []
labels: dict[str, int] = {}


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str, label: str | None = None) -> None:
    if label is not None:
        labels[label] = len(cells)
    cells.append(new_code_cell(text.strip("\n")))


# --------------------------------------------------------------------------- intro
md(
    """
# E2E Part 4 — Model performance on as-of data at M+1, M+2 and M+3

Part 3 chose a set of predictors for each plant group using only the data published
by 31 December 2022. This notebook asks how well models built on that choice forecast
the gasoil spread in the twelve months that followed, one, two and three calendar
months ahead.

For each group (`GOE_NW`, `GOE_MED`) we compare six candidates: two formulas (the
Part 3 selection and the three-variable core formula) crossed with three model
families (`linear_reg`, `rand_forest`, `boost_tree`). Every candidate is refitted at
ten month-end forecast dates (31 December 2022 to 30 September 2023) using only the data
published by that date, and scored on the three calendar months that follow.

The tables mirror what the React dashboard shows: the Model Comparison and Details
tabs (RMSE, MAE, MAPE, SMAPE, R², MASE by split, by period and by group) and the
as-of panel (error and directional hit rate per candidate and horizon).

## Hypotheses tested here

- **Forecast error rises with the horizon.** What we expect and why: a forecast made
  further ahead is usually less accurate, so RMSE should climb from M+1 to M+2 to M+3
  for every model in both groups. The predictors for the target months are not
  published at the forecast date, so the backtest forecasts them from what was
  published by then (Step 3): calendar-driven inputs from the same day a year
  earlier, every other input from its trailing twelve-month mean. A longer horizon
  therefore means both older training data and staler input forecasts. There is a
  reason to doubt a clean rise: the trailing-mean inputs are equally uninformative
  one or three months out, and the seasonal inputs are carried over from last year
  at every horizon, so error may move with the season of the target month more than
  with the horizon.
- **The Part 3 selection beats the core formula.** What we expect and why: the
  selection carries `seasonal_factor`, `winter_indicator` and `temperature`, which
  track the seasonal swing in the spread that the core formula cannot see.
- **No model family dominates.** What we expect and why: the outcome is generated as
  a linear function of its parents plus noise, so the tree models have little
  non-linear structure to exploit and may only add variance.
"""
)

# --------------------------------------------------------------------------- setup
md(
    """
## Setup

Imports, paths and the notebook constants. `N_JOBS = 2` because other notebooks run
on the same machine at the same time.
"""
)
code(
    """
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

# Every backtest below is point in time: test inputs come from a fill callable that sees
# only the published training frame (future_predictors=pit_fill). The unavailable and
# first_release settings appear only in the Step 3 comparison, inside catch_warnings.
warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import (
    FORMULA_CORE,
    STATE,
    TARGET,
    TARGET_RAW,
    ensure_vintage,
    record_belief,
    save_plotly,
)
from py_backtest import BacktestResults, VintageCV, get_latest_vintage_data
from py_backtest.backtest_results import directional_accuracy, wilson_interval
from py_parsnip import boost_tree, linear_reg, rand_forest
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, mape, mase, metric_set, r_squared, rmse, smape
from statsmodels.stats.multitest import multipletests

NOTEBOOK = "e2e-04-asof-horizon-performance.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
HORIZONS = [1, 2, 3]
N_JOBS = 2
SEED = 42
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
print("repo root:", ROOT)
"""
)

# --------------------------------------------------------------------------- step 1
md(
    """
## Step 1 — The predictor sets chosen in Part 3

Part 3 wrote its consensus selection per group to `_state/e2e_selected.json`, along
with the vintage date it used. We read it back and turn each list into a formula. The
core formula (`diesel_crack + brent + refinery_utilization`) is the fixed comparison.
"""
)
code(
    """
selected = json.loads((STATE / "e2e_selected.json").read_text(encoding="utf-8"))
SELECTION_DATE = pd.Timestamp(selected["vintage_date"])
FORMULAS = {}
for g in GROUPS:
    FORMULAS[g] = {
        "selected": f"{TARGET} ~ " + " + ".join(selected[g]),
        "core": FORMULA_CORE,
    }
    print(g)
    for name, formula in FORMULAS[g].items():
        print(f"  {name:9s} {formula}")
print("selection made with data published by:", SELECTION_DATE.date())
"""
)
md(
    """
### What this tells us

Both groups carry the same four selected predictors. Only `diesel_crack` overlaps
with the core formula, so the two formulas give genuinely different views of the
spread. Every forecast date in this notebook falls on or after the selection date,
so the predictor choice never saw the months being scored.
"""
)

# --------------------------------------------------------------------------- step 2
md(
    """
## Step 2 — Vintage data and the forecast schedule

The vintage file holds every published release of every daily observation. We drop
the raw duplicate of the outcome column (it would let a model read the answer), then
lay out the forecast dates.

Each forecast date is a month end from 31 Dec 2022 to 30 Sep 2023, ten in all. At
each one the model is trained on everything published by that day and asked to
forecast the next three calendar months in full, so M+1, M+2 and M+3 are always
whole calendar months.
"""
)
code(
    """
vintage = ensure_vintage()
if TARGET_RAW in vintage.columns:
    vintage = vintage.drop(columns=[TARGET_RAW])
vintage["date"] = pd.to_datetime(vintage["date"])
vintage["as_of_date"] = pd.to_datetime(vintage["as_of_date"])
print("vintage rows:", len(vintage), "| dates:", vintage["date"].min().date(), "to", vintage["date"].max().date())
print("releases per (group, date):", vintage.groupby(["group", "date"]).size().unique().tolist())

LAST_DATE = vintage["date"].max()
VINTAGE_DATES = []
v = SELECTION_DATE
while v + pd.offsets.MonthEnd(3) <= LAST_DATE:
    VINTAGE_DATES.append(v)
    v = v + pd.offsets.MonthEnd(1)
schedule = pd.DataFrame({
    "vintage_date": VINTAGE_DATES,
    "M+1": [(d + pd.offsets.MonthBegin(1)).strftime("%Y-%m") for d in VINTAGE_DATES],
    "M+2": [(d + pd.offsets.MonthBegin(2)).strftime("%Y-%m") for d in VINTAGE_DATES],
    "M+3": [(d + pd.offsets.MonthBegin(3)).strftime("%Y-%m") for d in VINTAGE_DATES],
})
print(schedule.to_string(index=False))
"""
)
md(
    """
### What this tells us

Every daily observation has three releases, so the training frame at each forecast
date mixes final values (old dates) with first and second releases (recent dates).
The schedule gives ten forecast dates, so each target month in 2023 is forecast up
to three times, once from each of the three month ends before it.
"""
)

# --------------------------------------------------------------------------- step 3
md(
    """
## Step 3 — What the model is allowed to know about the target months

A forecast of next month's spread built from contemporaneous predictors needs next
month's predictor values, and in this dataset each day's first release is published
on that day itself. At a forecast date nothing about the target months is published.
`VintageCV` has these settings for this:

- `future_predictors="unavailable"` (strict point in time, the default): predictor
  values not yet published at the forecast date are blank. With contemporaneous
  predictors every test row is blank and no forecast can be made.
- `future_predictors="first_release"`: test rows use the first published value of
  each predictor. Those values are published after the forecast date, so this would
  hand the model information it could not have had. We do not use it.
- `future_predictors="persistence"`: each blank input takes the last non-null value
  in the fold's training frame. Built in, and not what we use here.
- `future_predictors=fill`, a function `fill(train_frame, test_keys)`: it receives the
  fold's training frame and only the date (and group) keys of the blank test rows, and
  returns those keys plus the predictor columns to fill. The test target and any
  value published after the forecast date are never passed to it.

We pass a fill function, so the strict blanking still applies and every blank test
input is forecast only from the training frame, which `VintageCV` already restricts to what was published by
the forecast date (the same rule as Part 5):

- calendar-driven inputs (`seasonal_factor`, `winter_indicator`, `temperature`) take
  their value on the same calendar day one year earlier;
- every other input takes its mean over the last 365 published days.

`pit_fill` below applies that rule, per group when the data hold several groups, and
is passed straight to `VintageCV`, so `fit_backtests` sees the filled test frames.
Training frames and the realised outcome (the final release) come from `VintageCV`
as usual. We compare the three settings on the
first forecast date.
"""
)
code(
    """
CALENDAR = ["seasonal_factor", "winter_indicator", "temperature"]
PREDICTORS = [c for c in vintage.columns if c not in ("date", "as_of_date", "group", TARGET)]


def pit_inputs(history, test_keys):
    # Forecast every predictor for the test dates from `history` (one group's
    # training frame: latest release of each day, all published by the forecast date).
    hist = history.sort_values("date").set_index("date")
    known_to = pd.Timestamp(hist.index.max())
    out = test_keys.reset_index(drop=True).copy()
    trailing = hist.loc[hist.index > known_to - pd.offsets.Day(365), PREDICTORS].mean()
    last_year = pd.DatetimeIndex(out["date"]) - pd.DateOffset(years=1)
    for c in PREDICTORS:
        if c in CALENDAR:
            out[c] = hist[c].reindex(last_year, method="ffill").to_numpy()
        else:
            out[c] = float(trailing[c])
    return out


def pit_fill(train_frame, test_keys):
    # Fill callable for VintageCV(future_predictors=...): called as fill(train_frame, test_keys).
    # train_frame holds every group when group_col is set, so forecast one group at a time.
    if "group" in test_keys.columns:
        return pd.concat(
            [pit_inputs(train_frame[train_frame["group"] == grp], part)
             for grp, part in test_keys.groupby("group", sort=False)],
            ignore_index=True,
        )
    filled = pit_inputs(train_frame, test_keys)
    if "group" in train_frame.columns and train_frame["group"].nunique() == 1:
        # Without group_col the single-series group label is blanked too; restore it.
        filled["group"] = train_frame["group"].iloc[0]
    return filled


probe_group = vintage.loc[vintage["group"] == GROUPS[0]].reset_index(drop=True)
probe_dates = pd.Series(sorted(probe_group["date"].unique()))
probe_init = int((probe_dates <= VINTAGE_DATES[0]).sum())
probe_assess = int(((probe_dates > VINTAGE_DATES[0]) & (probe_dates <= VINTAGE_DATES[0] + pd.offsets.MonthEnd(3))).sum())
first_release_lag = (probe_group.groupby("date")["as_of_date"].min() - probe_group.groupby("date")["date"].first()).dt.days
print("days from observation date to first release:", sorted(first_release_lag.unique().tolist()))


def probe_cv(setting):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return VintageCV(
            data=probe_group, as_of_col="as_of_date", date_column="date",
            initial=probe_init, assess=probe_assess, slice_limit=1, expanding=True,
            outcome_col=TARGET, future_predictors=setting,
        )


preds_used = ["diesel_crack", "brent", "seasonal_factor", "temperature"]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    probe_tests = {
        "unavailable": probe_cv("unavailable")[0].testing(),
        "first_release": probe_cv("first_release")[0].testing(),
        "unavailable + pit_inputs": probe_cv(pit_fill)[0].testing(),
    }
probe_train = probe_cv("unavailable")[0].training()
rows = []
for setting, test in probe_tests.items():
    rows.append({
        "setting": setting,
        "test_rows": len(test),
        "blank_share_predictors": float(test[preds_used].isna().mean().mean()),
        "blank_share_target": float(test[TARGET].isna().mean()),
        "inputs_published_by_forecast_date": setting != "first_release",
    })
probe = pd.DataFrame(rows)
print(probe.to_string(index=False))
print("training frame ends:", probe_train["date"].max().date(), "| forecast date:", VINTAGE_DATES[0].date())
same_truth = np.allclose(probe_tests["unavailable + pit_inputs"][TARGET].to_numpy(),
                         probe_tests["first_release"][TARGET].to_numpy())
print("realised outcome identical across settings:", same_truth)
gap = (probe_tests["unavailable + pit_inputs"].set_index("date")[preds_used]
       - probe_tests["first_release"].set_index("date")[preds_used]).abs().mean()
print("mean |forecast input - first release| over the test window:")
print(gap.round(4).to_string())
"""
)
md(
    """
### What this tells us

Under the strict setting every predictor cell in the test window is blank, so a
contemporaneous model cannot forecast at all. `first_release` fills them with values
published after the forecast date, which is look-ahead. The point-in-time fill leaves
no blanks, keeps the realised outcome unchanged, and uses only the training frame.
The last table is the price of honesty: how far the forecast inputs sit from the
values that were later published. Every backtest below uses the strict setting with
these forecast inputs.
"""
)

# --------------------------------------------------------------------------- step 4
md(
    """
## Step 4 — The six candidate workflows

`WorkflowSet.from_cross` crosses the two formulas with the three model families. The
tree models get fixed, moderate settings (no tuning) so the comparison is about the
family, not about a tuning budget. The workflow set is built per group because the
selected formula is per group.
"""
)
code(
    """
def model_specs():
    return {
        "linear_reg": linear_reg(),
        "rand_forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
        "boost_tree": boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=SEED),
    }


# A dict passed as `preproc` names the workflows "<formula>_<model>". The newer
# `formulas=` argument numbers them instead, so we keep `preproc` and mute its
# deprecation notice.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    WORKFLOW_SETS = {g: WorkflowSet.from_cross(preproc=FORMULAS[g], models=model_specs()) for g in GROUPS}
WFLOW_IDS = list(WORKFLOW_SETS[GROUPS[0]].workflows)
print("workflows per group:", WFLOW_IDS)
"""
)
md(
    """
### What this tells us

Six workflow ids per group, named `<formula>_<model>`. The same ids appear in every
table below, which makes the two groups directly comparable.
"""
)

# --------------------------------------------------------------------------- step 5
md(
    """
## Step 5 — Panel backtest with `VintageCV(group_col="group")`

The dashboard's grouped path builds one `VintageCV` on the whole panel with
`group_col="group"`, so each group keeps its own vintage history, and then calls
`fit_backtests_grouped`. We run that path once with four quarterly folds (90 days
each from the first forecast date) using the core formula, whose predictors are the
same in both groups, to get a per-group comparison straight from the library. The
panel folds use the same point-in-time input fill (`pit_fill`), done per group.

Two things are shown here:

1. `fit_backtests` refuses a `VintageCV` that carries `group_col` (it would pool the
   groups' predictions), so the panel path goes through `fit_backtests_grouped`.
2. `fit_backtests_grouped` keeps fold-level metrics per group, and each group's stored
   predictions carry `actual`, `residual` and `date` columns, so the horizon methods
   (`compute_horizon_metrics`, `collect_predictions_by_horizon`) work on its
   per-group results. We call `compute_horizon_metrics` on them below.
"""
)
code(
    """
panel = vintage.sort_values(["group", "date", "as_of_date"]).reset_index(drop=True)
panel_dates = pd.Series(sorted(panel["date"].unique()))
panel_init = int((panel_dates <= VINTAGE_DATES[0]).sum())
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    panel_cv = VintageCV(
        data=panel, as_of_col="as_of_date", date_column="date",
        initial=panel_init, assess=90, expanding=True,
        outcome_col=TARGET, group_col="group", future_predictors=pit_fill,
    )
print("panel folds:", [str(s.get_vintage_info()["vintage_date"].date()) for s in panel_cv])
print("blank test predictors in fold 1 after the point-in-time fill:",
      int(panel_cv[0].testing()[PREDICTORS].isna().sum().sum()))
print("rows per group in fold 1 training:", panel_cv[0].training()["group"].value_counts().to_dict())

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    core_set = WorkflowSet.from_cross(preproc={"core": FORMULA_CORE}, models=model_specs())
try:
    core_set.fit_backtests(panel_cv, metrics=metric_set(rmse, mae))
except NotImplementedError as exc:
    print("fit_backtests with group_col ->", type(exc).__name__, ":", str(exc)[:160], "...")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    grouped = core_set.fit_backtests_grouped(
        panel_cv, group_col="group", metrics=metric_set(rmse, mae), n_jobs=N_JOBS
    )
print(grouped)
print(grouped.compare_groups("rmse").to_string(index=False))
print(grouped.rank_results("rmse").to_string(index=False))
per_group_cols = grouped.get_group_results(GROUPS[0]).collect_predictions().columns.tolist()
print("columns in grouped per-group predictions:", per_group_cols)
for g in GROUPS:
    hm_grouped = grouped.get_group_results(g).compute_horizon_metrics(metrics_list=[rmse], zero_based=False)
    print(f"compute_horizon_metrics on the grouped results for {g}: {len(hm_grouped)} rows; "
          f"columns {hm_grouped.columns.tolist()}")
print(hm_grouped.head(6).to_string(index=False))
"""
)
md(
    """
### What this tells us

`group_col` keeps both groups whole in every fold, and `fit_backtests_grouped` gives
fold-level RMSE per group and workflow, with per-group predictions that the horizon
methods accept. This panel run uses four quarterly folds and the core formula only, so
it is a cross-check of the library path. The main analysis needs a forecast date every
month and both formulas, which a `VintageCV` with a three-month test window cannot
produce in one object (Step 6). From here on we therefore run the backtest one group at
a time: the vintage data is filtered to a single group (one row per date and release,
so no grouping key is needed) and each month-end fold goes to `fit_backtests`. Each
group still gets only its own vintage history, which is what `group_col` was protecting.
"""
)

# --------------------------------------------------------------------------- step 6
md(
    """
## Step 6 — Per-group backtests at ten month-end forecast dates

`VintageCV` advances by at least one test window per fold, so with a three-month test
window it cannot produce monthly forecast dates by itself. We build one single-fold
`VintageCV` per forecast date (training up to the month end, testing the next three
whole calendar months, strict point in time) with `future_predictors=pit_fill` so the
test inputs are forecast from published data (Step 3), call `fit_backtests` on each, and
join the folds into one `BacktestResults` per group with its public constructor.

The fits are cached in `_state/e2e_backtest_{group}.pkl`. The cache stores the exact
configuration, and a mismatch forces a refit.
"""
)
code(
    """
METRICS = metric_set(rmse, mae, mape, smape, r_squared, mase)


def backtest_config(g):
    return {
        "group": g,
        "formulas": FORMULAS[g],
        "vintage_dates": [str(d.date()) for d in VINTAGE_DATES],
        "models": {k: repr(v) for k, v in model_specs().items()},
        "future_predictors": "callable fill(train_frame, test_keys)",
        "test_inputs": "pit_inputs: calendar=same day last year, other=trailing 365-day mean",
        "calendar": CALENDAR,
        "metrics": ["rmse", "mae", "mape", "smape", "r_squared", "mase"],
    }


def run_group_backtest(g):
    data_g = vintage.loc[vintage["group"] == g].sort_values(["date", "as_of_date"]).reset_index(drop=True)
    dates_g = pd.Series(sorted(data_g["date"].unique()))
    merged, errors = {}, {}
    for vd in VINTAGE_DATES:
        end = vd + pd.offsets.MonthEnd(3)
        init = int((dates_g <= vd).sum())
        assess = int(((dates_g > vd) & (dates_g <= end)).sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_v = VintageCV(
                data=data_g, as_of_col="as_of_date", date_column="date",
                initial=init, assess=assess, slice_limit=1, expanding=True,
                outcome_col=TARGET, future_predictors=pit_fill,
            )
            res = WORKFLOW_SETS[g].fit_backtests(cv_v, metrics=METRICS, n_jobs=N_JOBS)
        errors.update(res.errors)
        for wid, wres in res.results.items():
            merged.setdefault(wid, {"wflow_id": wid, "folds": []})["folds"].extend(wres["folds"])
    return BacktestResults(merged, errors=errors)


BACKTESTS = {}
for g in GROUPS:
    path = STATE / f"e2e_backtest_{g}.pkl"
    cfg = backtest_config(g)
    cached = None
    if path.exists():
        with open(path, "rb") as fh:
            cached = pickle.load(fh)
    if cached is not None and cached.get("config") == cfg:
        BACKTESTS[g] = cached["results"]
        print(g, "loaded from cache", path.name)
    else:
        BACKTESTS[g] = run_group_backtest(g)
        with open(path, "wb") as fh:
            pickle.dump({"config": cfg, "results": BACKTESTS[g]}, fh)
        print(g, "fitted and cached to", path.name)
    bt = BACKTESTS[g]
    n_folds = {wid: len(r["folds"]) for wid, r in bt.results.items()}
    print(f"  {bt} | folds per workflow: {sorted(set(n_folds.values()))} | errors: {bt.errors or 'none'}")
"""
)
md(
    """
### What this tells us

Each group has six workflows with ten folds each and no fit errors, so every number
below rests on the same sixty refits per group. No fold saw a predictor value
published after its forecast date.
"""
)

# --------------------------------------------------------------------------- step 7
md(
    """
## Step 7 — Predictions labelled by horizon

`collect_predictions_by_horizon(zero_based=False)` labels each prediction by the
number of calendar months between the forecast date and the target date. Because
every forecast date is a month end, no prediction falls in the same month as its
forecast date, so the `zero_based` choice changes nothing here; we pass it
explicitly anyway. We keep horizons 1, 2 and 3 and check the counts.
"""
)
code(
    """
def horizon_number(label):
    return int(str(label).split("M")[0])


PREDS = {}
for g in GROUPS:
    p = BACKTESTS[g].collect_predictions_by_horizon(zero_based=False)
    p["horizon"] = p["relative_horizon"].map(horizon_number)
    p["date"] = pd.to_datetime(p["date"])
    p["vintage_date"] = pd.to_datetime(p["vintage_date"])
    p = p.loc[p["horizon"].isin(HORIZONS)].reset_index(drop=True)
    p["group"] = g
    PREDS[g] = p
counts = pd.concat(
    [PREDS[g].groupby(["horizon"]).agg(n=(".pred", "size"), n_asof=("vintage_date", "nunique"))
     .assign(group=g).reset_index() for g in GROUPS]
)
counts["n_per_workflow"] = counts["n"] // len(WFLOW_IDS)
print(counts[["group", "horizon", "n_per_workflow", "n_asof"]].to_string(index=False))
"""
)
md(
    """
### What this tells us

Each horizon has about 300 daily predictions per workflow, drawn from ten forecast
dates. Daily errors within one forecast date are correlated, so the effective sample
for any comparison is much closer to ten than to 300. The significance tests in
Step 13 allow for that.
"""
)

# --------------------------------------------------------------------------- step 8
md(
    """
## Step 8 — Error by horizon (`compute_horizon_metrics`)

RMSE, MAE, MAPE, SMAPE and R² per workflow and horizon from
`compute_horizon_metrics(zero_based=False)`. MASE needs the training series, which
that method cannot pass, so we compute it from the same predictions: MAE divided by
the mean absolute day-to-day change of the target in the training data at the first
forecast date.
"""
)
code(
    """
def mase_scale(g):
    hist = get_latest_vintage_data(
        vintage.loc[(vintage["group"] == g) & (vintage["as_of_date"] <= VINTAGE_DATES[0])],
        as_of_col="as_of_date", date_column="date",
    ).sort_values("date")
    return float(hist[TARGET].diff().abs().mean())


SCALE = {g: mase_scale(g) for g in GROUPS}
print("MASE scale (mean |daily change| of training target):", {g: round(s, 4) for g, s in SCALE.items()})

HM = {}
for g in GROUPS:
    hm = BACKTESTS[g].compute_horizon_metrics(
        metrics_list=[rmse, mae, mape, smape, r_squared], zero_based=False
    )
    hm["horizon"] = hm["relative_horizon"].map(horizon_number)
    hm = hm.loc[hm["horizon"].isin(HORIZONS)]
    wide = hm.pivot_table(index=["wflow_id", "horizon"], columns="metric", values="value").reset_index()
    mae_h = PREDS[g].assign(abs_err=lambda d: (d["actual"] - d[".pred"]).abs()).groupby(
        ["wflow_id", "horizon"])["abs_err"].mean().rename("mase") / SCALE[g]
    wide = wide.merge(mae_h.reset_index(), on=["wflow_id", "horizon"])
    wide = wide.rename(columns={"r_squared": "rsq"})
    HM[g] = wide[["wflow_id", "horizon", "rmse", "mae", "mape", "smape", "rsq", "mase"]]
    print(g)
    print(HM[g].to_string(index=False))
"""
)
md(
    """
### What this tells us

This is the main horizon table. Read the RMSE column down each workflow's three rows
to see whether error grows with the horizon; Step 9 does that check mechanically.
"""
)

# --------------------------------------------------------------------------- step 9
md(
    """
## Step 9 — Does RMSE rise from M+1 to M+3 for every model and group?

The check is strict: a workflow passes only if RMSE at M+1 < M+2 < M+3. All numbers
come from the out-of-sample test windows.
"""
)
code(
    """
mono_rows = []
for g in GROUPS:
    for wid, part in HM[g].groupby("wflow_id"):
        r = part.set_index("horizon")["rmse"]
        mono_rows.append({
            "group": g, "wflow_id": wid,
            "rmse_M1": r[1], "rmse_M2": r[2], "rmse_M3": r[3],
            "M1<M2": bool(r[1] < r[2]), "M2<M3": bool(r[2] < r[3]),
            "monotone": bool(r[1] < r[2] < r[3]),
            "M3_minus_M1": r[3] - r[1],
        })
MONO = pd.DataFrame(mono_rows)
print(MONO.to_string(index=False))
n_mono = int(MONO["monotone"].sum())
print(f"\\nmonotone increase M+1 < M+2 < M+3: {n_mono} of {len(MONO)} workflow x group cells")
for g in GROUPS:
    sub = MONO[MONO["group"] == g]
    print(f"{g}: {int(sub['monotone'].sum())} of {len(sub)} monotone; "
          f"M+3 minus M+1 RMSE ranges {sub['M3_minus_M1'].min():+.3f} to {sub['M3_minus_M1'].max():+.3f}")
""",
    label="p4",
)
md(
    """
### What this tells us

The count line answers the question directly. The last column shows how large the
change from M+1 to M+3 is compared with the RMSE itself: a change of a few tenths on
an RMSE in the low-to-mid teens can come from the different months each horizon
covers rather than from the horizon itself. Step 13 tests whether any horizon gap is larger than noise.
"""
)

# --------------------------------------------------------------------------- step 10
md(
    """
## Step 10 — Split views: train, CV, test and overall

The dashboard's Model Details tab shows each metric by split. Here:

- **train**: each workflow fitted on the data published by the first forecast date
  (31 Dec 2022) and scored on that same data (in-sample).
- **cv**: `time_series_cv` on that same pre-2023 frame (initial 720 days, assess 90
  days), scored with `WorkflowSet.fit_resamples`, mean over folds.
- **test**: all out-of-sample backtest predictions from Steps 6 and 7, all horizons
  pooled. A target day can appear up to three times, once per forecast date.
- **overall**: train fitted values and test predictions stacked. It mixes in-sample
  and out-of-sample rows and is shown only because the dashboard shows it.

MASE uses the training target as its scale in every split.
"""
)
code(
    """
def score_all(truth, est, train_series):
    truth = pd.Series(truth).reset_index(drop=True).astype(float)
    est = pd.Series(est).reset_index(drop=True).astype(float)
    out = {}
    for name, fn in [("rmse", rmse), ("mae", mae), ("mape", mape), ("smape", smape), ("rsq", r_squared)]:
        out[name] = float(fn(truth, est)["value"].iloc[0])
    out["mase"] = float(mase(truth, est, train=pd.Series(train_series).reset_index(drop=True))["value"].iloc[0])
    return out


TRAIN_FRAMES = {}
split_rows = []
for g in GROUPS:
    train_df = get_latest_vintage_data(
        vintage.loc[(vintage["group"] == g) & (vintage["as_of_date"] <= VINTAGE_DATES[0])],
        as_of_col="as_of_date", date_column="date",
    ).sort_values("date").reset_index(drop=True)
    TRAIN_FRAMES[g] = train_df
    cv_folds = time_series_cv(train_df, date_column="date", initial=720, assess=90, skip=0, cumulative=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_res = WORKFLOW_SETS[g].fit_resamples(cv_folds, metrics=METRICS, n_jobs=N_JOBS)
    cv_metrics = cv_res.collect_metrics()
    for wid, wf in WORKFLOW_SETS[g].workflows.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = wf.fit(train_df)
            fitted = fit.predict(train_df)[".pred"].to_numpy()
        tr = score_all(train_df[TARGET], fitted, train_df[TARGET])
        test_p = PREDS[g].loc[PREDS[g]["wflow_id"] == wid]
        te = score_all(test_p["actual"], test_p[".pred"], train_df[TARGET])
        ov = score_all(
            np.concatenate([train_df[TARGET].to_numpy(), test_p["actual"].to_numpy()]),
            np.concatenate([fitted, test_p[".pred"].to_numpy()]),
            train_df[TARGET],
        )
        cvm = cv_metrics.loc[cv_metrics["wflow_id"] == wid].set_index("metric")["mean"]
        cv = {"rmse": cvm["rmse"], "mae": cvm["mae"], "mape": cvm["mape"], "smape": cvm["smape"],
              "rsq": cvm["r_squared"], "mase": cvm["mase"]}
        for split, vals in [("train", tr), ("cv", cv), ("test", te), ("overall", ov)]:
            split_rows.append({"group": g, "wflow_id": wid, "split": split, **vals})
print("cv folds per group:", len(cv_folds))
SPLITS = pd.DataFrame(split_rows)
for g in GROUPS:
    print(g)
    print(SPLITS[SPLITS["group"] == g].drop(columns="group").to_string(index=False))
"""
)
code(
    """
gap = SPLITS.pivot_table(index=["group", "wflow_id"], columns="split", values="rmse")[["train", "cv", "test"]]
gap["test_minus_train"] = gap["test"] - gap["train"]
print(gap.to_string())
worst = gap["test_minus_train"].idxmax()
print(f"\\nlargest train-to-test RMSE gap: {worst} ({gap.loc[worst, 'test_minus_train']:+.3f})")
fam_gap = gap.assign(model=[w.split("_", 1)[1] for _, w in gap.index]).groupby("model")["test_minus_train"].mean()
print("mean train-to-test RMSE gap by model family:", fam_gap.round(3).to_dict())
print("test RMSE above CV RMSE in", int((gap["test"] > gap["cv"]).sum()), "of", len(gap), "workflow x group cells")
"""
)
md(
    """
### What this tells us

The gap between train and test RMSE mixes two things. Part is overfitting: the tree
models can memorise daily noise, so the family with the largest mean gap is the one
fitting the training data most closely. The rest is the cost of forecasting the
inputs: CV RMSE is scored on published predictor values, while the 2023 test windows
use the forecast inputs from Step 3, so test RMSE above CV RMSE is expected even for
a model that does not overfit.
"""
)

# --------------------------------------------------------------------------- step 11
md(
    """
## Step 11 — Error by period (quarters of 2023)

The dashboard's by-period table: one row per workflow (model and formula), one column
per quarter of the target date, plus TOTAL. Values are test RMSE with all horizons
pooled.
"""
)
code(
    """
PERIOD = {}
for g in GROUPS:
    p = PREDS[g].copy()
    p["period"] = p["date"].dt.to_period("Q").astype(str)
    p["sq"] = (p["actual"] - p[".pred"]) ** 2
    by = p.groupby(["wflow_id", "period"])["sq"].mean().pow(0.5).unstack("period")
    by["TOTAL"] = p.groupby("wflow_id")["sq"].mean() ** 0.5
    n_by = p.groupby("period")[".pred"].size() // len(WFLOW_IDS)
    split_id = by.index.to_series().str.split("_", n=1, expand=True)
    by.insert(0, "model", split_id[1].values)
    by.insert(0, "formula", split_id[0].values)
    PERIOD[g] = by
    print(g, "| predictions per workflow per quarter:", n_by.to_dict())
    print(by.to_string())
"""
)
md(
    """
### What this tells us

Error varies by quarter, so a single TOTAL hides seasonal weakness. A quarter where
every workflow is worse points to the data in that quarter (a noisier stretch of the
spread) rather than to one model; a quarter where only the core formula is worse
points to the seasonal predictors it lacks.
"""
)

# --------------------------------------------------------------------------- step 12
md(
    """
## Step 12 — Per-group breakdown

Test RMSE (all horizons pooled) side by side for the two groups, with the rank of
each workflow within its group.
"""
)
code(
    """
test_rmse = SPLITS[SPLITS["split"] == "test"].pivot_table(index="wflow_id", columns="group", values="rmse")[GROUPS]
for g in GROUPS:
    test_rmse[f"rank_{g}"] = test_rmse[g].rank().astype(int)
test_rmse = test_rmse.sort_values(f"rank_{GROUPS[0]}")
print(test_rmse.to_string())
best = {g: test_rmse[g].idxmin() for g in GROUPS}
print("lowest test RMSE per group:", best)
"""
)
md(
    """
### What this tells us

If the rankings agree across groups, the choice of model and formula travels between
plants; if they differ, each plant needs its own choice. The best workflow per group
is carried into the timeline plot in Step 15.
"""
)

# --------------------------------------------------------------------------- step 13
md(
    """
## Step 13 — As-of panel: error and direction per candidate and horizon

The dashboard's as-of panel reports, for each candidate and horizon, RMSE, MAE and
the number of predictions, plus a directional hit rate with a Wilson 95% interval.

Direction needs a reference level known at the forecast date. This dataset has no
forward curve, so the reference is the average spread over the 30 days up to the
forecast date, as published by that date. A hit means the model and the outcome
moved to the same side of that level. `n_asof` is the number of distinct forecast
dates behind each cell, which is the honest sample size for the interval.
"""
)
code(
    """
def reference_frame(g):
    rows = []
    for vd in VINTAGE_DATES:
        known = get_latest_vintage_data(
            vintage.loc[(vintage["group"] == g) & (vintage["as_of_date"] <= vd) & (vintage["date"] > vd - pd.offsets.Day(30))],
            as_of_col="as_of_date", date_column="date",
        )
        rows.append({"vintage_date": vd, "reference_level": float(known[TARGET].mean())})
    ref = pd.DataFrame(rows)
    keys = PREDS[g][["vintage_date", "date"]].drop_duplicates()
    return keys.merge(ref, on="vintage_date", how="left")


ASOF = {}
for g in GROUPS:
    ref = reference_frame(g)
    dir_h = BACKTESTS[g].compute_directional_accuracy(
        ref, reference_col="reference_level", by="horizon", zero_based=False
    )
    dir_h["horizon"] = dir_h["relative_horizon"].map(horizon_number)
    err = PREDS[g].assign(sq=lambda d: (d["actual"] - d[".pred"]) ** 2,
                          ab=lambda d: (d["actual"] - d[".pred"]).abs()).groupby(["wflow_id", "horizon"]).agg(
        rmse=("sq", lambda s: float(np.sqrt(s.mean()))), mae=("ab", "mean"), n=(".pred", "size"))
    panel_g = err.reset_index().merge(
        dir_h[["wflow_id", "horizon", "hit_rate", "ci_lower", "ci_upper", "n_asof"]],
        on=["wflow_id", "horizon"], how="left",
    )
    ASOF[g] = panel_g
    print(g)
    print(panel_g.to_string(index=False))
"""
)
code(
    """
# Cross-check one cell with the standalone helpers (directional_accuracy, wilson_interval).
g0 = GROUPS[0]
wid0 = best[g0]
cell = PREDS[g0].loc[(PREDS[g0]["wflow_id"] == wid0) & (PREDS[g0]["horizon"] == 1)].merge(
    reference_frame(g0), on=["vintage_date", "date"])
da = directional_accuracy(cell["actual"], cell[".pred"], cell["reference_level"])
hits = int(round(da["value"].iloc[0] * da["n"].iloc[0]))
print(da.to_string(index=False))
print("wilson 95%:", tuple(round(x, 4) for x in wilson_interval(hits, int(da["n"].iloc[0]))))
row = ASOF[g0].loc[(ASOF[g0]["wflow_id"] == wid0) & (ASOF[g0]["horizon"] == 1)].iloc[0]
print(f"panel row for {g0} {wid0} M+1: hit_rate={row['hit_rate']:.4f} ci=({row['ci_lower']:.4f}, {row['ci_upper']:.4f})")
"""
)
md(
    """
### What this tells us

The standalone helpers reproduce the panel row, so the panel is computed as the
library defines it. The Wilson interval is built on daily predictions, which are
strongly correlated within one forecast date; with only ten forecast dates behind
each cell (`n_asof`), the true uncertainty is wider than the printed interval. Read a
hit rate as clearly informative only when its lower bound is well above 0.5.
"""
)

# --------------------------------------------------------------------------- step 14
md(
    """
## Step 14 — Are the differences between candidates real? (Diebold-Mariano)

For each group and horizon we compare candidates with the Diebold-Mariano test (with
the Harvey-Leybourne-Newbold small-sample correction) on squared errors:

- the selected formula against the core formula, for each model family;
- the three model families against each other, on the selected formula.

That is six comparisons per horizon, eighteen per group. The test pairs predictions
on (forecast date, target date). We leave `h` at its default, which sets the
Newey-West lag from the largest number of predictions one forecast date makes; this
is conservative for daily errors that are correlated within a forecast date. All
forecast dates are after the selection date, so these are holdout comparisons, and
p-values are Holm-adjusted within each group.
"""
)
code(
    """
def horizon_view(bt, h):
    sub = {}
    for wid, wres in bt.results.items():
        folds = []
        for fold in wres["folds"]:
            f = dict(fold)
            p = fold["predictions"]
            vd = pd.Timestamp(fold["vintage_info"]["vintage_date"])
            d = pd.to_datetime(p["date"])
            months = (d.dt.year - vd.year) * 12 + (d.dt.month - vd.month)
            f["predictions"] = p.loc[months == h].copy()
            folds.append(f)
        sub[wid] = {"wflow_id": wid, "folds": folds}
    return BacktestResults(sub)


PAIRS = [(f"selected_{m}", f"core_{m}") for m in ["linear_reg", "rand_forest", "boost_tree"]] + [
    ("selected_linear_reg", "selected_rand_forest"),
    ("selected_linear_reg", "selected_boost_tree"),
    ("selected_rand_forest", "selected_boost_tree"),
]
dm_rows = []
for g in GROUPS:
    for h in HORIZONS:
        view = horizon_view(BACKTESTS[g], h)
        for a, b in PAIRS:
            res = view.diebold_mariano_test(a, b, loss="squared", hln=True)
            dm_rows.append({"group": g, "horizon": h, "model_a": a, "model_b": b,
                            "mse_a": res["model_a_mean_loss"], "mse_b": res["model_b_mean_loss"],
                            "stat": res["statistic"], "p_value": res["p_value"],
                            "n_obs": res["n_obs"], "nw_lags": res["nw_lags"]})
DM = pd.DataFrame(dm_rows)
DM["p_holm"] = np.nan
for g in GROUPS:
    idx = DM["group"] == g
    DM.loc[idx, "p_holm"] = multipletests(DM.loc[idx, "p_value"], method="holm")[1]
DM["significant_holm_5pct"] = DM["p_holm"] < 0.05
DM["better"] = np.where(DM["significant_holm_5pct"], np.where(DM["stat"] < 0, DM["model_a"], DM["model_b"]), "tie")
print(DM.to_string(index=False))
print("\\nHolm-significant comparisons:", int(DM["significant_holm_5pct"].sum()), "of", len(DM))
""",
    label="dm",
)
md(
    """
### What this tells us

Only rows marked significant after Holm adjustment count as evidence that one
candidate forecasts better than another at that horizon. A large raw RMSE gap that
does not survive the adjustment is not distinguishable from noise given ten forecast
dates.
"""
)
md(
    """
### Is the horizon effect itself bigger than noise?

The same test can compare one workflow with itself across horizons, pairing M+1 and
M+3 predictions for the same target date (made from forecast dates two months apart).
This asks directly whether the M+3 forecast of a given day is worse than the M+1
forecast of that same day.
"""
)
code(
    """
def horizon_pair_dm(g, wid, h_short=1, h_long=3):
    # Pair the h_short and h_long forecasts of the same target day; one fold per target month.
    p = PREDS[g].loc[PREDS[g]["wflow_id"] == wid]
    s = p.loc[p["horizon"] == h_short, ["date", "actual", ".pred"]].rename(columns={".pred": "pred_s"})
    l = p.loc[p["horizon"] == h_long, ["date", ".pred"]].rename(columns={".pred": "pred_l"})
    m = s.merge(l, on="date").sort_values("date")
    m["month"] = m["date"].dt.to_period("M").dt.to_timestamp()
    ids = {"short": f"{wid}_M{h_short}", "long": f"{wid}_M{h_long}"}
    results = {}
    for key, col in [("short", "pred_s"), ("long", "pred_l")]:
        folds = []
        for month, part in m.groupby("month"):
            folds.append({"vintage_info": {"vintage_date": month},
                          "predictions": pd.DataFrame({"date": part["date"].to_numpy(),
                                                       "actual": part["actual"].to_numpy(),
                                                       ".pred": part[col].to_numpy()})})
        results[ids[key]] = {"wflow_id": ids[key], "folds": folds}
    res = BacktestResults(results).diebold_mariano_test(ids["short"], ids["long"], loss="squared", hln=True)
    return {"group": g, "wflow_id": wid, "mse_M1": res["model_a_mean_loss"], "mse_M3": res["model_b_mean_loss"],
            "stat": res["statistic"], "p_value": res["p_value"], "n_obs": res["n_obs"], "nw_lags": res["nw_lags"]}


HDM = pd.DataFrame([horizon_pair_dm(g, wid) for g in GROUPS for wid in WFLOW_IDS])
HDM["p_holm"] = np.nan
for g in GROUPS:
    idx = HDM["group"] == g
    HDM.loc[idx, "p_holm"] = multipletests(HDM.loc[idx, "p_value"], method="holm")[1]
HDM["M3_worse_holm_5pct"] = (HDM["p_holm"] < 0.05) & (HDM["stat"] < 0)
print(HDM.to_string(index=False))
print("\\nworkflow x group cells where M+3 is significantly worse than M+1 (Holm):",
      int(HDM["M3_worse_holm_5pct"].sum()), "of", len(HDM))
""",
    label="hdm",
)
md(
    """
### What this tells us

Here a negative statistic means the M+1 forecast has lower squared error than the
M+3 forecast of the same day. The pairs share target days, so this comparison
removes the difference in which months each horizon happens to cover, which the
Step 9 table cannot. The Newey-West lag is set from the number of target days per
month, which allows for correlated errors within a month.
"""
)

# --------------------------------------------------------------------------- step 15
md(
    """
## Step 15 — Library plots

The four horizon plots from `BacktestResults`, per group:

- `plot_horizon_model_comparison` — RMSE by horizon for each workflow (it calls
  `compute_horizon_metrics(zero_based=False)` internally);
- `plot_horizon_error_timeline` — error by target date and horizon for the best
  workflow;
- `plot_horizon_comparison` — groups fold metrics by the fold's lead time, which
  `VintageCV` records as the gap from the forecast date to the first test day (one
  day here), so it shows a single horizon bucket per workflow, not M+1 to M+3;
- `plot_vintage_drift` — test RMSE by forecast date.
"""
)
code(
    """
FIGS = {}
for g in GROUPS:
    bt = BACKTESTS[g]
    FIGS[(g, "model")] = bt.plot_horizon_model_comparison(metric="rmse")
    FIGS[(g, "model")].update_layout(title=f"{g}: RMSE by horizon and workflow")
    print(save_plotly(FIGS[(g, "model")], f"e2e-04-horizon-model-comparison-{g}"))
FIGS[(GROUPS[0], "model")].show()
FIGS[(GROUPS[1], "model")].show()
"""
)
code(
    """
for g in GROUPS:
    FIGS[(g, "timeline")] = BACKTESTS[g].plot_horizon_error_timeline(metric="rmse", workflow=best[g])
    FIGS[(g, "timeline")].update_layout(title=f"{g}: error timeline by horizon ({best[g]})")
    print(save_plotly(FIGS[(g, "timeline")], f"e2e-04-horizon-error-timeline-{g}"))
FIGS[(GROUPS[0], "timeline")].show()
FIGS[(GROUPS[1], "timeline")].show()
"""
)
code(
    """
for g in GROUPS:
    FIGS[(g, "comparison")] = BACKTESTS[g].plot_horizon_comparison(metric="rmse")
    FIGS[(g, "comparison")].update_layout(title=f"{g}: fold RMSE by lead time")
    print(save_plotly(FIGS[(g, "comparison")], f"e2e-04-horizon-comparison-{g}"))
    FIGS[(g, "drift")] = BACKTESTS[g].plot_vintage_drift(metric="rmse")
    FIGS[(g, "drift")].update_layout(title=f"{g}: test RMSE by forecast date")
    print(save_plotly(FIGS[(g, "drift")], f"e2e-04-vintage-drift-{g}"))
FIGS[(GROUPS[0], "comparison")].show()
FIGS[(GROUPS[0], "drift")].show()
FIGS[(GROUPS[1], "drift")].show()
"""
)
code(
    """
fig = go.Figure()
for g, dash in zip(GROUPS, ["solid", "dot"]):
    for wid, part in HM[g].groupby("wflow_id"):
        fig.add_trace(go.Scatter(x=[f"M+{h}" for h in part["horizon"]], y=part["rmse"], mode="lines+markers",
                                 name=f"{g} {wid}", line={"dash": dash}))
fig.update_layout(title="Test RMSE by horizon, every workflow and group", yaxis_title="RMSE", height=500)
print(save_plotly(fig, "e2e-04-rmse-by-horizon"))
fig.show()
"""
)
md(
    """
### What this tells us

The workflow-by-horizon chart is the visual form of the Step 9 table: flat or
crossing lines mean the horizon has little effect; lines that rise together mean a
real horizon effect. The drift chart shows which forecast dates were hard for every
model, which is where the by-period table in Step 11 points as well.
"""
)

# --------------------------------------------------------------------------- close
md(
    """
## What the evidence showed

The summary below is computed from the tables above, so it states the actual counts
and values from this run.
"""
)
code(
    """
lines = []
lines.append(f"RMSE rose strictly from M+1 to M+2 to M+3 in {n_mono} of {len(MONO)} workflow x group cells.")
for g in GROUPS:
    sub = MONO[MONO["group"] == g]
    lines.append(f"  {g}: {int(sub['monotone'].sum())} of {len(sub)} monotone; M+3 minus M+1 RMSE from "
                 f"{sub['M3_minus_M1'].min():+.3f} to {sub['M3_minus_M1'].max():+.3f}.")
lines.append(f"Same-day M+1 vs M+3 comparisons where M+3 is significantly worse after Holm: "
             f"{int(HDM['M3_worse_holm_5pct'].sum())} of {len(HDM)}.")
sel_vs_core = DM[DM["model_a"].str.startswith("selected") & DM["model_b"].str.startswith("core")]
lines.append(f"Selected formula significantly better than core (Holm): "
             f"{int(((sel_vs_core['better'] == sel_vs_core['model_a'])).sum())} of {len(sel_vs_core)} comparisons; "
             f"core significantly better: {int(((sel_vs_core['better'] == sel_vs_core['model_b'])).sum())}.")
fam = DM[DM["model_a"].str.startswith("selected") & DM["model_b"].str.startswith("selected")]
lines.append(f"Model-family comparisons on the selected formula significant after Holm: "
             f"{int(fam['significant_holm_5pct'].sum())} of {len(fam)}.")
for g in GROUPS:
    lines.append(f"Lowest pooled test RMSE in {g}: {best[g]} ({test_rmse.loc[best[g], g]:.3f}).")
print("\\n".join(lines))
"""
)
md(
    """
Read with the caveats from Steps 3 and 13. The inputs for the target months are
forecast from published data with a simple rule (same day last year for calendar
inputs, trailing twelve-month mean for the rest), so these errors include the cost of
not knowing the inputs, and a better input forecast would lower them. Each
comparison rests on ten forecast dates, however many daily predictions sit behind it.
"""
)
md(
    """
## Recording the evidence

The evidence rows below are written to the shared belief file for the end-to-end
track. They copy values from the tables above.
"""
)
code(
    """
CELL_P4 = "cell __P4__ (Step 9 RMSE by horizon)"
CELL_HDM = "cell __HDM__ (Step 14 same-day M+1 vs M+3 Diebold-Mariano)"
CELL_DM = "cell __DM__ (Step 14 candidate Diebold-Mariano)"
evidence = []
for _, r in MONO.iterrows():
    evidence.append({
        "prior": "P4", "group": r["group"],
        "claim": f"{r['group']} {r['wflow_id']} test RMSE M+1 / M+2 / M+3 (point-in-time inputs); monotone increasing",
        "value": f"{r['rmse_M1']:.4f} / {r['rmse_M2']:.4f} / {r['rmse_M3']:.4f}; {bool(r['monotone'])}",
        "grade": "A", "cell": CELL_P4,
    })
for g in GROUPS:
    sub = MONO[MONO["group"] == g]
    evidence.append({
        "prior": "P4", "group": g,
        "claim": f"{g} workflows with monotone RMSE increase M+1<M+2<M+3",
        "value": f"{int(sub['monotone'].sum())} of {len(sub)}", "grade": "A", "cell": CELL_P4,
    })
    hsub = HDM[HDM["group"] == g]
    evidence.append({
        "prior": "P4", "group": g,
        "claim": f"{g} workflows where same-day M+3 error is significantly above M+1 (DM-HLN, Holm 5%)",
        "value": f"{int(hsub['M3_worse_holm_5pct'].sum())} of {len(hsub)}", "grade": "A", "cell": CELL_HDM,
    })
evidence.append({
    "prior": "P4", "group": "all",
    "claim": "workflow x group cells with monotone RMSE increase M+1<M+2<M+3",
    "value": f"{n_mono} of {len(MONO)}", "grade": "A", "cell": CELL_P4,
})

payload = {
    "priors_tested": ["P4"],
    "evidence": evidence,
    "information_set": "asof",
    "selection_vintage_date": str(SELECTION_DATE.date()),
    "forecast_dates": [str(d.date()) for d in VINTAGE_DATES],
    "future_predictors": "callable fill(train_frame, test_keys)",
    "test_inputs": "forecast from data published by each forecast date: calendar inputs "
                   "(seasonal_factor, winter_indicator, temperature) = same day one year earlier; "
                   "other inputs = trailing 365-day mean",
    "groups": GROUPS,
    "workflows": WFLOW_IDS,
    "formulas": FORMULAS,
    "horizon_rmse": {g: HM[g][["wflow_id", "horizon", "rmse", "mae", "mase"]].to_dict("records") for g in GROUPS},
    "dm_candidates": DM.to_dict("records"),
    "dm_candidates_cell": CELL_DM,
    "best_workflow_test_rmse": {g: [best[g], float(test_rmse.loc[best[g], g])] for g in GROUPS},
    "handoff": {"next_notebook": "e2e-05",
                "artifacts": [f"notebooks/gdist/_state/e2e_backtest_{g}.pkl" for g in GROUPS]},
}
path = record_belief("e2e", NOTEBOOK, payload)
print("belief written", path)
print(json.dumps(evidence, indent=2, default=str))
""",
    label="belief",
)

# Substitute real cell indices into the evidence cell.
src = cells[labels["belief"]].source
src = src.replace("__P4__", str(labels["p4"])).replace("__HDM__", str(labels["hdm"])).replace("__DM__", str(labels["dm"]))
cells[labels["belief"]].source = src

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
