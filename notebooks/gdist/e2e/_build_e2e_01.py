"""Build notebooks/gdist/e2e/e2e-01-static-candidate-assessment.ipynb with nbformat.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_01.py
Execute:     GDIST_NB_ONLY=e2e-01 GDIST_NB_TIMEOUT=7200 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-01-static-candidate-assessment.ipynb"
NOTEBOOK = OUT.name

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
# E2E Part 1 — Static candidate assessment on final (revised) data

This notebook is the first stage of the end-to-end GDIST workflow. It works on the
**final, fully revised** history of the synthetic gasoil spread, one plant group at a
time (`GOE_NW` and `GOE_MED`), and asks two questions:

1. Which predictors does a battery of nine feature-selection methods keep, and how
   many of the nine true structural drivers ("parents") does that set contain?
2. How do a handful of candidate formulas compare when fitted with `linear_reg`,
   `rand_forest` and `boost_tree` under time-ordered cross-validation?

Everything here uses information that would only be available after all revisions
have landed, and the selection itself sees the whole sample. Treat the results as an
in-sample benchmark: Part 3 repeats the selection using only as-of information.

## Hypotheses tested here

- **Selection recovers the true drivers.** What we expect and why: the generator builds
  the target from nine named parents plus noise, so a reasonable selector should keep
  at least seven of them while keeping few of the eleven non-parents. We measure this
  with two numbers per group: *recall* (true parents kept / 9) and *precision*
  (true parents kept / everything kept).
- **A selected formula predicts about as well as the true formula.** What we expect and
  why: if selection works, the consensus formula should sit close to `FORMULA_TRUE` in
  cross-validated RMSE, and well ahead of the three-variable `FORMULA_CORE`.
"""
)

code(
    """
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import (
    FORMULA_CORE,
    FORMULA_TRUE,
    GENERATOR,
    NON_PARENTS,
    PARENTS,
    STATE,
    TARGET,
    load_gdist,
    monthly,
    parent_recovery,
    record_belief,
    save_plotly,
)

NOTEBOOK = "e2e-01-static-candidate-assessment.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
CANDIDATES = PARENTS + NON_PARENTS
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
print("parents:", len(PARENTS), "non-parents:", len(NON_PARENTS))
"""
)

# --------------------------------------------------------------------------- data
md(
    """
## Step 1 — Load the final data and aggregate to months

We load each group separately and take month-start means with `monthly()`. Monthly
data is what the later backtests forecast (M+1 to M+3), so the selection should be
made on the same grain.

One property of this data matters for everything that follows. The generator draws
most predictors and the noise term independently **each day**. Averaging about 30 daily
draws shrinks both the noise and the day-to-day variation of those predictors by
roughly √30. The seasonal terms (`seasonal_factor`, `winter_indicator`) are smooth in
time, so they survive averaging almost untouched. We print the spread of each
predictor before and after aggregation so this is visible rather than assumed.
"""
)

code(
    """
daily = {g: load_gdist(g) for g in GROUPS}
data = {g: monthly(daily[g]) for g in GROUPS}
for g in GROUPS:
    m = data[g]
    print(f"{g}: daily rows={len(daily[g])}, monthly rows={len(m)}, "
          f"{m['date'].min().date()} to {m['date'].max().date()}")

spread = pd.DataFrame({
    "daily_sd": daily["GOE_NW"][CANDIDATES].std(),
    "monthly_sd": data["GOE_NW"][CANDIDATES].std(),
})
spread["shrink_ratio"] = (spread["daily_sd"] / spread["monthly_sd"]).round(2)
spread["is_parent"] = spread.index.isin(PARENTS)
print(spread.round(3).sort_values("shrink_ratio").to_string())
"""
)

code(
    """
smooth = spread.loc[spread["shrink_ratio"] < 2].index.tolist()
noisy = spread.loc[spread["shrink_ratio"] >= 4].index.tolist()
print(f"Predictors whose spread survives monthly averaging (ratio < 2): {smooth}")
print(f"Predictors shrunk by 4x or more: {len(noisy)} of {len(CANDIDATES)}")
"""
)

md(
    """
### What this tells us

The printed shrink ratios separate the predictors into two kinds. The seasonal and
temperature series keep most of their variation at monthly grain. The day-by-day iid
predictors lose most of theirs, which means each of them now moves the monthly target
far less than its daily coefficient suggests. With only 48 monthly rows per group,
selectors will find the smooth seasonal series easy to detect and the iid parents hard
to separate from noise. `temperature` is a non-parent that shares the seasonal sine
wave, so it is the obvious candidate for a false positive.
"""
)

# --------------------------------------------------------------------------- battery
md(
    """
## Step 2 — The selector battery

Each of the nine methods runs as its own recipe on `target ~ .`, so one failure cannot
hide the others. The outcome is excluded from every candidate set by the recipe
default (`all_numeric_predictors()`), and the frame passed in holds only the 20
candidates plus `target`.

| method | what it keeps |
|---|---|
| `step_vif(method='ts')` | drops collinear predictors (HAC-corrected VIF); not a relevance filter |
| `step_pvalue` | predictors with a significant OLS coefficient after BY correction |
| `step_select_for_model` | top 9 by random-forest importance (`model_type='rand_forest'`) |
| `step_boruta` | predictors that beat their shuffled shadows |
| `step_rfe` | 9 predictors from recursive feature elimination |
| `step_select_ts_stability` | predictors that a correlation filter keeps in ≥ 60% of rolling folds |
| `step_select_fold_aware_importance` | top 9 by permutation importance inside inner CV |
| `step_select_block_permutation` | predictors whose block-permuted importance is significant (BY, α = 0.1) |
| `step_select_knockoff` | model-X knockoff filter at FDR 0.1 |

One setting needs a note so the reader can check it:

- `step_select_ts_stability` needs a base selector; we wrap a correlation filter
  (`|r| ≥ 0.3` with the outcome) over four rolling folds of 24 + 6 months.

`step_select_knockoff` runs with its defaults (`statistic="lasso"`, FDR 0.1), and the
recipe rejects an unknown statistic name when it is built, so a typo cannot quietly turn
selection off.

We also capture each step's warnings, so a method that fell back to a default answer is
flagged in the results instead of being counted as a real selection.
"""
)

code(
    """
from py_recipes import recipe
from py_recipes.steps.feature_selection import StepSelectCorr


def battery():
    return {
        "vif_ts": lambda r: r.step_vif(threshold=10.0, method="ts"),
        "pvalue": lambda r: r.step_pvalue(outcome=TARGET, threshold=0.05),
        "select_for_model": lambda r: r.step_select_for_model(
            outcome=TARGET, model_type="rand_forest", top_n=9),
        "boruta": lambda r: r.step_boruta(outcome=TARGET, random_state=42),
        "rfe": lambda r: r.step_rfe(outcome=TARGET, n_features=9),
        "ts_stability": lambda r: r.step_select_ts_stability(
            outcome=TARGET,
            base_step=StepSelectCorr(outcome=TARGET, threshold=0.3, method="outcome"),
            cv_folds=4, initial=24, assess=6, frequency_threshold=0.6),
        "fold_aware": lambda r: r.step_select_fold_aware_importance(
            outcome=TARGET, n_features_to_select=9, random_state=42),
        "block_permutation": lambda r: r.step_select_block_permutation(
            outcome=TARGET, random_state=42),
        "knockoff": lambda r: r.step_select_knockoff(outcome=TARGET),
    }


FALLBACK_MARKERS = ("fallback", "falling back", "keeping all candidate")


def run_battery(frame):
    X = frame[CANDIDATES + [TARGET]].copy()
    rows = []
    for name, add_step in battery().items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                baked = add_step(recipe(f"{TARGET} ~ .", X)).prep(X).bake(X)
                kept = [c for c in CANDIDATES if c in baked.columns]
                status = "ok"
            except Exception as exc:  # recorded, not hidden
                kept, status = [], f"error: {type(exc).__name__}: {str(exc)[:120]}"
        notes = sorted({str(w.message)[:160] for w in caught
                        if any(k in str(w.message).lower() for k in FALLBACK_MARKERS)})
        if status == "ok" and notes:
            status = "ok (fallback)"
        rows.append({"method": name, "status": status, "kept": kept, "notes": notes})
    return pd.DataFrame(rows)


selection = {g: run_battery(data[g]) for g in GROUPS}
for g in GROUPS:
    s = selection[g].assign(n_kept=lambda d: d["kept"].str.len())
    print(f"--- {g}")
    print(s[["method", "status", "n_kept"]].to_string(index=False))
    for _, row in s.iterrows():
        for note in row["notes"]:
            print(f"    note [{row['method']}]: {note}")
""",
    label="battery",
)

md(
    """
### What this tells us

The table shows how many predictors each method kept and whether it finished normally.
A row marked `ok (fallback)` means the method found nothing that passed its own test
and returned a default instead (for the knockoff filter, the single largest
W-statistic). Those rows still count as having run, but their one kept variable is a
best guess, not a discovery. Methods with a fixed budget (`select_for_model`, `rfe`,
`fold_aware`) always return nine, so their precision is capped by how many parents rank
in the top nine; methods that test significance return as few as the evidence supports.
"""
)

# --------------------------------------------------------------------------- per-method table
md(
    """
## Step 3 — Kept and dropped, method by method

Below is the full kept/dropped list per method, with recall and precision computed
against the nine true parents using `parent_recovery()`.
"""
)

code(
    """
def scores(kept):
    rec = parent_recovery(kept)
    tp = len(rec["true_positive_parents"])
    return {
        "n_kept": len(kept),
        "parents_kept": tp,
        "non_parents_kept": len(rec["false_positive_non_parents"]),
        "recall": tp / len(PARENTS),
        "precision": (tp / len(kept)) if kept else float("nan"),
    }


per_method = {}
for g in GROUPS:
    s = selection[g]
    table = pd.DataFrame([{"method": r["method"], "status": r["status"], **scores(r["kept"]),
                           "kept": ", ".join(r["kept"]),
                           "dropped": ", ".join(c for c in CANDIDATES if c not in r["kept"])}
                          for _, r in s.iterrows()])
    per_method[g] = table
    print(f"=== {g}")
    print(table[["method", "status", "n_kept", "parents_kept", "non_parents_kept",
                 "recall", "precision"]].round(2).to_string(index=False))
"""
)

code(
    """
for g in GROUPS:
    print(f"=== {g}: kept / dropped")
    for _, r in per_method[g].iterrows():
        print(f"[{r['method']}] kept: {r['kept'] or '(none)'}")
        print(f"{'':>{len(r['method']) + 2}} dropped: {r['dropped'] or '(none)'}")
"""
)

code(
    """
for g in GROUPS:
    t = per_method[g]
    ran = t[t["status"].str.startswith("ok")]
    best = ran.sort_values(["recall", "precision"], ascending=False).iloc[0]
    hit = ran[(ran["recall"] >= 7 / 9) & (ran["precision"] >= 0.6)]
    print(f"{g}: best single method by recall is {best['method']} "
          f"(recall {best['recall']:.2f}, precision {best['precision']:.2f}); "
          f"{len(hit)} of {len(ran)} methods reach recall >= 7/9 with precision >= 0.6.")
"""
)

md(
    """
### What this tells us

The printed sentence names the strongest single method and counts how many methods
clear both bars at once (at least 7 of 9 parents, precision at least 0.6). The two bars
pull in opposite directions: `vif_ts` keeps almost everything, so its recall is high
and its precision sits near the base rate of 9/20 = 0.45; the significance-based
methods keep very little, so their precision can be high while recall stays low.
"""
)

# --------------------------------------------------------------------------- consensus
md(
    """
## Step 4 — Consensus set and parent recovery

The consensus set is every predictor kept by at least half of the methods that ran
(status starting `ok`). If no predictor reaches half, the consensus falls back to the
predictors with the most votes, and the notebook prints that it did so.
"""
)

code(
    """
consensus, votes_by_group, recovery = {}, {}, {}
for g in GROUPS:
    s = selection[g]
    ran = s[s["status"].str.startswith("ok")]
    n_ran = len(ran)
    votes = pd.Series({c: sum(c in k for k in ran["kept"]) for c in CANDIDATES})
    votes_by_group[g] = votes
    chosen = [c for c in CANDIDATES if votes[c] >= n_ran / 2]
    rule = f">= {n_ran / 2:g} of {n_ran} methods"
    if not chosen:
        chosen = [c for c in CANDIDATES if votes[c] == votes.max()]
        rule = f"no predictor reached half; kept the top vote count ({votes.max()})"
    consensus[g] = chosen
    recovery[g] = {**parent_recovery(chosen), **scores(chosen), "n_methods_ran": n_ran}
    print(f"=== {g}  (rule: {rule})")
    print("votes:", votes.sort_values(ascending=False).to_dict())
    print("consensus:", chosen)
    print("true parents kept:", recovery[g]["true_positive_parents"])
    print("non-parents kept:", recovery[g]["false_positive_non_parents"])
    print(f"recall = {recovery[g]['parents_kept']}/9 = {recovery[g]['recall']:.3f}; "
          f"precision = {recovery[g]['parents_kept']}/{recovery[g]['n_kept']} = "
          f"{recovery[g]['precision']:.3f}")
""",
    label="consensus",
)

code(
    """
for g in GROUPS:
    r = recovery[g]
    verdict = ("meets" if (r["parents_kept"] >= 7 and r["precision"] >= 0.6) else "does not meet")
    missing = [p for p in PARENTS if p not in consensus[g]]
    print(f"{g}: the consensus set {verdict} the bar of 7/9 parents with precision >= 0.6. "
          f"Parents it misses: {missing}.")
"""
)

md(
    """
### What this tells us

The two lines above are the direct answer to the first hypothesis for each group. The
missed parents are worth reading alongside Step 1: if they are the iid drivers whose
monthly spread collapsed (Brent, the crude and product inventories, demand and supply
indices, refinery utilisation), the shortfall comes from the information lost by monthly averaging, not
from a defect in any one selector. Because selection saw the full sample, these figures
are in-sample and should be read as an optimistic ceiling.
"""
)

md(
    """
## Step 5 — Save the selection for Part 3

Part 3 repeats the battery on as-of data and compares against this static selection,
so we write the consensus and per-method sets to
`notebooks/gdist/_state/e2e_static_selected.json`.
"""
)

code(
    """
state_path = STATE / "e2e_static_selected.json"
payload = {
    g: {
        "consensus": consensus[g],
        "per_method": {r["method"]: list(r["kept"]) for _, r in selection[g].iterrows()},
    }
    for g in GROUPS
}
state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
check = json.loads(state_path.read_text(encoding="utf-8"))
print("wrote", state_path.relative_to(ROOT))
for g in GROUPS:
    print(g, "consensus:", check[g]["consensus"], "| methods:", list(check[g]["per_method"]))
"""
)

# --------------------------------------------------------------------------- heatmap
md(
    """
## Step 6 — Selection heatmap

Each cell shows whether a method kept a variable. Kept parents are green, kept
non-parents are amber, dropped variables are grey. Columns are ordered parents first,
then non-parents, so a good selector shows a green block on the left and grey on the
right.
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, shared_yaxes=True,
                    horizontal_spacing=0.04)
colorscale = [[0.0, "#d9d9d9"], [0.333, "#d9d9d9"], [0.334, "#f0a33a"], [0.666, "#f0a33a"],
              [0.667, "#1b9e77"], [1.0, "#1b9e77"]]
for i, g in enumerate(GROUPS, start=1):
    s = selection[g]
    z, text = [], []
    for _, r in s.iterrows():
        row = [(2 if c in PARENTS else 1) if c in r["kept"] else 0 for c in CANDIDATES]
        z.append(row)
        text.append([{0: "dropped", 1: "kept (non-parent)", 2: "kept (parent)"}[v] for v in row])
    fig.add_trace(go.Heatmap(z=z, x=CANDIDATES, y=list(s["method"]), zmin=0, zmax=2,
                             colorscale=colorscale, showscale=False, text=text,
                             hovertemplate="%{y} / %{x}: %{text}<extra></extra>",
                             xgap=1, ygap=1), row=1, col=i)
fig.add_vline(x=len(PARENTS) - 0.5, line_dash="dash", line_color="black")
fig.update_layout(height=480, width=1300,
                  title="Selection by method: green = parent kept, amber = non-parent kept, grey = dropped")
fig.update_xaxes(tickangle=60)
print(save_plotly(fig, "e2e-01-selection-heatmap"))
fig.show()
"""
)

code(
    """
for g in GROUPS:
    v = votes_by_group[g]
    print(f"{g}: mean votes per parent = {v[PARENTS].mean():.2f}, "
          f"per non-parent = {v[NON_PARENTS].mean():.2f}; "
          f"most-voted non-parent = {v[NON_PARENTS].idxmax()} ({v[NON_PARENTS].max()} votes)")
"""
)

md(
    """
### What this tells us

The vote averages summarise the heatmap. If parents collect clearly more votes than
non-parents the battery is separating signal from noise, even where individual methods
miss. The most-voted non-parent shows which spurious variable the battery finds most
convincing; a seasonal look-alike such as `temperature` is the expected culprit, because
at monthly grain it is almost a copy of `seasonal_factor`.
"""
)

# --------------------------------------------------------------------------- candidates
md(
    """
## Step 7 — Candidate formulas

We compare four predictor sets per group:

- **consensus** — the set from Step 4;
- **core** — `FORMULA_CORE` (diesel crack, Brent, refinery utilisation);
- **true** — `FORMULA_TRUE`, all nine parents;
- **all20** — every candidate, parents and non-parents.

Each set is crossed with `linear_reg`, `rand_forest` (300 trees) and `boost_tree`
(XGBoost, 200 trees, depth 3, learning rate 0.05), giving 12 workflows per group.
"""
)

code(
    """
FORMULA_ALL = f"{TARGET} ~ " + " + ".join(CANDIDATES)
formulas = {
    g: {
        "consensus": f"{TARGET} ~ " + " + ".join(consensus[g]),
        "core": FORMULA_CORE,
        "true": FORMULA_TRUE,
        "all20": FORMULA_ALL,
    }
    for g in GROUPS
}
for g in GROUPS:
    print(f"=== {g}")
    for k, f in formulas[g].items():
        print(f"{k:>10}: {f}")
"""
)

md(
    """
## Step 8 — Time-ordered resamples

`time_series_cv` from `py_rsample` builds expanding-window folds: at least 24 months of
training, then 6 months of assessment, with consecutive assessment windows that do not
overlap. Six months rather than three keeps the per-fold R² meaningful: on a
three-month window the target barely varies, so R² is dominated by a near-zero
denominator. Each fold's training window ends before its assessment window starts,
which we assert.
"""
)

code(
    """
from py_rsample import time_series_cv

resamples = {}
for g in GROUPS:
    cv = time_series_cv(data[g], date_column="date", initial=24, assess=6, skip=0,
                        cumulative=True, slice_limit=8)
    resamples[g] = cv
    print(f"=== {g}: {len(cv)} folds")
    for k, split in enumerate(cv):
        tr, te = split.training(), split.testing()
        assert tr["date"].max() < te["date"].min()
        print(f"  fold {k}: train {tr['date'].min().date()}..{tr['date'].max().date()} "
              f"({len(tr)}) | assess {te['date'].min().date()}..{te['date'].max().date()} ({len(te)})")
"""
)

md(
    """
### What this tells us

The fold listing shows how many assessment windows each workflow is scored on and that
none of them overlaps its training window. With a handful of six-month windows the
standard errors in the next steps will be wide, so small RMSE gaps between workflows
should not be over-read.
"""
)

# --------------------------------------------------------------------------- fit
md(
    """
## Step 9 — Fit every workflow on every fold

`WorkflowSet.from_cross` builds the 12 workflows; `fit_resamples` fits each one on each
fold and scores RMSE, MAE and R² on the assessment months.
"""
)

code(
    """
from py_parsnip import boost_tree, linear_reg, rand_forest
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, r_squared, rmse

models = {
    "linear_reg": linear_reg(),
    "rand_forest": rand_forest(trees=300).set_mode("regression"),
    "boost_tree": boost_tree(trees=200, tree_depth=3, learn_rate=0.05, seed=42),
}
results, metrics_long = {}, {}
for g in GROUPS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # a dict of named formulas keeps readable workflow ids (consensus_linear_reg, ...)
        wfs = WorkflowSet.from_cross(preproc=formulas[g], models=models)
        results[g] = wfs.fit_resamples(resamples[g], metrics=metric_set(rmse, mae, r_squared),
                                       n_jobs=1)
    cm = results[g].collect_metrics()
    cm["se"] = cm["std"] / np.sqrt(cm["n"])
    metrics_long[g] = cm
    print(f"=== {g}")
    print(cm.pivot(index="wflow_id", columns="metric", values="mean").round(3)
            .sort_values("rmse").to_string())
""",
    label="fit",
)

md(
    """
### What this tells us

This is the raw cross-validated scoreboard. The useful comparison is within a model
family across formulas (does `consensus` land near `true`?) and within a formula across
families (do the tree models gain anything over the linear model on 24 to 42 training
rows?). The next three steps rank the same numbers three different ways.
"""
)

# --------------------------------------------------------------------------- ranking
md(
    """
## Step 10 — Ranking by RMSE with standard-error bars

`rank_results(metric="rmse")` orders the workflows by mean assessment RMSE. The bars show
±1 standard error (fold standard deviation / √folds).
"""
)

code(
    """
ranked = {}
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, horizontal_spacing=0.12)
palette = {"linear_reg": "#1b9e77", "rand_forest": "#7570b3", "boost_tree": "#d95f02"}
for i, g in enumerate(GROUPS, start=1):
    rr = results[g].rank_results(metric="rmse", n=20)
    rr["rmse_se"] = rr["rmse_std"] / np.sqrt(rr["rmse_n"])
    ranked[g] = rr
    print(f"=== {g}")
    print(rr[["rank", "wflow_id", "rmse_mean", "rmse_se", "r_squared_mean", "mae_mean"]]
          .round(3).to_string(index=False))
    for mdl, colour in palette.items():
        sub = rr[rr["model"] == mdl]
        fig.add_trace(go.Bar(x=sub["rmse_mean"], y=sub["wflow_id"], orientation="h",
                             error_x=dict(type="data", array=sub["rmse_se"]),
                             marker_color=colour, name=mdl, showlegend=(i == 1)),
                      row=1, col=i)
    fig.update_yaxes(categoryorder="array", categoryarray=list(rr["wflow_id"])[::-1],
                     row=1, col=i)
fig.update_layout(height=520, width=1300, barmode="overlay",
                  title="Cross-validated RMSE by workflow (±1 SE)")
fig.update_xaxes(title_text="mean assessment RMSE")
print(save_plotly(fig, "e2e-01-rmse-ranking"))
fig.show()
"""
)

code(
    """
for g in GROUPS:
    rr = ranked[g].set_index("wflow_id")
    top = rr.index[0]
    within = rr[rr["rmse_mean"] <= rr.loc[top, "rmse_mean"] + rr.loc[top, "rmse_se"]].index.tolist()
    c, t = rr.loc["consensus_linear_reg"], rr.loc["true_linear_reg"]
    print(f"{g}: best = {top} (RMSE {rr.loc[top, 'rmse_mean']:.3f} ± {rr.loc[top, 'rmse_se']:.3f}); "
          f"within one SE of it: {within}.")
    print(f"    linear_reg: consensus RMSE {c['rmse_mean']:.3f} vs true {t['rmse_mean']:.3f} "
          f"(gap {c['rmse_mean'] - t['rmse_mean']:+.3f}, true SE {t['rmse_se']:.3f}).")
"""
)

md(
    """
### What this tells us

The printed lines give the best workflow, the set that cannot be separated from it at
one standard error, and the gap between the consensus formula and the true formula for
the linear model. A gap larger than the standard error means the consensus set is
leaving real signal on the table; a gap inside it means the selected set predicts as
well as knowing the true structure, on this sample.
"""
)

# --------------------------------------------------------------------------- pareto
md(
    """
## Step 11 — Pareto front: low RMSE and high R²

`pareto({"rmse": "minimize", "r_squared": "maximize"})` returns the non-dominated
workflows (rank 0): no other workflow is better on both metrics at once. The library
names the R² metric `r_squared`.
"""
)

code(
    """
fronts = {}
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, horizontal_spacing=0.1)
for i, g in enumerate(GROUPS, start=1):
    pa = results[g].pareto({"rmse": "minimize", "r_squared": "maximize"})
    fronts[g] = pa
    print(f"=== {g}")
    print(pa.round(3).to_string(index=False))
    front = pa[pa["pareto_rank"] == 0].sort_values("rmse")
    rest = pa[pa["pareto_rank"] > 0]
    fig.add_trace(go.Scatter(x=rest["rmse"], y=rest["r_squared"], mode="markers+text",
                             text=rest["wflow_id"], textposition="top center",
                             textfont=dict(size=9), marker=dict(color="#999999", size=9),
                             name="dominated", showlegend=(i == 1)), row=1, col=i)
    fig.add_trace(go.Scatter(x=front["rmse"], y=front["r_squared"], mode="lines+markers+text",
                             text=front["wflow_id"], textposition="bottom right",
                             textfont=dict(size=10), marker=dict(color="#1b9e77", size=12),
                             line=dict(color="#1b9e77"), name="Pareto front (rank 0)",
                             showlegend=(i == 1)), row=1, col=i)
fig.update_layout(height=520, width=1300, title="Pareto front: RMSE (minimise) vs R² (maximise)")
fig.update_xaxes(title_text="mean RMSE")
fig.update_yaxes(title_text="mean R²")
print(save_plotly(fig, "e2e-01-pareto-front"))
fig.show()
"""
)

code(
    """
for g in GROUPS:
    f0 = fronts[g].loc[fronts[g]["pareto_rank"] == 0, "wflow_id"].tolist()
    print(f"{g}: {len(f0)} workflow(s) on the front: {f0}")
"""
)

md(
    """
### What this tells us

RMSE and R² are computed on the same assessment months, so they usually agree and the
front is short, often a single workflow. A longer front would mean some workflow trades
a slightly worse RMSE for a better R² on folds where the target varies more.
"""
)

# --------------------------------------------------------------------------- desirability
md(
    """
## Step 12 — Desirability score

`desirability()` maps each metric to a 0–1 ramp and combines them with a weighted
geometric mean, so a workflow that is unacceptable on either metric scores zero overall.
We set the bounds from the data rather than by eye:

- RMSE: the best possible value is the monthly noise floor, 8 / √(mean days per month),
  because the daily noise has standard deviation 8 and monthly means average it down;
  the worst acceptable value is the standard deviation of the monthly target, which is
  what predicting the mean would score.
- R²: 0 (no better than the mean) up to 0.9.
"""
)

code(
    """
desir = {}
for g in GROUPS:
    days_per_month = daily[g].set_index("date").resample("MS").size().mean()
    rmse_floor = 8.0 / np.sqrt(days_per_month)
    rmse_ceiling = float(data[g][TARGET].std())
    targets = {
        "rmse": {"goal": "minimize", "low": round(float(rmse_floor), 3), "high": round(rmse_ceiling, 3)},
        "r_squared": {"goal": "maximize", "low": 0.0, "high": 0.9},
    }
    d = results[g].desirability(targets)
    desir[g] = d
    print(f"=== {g}: bounds {targets}")
    print(d.round(3).to_string(index=False))
"""
)

code(
    """
for g in GROUPS:
    d = desir[g]
    nonzero = d[d["desirability"] > 0]
    print(f"{g}: top desirability = {d.iloc[0]['wflow_id']} ({d.iloc[0]['desirability']:.3f}); "
          f"{len(nonzero)} of {len(d)} workflows are acceptable on both metrics.")
"""
)

md(
    """
### What this tells us

Desirability folds the two metrics into one acceptability score. Workflows with zero
desirability have an R² at or below zero, meaning they forecast the assessment months
no better than their mean. Compare the top desirability workflow with the RMSE ranking
in Step 10: when they agree, the choice of headline metric does not change the pick.
"""
)

# --------------------------------------------------------------------------- coefficients
md(
    """
## Step 13 — Linear coefficients against the true structure

We fit `linear_reg` with all 20 candidates on each group's full monthly history and plot
each coefficient with its 95% interval. The true coefficients come from the generator
(`_one_series` in `_md/__data/generate_gdist_fvm_synthetic.py`), which we parse directly
so the reference values cannot drift from the code that made the data. Non-parents have
a true coefficient of zero.

Coefficients sit on very different scales (refinery utilisation is a fraction near 0.8
with a true coefficient of 20; Brent's is 0.3), so raw estimates cannot share one axis.
The forest therefore shows each **t-statistic** (estimate / standard error) with a
±1.96 bar, and a black marker on the side of zero that the generator's sign implies. A
parent recovered with the right sign sits on the same side as its marker, and beyond ±2
if the data identify it clearly. The table below the plot keeps the raw estimates, their
intervals and whether each interval covers the true value.
"""
)

code(
    """
src = Path(GENERATOR).read_text(encoding="utf-8")
block = src[src.index("target = ("): src.index('data["target_gasoil_spread_m2m3"]')]
true_coef = {}
for sign, name, mult in re.findall(r'([+-])\\s*data\\["(\\w+)"\\](?:\\s*\\*\\s*([0-9.]+))?', block):
    true_coef[name] = (1.0 if sign == "+" else -1.0) * float(mult or 1.0)
assert set(true_coef) == set(PARENTS), true_coef
print("true structural coefficients from the generator:", true_coef)
"""
)

code(
    """
coef_tables = {}
for g in GROUPS:
    fit = linear_reg().fit(data[g], FORMULA_ALL)
    _, coefs, _ = fit.extract_outputs()
    c = coefs[coefs["variable"] != "Intercept"][
        ["variable", "coefficient", "std_error", "t_stat", "p_value", "ci_0.025", "ci_0.975"]].copy()
    c["true_coef"] = c["variable"].map(true_coef).fillna(0.0)
    c["is_parent"] = c["variable"].isin(PARENTS)
    c["sign_match"] = np.where(c["is_parent"], np.sign(c["coefficient"]) == np.sign(c["true_coef"]), np.nan)
    c["true_in_ci"] = (c["ci_0.025"] <= c["true_coef"]) & (c["true_coef"] <= c["ci_0.975"])
    coef_tables[g] = c
    print(f"=== {g}")
    print(c.round(3).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, shared_yaxes=True,
                    horizontal_spacing=0.05)
order = CANDIDATES[::-1]
for i, g in enumerate(GROUPS, start=1):
    c = coef_tables[g].set_index("variable").loc[order].reset_index()
    colours = np.where(c["is_parent"], "#1b9e77", "#999999")
    fig.add_trace(go.Scatter(x=c["t_stat"], y=c["variable"], mode="markers",
                             marker=dict(color=colours, size=10),
                             error_x=dict(type="data", array=np.full(len(c), 1.96)),
                             name="estimate t-stat ± 1.96", showlegend=(i == 1)), row=1, col=i)
    expected = np.sign(c["true_coef"]) * 3.0
    fig.add_trace(go.Scatter(x=expected[c["is_parent"]], y=c.loc[c["is_parent"], "variable"],
                             mode="markers", marker=dict(symbol="triangle-right", color="black", size=9),
                             name="true sign (marker at ±3)", showlegend=(i == 1)), row=1, col=i)
    fig.add_vline(x=0, line_color="black", row=1, col=i)
fig.update_layout(height=620, width=1300,
                  title="linear_reg (all 20 predictors): t-statistics vs true signs; green = parent")
fig.update_xaxes(title_text="t-statistic (estimate / std error)")
print(save_plotly(fig, "e2e-01-coefficient-forest"))
fig.show()
"""
)

code(
    """
for g in GROUPS:
    c = coef_tables[g]
    p = c[c["is_parent"]]
    np_ = c[~c["is_parent"]]
    print(f"{g}: parents with the right sign {int(p['sign_match'].sum())}/9; "
          f"parents significant at 5% with the right sign "
          f"{int(((p['p_value'] < 0.05) & p['sign_match'].astype(bool)).sum())}/9; "
          f"true value inside the 95% CI for {int(c['true_in_ci'].sum())}/20 variables; "
          f"non-parents significant at 5%: {np_.loc[np_['p_value'] < 0.05, 'variable'].tolist()}.")
"""
)

md(
    """
### What this tells us

The sign count says how many parents the linear model points the right way, and the
significance count says how many it can actually distinguish from zero on 48 months.
These are the same parents the selectors could or could not find: a parent with a
correct sign but a t-statistic inside ±2 is present in the data yet too weak at monthly
grain to be selected reliably. The confidence-interval coverage checks that the
estimates are honest about that uncertainty. Any non-parent flagged as significant is
the in-sample false positive the selectors are also exposed to.
"""
)

# --------------------------------------------------------------------------- optimisation
md(
    """
## Step 14 — What the fitted structure recommends (a what-if, not advice)

Step 13 left a fitted linear model and the generator's true signs. `py_optimize` can use
both. `optimize_inputs` searches the nine parents inside their observed range, never
refitting, and returns the inputs that maximise the predicted spread.

A linear fit has a known answer, which makes this a check instead of a demonstration. The
prediction is affine in every parent, so the best value of each sits at a bound: the upper
one when the fitted coefficient is positive, the lower one when it is negative. The cell
below asserts exactly that, then compares the direction with the generator's true sign.

Read the result as a what-if reading of the fitted model. The parents are market drivers
(Brent, demand, inventories), not levers anyone sets, so the recommended values describe
the model's slope, not an action. The bounds are each parent's observed monthly minimum
and maximum, so nothing is extrapolated.
"""
)

code(
    """
from py_optimize import optimize_inputs
from py_workflows import workflow

opt_rows = []
for g in GROUPS:
    wf = workflow().add_formula(FORMULA_TRUE).add_model(linear_reg()).fit(data[g])
    _, wf_coefs, _ = wf.extract_outputs()
    fitted = wf_coefs.set_index("variable")["coefficient"]
    bounds = {p: (float(data[g][p].min()), float(data[g][p].max())) for p in PARENTS}
    baseline = {p: float(data[g][p].iloc[-1]) for p in PARENTS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = optimize_inputs(wf, baseline, bounds, objective="maximize", seed=0)
    print(f"=== {g}: method={res.method}, predicted {res.predicted:.3f} "
          f"vs baseline {res.baseline_predicted:.3f}, improvement {res.improvement:.3f}")
    for p in PARENTS:
        lo, hi = bounds[p]
        value = res.best_inputs[p]
        hit = "upper" if abs(value - hi) < 1e-6 else "lower" if abs(value - lo) < 1e-6 else "interior"
        want = "upper" if fitted[p] > 0 else "lower"
        assert hit == want, (g, p, hit, want, float(fitted[p]))
        opt_rows.append({
            "group": g, "parent": p, "fitted_coef": round(float(fitted[p]), 3),
            "recommended": round(float(value), 3), "bound_hit": hit,
            "true_coef": true_coef[p],
            "direction_matches_truth": (hit == "upper") == (true_coef[p] > 0),
        })
opt_table = pd.DataFrame(opt_rows)
print(opt_table.to_string(index=False))
print(opt_table.groupby("group")["direction_matches_truth"].agg(["sum", "count"]))
"""
)

md(
    """
### What this tells us

Every recommended value sits at the bound the fitted sign implies, which is what an exact
solve of an affine model must return, so the optimiser is behaving. The last column is
where the data matters: a parent whose recommended direction disagrees with the true sign
is a parent the monthly fit got wrong (Step 13 lists the same parents), and the
recommendation inherits that error. That is the limit of an optimum over a fitted model:
it is exactly as trustworthy as the coefficients under it.
"""
)

# --------------------------------------------------------------------------- close
md(
    """
## What the evidence showed

The next cell prints the final per-group numbers and records them for the downstream
parts. Read it together with the steps above:

- **Recovery of the true drivers** — recall and precision of the consensus set per group
  (Step 4). These are in-sample: every selector saw the full revised sample.
- **Predictive value of the selected set** — the consensus linear workflow against the
  true-formula linear workflow in cross-validated RMSE (Step 10).
- **Why** — Step 1 and Step 13 show how much of each parent's signal survives monthly
  averaging, which bounds what any selector can recover from 48 rows.

The consensus and per-method sets are saved in `_state/e2e_static_selected.json` for
Part 3, which reruns the same battery with as-of information only.
"""
)

code(
    f"""
CELL_CONSENSUS = "cell {labels['consensus']} (Step 4 consensus)"
CELL_RANK = "cell {labels['fit']} (Step 9 fit_resamples) / Step 10 ranking"
evidence = []
for g in GROUPS:
    r = recovery[g]
    evidence.append({{"prior": "P1", "group": g,
                     "claim": f"{{g}} consensus recall (true parents kept / 9)",
                     "value": round(r["recall"], 4), "grade": "B", "cell": CELL_CONSENSUS}})
    evidence.append({{"prior": "P1", "group": g,
                     "claim": f"{{g}} consensus precision (true parents kept / kept)",
                     "value": round(r["precision"], 4), "grade": "B", "cell": CELL_CONSENSUS}})
    rr = ranked[g].set_index("wflow_id")
    gap = float(rr.loc["consensus_linear_reg", "rmse_mean"] - rr.loc["true_linear_reg", "rmse_mean"])
    evidence.append({{"prior": "P1", "group": g,
                     "claim": f"{{g}} CV RMSE gap consensus_linear_reg minus true_linear_reg",
                     "value": round(gap, 4), "grade": "B", "cell": CELL_RANK}})

summary_rows = []
for g in GROUPS:
    r = recovery[g]
    rr = ranked[g]
    summary_rows.append({{
        "group": g, "methods_ran": r["n_methods_ran"], "consensus_size": r["n_kept"],
        "parents_kept": r["parents_kept"], "recall": round(r["recall"], 3),
        "precision": round(r["precision"], 3),
        "best_workflow": rr.iloc[0]["wflow_id"], "best_rmse": round(float(rr.iloc[0]["rmse_mean"]), 3),
    }})
print(pd.DataFrame(summary_rows).to_string(index=False))

payload = {{
    "priors_tested": ["P1"],
    "evidence": evidence,
    "information_set": "final",
    "groups": GROUPS,
    "consensus": consensus,
    "true_positive_parents": {{g: recovery[g]["true_positive_parents"] for g in GROUPS}},
    "false_positive_non_parents": {{g: recovery[g]["false_positive_non_parents"] for g in GROUPS}},
    "per_method_scores": {{g: per_method[g][["method", "status", "n_kept", "recall", "precision"]]
                          .to_dict(orient="records") for g in GROUPS}},
    "best_workflow": {{g: ranked[g].iloc[0]["wflow_id"] for g in GROUPS}},
    "handoff": {{"next_notebook": "e2e-02", "artifacts": [str(state_path.relative_to(ROOT))]}},
}}
path = record_belief("e2e", NOTEBOOK, payload)
print("belief written", path)
print(json.dumps(evidence, indent=2, default=str))
"""
)

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
