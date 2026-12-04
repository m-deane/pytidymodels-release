"""Build notebooks/gdist/e2e/e2e-03-asof-feature-selection.ipynb with nbformat.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_03.py
Execute:     GDIST_NB_ONLY=e2e-03 GDIST_NB_TIMEOUT=7200 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-03-asof-feature-selection.ipynb"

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
# E2E Part 3 — Feature selection on as-of (point-in-time) data

Part 1 ran nine feature-selection methods on the **final, fully revised** history of
each plant group. That is an optimistic benchmark: in production nobody sees the final
revision of last month's data, and nobody sees next year's data at all.

This notebook repeats the same battery using only what was **published by a chosen
forecast date** (the *vintage date*). For each group we:

1. look at how the vintage data is organised and how large the revisions are;
2. build the point-in-time training frame as of the vintage date;
3. run the same nine selectors, form a consensus, and score it against the nine true
   parents (recall and precision);
4. compare the as-of selection with Part 1's static selection, variable by variable;
5. separate the effect of the shorter sample from the effect of unrevised data, using
   final data cut at the same date as a control;
6. use `VintageCV(group_col="group")` to repeat the selection at several earlier vintage
   dates and see how often each variable survives.

The consensus is saved for Parts 4 and 5, which backtest on the months after the
vintage date.

## Hypotheses tested here

- **As-of selection keeps fewer true parents than static selection.** What we expect
  and why: the as-of frame is shorter (it stops at the vintage date) and its most
  recent months are early releases with revision noise. Both reduce the information
  available to each selector, so the consensus should contain fewer of the nine parents
  than Part 1's consensus did.
- **The selection is stable across vintages.** What we expect and why: the smooth
  seasonal drivers dominate the monthly signal (Part 1, Step 1), so they should be
  picked at every vintage date, while the weak iid parents come and go.
"""
)

code(
    """
import json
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
    NON_PARENTS,
    PARENTS,
    STATE,
    TARGET,
    TARGET_RAW,
    ensure_vintage,
    load_gdist,
    monthly,
    parent_recovery,
    record_belief,
    save_plotly,
)

NOTEBOOK = "e2e-03-asof-feature-selection.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
CANDIDATES = PARENTS + NON_PARENTS
VINTAGE_DATE = pd.Timestamp("2022-12-31")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
static_sel = json.loads((STATE / "e2e_static_selected.json").read_text(encoding="utf-8"))
print("static selection loaded for:", list(static_sel))
print("vintage date:", VINTAGE_DATE.date())
"""
)

# --------------------------------------------------------------------------- step 1
md(
    """
## Step 1 — The vintage data

`ensure_vintage()` returns one seeded draw of revision history for the whole panel.
Each row is one observation date as it was published on one `as_of_date`. We check
how many releases each date has and how far after the observation date each release
lands.

The raw outcome column `target_gasoil_spread_m2m3` is a copy of `target`. Left in
place, `target ~ .` would hand the selectors the answer. `ensure_vintage()` already
removes it, including from caches written before that change; we still check for it and
drop any copy before anything else, and print what was dropped.
"""
)

code(
    """
vintage = ensure_vintage()
leak_cols = [c for c in [TARGET_RAW] if c in vintage.columns]
vintage = vintage.drop(columns=leak_cols)
print("dropped outcome alias columns:", leak_cols)
print("rows:", len(vintage), "| groups:", sorted(vintage["group"].unique()))
print("observation dates:", vintage["date"].min().date(), "to", vintage["date"].max().date())
print("as_of dates:", vintage["as_of_date"].min().date(), "to", vintage["as_of_date"].max().date())

releases = vintage.groupby(["group", "date"]).size()
print("releases per (group, date):", releases.value_counts().to_dict())
lag_days = (vintage["as_of_date"] - vintage["date"]).dt.days
vintage["release_no"] = vintage.groupby(["group", "date"])["as_of_date"].rank(method="first").astype(int)
print(vintage.assign(lag_days=lag_days).groupby("release_no")["lag_days"].agg(["min", "max"]).to_string())
"""
)

md(
    """
### What this tells us

Every observation date is published three times: a first release on the day itself,
a revision about 30 days later and a final value about 60 days later. So at any
vintage date, only the most recent two months of history are still unrevised; older
months are already final. The as-of frame therefore differs from the final data in two
ways: it ends at the vintage date, and its last two months carry revision noise.
"""
)

# --------------------------------------------------------------------------- step 2
md(
    """
## Step 2 — How big are the revisions?

For each variable we compare the first release with the final value and express the
mean absolute revision as a fraction of that variable's standard deviation (daily, then
at monthly grain). A ratio near zero means revisions barely matter; a ratio near one
means a first release is about as uncertain as the variable's whole range of movement.
"""
)

code(
    """
cols = CANDIDATES + [TARGET]
first = vintage[vintage["release_no"] == 1].set_index(["group", "date"])[cols]
final = vintage[vintage["release_no"] == 3].set_index(["group", "date"])[cols]
rev = (final - first).abs()


def monthly_rev(frame):
    out = frame.reset_index()
    return monthly(out)


rev_m = (monthly_rev(final) .set_index(["group", "date"])[cols]
         - monthly_rev(first).set_index(["group", "date"])[cols]).abs()
sd_m = monthly_rev(final).set_index(["group", "date"])[cols].std()
revision = pd.DataFrame({
    "mean_abs_revision": rev.mean(),
    "daily_ratio": rev.mean() / final.std(),
    "monthly_ratio": rev_m.mean() / sd_m,
    "is_parent": [c in PARENTS for c in cols],
})
print(revision.round(3).sort_values("monthly_ratio", ascending=False).to_string())
"""
)

code(
    """
big = revision.drop(index=TARGET).sort_values("monthly_ratio", ascending=False)
print(f"Largest monthly revision ratio: {big.index[0]} ({big['monthly_ratio'].iloc[0]:.3f}); "
      f"smallest: {big.index[-1]} ({big['monthly_ratio'].iloc[-1]:.3f}); "
      f"median over predictors: {big['monthly_ratio'].median():.3f}. "
      f"Target monthly ratio: {revision.loc[TARGET, 'monthly_ratio']:.3f}.")
pred_rev = revision.drop(index=TARGET)
higher = pred_rev.index[pred_rev["monthly_ratio"] > pred_rev["daily_ratio"]]
lower = pred_rev.index[pred_rev["monthly_ratio"] < pred_rev["daily_ratio"]]
print(f"Monthly ratio above the daily ratio for {len(higher)} of {len(pred_rev)} predictors "
      f"({', '.join(higher)}); below it for {len(lower)} ({', '.join(lower)}).")
print(f"Predictors with a monthly ratio of 0.25 or more: {list(pred_rev.index[pred_rev['monthly_ratio'] >= 0.25])}")
"""
)

md(
    """
### What this tells us

The printed ratios measure how much an unrevised month can mislead a selector. The
monthly ratio is not simply larger than the daily one: the lines above list which
predictors move up and which move down when daily values are averaged to months. The
seasonal series and the target have the largest month-to-month spread, so their ratios
are small at monthly grain. Only two months of the as-of frame are unrevised, so even a
sizeable ratio touches a small part of the training data. Steps 7 and 8 measure how much
the selection actually changes.
"""
)

# --------------------------------------------------------------------------- step 3
md(
    """
## Step 3 — The point-in-time training frame

We choose **31 December 2022** as the vintage date. The as-of training frame for each
group is every observation date up to then, each at its latest release published on or
before that date (`select_vintage(..., vintage_selection="latest", group_col="group")`).
This leaves the twelve months of 2023 untouched for the backtests in Parts 4 and 5.

`group_col="group"` matters: both groups share observation and release dates, and
without it the selection would keep one row per date and silently drop a group.
`select_vintage` warns that dates after the vintage date have no release yet; that is
the intended cut, so we print the warning count instead of the text.
"""
)

code(
    """
from py_backtest import select_vintage

pit_daily, pit = {}, {}
for g in GROUPS:
    part = vintage.loc[vintage["group"] == g].drop(columns=["release_no"]).reset_index(drop=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        snap = select_vintage(part, as_of_col="as_of_date", date_column="date",
                              vintage_date=VINTAGE_DATE, vintage_selection="latest",
                              group_col="group")
    pit_daily[g] = snap
    pit[g] = monthly(snap.drop(columns=["as_of_date"]))
    age = (VINTAGE_DATE - snap["as_of_date"]).dt.days
    status = np.where((snap["as_of_date"] - snap["date"]).dt.days >= 60, "final",
                      np.where((snap["as_of_date"] - snap["date"]).dt.days >= 30, "second", "first"))
    print(f"{g}: daily rows={len(snap)}, last date={snap['date'].max().date()}, "
          f"monthly rows={len(pit[g])}, release mix={pd.Series(status).value_counts().to_dict()}, "
          f"warnings={len(caught)}")

full_months = monthly(load_gdist(GROUPS[0]))
after = full_months[full_months["date"] > VINTAGE_DATE]
print(f"months left after the vintage date for Parts 4-5: {len(after)} "
      f"({after['date'].min().date()} to {after['date'].max().date()})")
"""
)

code(
    """
check = []
for g in GROUPS:
    assert pit_daily[g]["as_of_date"].max() <= VINTAGE_DATE
    assert pit_daily[g]["date"].max() <= VINTAGE_DATE
    assert TARGET_RAW not in pit[g].columns
    check.append(g)
print("no release after the vintage date and no outcome alias in:", check)
"""
)

md(
    """
### What this tells us

Each group's as-of frame has 36 monthly rows against Part 1's 48, and the release mix
shows that only the last couple of months are first or second releases. The checks
confirm that no row was published after the vintage date and the outcome alias is
gone. Twelve months remain after the cut for out-of-sample backtesting.
"""
)

# --------------------------------------------------------------------------- step 4
md(
    """
## Step 4 — The same selector battery on the as-of frame

The nine methods and their settings are the same as Part 1, run one recipe per method
on `target ~ .` over the 20 candidates, at monthly grain. `step_select_knockoff` runs
with its defaults. One setting differs from the recipe defaults:

- `step_select_ts_stability` wraps a correlation filter (`|r| ≥ 0.3`) over four rolling
  folds of 6 months; its initial window is the frame length minus 24 months (at least
  12), so the four folds fit inside the shorter as-of frame.

A method that warns it fell back to a default answer is marked `ok (fallback)`. A
method that returns all 20 candidates while claiming to select (any method except the
VIF filter) is marked `degenerate`; that happens on very short frames and is not
counted as a vote.
"""
)

code(
    """
from py_recipes import recipe
from py_recipes.steps.feature_selection import StepSelectCorr


def battery(n_rows):
    ts_initial = max(12, n_rows - 24)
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
            cv_folds=4, initial=ts_initial, assess=6, frequency_threshold=0.6),
        "fold_aware": lambda r: r.step_select_fold_aware_importance(
            outcome=TARGET, n_features_to_select=9, random_state=42),
        "block_permutation": lambda r: r.step_select_block_permutation(
            outcome=TARGET, random_state=42),
        "knockoff": lambda r: r.step_select_knockoff(outcome=TARGET),
    }


FALLBACK_MARKERS = ("fallback", "falling back", "keeping all candidate")


def run_battery(frame, fold_context=None):
    X = frame[CANDIDATES + [TARGET]].copy()
    rows = []
    for name, add_step in battery(len(X)).items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                prepped = add_step(recipe(f"{TARGET} ~ .", X)).prep(X, fold_context=fold_context)
                baked = prepped.bake(X)
                kept = [c for c in CANDIDATES if c in baked.columns]
                status = "ok"
            except Exception as exc:  # recorded, not hidden
                kept, status = [], f"error: {type(exc).__name__}: {str(exc)[:120]}"
        notes = sorted({str(w.message)[:160] for w in caught
                        if any(k in str(w.message).lower() for k in FALLBACK_MARKERS)})
        if status == "ok" and notes:
            status = "ok (fallback)"
        if status.startswith("ok") and name != "vif_ts" and len(kept) == len(CANDIDATES):
            status = "degenerate (kept all 20)"
        rows.append({"method": name, "status": status, "kept": kept, "notes": notes})
    return pd.DataFrame(rows)


selection = {g: run_battery(pit[g]) for g in GROUPS}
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

The status column shows which methods finished normally on 36 rows. Any `fallback`
row found nothing that passed its own test and returned its best guess; it still
counts as having run, exactly as in Part 1, so the two consensus sets are built by the
same rule.
"""
)

# --------------------------------------------------------------------------- step 5
md(
    """
## Step 5 — Kept and dropped, method by method

Recall is the share of the nine parents a method kept; precision is the share of its
kept variables that are parents.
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
                           "kept": ", ".join(r["kept"])} for _, r in s.iterrows()])
    per_method[g] = table
    print(f"=== {g}")
    print(table[["method", "status", "n_kept", "parents_kept", "non_parents_kept",
                 "recall", "precision"]].round(2).to_string(index=False))
"""
)

code(
    """
for g in GROUPS:
    print(f"=== {g}: kept per method")
    for _, r in per_method[g].iterrows():
        print(f"[{r['method']}] {r['kept'] or '(none)'}")
"""
)

md(
    """
### What this tells us

The fixed-budget methods (`select_for_model`, `rfe`, `fold_aware`) always return nine,
so their recall moves only through which parents rank in the top nine. The
significance-based methods return as many as the 36 rows support. Comparing each row
with the same row in Part 1 shows where the shorter, partly unrevised frame costs
power; Step 7 does that comparison for the consensus.
"""
)

# --------------------------------------------------------------------------- step 6
md(
    """
## Step 6 — As-of consensus and parent recovery

The consensus is every candidate kept by at least half of the methods that ran
(status starting `ok`). If no candidate reaches half, it falls back to the top vote
count. If the result is still empty, the group falls back to Part 1's static consensus
and the notebook says so; the saved state records the fallback.
"""
)

code(
    """
def consensus_of(sel):
    ran = sel[sel["status"].str.startswith("ok")]
    n_ran = len(ran)
    votes = pd.Series({c: sum(c in k for k in ran["kept"]) for c in CANDIDATES})
    chosen = [c for c in CANDIDATES if n_ran and votes[c] >= n_ran / 2]
    rule = f">= {n_ran / 2:g} of {n_ran} methods"
    if not chosen and n_ran and votes.max() > 0:
        chosen = [c for c in CANDIDATES if votes[c] == votes.max()]
        rule = f"no candidate reached half; kept the top vote count ({votes.max()})"
    return chosen, votes, n_ran, rule


consensus, votes_by_group, recovery, used_static = {}, {}, {}, {}
for g in GROUPS:
    chosen, votes, n_ran, rule = consensus_of(selection[g])
    used_static[g] = not chosen
    if not chosen:
        chosen = list(static_sel[g]["consensus"])
        rule = "as-of consensus empty: FELL BACK to the Part 1 static consensus"
    consensus[g] = chosen
    votes_by_group[g] = votes
    recovery[g] = {**parent_recovery(chosen), **scores(chosen), "n_methods_ran": n_ran}
    r = recovery[g]
    print(f"=== {g}  (rule: {rule})")
    print("votes:", votes[votes > 0].sort_values(ascending=False).to_dict())
    print("as-of consensus:", chosen)
    print("true parents kept:", r["true_positive_parents"])
    print("non-parents kept:", r["false_positive_non_parents"])
    print(f"recall = {r['parents_kept']}/9 = {r['recall']:.3f}; "
          f"precision = {r['parents_kept']}/{r['n_kept']} = {r['precision']:.3f}")
""",
    label="consensus",
)

code(
    """
for g in GROUPS:
    r = recovery[g]
    missing = [p for p in PARENTS if p not in consensus[g]]
    src = "Part 1 static consensus (fallback)" if used_static[g] else "as-of battery"
    print(f"{g}: consensus from the {src}; {r['parents_kept']} of 9 parents, "
          f"precision {r['precision']:.2f}; parents missed: {missing}.")
"""
)

md(
    """
### What this tells us

These lines give the as-of answer for each group. The missed parents are the ones to
watch in the next step: if they are the same iid drivers Part 1 already missed, the
as-of cut has not changed the picture much; if a parent Part 1 found has dropped out,
the shorter or noisier as-of frame cost it.
"""
)

# --------------------------------------------------------------------------- step 7
md(
    """
## Step 7 — Static versus as-of, variable by variable

For each group we line up Part 1's static consensus (read from
`_state/e2e_static_selected.json`) against the as-of consensus. Each variable is
labelled `both`, `static only`, `as-of only` or `neither`.
"""
)

code(
    """
def diff_table(static_set, asof_set):
    rows = []
    for c in CANDIDATES:
        s, a = c in static_set, c in asof_set
        change = {(True, True): "both", (True, False): "static only",
                  (False, True): "as-of only", (False, False): "neither"}[(s, a)]
        rows.append({"variable": c, "is_parent": c in PARENTS, "static": s, "as_of": a,
                     "change": change})
    return pd.DataFrame(rows)


diffs, p3 = {}, {}
for g in GROUPS:
    d = diff_table(static_sel[g]["consensus"], consensus[g])
    diffs[g] = d
    shown = d[d["change"] != "neither"]
    print(f"=== {g}")
    print(shown.to_string(index=False))
    static_tp = int((d["static"] & d["is_parent"]).sum())
    asof_tp = int((d["as_of"] & d["is_parent"]).sum())
    p3[g] = {"static_parents": static_tp, "asof_parents": asof_tp, "diff": asof_tp - static_tp}
    print(f"true parents kept: static {static_tp}, as-of {asof_tp} "
          f"(as-of minus static = {asof_tp - static_tp})")
""",
    label="diff",
)

code(
    """
for g in GROUPS:
    v = p3[g]
    if v["asof_parents"] < v["static_parents"]:
        verdict = "fewer true parents than"
    elif v["asof_parents"] > v["static_parents"]:
        verdict = "more true parents than"
    else:
        verdict = "the same number of true parents as"
    print(f"{g}: the as-of consensus keeps {verdict} the static consensus "
          f"({v['asof_parents']} vs {v['static_parents']}).")
"""
)

md(
    """
### What this tells us

These sentences are the direct test of the first hypothesis for each group. A
difference of one or two parents on a 9-parent problem is small, and both selections
are in-sample (each selector saw its whole training frame), so they rank information
sets rather than measure forecast accuracy. The `static only` and `as-of only` rows
show which variables moved.
"""
)

# --------------------------------------------------------------------------- step 8
md(
    """
## Step 8 — Shorter sample or unrevised data?

The as-of frame differs from the static frame in two ways at once. To separate them we
run the battery a third time on the **final** data cut at the same vintage date. That
control has the same 36 months as the as-of frame but no revision noise. If its
consensus matches the as-of one, the difference from Part 1 comes from losing the 2023
months; if it matches Part 1, the difference comes from the revisions.
"""
)

code(
    """
control_sel, control_cons = {}, {}
for g in GROUPS:
    cut = monthly(load_gdist(g))
    cut = cut[cut["date"] <= VINTAGE_DATE].reset_index(drop=True)
    control_sel[g] = run_battery(cut)
    control_cons[g], _, _, _ = consensus_of(control_sel[g])

rows = []
for g in GROUPS:
    for label, sset in [("static (final, 48 months)", static_sel[g]["consensus"]),
                        ("control (final, cut at vintage date)", control_cons[g]),
                        ("as-of (point-in-time)", consensus[g])]:
        sc = scores(list(sset))
        rows.append({"group": g, "frame": label, "parents_kept": sc["parents_kept"],
                     "n_kept": sc["n_kept"], "precision": round(sc["precision"], 3),
                     "set": ", ".join(sset)})
decomp = pd.DataFrame(rows)
print(decomp.to_string(index=False))
""",
    label="control",
)

code(
    """
for g in GROUPS:
    st, ctl, ao = set(static_sel[g]["consensus"]), set(control_cons[g]), set(consensus[g])
    cut_effect = sorted(ctl ^ st)       # what the shorter sample alone changed
    rev_effect = sorted(ao ^ ctl)       # what revision noise changed on top of the cut
    if ao == st:
        head = "the as-of and static consensus sets are identical"
    else:
        head = f"as-of and static differ by {sorted(ao ^ st)}"
    print(f"{g}: {head}. Cutting the final data at the vintage date changed {cut_effect or 'nothing'}; "
          f"replacing final values with as-of releases then changed {rev_effect or 'nothing'}.")
"""
)

md(
    """
### What this tells us

The sentence for each group splits the static-versus-as-of comparison into two moves:
static to cut-final (the effect of losing the 2023 months) and cut-final to as-of (the
effect of unrevised releases). A variable that enters at one move and leaves at the
next is a borderline candidate whose vote count sits right at the consensus threshold;
it says more about the threshold than about the information set.
"""
)

# --------------------------------------------------------------------------- step 9
md(
    """
## Step 9 — Stability across vintages with `VintageCV(group_col="group")`

One vintage date gives one answer. To see how much the answer depends on the date we
ask `VintageCV` for expanding folds over each group's daily vintage data: an initial
window of 720 observation dates, then a new fold every 90 dates. Each fold's
`training()` frame is the point-in-time data as of that fold's vintage date, built per
(group, date) because we pass `group_col="group"`. We keep only folds whose vintage date
is on or before 31 December 2022, so no fold sees the 2023 backtest months.

Each fold's frame is aggregated to months (a trailing month with fewer than 28 days is
dropped so a partial month does not enter as a full one), and the full battery runs
with a `FoldContext` carrying the fold's vintage date. The output is a selection
frequency: in how many folds each variable made the fold consensus.
"""
)

code(
    """
from py_backtest import VintageCV
from py_recipes.fold_context import FoldContext


def complete_months(daily_frame):
    m = monthly(daily_frame)
    last = daily_frame["date"].max()
    if (last - last.replace(day=1)).days + 1 < 28:
        m = m[m["date"] < last.replace(day=1)]
    return m.reset_index(drop=True)


fold_runs = {}
for g in GROUPS:
    part = vintage.loc[vintage["group"] == g].drop(columns=["release_no"]).reset_index(drop=True)
    vcv = VintageCV(data=part, as_of_col="as_of_date", date_column="date",
                    initial=720, assess=90, expanding=True,
                    outcome_col=TARGET, group_col="group")
    folds = [s for s in vcv if s.get_vintage_info()["vintage_date"] <= VINTAGE_DATE]
    runs = []
    for i, split in enumerate(folds):
        info = split.get_vintage_info()
        train = split.training()
        frame = complete_months(train.drop(columns=["as_of_date"], errors="ignore"))
        ctx = FoldContext(fold_index=i, n_folds=len(folds), as_of_date=info["vintage_date"])
        sel = run_battery(frame, fold_context=ctx)
        chosen, _, n_ran, _ = consensus_of(sel)
        runs.append({"fold": i, "vintage_date": info["vintage_date"].date(),
                     "months": len(frame), "methods_ran": n_ran,
                     "degenerate": ", ".join(sel.loc[sel["status"].str.startswith("degenerate"),
                                                     "method"]) or "-",
                     "consensus": chosen, "selection": sel})
    fold_runs[g] = runs
    print(f"=== {g}: {len(vcv)} VintageCV folds, {len(folds)} with vintage date <= {VINTAGE_DATE.date()}")
    print(pd.DataFrame([{k: r[k] for k in ("fold", "vintage_date", "months", "methods_ran",
                                           "degenerate")} | {"consensus": ", ".join(r["consensus"])}
                        for r in runs]).to_string(index=False))
""",
    label="folds",
)

code(
    """
freq = {}
for g in GROUPS:
    runs = fold_runs[g]
    f = pd.Series({c: sum(c in r["consensus"] for r in runs) / len(runs) for c in CANDIDATES})
    freq[g] = f
table = pd.DataFrame({g: freq[g] for g in GROUPS})
table["is_parent"] = table.index.isin(PARENTS)
print(table[(table[GROUPS] > 0).any(axis=1)].sort_values(GROUPS[0], ascending=False).round(2).to_string())
for g in GROUPS:
    always = [c for c in CANDIDATES if freq[g][c] == 1.0]
    print(f"{g}: mean fold frequency parents = {freq[g][PARENTS].mean():.2f}, "
          f"non-parents = {freq[g][NON_PARENTS].mean():.2f}; in every fold: {always}")
""",
    label="freq",
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, shared_yaxes=True,
                    horizontal_spacing=0.04)
for i, g in enumerate(GROUPS, start=1):
    runs = fold_runs[g]
    z = [[(2 if c in PARENTS else 1) if c in r["consensus"] else 0 for c in CANDIDATES] for r in runs]
    y = [str(r["vintage_date"]) for r in runs]
    fig.add_trace(go.Heatmap(z=z, x=CANDIDATES, y=y, zmin=0, zmax=2, showscale=False,
                             colorscale=[[0.0, "#d9d9d9"], [0.333, "#d9d9d9"], [0.334, "#f0a33a"],
                                         [0.666, "#f0a33a"], [0.667, "#1b9e77"], [1.0, "#1b9e77"]],
                             xgap=1, ygap=1), row=1, col=i)
fig.add_vline(x=len(PARENTS) - 0.5, line_dash="dash", line_color="black")
fig.update_layout(height=420, width=1300,
                  title="Fold consensus by vintage date: green = parent kept, amber = non-parent kept")
fig.update_xaxes(tickangle=60)
print(save_plotly(fig, "e2e-03-fold-selection-frequency"))
fig.show()
"""
)

md(
    """
### What this tells us

Each row of the heatmap is one vintage date; the frequency table counts how often a
variable made the fold consensus. Variables present in every fold are the robust core
of the selection. Variables that appear only at some vintage dates are the ones whose
selection depends on when you happen to look, which is the instability a single
as-of run (Step 6) cannot reveal. The earliest folds have only about two years of
monthly data, so their consensus is the least reliable; any `degenerate` entry other than
`-` marks methods that could not separate 20 candidates on that many rows.
"""
)

# --------------------------------------------------------------------------- step 10
md(
    """
## Step 10 — Collapse diagnostic: pooled `VintageCV` without `group_col`

This step exists only to show why `group_col` is required. Both groups share the same
observation and release dates. A `VintageCV` built on the pooled panel without
`group_col` would pick one row per date and silently drop a group, so the library
refuses it. We build it once and print what happens; nothing downstream uses it.
"""
)

code(
    """
pooled = vintage.drop(columns=["release_no"])
try:
    bad = VintageCV(data=pooled, as_of_col="as_of_date", date_column="date",
                    initial=720, assess=90, expanding=True, outcome_col=TARGET)
    tr = bad[0].training()
    print(f"collapse diagnostic: pooled fold 0 has {len(tr)} rows for "
          f"{tr['date'].nunique()} dates and groups {sorted(tr['group'].unique())}")
except ValueError as exc:
    print("collapse diagnostic (pooled, no group_col) raised ValueError:")
    print("   ", str(exc)[:300])
"""
)

md(
    """
### What this tells us

The pooled build either raises or shows the row loss directly. Every fold used in this
notebook was built per group with `group_col="group"`.
"""
)

# --------------------------------------------------------------------------- step 11
md(
    """
## Step 11 — Save the as-of selection for Parts 4 and 5

We write `notebooks/gdist/_state/e2e_selected.json` with each group's as-of consensus,
the vintage date, the per-method kept lists, and whether any group fell back to the
static consensus.
"""
)

code(
    """
sel_path = STATE / "e2e_selected.json"
out = {g: list(consensus[g]) for g in GROUPS}
out["vintage_date"] = str(VINTAGE_DATE.date())
out["method_kept"] = {g: {r["method"]: list(r["kept"]) for _, r in selection[g].iterrows()}
                      for g in GROUPS}
out["method_status"] = {g: {r["method"]: r["status"] for _, r in selection[g].iterrows()}
                        for g in GROUPS}
out["fallback_to_static"] = {g: bool(used_static[g]) for g in GROUPS}
out["fold_frequency"] = {g: {c: round(float(freq[g][c]), 3) for c in CANDIDATES} for g in GROUPS}
sel_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
back = json.loads(sel_path.read_text(encoding="utf-8"))
print("wrote", sel_path.relative_to(ROOT))
for g in GROUPS:
    print(g, back[g], "| fallback to static:", back["fallback_to_static"][g])
print("vintage_date:", back["vintage_date"])
"""
)

# --------------------------------------------------------------------------- figure
md(
    """
## Step 12 — Parents kept under each information set

A compact picture of Steps 7 and 8: the number of true parents in the consensus under
the static frame, the cut-final control and the as-of frame, per group.
"""
)

code(
    """
fig = go.Figure()
for label in decomp["frame"].unique():
    sub = decomp[decomp["frame"] == label]
    fig.add_trace(go.Bar(name=label, x=sub["group"], y=sub["parents_kept"],
                         text=sub["parents_kept"], textposition="outside"))
fig.update_layout(barmode="group", height=420, width=800, yaxis_title="true parents kept (of 9)",
                  yaxis_range=[0, 9], title="True parents in the consensus, by information set")
print(save_plotly(fig, "e2e-03-parents-by-information-set"))
fig.show()
"""
)

md(
    """
### What this tells us

The bars restate the table from Step 8. If the three bars per group are close, the
information set barely changes how many drivers the battery can find at monthly grain;
the ceiling Part 1 identified (weak iid parents after monthly averaging) still binds.
"""
)

code(
    """
for g in GROUPS:
    v = p3[g]
    core = [c for c in CANDIDATES if freq[g][c] == 1.0]
    print(f"{g}: as-of consensus {consensus[g]} keeps {v['asof_parents']} of 9 parents "
          f"(static: {v['static_parents']}); precision {recovery[g]['precision']:.2f}. "
          f"Selected at every vintage fold: {core}.")
"""
)

# --------------------------------------------------------------------------- close
md(
    """
## What the evidence showed

The final cell prints the per-group numbers and records them for the downstream
parts. Read it with the steps above:

- **As-of versus static parents kept** — Step 7 counts true parents in each consensus;
  both selections are in-sample, so this compares information sets, not forecast skill.
- **Why they differ** — Step 8 attributes the difference to the shorter sample or to
  revision noise using the cut-final control.
- **Stability** — Step 9 shows which variables survive at every vintage date and which
  depend on the date chosen.

Parts 4 and 5 read `_state/e2e_selected.json` and backtest on the months after
31 December 2022.
"""
)

code(
    f"""
CELL_CONS = "cell {labels['consensus']} (Step 6 as-of consensus)"
CELL_DIFF = "cell {labels['diff']} (Step 7 static vs as-of)"
CELL_CTRL = "cell {labels['control']} (Step 8 cut-final control)"
CELL_FREQ = "cell {labels['freq']} (Step 9 VintageCV fold frequency)"
evidence = []
for g in GROUPS:
    v, r = p3[g], recovery[g]
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} true parents kept: as-of consensus",
                     "value": v["asof_parents"], "grade": "B", "cell": CELL_DIFF}})
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} true parents kept: static consensus (Part 1)",
                     "value": v["static_parents"], "grade": "B", "cell": CELL_DIFF}})
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} as-of minus static true parents kept",
                     "value": v["diff"], "grade": "B", "cell": CELL_DIFF}})
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} as-of consensus recall / precision",
                     "value": f"{{r['recall']:.4f}} / {{r['precision']:.4f}}", "grade": "B",
                     "cell": CELL_CONS}})
    ctrl_tp = len(parent_recovery(control_cons[g])["true_positive_parents"])
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} true parents kept: final data cut at vintage date (control)",
                     "value": ctrl_tp, "grade": "B", "cell": CELL_CTRL}})
    evidence.append({{"prior": "P3", "group": g,
                     "claim": f"{{g}} mean VintageCV fold-consensus frequency of parents vs non-parents",
                     "value": f"{{freq[g][PARENTS].mean():.4f}} vs {{freq[g][NON_PARENTS].mean():.4f}}",
                     "grade": "B", "cell": CELL_FREQ}})

summary = pd.DataFrame([{{
    "group": g, "vintage_date": str(VINTAGE_DATE.date()), "methods_ran": recovery[g]["n_methods_ran"],
    "asof_consensus": ", ".join(consensus[g]), "asof_parents": p3[g]["asof_parents"],
    "static_parents": p3[g]["static_parents"], "recall": round(recovery[g]["recall"], 3),
    "precision": round(recovery[g]["precision"], 3), "fallback_to_static": used_static[g],
}} for g in GROUPS])
print(summary.to_string(index=False))

payload = {{
    "priors_tested": ["P3"],
    "evidence": evidence,
    "information_set": "asof",
    "vintage_date": str(VINTAGE_DATE.date()),
    "groups": GROUPS,
    "consensus": consensus,
    "static_consensus": {{g: static_sel[g]["consensus"] for g in GROUPS}},
    "control_consensus": control_cons,
    "fallback_to_static": used_static,
    "true_positive_parents": {{g: recovery[g]["true_positive_parents"] for g in GROUPS}},
    "false_positive_non_parents": {{g: recovery[g]["false_positive_non_parents"] for g in GROUPS}},
    "fold_vintages": {{g: [str(r["vintage_date"]) for r in fold_runs[g]] for g in GROUPS}},
    "handoff": {{"next_notebook": "e2e-04", "artifacts": [str(sel_path.relative_to(ROOT))]}},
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
