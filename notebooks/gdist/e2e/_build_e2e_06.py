"""Build notebooks/gdist/e2e/e2e-06-streamlined-relationship-eda.ipynb with nbformat.

Part 6 of the GDIST end-to-end series: a compact, as-of-aware look at how the target
relates to its nine parents, whether that relationship breaks, and whether the market
price follows a rolling fair value. Four as-of dates, both plants, interactive figures.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_06.py
Execute:     GDIST_NB_ONLY=e2e-06 GDIST_NB_TIMEOUT=1800 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-06-streamlined-relationship-eda.ipynb"

# Settings shared by the markdown (f-strings) and the setup code cell (placeholders), so they cannot drift.
ROLL = 252          # trailing rolling-OLS window, days
Z_WIN, Z_STEP = 365, 30
LAG_MAX = 30
WIN_CHECK = (60, 120, ROLL)

cells: list = []


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
# Opening: hypotheses (excluded from the 22-cell cap)
md(
    f"""
# Part 6: A compact relationship check at four as-of dates

The earlier parts looked at the final, fully revised data. This notebook asks four plain
questions of the data **as it was known on four dates** (1 June 2021, 1 January 2022,
1 June 2022 and 1 June 2023), for each plant (`GOE_NW` and `GOE_MED`) separately.

## Hypotheses tested here

**What we expect and why.**

1. **Does the price move with its drivers, and has that changed?** The data generator
   builds the target from nine parent predictors plus noise, and the structure does not
   change over time. We therefore expect the same few drivers (`diesel_crack` and
   `refinery_utilization` among them) to matter at every as-of date, with rolling
   estimates that wander only as much as sampling noise allows. Revisions are small, so
   the four as-of snapshots should give nearly the same answer.
2. **Does the price move before or after its drivers?** Nothing in the generator shifts
   a driver in time, so we expect the strongest relationship at lag 0 (same day).
3. **Does the relationship break?** With a fixed structure we expect no structural break
   to be flagged. A test that never flags anything proves little, so we also plant a
   break in a copy of the data and check that the test can see it.
4. **Does the market price follow fair value?** Fair value here is the price a rolling
   regression predicts from that day's drivers. Because the target is the regression
   structure plus noise, we expect the gap between market and fair value to be about as
   large as the noise the regression leaves unexplained. That would make the gap
   unexplained noise; it would say nothing about mispricing.

## Methodological choices

- **Information set.** Each snapshot holds, for every observation date up to the as-of
  date, the latest release published on or before that date. The snapshot therefore ends
  on the as-of date and never contains a later release.
- **Rolling window.** Every rolling regression uses the last **{ROLL} days** (trailing:
  the value on a date uses only that date and earlier days). A window in which the
  winter indicator never changes makes its coefficient impossible to estimate, so the
  rolling-coefficient cell under question 1 counts how often that happens for windows of
  {WIN_CHECK[0]}, {WIN_CHECK[1]} and {WIN_CHECK[2]} days. Nine parents plus a constant make ten parameters.
- **Fair value and gap.** Fair value on day *t* comes from the regression fitted on the {ROLL}
  days ending on day *t − 1*, applied to the drivers observed on day *t*. The market price
  is the observed target. The gap is market minus fair value.
- **Lead-lag.** Correlations are computed for lags from −{LAG_MAX} to +{LAG_MAX} days on all days up to
  the as-of date (an expanding window that grows with the as-of date). A short rolling window picks a
  different best lag almost every time for a weak driver such as `refinery_utilization`,
  so it measures noise rather than timing. A positive lag means the driver is shifted
  forward in time, so it **leads** the price.
- **Breaks.** The test is the OLS-CUSUM test on the residuals of the nine-parent
  regression at the 5% level, with the planted-break check described under question 3.

All results are descriptions of the history available at each date. The gap in question 4
is a one-day-ahead prediction error, so it is the one result here that never saw the day
it is judged on.
"""
)

# ---------------------------------------------------------------------------
code(
    r'''
# Setup: imports, the four as-of dates, and the Panel helper. Every control (dropdown or
# slider) switches trace visibility; Panel.check asserts one flag per trace in each state,
# at least two differing states per control, and the figure size budget.
import os
import sys
import warnings
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.colors import qualitative
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.diagnostic import acorr_ljungbox, breaks_cusumolsresid
from statsmodels.tsa.stattools import acf

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import PARENTS, TARGET, ensure_vintage, load_gdist, record_belief, save_plotly

NOTEBOOK = "e2e-06-streamlined-relationship-eda.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
HIGHLIGHT = ["diesel_crack", "refinery_utilization"]
ASOF = [pd.Timestamp(d) for d in ("2021-06-01", "2022-01-01", "2022-06-01", "2023-06-01")]
ASOF_LABEL = [d.strftime("%Y-%m-%d") for d in ASOF]
COMBOS = [(g, lab) for g in GROUPS for lab in ASOF_LABEL]
COMBO_LABEL = [f"{g} · {lab}" for g, lab in COMBOS]
ROLL = __ROLL__          # trailing rolling-OLS window, days
Z_WIN, Z_STEP = __Z_WIN__, __Z_STEP__
LAGS = list(range(-__LAG_MAX__, __LAG_MAX__ + 1))
NPAR = len(PARENTS) + 1        # parents plus constant
POINT_BUDGET = 240             # budget in "full daily traces" (1461 points each)
MAX_HTML_BYTES = 15_000_000
COLORS = qualitative.D3
FIG_MB = {}
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


class Panel:
    """A Plotly figure whose controls only switch trace visibility.

    Each trace is added with a state key. A trace with key None is always visible; a
    trace with a key is visible only in the control state with that key.
    """

    def __init__(self, **subplot_kw):
        self.fig = make_subplots(**subplot_kw)
        self.keys = []

    def add(self, trace, key=None, row=1, col=1):
        self.fig.add_trace(trace, row=row, col=col)
        self.keys.append(key)

    def controls(self, states, labels, title, dropdown=True, slider=True, slider_label=""):
        fig, n = self.fig, len(self.fig.data)
        assert n == len(self.keys)
        masks = [[(k is None) or (k == s) for k in self.keys] for s in states]
        for i, tr in enumerate(fig.data):
            tr.visible = masks[0][i]
        buttons = [dict(label=lab, method="update",
                        args=[{"visible": m}, {"title.text": f"{title} — {lab}"}])
                   for lab, m in zip(labels, masks)]
        steps = [dict(label=lab, method="update",
                      args=[{"visible": m}, {"title.text": f"{title} — {lab}"}])
                 for lab, m in zip(labels, masks)]
        if dropdown:
            fig.update_layout(updatemenus=[dict(type="dropdown", buttons=buttons, active=0,
                                                x=0.0, xanchor="left", y=1.16, yanchor="top")])
        if slider:
            fig.update_layout(sliders=[dict(active=0, steps=steps, x=0.05, len=0.9, y=-0.08,
                                            currentvalue=dict(prefix=slider_label))])
        fig.update_layout(title=dict(text=f"{title} — {labels[0]}"),
                          margin=dict(t=150, b=120, l=60, r=30))
        self.check(title)

    def check(self, title):
        fig, n = self.fig, len(self.fig.data)
        controls = [("dropdown", [b.args[0]["visible"] for b in m.buttons]) for m in fig.layout.updatemenus]
        controls += [("slider", [s.args[0]["visible"] for s in sl.steps]) for sl in fig.layout.sliders]
        assert controls, f"{title}: no control attached"
        for kind, masks in controls:
            assert all(len(m) == n for m in masks), f"{title}: {kind} mask length differs from {n} traces"
            assert len({tuple(m) for m in masks}) >= 2, f"{title}: {kind} is a no-op"
            print(f"  {title}: {kind} with {len(masks)} states, visible traces per state "
                  f"{sorted({sum(m) for m in masks})} of {n}")

    def finish(self, stem):
        points = sum(len(t.x) for t in self.fig.data if getattr(t, "x", None) is not None)
        assert points / 1461 <= POINT_BUDGET, f"{stem}: {points / 1461:.0f} full-trace equivalents"
        paths = save_plotly(self.fig, stem)
        size = os.path.getsize(paths["html"])
        assert size < MAX_HTML_BYTES, f"{stem}: html {size / 1e6:.1f} MB"
        FIG_MB[stem] = round(size / 1e6, 2)
        print(f"saved {stem}: {len(self.fig.data)} traces, {points / 1461:.0f} full-trace equivalents, "
              f"{FIG_MB[stem]} MB html")
        self.fig.show()


print("parents:", PARENTS)
print("as-of dates:", ASOF_LABEL)
'''.replace("__ROLL__", str(ROLL)).replace("__Z_WIN__", str(Z_WIN)).replace("__Z_STEP__", str(Z_STEP))
    .replace("__LAG_MAX__", str(LAG_MAX))
)

# ---------------------------------------------------------------------------
md(
    """
## The four snapshots

`select_vintage(..., vintage_selection="latest", group_col="group")` keeps one release per
observation date and plant: the latest one published by the as-of date. `group_col` matters
because both plants share observation and release dates; without it one plant would be
dropped. The function also warns that it returned fewer (group, date) combinations than exist in
the data. That is the intended cut, because later dates have no release yet, so the
warning is counted and its text shortened rather than printed in full. The slider chooses the
as-of date; markers show the days whose target was later revised.
"""
)

code(
    r'''
from py_backtest import select_vintage

V = ensure_vintage()
FINAL = load_gdist()
SNAP, snap_rows, warn_msgs, warn_counts = {}, [], set(), []
for a, lab in zip(ASOF, ASOF_LABEL):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        both = select_vintage(V, as_of_col="as_of_date", date_column="date", vintage_date=a,
                              vintage_selection="latest", group_col="group")
    warn_msgs.update(str(w.message)[:90] for w in caught)
    warn_counts.append(len(caught))
    assert both["as_of_date"].max() <= a, f"release after {lab}"
    assert both["date"].max() <= a
    for g in GROUPS:
        s = both[both["group"] == g].sort_values("date").reset_index(drop=True)
        assert s["date"].is_unique
        fin = FINAL[FINAL["group"] == g].set_index("date")[TARGET].reindex(s["date"]).to_numpy()
        s["final_target"] = fin
        s["revised"] = ~np.isclose(s[TARGET].to_numpy(), fin, atol=1e-9)
        SNAP[(g, lab)] = s[["date", "as_of_date", *PARENTS, TARGET, "final_target", "revised"]]
        snap_rows.append(dict(group=g, as_of=lab, rows=len(s), first_date=s["date"].min().date(),
                              last_date=s["date"].max().date(), last_release=s["as_of_date"].max().date(),
                              revised_vs_final=int(s["revised"].sum()),
                              mean_abs_revision=float(np.abs(s[TARGET] - fin).mean())))
snap_tbl = pd.DataFrame(snap_rows)
print(f"select_vintage warnings per call (four calls): {warn_counts}; distinct text: {sorted(warn_msgs)}")
print(snap_tbl.round(4).to_string(index=False))

pair_rows = []
for g in GROUPS:
    for a, b in zip(ASOF_LABEL[:-1], ASOF_LABEL[1:]):
        sa, sb = SNAP[(g, a)].set_index("date")[TARGET], SNAP[(g, b)].set_index("date")[TARGET]
        common = sa.index.intersection(sb.index)
        pair_rows.append(dict(group=g, from_asof=a, to_asof=b, last_date_differs=sa.index.max() != sb.index.max(),
                              common_days=len(common), days_changed=int(((sa[common] - sb[common]).abs() > 0).sum()),
                              mean_abs_change=float((sa[common] - sb[common]).abs().mean())))
pair_tbl = pd.DataFrame(pair_rows)
print(pair_tbl.round(4).to_string(index=False))

p = Panel(rows=2, cols=1, shared_xaxes=True, subplot_titles=GROUPS, vertical_spacing=0.12)
for lab in ASOF_LABEL:
    for gi, g in enumerate(GROUPS, start=1):
        s = SNAP[(g, lab)]
        p.add(go.Scatter(x=s["date"], y=s[TARGET], mode="lines", name="target as known", line=dict(color=COLORS[0], width=1),
                         showlegend=gi == 1), key=lab, row=gi)
        r = s[s["revised"]]
        p.add(go.Scatter(x=r["date"], y=r[TARGET], mode="markers", name="later revised", marker=dict(color=COLORS[3], size=5),
                         showlegend=gi == 1), key=lab, row=gi)
p.controls(ASOF_LABEL, ASOF_LABEL, "Target as known at each as-of date", dropdown=False, slider_label="as-of: ")
p.fig.update_layout(height=620)
p.finish("e2e-06-snapshots")
'''
)

# ---------------------------------------------------------------------------
md(
    f"""
## Question 1 of 4: Does the price move with its drivers, and has that changed?

We expect the nine parents to matter at every as-of date, with the coefficients wandering
only within the noise of a {ROLL}-day estimate. Three views follow. First, the target
against each driver (the line is a one-variable fit, so it ignores the other drivers).
Second, the rolling correlation of the target with each driver. Third, the rolling
regression coefficients with 95% bands next to the whole-snapshot value.
"""
)

code(
    r'''
p = Panel(rows=3, cols=3, subplot_titles=PARENTS, horizontal_spacing=0.07, vertical_spacing=0.09)
for g, lab in COMBOS:
    s = SNAP[(g, lab)]
    age = (pd.Timestamp(lab) - s["date"]).dt.days
    for pi, par in enumerate(PARENTS):
        r_, c_ = pi // 3 + 1, pi % 3 + 1
        marker = dict(color=age, colorscale="Viridis", cmin=0, cmax=int(age.max()), size=4, opacity=0.6,
                      showscale=pi == 0, colorbar=dict(title="days before as-of", len=0.4, y=0.85))
        p.add(go.Scatter(x=s[par], y=s[TARGET], mode="markers", marker=marker, name=par, showlegend=False),
              key=(g, lab), row=r_, col=c_)
        slope, icpt = np.polyfit(s[par], s[TARGET], 1)
        xs = np.array([s[par].min(), s[par].max()])
        p.add(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", line=dict(color="black", width=2),
                         name=f"{par}: slope {slope:.2f}, r {s[par].corr(s[TARGET]):.2f}", showlegend=False),
              key=(g, lab), row=r_, col=c_)
p.controls(COMBOS, COMBO_LABEL, "Target against each driver", slider_label="plant · as-of: ")
p.fig.update_layout(height=900)
p.finish("e2e-06-scatter")
'''
)

code(
    r'''
rc_rows = []
p = Panel(rows=1, cols=2, subplot_titles=GROUPS, shared_yaxes=True)
for par in PARENTS:
    for gi, g in enumerate(GROUPS, start=1):
        for ai, lab in enumerate(ASOF_LABEL):
            s = SNAP[(g, lab)]
            rc = s[TARGET].rolling(ROLL).corr(s[par])          # trailing: day t and the 251 days before it
            full = s[TARGET].corr(s[par])
            ok = rc.dropna()
            rc_rows.append(dict(group=g, as_of=lab, parent=par, full_corr=full, last_roll=ok.iloc[-1],
                                roll_min=ok.min(), roll_max=ok.max(), windows=len(ok),
                                opposite_sign=float((np.sign(ok) != np.sign(full)).mean())))
            p.add(go.Scatter(x=s["date"][ok.index], y=ok, mode="lines", name=f"as-of {lab}",
                             line=dict(color=COLORS[ai], width=1.5), legendgroup=lab, showlegend=gi == 1),
                  key=par, col=gi)
rc_tbl = pd.DataFrame(rc_rows)
p.controls(PARENTS, PARENTS, f"Trailing {ROLL}-day correlation of the target with", slider_label="driver: ")
p.fig.update_yaxes(range=[-1, 1])
p.fig.update_layout(height=520)
p.finish("e2e-06-rolling-corr")
print(rc_tbl[rc_tbl["as_of"] == ASOF_LABEL[-1]].round(3).to_string(index=False))
'''
)

code(
    r'''
TERMS = ["const"] + PARENTS
ROLLS, FULL, rb_rows, health = {}, {}, [], []
for key in COMBOS:
    s = SNAP[key]
    X = sm.add_constant(s[PARENTS].astype(float), has_constant="add")
    y = s[TARGET].astype(float)
    res = RollingOLS(y, X, window=ROLL, min_nobs=ROLL).fit()
    par_, bse_ = res.params.copy(), res.bse.copy()
    par_.index = bse_.index = pd.Index(s["date"])
    full = sm.OLS(y, X).fit()
    last = sm.OLS(y.iloc[-ROLL:], X.iloc[-ROLL:]).fit()
    assert np.allclose(par_.iloc[-1].to_numpy(), last.params.to_numpy(), atol=1e-6)      # tool check of the rolling fit
    assert np.allclose(bse_.iloc[-1].to_numpy(), last.bse.to_numpy(), atol=1e-6)
    ROLLS[key], FULL[key] = dict(params=par_, bse=bse_, X=X, y=y), full
    for term in TERMS:
        b, se = par_[term].dropna(), bse_[term].dropna()
        lo, hi = b - 1.96 * se, b + 1.96 * se
        rb_rows.append(dict(group=key[0], as_of=key[1], term=term, full_coef=full.params[term], full_se=full.bse[term],
                            roll_min=b.min(), roll_max=b.max(), roll_last=b.iloc[-1],
                            cover=float(((lo <= full.params[term]) & (hi >= full.params[term])).mean()),
                            excludes_zero=float(((lo > 0) | (hi < 0)).mean()),
                            sign_flip=float((np.sign(b) != np.sign(full.params[term])).mean()),
                            se_ratio=float(se.median() / full.bse[term])))
    # window health: finite coefficients, well-conditioned standardised design, band narrower than 10x the coefficient
    n = len(s)
    for end in range(ROLL, n + 1):
        Xw = X.iloc[end - ROLL:end]
        Z = np.column_stack([np.ones(ROLL), (Xw.iloc[:, 1:] - Xw.iloc[:, 1:].mean()) / Xw.iloc[:, 1:].std(ddof=0).replace(0, 1)])
        cond_ok = np.linalg.cond(Z) < 1e6
        row = par_.iloc[end - 1]
        width = 2 * 1.96 * bse_.iloc[end - 1]
        good = np.isfinite(row[PARENTS]) & (width[PARENTS] < 10 * full.params[PARENTS].abs()) & cond_ok
        health.append(float(good.mean()))
rb_tbl = pd.DataFrame(rb_rows)
WIN_CHECK = __WIN_CHECK__
const_rows = []
for w in WIN_CHECK:
    tot = flat = 0
    for key in COMBOS:
        wi = SNAP[key]["winter_indicator"]
        ok_ = (wi.rolling(w).max() == wi.rolling(w).min()).iloc[w - 1:]
        tot, flat = tot + len(ok_), flat + int(ok_.sum())
    const_rows.append((w, flat, tot))
print("trailing windows in which winter_indicator never changes (all 8 plant x as-of cells): "
      + "; ".join(f"{w} days: {f} of {t} ({f / t:.1%})" for w, f, t in const_rows))
WINDOW_HEALTH = float(np.mean(health))
print(f"rolling OLS checked against a direct fit on the last window; share of (window x parent) estimates "
      f"usable: {WINDOW_HEALTH:.3f} over {len(health)} windows")

# one thinned copy for plotting: every second day keeps the shape and halves the file
STEP = 2
p = Panel(rows=5, cols=2, subplot_titles=TERMS, horizontal_spacing=0.08, vertical_spacing=0.07)
for key in COMBOS:
    par_, bse_, full = ROLLS[key]["params"], ROLLS[key]["bse"], FULL[key]
    for ti, term in enumerate(TERMS):
        r_, c_ = ti // 2 + 1, ti % 2 + 1
        b, se = par_[term].dropna().iloc[::STEP], bse_[term].dropna().iloc[::STEP]
        p.add(go.Scatter(x=b.index, y=b - 1.96 * se, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False),
              key=key, row=r_, col=c_)
        p.add(go.Scatter(x=b.index, y=b + 1.96 * se, mode="lines", line=dict(width=0), fill="tonexty",
                         fillcolor="rgba(31,119,180,0.25)", hoverinfo="skip", showlegend=False), key=key, row=r_, col=c_)
        p.add(go.Scatter(x=b.index, y=b, mode="lines", line=dict(color=COLORS[0], width=1.5),
                         name=f"{term}: rolling", showlegend=False), key=key, row=r_, col=c_)
        p.add(go.Scatter(x=[b.index.min(), b.index.max()], y=[full.params[term]] * 2, mode="lines",
                         line=dict(color="black", width=1, dash="dash"),
                         name=f"{term}: whole snapshot {full.params[term]:.2f}", showlegend=False), key=key, row=r_, col=c_)
p.controls(COMBOS, COMBO_LABEL, f"Trailing {ROLL}-day regression coefficients, 95% band (dashed: whole snapshot)",
           slider_label="plant · as-of: ")
p.fig.update_layout(height=1150)
p.finish("e2e-06-rolling-beta")
latest = rb_tbl[(rb_tbl["as_of"] == ASOF_LABEL[-1]) & (rb_tbl["term"] != "const")]
print(latest.round(3).to_string(index=False))
'''.replace("__WIN_CHECK__", repr(WIN_CHECK))
)

code(
    r'''
last = ASOF_LABEL[-1]
for g in GROUPS:
    t = rb_tbl[(rb_tbl.group == g) & (rb_tbl.as_of == last) & (rb_tbl.term != "const")].set_index("term")
    clear = t.index[(t.full_coef.abs() / t.full_se) > 1.96].tolist()
    print(f"- {g}, as of {last}: {len(clear)} of {len(PARENTS)} coefficients differ from zero over the whole snapshot "
          f"({', '.join(clear) if clear else 'none'}).")
    for par in HIGHLIGHT:
        r = t.loc[par]
        c = rc_tbl[(rc_tbl.group == g) & (rc_tbl.as_of == last) & (rc_tbl.parent == par)].iloc[0]
        verdict = (f"stayed inside the 95% band in {r.cover:.0%} of windows" if r.cover >= 0.90 and r.sign_flip == 0
                   else f"left the 95% band in {1 - r.cover:.0%} of windows (windows overlap, so treat this as a guide)")
        print(f"  {par}: coefficient {r.full_coef:.3f} (standard error {r.full_se:.3f}); rolling estimate ran from "
              f"{r.roll_min:.3f} to {r.roll_max:.3f}; the 95% band held the whole-snapshot value in {r.cover:.0%} of windows "
              f"(95% expected for a fixed relationship) and the sign differed in {r.sign_flip:.0%} of windows; rolling correlation {c.roll_min:.2f} to {c.roll_max:.2f} "
              f"(whole snapshot {c.full_corr:.2f}) -> {verdict}.")
    steady = t.index[(t.cover >= 0.90) & (t.sign_flip == 0)].tolist()
    print(f"  {len(steady)} of {len(PARENTS)} parents had a 95% band holding the whole-snapshot value in at least 90% of windows "
          f"with no sign change; the others are {', '.join(sorted(set(PARENTS) - set(steady))) or 'none'}.")
    print(f"  A 252-day window has a median standard error {t.se_ratio.median():.1f} times the whole-snapshot one, "
          f"so rolling paths are expected to wander by about that factor.")
'''
)

# ---------------------------------------------------------------------------
md(
    f"""
## Question 2 of 4: Does the price move before or after its drivers?

We expect the strongest relationship at lag 0. The figure shows, for the chosen driver,
the correlation between the target on day *t* and the driver on day *t − lag* (lags −{LAG_MAX} to +{LAG_MAX}), using all
days up to each as-of date (four as-of dates overlaid, one plant per column). A positive
lag means the driver comes first. The grey band is the range inside which a correlation
cannot be told from zero for the number of days available at the latest as-of date; the
text below the figure quotes that band and the average over all four as-of dates.
"""
)

code(
    r'''
def lagcorr(x, y, k):
    xs = x.shift(k)
    m = xs.notna() & y.notna()
    return float(np.corrcoef(xs[m], y[m])[0, 1])


ll_rows, profiles = [], {}
for key in COMBOS:
    s = SNAP[key]
    for par in PARENTS:
        prof = [lagcorr(s[par], s[TARGET], k) for k in LAGS]
        profiles[(key, par)] = prof
        absr = np.abs(prof)
        kbest = LAGS[int(np.argmax(absr))]
        ll_rows.append(dict(group=key[0], as_of=key[1], parent=par, n=len(s), r_lag0=prof[LAGS.index(0)],
                            best_lag=kbest, r_best=prof[int(np.argmax(absr))], band=1.96 / np.sqrt(len(s))))
ll_tbl = pd.DataFrame(ll_rows)

p = Panel(rows=1, cols=2, subplot_titles=GROUPS, shared_yaxes=True)
for par in PARENTS:
    for gi, g in enumerate(GROUPS, start=1):
        for ai, lab in enumerate(ASOF_LABEL):
            p.add(go.Scatter(x=LAGS, y=profiles[((g, lab), par)], mode="lines+markers", marker=dict(size=3),
                             line=dict(color=COLORS[ai], width=1.5), name=f"as-of {lab}", legendgroup=lab,
                             showlegend=gi == 1), key=par, col=gi)
p.controls(PARENTS, PARENTS, "Correlation of the target with the driver at each lag (days; positive: driver leads)",
           slider_label="driver: ")
band = ll_tbl[ll_tbl.as_of == ASOF_LABEL[-1]]["band"].mean()
p.fig.add_hrect(y0=-band, y1=band, fillcolor="grey", opacity=0.15, line_width=0)
p.fig.add_vline(x=0, line_dash="dot", line_color="black")
p.fig.update_xaxes(title_text="lag in days")
p.fig.update_layout(height=520)
p.finish("e2e-06-lead-lag")
print(ll_tbl[ll_tbl.as_of == ASOF_LABEL[-1]].round(3).to_string(index=False))
'''
)

code(
    r'''
band_latest = float(ll_tbl[ll_tbl.as_of == ASOF_LABEL[-1]]["band"].mean())
for par in HIGHLIGHT:
    t = ll_tbl[ll_tbl.parent == par]
    n0 = int((t.best_lag == 0).sum())
    print(f"- {par}: the largest |correlation| was at lag 0 in {n0} of {len(t)} plant x as-of cells; correlation at lag 0 ran "
          f"from {t.r_lag0.min():.2f} to {t.r_lag0.max():.2f} (cannot-be-told-from-zero band about +/-{band_latest:.3f} at the latest as-of date, "
          f"+/-{t.band.mean():.3f} averaged over all four as-of dates).")
    off = t[t.best_lag != 0]
    for _, r in off.iterrows():
        print(f"  {r.group} as of {r.as_of}: best lag {int(r.best_lag)} days, r {r.r_best:.3f} against {r.r_lag0:.3f} at lag 0 "
              f"-> gain {abs(r.r_best) - abs(r.r_lag0):.3f}.")
seen = ll_tbl[ll_tbl.r_lag0.abs() > ll_tbl.band]
share0 = float((seen.best_lag == 0).mean())
weak = sorted(set(PARENTS) - set(ll_tbl[ll_tbl.r_best.abs() > ll_tbl.band].parent))
print(f"- Over all parents, cells with a correlation beyond the band had their best lag at 0 in {share0:.0%} of {len(seen)} cells.")
print(f"- Parents whose correlation stays inside the band at every lag in every cell: {', '.join(weak) if weak else 'none'}.")
latest_ll = ll_tbl[(ll_tbl.as_of == last) & (ll_tbl.best_lag != 0)]
for _, r in latest_ll.iterrows():
    gain = abs(r.r_best) - abs(r.r_lag0)
    edge = " (at the edge of the scanned range, so the timing is not pinned down)" if abs(r.best_lag) == max(LAGS) else ""
    print(f"  {r.group}, {r.parent}: best lag {int(r.best_lag)} days, |r| {abs(r.r_best):.3f} against {abs(r.r_lag0):.3f} at lag 0 "
          f"(gain {gain:.3f}){edge}.")
'''
)

# ---------------------------------------------------------------------------
md(
    f"""
## Question 3 of 4: Does the relationship break?

With a fixed structure we expect no flag. Two views are given for each plant and as-of
date. The left panel is the OLS-CUSUM path: the running sum of the nine-parent regression
residuals, scaled so that a path leaving the dashed 5% bounds signals a break. The right
panel shows, for each parent, how many standard errors a window's coefficient sits
from the whole-snapshot coefficient ({Z_WIN}-day windows start every {Z_STEP} days; beyond ±3 would be
unusual). Because a test that never flags proves little, the table that follows plants a
break in a copy of each snapshot (a level shift of one residual standard deviation, and a
50% change in the `diesel_crack` slope, both from the middle of the sample) and reports
whether the same test sees it.
"""
)

code(
    r'''
KS_BOUND = float(stats.kstwobign.isf(0.05))
DDOF = NPAR


def cusum_path(resid, ddof):
    r = np.asarray(resid, float)
    n = len(r)
    return np.cumsum(r) / np.sqrt((r ** 2).sum() / (n - ddof) * n)


def z_path(key):
    s, full = SNAP[key], FULL[key]
    X, y = ROLLS[key]["X"], ROLLS[key]["y"]
    n = len(s)
    starts = list(range(0, n - Z_WIN + 1, Z_STEP))
    if starts[-1] != n - Z_WIN:
        starts.append(n - Z_WIN)
    rows = []
    for st in starts:
        r = sm.OLS(y.iloc[st:st + Z_WIN], X.iloc[st:st + Z_WIN]).fit()
        rows.append(pd.Series(((r.params[PARENTS] - full.params[PARENTS]) / r.bse[PARENTS]).to_numpy(), index=PARENTS,
                              name=s["date"].iloc[st + Z_WIN - 1]))
    return pd.DataFrame(rows)


def cusum_p(frame):
    X = sm.add_constant(frame[PARENTS].astype(float), has_constant="add")
    res = sm.OLS(frame[TARGET].astype(float), X).fit()
    return float(breaks_cusumolsresid(res.resid.to_numpy(), ddof=DDOF)[1]), res


br_rows, ZP, CP = [], {}, {}
for key in COMBOS:
    s, full = SNAP[key], FULL[key]
    stat, pval, _ = breaks_cusumolsresid(full.resid.to_numpy(), ddof=DDOF)
    path = cusum_path(full.resid, DDOF)
    assert np.isclose(np.abs(path).max(), stat)                      # the plotted path is the tested statistic
    CP[key] = path
    ZP[key] = z_path(key)
    zmax = ZP[key].abs().max()
    resid_sd = float(np.sqrt(full.scale))
    row = dict(group=key[0], as_of=key[1], cusum_stat=float(stat), cusum_p=float(pval), flag_5pct=bool(pval < 0.05),
               peak_date=s["date"].iloc[int(np.argmax(np.abs(path)))].date(), max_abs_z=float(zmax.max()),
               max_z_parent=zmax.idxmax(), z_windows=len(ZP[key]))
    s_level = s.copy()
    mid = len(s_level) // 2
    s_level.loc[mid:, TARGET] = s_level.loc[mid:, TARGET] + resid_sd
    s_slope = s.copy()
    x = s_slope["diesel_crack"]
    s_slope.loc[mid:, TARGET] = s_slope.loc[mid:, TARGET] + 0.5 * full.params["diesel_crack"] * (x.loc[mid:] - x.mean())
    row["planted_level_p"], row["planted_slope_p"] = cusum_p(s_level)[0], cusum_p(s_slope)[0]
    row["planted_level_flag"], row["planted_slope_flag"] = row["planted_level_p"] < 0.05, row["planted_slope_p"] < 0.05
    br_rows.append(row)
br_tbl = pd.DataFrame(br_rows)
print(br_tbl.round(4).to_string(index=False))

p = Panel(rows=1, cols=2, subplot_titles=["OLS-CUSUM path (dashed: 5% bounds)", f"{Z_WIN}-day coefficient z-scores (dashed: ±3)"],
          horizontal_spacing=0.08)
for key in COMBOS:
    d = SNAP[key]["date"]
    p.add(go.Scatter(x=d, y=CP[key], mode="lines", line=dict(color=COLORS[0], width=1.5), name="CUSUM path", showlegend=False),
          key=key, col=1)
    for sign in (1, -1):
        p.add(go.Scatter(x=[d.min(), d.max()], y=[sign * KS_BOUND] * 2, mode="lines", line=dict(color="black", dash="dash", width=1),
                         name="5% bound", showlegend=False, hoverinfo="skip"), key=key, col=1)
    for pi, par in enumerate(PARENTS):
        z = ZP[key][par]
        p.add(go.Scatter(x=z.index, y=z, mode="lines+markers", marker=dict(size=3), line=dict(width=1.2, color=COLORS[pi % 10]),
                         name=par), key=key, col=2)
    for sign in (1, -1):
        p.add(go.Scatter(x=[ZP[key].index.min(), ZP[key].index.max()], y=[3 * sign] * 2, mode="lines",
                         line=dict(color="black", dash="dash", width=1), showlegend=False, hoverinfo="skip"), key=key, col=2)
p.controls(COMBOS, COMBO_LABEL, "Break checks", slider_label="plant · as-of: ")
p.fig.update_layout(height=520)
p.finish("e2e-06-breaks")
'''
)

code(
    r'''
nflag = int(br_tbl.flag_5pct.sum())
lo = br_tbl.loc[br_tbl.cusum_p.idxmin()]
print(f"- OLS-CUSUM at 5%: {nflag} of {len(br_tbl)} plant x as-of cells flagged a break; the smallest p-value was "
      f"{lo.cusum_p:.3f} ({lo.group}, as of {lo.as_of}).")
if nflag:
    for _, r in br_tbl[br_tbl.flag_5pct].iterrows():
        print(f"  flagged: {r.group} as of {r.as_of}, p {r.cusum_p:.3f}, largest excursion near {r.peak_date}.")
nl, ns = int(br_tbl.planted_level_flag.sum()), int(br_tbl.planted_slope_flag.sum())
print(f"- Planted breaks: the same test flagged the level shift in {nl} of {len(br_tbl)} copies and the 50% slope change in "
      f"{ns} of {len(br_tbl)} copies.")
if ns < len(br_tbl):
    print("  So a slope change of that size can pass unnoticed: 'no flag' rules out large level shifts, not every kind of change.")
zbad = br_tbl[br_tbl.max_abs_z > 3]
print(f"- Largest 365-day coefficient departure: {br_tbl.max_abs_z.max():.2f} standard errors "
      f"({br_tbl.loc[br_tbl.max_abs_z.idxmax(), 'max_z_parent']}); cells beyond 3: {len(zbad)} of {len(br_tbl)}.")
'''
)

# ---------------------------------------------------------------------------
md(
    f"""
## Question 4 of 4: Does the market price follow fair value?

Fair value on each day comes from the regression fitted on the {ROLL} days that end the day
before, applied to that day's drivers. The market price is the observed target. We expect
the two to track each other closely and the gap (market minus fair) to be about as large
as the unexplained noise. The top panel shows market and fair value, the bottom panel the
gap with dashed lines at ±2 residual standard deviations of the whole-snapshot regression.
"""
)

code(
    r'''
GAP, gap_rows = {}, []
for key in COMBOS:
    R = ROLLS[key]
    X, y, par_ = R["X"].copy(), R["y"], R["params"]
    X.index = y.index = par_.index
    fair = (X * par_.shift(1)).sum(axis=1, min_count=NPAR)          # coefficients from the window ending the day BEFORE
    df = pd.DataFrame({"market": y, "fair": fair}).dropna()
    df["gap"] = df["market"] - df["fair"]
    assert len(df) == len(y) - ROLL
    t0 = len(y) // 2                                              # look-ahead check against a direct fit
    direct = sm.OLS(y.iloc[t0 - ROLL:t0], X.iloc[t0 - ROLL:t0]).fit()
    assert np.isclose(float(X.iloc[t0] @ direct.params), float(fair.iloc[t0]), atol=1e-6)
    leaky = sm.OLS(y.iloc[t0 - ROLL + 1:t0 + 1], X.iloc[t0 - ROLL + 1:t0 + 1]).fit()
    GAP[key] = df
    gap = df["gap"].to_numpy()
    resid_sd = float(np.sqrt(FULL[key].scale))
    runs = max(len(list(v)) for _, v in groupby(np.sign(gap)))
    fit = sm.OLS(df["market"], sm.add_constant(df["fair"])).fit()
    gap_rows.append(dict(group=key[0], as_of=key[1], n_gap=len(df), gap_sd=float(gap.std(ddof=1)), resid_sd=resid_sd,
                         sd_ratio=float(gap.std(ddof=1)) / resid_sd, mean_gap=float(gap.mean()),
                         ar1=float(acf(gap, nlags=1, fft=False)[1]), ar1_band=1.96 / np.sqrt(len(gap)),
                         ljung_box_p10=float(acorr_ljungbox(gap, lags=[10])["lb_pvalue"].iloc[0]),
                         beyond_2sd=float((np.abs(gap) > 2 * resid_sd).mean()), longest_same_sign_run=runs,
                         run_reference=float(np.log2(len(gap))), corr_market_fair=float(df["market"].corr(df["fair"])),
                         slope_market_on_fair=float(fit.params["fair"]),
                         fair_if_today_in_window_minus_fair=float(float(X.iloc[t0] @ leaky.params) - float(fair.iloc[t0]))))
gap_tbl = pd.DataFrame(gap_rows)
print("look-ahead check passed for all 8 cells: fair value matches a fit on days t-252..t-1 only")

p = Panel(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
for key in COMBOS:
    df, rs = GAP[key], float(np.sqrt(FULL[key].scale))
    p.add(go.Scatter(x=df.index, y=df["market"], mode="lines", name="market price", line=dict(color=COLORS[0], width=1)), key=key, row=1)
    p.add(go.Scatter(x=df.index, y=df["fair"], mode="lines", name="fair value", line=dict(color=COLORS[1], width=1)), key=key, row=1)
    p.add(go.Scatter(x=df.index, y=df["gap"], mode="lines", name="gap (market - fair)", line=dict(color=COLORS[2], width=1)), key=key, row=2)
    for sign in (1, -1):
        p.add(go.Scatter(x=[df.index.min(), df.index.max()], y=[2 * rs * sign] * 2, mode="lines",
                         line=dict(color="black", dash="dash", width=1), name="±2 residual sd", showlegend=sign == 1,
                         hoverinfo="skip"), key=key, row=2)
p.controls(COMBOS, COMBO_LABEL, "Market price, fair value and gap", slider_label="plant · as-of: ")
p.fig.update_layout(height=640)
p.finish("e2e-06-fair-value")
'''
)

code(
    r'''
p = Panel(rows=1, cols=1)
lagsx = list(range(1, 31))
for key in COMBOS:
    g_ = GAP[key]["gap"].to_numpy()
    a = acf(g_, nlags=30, fft=False)[1:]
    b = 1.96 / np.sqrt(len(g_))
    p.add(go.Bar(x=lagsx, y=a, name="autocorrelation of the gap", marker_color=COLORS[2]), key=key)
    for sign in (1, -1):
        p.add(go.Scatter(x=[0.5, 30.5], y=[sign * b] * 2, mode="lines", line=dict(color="black", dash="dash", width=1),
                         name="95% band if no autocorrelation", showlegend=sign == 1, hoverinfo="skip"), key=key)
p.controls(COMBOS, COMBO_LABEL, "Autocorrelation of the gap (days)", slider_label="plant · as-of: ")
p.fig.update_yaxes(range=[-0.5, 0.5])
p.fig.update_xaxes(title_text="lag in days")
p.fig.update_layout(height=430)
p.finish("e2e-06-gap-acf")
print(gap_tbl.round(3).to_string(index=False))
'''
)

code(
    r'''
print(f"- Spread: the gap's standard deviation was {gap_tbl.sd_ratio.min():.2f} to {gap_tbl.sd_ratio.max():.2f} times the "
      f"whole-snapshot residual standard deviation ({gap_tbl.resid_sd.min():.1f} to {gap_tbl.resid_sd.max():.1f}).")
near = bool((gap_tbl.sd_ratio < 1.1).all())
print("  " + ("A gap this close to the residual spread is the regression's own unexplained noise plus a little estimation error; "
              "it is not a separate mispricing signal." if near else
              "Some gaps are noticeably wider than the residual spread, so part of the gap is estimation error or a changing relationship."))
inside = int((gap_tbl.ar1.abs() < gap_tbl.ar1_band).sum())
print(f"- Persistence: the one-day autocorrelation of the gap ran from {gap_tbl.ar1.min():.3f} to {gap_tbl.ar1.max():.3f}; "
      f"it was inside the no-autocorrelation band in {inside} of {len(gap_tbl)} cells, and the Ljung-Box p-value over ten days "
      f"was at least {gap_tbl.ljung_box_p10.min():.2f}.")
print(f"- Size: gaps beyond two residual standard deviations occurred on {gap_tbl.beyond_2sd.min():.1%} to "
      f"{gap_tbl.beyond_2sd.max():.1%} of days; the longest same-sign run was {gap_tbl.longest_same_sign_run.min()} to "
      f"{gap_tbl.longest_same_sign_run.max()} days against about {gap_tbl.run_reference.mean():.0f} expected from chance alone.")
print(f"- Tracking: market and fair value had a correlation of {gap_tbl.corr_market_fair.min():.2f} to "
      f"{gap_tbl.corr_market_fair.max():.2f}; regressing market on fair value gave a slope of "
      f"{gap_tbl.slope_market_on_fair.min():.2f} to {gap_tbl.slope_market_on_fair.max():.2f}.")
mean_z = gap_tbl.mean_gap / (gap_tbl.gap_sd / np.sqrt(gap_tbl.n_gap))
print(f"- Bias: the mean gap was {gap_tbl.mean_gap.min():.2f} to {gap_tbl.mean_gap.max():.2f}, within two standard errors of zero in "
      f"{int((mean_z.abs() < 2).sum())} of {len(gap_tbl)} cells (largest {mean_z.abs().max():.1f}).")
'''
)

# ---------------------------------------------------------------------------
code(
    r'''
rows = []
for key in COMBOS:
    g, lab = key
    rb = rb_tbl[(rb_tbl.group == g) & (rb_tbl.as_of == lab)].set_index("term")
    rc = rc_tbl[(rc_tbl.group == g) & (rc_tbl.as_of == lab)].set_index("parent")
    ll = ll_tbl[(ll_tbl.group == g) & (ll_tbl.as_of == lab)].set_index("parent")
    br = br_tbl[(br_tbl.group == g) & (br_tbl.as_of == lab)].iloc[0]
    gp = gap_tbl[(gap_tbl.group == g) & (gap_tbl.as_of == lab)].iloc[0]
    sn = snap_tbl[(snap_tbl.group == g) & (snap_tbl.as_of == lab)].iloc[0]
    rows.append({
        "group": g, "as_of": lab, "days": int(sn.rows),
        "diesel_corr": rc.loc["diesel_crack", "full_corr"],
        "diesel_beta": rb.loc["diesel_crack", "full_coef"], "diesel_beta_se": rb.loc["diesel_crack", "full_se"],
        "diesel_roll_cover": rb.loc["diesel_crack", "cover"],
        "refinery_beta": rb.loc["refinery_utilization", "full_coef"], "refinery_beta_se": rb.loc["refinery_utilization", "full_se"],
        "diesel_best_lag": int(ll.loc["diesel_crack", "best_lag"]), "refinery_best_lag": int(ll.loc["refinery_utilization", "best_lag"]),
        "cusum_p": br.cusum_p, "cusum_flag": bool(br.flag_5pct),
        "gap_sd_ratio": gp.sd_ratio, "gap_ar1": gp.ar1,
    })
ACROSS = pd.DataFrame(rows)
print(ACROSS.round(3).to_string(index=False))
'''
)

md(
    """
## What the evidence showed

The table above has one row per plant and as-of date with the key figure from each
question, so reading down a plant's rows shows whether moving the as-of date changes any
answer. The sentences below are computed from that table and the tables before it, so they
stay true if the data are regenerated.
"""
)

code(
    r'''
for g in GROUPS:
    t = ACROSS[ACROSS.group == g].reset_index(drop=True)
    a, b = t.iloc[0], t.iloc[-1]
    move = abs(b.diesel_beta - a.diesel_beta)
    print(f"{g}")
    print(f"- Drivers: from the {a.as_of} to the {b.as_of} snapshot the diesel_crack correlation went from {a.diesel_corr:.2f} to "
          f"{b.diesel_corr:.2f} and its coefficient from {a.diesel_beta:.2f} to {b.diesel_beta:.2f}; the standard error was "
          f"{a.diesel_beta_se:.2f} at the first date and {b.diesel_beta_se:.2f} at the last, so the move is "
          f"{move / b.diesel_beta_se:.1f} latest-date standard errors. The refinery_utilization coefficient went from "
          f"{a.refinery_beta:.2f} to {b.refinery_beta:.2f} (standard errors {a.refinery_beta_se:.2f} and {b.refinery_beta_se:.2f}).")
    print(f"- Timing: best lag for diesel_crack was {sorted(set(t.diesel_best_lag))} days and for refinery_utilization "
          f"{sorted(set(t.refinery_best_lag))} days across the four dates.")
    print(f"- Breaks: the OLS-CUSUM p-value ranged from {t.cusum_p.min():.2f} to {t.cusum_p.max():.2f}; "
          f"{int(t.cusum_flag.sum())} of {len(t)} dates were flagged.")
    print(f"- Fair value: the gap's spread was {t.gap_sd_ratio.min():.2f} to {t.gap_sd_ratio.max():.2f} times the residual spread, "
          f"with a one-day autocorrelation of {t.gap_ar1.min():.2f} to {t.gap_ar1.max():.2f}.")
stable_move = (ACROSS.groupby("group").diesel_beta.agg(lambda s: s.max() - s.min()) /
               ACROSS.groupby("group").diesel_beta_se.min()).round(2).to_dict()
print("- Largest change in the diesel_crack coefficient across dates, in units of the smallest standard error: "
      + ", ".join(f"{g} {v_:.1f}" for g, v_ in stable_move.items()) + ".")
def span(col):
    lo_, hi_ = int(col.min()), int(col.max())
    return f"{lo_}" if lo_ == hi_ else f"{lo_} to {hi_}"


print(f"- Snapshots differ from one another: the last observed date moved between consecutive as-of dates in "
      f"{int(pair_tbl.last_date_differs.sum())} of {len(pair_tbl)} pairs, and {span(pair_tbl.days_changed)} of the "
      f"{span(pair_tbl.common_days)} common days per pair changed value; the mean change was at most {pair_tbl.mean_abs_change.max():.3f}.")
'''
)

code(
    r'''
def v(x):
    return float(round(float(x), 4))


evidence = []
evidence.append({"prior": "C1", "claim": "share of (252-day window x parent) estimates finite, well-conditioned and with a band narrower "
                 "than ten times the coefficient", "value": v(WINDOW_HEALTH), "grade": "B", "cell": "rolling coefficients"})
for _, r in gap_tbl.iterrows():
    evidence.append({"prior": "C2", "group": r.group, "as_of": r.as_of,
                     "claim": "gap standard deviation divided by whole-snapshot residual standard deviation (one-day-ahead fair value)",
                     "value": v(r.sd_ratio), "grade": "A", "cell": "gap table"})
    evidence.append({"prior": "C2", "group": r.group, "as_of": r.as_of, "claim": "one-day autocorrelation of the gap",
                     "value": v(r.ar1), "grade": "A", "cell": "gap table"})
for par in HIGHLIGHT:
    t = ll_tbl[ll_tbl.parent == par]
    evidence.append({"prior": "C3", "claim": f"{par}: cells (of {len(t)}) with the largest |correlation| at lag 0, expanding window, lags -30..30",
                     "value": f"{int((t.best_lag == 0).sum())} of {len(t)}", "grade": "B", "cell": "lead-lag table"})
    evidence.append({"prior": "C3", "claim": f"{par}: correlation at lag 0, range over cells",
                     "value": f"{t.r_lag0.min():.3f} to {t.r_lag0.max():.3f}", "grade": "B", "cell": "lead-lag table"})
evidence.append({"prior": "C4", "claim": "OLS-CUSUM 5% flags on the real snapshots (cells of 8)",
                 "value": f"{int(br_tbl.flag_5pct.sum())} of {len(br_tbl)}", "grade": "B", "cell": "break table"})
evidence.append({"prior": "C4", "claim": "smallest OLS-CUSUM p-value on the real snapshots", "value": v(br_tbl.cusum_p.min()),
                 "grade": "B", "cell": "break table"})
evidence.append({"prior": "C4", "claim": "planted level shift (1 residual sd) flagged", "value": f"{int(br_tbl.planted_level_flag.sum())} of {len(br_tbl)}",
                 "grade": "B", "cell": "break table"})
evidence.append({"prior": "C4", "claim": "planted 50% diesel_crack slope change flagged", "value": f"{int(br_tbl.planted_slope_flag.sum())} of {len(br_tbl)}",
                 "grade": "B", "cell": "break table"})
evidence.append({"prior": "C5", "claim": "consecutive as-of pairs whose last observed date differs", "value": f"{int(pair_tbl.last_date_differs.sum())} of {len(pair_tbl)}",
                 "grade": "B", "cell": "snapshot table"})
evidence.append({"prior": "C5", "claim": "common days whose target changed between consecutive snapshots, range over pairs",
                 "value": f"{int(pair_tbl.days_changed.min())} to {int(pair_tbl.days_changed.max())}", "grade": "B", "cell": "snapshot table"})
evidence.append({"prior": "C5", "claim": "largest mean absolute change in target between consecutive snapshots", "value": v(pair_tbl.mean_abs_change.max()),
                 "grade": "B", "cell": "snapshot table"})
for stem, mb in FIG_MB.items():
    evidence.append({"prior": "C6", "claim": f"{stem}: saved html size (MB), one dropdown and one slider (as-of slider only for snapshots)",
                     "value": mb, "grade": "C", "cell": "figure cells"})

payload = {
    "priors_tested": ["C1", "C2", "C3", "C4", "C5", "C6"],
    "evidence": evidence,
    "tables": {
        "snapshots": snap_tbl.astype({"first_date": str, "last_date": str, "last_release": str}).round(5).to_dict(orient="records"),
        "snapshot_pairs": pair_tbl.round(5).to_dict(orient="records"),
        "rolling_coefficients_latest": rb_tbl[rb_tbl.as_of == ASOF_LABEL[-1]].round(5).to_dict(orient="records"),
        "lead_lag": ll_tbl.round(5).to_dict(orient="records"),
        "breaks": br_tbl.astype({"peak_date": str}).round(5).to_dict(orient="records"),
        "gap": gap_tbl.round(5).to_dict(orient="records"),
        "across_as_of": ACROSS.round(5).to_dict(orient="records"),
    },
    "settings": {"roll_days": ROLL, "z_window_days": Z_WIN, "lags": [min(LAGS), max(LAGS)], "as_of": ASOF_LABEL},
    "information_set": "as-of (four vintage dates, latest release by each date)",
}
path = record_belief("e2e", NOTEBOOK, payload)
print("written:", path)
print(pd.DataFrame(evidence)[["prior", "claim", "value", "grade", "cell"]].to_string(index=False, max_colwidth=90))
'''
)

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, OUT)
n_code_md = len(cells) - 1
print(f"wrote {OUT} ({len(cells)} cells, {n_code_md} excluding the opening hypotheses cell)")
assert n_code_md <= 22
