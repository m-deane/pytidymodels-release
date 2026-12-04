"""Build notebooks/gdist/e2e/e2e-02-temporal-relationship-eda.ipynb with nbformat.

Part 2 of the GDIST end-to-end series: how the target's relationship with each
predictor, and with pairs of predictors, evolves over time, per group, on final data.

Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_02.py
Execute:     GDIST_NB_ONLY=e2e-02 GDIST_NB_TIMEOUT=7200 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-02-temporal-relationship-eda.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
md(
    """
# Part 2 — How relationships evolve over time

Part 1 asked which predictors matter on the full sample. This notebook asks a different
question: **does the answer change over time?** A predictor that is strong on average can
be strong in one year and absent in the next, and a forecasting model trained on one
regime can fail in another. Everything here uses the **final (fully revised) data**, one
plant at a time (`GOE_NW` and `GOE_MED`). Every rolling window is **trailing**: the value
plotted on a date uses only that date and the days before it.

## Hypotheses tested here

**What we expect and why.**

1. *The two highlighted drivers keep a stable effect.* `diesel_crack` and
   `refinery_utilization` are structural drivers of the gasoil spread. If the relationship
   is fixed, a coefficient estimated on any trailing year should have a 95% interval that
   contains the full-sample coefficient in roughly 95% of windows, and a test of "same
   coefficient in every calendar year" should not reject.
   We call a coefficient **stable** when (a) at least 90% of the 365-day windows contain
   the full-sample value in their 95% interval and (b) the calendar-year equality test has
   p ≥ 0.05. The coefficient of variation (CV) of the rolling path is reported as a
   measure of precision, not stability: a small, imprecisely measured effect can have a
   large CV and still be stable.
2. *Seasonal drivers show up at lags of ±12 months*, because a seasonal series correlates
   with itself one year later. Non-seasonal drivers should matter only at lag 0.
3. *There is no structural break* in the full regression: the CUSUM of recursive
   residuals stays inside its 95% band and no month-by-month Chow test survives a
   multiple-testing correction.
4. *The two plants behave alike*: the rolling coefficient paths of `GOE_NW` and `GOE_MED`
   track each other and their full-sample coefficients do not differ significantly.

All results in this notebook are **in-sample** descriptions of the final data. They say
how the relationships looked historically; they are not out-of-sample evidence.
"""
)

md(
    """
## Step 0 — Setup

Imports, the shared helpers in `gdistlib`, and the list of predictors. `PARENTS` are the
nine predictors the data generator actually uses; the other eleven are distractors.
"""
)

code(
    """
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from scipy import stats
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats import diagnostic as smd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import NON_PARENTS, PARENTS, TARGET, load_gdist, monthly, record_belief, save_plotly

NOTEBOOK = "e2e-02-temporal-relationship-eda.ipynb"
GROUPS = ["GOE_NW", "GOE_MED"]
HIGHLIGHT = ["diesel_crack", "refinery_utilization"]
PREDICTORS = PARENTS + NON_PARENTS
CORR_WINDOWS = [90, 180, 365]
OLS_WINDOW = 365
OLS_WINDOW_ALT = 180
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
print("parents:", PARENTS)
print("non-parents:", NON_PARENTS)
"""
)

md(
    """
## Step 1 — Load the final data, one frame per plant

Daily rows are the native frequency. Monthly means (`monthly`) are used where the analysis
is about months: the lead/lag table, STL and the monthly ACF.
"""
)

code(
    """
daily = {g: load_gdist(g).sort_values("date").reset_index(drop=True) for g in GROUPS}
month = {g: monthly(daily[g]) for g in GROUPS}
for g in GROUPS:
    d, m = daily[g], month[g]
    print(f"{g}: daily {d.shape[0]} rows {d['date'].min().date()} -> {d['date'].max().date()}, "
          f"monthly {m.shape[0]} rows, target mean {d[TARGET].mean():.2f} sd {d[TARGET].std():.2f}")
"""
)

md(
    """
**What this tells us.** Each plant has four years of daily data (1,461 rows) and 48 monthly
means. A 365-day window therefore gives about three years of rolling estimates; the
lead/lag table at ±12 months uses 36 overlapping months at its widest lag.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 2 — Rolling correlation of the target with each predictor

**What.** For every predictor, the Pearson correlation with the target over a trailing
window of 90, 180 and 365 days. **Why.** Correlation is the simplest view of whether a
relationship is present, and the three windows show how much of the wobble is just
sampling noise: short windows swing more even when nothing changes.

For a window of *n* days the correlation of two unrelated series has a standard error of
about 1/√n, so a 90-day window has a standard error near 0.1, and swings of ±0.2 (two standard errors) occur by chance alone.
"""
)

code(
    """
roll_corr = {}
rows = []
for g in GROUPS:
    s = daily[g].set_index("date")
    for w in CORR_WINDOWS:
        # A window that holds only winter (or only non-winter) days makes winter_indicator
        # constant; its correlation is undefined there and is left as NaN.
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rc = s[PREDICTORS].rolling(w, min_periods=w).corr(s[TARGET])
            spread = s[PREDICTORS].rolling(w, min_periods=w).std()
        rc = rc.where(spread > 1e-8).replace([np.inf, -np.inf], np.nan)
        roll_corr[(g, w)] = rc
        for p in PREDICTORS:
            path = rc[p].dropna()
            rows.append({
                "group": g, "window": w, "predictor": p, "parent": p in PARENTS,
                "full_corr": s[p].corr(s[TARGET]),
                "mean": path.mean(), "min": path.min(), "max": path.max(), "sd": path.std(),
                "share_abs_gt_2se": float((path.abs() > 2 / np.sqrt(w)).mean()),
            })
corr_summary = pd.DataFrame(rows)
print(corr_summary.query("window == 365").sort_values(["group", "full_corr"], key=lambda c: c.abs() if c.name == "full_corr" else c, ascending=[True, False])
      .round(3).to_string(index=False))
"""
)

code(
    """
sd_by_window = corr_summary.groupby(["group", "window"])["sd"].mean().unstack("window")
print("Mean standard deviation of the rolling correlation path, by window:")
print(sd_by_window.round(3))
print()
print("Chance-only reference for a correlation near zero, 1/sqrt(n):", {w: round(float(1 / np.sqrt(w)), 3) for w in CORR_WINDOWS})
"""
)

code(
    """
fig = make_subplots(rows=2, cols=2, shared_xaxes=True,
                    subplot_titles=[f"{g} — {p}" for g in GROUPS for p in HIGHLIGHT])
colors = {90: "#9ad0b4", 180: "#3aa676", 365: "#0b5d3b"}
for i, g in enumerate(GROUPS, start=1):
    for j, p in enumerate(HIGHLIGHT, start=1):
        for w in CORR_WINDOWS:
            path = roll_corr[(g, w)][p].dropna()
            fig.add_trace(go.Scatter(x=path.index, y=path.values, name=f"{w}d",
                                     line=dict(color=colors[w], width=1.4),
                                     showlegend=(i == 1 and j == 1)), row=i, col=j)
fig.update_layout(height=560, title="Trailing rolling correlation with the target (90 / 180 / 365 days)")
save_plotly(fig, "e2e-02-rolling-correlation")
fig
"""
)

code(
    """
for g in GROUPS:
    t = corr_summary.query("group == @g and window == 365").set_index("predictor")
    strong = t.loc[t["share_abs_gt_2se"] >= 0.9].index.tolist()
    print(f"{g}: predictors whose 365-day correlation is beyond 2 standard errors in >=90% of windows: {strong}")
    for p in HIGHLIGHT:
        r = t.loc[p]
        print(f"   {p}: full-sample r = {r['full_corr']:.3f}, 365-day path {r['min']:.3f} .. {r['max']:.3f}")
expected_ratio = float(np.sqrt(365 / 90))
for g in GROUPS:
    ratio = float(sd_by_window.loc[g, 90] / sd_by_window.loc[g, 365])
    excess = ratio / expected_ratio - 1
    print(f"{g}: 90-day paths wobble {ratio:.2f}x as much as 365-day paths; pure sampling noise predicts "
          f"{expected_ratio:.2f}x, so the short window moves {excess:+.0%} relative to that benchmark.")
"""
)

md(
    """
**What this tells us.** The printed list names the predictors whose correlation with the
target is clearly non-zero in nearly every trailing year. Compare it with `PARENTS`: a
parent can be missing because its effect is small relative to the noise (for example
`refinery_utilization` moves within a narrow 0.70–0.95 band), not because it switches
off. The wobble ratio compares how much the 90-day and 365-day lines move. Pure sampling
noise predicts a ratio of √(365/90) ≈ 2.0. A ratio somewhat above that is expected here
for a mechanical reason: a 90-day window covers only part of the seasonal cycle, so the
seasonal predictors (and `winter_indicator` in particular) have much less spread inside a
short window and their correlations swing harder. That is a property of short windows on
seasonal data, not evidence that the underlying relationship changes; Steps 3 and 9 test
that directly.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 3 — Rolling OLS coefficients for all nine parents

**What.** A trailing 365-day regression of the target on the nine parents, re-estimated
every day (`statsmodels` `RollingOLS`), with 95% confidence bands. **Why.** Correlation
mixes the direct effect of a predictor with everything correlated with it. The partial
coefficient isolates one predictor's effect holding the other parents fixed, which is
what a linear forecasting model actually uses.

A 365-day window is the shortest that always contains both winter and non-winter days;
shorter windows can make `winter_indicator` constant and leave it unidentified.
"""
)

code(
    """
full_fit, roll_fit, roll_ci = {}, {}, {}
for g in GROUPS:
    d = daily[g].set_index("date")
    X = sm.add_constant(d[PARENTS])
    y = d[TARGET]
    full_fit[g] = sm.OLS(y, X).fit()
    rf = RollingOLS(y, X, window=OLS_WINDOW).fit()
    roll_fit[g] = rf.params.dropna()
    roll_ci[g] = rf.conf_int(alpha=0.05).dropna()
    print(f"{g}: {len(roll_fit[g])} rolling windows of {OLS_WINDOW} days, full-sample R^2 = {full_fit[g].rsquared:.3f}")
print()
print(pd.DataFrame({g: full_fit[g].params for g in GROUPS}).round(3))
"""
)

md(
    """
### Stability measures per coefficient

For each parent and plant:

- `ci_contains_full` — share of windows whose 95% interval contains the full-sample coefficient;
- `cv` — standard deviation of the rolling path divided by the absolute mean (precision);
- `sign_share` — share of windows whose sign matches the full-sample sign;
- `year_test_p` — p-value of an F-test that the coefficient is the same in 2020, 2021, 2022
  and 2023 (the other parents held at one common coefficient). Calendar years do not
  overlap, so this test does not suffer from the overlap between neighbouring rolling windows.
"""
)

code(
    """
def year_equality_p(d, var):
    \"\"\"F-test that `var`'s coefficient is equal across calendar years.\"\"\"
    X = sm.add_constant(d[PARENTS]).copy()
    years = d["date"].dt.year
    extra = []
    for yr in sorted(years.unique())[1:]:
        col = f"{var}_x_{yr}"
        X[col] = d[var] * (years == yr).astype(float)
        extra.append(col)
    fit = sm.OLS(d[TARGET], X).fit()
    r = np.zeros((len(extra), X.shape[1]))
    for i, col in enumerate(extra):
        r[i, list(X.columns).index(col)] = 1.0
    return float(fit.f_test(r).pvalue)


stab_rows = []
for g in GROUPS:
    full = full_fit[g].params
    pr, ci = roll_fit[g], roll_ci[g]
    for p in PARENTS:
        path = pr[p]
        lo, hi = ci[(p, "lower")], ci[(p, "upper")]
        stab_rows.append({
            "group": g, "parent": p, "full_coef": full[p],
            "full_se": full_fit[g].bse[p],
            "roll_mean": path.mean(), "roll_min": path.min(), "roll_max": path.max(),
            "cv": path.std() / abs(path.mean()),
            "ci_contains_full": float(((lo <= full[p]) & (full[p] <= hi)).mean()),
            "sign_share": float((np.sign(path) == np.sign(full[p])).mean()),
            "year_test_p": year_equality_p(daily[g], p),
        })
stability = pd.DataFrame(stab_rows)
stability["stable"] = (stability["ci_contains_full"] >= 0.90) & (stability["year_test_p"] >= 0.05)
print(stability.round(3).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=2, cols=2, shared_xaxes=True,
                    subplot_titles=[f"{g} — {p}" for g in GROUPS for p in HIGHLIGHT])
for i, g in enumerate(GROUPS, start=1):
    for j, p in enumerate(HIGHLIGHT, start=1):
        pr, ci = roll_fit[g][p], roll_ci[g]
        fig.add_trace(go.Scatter(x=ci.index, y=ci[(p, "upper")], line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), row=i, col=j)
        fig.add_trace(go.Scatter(x=ci.index, y=ci[(p, "lower")], fill="tonexty",
                                 fillcolor="rgba(58,166,118,0.25)", line=dict(width=0),
                                 name="95% band", showlegend=(i == 1 and j == 1)), row=i, col=j)
        fig.add_trace(go.Scatter(x=pr.index, y=pr.values, line=dict(color="#0b5d3b"),
                                 name="rolling coef", showlegend=(i == 1 and j == 1)), row=i, col=j)
        fig.add_hline(y=full_fit[g].params[p], line_dash="dash", line_color="#d9822b", row=i, col=j)
fig.update_layout(height=600, title="Trailing 365-day OLS coefficient with 95% band (dashed = full-sample)")
save_plotly(fig, "e2e-02-rolling-ols-highlight")
fig
"""
)

code(
    """
fig = make_subplots(rows=3, cols=3, shared_xaxes=True, subplot_titles=PARENTS)
palette = {"GOE_NW": "#0b5d3b", "GOE_MED": "#d9822b"}
for k, p in enumerate(PARENTS):
    r, c = divmod(k, 3)
    for g in GROUPS:
        pr = roll_fit[g][p]
        fig.add_trace(go.Scatter(x=pr.index, y=pr.values, name=g, line=dict(color=palette[g], width=1.2),
                                 showlegend=(k == 0)), row=r + 1, col=c + 1)
fig.update_layout(height=760, title="Trailing 365-day OLS coefficients, all nine parents, both plants")
save_plotly(fig, "e2e-02-rolling-ols-all-parents")
fig
"""
)

md(
    """
### Robustness: a shorter 180-day window for the two highlighted drivers

A shorter window reacts faster to a genuine change but is noisier. If the 180-day path
stays inside its own bands just as often, the 365-day verdict is not an artefact of
heavy smoothing.
"""
)

code(
    """
alt_rows = []
for g in GROUPS:
    d = daily[g].set_index("date")
    X = sm.add_constant(d[PARENTS])
    rf = RollingOLS(d[TARGET], X, window=OLS_WINDOW_ALT).fit()
    ci = rf.conf_int(alpha=0.05).dropna()
    pr = rf.params.dropna()
    for p in HIGHLIGHT:
        full = full_fit[g].params[p]
        alt_rows.append({
            "group": g, "parent": p, "window": OLS_WINDOW_ALT,
            "ci_contains_full": float(((ci[(p, "lower")] <= full) & (full <= ci[(p, "upper")])).mean()),
            "cv": pr[p].std() / abs(pr[p].mean()),
            "sign_share": float((np.sign(pr[p]) == np.sign(full)).mean()),
        })
alt_stability = pd.DataFrame(alt_rows)
print(alt_stability.round(3).to_string(index=False))
"""
)

code(
    """
hl = stability[stability["parent"].isin(HIGHLIGHT)].set_index(["group", "parent"])
for (g, p), r in hl.iterrows():
    alt = alt_stability.query("group == @g and parent == @p").iloc[0]
    verdict = "stable" if r["stable"] else "NOT stable"
    print(f"{g} {p}: full coef {r['full_coef']:.3f} (se {r['full_se']:.3f}); 365d CI contains full in "
          f"{r['ci_contains_full']:.1%} of windows (180d: {alt['ci_contains_full']:.1%}); CV {r['cv']:.3f}; "
          f"same-sign {r['sign_share']:.1%}; year-equality p = {r['year_test_p']:.3f} -> {verdict}")
n_stable = int(stability["stable"].sum())
print(f"\\nAcross all parents and both plants: {n_stable} of {len(stability)} coefficients meet the stability rule.")
"""
)

md(
    """
**What this tells us.** The printed lines apply the stability rule stated at the top to the
two highlighted drivers. Read the CV together with the interval share: `diesel_crack` is a
large effect measured precisely, so its CV is small. `refinery_utilization` varies within
a narrow band, so each yearly estimate is noisy and its CV is large, even when most
intervals still contain the full-sample value. A large CV with high interval coverage and
a non-rejecting year test means "imprecise but unchanged", not "unstable". Neighbouring
rolling windows share 364 of 365 days, so the coverage shares are strongly autocorrelated
and are a description, not a test; the calendar-year F-test is the formal check.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 4 — Lead/lag cross-correlation (−12 to +12 months)

**What.** On monthly means, the correlation between the target in month *t* and each
predictor in month *t + k*, for k from −12 to +12. Negative *k* means the predictor
**leads** the target (its past lines up with today's target); positive *k* means it lags.
**Why.** A predictor that leads the target is directly usable for forecasting; one that
only moves at lag 0 has to be forecast itself.

With 48 months, the chance-only 95% band at lag *k* is about ±1.96/√(48 − |k|), roughly
±0.28 at lag 0 and ±0.33 at ±12.
"""
)

LAGS = "list(range(-12, 13))"
code(
    f"""
LAGS = {LAGS}


def cross_corr(m, var, k):
    y = m[TARGET]
    x = m[var].shift(-k)  # x at t+k aligned with y at t
    ok = y.notna() & x.notna()
    return y[ok].corr(x[ok]), int(ok.sum())


ccf = {{}}
for g in GROUPS:
    m = month[g].sort_values("date").reset_index(drop=True)
    ccf[g] = pd.DataFrame({{k: {{p: cross_corr(m, p, k)[0] for p in PREDICTORS}} for k in LAGS}})
    ccf[g].columns.name = "lag_months"
print(ccf["GOE_NW"].loc[PARENTS, [-12, -6, -3, -1, 0, 1, 3, 6, 12]].round(2))
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS, horizontal_spacing=0.12)
for c, g in enumerate(GROUPS, start=1):
    fig.add_trace(go.Heatmap(z=ccf[g].values, x=LAGS, y=PREDICTORS, zmin=-1, zmax=1,
                             colorscale="RdBu", reversescale=True, showscale=(c == 2)), row=1, col=c)
fig.update_layout(height=620, title="Cross-correlation of monthly target(t) with predictor(t+k)")
fig.update_xaxes(title_text="k (months; negative = predictor leads)")
save_plotly(fig, "e2e-02-lead-lag-heatmap")
fig
"""
)

code(
    """
lag_rows = []
for g in GROUPS:
    for p in PREDICTORS:
        row = ccf[g].loc[p]
        k_best = int(row.abs().idxmax())
        band = 1.96 / np.sqrt(48 - abs(k_best))
        lag_rows.append({"group": g, "predictor": p, "parent": p in PARENTS,
                         "corr_lag0": row[0], "best_lag": k_best, "corr_best": row[k_best],
                         "beyond_band": abs(row[k_best]) > band,
                         "corr_lag_minus12": row[-12], "corr_lag_plus12": row[12]})
lag_table = pd.DataFrame(lag_rows)
cell_hits = {}
for g in GROUPS:
    bands = pd.Series({k: 1.96 / np.sqrt(48 - abs(k)) for k in LAGS})
    hits = ccf[g].abs().gt(bands, axis=1)
    cell_hits[g] = int(hits.values.sum())
    lag_table.loc[lag_table["group"] == g, "n_lags_beyond_band"] = lag_table.loc[
        lag_table["group"] == g, "predictor"].map(hits.sum(axis=1)).values
n_cells = len(PREDICTORS) * len(LAGS)
print(lag_table.query("beyond_band").round(3).to_string(index=False))
print()
for g in GROUPS:
    print(f"{g}: {cell_hits[g]} of {n_cells} (predictor, lag) cells lie beyond the chance band; "
          f"about {0.05 * n_cells:.0f} would by chance if every series were independent noise.")
"""
)

code(
    """
for g in GROUPS:
    t = lag_table.query("group == @g and beyond_band")
    lead = t.query("best_lag < 0")["predictor"].tolist()
    zero = t.query("best_lag == 0")["predictor"].tolist()
    lag = t.query("best_lag > 0")["predictor"].tolist()
    print(f"{g}: peak at lag 0 -> {zero}; peak at a lead -> {lead}; peak at a lag -> {lag}")
seas = lag_table[lag_table["predictor"].isin(["seasonal_factor", "winter_indicator", "temperature"])]
print(seas[["group", "predictor", "corr_lag0", "corr_lag_minus12", "corr_lag_plus12"]].round(3).to_string(index=False))
"""
)

md(
    """
**What this tells us.** On monthly means, daily noise in the non-seasonal drivers averages
out, so their monthly variation is small and their monthly correlation with the target is
weaker than the daily correlation in Step 2. The seasonal series (`seasonal_factor`,
`winter_indicator`, and the seasonal distractor `temperature`) dominate the monthly
picture: their correlation follows the calendar cycle, positive near 0 and ±12 months and
negative half a cycle away. A peak for `winter_indicator` at a lead of several months is
that same cycle, not a usable lead: a seasonal value months back carries the same
information as the calendar month.

The chance band is too narrow for this table. The monthly target is strongly
autocorrelated (Step 7), and the correlation of two autocorrelated series varies much more
than ±1.96/√n, so isolated hits for distractors at odd lags are expected, and the count of
cells beyond the band can exceed the 5% benchmark without any real lead/lag structure.
Step 3's partial coefficients on daily data are the better guide to direct effects.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 5 — How pairs of parents work together over time

**What.** For the three parents with the largest full-sample correlation with the target,
two views per pair (x1, x2):

1. the **rolling partial correlation** of the target with x1 after removing x2 (and with
   x2 after removing x1), over a trailing 365-day window;
2. the **rolling coefficient of the product term** `I(x1*x2)` in
   `target ~ x1 + x2 + I(x1*x2)`, with its 95% band.

**Why.** If the effect of one driver depends on the level of another, the product term is
non-zero; if that dependence comes and goes, its coefficient wanders. The generator is
additive, so we expect the product term to sit near zero and its band to cover zero in
most windows.
"""
)

code(
    """
def top_parents(g, n=3):
    d = daily[g]
    c = d[PARENTS].corrwith(d[TARGET]).abs().sort_values(ascending=False)
    return c.index[:n].tolist()


top = {g: top_parents(g) for g in GROUPS}
pairs = {g: [(a, b) for i, a in enumerate(top[g]) for b in top[g][i + 1:]] for g in GROUPS}
print("top parents by |corr|:", top)
print("pairs:", pairs)
"""
)

code(
    """
def rolling_partial_corr(s, y, x, z, w):
    \"\"\"Trailing partial correlation of y and x given z, from rolling pairwise correlations.\"\"\"
    r_yx = s[y].rolling(w).corr(s[x])
    r_yz = s[y].rolling(w).corr(s[z])
    r_xz = s[x].rolling(w).corr(s[z])
    return (r_yx - r_yz * r_xz) / np.sqrt((1 - r_yz ** 2) * (1 - r_xz ** 2))


pcorr, inter, inter_rows = {}, {}, []
for g in GROUPS:
    s = daily[g].set_index("date")
    for a, b in pairs[g]:
        pcorr[(g, a, b)] = rolling_partial_corr(s, TARGET, a, b, OLS_WINDOW).dropna()
        pcorr[(g, b, a)] = rolling_partial_corr(s, TARGET, b, a, OLS_WINDOW).dropna()
        X = pd.DataFrame({a: s[a], b: s[b], f"I({a}*{b})": s[a] * s[b]})
        X = sm.add_constant(X)
        rf = RollingOLS(s[TARGET], X, window=OLS_WINDOW).fit()
        name = f"I({a}*{b})"
        path, ci = rf.params[name].dropna(), rf.conf_int(alpha=0.05).dropna()
        inter[(g, a, b)] = (path, ci[(name, "lower")], ci[(name, "upper")])
        full = sm.OLS(s[TARGET], X).fit()
        inter_rows.append({
            "group": g, "pair": f"{a} x {b}",
            "pcorr_a_given_b_mean": pcorr[(g, a, b)].mean(), "pcorr_a_given_b_sd": pcorr[(g, a, b)].std(),
            "pcorr_b_given_a_mean": pcorr[(g, b, a)].mean(), "pcorr_b_given_a_sd": pcorr[(g, b, a)].std(),
            "interaction_full_coef": full.params[name], "interaction_full_p": full.pvalues[name],
            "share_windows_ci_excludes_0": float(((ci[(name, "lower")] > 0) | (ci[(name, "upper")] < 0)).mean()),
        })
interaction_table = pd.DataFrame(inter_rows)
print(interaction_table.round(4).to_string(index=False))
"""
)

code(
    """
g0 = GROUPS[0]
fig = make_subplots(rows=2, cols=len(pairs[g0]), shared_xaxes=True,
                    subplot_titles=[f"partial r: {a} | {b}" for a, b in pairs[g0]]
                    + [f"I({a}*{b}) coef" for a, b in pairs[g0]])
for c, (a, b) in enumerate(pairs[g0], start=1):
    for g in GROUPS:
        key = (g, a, b)
        if key not in pcorr:
            continue
        fig.add_trace(go.Scatter(x=pcorr[key].index, y=pcorr[key].values, name=g,
                                 line=dict(color=palette[g], width=1.2), showlegend=(c == 1)), row=1, col=c)
        path, lo, hi = inter[key]
        fig.add_trace(go.Scatter(x=path.index, y=path.values, line=dict(color=palette[g], width=1.2),
                                 showlegend=False), row=2, col=c)
        fig.add_trace(go.Scatter(x=lo.index, y=lo.values, line=dict(color=palette[g], width=0.5, dash="dot"),
                                 showlegend=False), row=2, col=c)
        fig.add_trace(go.Scatter(x=hi.index, y=hi.values, line=dict(color=palette[g], width=0.5, dash="dot"),
                                 showlegend=False), row=2, col=c)
    fig.add_hline(y=0, line_color="#888", row=2, col=c)
fig.update_layout(height=620, title=f"Pairs of top parents ({g0} pairs; both plants where the pair is shared)")
save_plotly(fig, "e2e-02-pair-interactions")
fig
"""
)

code(
    """
for _, r in interaction_table.iterrows():
    print(f"{r['group']} {r['pair']}: product-term coefficient {r['interaction_full_coef']:+.4f} "
          f"(full-sample p = {r['interaction_full_p']:.3f}); 95% band excludes zero in "
          f"{r['share_windows_ci_excludes_0']:.1%} of 365-day windows")
n_sig = int((interaction_table["interaction_full_p"] < 0.05).sum())
print(f"\\n{n_sig} of {len(interaction_table)} product terms have a full-sample p < 0.05; "
      f"the largest share of windows excluding zero is {interaction_table['share_windows_ci_excludes_0'].max():.1%}.")
"""
)

md(
    """
**What this tells us.** The partial correlations show each driver's unique contribution
once its partner is accounted for; flat paths with a small standard deviation mean the
pair's division of labour does not drift. For the product term, read the full-sample
p-value together with the share of windows whose band excludes zero. Neighbouring windows
share almost all their days, so one chance excursion lasts for weeks of windows and the
share can exceed 5% without any real interaction. The full-sample p-value is the formal
test; when it is well above 0.05 there is no interaction to model, and a product-term
coefficient that wanders around zero over time is noise rather than a changing interaction.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 6 — STL decomposition of the monthly target

**What.** Split the monthly target into trend, a 12-month seasonal pattern and a remainder
(`STL`, robust fitting). **Why.** It shows how much of the target's month-to-month movement
is seasonal, which decides whether seasonal features must be in every model.
"""
)

code(
    """
stl_res, stl_rows = {}, []
for g in GROUPS:
    y = month[g].set_index("date")[TARGET].asfreq("MS")
    res = STL(y, period=12, robust=True).fit()
    stl_res[g] = res
    var_r = np.var(res.resid)
    stl_rows.append({
        "group": g,
        "seasonal_strength": max(0.0, 1 - var_r / np.var(res.seasonal + res.resid)),
        "trend_strength": max(0.0, 1 - var_r / np.var(res.trend + res.resid)),
        "seasonal_amplitude": res.seasonal.max() - res.seasonal.min(),
        "trend_range": res.trend.max() - res.trend.min(),
    })
stl_table = pd.DataFrame(stl_rows)
print(stl_table.round(3).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=4, cols=2, shared_xaxes=True, subplot_titles=[f"{g} — {c}" for c in
                    ["observed", "trend", "seasonal", "remainder"] for g in GROUPS])
for c, g in enumerate(GROUPS, start=1):
    res = stl_res[g]
    for r, (name, series) in enumerate([("observed", res.observed), ("trend", res.trend),
                                         ("seasonal", res.seasonal), ("remainder", res.resid)], start=1):
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=f"{g} {name}",
                                 line=dict(color=palette[g]), showlegend=False), row=r, col=c)
fig.update_layout(height=760, title="STL decomposition of the monthly target (period 12)")
save_plotly(fig, "e2e-02-stl")
fig
"""
)

md(
    """
**What this tells us.** Seasonal and trend strength run from 0 (absent) to 1 (dominant).
A seasonal strength close to 1 means the calendar explains most of the monthly variation,
so a model without seasonal terms would leave a large, predictable error. A small trend
range relative to the seasonal amplitude means there is no drift to model on top of the
seasonal cycle.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 7 — Autocorrelation of the target (ACF / PACF)

**What.** The autocorrelation and partial autocorrelation of the target, daily (lags 1–40)
and monthly (lags 1–18). **Why.** Persistence tells us whether lagged targets would add
information and how far back it reaches. The generator's daily noise is independent from
day to day, so any daily autocorrelation should come from the slowly moving seasonal terms.
"""
)

code(
    """
acf_rows = []
acf_store = {}
for g in GROUPS:
    for freq, series, nl in [("daily", daily[g][TARGET], 40), ("monthly", month[g][TARGET], 18)]:
        a, a_ci = acf(series, nlags=nl, alpha=0.05)
        pa, pa_ci = pacf(series, nlags=nl, alpha=0.05)
        acf_store[(g, freq)] = (a, pa, 1.96 / np.sqrt(len(series)))
        band = 1.96 / np.sqrt(len(series))
        sig_acf = [k for k in range(1, nl + 1) if abs(a[k]) > band]
        sig_pacf = [k for k in range(1, nl + 1) if abs(pa[k]) > band]
        acf_rows.append({"group": g, "freq": freq, "n": len(series), "acf_lag1": a[1], "pacf_lag1": pa[1],
                         "acf_lag12_or_7": a[12] if freq == "monthly" else a[7],
                         "n_sig_acf": len(sig_acf), "n_sig_pacf": len(sig_pacf),
                         "sig_pacf_lags": sig_pacf[:10]})
acf_table = pd.DataFrame(acf_rows)
print(acf_table.round(3).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=2, cols=4, subplot_titles=[f"{g} {f} {k}" for g in GROUPS for f in ["daily", "monthly"]
                                                    for k in ["ACF", "PACF"]])
for r, g in enumerate(GROUPS, start=1):
    col = 1
    for f in ["daily", "monthly"]:
        a, pa, band = acf_store[(g, f)]
        for vals in (a, pa):
            lags = np.arange(1, len(vals))
            fig.add_trace(go.Bar(x=lags, y=vals[1:], marker_color=palette[g], showlegend=False), row=r, col=col)
            fig.add_hline(y=band, line_dash="dot", line_color="#888", row=r, col=col)
            fig.add_hline(y=-band, line_dash="dot", line_color="#888", row=r, col=col)
            col += 1
fig.update_layout(height=560, title="ACF and PACF of the target (dotted = approx. 95% band)")
save_plotly(fig, "e2e-02-acf-pacf")
fig
"""
)

md(
    """
**What this tells us.** A daily lag-1 autocorrelation well above the band, decaying slowly,
is the signature of the smooth seasonal component rather than of persistent shocks: once
the seasonal terms are in the model, the remaining daily error should be close to
independent. On monthly data the ACF at lag 12 measures the seasonal echo directly.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 8 — Stationarity: ADF and KPSS for every variable

**What.** Two complementary tests per variable and plant on daily data. ADF's null
hypothesis is a unit root (non-stationary); KPSS's null is stationarity. **Why.** A
regression of one trending series on another can show a spurious relationship; if every
series is stationary, the rolling coefficients above are not distorted by shared trends.

One series needs care: `seasonal_factor` is an exact sine wave with no noise, so each value
is an exact linear function of the two before it. The ADF regression on its own lags is
then rank-deficient and its p-value means nothing; the table marks it as deterministic
rather than reporting a verdict.

Reading the pair: ADF rejects and KPSS does not → stationary; ADF does not reject and KPSS
rejects → unit root; both reject → stationary around a changing mean, typically seasonality.
KPSS p-values are reported by statsmodels only between 0.01 and 0.10; values outside are
clipped to the boundary.
"""
)

code(
    """
from statsmodels.tools.sm_exceptions import SingularMatrixWarning


def stationarity(series):
    s = pd.Series(series).dropna()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SingularMatrixWarning)
        adf_p = adfuller(s, autolag="AIC")[1]
    singular = any(issubclass(w.category, SingularMatrixWarning) for w in caught)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_p = kpss(s, regression="c", nlags="auto")[1]
    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "stationary"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "unit root"
    elif adf_p < 0.05 and kpss_p < 0.05:
        verdict = "stationary with shifting mean (both reject)"
    else:
        verdict = "inconclusive"
    if singular:
        verdict = "deterministic (ADF regression rank-deficient; test not meaningful)"
    return adf_p, kpss_p, verdict


st_rows = []
for g in GROUPS:
    for v in [TARGET] + PREDICTORS:
        adf_p, kpss_p, verdict = stationarity(daily[g][v])
        st_rows.append({"group": g, "variable": v, "adf_p": adf_p, "kpss_p": kpss_p, "verdict": verdict})
stationarity_table = pd.DataFrame(st_rows)
print(stationarity_table.pivot(index="variable", columns="group", values="verdict").to_string())
"""
)

code(
    """
print(stationarity_table.round(4).to_string(index=False))
print()
print(stationarity_table.groupby(["group", "verdict"]).size().unstack(fill_value=0))
odd = stationarity_table.query("verdict != 'stationary'")
print()
print("Variables not classed as stationary:", [(r.group, r.variable, r.verdict) for r in odd.itertuples()] or "none")
tgt = stationarity_table[stationarity_table["variable"] == TARGET].set_index("group")["adf_p"]
print("Target ADF p-value by plant:", {g: round(float(p), 4) for g, p in tgt.items()})
weak = stationarity_table[(stationarity_table["variable"] != TARGET) & (stationarity_table["adf_p"] >= 0.05)
                          & ~stationarity_table["verdict"].str.startswith("deterministic")]
print("Predictors whose ADF test does not reject a unit root:",
      [(r.group, r.variable, round(float(r.adf_p), 3)) for r in weak.itertuples()] or "none")
"""
)

md(
    """
**What this tells us.** The verdict table shows which series are safe to regress in levels.
Series built from independent daily draws reject the unit root decisively. Series with a
strong annual cycle are the ones most likely to land outside the "stationary" cell: a slow
sine wave plus noise looks persistent to a unit-root test over four cycles, so ADF can fail
to reject even though nothing is trending. That is a property of seasonality, not a
stochastic trend, and it is handled by including the seasonal terms as regressors rather
than by differencing. A single "both reject" verdict for an independent-noise series is
consistent with chance: 42 pairs of tests are run here. The last two lines above give the
numbers to watch: the target's ADF p-value per plant, and the predictors whose ADF test
does not reject at all (the seasonal look-alike `temperature`, the case described above).
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 9 — Structural breaks: CUSUM of recursive residuals and a rolling Chow test

**What.** Two checks on the nine-parent regression, per plant, on daily data.

1. **CUSUM** (Brown, Durbin and Evans): fit the regression recursively, adding one day at a
   time, and accumulate the standardised one-step-ahead errors. If the coefficients never
   change, the cumulative sum wanders like a random walk inside a 95% band; a break pushes
   it out. The first 120 days are used to initialise the fit (enough to include both winter
   and non-winter days). Each recursive residual uses only data up to the day before.
2. **Rolling Chow test**: for each month start from 2020-07 to 2023-06, an F-test that all
   ten coefficients are the same before and after that date. With about 36 candidate dates,
   the smallest p-value is compared with a Bonferroni threshold (0.05 / number of dates) so
   that scanning many dates does not manufacture a break.
"""
)

code(
    """
CUSUM_SKIP = 120
A_95 = 0.948  # Brown-Durbin-Evans 5% boundary constant
cusum_store, break_rows = {}, []
for g in GROUPS:
    d = daily[g]
    X = sm.add_constant(d[PARENTS])
    ols = sm.OLS(d[TARGET], X).fit()
    rr = smd.recursive_olsresiduals(ols, skip=CUSUM_SKIP, alpha=0.95)
    w = rr[3][CUSUM_SKIP:]
    n = len(w)
    cusum = np.cumsum(w)
    bound = A_95 * np.sqrt(n) + 2 * A_95 * np.arange(n) / np.sqrt(n)
    dates = d["date"].iloc[CUSUM_SKIP:].reset_index(drop=True)
    cusum_store[g] = (dates, cusum, bound)
    crossed = np.abs(cusum) > bound
    stat, pval, _ = smd.breaks_cusumolsresid(ols.resid, ddof=int(ols.df_model + 1))
    break_rows.append({"group": g, "n_recursive": n, "max_abs_cusum_over_bound": float(np.max(np.abs(cusum) / bound)),
                       "cusum_crosses_band": bool(crossed.any()),
                       "first_crossing": dates[crossed.argmax()].date() if crossed.any() else None,
                       "ols_cusum_stat": stat, "ols_cusum_p": pval})
cusum_table = pd.DataFrame(break_rows)
print(cusum_table.round(4).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=GROUPS)
for c, g in enumerate(GROUPS, start=1):
    dates, cusum, bound = cusum_store[g]
    fig.add_trace(go.Scatter(x=dates, y=cusum, name="CUSUM", line=dict(color=palette[g]), showlegend=False), row=1, col=c)
    fig.add_trace(go.Scatter(x=dates, y=bound, line=dict(color="#888", dash="dash"), showlegend=False), row=1, col=c)
    fig.add_trace(go.Scatter(x=dates, y=-bound, line=dict(color="#888", dash="dash"), showlegend=False), row=1, col=c)
fig.update_layout(height=420, title="CUSUM of recursive residuals with 95% boundaries")
save_plotly(fig, "e2e-02-cusum")
fig
"""
)

code(
    """
def chow_p(d, split_date):
    X = sm.add_constant(d[PARENTS]).to_numpy()
    y = d[TARGET].to_numpy()
    pre = (d["date"] < split_date).to_numpy()
    k = X.shape[1]
    rss = lambda Xa, ya: float(np.sum((ya - Xa @ np.linalg.lstsq(Xa, ya, rcond=None)[0]) ** 2))
    rss_p = rss(X, y)
    rss_1, rss_2 = rss(X[pre], y[pre]), rss(X[~pre], y[~pre])
    dof = len(y) - 2 * k
    f = ((rss_p - rss_1 - rss_2) / k) / ((rss_1 + rss_2) / dof)
    return f, float(stats.f.sf(f, k, dof))


candidates = pd.date_range("2020-07-01", "2023-06-01", freq="MS")
chow_rows = []
for g in GROUPS:
    for c in candidates:
        f, p = chow_p(daily[g], c)
        chow_rows.append({"group": g, "split": c, "F": f, "p": p})
chow = pd.DataFrame(chow_rows)
bonf = 0.05 / len(candidates)
chow_summary = chow.loc[chow.groupby("group")["p"].idxmin()].assign(
    n_candidates=len(candidates), bonferroni_threshold=bonf,
    n_nominal_p_lt_05=chow.groupby("group")["p"].apply(lambda s: int((s < 0.05).sum())).values,
)
chow_summary["break_detected"] = chow_summary["p"] < bonf
print(chow_summary.round(5).to_string(index=False))
"""
)

code(
    """
fig = go.Figure()
for g in GROUPS:
    t = chow.query("group == @g")
    fig.add_trace(go.Scatter(x=t["split"], y=t["p"], mode="lines+markers", name=g, line=dict(color=palette[g])))
fig.add_hline(y=0.05, line_dash="dot", line_color="#888")
fig.add_hline(y=bonf, line_dash="dash", line_color="#c0392b")
fig.update_yaxes(type="log", title="Chow p-value (log)")
fig.update_layout(height=420, title="Rolling Chow test across candidate break months (dashed = Bonferroni 5%)")
save_plotly(fig, "e2e-02-rolling-chow")
fig
"""
)

code(
    """
for g in GROUPS:
    cr = cusum_table.query("group == @g").iloc[0]
    ch = chow_summary.query("group == @g").iloc[0]
    print(f"{g}: CUSUM max |cusum|/bound = {cr['max_abs_cusum_over_bound']:.3f} "
          f"({'crosses' if cr['cusum_crosses_band'] else 'stays inside'} the 95% band); "
          f"OLS-CUSUM p = {cr['ols_cusum_p']:.3f}; smallest Chow p = {ch['p']:.4f} at {ch['split'].date()} "
          f"vs Bonferroni {bonf:.5f} -> {'break' if ch['break_detected'] else 'no break'}; "
          f"{ch['n_nominal_p_lt_05']} of {len(candidates)} dates nominally < 0.05")
"""
)

md(
    """
**What this tells us.** CUSUM is sensitive to a gradual shift in the mean error, the Chow
scan to a discrete jump at one date; using both covers the two common shapes of a break.
A ratio of max |CUSUM| to its bound below 1 and a smallest Chow p-value above the
Bonferroni threshold mean the regression is the same throughout the sample. Because ~36
overlapping tests are run, a few candidate dates with nominal p < 0.05 would not by
themselves indicate a break; the table above shows how many there are.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 10 — Do the two plants behave alike?

**What.** Compare the rolling coefficients of `GOE_NW` and `GOE_MED`: the correlation of
their two rolling paths over the common dates, the average gap between them, and a
two-sample z-test on the full-sample coefficients (the plants are separate draws, so their
estimation errors are independent). **Why.** If the plants share a relationship, one pooled
model with plant-level intercepts may be enough; if they differ, per-plant models are
needed.
"""
)

code(
    """
grp_rows = []
for p in PARENTS:
    a, b = roll_fit["GOE_NW"][p], roll_fit["GOE_MED"][p]
    common = a.index.intersection(b.index)
    fa, fb = full_fit["GOE_NW"], full_fit["GOE_MED"]
    z = (fa.params[p] - fb.params[p]) / np.sqrt(fa.bse[p] ** 2 + fb.bse[p] ** 2)
    grp_rows.append({"parent": p, "coef_NW": fa.params[p], "coef_MED": fb.params[p],
                     "diff": fa.params[p] - fb.params[p], "z": z, "p_two_sided": 2 * stats.norm.sf(abs(z)),
                     "path_corr": a.loc[common].corr(b.loc[common]),
                     "mean_abs_gap": (a.loc[common] - b.loc[common]).abs().mean()})
group_cmp = pd.DataFrame(grp_rows)
group_cmp["p_holm"] = multipletests(group_cmp["p_two_sided"].values, method="holm")[1]
print(group_cmp.round(4).to_string(index=False))
"""
)

code(
    """
fig = make_subplots(rows=1, cols=2, subplot_titles=HIGHLIGHT)
for c, p in enumerate(HIGHLIGHT, start=1):
    for g in GROUPS:
        pr, ci = roll_fit[g][p], roll_ci[g]
        fig.add_trace(go.Scatter(x=pr.index, y=pr.values, name=g, line=dict(color=palette[g]),
                                 showlegend=(c == 1)), row=1, col=c)
        fig.add_trace(go.Scatter(x=ci.index, y=ci[(p, "lower")], line=dict(color=palette[g], width=0.5, dash="dot"),
                                 showlegend=False), row=1, col=c)
        fig.add_trace(go.Scatter(x=ci.index, y=ci[(p, "upper")], line=dict(color=palette[g], width=0.5, dash="dot"),
                                 showlegend=False), row=1, col=c)
fig.update_layout(height=440, title="GOE_NW vs GOE_MED: trailing 365-day coefficients with 95% bands")
save_plotly(fig, "e2e-02-group-comparison")
fig
"""
)

code(
    """
differ = group_cmp.query("p_holm < 0.05")["parent"].tolist()
print("Parents whose full-sample coefficient differs between plants (Holm-adjusted p < 0.05):", differ or "none")
for _, r in group_cmp[group_cmp["parent"].isin(HIGHLIGHT)].iterrows():
    print(f"{r['parent']}: NW {r['coef_NW']:.3f} vs MED {r['coef_MED']:.3f}, Holm p = {r['p_holm']:.3f}, "
          f"rolling-path correlation {r['path_corr']:.3f}")
"""
)

md(
    """
**What this tells us.** The two plants are generated from the same equation with
different random draws, so their rolling paths need not move together: each wobbles with
its own sampling noise, and a low path correlation is expected even when the true effects
are identical. The z-test on the full-sample coefficients is the right comparison of
levels. When no parent survives the Holm adjustment, the plants share one relationship
and differ only in noise.
"""
)

# ---------------------------------------------------------------------------
md(
    """
## Step 11 — Record what this notebook measured

The next cell writes the measured values to the shared e2e results file so later parts of
the series can read them. Values are copied from the tables above, not retyped.
"""
)

code(
    """
evidence = []
for (g, p), r in hl.iterrows():
    alt = alt_stability.query("group == @g and parent == @p").iloc[0]
    evidence.append({
        "prior": "P2", "group": g,
        "claim": f"{p} 365-day rolling coefficient: 95% CI contains full-sample coefficient (share of windows)",
        "value": round(float(r["ci_contains_full"]), 4), "grade": "B", "cell": "step-3 stability table",
    })
    evidence.append({
        "prior": "P2", "group": g,
        "claim": f"{p} calendar-year coefficient-equality F-test p-value",
        "value": round(float(r["year_test_p"]), 4), "grade": "B", "cell": "step-3 stability table",
    })
    evidence.append({
        "prior": "P2", "group": g,
        "claim": f"{p} coefficient of variation of 365-day rolling coefficient",
        "value": round(float(r["cv"]), 4), "grade": "B", "cell": "step-3 stability table",
    })
    evidence.append({
        "prior": "P2", "group": g,
        "claim": f"{p} 180-day rolling coefficient: 95% CI contains full-sample coefficient (share of windows)",
        "value": round(float(alt["ci_contains_full"]), 4), "grade": "B", "cell": "step-3 robustness 180d",
    })
    evidence.append({
        "prior": "P2", "group": g,
        "claim": f"{p} meets stability rule (coverage >= 0.90 and year-test p >= 0.05)",
        "value": bool(r["stable"]), "grade": "B", "cell": "step-3 stability table",
    })
for _, r in cusum_table.iterrows():
    evidence.append({"prior": "P2", "group": r["group"],
                     "claim": "CUSUM of recursive residuals (9-parent OLS): max |cusum| / 95% bound",
                     "value": round(float(r["max_abs_cusum_over_bound"]), 4), "grade": "B", "cell": "step-9 CUSUM"})
for _, r in chow_summary.iterrows():
    evidence.append({"prior": "P2", "group": r["group"],
                     "claim": f"smallest rolling-Chow p-value over {len(candidates)} months (Bonferroni threshold {bonf:.5f})",
                     "value": round(float(r["p"]), 6), "grade": "B", "cell": "step-9 rolling Chow"})
for _, r in group_cmp[group_cmp["parent"].isin(HIGHLIGHT)].iterrows():
    evidence.append({"prior": "P2", "group": "GOE_NW vs GOE_MED",
                     "claim": f"{r['parent']} full-sample coefficient difference between plants, Holm-adjusted p",
                     "value": round(float(r["p_holm"]), 4), "grade": "B", "cell": "step-10 group comparison"})
evidence.append({"prior": "P2", "group": "both",
                 "claim": "parent coefficients (9 parents x 2 plants) meeting the stability rule at 365 days",
                 "value": f"{n_stable} of {len(stability)}", "grade": "B", "cell": "step-3 stability table"})
for g in GROUPS:
    evidence.append({"prior": "P2", "group": g,
                     "claim": "lead/lag heatmap: (predictor, lag) cells beyond the naive 95% chance band, -12..12 months",
                     "value": f"{cell_hits[g]} of {n_cells}", "grade": "C", "cell": "step-4 lead/lag heatmap"})

payload = {
    "priors_tested": ["P2"],
    "evidence": evidence,
    "tables": {
        "stability": stability.round(4).to_dict(orient="records"),
        "interactions": interaction_table.round(4).to_dict(orient="records"),
        "stationarity": stationarity_table.round(4).to_dict(orient="records"),
        "cusum": cusum_table.astype({"first_crossing": str}).round(4).to_dict(orient="records"),
        "chow": chow_summary.astype({"split": str}).round(6).to_dict(orient="records"),
        "group_comparison": group_cmp.round(4).to_dict(orient="records"),
        "stl": stl_table.round(4).to_dict(orient="records"),
    },
    "information_set": "final",
}
path = record_belief("e2e", NOTEBOOK, payload)
print("written:", path)
print(pd.DataFrame(evidence)[["prior", "group", "claim", "value", "grade", "cell"]].to_string(index=False))
"""
)

# ---------------------------------------------------------------------------
md(
    """
## What the evidence showed

The summary below is computed from the tables above, so it stays true if the data are
regenerated.
"""
)

code(
    """
lines = []
for (g, p), r in hl.iterrows():
    lines.append(f"- {g}, {p}: coefficient {r['full_coef']:.3f}; the 365-day interval held the full-sample value in "
                 f"{r['ci_contains_full']:.0%} of windows, year-equality p = {r['year_test_p']:.3f}, CV {r['cv']:.2f} -> "
                 f"{'stable' if r['stable'] else 'not stable'} by the rule stated at the top.")
lines.append(f"- {n_stable} of {len(stability)} parent coefficients (both plants) meet the stability rule.")
for g in GROUPS:
    cr = cusum_table.query("group == @g").iloc[0]
    ch = chow_summary.query("group == @g").iloc[0]
    lines.append(f"- {g}: CUSUM {'crosses' if cr['cusum_crosses_band'] else 'stays inside'} its 95% band "
                 f"(max ratio {cr['max_abs_cusum_over_bound']:.2f}); the rolling Chow scan "
                 f"{'finds' if ch['break_detected'] else 'finds no'} break after the Bonferroni correction.")
n_inter_sig = int((interaction_table["interaction_full_p"] < 0.05).sum())
lines.append(f"- Product terms for the top parent pairs: {n_inter_sig} of {len(interaction_table)} have a full-sample p < 0.05.")
lines.append(f"- Plants: parents whose coefficient differs between GOE_NW and GOE_MED after Holm: {differ or 'none'}.")
for g in GROUPS:
    s = stl_table.query("group == @g").iloc[0]
    lines.append(f"- {g}: monthly seasonal strength {s['seasonal_strength']:.2f}, trend strength {s['trend_strength']:.2f}.")
print("\\n".join(lines))
"""
)

md(
    """
These are in-sample descriptions of the final data. Whether a stable historical
relationship also forecasts well out of sample, and whether the relationship looks the
same when only the data known at each as-of date are used, is tested in the backtesting
parts of the series.
"""
)

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
