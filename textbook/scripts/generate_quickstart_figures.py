"""Generate QuickStart teaching figures for the Streamlit / MkDocs textbook.

Original diagrams only — no invented Studio / Hub screenshots.
Palette and card helpers match Wave C / #184 (emerald / Material teal).
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from textbook.ddods_styling_guide import flow_diagram, save  # noqa: E402

# Card helpers used to live in generate_wave_c_figures.py, which is not in
# this tree. The constants and four functions below are the ones this script calls.
BLUE = "#1976D2"
BLUE_BG = "#E3F2FD"
GREEN = "#2E7D32"
GREEN_BG = "#E8F5E9"
ORANGE = "#EF6C00"
ORANGE_BG = "#FFF3E0"
PURPLE = "#6A1B9A"
PURPLE_BG = "#F3E5F5"
RED = "#C62828"
RED_BG = "#FFEBEE"
TEAL = "#047857"
TEAL_BG = "#D1FAE5"
SLATE = "#334155"
GRAY = "#F1F5F9"
INK = "#0F172A"
MUTED = "#475569"


def _card(ax, x, y, w, h, facecolor, edgecolor, title, subtitle=None, title_size=10, sub_size=8):
    radius = min(w, h) * 0.18
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=%.4f" % radius,
        linewidth=1.4,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=MUTED,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
        )
    return box


def _arrow(ax, x1, y1, x2, y2, color=SLATE):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=12),
    )


def _title(ax, text, y=0.96):
    ax.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )


def _new(w=12.5, h=5.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax

OUT = os.path.join(_SCRIPT_DIR, "..", "textbook", "images", "quickstart")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def _note(ax, text, y=0.08):
    ax.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=8.5,
        color=MUTED,
        transform=ax.transAxes,
    )


def first_model_flow():
    fig, ax = _new(12.6, 4.6)
    _title(ax, "First model: spec → fit → predict")
    steps = [
        ("linear_reg()", "frozen ModelSpec", BLUE_BG, BLUE),
        (".fit(data, formula)", "y ~ x1 + x2  →  ModelFit", GREEN_BG, GREEN),
        (".predict(data)", "DataFrame with .pred", ORANGE_BG, ORANGE),
        ("extract_outputs()", "outputs · coefs · stats", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.04
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 11, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "Never mutate the spec. A new ModelFit is returned. stats is long format: filter on metric, not stats['rmse'].")
    _save(fig, "qs_first_model_flow.png")


def core_concepts():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Four objects you compose on every first workflow")
    cards = [
        ("ModelSpec", "what to fit, not how\nlinear_reg() is frozen", BLUE_BG, BLUE),
        ("Formula", "y ~ x1 + x2  or  y ~ .\ndatetimes auto-excluded", GREEN_BG, GREEN),
        ("Workflow", "recipe | formula + model\nprep travels with the fit", ORANGE_BG, ORANGE),
        ("3 DataFrames", "outputs · coefficients\nstats (long: metric, value)", TEAL_BG, TEAL),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        x = 0.04 + i * 0.24
        _card(ax, x, 0.24, 0.22, 0.52, bg, edge, title, sub, 12, 8)
    _note(ax, "Bind preprocessing to training rows inside Workflow.fit(). You do not hand-scale the full table first.")
    _save(fig, "qs_core_concepts.png")


def setup_to_hub():
    fig, ax = _new(13.2, 4.8)
    _title(ax, "Setup → first model → Spatial Hub")
    steps = [
        ("venv + pip", "python -m venv\npip install -e .", BLUE_BG, BLUE),
        ("5-line fit", "spec.fit(data,\n'y ~ x1 + x2')", GREEN_BG, GREEN),
        ("Recipe + Workflow", "prep(train)\nbake(test)", ORANGE_BG, ORANGE),
        ("Hub at /", "Data → Build →\nRun workflow", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49, color=TEAL)
    _note(ax, "Spatial Hub is the default Studio shell. Classic /workflow/* is opt-in. No invented product chrome.")
    _save(fig, "qs_setup_to_hub.png")


def beginner_pitfalls():
    fig, ax = _new(12.8, 5.2)
    _title(ax, "Four first-week mistakes that look like API bugs")
    cards = [
        ("No formula", "fit(data, 'y') fails\nneed y ~ x1 + x2", RED_BG, RED),
        ("Mode unset", "trees need\n.set_mode('regression')", ORANGE_BG, ORANGE),
        ("Metric DataFrame", "rmse() is not a float\n.iloc[0]['value']", BLUE_BG, BLUE),
        ("conf_int on RF", "intervals are TS / conformal\nnot every engine", PURPLE_BG, PURPLE),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        x = 0.04 + i * 0.24
        _card(ax, x, 0.26, 0.22, 0.50, bg, edge, title, sub, 12, 8)
    _note(ax, "yardstick returns columns metric and value. Predictions live in .pred, not prediction.")
    _save(fig, "qs_beginner_pitfalls.png")


def hub_stations():
    """Annotated station map. Names match preview-orbital/stationMeta.ts."""
    fig, ax = _new(13.8, 8.0)
    _title(ax, "Spatial Hub: 17 stations in four bands")
    bands = [
        ("Workflow", GREEN, GREEN_BG, [("Data", "upload, roles"), ("Build", "recipe, model, run")]),
        (
            "Explore",
            BLUE,
            BLUE_BG,
            [
                ("Explore", "series EDA"),
                ("Feature Selection", "which columns stay"),
                ("Recipes", "grids and templates"),
            ],
        ),
        (
            "Models",
            ORANGE,
            ORANGE_BG,
            [
                ("Models", "extract_outputs"),
                ("Compare", "leaderboard lives here"),
                ("Forecast", "forecast(horizon=)"),
                ("Backtest", "VintageCV"),
                ("Explain", "SHAP, PDP, story"),
            ],
        ),
        (
            "Analyze",
            PURPLE,
            PURPLE_BG,
            [
                ("Tuning", "WorkflowSet.tune_*"),
                ("What-If", "/api/whatif"),
                ("Optimise", "predict, no refit"),
                ("Reconcile", "MinTrace / BottomUp"),
                ("Reports", "py_story"),
                ("Signals", "forwards vs fair value"),
                ("Experiments", "stored runs"),
            ],
        ),
    ]
    x = 0.02
    widths = [0.18, 0.22, 0.26, 0.28]
    for (band, edge, bg, stations), w in zip(bands, widths):
        box = FancyBboxPatch(
            (x, 0.12),
            w,
            0.74,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.4,
            facecolor=bg,
            edgecolor=edge,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, 0.80, band, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        for i, (name, sub) in enumerate(stations):
            yy = 0.72 - i * 0.08
            ax.text(x + 0.01, yy, name, ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK)
            ax.text(x + w - 0.01, yy, sub, ha="right", va="center", fontsize=7, color=MUTED)
        x += w + 0.012
    _note(
        ax,
        "Causal Studio and Monitoring are not stations. The leaderboard is inside Compare. Result cards stay dimmed until a run finishes.",
    )
    _save(fig, "qs_hub_stations.png")


def first_session():
    fig, ax = _new(13.0, 4.8)
    _title(ax, "First Hub session: Data → Build → Run → results")
    steps = [
        ("1  Data", "Upload CSV / Parquet\nor local DuckDB ingest", BLUE_BG, BLUE),
        ("2  Build", "formula · recipe palette\nmodel · split", GREEN_BG, GREEN),
        ("3  Run", "Overview Run workflow\nor Build Execute", TEAL_BG, TEAL),
        ("4  Results", "Models / Forecast / …\nun-dim after jobId", ORANGE_BG, ORANGE),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49, color=TEAL)
    _note(ax, "Both CTAs POST /api/workflow/run. Incomplete config steers to Build. Hub never redirects to /dashboard/*.")
    _save(fig, "qs_first_session.png")


def hub_vs_classic():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Default shell is Spatial Hub. Classic is opt-in")
    _card(
        ax,
        0.05,
        0.22,
        0.42,
        0.58,
        TEAL_BG,
        TEAL,
        "Spatial Hub  /",
        "Mission Overview. 17 stations\nlocalhost:5173/ and the HF Space",
        13,
        8.5,
    )
    _card(
        ax,
        0.53,
        0.22,
        0.42,
        0.58,
        GRAY,
        SLATE,
        "Classic  /classic",
        "/workflow/*  /dashboard/*\nsame tabs, sidebar chrome",
        13,
        8.5,
    )
    _arrow(ax, 0.47, 0.51, 0.53, 0.51, color=MUTED)
    _note(ax, "← Classic in the Hub header is the secondary path. VERNIER / Calibrated Bench labels stay retired.")
    _save(fig, "qs_hub_vs_classic.png")


def auth_bind():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Auth follows the bind — localhost stays open")
    _card(
        ax,
        0.04,
        0.24,
        0.44,
        0.54,
        GREEN_BG,
        GREEN,
        "127.0.0.1  (default)",
        "writes + data/results GETs open\n/docs only when DEBUG=True",
        13,
        8.5,
    )
    _card(
        ax,
        0.52,
        0.24,
        0.44,
        0.54,
        RED_BG,
        RED,
        "0.0.0.0  public bind",
        "fail-closed: X-API-Key required\nhealth / SPA / samples stay open",
        13,
        8.5,
    )
    _note(ax, "HF Dockerfile binds 0.0.0.0 because the Space is the public host. Local .env should keep 127.0.0.1.")
    _save(fig, "qs_auth_bind.png")


def diag_flow():
    fig, ax = _new(13.0, 4.8)
    _title(ax, "When something breaks: four smoke checks first")
    steps = [
        ("Python 3.9+", "python --version\npip list | grep pandas", BLUE_BG, BLUE),
        ("Imports", "from py_parsnip\nimport linear_reg", GREEN_BG, GREEN),
        ("Smoke fit", "y ~ x on 3 rows\nthen .predict()", ORANGE_BG, ORANGE),
        ("Data dtypes", "isna().sum()\ndate = to_datetime", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "If the smoke fit works, the install is fine — look at formula, recipe leakage, or TS date columns next.")
    _save(fig, "qs_diag_flow.png")


def error_map():
    fig, ax = _new(13.0, 5.4)
    _title(ax, "Where to look: five error neighborhoods")
    cards = [
        ("Install", "ModuleNotFoundError\nmapie 1.2 rename\nnumpy ABI", RED_BG, RED),
        ("Formula", "y not y ~ x\nI() not **\ndot drops datetimes", ORANGE_BG, ORANGE),
        ("Recipe leak", "scale then split\noutcome in selectors\ninplace transforms", BLUE_BG, BLUE),
        ("Time series", "v= on time_series_cv\nsarimax_reg\nno date column", PURPLE_BG, PURPLE),
        ("Grouped", "min_group_size skip\npooled fallback leak\nn_jobs OOM", TEAL_BG, TEAL),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        x = 0.02 + i * 0.196
        _card(ax, x, 0.22, 0.18, 0.54, bg, edge, title, sub, 12, 8)
    _note(ax, "Undersized nested groups are skipped unless allow_pooled_fallback=True. That fallback is leaky on purpose.")
    _save(fig, "qs_error_map.png")


def recipe_leak():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Recipes exist so test rows never set the scale")
    _card(
        ax,
        0.04,
        0.22,
        0.42,
        0.58,
        RED_BG,
        RED,
        "Leak (hand pandas)",
        "(test - test.mean()) / test.std()\nuses holdout statistics",
        12,
        8.5,
    )
    _card(
        ax,
        0.54,
        0.22,
        0.42,
        0.58,
        GREEN_BG,
        GREEN,
        "Safe (Recipe)",
        "prep(train) stores Blueprint\nbake(test) reuses train stats",
        12,
        8.5,
    )
    _arrow(ax, 0.46, 0.51, 0.54, 0.51, color=TEAL)
    _note(ax, "Default selectors are all_numeric_predictors() — the outcome is excluded. Univariate series fall back to all_numeric().")
    _save(fig, "qs_recipe_leak.png")


def ts_cv():
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    folds = [
        (0, 8, 8, 11),
        (2, 10, 10, 13),
        (4, 12, 12, 15),
        (6, 14, 14, 17),
    ]
    for i, (t0, t1, a0, a1) in enumerate(folds):
        y = 3.2 - i * 0.72
        ax.barh(y, t1 - t0, left=t0, height=0.42, color=BLUE_BG, edgecolor=BLUE, linewidth=1.3)
        ax.barh(y, a1 - a0, left=a0, height=0.42, color=ORANGE_BG, edgecolor=ORANGE, linewidth=1.3)
        ax.text(-0.5, y, "fold %d" % (i + 1), ha="right", va="center", fontsize=9, color=INK)
    ax.set_xlim(-3.0, 17.6)
    ax.set_ylim(0.2, 4.6)
    ax.set_yticks([])
    ax.set_xlabel("time  →    time_series_cv(initial=, assess=, slice_limit=)  —  not v=")
    ax.set_title("Rolling time-series CV: train (blue) then assess (orange)", fontweight="bold", color=INK)
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 4.05),
            4.6,
            0.38,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=BLUE_BG,
            edgecolor=BLUE,
            linewidth=1.2,
        )
    )
    ax.text(2.3, 4.24, "initial  (train)", ha="center", va="center", fontsize=8.5, color=INK)
    ax.add_patch(
        FancyBboxPatch(
            (5.0, 4.05),
            4.6,
            0.38,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=ORANGE_BG,
            edgecolor=ORANGE,
            linewidth=1.2,
        )
    )
    ax.text(7.3, 4.24, "assess  (test)", ha="center", va="center", fontsize=8.5, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.text(
        0.5,
        0.03,
        "cumulative=False rolls the window; True expands. drop_na_target=True drops NaN outcomes before splitting.",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "qs_ts_cv.png")


def workflow_compose():
    fig, ax = _new(13.0, 5.2)
    _title(ax, "A Workflow is one object: preprocessor + ModelSpec")
    _card(ax, 0.04, 0.46, 0.22, 0.32, BLUE_BG, BLUE, "add_formula()", "y ~ x1 + x2", 11.5, 8)
    _card(ax, 0.04, 0.14, 0.22, 0.28, GREEN_BG, GREEN, "add_recipe()", "prep on train only", 11.5, 8)
    ax.text(0.15, 0.86, "one preprocessor", ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _card(ax, 0.32, 0.28, 0.22, 0.40, ORANGE_BG, ORANGE, "add_model()", "frozen ModelSpec", 12, 8)
    _arrow(ax, 0.26, 0.58, 0.32, 0.50)
    _arrow(ax, 0.26, 0.30, 0.32, 0.42)
    outs = [
        ("fit()", "WorkflowFit", TEAL_BG, TEAL),
        ("forecast()", "horizon dates", PURPLE_BG, PURPLE),
        ("conformal_predict()", "split / cv+ / enbpi", GRAY, SLATE),
    ]
    for i, (title, sub, bg, edge) in enumerate(outs):
        y = 0.62 - i * 0.22
        _card(ax, 0.62, y, 0.32, 0.18, bg, edge, title, sub, 11, 8)
        _arrow(ax, 0.54, 0.48, 0.62, y + 0.09)
    _note(ax, "You cannot add both a formula and a recipe. Nested fits default per_group_prep=True and skip groups < min_group_size=30.")
    _save(fig, "qs_workflow_compose.png")


def mcp_three_calls():
    fig, ax = _new(12.6, 4.8)
    _title(ax, "py-mcp first analysis: load → profile → fit")
    steps = [
        ("load_dataset", "file_path + name\nreturns dataset_id", BLUE_BG, BLUE),
        ("profile_for_modeling", "target=  →  type,\nrecipe + model hints", GREEN_BG, GREEN),
        ("fit / forecast", "same objects a\nnotebook would build", ORANGE_BG, ORANGE),
    ]
    width, gap, left = 0.26, 0.06, 0.06
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 13, 8.5)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49, color=TEAL)
    _note(ax, "90 tools in 15 modules. IDs stay on the session registry. Prefer this over inventing a second Python API.")
    _save(fig, "qs_mcp_three_calls.png")


def model_catalog():
    fig, ax = _new(13.2, 5.6)
    _title(ax, "65 specs: tabular mold/forge vs raw-path time series")
    _card(
        ax,
        0.03,
        0.22,
        0.46,
        0.58,
        BLUE_BG,
        BLUE,
        "Tabular  (mold / forge)",
        "linear_reg · trees · boost · SVM\npanel_reg · causal · bayes",
        12,
        8.5,
    )
    _card(
        ax,
        0.51,
        0.22,
        0.46,
        0.58,
        ORANGE_BG,
        ORANGE,
        "Raw-path TS  (fit_raw)",
        "arima_reg · prophet_reg · ETS\ndynamic_reg · TBATS / Theta / Croston",
        12,
        8.5,
    )
    _note(ax, "64 active + deprecated sarimax_reg → use arima_reg. Hybrids (arima_boost, lm_gam) sit on the TS / two-stage side. 75 engines.")
    _save(fig, "qs_model_catalog.png")


def nested_vs_global():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Panel choice: one model per group, or one pooled model")
    _card(
        ax,
        0.04,
        0.22,
        0.44,
        0.56,
        GREEN_BG,
        GREEN,
        "fit_nested()",
        "separate ModelFit per group\nper_group_prep=True by default",
        13,
        8.5,
    )
    _card(
        ax,
        0.52,
        0.22,
        0.44,
        0.56,
        PURPLE_BG,
        PURPLE,
        "fit_global()",
        "one model; group is a feature\nshared coefficients",
        13,
        8.5,
    )
    _note(ax, "On ModelSpec or Workflow. Undersized nested groups (< min_group_size=30) are skipped unless allow_pooled_fallback=True.")
    _save(fig, "qs_nested_vs_global.png")


def recipe_categories():
    fig, ax = _new(13.2, 5.4)
    _title(ax, "166 recipe steps — reach for the family, not the whole list")
    cards = [
        ("Impute / scale", "median · normalize\ndummy stays in-place", BLUE_BG, BLUE),
        ("Transform", "log / boxcox default\nNEW column, not overwrite", GREEN_BG, GREEN),
        ("Time series", "lag · rolling · fourier\ngroup_by= resets per series", ORANGE_BG, ORANGE),
        ("Select", "vif · boruta · RFE\nGA / NSGA-II / knockoff", PURPLE_BG, PURPLE),
        ("Guards", "hampel · locf\ncumcount_sign", TEAL_BG, TEAL),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        x = 0.02 + i * 0.196
        _card(ax, x, 0.22, 0.18, 0.54, bg, edge, title, sub, 11, 8)
    _note(ax, "Default selector is all_numeric_predictors() (outcome excluded). Univariate series fall back to all_numeric().")
    _save(fig, "qs_recipe_categories.png")


def selector_policy():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Omitted columns → predictors only; univariate falls back")
    _card(
        ax,
        0.04,
        0.22,
        0.44,
        0.56,
        GREEN_BG,
        GREEN,
        "Multivariate  (safe)",
        "all_numeric_predictors()\nexcludes the outcome",
        12,
        8.5,
    )
    _card(
        ax,
        0.52,
        0.22,
        0.44,
        0.56,
        ORANGE_BG,
        ORANGE,
        "Univariate  (fallback)",
        "zero predictors → all_numeric()\nso step_lag can hit the target",
        12,
        8.5,
    )
    _note(ax, "Named columns and explicit all_numeric() are never overridden. Dashboard catalogs send all_numeric_predictors.")
    _save(fig, "qs_selector_policy.png")


def tune_eight():
    fig, ax = _new(13.4, 5.6)
    _title(ax, "Eight py_tune methods — mark holes with tune()")
    methods = [
        ("tune_grid", "regular lattice", BLUE_BG, BLUE),
        ("tune_random", "grid_random + grid", GREEN_BG, GREEN),
        ("fit_resamples", "no holes; score CV", TEAL_BG, TEAL),
        ("tune_race_anova", "early ANOVA drop", ORANGE_BG, ORANGE),
        ("tune_race_win_loss", "Bradley-Terry", PURPLE_BG, PURPLE),
        ("tune_sim_anneal", "iterative walk", GRAY, SLATE),
        ("tune_bayes", "GP + iter=", BLUE_BG, BLUE),
        ("tune_genetic", "GA on the grid", GREEN_BG, GREEN),
    ]
    for i, (title, sub, bg, edge) in enumerate(methods):
        x = 0.02 + (i % 4) * 0.245
        y = 0.52 if i < 4 else 0.18
        _card(ax, x, y, 0.23, 0.28, bg, edge, title, sub, 11, 8)
    _note(ax, "WorkflowSet.tune_* fans the same eight names. A workflow with no tunables gets {} so it is dropped, not broadcast.")
    _save(fig, "qs_tune_eight.png")


def from_cross():
    fig, ax = _new(12.8, 5.2)
    _title(ax, "WorkflowSet.from_cross is a Cartesian product")
    _card(ax, 0.04, 0.34, 0.22, 0.40, BLUE_BG, BLUE, "3 formulas", "y ~ x1\ny ~ x1+x2\ny ~ .", 12, 8)
    _card(ax, 0.32, 0.34, 0.22, 0.40, GREEN_BG, GREEN, "3 models", "linear_reg\nrand_forest\nboost_tree", 12, 8)
    _card(ax, 0.60, 0.34, 0.36, 0.40, ORANGE_BG, ORANGE, "9 workflows", "fit_resamples / tune_*\nrank · desirability · pareto", 12, 8)
    _arrow(ax, 0.26, 0.54, 0.32, 0.54)
    _arrow(ax, 0.54, 0.54, 0.60, 0.54)
    _note(ax, "collect_metrics() columns are metric and value. desirability() zeroes a workflow that misses an absolute bound.")
    _save(fig, "qs_from_cross.png")


def panel_skip():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Small groups are skipped — pooled fallback is leaky")
    _card(
        ax,
        0.04,
        0.22,
        0.44,
        0.56,
        GREEN_BG,
        GREEN,
        "Default  (safe)",
        "min_group_size=30  →  skip\nwarning names the dropped groups",
        12,
        8.5,
    )
    _card(
        ax,
        0.52,
        0.22,
        0.44,
        0.56,
        RED_BG,
        RED,
        "allow_pooled_fallback=True",
        "other groups' rows enter prep\nincl. supervised-selection y",
        12,
        8.5,
    )
    _note(ax, "per_group_prep=True on Workflow.fit_nested and WorkflowSet.fit_nested. Pass False only for speed on many groups.")
    _save(fig, "qs_panel_skip.png")


def ts_step_order():
    fig, ax = _new(13.2, 4.8)
    _title(ax, "TS recipe order: features first, then drop the warmup NaNs")
    steps = [
        ("step_lag", "lags=[1, 7]\ngroup_by= series", BLUE_BG, BLUE),
        ("step_rolling", "stats=['mean']\nclosed='left'", GREEN_BG, GREEN),
        ("step_fourier", "date_column=\nperiod auto", ORANGE_BG, ORANGE),
        ("step_naomit", "after lags\nnot before", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49, color=TEAL)
    _note(ax, "step_lag / step_rolling take lags= and stats= (lists). Default columns exclude the outcome unless the series is univariate.")
    _save(fig, "qs_ts_step_order.png")


def nsga2():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "GA feature selection: one metric, or a Pareto front")
    _card(
        ax,
        0.04,
        0.22,
        0.44,
        0.56,
        BLUE_BG,
        BLUE,
        "Single-objective GA",
        "one metric + optional\np-value / VIF constraints",
        12,
        8.5,
    )
    _card(
        ax,
        0.52,
        0.22,
        0.44,
        0.56,
        PURPLE_BG,
        PURPLE,
        "NSGA-II  /  NSGA-III",
        "performance vs sparsity\npareto_rank=0 is the front",
        12,
        8.5,
    )
    _note(ax, "fast_non_dominated_sort lives in py_recipes.utils.nsga2 — same primitive as WorkflowSetResults.pareto().")
    _save(fig, "qs_nsga2.png")


def mlflow_loop():
    fig, ax = _new(13.0, 4.8)
    _title(ax, "MLflow: one run per fit, nested runs per WorkflowSet")
    steps = [
        ("start_run", "tag model_type", BLUE_BG, BLUE),
        ("fit + evaluate", "autolog sklearn\nengines", GREEN_BG, GREEN),
        ("log artifacts", "3 DataFrames\nflavor.log_model", ORANGE_BG, ORANGE),
        ("registry", "stage + serve\nmonitor later", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "pip install mlflow. WorkflowSet → parent run + one child per wflow_id. py_mlflow flavor is the library path.")
    _save(fig, "qs_mlflow_loop.png")


def model_story():
    fig, ax = _new(13.0, 4.8)
    _title(ax, "ModelStory: importance → causal split → executive summary")
    steps = [
        ("ModelStory(fit)", "or WorkflowFit", BLUE_BG, BLUE),
        ("analyze_importance", "+ distinguish_causal", GREEN_BG, GREEN),
        ("executive_summary", "split='test' default", ORANGE_BG, ORANGE),
        ("StorySet", "compare workflows", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 11.5, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "generate_executive_summary defaults to split='test' so in-sample R²~1 is not the headline. relationships_to_dataframe() needs analyze_relationships() first.")
    _save(fig, "qs_model_story.png")


def lm_gam():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "lm_gam: interpretable linear stage, then GAM on residuals")
    _card(ax, 0.04, 0.28, 0.28, 0.46, BLUE_BG, BLUE, "Stage 1  linear", "OLS / ridge / lasso\ncoefficients stay the story", 12, 8)
    _card(ax, 0.36, 0.28, 0.28, 0.46, GREEN_BG, GREEN, "Stage 2  GAM", "LinearGAM on residuals\npip install pygam", 12, 8)
    _card(ax, 0.68, 0.28, 0.28, 0.46, ORANGE_BG, ORANGE, "ŷ", "linear_pred +\nGAM correction", 12, 8)
    _arrow(ax, 0.32, 0.51, 0.36, 0.51)
    _arrow(ax, 0.64, 0.51, 0.68, 0.51)
    _note(ax, "Inverse of gam_boost (GAM first, then trees). Not a substitute for arima_reg / prophet_reg on autocorrelated series.")
    _save(fig, "qs_lm_gam.png")


def iterative_search():
    fig, ax = _new(13.0, 4.8)
    _title(ax, "iterative_search: fit a set, shortlist, expand, resume")
    steps = [
        ("Round r", "formula × model\nWorkflowSet", BLUE_BG, BLUE),
        ("fit_resamples", "update IterationState", GREEN_BG, GREEN),
        ("shortlist_expand", "or pool_only / fn", ORANGE_BG, ORANGE),
        ("state_path=", "JSON resume\nstop on Δ < ε", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49, color=TEAL)
    _note(ax, "Studio Formula search POSTs /api/formula-search — do not resurrect /api/iteration/*. Empty metrics raise RuntimeError.")
    _save(fig, "qs_iterative_search.png")


def forecast_horizon():
    fig, ax = _new(12.8, 4.8)
    _title(ax, "WorkflowFit.forecast(horizon=N) invents the next N dates")
    steps = [
        ("fit(train)", "date column required", BLUE_BG, BLUE),
        ("forecast(30)", "auto date index", GREEN_BG, GREEN),
        ("conformal_predict", "split / cv+ / enbpi", ORANGE_BG, ORANGE),
        ("reconcile", "MinTrace / BottomUp", PURPLE_BG, PURPLE),
    ]
    width, gap, left = 0.20, 0.04, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "HierarchySpec.from_groups(data, levels=[...]) — not group_col=. In-sample reconcile (new_data=None) warns.")
    _save(fig, "qs_forecast_horizon.png")


def optimise_flow():
    """Style A flow: a frozen fit, bounds, predict, tidy."""
    fig = flow_diagram(
        [
            {"label": "fit", "sub": "linear_reg", "color": "blue"},
            {"label": "bounds", "sub": "price, promo", "color": "amber"},
            {"label": "predict", "sub": "no refit", "color": "lavender"},
            {"label": "tidy", "sub": "recommended", "color": "mint"},
        ],
        title="Search inputs on a frozen fit",
        footnote="price + promo <= 4  ·  linprog puts price on its floor",
    )
    save(fig, "qs_optimise_flow", OUT, formats=("png",))


def sensitivity_flow():
    """Style A flow: shuffle one column, score the drop, rank."""
    fig = flow_diagram(
        [
            {"label": "fit", "sub": "y ~ x1 + x2 + x3", "color": "blue"},
            {"label": "shuffle", "sub": "one column", "color": "amber"},
            {"label": "score", "sub": "drop in fit", "color": "lavender"},
            {"label": "rank", "sub": "x1, then x2", "color": "mint"},
        ],
        title="Permutation importance on one fit",
        footnote="method='pfi'  ·  importance_std is the repeat-to-repeat spread",
    )
    save(fig, "qs_sensitivity_flow", OUT, formats=("png",))


def main():
    global OUT
    if len(sys.argv) > 1:
        OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    first_model_flow()
    core_concepts()
    setup_to_hub()
    beginner_pitfalls()
    hub_stations()
    first_session()
    hub_vs_classic()
    auth_bind()
    diag_flow()
    error_map()
    recipe_leak()
    ts_cv()
    workflow_compose()
    mcp_three_calls()
    model_catalog()
    nested_vs_global()
    recipe_categories()
    selector_policy()
    tune_eight()
    from_cross()
    panel_skip()
    ts_step_order()
    nsga2()
    mlflow_loop()
    model_story()
    lm_gam()
    iterative_search()
    forecast_horizon()
    optimise_flow()
    sensitivity_flow()
    print("done, 30 figures in", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
