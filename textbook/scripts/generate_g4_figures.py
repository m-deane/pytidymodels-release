# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Wave G4 teaching figures: from_variants vs from_cross, forecast ops.

Original diagrams only — no fake product UI. Palette matches Wave C / visual upgrade.
"""

from __future__ import annotations

import os
import shutil


def _copy2(src, dst):
    """copy2 that tolerates textbook-site/docs/images being a symlink to the same dir."""
    import os as _os
    if _os.path.exists(dst) and _os.path.samefile(src, dst):
        return dst
    return shutil.copy2(src, dst)
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from generate_wave_c_figures import (  # noqa: E402
    BLUE,
    BLUE_BG,
    GREEN,
    GREEN_BG,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    ORANGE_BG,
    OUT,
    PURPLE,
    PURPLE_BG,
    RED,
    RED_BG,
    SLATE,
    TEAL,
    TEAL_BG,
    _arrow,
    _card,
    _new,
    _save,
    _title,
)

SITE_CONCEPTS = os.path.join(
    _SCRIPT_DIR, "..", "..", "textbook-site", "docs", "assets", "images", "concepts"
)


def _note(ax, text, y=0.07):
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


def from_variants_vs_cross():
    fig, ax = _new(13.4, 6.4)
    _title(ax, "from_cross enumerates; from_variants names the subsets")

    ax.text(
        0.24,
        0.88,
        "WorkflowSet.from_cross",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=BLUE,
        transform=ax.transAxes,
    )
    formulas = ["y ~ price", "y ~ promo", "y ~ price + promo"]
    for i, name in enumerate(formulas):
        _card(ax, 0.03, 0.66 - i * 0.16, 0.17, 0.13, BLUE_BG, BLUE, name, None, 9, 7)
    _arrow(ax, 0.205, 0.50, 0.235, 0.50, color=TEAL)
    _card(ax, 0.24, 0.38, 0.16, 0.28, ORANGE_BG, ORANGE, "3 × 2 = 6", "every formula\n× every model", 12, 8)
    _card(ax, 0.03, 0.16, 0.17, 0.10, GREEN_BG, GREEN, "linear_reg · rand_forest", None, 8, 7)

    ax.plot([0.50, 0.50], [0.12, 0.90], color="#E2E8F0", lw=1.6, transform=ax.transAxes)

    ax.text(
        0.76,
        0.88,
        "WorkflowSet.from_variants",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=TEAL,
        transform=ax.transAxes,
    )
    variants = [
        ("price_only", "price + price_lag1"),
        ("macro", "macro_cpi + macro_gdp"),
        ("all", "exclude date + outcome"),
    ]
    for i, (name, sub) in enumerate(variants):
        _card(ax, 0.54, 0.66 - i * 0.16, 0.20, 0.13, TEAL_BG, TEAL, name, sub, 10, 8)
    _arrow(ax, 0.745, 0.50, 0.775, 0.50, color=TEAL)
    _card(ax, 0.78, 0.38, 0.18, 0.28, PURPLE_BG, PURPLE, "3 × 2 = 6", "named variants\n× models", 12, 8)
    _card(ax, 0.54, 0.16, 0.20, 0.10, GREEN_BG, GREEN, "linear_reg · rand_forest", None, 8, 7)

    _note(
        ax,
        "from_variants(data, variants, models, outcome) builds outcome ~ col1 + col2 from each variant.columns(data). Empty predictors raise ValueError.",
    )
    _save(fig, "ch15_from_variants_vs_cross.png")


def forecast_ops_cards():
    fig, ax = _new(13.0, 5.6)
    _title(ax, "Forecast ops sit beside forecast(horizon=) — library / MCP only")
    cards = [
        (
            "detect_anomalies(fit)",
            "MAD z-score on residuals\nanomaly + residual_z columns",
            RED_BG,
            RED,
        ),
        (
            "predict_nowcast(fit, new)",
            "Incomplete current period\nas_of= stamps FoldContext",
            ORANGE_BG,
            ORANGE,
        ),
        (
            "direct multi-horizon",
            "One model per lead via step_lead\ncompose_direct_multi_horizon_forecast",
            PURPLE_BG,
            PURPLE,
        ),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        _card(ax, 0.04 + i * 0.32, 0.28, 0.30, 0.50, bg, edge, title, sub, 12, 8.5)
    _note(
        ax,
        "Studio Forecast still calls WorkflowFit.forecast(horizon=) only. Monitoring uses build_monitoring_snapshot (MAD-z), not detect_anomalies.",
    )
    _save(fig, "ch21_forecast_ops.png")


def anomaly_nowcast_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(11)
    n = 48
    t = np.arange(n)
    resid = rng.normal(0, 1.0, n)
    resid[18] = 6.4
    resid[33] = -5.8
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    scale = 1.4826 * mad
    z = (resid - med) / scale
    flagged = np.abs(z) > 3.0

    ax = axes[0]
    ax.plot(t, resid, color=SLATE, lw=1.4, label="residual")
    ax.scatter(t[flagged], resid[flagged], color=RED, s=48, zorder=3, label="anomaly")
    ax.axhline(med + 3 * scale, color=ORANGE, ls="--", lw=1.2, label="±3 MAD-z")
    ax.axhline(med - 3 * scale, color=ORANGE, ls="--", lw=1.2)
    ax.set_title("detect_anomalies — residual MAD-z", fontweight="bold", color=INK)
    ax.set_xlabel("training time t")
    ax.set_ylabel("residual")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")

    ax = axes[1]
    hist = 80 + np.cumsum(rng.normal(0.15, 0.8, 36))
    now = hist[-1] + 0.4
    future = now + np.cumsum(rng.normal(0.2, 0.7, 8))
    ax.plot(np.arange(36), hist, color=BLUE, lw=2.0, label="history")
    ax.scatter([35], [now], color=ORANGE, s=70, zorder=3, label="nowcast (as_of)")
    ax.plot(np.arange(36, 44), future, color=PURPLE, lw=2.0, label="forecast(horizon=8)")
    ax.axvline(35, color=GRAY, ls=":", lw=1.2)
    ax.set_title("predict_nowcast vs forecast(horizon=)", fontweight="bold", color=INK)
    ax.set_xlabel("time")
    ax.set_ylabel("sales")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")

    fig.text(
        0.5,
        0.02,
        "detect_anomalies(fit) needs extract_outputs() residuals (or actuals − fitted). predict_nowcast stamps FoldContext.as_of_date when as_of= is given.",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "ch21_anomaly_nowcast.png")


def multi_horizon_ops():
    fig, ax = _new(13.0, 5.4)
    _title(ax, "Recursive forecast(horizon=) vs one model per lead")

    _card(
        ax,
        0.04,
        0.22,
        0.42,
        0.58,
        BLUE_BG,
        BLUE,
        "Recursive — forecast(horizon=h)",
        "One fit. Each step feeds the next.\nWorkflowFit.forecast(horizon=12)",
        12,
        8.5,
    )
    _card(
        ax,
        0.54,
        0.22,
        0.42,
        0.58,
        PURPLE_BG,
        PURPLE,
        "Direct — fit_direct_multi_horizon",
        "step_lead([y], leads=[h]) per h\ncompose_direct_multi_horizon_forecast",
        12,
        8.5,
    )
    _arrow(ax, 0.46, 0.51, 0.54, 0.51, color=TEAL)
    _note(
        ax,
        "Direct path: Recipe.step_lead + step_naomit; returns {h: WorkflowFit}. Compose stitches horizon + .pred (+ date). Not a Studio button.",
    )
    _save(fig, "ch21_multi_horizon.png")


def _copy_to_site():
    os.makedirs(SITE_CONCEPTS, exist_ok=True)
    mapping = {
        "ch15_from_variants_vs_cross.png": "ch15-from-variants-vs-cross.png",
        "ch21_forecast_ops.png": "ch21-forecast-ops.png",
        "ch21_anomaly_nowcast.png": "ch21-anomaly-nowcast.png",
        "ch21_multi_horizon.png": "ch21-multi-horizon.png",
    }
    for src_name, dest_name in mapping.items():
        src = os.path.join(OUT, src_name)
        dest = os.path.join(SITE_CONCEPTS, dest_name)
        _copy2(src, dest)
        print("copied", dest)


def main():
    os.makedirs(OUT, exist_ok=True)
    from_variants_vs_cross()
    forecast_ops_cards()
    anomaly_nowcast_plot()
    multi_horizon_ops()
    _copy_to_site()
    print("done — G4 figures in", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
