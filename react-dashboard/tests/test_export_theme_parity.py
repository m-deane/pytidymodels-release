"""R2 — server HTML/snapshot export theme parity.

Every exported Plotly figure must use the canonical emerald/slate dashboard
theme (py_visualize.themes 'emerald_dark' + redesign tokens), NOT the old
`template="plotly_dark"` + ad-hoc blue-first colour list. These tests assert the
themed paper/plot backgrounds, the Okabe-Ito series colourway, and that no
generator falls back to a non-canonical template.
"""

import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

pytest.importorskip("plotly")

from api.routes import export as export_mod  # noqa: E402
from api.routes.export import (  # noqa: E402
    CHART_GENERATORS,
    EXPORT_THEME,
    EXPORT_SERIES_COLORWAY,
    _export_series_color,
)


# A result with enough shape to drive every generator.
SAMPLE_RESULT = {
    "metadata": {"cv_type": "vfold_cv", "execution_time_seconds": 1.2},
    "outputs": [
        {"date": "2024-01-01", "actuals": 10.0, "fitted": 9.5, ".pred": 9.5,
         "residuals": 0.5, "split": "train", "model": "linear_reg",
         "model_id": "lr", "wflow_id": "lr"},
        {"date": "2024-01-02", "actuals": 12.0, "fitted": 11.0, ".pred": 11.0,
         "residuals": 1.0, "split": "test", "model": "linear_reg",
         "model_id": "lr", "wflow_id": "lr"},
        {"date": "2024-01-03", "actuals": 14.0, "fitted": 13.5, ".pred": 13.5,
         "residuals": 0.5, "split": "test", "model": "linear_reg",
         "model_id": "lr", "wflow_id": "lr"},
    ],
    "coefficients": [
        {"term": "x1", "estimate": 2.5, "std_error": 0.3, "p_value": 0.01},
        {"term": "x2", "estimate": -1.2, "std_error": 0.2, "p_value": 0.04},
    ],
    "stats": [],
    "model_stats": [
        {"model_id": "lr", "wflow_id": "lr", "model": "linear_reg", "metric": "rmse", "value": 0.7},
        {"model_id": "lr", "wflow_id": "lr", "model": "linear_reg", "metric": "rsq", "value": 0.9},
    ],
}


def test_series_colorway_is_okabe_ito():
    """Export colourway matches the frontend SERIES_PALETTE (Okabe-Ito) order."""
    assert EXPORT_SERIES_COLORWAY[0] == "#0072b2"  # blue
    assert EXPORT_SERIES_COLORWAY[1] == "#e69f00"  # orange
    assert EXPORT_SERIES_COLORWAY[2] == "#009e73"  # bluish green
    # Never the old blue-first dashboard ad-hoc colours.
    assert "#3b82f6" not in EXPORT_SERIES_COLORWAY
    assert _export_series_color(8) == _export_series_color(0)  # cycles


def test_export_theme_matches_emerald_dark_tokens():
    """The theme constants mirror py_visualize emerald_dark + redesign tokens."""
    assert EXPORT_THEME["paper"] == "#0f172a"      # slate-900
    assert EXPORT_THEME["background"] == "#1e293b"  # slate-800
    assert EXPORT_THEME["text"] == "#e2e8f0"        # slate-200
    assert EXPORT_THEME["grid"] == "#334155"        # slate-700
    assert EXPORT_THEME["accent"] == "#10b981"      # emerald-500


@pytest.mark.parametrize("chart_type", list(CHART_GENERATORS.keys()))
def test_every_chart_uses_canonical_theme(chart_type):
    """Each generator produces a figure whose EXPLICIT layout backgrounds are the
    emerald/slate canonical colours (these render over any base template)."""
    gen = CHART_GENERATORS[chart_type]
    fig = gen(SAMPLE_RESULT, width=800, height=500)
    layout = fig.layout

    # Explicit canonical backgrounds (override the base template; the old code
    # set template="plotly_dark" with #111111 paper instead).
    assert layout.paper_bgcolor == EXPORT_THEME["paper"], chart_type
    assert layout.plot_bgcolor == EXPORT_THEME["background"], chart_type
    # Themed Inter font colour on the canonical text token.
    assert layout.font.color == EXPORT_THEME["text"], chart_type


def test_charts_with_series_use_okabe_ito_colorway():
    """Multi-series charts carry the canonical colourway on the layout."""
    fig = export_mod._create_comparison_chart(SAMPLE_RESULT, width=800, height=500)
    assert list(fig.layout.colorway) == EXPORT_SERIES_COLORWAY


def test_snapshot_html_has_no_legacy_purple():
    """The full snapshot HTML must not contain the old purple report gradient."""
    from api.routes.export import (
        _generate_dashboard_snapshot,
        DashboardSnapshotRequest,
    )

    req = DashboardSnapshotRequest(job_id="t", include_charts=True, title="T")
    html = _generate_dashboard_snapshot(SAMPLE_RESULT, req)
    assert "#667eea" not in html
    assert "#764ba2" not in html
    # Emerald header gradient is present.
    assert "var(--emerald-800)" in html or "#065f46" in html
