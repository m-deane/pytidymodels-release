"""Dashboard theme preset names registered in py_visualize.themes."""

import pytest

from py_visualize.themes import DASHBOARD_PRESET_NAMES, THEMES, apply_theme


def test_dashboard_preset_names_are_registered():
    for name in DASHBOARD_PRESET_NAMES:
        assert name in THEMES


def test_bp_is_a_neutral_placeholder_distinct_from_light():
    bp = THEMES["bp"]
    light = THEMES["light"]
    assert "pending confirmation" in bp["description"]
    assert bp["colors"]["paper"] == "#f4f4f5"
    assert light["colors"]["paper"] == "#f8fafc"
    assert bp["colors"]["accent"] != light["colors"]["accent"]
    assert bp["name"] == "BP (pending confirmation)"


def test_apply_theme_bp_uses_placeholder_paper():
    plotly = pytest.importorskip("plotly.graph_objects")
    fig = apply_theme(plotly.Figure(), "bp")
    assert fig.layout.paper_bgcolor == "#f4f4f5"
    assert fig.layout.font.color == "#18181b"
