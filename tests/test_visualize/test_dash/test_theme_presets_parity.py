"""Dash theme presets: parity with the React dashboard, rollback, and wiring."""

import json
import re
import warnings
from pathlib import Path

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_bootstrap_components")

from py_visualize.dash import create_dashboard
from py_visualize.dash import theme_presets as tp
from py_visualize.dash.themes import DASHBOARD_THEMES
from py_visualize.themes import THEMES

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESETS_TS = REPO_ROOT / "react-dashboard" / "frontend" / "src" / "theme" / "presets.ts"
SNAPSHOT = Path(__file__).parent / "snapshots" / "legacy_dash_theme_colors.json"
ASSETS = Path(tp.__file__).parent / "assets"


def _layout_ids(component, found=None):
    """Collect every component id in a Dash layout tree."""
    found = set() if found is None else found
    cid = getattr(component, "id", None)
    if isinstance(cid, str):
        found.add(cid)
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            _layout_ids(child, found)
    elif children is not None and hasattr(children, "to_plotly_json"):
        _layout_ids(children, found)
    return found


def _build(sample_outputs, sample_coefficients, sample_stats, **kwargs):
    return create_dashboard(
        outputs=sample_outputs,
        coefficients=sample_coefficients,
        stats=sample_stats,
        **kwargs,
    )


class TestReactParity:
    def test_presets_ts_is_readable(self):
        assert PRESETS_TS.exists(), "react-dashboard presets.ts moved; update parity test"

    def test_preset_ids_match(self):
        ts = tp.parse_presets_ts(PRESETS_TS.read_text(encoding="utf-8"))
        assert set(ts) == set(tp.DASHBOARD_PRESETS)

    @pytest.mark.parametrize("preset_id", ["dark", "light", "bp"])
    def test_tokens_mode_and_pending_match_react(self, preset_id):
        ts = tp.parse_presets_ts(PRESETS_TS.read_text(encoding="utf-8"))
        assert tp.DASHBOARD_PRESETS[preset_id]["tokens"] == ts[preset_id]["tokens"]
        assert tp.DASHBOARD_PRESETS[preset_id]["mode"] == ts[preset_id]["mode"]
        assert (
            tp.DASHBOARD_PRESETS[preset_id]["pending_confirmation"]
            == ts[preset_id]["pending_confirmation"]
        )
        assert tp.DASHBOARD_PRESETS[preset_id]["label"] == ts[preset_id]["label"]

    def test_bp_is_labelled_pending(self):
        assert tp.DASHBOARD_PRESETS["bp"]["pending_confirmation"] is True
        assert "pending confirmation" in tp.DASHBOARD_PRESETS["bp"]["label"]

    @pytest.mark.parametrize(
        "preset_id,themes_key",
        [("dark", "emerald_dark"), ("light", "light"), ("bp", "bp")],
    )
    def test_matches_plotly_figure_themes(self, preset_id, themes_key):
        """Dash tokens agree with py_visualize.themes (React `dark` is emerald_dark)."""
        t = tp.DASHBOARD_PRESETS[preset_id]["tokens"]
        c = THEMES[themes_key]["colors"]
        assert t["background"] == c["paper"]
        assert t["surface"] == c["background"]
        assert t["on_surface"] == c["text"]
        assert t["chart_grid"] == c["grid"]
        assert t["primary"] == c["accent"]

    def test_generated_css_is_in_sync(self):
        css = (ASSETS / "theme_presets.css").read_text(encoding="utf-8")
        assert css == tp.render_preset_css(), (
            "assets/theme_presets.css is stale; run " "python -m py_visualize.dash.theme_presets"
        )

    def test_generated_css_covers_every_preset(self):
        css = tp.render_preset_css()
        for pid in tp.DASHBOARD_PRESETS:
            assert f"html[data-theme-preset='{pid}'] body" in css

    def test_no_hex_colours_in_preset_js(self):
        js = (ASSETS / "theme_presets.js").read_text(encoding="utf-8")
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", js)


class TestPresetHelpers:
    def test_unknown_preset_falls_back_to_dark_with_warning(self):
        with pytest.warns(UserWarning, match="Unknown dashboard preset"):
            preset = tp.get_preset("nonexistent")
        assert preset is tp.DASHBOARD_PRESETS["dark"]

    def test_legacy_theme_mapping(self):
        assert tp.preset_to_legacy_theme("dark") == "emerald_dark"
        assert tp.preset_to_legacy_theme("light") == "light"
        assert tp.preset_to_legacy_theme("bp") == "light"

    def test_preset_colors_have_legacy_keys(self):
        legacy_keys = set(DASHBOARD_THEMES["emerald_dark"]["colors"])
        assert legacy_keys <= set(tp.get_preset_colors("light"))

    def test_apply_preset_to_figure_uses_chart_tokens(self):
        go = pytest.importorskip("plotly.graph_objects")
        fig = tp.apply_preset_to_figure(go.Figure(), "bp")
        tokens = tp.DASHBOARD_PRESETS["bp"]["tokens"]
        assert fig.layout.paper_bgcolor == tokens["background"]
        assert fig.layout.plot_bgcolor == tokens["surface"]
        assert fig.layout.font.color == tokens["chart_text"]
        assert fig.layout.xaxis.gridcolor == tokens["chart_grid"]

    def test_client_payload_is_json_serialisable(self):
        payload = tp.get_client_preset_payload()
        assert set(payload) == {"dark", "light", "bp"}
        json.dumps(payload)


class TestThemeSystemResolution:
    def test_default_is_legacy(self, monkeypatch):
        monkeypatch.delenv(tp.THEME_SYSTEM_ENV_VAR, raising=False)
        assert tp.resolve_theme_system(None) == "legacy"

    def test_env_var_selects_presets(self, monkeypatch):
        monkeypatch.setenv(tp.THEME_SYSTEM_ENV_VAR, "presets")
        assert tp.resolve_theme_system(None) == "presets"

    def test_argument_wins_over_env_var(self, monkeypatch):
        monkeypatch.setenv(tp.THEME_SYSTEM_ENV_VAR, "presets")
        assert tp.resolve_theme_system("legacy") == "legacy"

    def test_invalid_value_raises(self, monkeypatch):
        monkeypatch.delenv(tp.THEME_SYSTEM_ENV_VAR, raising=False)
        with pytest.raises(ValueError, match="Unknown theme_system"):
            tp.resolve_theme_system("neon")


class TestLegacyRollback:
    def test_legacy_theme_colors_unchanged_from_snapshot(self):
        snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        current = {k: dict(v["colors"]) for k, v in DASHBOARD_THEMES.items()}
        assert current == snapshot

    def test_legacy_theme_names_unchanged(self):
        assert list(DASHBOARD_THEMES) == ["emerald_dark", "light"]

    def test_default_layout_equals_explicit_legacy(
        self, monkeypatch, sample_outputs, sample_coefficients, sample_stats
    ):
        monkeypatch.delenv(tp.THEME_SYSTEM_ENV_VAR, raising=False)
        default = _build(sample_outputs, sample_coefficients, sample_stats)
        legacy = _build(sample_outputs, sample_coefficients, sample_stats, theme_system="legacy")
        assert json.dumps(default.layout.to_plotly_json(), sort_keys=True, default=str) == (
            json.dumps(legacy.layout.to_plotly_json(), sort_keys=True, default=str)
        )

    def test_legacy_layout_has_toggle_and_no_preset_components(
        self, monkeypatch, sample_outputs, sample_coefficients, sample_stats
    ):
        monkeypatch.delenv(tp.THEME_SYSTEM_ENV_VAR, raising=False)
        app = _build(sample_outputs, sample_coefficients, sample_stats)
        ids = _layout_ids(app.layout)
        assert "theme-toggle" in ids
        assert "theme-store" in ids
        assert not ids & {"preset-select", "preset-store", "preset-tokens"}


class TestPresetsMode:
    def test_presets_layout_swaps_toggle_for_selector(
        self, sample_outputs, sample_coefficients, sample_stats
    ):
        app = _build(sample_outputs, sample_coefficients, sample_stats, theme_system="presets")
        ids = _layout_ids(app.layout)
        assert {"preset-select", "preset-store", "preset-tokens", "theme-store"} <= ids
        assert "theme-toggle" not in ids

    def test_env_var_enables_presets(
        self, monkeypatch, sample_outputs, sample_coefficients, sample_stats
    ):
        monkeypatch.setenv(tp.THEME_SYSTEM_ENV_VAR, "presets")
        app = _build(sample_outputs, sample_coefficients, sample_stats)
        assert "preset-select" in _layout_ids(app.layout)

    def test_selector_offers_exactly_the_react_presets(
        self, sample_outputs, sample_coefficients, sample_stats
    ):
        app = _build(sample_outputs, sample_coefficients, sample_stats, theme_system="presets")
        found = {}

        def walk(c):
            if getattr(c, "id", None) == "preset-select":
                found["options"] = c.options
            ch = getattr(c, "children", None)
            if isinstance(ch, (list, tuple)):
                for x in ch:
                    walk(x)
            elif ch is not None and hasattr(ch, "to_plotly_json"):
                walk(ch)

        walk(app.layout)
        assert [o["value"] for o in found["options"]] == ["dark", "light", "bp"]
        assert any("pending confirmation" in o["label"] for o in found["options"])

    def test_no_warnings_building_either_mode(
        self, sample_outputs, sample_coefficients, sample_stats
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for mode in ("legacy", "presets"):
                _build(sample_outputs, sample_coefficients, sample_stats, theme_system=mode)
