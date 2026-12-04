"""Pins for helpers that exist twice across the nine submodules.

SW9 can refactor later. These tests fail if a pin moves: import identity,
theme colors, the cleaner, the XGBoost rename, the vintage decisions, the
two partial-dependence grids, or the two fact sheets.
"""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from sklearn.linear_model import LinearRegression

from py_backtest.vintage_utils import validate_vintage_data
from py_core.numeric_clean import clean_numeric_frame
from py_interpret.fact_sheet import shap_fact_sheet
from py_interpret.partial_effects import _brute_partial_dependence
from py_interpret.shap_engine import ShapEngine
from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names
from py_sensitivity.engines.pdp import _pdp_curve_for_column
from py_signals.utils.validation import _validate_vintage_integrity
from py_skills_ai.hooks.pit_leak import blank_after_as_of, check
from py_story.analysis.relationships import RelationshipAnalyzer
from py_story.visualizations.themes import apply_theme as story_apply_theme
from py_visualize.dash.components.plots import apply_theme as dash_apply_theme
from py_visualize.fact_sheet import chart_fact_sheet
from py_visualize.themes import apply_theme as theme_apply_theme

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/reviews/2026-12-submodule-consolidation-report.md"
SCRIPT = ROOT / "scripts/analysis/submodule_overlap.py"


class _Spec:
    model_type = "boost_tree"
    engine = "xgboost"


class _Fit:
    spec = _Spec()


def _analyzer() -> RelationshipAnalyzer:
    return RelationshipAnalyzer(_Fit(), pd.DataFrame({"y": [1.0]}), "y")


def _verdict(fn) -> str:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - record the type the library raises
        return type(exc).__name__
    return "accept"


def test_apply_theme_import_paths_and_colors():
    assert story_apply_theme is theme_apply_theme
    assert dash_apply_theme is not theme_apply_theme
    assert theme_apply_theme.__module__ == "py_visualize.themes"
    assert dash_apply_theme.__module__ == "py_visualize.dash.components.plots"

    corporate = theme_apply_theme(
        go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])]),
        "corporate",
    )
    assert corporate.layout.paper_bgcolor == "#f8f9fa"
    assert corporate.layout.plot_bgcolor == "#ffffff"
    themed_dark = theme_apply_theme(go.Figure(), "dark")
    assert themed_dark.layout.paper_bgcolor == "#34495e"
    assert themed_dark.layout.plot_bgcolor == "#2c3e50"

    dashed = dash_apply_theme(go.Figure(), "corporate")
    assert dashed.layout.paper_bgcolor == "#1e293b"
    assert dashed.layout.plot_bgcolor == "#1e293b"
    assert dash_apply_theme(go.Figure(), "dark").layout.paper_bgcolor == "#1e293b"
    assert dash_apply_theme(go.Figure(), "light").layout.paper_bgcolor == "#f8fafc"
    with pytest.raises(TypeError, match="custom_colors"):
        dash_apply_theme(go.Figure(), "light", custom_colors={"paper": "#010203"})


def test_cleaner_matches_and_rename_differs():
    frame = pd.DataFrame(
        {
            "ok": [1.5, 2.0, None],
            "boxed": ["[1.5210751E2]", "[0.5]", "3"],
            "arr": [[0.25], [1], [2]],
            "text": ["keep", "me", "please"],
        }
    )
    left = ShapEngine._clean_numeric_data(frame.copy())
    right = _analyzer()._clean_numeric_data(frame.copy())
    pd.testing.assert_frame_equal(left, right)
    assert left["boxed"].iloc[0] == pytest.approx(152.10751)
    assert left["arr"].iloc[0] == pytest.approx(0.25)
    assert left["text"].iloc[0] == "keep"
    assert ShapEngine._clean_numeric_data.__module__ == "py_interpret.shap_engine"
    assert RelationshipAnalyzer._clean_numeric_data.__module__ == "py_story.analysis.relationships"


def test_clean_numeric_frame_is_the_shared_body():
    """Both private cleaners delegate to one function and warn on direct use."""
    frame = pd.DataFrame(
        {
            "ok": [1.5, 2.0, None],
            "boxed": ["[1.5210751E2]", "[0.5]", "3"],
            "arr": [[0.25], [1], [2]],
            "text": ["keep", "me", "please"],
        }
    )
    shared = clean_numeric_frame(frame.copy())
    with pytest.warns(DeprecationWarning, match="clean_numeric_frame"):
        left = ShapEngine._clean_numeric_data(frame.copy())
    with pytest.warns(DeprecationWarning, match="clean_numeric_frame"):
        right = _analyzer()._clean_numeric_data(frame.copy())
    pd.testing.assert_frame_equal(shared, left)
    pd.testing.assert_frame_equal(shared, right)
    assert shared["boxed"].iloc[0] == pytest.approx(152.10751)
    assert shared["arr"].iloc[0] == pytest.approx(0.25)
    assert shared["text"].iloc[0] == "keep"
    assert "clean_numeric_frame" in inspect.getsource(ShapEngine._clean_numeric_data)
    assert "clean_numeric_frame" in inspect.getsource(RelationshipAnalyzer._clean_numeric_data)
    assert clean_numeric_frame.__module__ == "py_core.numeric_clean"

    names = pd.DataFrame({"grp[T.mid age]": [1.0], "plain": [2.0]})
    renamed = list(_analyzer()._apply_engine_column_renaming(names.copy()).columns)
    assert renamed == ["grp_T.mid age_", "plain"]
    assert sanitize_feature_names(list(names.columns)) == ["grp_T_mid_age_", "plain"]


def test_vintage_predicates_disagree():
    after = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10"]),
            "as_of_date": pd.to_datetime(["2024-01-15"]),
        }
    )
    before = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10"]),
            "as_of_date": pd.to_datetime(["2024-01-05"]),
        }
    )
    same_day = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10 15:00"]),
            "as_of_date": pd.to_datetime(["2024-01-10 09:00"]),
        }
    )

    def backtest(data):
        return _verdict(lambda: validate_vintage_data(data, "as_of_date", date_column="date"))

    def signals(data):
        return _verdict(lambda: _validate_vintage_integrity(data, "date", "as_of_date"))

    assert backtest(after) == "accept"
    assert signals(after) == "VintageIntegrityError"
    assert backtest(before) == "ValueError"
    assert signals(before) == "accept"
    assert backtest(same_day) == "ValueError"
    assert signals(same_day) == "accept"


def test_pit_leak_refuses_a_future_revision_and_synthesises_rows():
    future = check({"role": "predictor", "as_of": "2024-01-10", "revision_date": "2024-01-15"})
    past = check({"role": "predictor", "as_of": "2024-01-15", "revision_date": "2024-01-10"})
    random_fold = check({"split": "random", "dated": True})
    assert future["allow"] is False
    assert "after the as-of date" in future["reason"]
    assert past["allow"] is True
    assert random_fold["allow"] is False

    src = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "y": [1.0, 2.0]})
    blanked = blank_after_as_of(src, "2024-01-01")
    assert list(blanked.columns) == ["as_of_date", "date", "y"]
    assert len(blanked) == 4
    assert int(blanked["y"].isna().sum()) == 3
    kept = blanked.loc[blanked["y"].notna(), "y"]
    assert float(kept.iloc[0]) == pytest.approx(1.017279, abs=1e-5)


def test_partial_dependence_grids_differ():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 40), rng.normal(8, 0.2, 10)])
    matrix = pd.DataFrame({"x": x, "z": rng.normal(size=len(x))})
    target = 3 * matrix["x"] + matrix["z"]
    model = LinearRegression().fit(matrix, target)
    grid_i, y_i = _brute_partial_dependence(model, matrix, "x", 5)
    grid_s, y_s = _pdp_curve_for_column(model, matrix, "x", 5, True)
    assert grid_i == pytest.approx([-1.139579, 1.219754, 3.579087, 5.93842, 8.297753], abs=1e-5)
    assert grid_s == pytest.approx([-2.325031, -0.516183, 0.170195, 1.238628, 8.392052], abs=1e-5)
    assert not np.allclose(grid_i, grid_s)
    assert not np.allclose(np.mean(y_i), 0, atol=1e-6)
    assert np.allclose(np.mean(y_s), 0, atol=1e-8)


def test_fact_sheets_answer_different_questions():
    shap_df = pd.DataFrame(
        {
            "observation_id": [0, 0, 1, 1],
            "variable": ["a", "b", "a", "b"],
            "shap_value": [1.0, -0.5, 1.0, -0.5],
            "feature_value": [1.0, 2.0, 2.0, 1.0],
            "base_value": [0.0, 0.0, 0.0, 0.0],
            "prediction": [0.5, 0.5, 0.5, 0.5],
        }
    )
    sheet = shap_fact_sheet(shap_df, top_n=2)
    assert sorted(sheet) == [
        "additivity",
        "base_value",
        "features",
        "n_features",
        "n_observations",
    ]
    assert sheet["features"][0]["feature"] == "a"
    assert sheet["features"][0]["mean_abs_shap"] == pytest.approx(1.0)

    outputs = pd.DataFrame(
        {
            "split": ["train", "train", "train", "test"],
            "residual": [1.0, -1.0, 0.0, 5.0],
            "actual": [1, 2, 3, 4],
            "fitted": [0, 3, 3, -1],
        }
    )
    chart = chart_fact_sheet("residuals", outputs, split="train")
    assert "alt_text" in chart
    assert "features" not in chart
    assert chart["n"] == 3
    assert chart["mean"] == pytest.approx(0.0)
    assert chart["acf_lag1"] == pytest.approx(-0.5)
    assert chart["durbin_watson"] == pytest.approx(2.5)
    assert shap_fact_sheet.__module__ == "py_interpret.fact_sheet"
    assert chart_fact_sheet.__module__ == "py_visualize.fact_sheet"


def test_import_time_cycle_is_still_at_module_level():
    themes = ast.parse((ROOT / "py_story/visualizations/themes.py").read_text(encoding="utf-8"))
    theme_imports = [
        node.module for node in themes.body if isinstance(node, ast.ImportFrom) and node.module
    ]
    assert "py_visualize.themes" in theme_imports

    callback = ast.parse(
        (ROOT / "py_visualize/dash/callbacks/model_comparison_cb.py").read_text(encoding="utf-8")
    )
    story_imports = []
    for node in callback.body:
        body = node.body if isinstance(node, ast.Try) else [node]
        for item in body:
            if isinstance(item, ast.ImportFrom) and item.module:
                story_imports.append(item.module)
    assert "py_story" in story_imports
    assert "py_story.visualizations" in story_imports


def test_architecture_cycle_check_stops_at_workflowsets():
    tree = ast.parse(
        (ROOT / "tests/test_architecture/test_dependencies.py").read_text(encoding="utf-8")
    )
    found = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "modules_to_test":
                found = [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)]
    assert found is not None
    assert found[-1] == "py_workflowsets"
    assert "py_story" not in found
    assert "py_visualize" not in found


def test_report_fence_matches_a_fresh_script_run():
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 60, elapsed
    fresh = json.loads(proc.stdout)
    report = REPORT.read_text(encoding="utf-8")
    start = report.index("```json\n") + len("```json\n")
    end = report.index("\n```", start)
    assert json.loads(report[start:end]) == fresh
