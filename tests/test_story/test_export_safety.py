"""HTML escaping, sensitivity notes, and the JSON story record.

The HTML assertions call the report builders with a feature name and a
narrative that contain markup. The JSON assertions use a tiny linear fit
so the record is produced by the same path a caller would use.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from py_story import ModelStory
from py_story.export.html_report import (
    _create_feature_stories_html,
    _create_importance_table,
    _create_recommendations_html,
    _format_narrative_to_html,
)


def test_narrative_html_escapes_markup():
    html = _format_narrative_to_html("RMSE < 0.5.\n\n<script>alert(1)</script>")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "RMSE &lt; 0.5." in html


def test_bullet_text_is_escaped_inside_the_list_item():
    html = _format_narrative_to_html("- price < 3\n- promo")
    assert "<li>price &lt; 3</li>" in html
    assert "<script>" not in html


def test_feature_story_html_escapes_the_name_and_the_body():
    html = _create_feature_stories_html({"a<b>": "price < 3\n\n<img src=x onerror=alert(1)>"})
    assert "<img" not in html
    assert 'data-feature="a&lt;b&gt;"' in html
    assert "<!--" not in html


def test_importance_table_escapes_the_feature_and_ignores_a_bogus_class():
    frame = pd.DataFrame(
        {
            "feature": ["x<script>"],
            "importance": [0.5],
            "rank": [1],
            "importance_category": ['critical" onclick="alert(1)'],
        }
    )
    html = _create_importance_table(frame)
    assert "<script>" not in html
    assert "onclick" not in html
    assert "x&lt;script&gt;" in html
    assert 'class="legend moderate"' in html


def test_recommendations_escape_names_and_sensitivity_notes():
    html = _create_recommendations_html(
        ["a<script>"],
        ["a<script>", "b_lag"],
        sensitivity_notes=[
            {
                "method": "pfi",
                "code": "small_sample",
                "message": "Only 8 rows <script>alert(1)</script>",
            }
        ],
    )
    assert "<script>" not in html
    assert "Only 8 rows &lt;script&gt;" in html
    assert "pfi:" in html


def test_sensitivity_caveats_names_a_small_sample():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.1, 0.2, 0.4]})
    story = ModelStory(fit=object(), data=data, target_col="y")
    notes = story.sensitivity_caveats()
    assert any(note["method"] == "pfi" and note["code"] == "small_sample" for note in notes)
    assert all("message" in note for note in notes)


def test_json_report_roundtrips_the_story_record(tmp_path):
    pytest.importorskip("sklearn")
    from py_parsnip import linear_reg
    from py_story.export import generate_json_report, story_to_dict
    from py_workflows import workflow

    rng_rows = 40
    frame = pd.DataFrame(
        {
            "x": [float(i) for i in range(rng_rows)],
            "y": [2.0 * i + 1.0 for i in range(rng_rows)],
        }
    )
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    story = ModelStory(fit, frame, "y")
    payload = story_to_dict(story, include_summary=False, include_feature_stories=False)
    assert payload["target"] == "y"
    assert payload["n_rows"] == rng_rows
    assert any(row["feature"] == "x" for row in payload["importance"])
    assert any(note["code"] == "small_sample" for note in payload["sensitivity_caveats"])

    path = generate_json_report(
        story,
        str(tmp_path / "story.json"),
        include_summary=False,
        include_feature_stories=False,
    )
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    assert loaded["target"] == "y"
    method_path = story.export_json(
        str(tmp_path / "via_method.json"),
        include_summary=False,
        include_feature_stories=False,
    )
    assert method_path == str(tmp_path / "via_method.json")
    assert json.loads(Path(method_path).read_text(encoding="utf-8"))["target"] == "y"
