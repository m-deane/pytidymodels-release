"""Tests for ModelCard unified model documentation."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_mlflow.model_card import ModelCard

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "category": np.random.choice(["A", "B", "C"], n),
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def small_data():
    """Small dataset to trigger the small-data limitation."""
    return pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "y": [2, 4, 6, 8, 10],
        }
    )


@pytest.fixture
def data_with_missing():
    """Dataset containing missing values."""
    return pd.DataFrame(
        {
            "x1": [1, 2, np.nan, 4],
            "x2": [np.nan, 2, 3, 4],
            "y": [1, 2, 3, 4],
        }
    )


@pytest.fixture
def model_fit(sample_data):
    """Create a real fitted model."""
    from py_parsnip import linear_reg

    spec = linear_reg()
    fit = spec.fit(sample_data, "y ~ x1 + x2")
    return fit


@pytest.fixture
def workflow_fit(sample_data):
    """Create a real fitted workflow."""
    from py_workflows import workflow
    from py_parsnip import linear_reg

    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    return wf.fit(sample_data)


@pytest.fixture
def nested_workflow_fit():
    """Create a real nested workflow fit."""
    from py_workflows import workflow
    from py_parsnip import linear_reg

    np.random.seed(42)
    n = 100
    data = pd.DataFrame(
        {
            "group": np.repeat(["A", "B"], n // 2),
            "x1": np.random.randn(n),
            "y": np.random.randn(n),
        }
    )
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    return wf.fit_nested(data, group_col="group")


@pytest.fixture
def data_profile(sample_data):
    """Create a DataProfile from the sample data."""
    from py_recipes.profiling import DataProfile

    return DataProfile(sample_data)


# ---------------------------------------------------------------------------
# Constructor tests
# ---------------------------------------------------------------------------


class TestFromModelFit:
    def test_basic_construction(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        assert isinstance(card, ModelCard)

    def test_model_details_populated(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        d = card.to_dict()
        assert d["model_details"]["model_type"] == "linear_reg"
        assert d["model_details"]["engine"] == "sklearn"
        assert d["model_details"]["mode"] == "regression"

    def test_with_data(self, model_fit, sample_data):
        card = ModelCard.from_model_fit(model_fit, data=sample_data)
        d = card.to_dict()
        assert d["training_data"]["row_count"] == 200
        assert d["training_data"]["column_count"] == 5
        assert "date_range" in d["training_data"]

    def test_with_profile(self, model_fit, sample_data, data_profile):
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        d = card.to_dict()
        assert "data_profile" in d
        assert d["data_profile"]["summary"]["n_rows"] == 200

    def test_evaluation_extracted(self, model_fit, sample_data):
        fit = model_fit.evaluate(sample_data)
        card = ModelCard.from_model_fit(fit, data=sample_data)
        d = card.to_dict()
        # Should have some metrics from extract_outputs
        assert "evaluation" in d

    def test_custom_title(self, model_fit):
        card = ModelCard.from_model_fit(model_fit, title="My Custom Model")
        assert card.to_dict()["title"] == "My Custom Model"


class TestFromWorkflowFit:
    def test_basic_construction(self, workflow_fit):
        card = ModelCard.from_workflow_fit(workflow_fit)
        d = card.to_dict()
        assert d["model_details"]["pipeline_type"] == "WorkflowFit"
        assert d["model_details"]["model_type"] == "linear_reg"

    def test_with_data(self, workflow_fit, sample_data):
        card = ModelCard.from_workflow_fit(workflow_fit, data=sample_data)
        d = card.to_dict()
        assert d["training_data"]["row_count"] == 200

    def test_formula_recorded(self, workflow_fit):
        card = ModelCard.from_workflow_fit(workflow_fit)
        d = card.to_dict()
        assert d["model_details"].get("formula") == "y ~ x1 + x2"


class TestFromNestedWorkflowFit:
    def test_basic_construction(self, nested_workflow_fit):
        card = ModelCard.from_workflow_fit(nested_workflow_fit)
        d = card.to_dict()
        assert d["model_details"]["pipeline_type"] == "NestedWorkflowFit"
        assert d["model_details"]["number_of_groups"] == 2
        assert d["model_details"]["group_column"] == "group"

    def test_model_details_from_inner(self, nested_workflow_fit):
        card = ModelCard.from_workflow_fit(nested_workflow_fit)
        d = card.to_dict()
        assert d["model_details"]["model_type"] == "linear_reg"


# ---------------------------------------------------------------------------
# Output format tests
# ---------------------------------------------------------------------------


class TestToMarkdown:
    def test_returns_string(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        md = card.to_markdown()
        assert isinstance(md, str)

    def test_contains_sections(self, model_fit, sample_data):
        card = ModelCard.from_model_fit(model_fit, data=sample_data)
        md = card.to_markdown()
        assert "# Model Card" in md
        assert "## Model Details" in md
        assert "## Intended Use" in md
        assert "## Training Data" in md
        assert "## Evaluation" in md
        assert "## Ethical Considerations" in md
        assert "## Limitations" in md

    def test_contains_model_info(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        md = card.to_markdown()
        assert "linear_reg" in md
        assert "sklearn" in md
        assert "regression" in md


class TestToHtml:
    def test_returns_html_document(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        html = card.to_html()
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html
        assert "<h1>" in html

    def test_contains_styling(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        html = card.to_html()
        assert "<style>" in html

    def test_contains_model_info(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        html = card.to_html()
        assert "linear_reg" in html


class TestToDict:
    def test_json_serializable(self, model_fit, sample_data, data_profile):
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        card.add_section("Test Section", "Some content")
        d = card.to_dict()
        # Must be JSON-serializable
        serialized = json.dumps(d, default=str)
        assert isinstance(serialized, str)

    def test_all_keys_present(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        d = card.to_dict()
        expected_keys = {
            "title",
            "created_at",
            "model_details",
            "intended_use",
            "training_data",
            "evaluation",
            "ethical_considerations",
            "limitations",
            "custom_sections",
        }
        assert expected_keys.issubset(set(d.keys()))


# ---------------------------------------------------------------------------
# Custom sections
# ---------------------------------------------------------------------------


class TestAddSection:
    def test_add_single_section(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        card.add_section("Changelog", "v1.0 - Initial release")
        md = card.to_markdown()
        assert "## Changelog" in md
        assert "v1.0 - Initial release" in md

    def test_add_multiple_sections(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        card.add_section("Section A", "Content A")
        card.add_section("Section B", "Content B")
        d = card.to_dict()
        assert len(d["custom_sections"]) == 2
        assert d["custom_sections"][0]["title"] == "Section A"
        assert d["custom_sections"][1]["title"] == "Section B"

    def test_chaining(self, model_fit):
        card = ModelCard.from_model_fit(model_fit).add_section("A", "a").add_section("B", "b")
        assert len(card.to_dict()["custom_sections"]) == 2


# ---------------------------------------------------------------------------
# Save / Load round-trip
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_save_markdown(self, model_fit, sample_data):
        card = ModelCard.from_model_fit(model_fit, data=sample_data)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = card.save(Path(tmpdir) / "card.md")
            assert path.exists()
            content = path.read_text()
            assert "# Model Card" in content

    def test_save_html(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = card.save(Path(tmpdir) / "card.html")
            assert path.exists()
            content = path.read_text()
            assert "<!DOCTYPE html>" in content

    def test_save_json(self, model_fit, sample_data):
        card = ModelCard.from_model_fit(model_fit, data=sample_data)
        card.add_section("Extra", "details")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = card.save(Path(tmpdir) / "card.json")
            assert path.exists()
            data = json.loads(path.read_text())
            assert data["title"] == "Model Card"
            assert data["model_details"]["model_type"] == "linear_reg"

    def test_json_roundtrip(self, model_fit, sample_data, data_profile):
        original = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        original.add_section("Notes", "Some note")
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "card.json"
            original.save(json_path)
            loaded = ModelCard.load(json_path)

        orig_d = original.to_dict()
        load_d = loaded.to_dict()
        assert orig_d["title"] == load_d["title"]
        assert orig_d["model_details"] == load_d["model_details"]
        assert orig_d["training_data"] == load_d["training_data"]
        assert orig_d["limitations"] == load_d["limitations"]
        assert len(load_d["custom_sections"]) == 1
        assert load_d["custom_sections"][0]["title"] == "Notes"

    def test_load_non_json_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "card.md"
            path.write_text("# hello")
            with pytest.raises(ValueError, match="Can only load from .json"):
                ModelCard.load(path)

    def test_save_creates_parent_dirs(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = Path(tmpdir) / "a" / "b" / "card.md"
            path = card.save(nested)
            assert path.exists()


# ---------------------------------------------------------------------------
# Data profile integration
# ---------------------------------------------------------------------------


class TestDataProfile:
    def test_with_data_profile_object(self, model_fit, sample_data, data_profile):
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        d = card.to_dict()
        assert "data_profile" in d
        assert d["data_profile"]["summary"]["n_rows"] == 200
        assert d["data_profile"]["summary"]["n_cols"] == 5

    def test_warnings_included(self, model_fit, sample_data, data_profile):
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        d = card.to_dict()
        # warnings is a list (may be empty for clean data)
        assert isinstance(d["data_profile"]["warnings"], list)

    def test_without_profile(self, model_fit, sample_data):
        card = ModelCard.from_model_fit(model_fit, data=sample_data)
        d = card.to_dict()
        assert "data_profile" not in d

    def test_profile_as_dict(self, model_fit, sample_data):
        profile_dict = {"summary": {"n_rows": 100, "n_cols": 5}, "warnings": []}
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=profile_dict)
        d = card.to_dict()
        assert d["data_profile"]["summary"]["n_rows"] == 100

    def test_markdown_includes_profile(self, model_fit, sample_data, data_profile):
        card = ModelCard.from_model_fit(model_fit, data=sample_data, profile=data_profile)
        md = card.to_markdown()
        assert "## Data Profile" in md

    def test_raw_dict_summary_missing_n_rows_does_not_crash(self, model_fit):
        """Regression: a raw profile dict with a non-empty 'summary' that omits
        'n_rows'/'n_cols' used to hit `f"{'N/A':,}"`, which raises
        `ValueError: Cannot specify ',' with 's'` (str is incompatible with the
        ',' thousands-separator format spec)."""
        card = ModelCard(title="Test")
        card._populate_data_profile({"summary": {"other_key": 1}})
        md = card.to_markdown()
        assert "**Rows:** N/A" in md
        assert "**Columns:** N/A" in md


# ---------------------------------------------------------------------------
# Limitations auto-detection
# ---------------------------------------------------------------------------


class TestLimitations:
    def test_small_data_warning(self, model_fit, small_data):
        card = ModelCard.from_model_fit(model_fit, data=small_data)
        d = card.to_dict()
        assert any("5 rows" in lim for lim in d["limitations"])

    def test_missing_data_warning(self, model_fit, data_with_missing):
        card = ModelCard.from_model_fit(model_fit, data=data_with_missing)
        d = card.to_dict()
        assert any("missing values" in lim for lim in d["limitations"])

    def test_no_categorical_warning(self, model_fit):
        numeric_only = pd.DataFrame(
            {
                "x1": [1, 2, 3],
                "x2": [4, 5, 6],
                "y": [7, 8, 9],
            }
        )
        card = ModelCard.from_model_fit(model_fit, data=numeric_only)
        d = card.to_dict()
        assert any("No categorical" in lim for lim in d["limitations"])


# ---------------------------------------------------------------------------
# Intended use inference
# ---------------------------------------------------------------------------


class TestIntendedUse:
    def test_regression_inferred(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        d = card.to_dict()
        assert "regression" in d["intended_use"]["primary_use"].lower()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_card(self):
        card = ModelCard()
        md = card.to_markdown()
        assert "# Model Card" in md
        d = card.to_dict()
        assert d["title"] == "Model Card"

    def test_no_data_no_profile(self, model_fit):
        card = ModelCard.from_model_fit(model_fit)
        d = card.to_dict()
        assert d["training_data"] == {}
        assert "data_profile" not in d

    def test_hyperparameters_recorded(self):
        from py_parsnip import rand_forest

        spec = rand_forest(trees=100, min_n=5).set_mode("regression")
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": np.random.randn(50),
                "y": np.random.randn(50),
            }
        )
        fit = spec.fit(data, "y ~ x")
        card = ModelCard.from_model_fit(fit)
        d = card.to_dict()
        hp = d["model_details"].get("hyperparameters", {})
        assert hp.get("trees") == 100 or hp.get("n_estimators") == 100
