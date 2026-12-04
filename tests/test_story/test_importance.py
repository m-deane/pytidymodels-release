"""
Tests for importance analysis module.
"""

import warnings

import pytest
import pandas as pd
import numpy as np
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_recipes import recipe
from py_story.analysis.importance import ImportanceAnalyzer, analyze_importance


@pytest.fixture
def sample_data():
    """Create sample regression data."""
    np.random.seed(42)
    n = 200

    df = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "x3": np.random.randn(n),
            "x4": np.random.randn(n),
            "x5": np.random.randn(n),
        }
    )

    # y depends strongly on x1, moderately on x2, weakly on x3
    df["y"] = 2.5 * df["x1"] + 1.0 * df["x2"] + 0.2 * df["x3"] + np.random.randn(n) * 0.5

    return df


@pytest.fixture
def linear_fit(sample_data):
    """Fit linear regression model."""
    spec = linear_reg()
    fit = spec.fit(sample_data, "y ~ x1 + x2 + x3 + x4 + x5")
    return fit


@pytest.fixture
def workflow_fit(sample_data):
    """Fit workflow with recipe."""
    rec = recipe().step_normalize()
    spec = linear_reg()
    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(sample_data)
    return fit


class TestImportanceAnalyzer:
    """Tests for ImportanceAnalyzer class."""

    def test_init(self, linear_fit, sample_data):
        """Test analyzer initialization."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")

        assert analyzer.fit is linear_fit
        assert analyzer.data is sample_data
        assert analyzer.target_col == "y"
        assert analyzer._shap_importance is None
        assert analyzer._coefficient_importance is None

    def test_analyze_shap_auto(self, linear_fit, sample_data):
        """Test SHAP importance analysis."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")
        importance = analyzer.analyze(method="auto", top_n=5)

        # Check structure
        assert isinstance(importance, pd.DataFrame)
        assert len(importance) == 5  # top_n
        assert "feature" in importance.columns
        assert "importance" in importance.columns
        assert "rank" in importance.columns
        assert "importance_category" in importance.columns

        # Check ranking
        assert importance["rank"].tolist() == [1, 2, 3, 4, 5]

        # Check categories exist
        assert importance["importance_category"].isin(["critical", "moderate", "minor"]).all()

        # Check x1 is most important (highest coefficient)
        top_feature = importance.iloc[0]["feature"]
        assert top_feature == "x1"

    def test_analyze_coefficients(self, linear_fit, sample_data):
        """Test coefficient-based importance."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")
        importance = analyzer.analyze(method="coefficients")

        # Check structure
        assert "coefficient" in importance.columns
        assert "coefficient_abs" in importance.columns

        # x1 should have highest absolute coefficient
        assert importance.iloc[0]["feature"] == "x1"
        assert importance.iloc[0]["coefficient_abs"] > 2.0  # True coef is 2.5

    def test_importance_categories(self, linear_fit, sample_data):
        """Test importance categorization."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")
        importance = analyzer.analyze(method="coefficients")

        # Top 20% should be critical
        critical = importance[importance["importance_category"] == "critical"]
        assert len(critical) >= 1

        # Should have all three categories
        categories = importance["importance_category"].unique()
        assert len(categories) >= 2  # At least critical and moderate

    def test_top_n_filtering(self, linear_fit, sample_data):
        """Test top_n filtering."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")

        # Top 3
        importance = analyzer.analyze(method="coefficients", top_n=3)
        assert len(importance) == 3

        # All features
        importance_all = analyzer.analyze(method="coefficients", top_n=None)
        assert len(importance_all) == 5  # x1, x2, x3, x4, x5

    def test_workflow_fit(self, workflow_fit, sample_data):
        """Test with WorkflowFit."""
        analyzer = ImportanceAnalyzer(workflow_fit, sample_data, "y")
        importance = analyzer.analyze(method="auto", top_n=5)

        # Should work with workflows
        assert isinstance(importance, pd.DataFrame)
        assert len(importance) <= 5


class TestAnalyzeImportanceFunction:
    """Tests for convenience function."""

    def test_analyze_importance(self, linear_fit, sample_data):
        """Test analyze_importance convenience function."""
        importance = analyze_importance(
            linear_fit, sample_data, "y", method="coefficients", top_n=3
        )

        assert isinstance(importance, pd.DataFrame)
        assert len(importance) == 3
        assert "feature" in importance.columns
        assert "importance" in importance.columns

    def test_auto_method_selection(self, linear_fit, sample_data):
        """Test auto method selection."""
        importance = analyze_importance(linear_fit, sample_data, "y", method="auto")

        # Should default to SHAP or coefficients
        assert isinstance(importance, pd.DataFrame)
        assert len(importance) > 0


class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_method(self, linear_fit, sample_data):
        """Test invalid method raises error."""
        analyzer = ImportanceAnalyzer(linear_fit, sample_data, "y")

        with pytest.raises(ValueError, match="Unknown method"):
            analyzer.analyze(method="invalid_method")

    def test_tree_model_coefficients_uses_native_importance(self, sample_data):
        """Test that tree models use native feature importances via coefficients method."""
        # Fit tree model (returns feature importances, not statistical coefficients)
        spec = rand_forest().set_mode("regression")
        fit = spec.fit(sample_data, "y ~ x1 + x2 + x3")

        analyzer = ImportanceAnalyzer(fit, sample_data, "y")

        # Should succeed and return importance values (not raise)
        result = analyzer.analyze(method="coefficients")
        assert len(result) > 0
        assert "importance" in result.columns
        assert "feature" in result.columns


@pytest.fixture
def panel_data():
    """Two-group panel where each group is driven by a different predictor.

    Deliberately mirrors the confirmed bug repro: group A's target is driven
    by x1 (coefficient ~5), group B's by x2 (coefficient ~5), so a
    per-group-unaware importance table that fails to collapse the 'group'
    column would surface each feature twice with very different values.
    """
    np.random.seed(0)
    n = 60
    df = pd.DataFrame(
        {
            "group": ["A"] * (n // 2) + ["B"] * (n // 2),
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
        }
    )
    df["y"] = np.where(
        df["group"] == "A",
        df["x1"] * 5 + np.random.randn(n) * 0.1,
        df["x2"] * 5 + np.random.randn(n) * 0.1,
    )
    return df


@pytest.fixture
def nested_linear_fit(panel_data):
    """NestedWorkflowFit (linear_reg) fit per group on panel_data."""
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wf.fit_nested(panel_data, group_col="group")


class TestNestedWorkflowFitImportance:
    """Regression tests: ImportanceAnalyzer must collapse NestedWorkflowFit's
    per-group coefficient rows into one row per feature instead of leaving
    each feature duplicated once per group.
    """

    def test_analyze_coefficients_one_row_per_feature(self, nested_linear_fit, panel_data):
        """A 2-feature model fit over 2 groups must report exactly 2 features,
        not 4 (one per group)."""
        analyzer = ImportanceAnalyzer(nested_linear_fit, panel_data, "y")
        importance = analyzer.analyze(method="coefficients")

        assert len(importance) == 2
        assert sorted(importance["feature"].tolist()) == ["x1", "x2"]
        # No feature name should repeat.
        assert importance["feature"].is_unique

    def test_analyze_shap_one_row_per_feature(self, nested_linear_fit, panel_data):
        """The SHAP path merges coefficient info via _add_coefficients(); that
        merge must not fan out into duplicate rows for multi-group features."""
        pytest.importorskip("shap")
        analyzer = ImportanceAnalyzer(nested_linear_fit, panel_data, "y")
        importance = analyzer.analyze(method="shap")

        assert len(importance) == 2
        assert importance["feature"].is_unique

    def test_executive_summary_predictor_count_and_key_drivers(self, nested_linear_fit, panel_data):
        """generate_executive_summary() must report the true predictor count
        (2) and must not list the same feature twice under KEY DRIVERS."""
        from py_story import ModelStory

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            story = ModelStory(nested_linear_fit, panel_data, target_col="y")
            summary = story.generate_executive_summary()

        assert "2 predictor variables" in summary
        assert "4 predictor variables" not in summary

        key_drivers_section = summary.split("KEY DRIVERS:")[1].split("\n\n")[0]
        assert key_drivers_section.count("x1:") == 1
        assert key_drivers_section.count("x2:") == 1

    def test_add_coefficients_no_fanout_on_grouped_merge(self):
        """Unit-level check on _add_coefficients(): merging a 2-group-stacked
        coefficients frame onto a 2-row importance frame must stay 2 rows,
        not fan out to 4 via the merge's one-to-many join."""

        class _FakeGroupedFit:
            def extract_outputs(self):
                coeffs = pd.DataFrame(
                    {
                        "group": ["A", "A", "A", "B", "B", "B"],
                        "variable": ["Intercept", "x1", "x2", "Intercept", "x1", "x2"],
                        "coefficient": [0.0, 5.02, 0.01, 0.0, 0.02, 5.01],
                    }
                )
                return None, coeffs, None

        analyzer = ImportanceAnalyzer(_FakeGroupedFit(), pd.DataFrame(), "y")
        importance_df = pd.DataFrame({"feature": ["x1", "x2"], "shap_importance": [2.1, 2.1]})
        result = analyzer._add_coefficients(importance_df)

        assert len(result) == 2
        assert result["feature"].is_unique
        # coefficient_abs uses mean-of-abs across groups, not abs-of-mean, so
        # a feature that is large in one group and near-zero in the other
        # keeps a meaningfully large importance rather than cancelling out.
        x1_row = result[result["feature"] == "x1"].iloc[0]
        assert x1_row["coefficient_abs"] == pytest.approx((5.02 + 0.02) / 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
