"""
Tests for MCP interpretation tools - explain_with_shap, generate_model_story.
"""

import importlib.util

import pytest
import numpy as np
import pandas as pd


from py_mcp.tools.interpretation import explain_with_shap
from py_mcp.errors import MCPToolError


from test_mcp.conftest import make_mock_ctx

# This module also covers generate_model_story, which does not need shap.
# Skip only the SHAP classes when the optional package is absent.
_requires_shap = pytest.mark.skipif(
    importlib.util.find_spec("shap") is None,
    reason="shap is not installed",
)


def _fit_model(ctx, model_type="linear_reg", engine="sklearn", name="interp_data"):
    """Register data and fit a model, return (dataset_id, model_id)."""
    np.random.seed(42)
    n = 80
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    did = ctx.lifespan_context.datasets.register(df, name=name)

    from py_mcp.tools.modeling import build_and_fit_workflow

    result = build_and_fit_workflow(
        ctx=ctx,
        dataset_id=did,
        formula="y ~ x1 + x2",
        model_type=model_type,
        engine=engine,
        test_prop=0.2,
    )

    for line in result.split("\n"):
        if "model_id" in line and "`" in line:
            model_id = line.split("`")[1]
            break

    return did, model_id


@pytest.mark.mcp
@_requires_shap
class TestExplainWithShap:
    def test_explain_basic(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
        )

        assert "SHAP" in result
        assert "x1" in result
        assert "x2" in result

    def test_explain_with_top_n(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
            top_n=1,
        )

        assert "SHAP" in result

    def test_explain_uses_training_data(self):
        """When no dataset_id given, should use training data from metadata."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        # Don't pass dataset_id - should use training data
        result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
        )

        assert "SHAP" in result

    def test_explain_invalid_model_id(self):
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            explain_with_shap(
                ctx=ctx,
                model_id="nonexistent_model",
            )

    def test_explain_no_data(self):
        """Should error when no dataset available."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        # Remove dataset from registry
        ctx.lifespan_context.datasets.remove(did)

        with pytest.raises(Exception, match="(no longer available|No dataset|not found)"):
            explain_with_shap(
                ctx=ctx,
                model_id=mid,
            )


# ---------------------------------------------------------------------------
# New tests: explain_with_shap edge cases
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_slow
@_requires_shap
class TestExplainShapTreeModel:
    """Test SHAP on a tree-based model (uses TreeExplainer)."""

    def test_explain_shap_decision_tree(self):
        """SHAP on decision_tree (sklearn) uses TreeExplainer reliably."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, model_type="decision_tree", engine="sklearn", name="shap_dt")

        result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
        )

        assert "SHAP" in result
        assert "x1" in result or "x2" in result
        # Should show feature ranking
        assert "rank" in result.lower() or "mean" in result.lower()


@pytest.mark.mcp
@pytest.mark.mcp_slow
@_requires_shap
class TestExplainShapLinearModel:
    """Test SHAP on a linear model (uses LinearExplainer)."""

    def test_explain_shap_linear_reg(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, model_type="linear_reg", engine="sklearn", name="shap_linear")

        result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
        )

        assert "SHAP" in result
        # Linear model should have both features
        assert "x1" in result
        assert "x2" in result
        assert "Feature Importance" in result


@pytest.mark.mcp
@_requires_shap
class TestExplainShapTopN:
    """Test top_n parameter limits features shown."""

    def test_top_n_limits_output(self):
        ctx = make_mock_ctx()
        # Create data with 4 features
        np.random.seed(42)
        n = 80
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "x3": np.random.randn(n),
                "x4": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="topn_data")

        from py_mcp.tools.modeling import build_and_fit_workflow

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3 + x4",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]

        # Request top 2 features only
        shap_result = explain_with_shap(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
            top_n=2,
        )

        assert "SHAP" in shap_result
        assert "Top 2 Features" in shap_result


@pytest.mark.mcp
@_requires_shap
class TestExplainShapErrorCases:
    """Test SHAP error scenarios."""

    def test_explain_shap_missing_model(self):
        """MCPToolError on nonexistent model_id."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            explain_with_shap(
                ctx=ctx,
                model_id="model_does_not_exist_abc",
            )

    def test_explain_shap_missing_dataset(self):
        """MCPToolError when dataset_id points to nothing."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        with pytest.raises(Exception, match="(not found|No dataset|no longer available)"):
            explain_with_shap(
                ctx=ctx,
                model_id=mid,
                dataset_id="dataset_does_not_exist_xyz",
            )


# ---------------------------------------------------------------------------
# New tests: generate_model_story
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestGenerateModelStory:
    """Tests for the generate_model_story tool."""

    def _fit_and_get_ids(self, ctx):
        """Shared helper: fit a model and return (dataset_id, model_id)."""
        return _fit_model(ctx, model_type="linear_reg", engine="sklearn", name="story_data")

    def test_story_importance(self):
        """generate_model_story with analyses=['importance']."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()
        did, mid = self._fit_and_get_ids(ctx)

        result = generate_model_story(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
            analyses=["importance"],
        )

        assert "Model Story" in result
        assert mid in result

    def test_story_relationships(self):
        """generate_model_story with analyses=['relationships']."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()
        did, mid = self._fit_and_get_ids(ctx)

        result = generate_model_story(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
            analyses=["relationships"],
        )

        assert "Model Story" in result

    def test_story_default_analyses(self):
        """generate_model_story with default analyses (importance + relationships)."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()
        did, mid = self._fit_and_get_ids(ctx)

        result = generate_model_story(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
        )

        assert "Model Story" in result
        assert "linear_reg" in result

    def test_story_invalid_analysis(self):
        """MCPToolError on bad analysis type."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()
        did, mid = self._fit_and_get_ids(ctx)

        with pytest.raises(MCPToolError, match="Invalid analyses"):
            generate_model_story(
                ctx=ctx,
                model_id=mid,
                dataset_id=did,
                analyses=["nonexistent_analysis_type"],
            )

    def test_story_missing_model(self):
        """MCPToolError on missing model_id."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            generate_model_story(
                ctx=ctx,
                model_id="nonexistent_model_id",
            )

    def test_story_missing_dataset(self):
        """MCPToolError when dataset no longer available and none provided."""
        from py_mcp.tools.advanced import generate_model_story

        ctx = make_mock_ctx()
        did, mid = self._fit_and_get_ids(ctx)

        # Remove dataset
        ctx.lifespan_context.datasets.remove(did)

        with pytest.raises(Exception, match="(no longer available|No dataset|not found)"):
            generate_model_story(
                ctx=ctx,
                model_id=mid,
            )


@pytest.mark.mcp
def test_explain_partial_effects_returns_pdp_columns():
    from py_mcp.tools.interpretation import explain_partial_effects

    ctx = make_mock_ctx()
    did, mid = _fit_model(ctx)
    result = explain_partial_effects(
        ctx=ctx, model_id=mid, feature="x1", grid_resolution=20, max_rows=20
    )
    assert "x1" in result
    assert "y_effect" in result
    assert "pdp" in result
    with pytest.raises(MCPToolError, match="grid_resolution"):
        explain_partial_effects(ctx=ctx, model_id=mid, grid_resolution=5)


@pytest.mark.mcp
def test_explain_partial_effects_dedupes_and_caps_names():
    from py_mcp.tools.interpretation import explain_partial_effects

    ctx = make_mock_ctx()
    _did, mid = _fit_model(ctx)
    once = explain_partial_effects(
        ctx=ctx, model_id=mid, feature="x1,x1", grid_resolution=20, max_rows=50
    )
    data_rows = [line for line in once.splitlines() if line.startswith("| x1")]
    assert len(data_rows) == 20
    too_many = ",".join(f"x{i}" for i in range(21))
    with pytest.raises(MCPToolError, match="at most 20"):
        explain_partial_effects(ctx=ctx, model_id=mid, feature=too_many)
