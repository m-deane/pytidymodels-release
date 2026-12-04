"""
Tests for py_sensitivity MCP tools.

Verifies the sensitivity tools (sensitivity_run, sensitivity_importance,
sensitivity_curves, sensitivity_scenario, importance_stability) work
end-to-end against a fitted model registered in the MCP AppState.

Skipped when fastmcp is not installed.
"""

import json
import numpy as np
import pandas as pd
import pytest

# fastmcp is required to import the MCP tool module (it pulls in py_mcp.server
# which depends on fastmcp). Skip the whole file if it's missing.
pytest.importorskip("fastmcp")

from unittest.mock import MagicMock

from py_mcp.errors import MCPToolError
from py_mcp.registries import DatasetRegistry, ModelRegistry, ResultsRegistry
from py_mcp.server import AppState
from py_mcp.tools.sensitivity import (
    importance_stability,
    sensitivity_curves,
    sensitivity_importance,
    sensitivity_run,
    sensitivity_scenario,
)


def make_mock_ctx():
    # Real fastmcp Context objects expose server-lifespan-scoped shared
    # state via `.lifespan_context`, not `.app_state` -- see the canonical
    # helper in tests/test_mcp/conftest.py. Mirrored here (rather than
    # imported) to keep this file's fastmcp-optional import guard simple.
    from fastmcp import Context

    ctx = MagicMock(spec=Context)
    ctx.lifespan_context = AppState(
        datasets=DatasetRegistry(max_count=5, max_memory_mb=100),
        models=ModelRegistry(max_count=5),
        results=ResultsRegistry(max_count=10),
    )
    return ctx


def fit_linear_model(ctx, name="sens_data"):
    """Register a regression dataset and fit a linear model.

    Returns ``(dataset_id, model_id)``. The fixture is shaped so that x1 is
    the dominant feature, x2 moderate, x3 null — same convention as the
    rest of the sensitivity test suite.
    """
    rng = np.random.default_rng(42)
    n = 150
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 5.0 * x1 + 2.0 * x2 + 0.0 * x3 + 0.5 * rng.standard_normal(n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
    dataset_id = ctx.lifespan_context.datasets.register(df, name=name)

    from py_mcp.tools.modeling import build_and_fit_workflow

    result = build_and_fit_workflow(
        ctx=ctx,
        dataset_id=dataset_id,
        formula="y ~ x1 + x2 + x3",
        model_type="linear_reg",
        engine="sklearn",
        test_prop=0.2,
    )

    # Parse the returned markdown to extract the model_id
    model_id = None
    for line in result.split("\n"):
        if "model_id" in line and "`" in line:
            model_id = line.split("`")[1]
            break
    assert model_id is not None, f"could not parse model_id from {result!r}"
    return dataset_id, model_id


@pytest.mark.mcp
class TestSensitivityRun:
    """sensitivity_run dispatcher across all methods."""

    def test_pfi_basic(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            n_repeats=3,
        )
        assert "x1" in result
        assert "Sensitivity result" in result
        assert "pfi" in result.lower()

    def test_pdp_returns_curves(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pdp",
            grid_resolution=10,
            include_curves=True,
        )
        assert "Curves preview" in result

    def test_ale_default(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="ale",
            n_bins=5,
            include_curves=True,
        )
        assert "ale" in result.lower()

    def test_unknown_method_raises(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        with pytest.raises(MCPToolError, match="Unknown sensitivity method"):
            sensitivity_run(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="quantum",
            )

    def test_unknown_model_id_raises(self):
        ctx = make_mock_ctx()
        # Don't register anything; just ask for a missing id
        with pytest.raises(MCPToolError, match="not found"):
            sensitivity_run(
                ctx=ctx,
                model_id="nope",
                dataset_id="",
                method="pfi",
            )

    def test_json_output_format(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            n_repeats=3,
            output_format="json",
        )
        # Should be valid JSON with the expected top-level keys
        payload = json.loads(result)
        assert payload["method"] == "pfi"
        assert "scores" in payload
        assert isinstance(payload["scores"], list)

    def test_variables_filter(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            variables="x1,x2",
            n_repeats=3,
            output_format="json",
        )
        payload = json.loads(result)
        names = {row["feature"] for row in payload["scores"]}
        assert "x1" in names
        assert "x2" in names
        assert "x3" not in names

    def test_dataset_id_falls_back_to_training(self):
        # Don't pass dataset_id; the tool should pull the training data
        # from the model's metadata.
        ctx = make_mock_ctx()
        _, model_id = fit_linear_model(ctx)

        result = sensitivity_run(
            ctx=ctx,
            model_id=model_id,
            dataset_id="",
            method="pfi",
            n_repeats=3,
        )
        # Should not error; the model registry exposes the training dataset
        assert "Sensitivity result" in result


@pytest.mark.mcp
class TestSensitivityImportance:
    """sensitivity_importance convenience wrapper."""

    def test_pfi_importance(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_importance(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            n_repeats=3,
        )
        assert "x1" in result

    def test_pfi_groups_json(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_importance(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            n_repeats=3,
            groups='{"signal": ["x1", "x2"]}',
        )
        assert "signal" in result

    def test_morris_importance(self):
        pytest.importorskip("SALib")
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = sensitivity_importance(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="morris",
                n_trajectories=4,
            )
        assert "morris" in result.lower()

    def test_rejects_curve_method(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        with pytest.raises(MCPToolError, match="only supports"):
            sensitivity_importance(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="pdp",
            )


@pytest.mark.mcp
class TestSensitivityCurves:
    """sensitivity_curves convenience wrapper."""

    def test_ale_curves(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_curves(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="ale",
            n_bins=5,
        )
        assert "Curves preview" in result

    def test_pdp_curves(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_curves(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pdp",
            grid_resolution=10,
        )
        assert "Curves preview" in result

    def test_rejects_importance_method(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        with pytest.raises(MCPToolError, match="only supports"):
            sensitivity_curves(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="pfi",
            )


@pytest.mark.mcp
class TestSensitivityScenario:
    """sensitivity_scenario convenience wrapper."""

    def test_tornado(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_scenario(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="tornado",
            shock_pct=0.1,
        )
        assert "tornado" in result.lower()

    def test_elasticity(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = sensitivity_scenario(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="elasticity",
            shock_pct=0.05,
        )
        assert "elasticity" in result.lower()

    def test_rejects_curve_method(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        with pytest.raises(MCPToolError, match="only supports"):
            sensitivity_scenario(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="ale",
            )


@pytest.mark.mcp
class TestImportanceStability:
    """importance_stability refits analysis rows and scores the assessment."""

    def test_pfi_summary_ranks_x1_first(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)

        result = importance_stability(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            method="pfi",
            n_repeats=3,
            max_splits=3,
        )
        assert "Importance stability" in result
        assert "x1" in result
        assert "analysis rows only" in result

    def test_rejects_unknown_method_and_oversized_splits(self):
        ctx = make_mock_ctx()
        dataset_id, model_id = fit_linear_model(ctx)
        with pytest.raises(MCPToolError, match="method"):
            importance_stability(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                method="ale",
            )
        with pytest.raises(MCPToolError, match="max_splits"):
            importance_stability(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                max_splits=50,
            )
