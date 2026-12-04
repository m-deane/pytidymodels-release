"""R15 MCP tools for in-memory workflow templates."""

import pytest

pytest.importorskip("fastmcp")

from py_mcp.tools.workflowsets import (  # noqa: E402
    create_workflow_from_template,
    list_workflow_templates,
)
from test_mcp.conftest import make_mock_ctx


@pytest.mark.mcp
def test_list_and_create_core_tabular_template():
    ctx = make_mock_ctx()
    listing = list_workflow_templates(ctx)
    assert "core_tabular" in listing
    assert "hybrid_ts" in listing

    created = create_workflow_from_template(ctx, template_id="core_tabular", formula="y ~ .")
    assert "workflowset_id" in created
    stored = next(iter(ctx.lifespan_context.workflows.values()))
    assert stored["template_id"] == "core_tabular"
    assert stored["n_workflows"] >= 1
    assert any(
        wf.spec.model_type == "linear_reg" for wf in stored["workflowset"].workflows.values()
    )


@pytest.mark.mcp
def test_hybrid_template_requires_date_col():
    from py_mcp.errors import MCPToolError

    ctx = make_mock_ctx()
    with pytest.raises(MCPToolError, match="date_col"):
        create_workflow_from_template(ctx, template_id="hybrid_ts", formula="y ~ .")
