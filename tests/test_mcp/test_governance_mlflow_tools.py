"""MCP tools generate_model_card / detect_data_drift (need the [mlflow] extra).

Skipped cleanly when mlflow is absent: ``py_mlflow`` imports mlflow at package
import time, so neither the model card nor the drift function is reachable
without it.
"""

import numpy as np
import pandas as pd
import pytest

from py_mcp.errors import MCPToolError
from py_mcp.tools.governance import detect_data_drift, generate_model_card
from py_mcp.tools.modeling import build_and_fit_workflow

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def _ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


def _df(n=200, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"x1": rng.normal(shift, 1, n), "x2": rng.normal(0, 1, n), "y": rng.normal(0, 1, n)}
    )


@pytest.mark.mcp
def test_tools_error_cleanly_without_mlflow():
    try:
        import mlflow  # noqa: F401
    except ImportError:
        ctx = _ctx()
        did = ctx.lifespan_context.datasets.register(_df(), name="a")
        with pytest.raises(MCPToolError, match="mlflow is not installed"):
            detect_data_drift(ctx, did, did)
    else:
        pytest.skip("mlflow installed; covered by the functional tests")


@pytest.mark.mcp
def test_detect_data_drift_flags_shifted_feature():
    pytest.importorskip("mlflow")
    ctx = _ctx()
    ref = ctx.lifespan_context.datasets.register(_df(), name="ref")
    cur = ctx.lifespan_context.datasets.register(_df(shift=3.0, seed=1), name="cur")
    out = detect_data_drift(ctx, ref, cur)
    assert "drifted features: x1" in out.replace("drifted features: x1, ", "drifted features: x1")


@pytest.mark.mcp
def test_detect_data_drift_rejects_bad_method():
    pytest.importorskip("mlflow")
    ctx = _ctx()
    did = ctx.lifespan_context.datasets.register(_df(), name="a")
    with pytest.raises(MCPToolError):
        detect_data_drift(ctx, did, did, method="bogus")


@pytest.mark.mcp
def test_generate_model_card_markdown():
    pytest.importorskip("mlflow")
    ctx = _ctx()
    did = ctx.lifespan_context.datasets.register(_df(), name="train")
    res = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )
    model_id = [w for w in str(res).split() if w.startswith("model_")]
    model_id = (
        model_id[0].strip("`,.:") if model_id else list(ctx.lifespan_context.models._store)[0]
    )
    out = generate_model_card(ctx, model_id, dataset_id=did, title="Card T")
    assert out.startswith("# Card T")
    assert "## Model Details" in out
