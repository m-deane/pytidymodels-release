"""estimate_treatment_effect's meta-learner path runs inside the killable worker.

The meta-learner CI refits the learner on every bootstrap resample, so the MCP
tool must apply COMPUTATION_TIMEOUT_SECONDS like the tuning tools do.
"""

import dataclasses
import json
import numpy as np
import pandas as pd
import pytest

from py_mcp import config as mcp_config
from py_mcp.errors import MCPToolError
from test_mcp.conftest import make_mock_ctx


def _override_settings(monkeypatch, **changes):
    monkeypatch.setattr(mcp_config, "settings", dataclasses.replace(mcp_config.settings, **changes))


def _ctx_with_causal(n=3000, seed=1):
    ctx = make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=5, max_results=10)
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-x1)))
    y = 2.0 * t + 1.5 * x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    did = ctx.lifespan_context.datasets.register(
        pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2}), name="causal"
    )
    return ctx, did


@pytest.mark.mcp
def test_meta_learner_bootstrap_is_cut_off_by_the_timeout(monkeypatch):
    from py_mcp.tools.causal import estimate_treatment_effect

    _override_settings(monkeypatch, computation_timeout_seconds=1)
    ctx, did = _ctx_with_causal()
    with pytest.raises(MCPToolError, match="TIMEOUT"):
        estimate_treatment_effect(ctx, did, "y", "t", ["x1", "x2"], method="x-learner")


@pytest.mark.mcp
def test_meta_learner_result_shape_is_unchanged_under_the_worker(monkeypatch):
    from py_mcp.tools.causal import estimate_treatment_effect

    _override_settings(monkeypatch, computation_timeout_seconds=600)
    ctx, did = _ctx_with_causal(n=600)
    out = json.loads(
        estimate_treatment_effect(ctx, did, "y", "t", ["x1", "x2"], method="t-learner")
    )
    assert out["method"] == "t-learner"
    assert abs(out["ate"] - 2.0) < 0.5
    lo, hi = out["ci_95"]
    assert lo < out["ate"] < hi
    assert out["n_used"] == 600
    assert out["assumptions"]["ok"] is True
