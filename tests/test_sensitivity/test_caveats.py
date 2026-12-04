"""Suitability caveats: library rules and their appearance in the MCP tools."""

import json

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity_caveats


def _codes(c):
    return [x["code"] for x in c]


def _frame(n=300, corr=0.0, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = corr * a + np.sqrt(max(1 - corr**2, 0)) * rng.normal(size=n)
    return pd.DataFrame({"y": rng.normal(size=n), "a": a, "b": b, "c": rng.normal(size=n)})


def test_independent_features_no_caveats():
    assert sensitivity_caveats("pfi", _frame(), target="y") == []


def test_correlated_pair_flagged_for_pfi_and_pdp_not_ale():
    df = _frame(corr=0.95)
    pfi = sensitivity_caveats("pfi", df, target="y")
    assert _codes(pfi) == ["correlated_features"]
    assert pfi[0]["pairs"][0][:2] == ["a", "b"] and pfi[0]["pairs"][0][2] > 0.9
    assert "prefer ALE" in sensitivity_caveats("pdp", df, target="y")[0]["message"]
    assert sensitivity_caveats("ale", df, target="y") == []


def test_features_argument_restricts_the_scan():
    df = _frame(corr=0.95)
    assert sensitivity_caveats("pfi", df, features=["a", "c"], target="y") == []


def test_small_sample_and_sparse_ale_bins():
    df = _frame(n=60)
    assert "small_sample" in _codes(sensitivity_caveats("pfi", df, target="y"))
    assert "sparse_ale_bins" in _codes(sensitivity_caveats("ale", _frame(n=150), n_bins=50))
    assert "sparse_ale_bins" not in _codes(sensitivity_caveats("ale", _frame(n=300), n_bins=20))


pytest.importorskip("fastmcp")


@pytest.mark.mcp
def test_tools_surface_caveats_for_correlated_model_inputs():
    from py_mcp.tools.modeling import build_and_fit_workflow
    from py_mcp.tools.sensitivity import sensitivity_importance, sensitivity_run

    from test_mcp.conftest import make_mock_ctx

    ctx = make_mock_ctx(max_datasets=5, max_dataset_memory_mb=100, max_models=5, max_results=10)
    rng = np.random.default_rng(7)
    n = 200
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(scale=0.05, size=n)  # nearly collinear with x1
    x3 = rng.normal(size=n)
    y = 3 * x1 + x3 + rng.normal(scale=0.3, size=n)
    did = ctx.lifespan_context.datasets.register(
        pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3}), name="corr"
    )
    out = build_and_fit_workflow(
        ctx=ctx,
        dataset_id=did,
        formula="y ~ x1 + x2 + x3",
        model_type="linear_reg",
        engine="sklearn",
        test_prop=0.2,
    )
    mid = next(
        line.split("`")[1] for line in out.splitlines() if "model_id" in line and "`" in line
    )

    text = sensitivity_run(ctx, mid, method="pfi", dataset_id=did, n_repeats=3)
    assert "Caveats" in text and "correlated_features" in text

    payload = json.loads(
        sensitivity_run(ctx, mid, method="pfi", dataset_id=did, n_repeats=3, output_format="json")
    )
    assert [c["code"] for c in payload["caveats"]] == ["correlated_features"]
    assert payload["caveats"][0]["pairs"][0][:2] == ["x1", "x2"]

    importance = sensitivity_importance(ctx, mid, dataset_id=did, n_repeats=3)
    assert "correlated_features" in importance


def test_correlation_scan_keeps_top_pairs_and_counts_all():
    from py_sensitivity.caveats import MAX_CORR_PAIRS, sensitivity_caveats

    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    # 20 near-copies of one series: C(20, 2) = 190 correlated pairs
    data = pd.DataFrame({f"x{i}": base + rng.normal(0, 1e-3, 200) for i in range(20)})
    (cav,) = [c for c in sensitivity_caveats("pfi", data) if c["code"] == "correlated_features"]
    assert cav["n_pairs"] == 190
    assert len(cav["pairs"]) == MAX_CORR_PAIRS
    strengths = [p[2] for p in cav["pairs"]]
    assert strengths == sorted(strengths, reverse=True)


def test_correlation_scan_skipped_above_feature_limit():
    from py_sensitivity.caveats import MAX_CORR_FEATURES, sensitivity_caveats

    data = pd.DataFrame(
        np.random.default_rng(1).normal(size=(5, MAX_CORR_FEATURES + 1)),
        columns=[f"c{i}" for i in range(MAX_CORR_FEATURES + 1)],
    )
    codes = [c["code"] for c in sensitivity_caveats("pfi", data)]
    assert "correlation_scan_skipped" in codes
    assert "correlated_features" not in codes
