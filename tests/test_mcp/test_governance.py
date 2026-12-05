"""R-L01 / R-L02 / R-L03 / R-L07: MCP governance tools."""

import numpy as np
import pandas as pd
import pytest

# py_mcp.tools.* import fastmcp (optional [mcp] extra) at module level.
pytest.importorskip("fastmcp")

from py_backtest import create_vintage_data
from py_mcp.tools.governance import (
    compare_models_diebold_mariano,
    generate_storyset,
    plot_grouped_forecast_summary,
    run_vintage_backtest,
)
from py_mcp.tools.modeling import build_and_fit_workflow
from py_parsnip import linear_reg
from py_workflows import Workflow

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


@pytest.mark.mcp
def test_run_vintage_backtest_returns_fold_table():
    ctx = make_mock_ctx()
    n = 80
    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "x1": rng.normal(0, 1, n),
            "y": np.linspace(0, 4, n) + rng.normal(0, 0.2, n),
        }
    )
    vintage = create_vintage_data(
        base, date_column="date", n_revisions=2, revision_std=0.01, seed=0
    )
    did = ctx.lifespan_context.datasets.register(vintage, name="vintage")
    result = run_vintage_backtest(
        ctx,
        dataset_id=did,
        formula="y ~ x1",
        model_type="linear_reg",
        engine="sklearn",
        date_col="date",
        as_of_col="as_of_date",
        initial="21 days",
        assess="7 days",
    )
    assert "Vintage backtest" in result
    assert "rmse" in result.lower()


@pytest.mark.mcp
def test_compare_models_diebold_mariano_two_fits():
    ctx = make_mock_ctx()
    n = 80
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    did = ctx.lifespan_context.datasets.register(df, name="dm")
    a = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1", model_type="linear_reg", engine="sklearn"
    )
    b = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )

    def _id(text):
        for line in text.splitlines():
            if "model_id" in line and "`" in line:
                return line.split("`")[1]
        raise AssertionError(text)

    out = compare_models_diebold_mariano(ctx, model_id_a=_id(a), model_id_b=_id(b))
    assert "Diebold-Mariano" in out
    assert "p=" in out


def _model_id(text):
    for line in text.splitlines():
        if "model_id" in line and "`" in line:
            return line.split("`")[1]
    raise AssertionError(text)


def _paired_residuals(ctx, id_a, id_b):
    """Test-split errors only: the tool never pools training residuals."""
    out_a, _, _ = ctx.lifespan_context.models.get(id_a).extract_outputs()
    out_b, _, _ = ctx.lifespan_context.models.get(id_b).extract_outputs()
    out_a = out_a[out_a["split"] == "test"]
    out_b = out_b[out_b["split"] == "test"]
    e1 = (out_a["actuals"] - out_a["fitted"]).astype(float).to_numpy()
    e2 = (out_b["actuals"] - out_b["fitted"]).astype(float).to_numpy()
    return e1, e2


@pytest.mark.mcp
def test_diebold_mariano_p_value_matches_dm_test():
    """The printed p-value is py_yardstick.dm_test, including when metric is mae."""
    import re

    from py_yardstick.forecast_eval import dm_test

    ctx = make_mock_ctx()
    n = 80
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    did = ctx.lifespan_context.datasets.register(df, name="dm-lib")
    a = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1", model_type="linear_reg", engine="sklearn"
    )
    b = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )
    id_a, id_b = _model_id(a), _model_id(b)
    e1, e2 = _paired_residuals(ctx, id_a, id_b)

    out = compare_models_diebold_mariano(ctx, model_id_a=id_a, model_id_b=id_b, metric="rmse")
    printed = float(re.search(r"p=([0-9.]+|nan)", out).group(1))
    expected = float(
        dm_test(e1, e2, h=1, loss="squared").set_index("metric").loc["p_value", "value"]
    )
    assert printed == pytest.approx(expected, abs=5e-5)

    out_mae = compare_models_diebold_mariano(ctx, model_id_a=id_a, model_id_b=id_b, metric="mae")
    printed_mae = float(re.search(r"p=([0-9.]+|nan)", out_mae).group(1))
    expected_mae = float(
        dm_test(e1, e2, h=1, loss="absolute").set_index("metric").loc["p_value", "value"]
    )
    assert printed_mae == pytest.approx(expected_mae, abs=5e-5)


@pytest.mark.mcp
def test_diebold_mariano_rejects_a_large_horizon():
    ctx = make_mock_ctx()
    n = 80
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    did = ctx.lifespan_context.datasets.register(df, name="dm-h")
    a = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1", model_type="linear_reg", engine="sklearn"
    )
    b = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )
    from py_mcp.errors import MCPToolError

    with pytest.raises(MCPToolError, match="1 to 24"):
        compare_models_diebold_mariano(ctx, model_id_a=_model_id(a), model_id_b=_model_id(b), h=25)


@pytest.mark.mcp
def test_plot_grouped_forecast_summary_nested():
    ctx = make_mock_ctx()
    frames = []
    rng = np.random.default_rng(2)
    for g, intercept in (("A", 0.0), ("B", 5.0)):
        n = 40
        x = rng.normal(0, 1, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                    "group": g,
                    "x1": x,
                    "y": intercept + 1.5 * x + rng.normal(0, 0.2, n),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    fit = (
        Workflow()
        .add_formula("y ~ x1")
        .add_model(linear_reg())
        .fit_nested(df, group_col="group", min_group_size=10)
    )
    mid = ctx.lifespan_context.models.register(fit, model_type="linear_reg", engine="sklearn")
    result = plot_grouped_forecast_summary(ctx, model_id=mid)
    # str (no kaleido) or [text, Image] (kaleido installed); never base64 text
    text = result if isinstance(result, str) else result[0]
    assert "Nested fit" in text
    assert "group" in text.lower()
    assert "base64" not in text


@pytest.mark.mcp
def test_generate_storyset_compares_two_models():
    ctx = make_mock_ctx()
    n = 60
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    did = ctx.lifespan_context.datasets.register(df, name="story")
    a = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1", model_type="linear_reg", engine="sklearn"
    )
    b = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )

    def _id(text):
        for line in text.splitlines():
            if "model_id" in line and "`" in line:
                return line.split("`")[1]
        raise AssertionError(text)

    out = generate_storyset(ctx, model_ids=[_id(a), _id(b)], dataset_id=did, target_col="y")
    assert "StorySet" in out or "importance" in out.lower()


@pytest.mark.mcp
def test_generate_storyset_raises_when_comparison_fails(monkeypatch):
    """A failed comparison raises MCPToolError."""

    def _boom(self, *args, **kwargs):
        raise RuntimeError("comparison broke")

    monkeypatch.setattr("py_story.story.StorySet.compare_importance", _boom)
    monkeypatch.setattr(
        "py_story.story.StorySet.generate_consensus_story", lambda self, *a, **k: "consensus"
    )
    ctx = make_mock_ctx()
    n = 40
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    did = ctx.lifespan_context.datasets.register(df, name="story-fail")
    a = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1", model_type="linear_reg", engine="sklearn"
    )
    b = build_and_fit_workflow(
        ctx, dataset_id=did, formula="y ~ x1 + x2", model_type="linear_reg", engine="sklearn"
    )
    from py_mcp.errors import MCPToolError

    with pytest.raises(MCPToolError, match="compare_importance failed"):
        generate_storyset(
            ctx, model_ids=[_model_id(a), _model_id(b)], dataset_id=did, target_col="y"
        )
