"""Review item #7: the MCP Diebold-Mariano tool uses test-split rows only.

It used to pair every extract_outputs() residual in row order, so training
residuals (in-sample, favouring the model that overfits) entered the test.
"""

import re

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastmcp")

from py_mcp.errors import MCPToolError
from py_mcp.tools.governance import compare_models_diebold_mariano
from py_mcp.tools.modeling import build_and_fit_workflow
from py_parsnip import linear_reg
from py_workflows import Workflow
from py_yardstick.forecast_eval import dm_test

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx

pytestmark = pytest.mark.mcp


def _ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


def _model_id(text):
    for line in text.splitlines():
        if "model_id" in line and "`" in line:
            return line.split("`")[1]
    raise AssertionError(text)


def _frame(n=100, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    df["y"] = 2.0 * df["x1"] + rng.normal(0, 1, n)
    return df


def _two_fits(ctx, df, test_prop=0.2):
    did = ctx.lifespan_context.datasets.register(df, name="dm-split")
    ids = []
    for formula in ("y ~ x1", "y ~ x1 + x2"):
        out = build_and_fit_workflow(
            ctx,
            dataset_id=did,
            formula=formula,
            model_type="linear_reg",
            engine="sklearn",
            date_column="date",
            test_prop=test_prop,
        )
        ids.append(_model_id(out))
    return ids


def _test_errors(ctx, model_id):
    out, _, _ = ctx.lifespan_context.models.get(model_id).extract_outputs()
    test = out[out["split"] == "test"]
    return (test["actuals"] - test["fitted"]).astype(float).to_numpy()


def test_dm_uses_only_test_rows():
    ctx = _ctx()
    df = _frame()
    id_a, id_b = _two_fits(ctx, df)
    out = compare_models_diebold_mariano(ctx, model_id_a=id_a, model_id_b=id_b)
    n = int(re.search(r"n=(\d+)", out).group(1))
    assert n == 20  # 20% of 100 rows, not all 100
    assert "test" in out
    expected = dm_test(_test_errors(ctx, id_a), _test_errors(ctx, id_b), h=1, loss="squared")
    p_expected = float(expected.set_index("metric").loc["p_value", "value"])
    p_printed = float(re.search(r"p=([0-9.]+)", out).group(1))
    assert p_printed == pytest.approx(p_expected, abs=5e-6)


def test_dm_refuses_a_fit_without_test_rows():
    ctx = _ctx()
    df = _frame()
    fits = [
        Workflow().add_formula(f).add_model(linear_reg()).fit(df) for f in ("y ~ x1", "y ~ x1 + x2")
    ]
    ids = [
        ctx.lifespan_context.models.register(f, model_type="linear_reg", engine="sklearn")
        for f in fits
    ]
    with pytest.raises(MCPToolError, match="no test-split predictions"):
        compare_models_diebold_mariano(ctx, model_id_a=ids[0], model_id_b=ids[1])


def test_dm_refuses_too_few_test_pairs():
    ctx = _ctx()
    id_a, id_b = _two_fits(ctx, _frame(n=30), test_prop=0.2)  # 6 test rows
    with pytest.raises(MCPToolError, match="Not enough paired test rows"):
        compare_models_diebold_mariano(ctx, model_id_a=id_a, model_id_b=id_b)


def test_dm_refuses_models_scored_on_different_dates():
    ctx = _ctx()
    df = _frame(n=120)
    fit_a = Workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(df.iloc[:80])
    fit_a = fit_a.evaluate(df.iloc[80:100])
    fit_b = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(df.iloc[:80])
    fit_b = fit_b.evaluate(df.iloc[100:120])
    ids = [
        ctx.lifespan_context.models.register(f, model_type="linear_reg", engine="sklearn")
        for f in (fit_a, fit_b)
    ]
    with pytest.raises(MCPToolError, match="different test rows"):
        compare_models_diebold_mariano(ctx, model_id_a=ids[0], model_id_b=ids[1])


def test_dm_nested_needs_a_group_and_pairs_within_it():
    ctx = _ctx()
    frames = []
    for g, seed in (("A", 4), ("B", 5)):
        frames.append(_frame(n=100, seed=seed).assign(g=g))
    df = pd.concat(frames, ignore_index=True)
    train = df.groupby("g", group_keys=False).apply(lambda d: d.iloc[:80])
    test = df.groupby("g", group_keys=False).apply(lambda d: d.iloc[80:])
    ids = []
    for formula in ("y ~ x1", "y ~ x1 + x2"):
        nf = (
            Workflow()
            .add_formula(formula)
            .add_model(linear_reg())
            .fit_nested(train, group_col="g", min_group_size=10)
            .evaluate(test)
        )
        ids.append(
            ctx.lifespan_context.models.register(nf, model_type="linear_reg", engine="sklearn")
        )
    with pytest.raises(MCPToolError, match="choose a group"):
        compare_models_diebold_mariano(ctx, model_id_a=ids[0], model_id_b=ids[1])
    out = compare_models_diebold_mariano(ctx, model_id_a=ids[0], model_id_b=ids[1], group="B")
    assert int(re.search(r"n=(\d+)", out).group(1)) == 20
    assert "group=B" in out
