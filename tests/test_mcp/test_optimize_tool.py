"""MCP optimize_inputs searches a registered fit without refitting it."""

import inspect
import json

import pandas as pd
import pytest

pytest.importorskip("fastmcp")

from py_mcp.errors import MCPToolError  # noqa: E402
from py_mcp.tools.optimize import optimize_inputs  # noqa: E402
from py_optimize.result import OptimizeResult, empty_sign_check  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from test_mcp.conftest import make_mock_ctx  # noqa: E402

_SOLVER_NAMES = (
    "auto",
    "slsqp",
    "trust_constr",
    "optuna",
    "cma",
    "tree_milp",
)


def _payload(text: str) -> dict:
    start = text.index("```json") + len("```json")
    end = text.index("```", start)
    return json.loads(text[start:end])


@pytest.mark.mcp
def test_optimize_inputs_tool_returns_the_linear_bound():
    frame = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]}
    )
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    ctx = make_mock_ctx()
    model_id = ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn")

    text = optimize_inputs(
        ctx,
        model_id=model_id,
        decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
        baseline=json.dumps({"x": 1}),
        objective="maximize",
        seed=1,
    )

    body = _payload(text)
    assert body["method"] == "linprog"
    assert body["best_inputs"]["x"] == pytest.approx(5.0, abs=1e-2)
    assert body["baseline_inputs"]["x"] == pytest.approx(1.0)
    assert "Optimised inputs" in text


def _linear_ctx():
    frame = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]}
    )
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    ctx = make_mock_ctx()
    model_id = ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn")
    return ctx, model_id


def _fake_result() -> OptimizeResult:
    return OptimizeResult(
        best_inputs={"x": 1.0},
        predicted=2.0,
        baseline_predicted=2.0,
        improvement=0.0,
        history=pd.DataFrame({"eval": [0], "x": [1.0], "predicted": [2.0]}),
        n_evals=1,
        converged=True,
        method="differential_evolution",
        warnings=[],
        sign_check=empty_sign_check(),
    )


@pytest.mark.mcp
def test_optimize_inputs_exposes_quantile_alpha_conf_level_and_roll_forward():
    params = inspect.signature(optimize_inputs).parameters
    assert params["quantile"].default is None
    assert params["alpha"].default is None
    assert params["conf_level"].default is None
    assert params["roll_forward"].default is False


@pytest.mark.mcp
def test_optimize_inputs_documents_the_new_solver_names():
    text = inspect.getdoc(optimize_inputs) or ""
    missing = [name for name in _SOLVER_NAMES if name not in text]
    assert missing == []


@pytest.mark.mcp
def test_list_optimize_engines_returns_the_registry():
    from py_mcp.tools.optimize import list_optimize_engines
    from py_optimize.engines import list_engines

    text = list_optimize_engines()
    body = _payload(text)
    frame = list_engines()
    assert [row["engine"] for row in body] == list(frame["engine"].astype(str))
    assert [row["kind"] for row in body] == list(frame["kind"].astype(str))
    assert [row["extra"] for row in body] == [str(value) for value in frame["extra"]]
    assert [row["available"] for row in body] == [bool(value) for value in frame["available"]]


@pytest.mark.mcp
def test_path_search_forwards_quantile_alpha_conf_level_and_roll_forward(monkeypatch):
    seen = {}

    def _capture(fit, new_data, decision_vars, **kwargs):
        seen["fit"] = fit
        seen["new_data"] = new_data
        seen["decision_vars"] = decision_vars
        seen["kwargs"] = kwargs
        return _fake_result()

    monkeypatch.setattr("py_mcp.tools.optimize.run_optimize_path", _capture)
    ctx, model_id = _linear_ctx()
    optimize_inputs(
        ctx,
        model_id=model_id,
        decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
        new_data=json.dumps([{"x": 1}, {"x": 2}]),
        objective="quantile",
        quantile=0.1,
        alpha=0.2,
        conf_level=0.9,
        roll_forward=True,
        method="differential_evolution",
        seed=1,
    )

    assert seen["kwargs"]["objective"] == "quantile"
    assert seen["kwargs"]["quantile"] == 0.1
    assert seen["kwargs"]["alpha"] == 0.2
    assert seen["kwargs"]["conf_level"] == 0.9
    assert seen["kwargs"]["roll_forward"] is True
    assert seen["kwargs"]["method"] == "differential_evolution"
    assert "history" not in seen["kwargs"]


@pytest.mark.mcp
def test_scalar_search_refuses_path_only_risk_arguments():
    ctx, model_id = _linear_ctx()
    with pytest.raises(MCPToolError, match="new_data|horizon"):
        optimize_inputs(
            ctx,
            model_id=model_id,
            decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
            baseline=json.dumps({"x": 1}),
            objective="cvar",
            alpha=0.05,
        )
    with pytest.raises(MCPToolError, match="new_data|horizon"):
        optimize_inputs(
            ctx,
            model_id=model_id,
            decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
            baseline=json.dumps({"x": 1}),
            roll_forward=True,
        )
    with pytest.raises(MCPToolError, match="new_data|horizon"):
        optimize_inputs(
            ctx,
            model_id=model_id,
            decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
            baseline=json.dumps({"x": 1}),
            conf_level=0.9,
        )


@pytest.mark.mcp
def test_new_solver_names_reach_the_scalar_search(monkeypatch):
    seen = {}

    def _capture(*args, **kwargs):
        seen["method"] = kwargs["method"]
        return _fake_result()

    monkeypatch.setattr("py_mcp.tools.optimize.run_optimize_inputs", _capture)
    ctx, model_id = _linear_ctx()
    for method in ("slsqp", "trust_constr", "optuna", "cma", "tree_milp", "auto"):
        optimize_inputs(
            ctx,
            model_id=model_id,
            decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
            baseline=json.dumps({"x": 1}),
            method=method,
            seed=1,
        )
        assert seen["method"] == method
