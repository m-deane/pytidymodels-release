"""MCP tools forward the public parameters their libraries actually take."""

import inspect
import json

import pandas as pd
import pytest

pytest.importorskip("fastmcp")

from py_mcp.tools.optimize import optimize_inputs as optimize_tool  # noqa: E402
from py_mcp.tools.sensitivity import sensitivity_run  # noqa: E402
from py_optimize.desirability import optimize_desirability  # noqa: E402
from py_optimize.nested import optimize_shared  # noqa: E402
from py_optimize.optimize import optimize_path  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_sensitivity import SUPPORTED_METHODS, sensitivity  # noqa: E402
from py_workflows import workflow  # noqa: E402
from test_mcp.conftest import make_mock_ctx  # noqa: E402

# Names the optimize tool has to accept. ``_score_fn`` stays private.
# ``fit``, ``new_data`` and ``decision_vars`` are the tool's model_id / JSON
# arguments, so they are not repeated here.
_PATH_FORWARDED = {
    "objective",
    "reduce",
    "target",
    "constraints",
    "fixed",
    "method",
    "n_starts",
    "max_evals",
    "seed",
    "group",
    "expected_signs",
    "scorer",
    "roll_forward",
    "quantile",
    "alpha",
    "conf_level",
    "history",
}

_SENSITIVITY_FORWARDED = {
    "method",
    "variables",
    "target",
    "perturb",
    "n_repeats",
    "sample_size",
    "exclude_deterministic",
    "history_buffer",
    "exclude_features",
    "random_state",
    "n_jobs",
    "caveats",
}

# Deliberate omission from this workstream. The test names them so a later
# change can see the gap. It does not require a tool for either one.
_UNCOVERED_OPTIMIZE = ("optimize_desirability", "optimize_shared")


@pytest.mark.mcp
def test_optimize_tool_accepts_every_path_parameter():
    accepted = set(inspect.signature(optimize_tool).parameters)
    missing = sorted(_PATH_FORWARDED - accepted)
    assert missing == []
    library = set(inspect.signature(optimize_path).parameters)
    assert _PATH_FORWARDED <= library


@pytest.mark.mcp
def test_sensitivity_run_accepts_the_dispatcher_parameters():
    accepted = set(inspect.signature(sensitivity_run).parameters)
    missing = sorted(_SENSITIVITY_FORWARDED - accepted)
    assert missing == []
    library = set(inspect.signature(sensitivity).parameters)
    assert _SENSITIVITY_FORWARDED <= library
    text = inspect.getdoc(sensitivity_run) or ""
    absent = [name for name in sorted(SUPPORTED_METHODS) if name not in text]
    assert absent == []


@pytest.mark.mcp
def test_desirability_and_shared_have_no_tool_yet():
    import py_mcp.tools.optimize as tools

    exported = {name for name in dir(tools) if name.startswith("optimize")}
    for entry in _UNCOVERED_OPTIMIZE:
        assert entry not in exported
    assert callable(optimize_desirability) and callable(optimize_shared)


@pytest.mark.mcp
def test_path_forwards_group_and_history_only_when_set(monkeypatch):
    seen = {}

    def _capture(fit, new_data, decision_vars, **kwargs):
        seen["kwargs"] = kwargs
        from py_optimize.result import OptimizeResult, empty_sign_check

        return OptimizeResult(
            best_inputs={"x": 1.0},
            predicted=1.0,
            baseline_predicted=1.0,
            improvement=0.0,
            history=pd.DataFrame({"eval": [0], "x": [1.0], "predicted": [1.0]}),
            n_evals=1,
            converged=True,
            method="differential_evolution",
            warnings=[],
            sign_check=empty_sign_check(),
        )

    monkeypatch.setattr("py_mcp.tools.optimize.run_optimize_path", _capture)
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    ctx = make_mock_ctx()
    model_id = ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn")
    history = json.dumps([{"y": 0.0, "x": 0.0}, {"y": 1.0, "x": 1.0}])
    optimize_tool(
        ctx,
        model_id=model_id,
        decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
        new_data=json.dumps([{"x": 1}, {"x": 2}]),
        group="north",
        history=history,
        roll_forward=True,
        method="differential_evolution",
        seed=1,
    )
    assert seen["kwargs"]["group"] == "north"
    assert list(seen["kwargs"]["history"]["y"]) == [0.0, 1.0]

    seen.clear()
    optimize_tool(
        ctx,
        model_id=model_id,
        decision_vars=json.dumps({"x": {"low": 0, "high": 5}}),
        new_data=json.dumps([{"x": 1}, {"x": 2}]),
        method="differential_evolution",
        seed=1,
    )
    assert "history" not in seen["kwargs"]
    assert "group" not in seen["kwargs"]


@pytest.mark.mcp
def test_sensitivity_run_forwards_the_new_parameters(monkeypatch):
    seen = {}

    def _capture(fit, data, method, variables, perturb, target, method_kwargs):
        seen["method"] = method
        seen["kwargs"] = method_kwargs

        class _Result:
            method = "h_statistic"
            perturb = "baked"
            metadata = {"caveats_scanned": True}
            scores = pd.DataFrame({"feature": ["x"], "importance": [1.0]})
            curves = pd.DataFrame()

        return _Result()

    monkeypatch.setattr("py_mcp.tools.sensitivity._run_sensitivity", _capture)
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    ctx = make_mock_ctx()
    model_id = ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn")
    dataset_id = ctx.lifespan_context.datasets.register(frame, name="rows")
    sensitivity_run(
        ctx,
        model_id=model_id,
        method="h_statistic",
        dataset_id=dataset_id,
        history_buffer=json.dumps([{"x": 0.0, "y": 0.0}]),
        exclude_features="date",
        random_state=7,
        n_jobs=1,
        caveats=False,
    )
    assert seen["method"] == "h_statistic"
    assert seen["kwargs"]["random_state"] == 7
    assert seen["kwargs"]["n_jobs"] == 1
    assert seen["kwargs"]["caveats"] is False
    assert seen["kwargs"]["exclude_features"] == ["date"]
    assert list(seen["kwargs"]["history_buffer"]["x"]) == [0.0]


@pytest.mark.mcp
def test_history_buffer_refuses_a_sparse_expansion():
    from py_mcp.errors import MCPToolError
    from py_mcp.tools.sensitivity import _history_frame

    rows = [{f"c{i}": 1} for i in range(500)]
    with pytest.raises(MCPToolError, match="columns"):
        _history_frame(json.dumps(rows))

    dense = [{str(i): 1 for i in range(390)} for _ in range(520)]
    with pytest.raises(MCPToolError, match="cells"):
        _history_frame(json.dumps(dense))

    wide = [{f"c{i}": 1 for i in range(401)}]
    with pytest.raises(MCPToolError, match="columns"):
        _history_frame(json.dumps(wide))

    kept = _history_frame(json.dumps([{"x": 1, "y": 2}, {"x": 3, "y": 4}]))
    assert list(kept["x"]) == [1, 3]

    from py_mcp.tools.optimize import _new_data_rows

    with pytest.raises(MCPToolError, match="cells"):
        _new_data_rows(json.dumps(rows), "history")
