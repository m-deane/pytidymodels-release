"""MCP model construction must honor quantile regression mode."""

import inspect

import numpy as np
import pandas as pd
import pytest

from py_mcp.tools.model_params import build_model_spec
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.quantile_reg import quantile_reg


def test_mcp_tool_schemas_expose_quantile_mode():
    pytest.importorskip("fastmcp")
    # Optional extra: importing the tools pulls fastmcp.
    from py_mcp.tools.composition import add_model
    from py_mcp.tools.modeling import build_and_fit_workflow

    for fn in (add_model, build_and_fit_workflow):
        params = inspect.signature(fn).parameters
        assert "mode" in params
        assert "quantile_levels" in params
        assert params["quantile_levels"].default is None


def test_explicit_quantile_levels_string_sets_mode():
    spec = build_model_spec(
        quantile_reg,
        "sklearn",
        {},
        mode="quantile regression",
        quantile_levels="0.1, 0.5, 0.9",
    )
    assert spec.mode == "quantile regression"
    assert spec.args["quantile_levels"] == (0.1, 0.5, 0.9)


def test_mode_inside_model_params_is_not_a_factory_kwarg():
    spec = build_model_spec(
        quantile_reg,
        "sklearn",
        {"mode": "quantile regression", "quantile_levels": [0.2, 0.8], "quantile": 0.5},
    )
    assert spec.mode == "quantile regression"
    assert spec.args["quantile_levels"] == (0.2, 0.8)
    assert spec.args["quantile"] == 0.5


def test_omitted_mode_leaves_regression():
    spec = build_model_spec(quantile_reg, "sklearn", {"quantile": 0.25}, mode="")
    assert spec.mode == "regression"
    assert "quantile_levels" not in spec.args


def test_levels_without_quantile_mode_raise():
    with pytest.raises(ValueError, match="quantile regression"):
        build_model_spec(quantile_reg, "sklearn", {"quantile_levels": "0.1"})


def test_default_unknown_false_keeps_unknown_mode():
    from py_parsnip.models.rule_fit import rule_fit

    kept = build_model_spec(rule_fit, "imodels", {}, default_unknown=False)
    assert kept.mode == "unknown"
    filled = build_model_spec(rule_fit, "imodels", {})
    assert filled.mode == "regression"


def test_unsupported_engine_names_itself_at_fit():
    spec = build_model_spec(
        linear_reg,
        "sklearn",
        None,
        mode="quantile regression",
        quantile_levels=[0.1, 0.9],
    )
    assert spec.mode == "quantile regression"
    frame = pd.DataFrame({"x": np.arange(12, dtype=float), "y": np.arange(12, dtype=float)})
    with pytest.raises(ValueError, match="linear_reg"):
        spec.fit(frame, formula="y ~ x")
