"""Reader tools for tidy, glance, augment, multi_predict and forecast_table.

Bounds run before the library call. The stored fit object is the same object
afterwards. Only tidy_model carries the static App resource.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastmcp")

from py_mcp.errors import MCPToolError  # noqa: E402
from py_mcp.tools import readers as readers  # noqa: E402
from py_mcp.tools.readers import (  # noqa: E402
    augment_model,
    forecast_table_model,
    glance_model,
    multi_predict_model,
    tidy_model,
)
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from test_mcp.conftest import make_mock_ctx  # noqa: E402

pytestmark = pytest.mark.mcp


def _refuse(*_args, **_kwargs):
    raise AssertionError("library function was called")


_READER_NAMES = (
    "tidy_model",
    "glance_model",
    "augment_model",
    "multi_predict_model",
    "forecast_table_model",
)


def _frame(rows=6):
    return pd.DataFrame({"x": list(range(rows)), "y": [float(i) * 2 for i in range(rows)]})


def _register(ctx, frame=None, penalty=None):
    frame = _frame() if frame is None else frame
    model = linear_reg() if penalty is None else linear_reg(penalty=penalty, mixture=0.0)
    if penalty is not None:
        model = model.set_engine("sklearn")
    fit = workflow().add_formula("y ~ x").add_model(model).fit(frame)
    model_id = ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn")
    return fit, model_id


def test_tidy_model_returns_terms_and_keeps_the_stored_fit():
    ctx = make_mock_ctx()
    fit, model_id = _register(ctx)
    text = tidy_model(ctx, model_id=model_id)
    assert "term" in text
    assert "estimate" in text
    assert ctx.lifespan_context.models.get(model_id) is fit


def test_glance_model_returns_fit_stats_and_keeps_the_stored_fit():
    ctx = make_mock_ctx()
    fit, model_id = _register(ctx)
    text = glance_model(ctx, model_id=model_id)
    assert "r.squared" in text
    assert ctx.lifespan_context.models.get(model_id) is fit


def test_augment_model_adds_predictions_for_a_small_training_frame():
    ctx = make_mock_ctx()
    fit, model_id = _register(ctx)
    text = augment_model(ctx, model_id=model_id)
    assert ".pred" in text
    assert ctx.lifespan_context.models.get(model_id) is fit


def test_augment_model_rejects_an_oversized_frame_before_calling_augment(monkeypatch):
    ctx = make_mock_ctx()
    _fit, model_id = _register(ctx)

    monkeypatch.setattr(readers, "augment", _refuse)
    with pytest.raises(MCPToolError):
        augment_model(ctx, model_id=model_id, max_rows=1)


def test_augment_model_rejects_a_secret_and_ask_omega_before_calling_augment(monkeypatch):
    ctx = make_mock_ctx()
    _fit, model_id = _register(ctx)
    monkeypatch.setattr(readers, "augment", _refuse)
    with pytest.raises(MCPToolError):
        augment_model(ctx, model_id=model_id, new_data=json.dumps([{"x": 1, "api_key": "sekret"}]))
    with pytest.raises(MCPToolError):
        augment_model(
            ctx,
            model_id=model_id,
            new_data=json.dumps([{"x": 1, "y": 2, "note": "ask omega"}]),
        )


def test_multi_predict_model_caps_values_before_the_call_and_keeps_the_fit(monkeypatch):
    ctx = make_mock_ctx()
    fit, model_id = _register(ctx, penalty=0.5)
    new_data = json.dumps(_frame(4).to_dict(orient="records"))
    monkeypatch.setattr(readers, "multi_predict", _refuse)
    with pytest.raises(MCPToolError):
        multi_predict_model(
            ctx,
            model_id=model_id,
            new_data=new_data,
            parameter="penalty",
            values=json.dumps([0.1] * 21),
        )
    monkeypatch.undo()
    text = multi_predict_model(
        ctx,
        model_id=model_id,
        new_data=new_data,
        parameter="penalty",
        values=json.dumps([0.1, 1.0]),
    )
    assert ".pred" in text
    assert ctx.lifespan_context.models.get(model_id) is fit


def test_multi_predict_model_rejects_a_bool_and_a_callable():
    ctx = make_mock_ctx()
    _fit, model_id = _register(ctx, penalty=0.5)
    new_data = json.dumps(_frame(3).to_dict(orient="records"))
    with pytest.raises(MCPToolError):
        multi_predict_model(
            ctx,
            model_id=model_id,
            new_data=new_data,
            parameter="penalty",
            values=json.dumps([True, 0.2]),
        )
    with pytest.raises(MCPToolError):
        multi_predict_model(
            ctx,
            model_id=model_id,
            new_data=json.dumps([{"x": 1, "type": "callable"}]),
            parameter="penalty",
            values=json.dumps([0.2]),
        )


def test_forecast_table_model_lists_fits_without_predicting():
    ctx = make_mock_ctx()
    fit_a, id_a = _register(ctx)
    fit_b, id_b = _register(ctx)
    calls = {"n": 0}

    def counting(data):
        calls["n"] += 1
        return fit_a.predict(data)

    fit_a.predict = counting
    text = forecast_table_model(ctx, model_ids=json.dumps([id_a, id_b]))
    assert "model_desc" in text
    assert calls["n"] == 0
    assert ctx.lifespan_context.models.get(id_a) is fit_a
    assert ctx.lifespan_context.models.get(id_b) is fit_b


def test_forecast_table_model_rejects_too_many_ids_before_the_call(monkeypatch):
    ctx = make_mock_ctx()
    monkeypatch.setattr(readers, "forecast_table", _refuse)
    with pytest.raises(MCPToolError):
        forecast_table_model(ctx, model_ids=json.dumps([f"id-{i}" for i in range(21)]))


def test_tidy_app_is_static_and_only_tidy_model_uses_it():
    from py_mcp.resources.apps import TIDY_APP_HTML, tidy_model_app

    html = tidy_model_app()
    assert html == TIDY_APP_HTML
    lowered = html.lower()
    assert "term" in lowered
    assert "script src=" not in lowered
    assert "fetch(" not in lowered
    assert "websocket" not in lowered
    assert "cdn." not in lowered
    source = Path(readers.__file__).read_text(encoding="utf-8")
    assert source.count("app=") == 1
    assert "ui://py-tidymodels/tidy-model" in source or "TIDY_MODEL_APP" in source
    apps = Path(readers.__file__).resolve().parents[1] / "resources" / "apps.py"
    assert "ui://py-tidymodels/tidy-model" in apps.read_text(encoding="utf-8")
    assert "from fastmcp.apps import AppConfig" in apps.read_text(encoding="utf-8")
    assert "from fastmcp.server.apps import AppConfig" in apps.read_text(encoding="utf-8")


def test_coverage_guide_names_the_readers_and_the_signal_tool():
    from py_mcp.resources.guide import COVERAGE_GUIDE

    for name in _READER_NAMES:
        assert name in COVERAGE_GUIDE
    assert "run_signal_workflow" in COVERAGE_GUIDE
    assert "| py_signals | no tools |" not in COVERAGE_GUIDE


def test_docs_count_matches_112_tools_and_20_modules():
    from py_mcp.server import _TOOL_MODULES

    assert "py_mcp.tools.readers" in _TOOL_MODULES
    assert len(_TOOL_MODULES) == 20
    root = Path(__file__).resolve().parents[2]
    text = (root / "docs" / "api" / "mcp.rst").read_text(encoding="utf-8")
    assert "through 112 MCP tools" in text
    assert "**112 MCP Tools across 20 Modules:**" in text
    claude = (root / "CLAUDE.md").read_text(encoding="utf-8")
    assert "112" in claude
    assert "20 modules" in claude
