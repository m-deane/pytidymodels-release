"""MCP run_signal_workflow: declarative point-in-time wrapper over signals_from_workflow."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastmcp")

from py_mcp.errors import MCPToolError  # noqa: E402
from py_mcp.tools.signals import run_signal_workflow  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from test_mcp.conftest import make_mock_ctx  # noqa: E402


def _payload(text: str) -> dict:
    start = text.index("```json") + len("```json")
    return json.loads(text[start : text.index("```", start)])


@pytest.fixture
def env():
    rng = np.random.default_rng(0)
    months = pd.date_range("2020-01-01", periods=48, freq="MS")
    x = rng.normal(size=48)
    y = 2.0 * x + rng.normal(scale=0.3, size=48)
    data = pd.DataFrame(
        {"date": months, "publication_date": months - pd.Timedelta(days=45), "x": x, "y": y}
    )
    vintages = list(pd.date_range("2022-01-01", periods=12, freq="MS"))
    fwd, sett = [], []
    for v in vintages:
        for h in range(1, 4):
            tp = (v + pd.DateOffset(months=h)).strftime("%Y-%m")
            fwd.append((v, tp, float(rng.normal())))
    for tp in sorted({r[1] for r in fwd}):
        sett.append((tp, float(rng.normal())))
    # M+0 forward observations so cohorts complete
    for tp in sorted({r[1] for r in fwd}):
        fwd.append((pd.Timestamp(tp + "-01"), tp, float(rng.normal())))
    forwards = pd.DataFrame(fwd, columns=["observation_date", "target_period", "forward_value"])
    settlements = pd.DataFrame(sett, columns=["settlement_period", "settlement_value"])

    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data.iloc[:24])
    ctx = make_mock_ctx()
    ids = {
        "model_id": ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn"),
        "data_dataset_id": ctx.lifespan_context.datasets.register(data, "d"),
        "forwards_dataset_id": ctx.lifespan_context.datasets.register(forwards, "f"),
        "settlements_dataset_id": ctx.lifespan_context.datasets.register(settlements, "s"),
    }
    return ctx, ids, vintages


@pytest.mark.mcp
def test_runs_point_in_time_workflow_end_to_end(env):
    ctx, ids, vintages = env
    text = run_signal_workflow(
        ctx,
        vintages=json.dumps([v.strftime("%Y-%m-%d") for v in vintages]),
        predictors='["x"]',
        outcome="y",
        **ids,
    )
    body = _payload(text)
    assert body["n_vintages"] == 12
    assert body["n_panel_rows"] > 0
    assert {m["metric"] for m in body["metrics"]} == {"signal_ic", "convergence_hit_rate"}
    for m in body["metrics"]:
        assert m["value"] is not None, m
        assert m["n"] > 0, m
    assert body["assessment"]["recommendation"]
    assert "Signal workflow" in text


@pytest.mark.mcp
def test_stored_fit_is_not_modified(env):
    ctx, ids, vintages = env
    before = ctx.lifespan_context.models.get(ids["model_id"])
    n_before = len(before.fit.fit_data["y"]) if "y" in getattr(before.fit, "fit_data", {}) else None
    run_signal_workflow(
        ctx,
        vintages=json.dumps(["2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01"]),
        predictors='["x"]',
        outcome="y",
        **ids,
    )
    after = ctx.lifespan_context.models.get(ids["model_id"])
    assert after is before
    if n_before is not None:
        assert len(after.fit.fit_data["y"]) == n_before


@pytest.mark.mcp
def test_rejects_non_workflow_model(env):
    ctx, ids, vintages = env
    ids = dict(ids)
    ids["model_id"] = ctx.lifespan_context.models.register(object(), "x", "y")
    with pytest.raises(MCPToolError):
        run_signal_workflow(ctx, vintages='["2022-01-01"]', predictors='["x"]', outcome="y", **ids)


@pytest.mark.mcp
@pytest.mark.parametrize(
    "kwargs",
    [
        {"vintages": "not json"},
        {"vintages": "[]"},
        {"vintages": '["nope"]'},
        {"vintages": '["2022-01-01"]', "n_ahead": 0},
        {"vintages": '["2022-01-01"]', "predictors": '["missing"]'},
    ],
)
def test_bad_arguments_raise_tool_errors(env, kwargs):
    ctx, ids, _ = env
    args = {"vintages": '["2022-01-01"]', "predictors": '["x"]', "outcome": "y", **ids}
    args.update(kwargs)
    with pytest.raises(MCPToolError):
        run_signal_workflow(ctx, **args)


@pytest.mark.mcp
def test_vintage_without_published_rows_is_rejected(env):
    ctx, ids, _ = env
    with pytest.raises(MCPToolError):
        run_signal_workflow(ctx, vintages='["2010-01-01"]', predictors='["x"]', outcome="y", **ids)


@pytest.mark.mcp
def test_lookahead_is_detected():
    """A predictor row published after the vintage must be excluded by the rule, not leak."""
    rng = np.random.default_rng(1)
    months = pd.date_range("2020-01-01", periods=30, freq="MS")
    data = pd.DataFrame(
        {
            "date": months,
            "publication_date": months + pd.Timedelta(days=40),  # published after the month
            "x": rng.normal(size=30),
            "y": rng.normal(size=30),
        }
    )
    ctx = make_mock_ctx()
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data.iloc[:20])
    ids = {
        "model_id": ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn"),
        "data_dataset_id": ctx.lifespan_context.datasets.register(data, "d"),
        "forwards_dataset_id": ctx.lifespan_context.datasets.register(
            pd.DataFrame(
                {
                    "observation_date": [months[10]],
                    "target_period": ["2020-12"],
                    "forward_value": [1.0],
                }
            ),
            "f",
        ),
        "settlements_dataset_id": ctx.lifespan_context.datasets.register(
            pd.DataFrame({"settlement_period": ["2020-12"], "settlement_value": [1.0]}), "s"
        ),
    }
    # No future rows are published by the vintage, so the rule leaves nothing to predict.
    with pytest.raises(MCPToolError):
        run_signal_workflow(
            ctx, vintages=json.dumps(["2020-11-01"]), predictors='["x"]', outcome="y", **ids
        )


@pytest.mark.mcp
def test_too_few_cohorts_is_a_tool_error(env):
    ctx, ids, _ = env
    with pytest.raises(MCPToolError, match="cohorts"):
        run_signal_workflow(
            ctx, vintages='["2022-01-01", "2022-02-01"]', predictors='["x"]', outcome="y", **ids
        )


@pytest.mark.mcp
def test_renamed_date_and_publication_columns_match_defaults(env):
    ctx, ids, vintages = env
    vint = json.dumps([v.strftime("%Y-%m-%d") for v in vintages])
    default = _payload(
        run_signal_workflow(ctx, vintages=vint, predictors='["x"]', outcome="y", **ids)
    )
    data = ctx.lifespan_context.datasets.get(ids["data_dataset_id"])
    renamed = data.rename(columns={"date": "obs_month", "publication_date": "released_on"})
    ids2 = dict(ids)
    ids2["data_dataset_id"] = ctx.lifespan_context.datasets.register(renamed, "renamed")
    custom = _payload(
        run_signal_workflow(
            ctx,
            vintages=vint,
            predictors='["x"]',
            outcome="y",
            date_col="obs_month",
            pub_col="released_on",
            **ids2,
        )
    )
    assert custom["metrics"] == default["metrics"]
    assert custom["n_panel_rows"] == default["n_panel_rows"]


@pytest.mark.mcp
def test_point_in_time_split_predicts_vintage_month(env, monkeypatch):
    import py_signals.tidymodels as tm

    ctx, ids, vintages = env
    seen = []
    real = tm.signals_from_workflow

    def spy(wf, vints, frames_for, *args, **kwargs):
        for v in vints:
            fit, pred = frames_for(v)
            seen.append((pd.Timestamp(v), fit, pred))
        return real(wf, vints, frames_for, *args, **kwargs)

    monkeypatch.setattr(tm, "signals_from_workflow", spy)
    run_signal_workflow(
        ctx,
        vintages=json.dumps([v.strftime("%Y-%m-%d") for v in vintages]),
        predictors='["x"]',
        outcome="y",
        **ids,
    )
    assert len(seen) == 12
    for v, fit, pred in seen:
        month = v.to_period("M")
        assert (fit["date"].dt.to_period("M") < month).all()
        assert (fit["publication_date"] <= v).all()
        assert (pred["publication_date"] <= v).all()
        assert pred["date"].iloc[0].to_period("M") == month
        assert len(pred) <= 4  # n_ahead=3 default -> M+0..M+3


@pytest.mark.mcp
def test_daily_predict_frame_spans_months_m0_to_n_ahead(env, monkeypatch):
    """Daily rows: the predict frame covers months M+0..M+n_ahead, not n_ahead+1 rows."""
    import py_signals.tidymodels as tm

    ctx, ids, vintages = env
    rng = np.random.default_rng(1)
    days = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    x = rng.normal(size=len(days))
    daily = pd.DataFrame(
        {
            "date": days,
            # Published 150 days ahead, so rows beyond M+n_ahead are known at each
            # vintage and must be cut by month, not by row count.
            "publication_date": days - pd.Timedelta(days=150),
            "x": x,
            "y": 2.0 * x + rng.normal(scale=0.3, size=len(days)),
        }
    )
    ids = dict(ids, data_dataset_id=ctx.lifespan_context.datasets.register(daily, "daily"))
    n_ahead = 3
    seen = []
    real = tm.signals_from_workflow

    def spy(wf, vints, frames_for, *args, **kwargs):
        for v in vints:
            seen.append((pd.Timestamp(v),) + tuple(frames_for(v)))
        return real(wf, vints, frames_for, *args, **kwargs)

    monkeypatch.setattr(tm, "signals_from_workflow", spy)
    # Scoring then needs one prediction per target month: daily rows give several
    # fair values per (observation_date, target_period), which align() refuses.
    # Monthly aggregation of daily predictions is not supported yet; this pins
    # that the refusal is a clear tool error rather than a silent M+0-only panel.
    with pytest.raises(MCPToolError, match="Duplicate rows"):
        run_signal_workflow(
            ctx,
            vintages=json.dumps([v.strftime("%Y-%m-%d") for v in vintages]),
            predictors='["x"]',
            outcome="y",
            n_ahead=n_ahead,
            **ids,
        )
    assert len(seen) == len(vintages)
    for v, fit, pred in seen:
        month = v.to_period("M")
        pred_months = set(pred["date"].dt.to_period("M"))
        assert pred_months == {month + k for k in range(n_ahead + 1)}, (v, pred_months)
        # Every day of every horizon month is in the frame (published 150 days ahead).
        assert len(pred) == sum((month + k).days_in_month for k in range(n_ahead + 1))
        assert (fit["date"].dt.to_period("M") < month).all()
        assert (pred["publication_date"] <= v).all()


@pytest.mark.mcp
@pytest.mark.parametrize("value", [float("nan"), None])
def test_metric_line_marks_an_undefined_value(value):
    from py_mcp.tools.signals import _metric_line

    line = _metric_line({"metric": "signal_ic", "horizon": 1, "value": value, "n": 14})
    assert line == "- signal_ic (M+1): undefined over n=14"
    assert "nan" not in line.lower() and "None" not in line


@pytest.mark.mcp
def test_metric_line_keeps_a_defined_value():
    from py_mcp.tools.signals import _metric_line

    assert (
        _metric_line({"metric": "convergence_hit_rate", "horizon": 2, "value": 0.25, "n": 30})
        == "- convergence_hit_rate (M+2): 0.25 over n=30"
    )
