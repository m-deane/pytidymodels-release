"""Agent-facing enhancements: plan_resamples, engine capabilities, formula gate."""

import json

import numpy as np
import pandas as pd
import pytest

from py_mcp.errors import MCPToolError
from py_mcp.tools.metadata import get_engine_capabilities
from py_mcp.tools.planning import plan_resamples
from py_mcp.tools.recipes import generate_formula

from test_mcp.conftest import make_mock_ctx


def _ctx():
    return make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=5, max_results=10)


@pytest.fixture
def panel_ctx():
    ctx = _ctx()
    n = 120
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "y": rng.normal(size=n),
            "x": rng.normal(size=n),
            "store": np.tile(["a", "b", "c"], n // 3),
        }
    )
    did = ctx.lifespan_context.datasets.register(df, name="panel")
    return ctx, did


# ---------------------------------------------------------------- plan_resamples


@pytest.mark.mcp
def test_plan_time_series_cv_clean(panel_ctx):
    ctx, did = panel_ctx
    out = json.loads(
        plan_resamples(
            ctx,
            did,
            "time_series_cv",
            date_column="date",
            initial="60",
            assess="10",
            skip="10",
            lag="3",
            target_horizon=3,
        )
    )
    assert out["scheme"] == "time_series_cv"
    assert out["n_folds"] == len(out["folds"]) > 1
    assert out["audit"]["ok"] is True
    assert out["audit"]["findings"] == []
    assert out["folds"][0]["train_end"] < out["folds"][0]["test_start"]


@pytest.mark.mcp
def test_plan_warns_when_gap_shorter_than_horizon(panel_ctx):
    ctx, did = panel_ctx
    out = json.loads(
        plan_resamples(
            ctx,
            did,
            "time_series_cv",
            date_column="date",
            initial="60",
            assess="10",
            skip="10",
            lag="0",
            target_horizon=7,
        )
    )
    assert out["audit"]["ok"] is True
    assert {f["code"] for f in out["audit"]["findings"]} == {"insufficient_gap"}


@pytest.mark.mcp
def test_plan_purged_and_random_schemes(panel_ctx):
    ctx, did = panel_ctx
    purged = json.loads(
        plan_resamples(
            ctx, did, "purged_cv", date_column="date", v=4, purge="5", embargo="5", target_horizon=5
        )
    )
    assert purged["audit"]["ok"] and purged["n_folds"] == 4
    rand = json.loads(plan_resamples(ctx, did, "vfold_cv", date_column="date", v=3))
    assert any(f["code"] == "random_folds_on_time_series" for f in rand["audit"]["findings"])


@pytest.mark.mcp
def test_plan_group_and_panel_schemes(panel_ctx):
    ctx, did = panel_ctx
    grp = json.loads(plan_resamples(ctx, did, "group_vfold_cv", group_column="store", v=3))
    assert grp["audit"]["ok"]
    nested = json.loads(
        plan_resamples(
            ctx,
            did,
            "time_series_nested_cv",
            date_column="date",
            group_column="store",
            initial="20",
            assess="5",
        )
    )
    glob = json.loads(
        plan_resamples(
            ctx,
            did,
            "time_series_global_cv",
            date_column="date",
            group_column="store",
            initial="60",
            assess="10",
        )
    )
    assert nested["audit"]["ok"] and glob["audit"]["ok"]
    assert nested["n_folds"] > glob["n_folds"] > 0


@pytest.mark.mcp
@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"scheme": "nope"}, "Unknown scheme"),
        ({"scheme": "time_series_cv"}, "date_column"),
        ({"scheme": "time_series_cv", "date_column": "date"}, "initial"),
        ({"scheme": "group_vfold_cv"}, "group_column"),
        (
            {"scheme": "time_series_cv", "date_column": "missing", "initial": "5", "assess": "2"},
            "not found",
        ),
    ],
)
def test_plan_rejects_bad_arguments(panel_ctx, kwargs, fragment):
    ctx, did = panel_ctx
    with pytest.raises(MCPToolError) as exc:
        plan_resamples(ctx, did, **kwargs)
    assert fragment in str(exc.value)


@pytest.mark.mcp
def test_plan_unsorted_data_is_reported_as_error():
    ctx = _ctx()
    df = (
        pd.DataFrame(
            {"date": pd.date_range("2022-01-01", periods=60, freq="D"), "y": np.arange(60.0)}
        )
        .sample(frac=1.0, random_state=0)
        .reset_index(drop=True)
    )
    did = ctx.lifespan_context.datasets.register(df, name="shuffled")
    with pytest.raises(MCPToolError) as exc:
        plan_resamples(ctx, did, "time_series_cv", date_column="date", initial="20", assess="5")
    assert "sort" in str(exc.value).lower()


# ------------------------------------------------------------ engine capabilities


@pytest.mark.mcp
def test_engine_capabilities_json():
    out = json.loads(get_engine_capabilities())
    assert out["count"] == len(out["engines"]) > 40
    one = json.loads(get_engine_capabilities("boost_tree", "catboost"))
    assert one["count"] == 1
    assert "reg_alpha" in one["engines"][0]["unsupported_params"]
    with pytest.raises(MCPToolError):
        get_engine_capabilities("not_a_model")
    with pytest.raises(MCPToolError):
        get_engine_capabilities("linear_reg", "not_an_engine")


# ------------------------------------------------------------------ formula gate


@pytest.mark.mcp
def test_generate_formula_reports_unsafe_column_names():
    ctx = _ctx()
    df = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0, 4.0], "price": [1, 2, 3, 4], "unit sales": [4, 3, 2, 1]}
    )
    did = ctx.lifespan_context.datasets.register(df, name="spaces")
    text = generate_formula(ctx, did, "y")
    assert "NOT safe to use as written" in text
    assert "`unit`" in text or "`sales`" in text


@pytest.mark.mcp
def test_generate_formula_clean_dataset_has_no_warning():
    ctx = _ctx()
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "price": [1, 2, 3], "promo": [0, 1, 0]})
    did = ctx.lifespan_context.datasets.register(df, name="clean")
    text = generate_formula(ctx, did, "y", include_interactions=True)
    assert "NOT safe" not in text
    assert "y ~ price + promo" in text


# ------------------------------------------------------------------------ causal


def _causal_ctx(n=1500, effect=2.0, seed=1, confound=1.0):
    ctx = _ctx()
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-confound * x1)))
    y = effect * t + 1.5 * x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    did = ctx.lifespan_context.datasets.register(
        pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2}), name="causal"
    )
    return ctx, did


@pytest.mark.mcp
def test_estimate_treatment_effect_recovers_known_effect_and_includes_checks():
    from py_mcp.tools.causal import check_causal_assumptions, estimate_treatment_effect

    ctx, did = _causal_ctx(effect=2.0)
    checks = json.loads(check_causal_assumptions(ctx, did, "y", "t", ["x1", "x2"]))
    assert checks["ok"] and any(f["code"] == "untestable" for f in checks["findings"])
    est = json.loads(estimate_treatment_effect(ctx, did, "y", "t", ["x1", "x2"]))
    assert est["method"] == "aipw"
    lo, hi = est["ci_95"]
    assert lo < 2.0 < hi
    assert est["assumptions"]["ok"] is True
    tl = json.loads(estimate_treatment_effect(ctx, did, "y", "t", ["x1", "x2"], method="t-learner"))
    assert abs(tl["ate"] - 2.0) < 0.5 and "std_error" not in tl


@pytest.mark.mcp
def test_estimate_treatment_effect_refuses_when_checks_fail():
    from py_mcp.tools.causal import estimate_treatment_effect

    ctx, did = _causal_ctx()
    with pytest.raises(MCPToolError) as exc:
        estimate_treatment_effect(ctx, did, "y", "t", ["x1", "y"])
    assert "Assumption checks failed" in str(exc.value)
    with pytest.raises(MCPToolError):
        estimate_treatment_effect(ctx, did, "y", "t", ["x1"], method="magic")
    with pytest.raises(MCPToolError):
        estimate_treatment_effect(ctx, did, "y", "t", [])
    with pytest.raises(MCPToolError):
        estimate_treatment_effect(ctx, did, "y", "t", ["nope"])


# ----------------------------------------------------------------------- lineage


@pytest.fixture
def snap_dir(tmp_path, monkeypatch):
    import dataclasses

    import py_mcp.config as cfg

    monkeypatch.setattr(
        cfg, "settings", dataclasses.replace(cfg.settings, snapshot_dir=str(tmp_path))
    )
    return tmp_path


@pytest.mark.mcp
def test_snapshot_round_trip_verifies_content(snap_dir):
    from py_mcp.tools.lineage import (
        list_dataset_snapshots,
        load_dataset_snapshot,
        snapshot_registered_dataset,
    )

    ctx = _ctx()
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    did = ctx.lifespan_context.datasets.register(df, name="raw")
    info = json.loads(snapshot_registered_dataset(ctx, did, "demo-set"))
    assert info["n_rows"] == 3 and info["columns"] == ["a", "b"]
    listing = json.loads(list_dataset_snapshots("demo-set"))
    assert listing["count"] == 1 and listing["snapshots"][0]["content_hash"] == info["content_hash"]
    assert json.loads(list_dataset_snapshots("never-saved"))["count"] == 0
    back = json.loads(load_dataset_snapshot(ctx, "demo-set"))
    reloaded = ctx.lifespan_context.datasets.get(back["dataset_id"])
    pd.testing.assert_frame_equal(reloaded.reset_index(drop=True), df)


@pytest.mark.mcp
def test_snapshot_rejects_bad_names_and_missing_versions(snap_dir):
    from py_mcp.tools.lineage import load_dataset_snapshot, snapshot_registered_dataset

    ctx = _ctx()
    did = ctx.lifespan_context.datasets.register(pd.DataFrame({"a": [1]}), name="raw")
    for bad in ("../escape", "a/b", "", ".hidden", "x" * 80):
        with pytest.raises(MCPToolError):
            snapshot_registered_dataset(ctx, did, bad)
    with pytest.raises(MCPToolError) as exc:
        load_dataset_snapshot(ctx, "nothing-here")
    assert "list_dataset_snapshots" in str(exc.value)
