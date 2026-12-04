"""Public API for the in-repo skills package.

These tests fail at collection until py_skills_ai exists.
"""

import socket

import pandas as pd
import pytest

from py_skills_ai import list_items, load_skill, run_evals, run_hook, run_workflow


def _frame(rows=40):
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "x": [float(i) for i in range(rows)],
            "y": [float(i) * 1.5 + 1.0 for i in range(rows)],
        }
    )


def test_list_items_names_the_seeded_skills_workflows_and_hooks():
    items = list_items()
    by_name = {item["name"]: item for item in items}
    assert by_name["vintage_pit_safety"]["kind"] == "skill"
    assert by_name["mcp_host_usage"]["kind"] == "skill"
    assert by_name["fit_forecast"]["kind"] == "workflow"
    assert by_name["recipe_tune"]["kind"] == "workflow"
    assert by_name["pit_leak"]["kind"] == "hook"
    assert by_name["host_guard"]["kind"] == "hook"
    assert {item["kind"] for item in items} <= {"skill", "workflow", "hook", "eval"}


def test_load_skill_returns_frontmatter_and_body():
    loaded = load_skill("vintage_pit_safety")
    assert "name:" in loaded["frontmatter"]
    assert "py_signals" in loaded["body"]
    assert loaded["body"]


def test_fit_forecast_holds_out_the_last_horizon():
    result = run_workflow(
        "fit_forecast", frame=_frame(), horizon=4, date_column="date", outcome="y"
    )
    assert result["holdout_rows"] == 4
    assert result["train_rows"] == 36
    assert "y" not in result["formula"].split("~", 1)[1]


def test_fit_forecast_refuses_a_random_fold_before_fit():
    with pytest.raises(ValueError, match="random fold"):
        run_workflow(
            "fit_forecast",
            frame=_frame(),
            horizon=4,
            date_column="date",
            outcome="y",
            split="random",
        )


def test_fit_forecast_rejects_a_horizon_outside_1_to_12():
    with pytest.raises(ValueError, match="horizon"):
        run_workflow("fit_forecast", frame=_frame(), horizon=0, date_column="date", outcome="y")


def test_recipe_tune_excludes_the_outcome_and_the_assessment_rows():
    result = run_workflow(
        "recipe_tune",
        frame=_frame(),
        outcome="y",
        grid=[{"penalty": 0.1}, {"penalty": 1.0}],
        folds=2,
    )
    assert result["train_rows"] < 40
    assert "y" not in result["formula"].split("~", 1)[1]
    assert result["configs"] == 2


def test_recipe_tune_refuses_prep_on_the_full_frame():
    with pytest.raises(ValueError, match="full frame"):
        run_workflow(
            "recipe_tune",
            frame=_frame(),
            outcome="y",
            grid=[{"penalty": 0.1}],
            prep="full",
        )


def test_recipe_tune_rejects_a_grid_above_eight_configs():
    with pytest.raises(ValueError, match="grid"):
        run_workflow(
            "recipe_tune",
            frame=_frame(),
            outcome="y",
            grid=[{} for _ in range(9)],
        )


def test_pit_leak_refuses_a_future_revision_as_a_predictor():
    decision = run_hook(
        "pit_leak",
        {"as_of": "2020-01-01", "revision_date": "2020-06-01", "role": "predictor"},
    )
    assert decision["allow"] is False
    assert "revision" in decision["reason"]


def test_host_guard_allows_a_bounded_catalog_call_and_refuses_a_secret():
    allowed = run_hook("host_guard", {"tool": "list_models", "limit": 20})
    refused = run_hook("host_guard", {"tool": "list_models", "api_key": "x", "note": "ask omega"})
    assert allowed["allow"] is True
    assert refused["allow"] is False


def test_run_evals_passes_and_does_not_open_a_socket(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise OSError("blocked")

    monkeypatch.setattr(socket, "socket", blocked)
    report = run_evals()
    assert report["failed"] == 0
    assert report["passed"] == len(report["cases"])
    deny = {
        "fit_forecast_refuses_a_random_fold_on_a_dated_series",
        "recipe_tune_refuses_prep_on_the_full_frame",
        "vintage_pit_refuses_a_future_revision_as_a_predictor",
        "vintage_pit_refuses_a_timezone_aware_revision_against_a_naive_as_of",
        "mcp_host_refuses_a_callable_and_a_secret",
        "mcp_host_refuses_a_live_function",
        "prep_leak_refuses_one_row_past_the_training_slice",
        "backtest_pit_refuses_an_outcome_known_in_advance",
        "story_safety_refuses_relationships_before_analysis",
        "interpret_shap_guard_refuses_raw_path_shap",
    }
    by_id = {case["id"]: case for case in report["cases"]}
    for name in deny:
        assert by_id[name]["expect"] == "deny"
        assert by_id[name]["fit_called"] is False
        assert by_id[name]["ok"] is True
