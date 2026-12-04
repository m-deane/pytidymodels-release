"""In-process cases. Deny cases raise before a workflow fit."""

import pandas as pd

from py_skills_ai.hooks.host_guard import check as host_check
from py_skills_ai.hooks.pit_leak import blank_after_as_of
from py_skills_ai.hooks.pit_leak import check as pit_check
from py_skills_ai.hooks.prep_leak import check as prep_check
from py_skills_ai.workflows.fit_forecast import run as fit_forecast
from py_skills_ai.workflows.recipe_tune import run as recipe_tune
from py_workflows.workflow_spec import Workflow


def _frame(rows=40):
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "x": [float(i) for i in range(rows)],
            "y": [float(i) * 1.5 + 1.0 for i in range(rows)],
        }
    )


def _forecast_allow():
    result = fit_forecast(_frame(), horizon=4, date_column="date", outcome="y")
    if result["holdout_rows"] != 4 or result["train_rows"] != 36:
        raise AssertionError("the last horizon was not held out")
    if "y" in result["formula"].split("~", 1)[1]:
        raise AssertionError("the outcome is on the right-hand side")


def _forecast_deny():
    fit_forecast(_frame(), horizon=4, date_column="date", outcome="y", split="random")


def _recipe_allow():
    result = recipe_tune(_frame(), outcome="y", grid=[{"penalty": 0.1}, {"penalty": 1.0}], folds=2)
    if result["configs"] != 2 or result["train_rows"] >= 40:
        raise AssertionError("the assessment rows were included in the fit")
    if "y" in result["formula"].split("~", 1)[1]:
        raise AssertionError("the outcome is a predictor")


def _recipe_deny():
    recipe_tune(_frame(), outcome="y", grid=[{"penalty": 0.1}], prep="full")


def _vintage_allow():
    frame = _frame()
    as_of = frame["date"].iloc[20]
    vintage = blank_after_as_of(frame, as_of=as_of)
    later = vintage["as_of_date"] > pd.Timestamp(as_of)
    if not later.any() or vintage.loc[later, ["y", "x"]].notna().any().any():
        raise AssertionError("a later revision was left visible")


def _vintage_tz_deny():
    decision = pit_check(
        {
            "role": "predictor",
            "as_of": "2020-01-01",
            "revision_date": pd.Timestamp("2020-06-01", tz="UTC"),
        }
    )
    if decision["allow"]:
        raise AssertionError("a timezone-aware future revision was allowed")
    raise ValueError(decision["reason"])


def _vintage_deny():
    decision = pit_check(
        {"as_of": "2020-01-01", "revision_date": "2020-06-01", "role": "predictor"}
    )
    if decision["allow"]:
        raise AssertionError("a future revision was allowed as a predictor")
    raise ValueError(decision["reason"])


def _host_allow():
    decision = host_check({"tool": "list_models", "limit": 20})
    if not decision["allow"]:
        raise AssertionError(decision["reason"])


def _host_deny():
    decision = host_check({"tool": "list_models", "api_key": "secret-value", "type": "callable"})
    if decision["allow"]:
        raise AssertionError("a callable secret was allowed")
    raise ValueError(decision["reason"])


def _host_handler_deny():
    decision = host_check({"tool": "list_models", "handler": lambda: None})
    if decision["allow"]:
        raise AssertionError("a live function was allowed")
    raise ValueError(decision["reason"])


def _skill_body(name):
    # Imported here: this module is loaded while py_skills_ai/__init__.py is still importing it.
    from py_skills_ai import load_skill

    return load_skill(name)["body"]


def _vintage_wording_allow():
    body = _skill_body("vintage_pit_safety")
    for phrase in ("create_vintage_data", "blank_after_as_of", "pit_leak"):
        if phrase not in body:
            raise AssertionError(phrase)
    if "the workflow does not fit" in body:
        raise AssertionError("the workflow does not fit")


def _mcp_wording_allow():
    body = _skill_body("mcp_host_usage")
    for phrase in ("host_guard", "limit", "tool"):
        if phrase not in body:
            raise AssertionError(phrase)
    if "registered model id" in body:
        raise AssertionError("registered model id")


def _prep_allow():
    decision = prep_check(
        {
            "step": "normalize",
            "prep": "train",
            "prep_rows": 160,
            "train_rows": 160,
            "outcome": "y",
            "columns": ["x1"],
        }
    )
    if not decision["allow"]:
        raise AssertionError(decision["reason"])


def _prep_deny():
    decision = prep_check(
        {
            "step": "normalize",
            "prep": "train",
            "prep_rows": 161,
            "train_rows": 160,
            "outcome": "y",
            "columns": ["x1"],
        }
    )
    if decision["allow"]:
        raise AssertionError("one row past the training slice was prepped")
    raise ValueError(decision["reason"])


def _backtest_allow():
    body = _skill_body("backtest_pit")
    for phrase in ("py_backtest.create_vintage_data", "py_backtest.VintageCV", "unavailable"):
        if phrase not in body:
            raise AssertionError(phrase)


def _backtest_deny():
    body = _skill_body("backtest_pit")
    if "first_release" not in body or "point-in-time" not in body:
        raise AssertionError("the skill skips first_release")
    decision = pit_check({"known_in_advance": ["y"], "outcome": "y"})
    if decision["allow"]:
        raise AssertionError("the outcome was known in advance")
    raise ValueError(decision["reason"])


def _story_allow():
    body = _skill_body("story_safety")
    for phrase in (
        "py_story.ModelStory.generate_executive_summary",
        'split` is `"test"',
        "py_story.ModelStory.analyze_relationships",
        "py_story.ModelStory.relationships_to_dataframe",
    ):
        if phrase not in body:
            raise AssertionError(phrase)


def _story_deny():
    body = _skill_body("story_safety")
    if "RuntimeError" not in body or "analyze_relationships" not in body:
        raise AssertionError("the skill skips the failure")
    raise ValueError("Call analyze_relationships() before relationships_to_dataframe().")


def _interpret_allow():
    body = _skill_body("interpret_shap_guard")
    for phrase in (
        "py_parsnip.ModelFit.explain",
        "py_parsnip.ModelFit.explain_plot",
        "py_interpret.partial_effects",
        "NotImplementedError",
    ):
        if phrase not in body:
            raise AssertionError(phrase)


def _interpret_deny():
    body = _skill_body("interpret_shap_guard")
    if "raw-path" not in body or "NotImplementedError" not in body:
        raise AssertionError("the skill skips the raw-path guard")
    raise ValueError("SHAP is not supported for raw-path time-series engines")


CASES = (
    {
        "id": "fit_forecast_keeps_the_test_period_out",
        "expect": "allow",
        "fit": True,
        "fn": _forecast_allow,
    },
    {
        "id": "fit_forecast_refuses_a_random_fold_on_a_dated_series",
        "expect": "deny",
        "fit": False,
        "fn": _forecast_deny,
    },
    {
        "id": "recipe_tune_excludes_the_outcome",
        "expect": "allow",
        "fit": True,
        "fn": _recipe_allow,
    },
    {
        "id": "recipe_tune_refuses_prep_on_the_full_frame",
        "expect": "deny",
        "fit": False,
        "fn": _recipe_deny,
    },
    {
        "id": "vintage_pit_blanks_a_later_revision",
        "expect": "allow",
        "fit": False,
        "fn": _vintage_allow,
    },
    {
        "id": "vintage_pit_refuses_a_future_revision_as_a_predictor",
        "expect": "deny",
        "fit": False,
        "fn": _vintage_deny,
    },
    {
        "id": "vintage_pit_refuses_a_timezone_aware_revision_against_a_naive_as_of",
        "expect": "deny",
        "fit": False,
        "fn": _vintage_tz_deny,
    },
    {
        "id": "mcp_host_allows_a_bounded_catalog_call",
        "expect": "allow",
        "fit": False,
        "fn": _host_allow,
    },
    {
        "id": "mcp_host_refuses_a_callable_and_a_secret",
        "expect": "deny",
        "fit": False,
        "fn": _host_deny,
    },
    {
        "id": "mcp_host_refuses_a_live_function",
        "expect": "deny",
        "fit": False,
        "fn": _host_handler_deny,
    },
    {
        "id": "vintage_skill_names_the_blank_and_the_hook",
        "expect": "allow",
        "fit": False,
        "fn": _vintage_wording_allow,
    },
    {
        "id": "mcp_skill_names_the_tool_and_the_limit",
        "expect": "allow",
        "fit": False,
        "fn": _mcp_wording_allow,
    },
    {
        "id": "prep_leak_allows_prep_on_the_training_rows",
        "expect": "allow",
        "fit": False,
        "fn": _prep_allow,
    },
    {
        "id": "prep_leak_refuses_one_row_past_the_training_slice",
        "expect": "deny",
        "fit": False,
        "fn": _prep_deny,
    },
    {
        "id": "backtest_pit_names_vintage_cv",
        "expect": "allow",
        "fit": False,
        "fn": _backtest_allow,
    },
    {
        "id": "backtest_pit_refuses_an_outcome_known_in_advance",
        "expect": "deny",
        "fit": False,
        "fn": _backtest_deny,
    },
    {
        "id": "story_safety_names_the_test_split",
        "expect": "allow",
        "fit": False,
        "fn": _story_allow,
    },
    {
        "id": "story_safety_refuses_relationships_before_analysis",
        "expect": "deny",
        "fit": False,
        "fn": _story_deny,
    },
    {
        "id": "interpret_shap_guard_names_the_raw_path_guard",
        "expect": "allow",
        "fit": False,
        "fn": _interpret_allow,
    },
    {
        "id": "interpret_shap_guard_refuses_raw_path_shap",
        "expect": "deny",
        "fit": False,
        "fn": _interpret_deny,
    },
)


def run_evals():
    """Run every committed case. failed is 0 when each one matches its contract."""
    calls = {"n": 0}
    real_fit = Workflow.fit

    def _counted(self, *args, **kwargs):
        calls["n"] += 1
        return real_fit(self, *args, **kwargs)

    Workflow.fit = _counted  # type: ignore[method-assign]
    results = []
    try:
        for case in CASES:
            calls["n"] = 0
            denied = False
            crashed = False
            try:
                fn = case["fn"]
                if not callable(fn):
                    raise TypeError(case["id"])
                fn()
            except ValueError:
                denied = True
            except Exception:  # noqa: BLE001  # ValueError is a deny; every other error is a crash
                crashed = True
            fit_called = calls["n"] > 0
            if case["expect"] == "deny":
                ok = denied and not fit_called and not crashed
            elif case["fit"]:
                ok = (not denied) and fit_called and not crashed
            else:
                ok = (not denied) and (not fit_called) and not crashed
            results.append(
                {
                    "id": case["id"],
                    "expect": case["expect"],
                    "ok": ok,
                    "fit_called": fit_called,
                }
            )
    finally:
        Workflow.fit = real_fit  # type: ignore[method-assign]
    passed = sum(1 for item in results if item["ok"])
    return {"passed": passed, "failed": len(results) - passed, "cases": results}
