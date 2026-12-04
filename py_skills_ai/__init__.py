"""In-repo skills, workflows, hooks and evals for py-tidymodels.

This package is not the external skills repository. Importing it does not
start a network client.
"""

from pathlib import Path

from py_skills_ai.evals.cases import CASES
from py_skills_ai.evals.cases import run_evals as _run_evals
from py_skills_ai.hooks import host_guard, pit_leak, prep_leak
from py_skills_ai.workflows import fit_forecast, recipe_tune

_SKILLS = (
    "vintage_pit_safety",
    "mcp_host_usage",
    "backtest_pit",
    "story_safety",
    "interpret_shap_guard",
)
_WORKFLOWS = {"fit_forecast": fit_forecast.run, "recipe_tune": recipe_tune.run}
_HOOKS = {
    "pit_leak": pit_leak.check,
    "host_guard": host_guard.check,
    "prep_leak": prep_leak.check,
}


def list_items():
    """Return the seeded skills, workflows, hooks and eval cases."""
    items = [
        {
            "kind": "skill",
            "name": "vintage_pit_safety",
            "path": "skills/vintage_pit_safety/SKILL.md",
        },
        {
            "kind": "skill",
            "name": "mcp_host_usage",
            "path": "skills/mcp_host_usage/SKILL.md",
        },
        {
            "kind": "skill",
            "name": "backtest_pit",
            "path": "skills/backtest_pit/SKILL.md",
        },
        {
            "kind": "skill",
            "name": "story_safety",
            "path": "skills/story_safety/SKILL.md",
        },
        {
            "kind": "skill",
            "name": "interpret_shap_guard",
            "path": "skills/interpret_shap_guard/SKILL.md",
        },
        {
            "kind": "workflow",
            "name": "fit_forecast",
            "path": "workflows/fit_forecast.py",
        },
        {
            "kind": "workflow",
            "name": "recipe_tune",
            "path": "workflows/recipe_tune.py",
        },
        {"kind": "hook", "name": "pit_leak", "path": "hooks/pit_leak.py"},
        {"kind": "hook", "name": "host_guard", "path": "hooks/host_guard.py"},
        {"kind": "hook", "name": "prep_leak", "path": "hooks/prep_leak.py"},
    ]
    for case in CASES:
        case_id = case["id"]
        if not isinstance(case_id, str):
            raise TypeError("an eval id must be a string")
        items.append({"kind": "eval", "name": case_id, "path": "evals/cases.py"})
    return items


def load_skill(name):
    """Return the frontmatter and body of a seeded skill. No network."""
    if name not in _SKILLS:
        known = ", ".join(_SKILLS)
        raise ValueError(f"unknown skill {name}. Use {known}.")
    text = (Path(__file__).parent / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{name} has no frontmatter")
    _marker, frontmatter, body = text.split("---", 2)
    return {"name": name, "frontmatter": frontmatter.strip(), "body": body.strip()}


def run_workflow(name, **kwargs):
    """Run fit_forecast or recipe_tune. A refused case raises ValueError before fit."""
    try:
        runner = _WORKFLOWS[name]
    except KeyError as exc:
        raise ValueError("unknown workflow. Use fit_forecast or recipe_tune.") from exc
    if not callable(runner):
        raise TypeError(name)
    return runner(**kwargs)


def run_hook(name, event):
    """Run a seeded hook. The result is allow plus a reason."""
    try:
        checker = _HOOKS[name]
    except KeyError as exc:
        known = ", ".join(_HOOKS)
        raise ValueError(f"unknown hook. Use {known}.") from exc
    decision = checker(event)
    if not isinstance(decision, dict) or "allow" not in decision or "reason" not in decision:
        raise ValueError(f"{name} did not return allow and reason")
    return decision


def run_evals():
    """Run the committed cases. Returns passed, failed and cases."""
    return _run_evals()
