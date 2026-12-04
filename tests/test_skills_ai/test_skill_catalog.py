"""New skills name real functions, and list_items pins the catalog."""

import re
from pathlib import Path

import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_skills_ai import list_items, load_skill
from py_story.story import ModelStory

ROOT = Path(__file__).resolve().parents[2]
DOTTED = re.compile(r"`((?:py_[a-z0-9_]+)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)`")

CATALOG = (
    ("skill", "vintage_pit_safety"),
    ("skill", "mcp_host_usage"),
    ("skill", "backtest_pit"),
    ("skill", "story_safety"),
    ("skill", "interpret_shap_guard"),
    ("workflow", "fit_forecast"),
    ("workflow", "recipe_tune"),
    ("hook", "pit_leak"),
    ("hook", "host_guard"),
    ("hook", "prep_leak"),
)


def test_list_items_pins_skills_workflows_and_hooks():
    items = [(item["kind"], item["name"]) for item in list_items() if item["kind"] != "eval"]
    assert items == list(CATALOG)


def test_new_skills_load():
    for name in ("backtest_pit", "story_safety", "interpret_shap_guard"):
        loaded = load_skill(name)
        assert loaded["name"] == name
        assert loaded["body"]
        assert "Failure mode" in loaded["body"] or "Failure modes" in loaded["body"]


def test_dotted_skill_names_exist_in_the_named_package():
    found = []
    for path in sorted((ROOT / "py_skills_ai" / "skills").glob("*/SKILL.md")):
        found.extend(DOTTED.findall(path.read_text(encoding="utf-8")))
    assert found, "skills should name package functions in backticks"
    missing = []
    for dotted in found:
        package, _, rest = dotted.partition(".")
        leaf = rest.split(".")[-1]
        pkg = ROOT / package
        blob = "\n".join(
            item.read_text(encoding="utf-8", errors="ignore") for item in pkg.rglob("*.py")
        )
        if f"def {leaf}" not in blob and f"class {leaf}" not in blob:
            missing.append(dotted)
    assert not missing, missing


def test_unknown_skill_lists_the_new_names():
    with pytest.raises(ValueError, match="backtest_pit"):
        load_skill("not_a_skill")


def test_backtest_skill_matches_vintage_cv_outcome_refusal():
    body = load_skill("backtest_pit")["body"]
    assert "py_backtest.VintageCV" in body
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    frame = pd.DataFrame({"date": dates, "x": list(range(30)), "y": [float(i) for i in range(30)]})
    vintage = create_vintage_data(
        frame, date_column="date", n_revisions=2, seed=1, noise_cols=["y"]
    )
    with pytest.raises(ValueError, match="outcome"):
        VintageCV(
            data=vintage,
            as_of_col="as_of_date",
            date_column="date",
            initial=10,
            assess=5,
            outcome_col="y",
            known_in_advance=["y"],
        )


def test_story_skill_matches_the_relationships_error():
    body = load_skill("story_safety")["body"]
    assert "py_story.ModelStory.generate_executive_summary" in body

    class Bare:
        _relationships = None

    with pytest.raises(RuntimeError, match="analyze_relationships"):
        ModelStory.relationships_to_dataframe(Bare())
