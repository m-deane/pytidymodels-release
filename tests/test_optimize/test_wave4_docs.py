"""AC-11 contract for the optimisation docs. Fails until the docs name the grammar."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_design_doc_names_the_grammar_solvers_and_tree_limits():
    text = _text("docs/design/optimisation.md")
    required = (
        "opt_spec",
        "set_objective",
        "add_constraint",
        "set_engine",
        "tidy",
        "glance",
        "augment",
        "tree_milp",
        "slsqp",
        "The only optional solvers are cma and optuna",
        "Pyomo is a design reference only",
        "20,000",
        "30 seconds",
        "ValueError",
        "[optimize]",
    )
    missing = [word for word in required if word not in text]
    assert missing == []
    assert "auto" in text


def test_api_and_user_guide_name_the_builder():
    api = _text("docs/api/optimisation.rst")
    guide = _text("docs/user_guide/optimisation.rst")
    assert "opt_spec" in api and "augment" in api
    assert "opt_spec" in guide and "set_engine" in guide


def test_claude_md_optimize_row_names_opt_spec():
    text = _text("CLAUDE.md")
    row = next(line for line in text.splitlines() if line.startswith("| py_optimize |"))
    assert "opt_spec" in row
