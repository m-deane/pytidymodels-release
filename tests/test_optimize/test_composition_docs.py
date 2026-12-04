"""The Composition matrix documents every exported entry point and the new arguments."""

import pathlib

import py_optimize

ROOT = pathlib.Path(py_optimize.__file__).resolve().parents[1]
ENTRY_POINTS = [name for name in py_optimize.__all__ if name != "OptimizeResult"]
KNOBS = ("group=", "scorer=", "roll_forward=")


def _section(text, marker="Composition"):
    assert marker in text, f"no {marker!r} section"
    return text.split(marker, 1)[1]


def _sources():
    rst = (ROOT / "docs" / "api" / "optimisation.rst").read_text(encoding="utf-8")
    return {
        "module docstring": _section(py_optimize.__doc__ or ""),
        "optimisation.rst": _section(rst),
    }


def test_every_entry_point_has_a_row_in_both_places():
    assert len(ENTRY_POINTS) >= 4
    for where, text in _sources().items():
        lines = text.splitlines()
        for name in ENTRY_POINTS:
            assert any(name in line for line in lines), f"{where}: no row for {name}"


def test_knobs_are_named_and_shared_budget_states_the_desirability_cell():
    for where, text in _sources().items():
        for knob in KNOBS:
            assert knob in text, f"{where}: {knob} not named"
        shared = " ".join(l for l in text.splitlines() if "optimize_shared" in l).lower()
        assert "desirability" in shared and "not available" in shared, where


def test_rst_renders_every_entry_point_and_the_result_members():
    rst = (ROOT / "docs" / "api" / "optimisation.rst").read_text(encoding="utf-8")
    for name in ENTRY_POINTS + ["OptimizeResult"]:
        assert f"py_optimize.{name}" in rst, name
    assert ":members:" in rst
    assert "path_table" in (py_optimize.OptimizeResult.__doc__ or "")


def test_new_arguments_are_documented_in_the_desirability_docstring():
    doc = py_optimize.optimize_desirability.__doc__
    for argument in ("group", "scorer", "roll_forward", "history", "scale"):
        assert argument in doc, argument
