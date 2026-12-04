"""Argument parsing for the DDODS figure CLI.

The figure builders are covered by the graphics package. These tests pin the
gates that only the CLI enforces: blank CSV tokens, fail-closed exits, and
``Style.parse`` aliases.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pytest

from textbook.ddods_styling_guide import cli as ddods_cli
from textbook.ddods_styling_guide.graphics.tokens import Style


def test_style_parse_accepts_aliases_and_rejects_unknown():
    assert Style.parse("A") is Style.A
    assert Style.parse("whiteboard") is Style.A
    assert Style.parse("paper") is Style.A
    assert Style.parse(" style_a ") is Style.A
    assert Style.parse(Style.B) is Style.B
    assert Style.parse("gradient") is Style.B
    assert Style.parse("slide") is Style.B
    with pytest.raises(ValueError, match="Unknown style"):
        Style.parse("C")
    with pytest.raises(ValueError, match="Unknown style"):
        Style.parse("")


def test_split_csv_skips_blank_tokens():
    assert ddods_cli._split_csv(None) == []
    assert ddods_cli._split_csv("") == []
    assert ddods_cli._split_csv("  , , ") == []
    assert ddods_cli._split_csv("prep, bake, ,fit") == ["prep", "bake", "fit"]


def test_flow_exits_when_steps_are_blank():
    args = ddods_cli.build_parser().parse_args(["flow", "--steps", " , ", "-o", "x"])
    with pytest.raises(SystemExit, match="--steps is required"):
        ddods_cli.cmd_flow(args)


def test_comparison_exits_unless_two_panels():
    args = ddods_cli.build_parser().parse_args(["comparison", "--panels", "OnlyOne", "-o", "x"])
    with pytest.raises(SystemExit, match="at least two"):
        ddods_cli.cmd_comparison(args)


def test_code_exits_without_source():
    args = ddods_cli.build_parser().parse_args(["code", "-o", "x"])
    with pytest.raises(SystemExit, match="--file or --code"):
        ddods_cli.cmd_code(args)


def test_cli_flow_writes_png_and_svg(tmp_path: Path):
    out = tmp_path / "recipe"
    rc = ddods_cli.main(["flow", "--steps", "prep,bake", "--title", "Recipe", "-o", str(out)])
    assert rc == 0
    png = tmp_path / "recipe.png"
    svg = tmp_path / "recipe.svg"
    assert png.is_file()
    assert svg.is_file()
    assert png.stat().st_size > 1000
