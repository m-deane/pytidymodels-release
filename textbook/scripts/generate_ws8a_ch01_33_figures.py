#!/usr/bin/env python3
"""Style A figure for the chapter 3 formula guard.

    python textbook/scripts/generate_ws8a_ch01_33_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images/style-a. One concept: mold()
checks the formula before formulaic evaluates it. Labels name
check_formula_expressions and UnsafeFormulaError, both in
py_hardhat.formula_safety.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import flow_diagram, save  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images" / "style-a"


def build():
    return {
        "sa_ch03_formula_guard": flow_diagram(
            [
                {"label": "formula", "sub": "y ~ np.log(x)", "color": "blue"},
                {"label": "allow-list", "sub": "checked first", "color": "amber"},
                {"label": "mold()", "sub": "blueprint", "color": "mint"},
            ],
            title="What mold will evaluate",
            footnote="x.shift(1) raises UnsafeFormulaError before formulaic runs",
        ),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    for stem, fig in build().items():
        for path in save(fig, stem, out, formats=("png", "svg")):
            print("wrote", path)


if __name__ == "__main__":
    main()
