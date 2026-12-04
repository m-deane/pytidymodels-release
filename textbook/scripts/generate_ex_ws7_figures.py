#!/usr/bin/env python3
"""Re-run the example/model pages' own figure code (the ex_ws7_* images).

    python textbook/scripts/generate_ex_ws7_figures.py

Written 2026-12-03. Each listed page prints a python block that builds its data,
fits the model and saves ex_ws7_*.png (to textbook/textbook/images and
docs/_static/images/examples). Its apply_plot_theme() call is ayu dark since
2026-12-03, so re-running the printed block as-is redraws the figure dark.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPHINX = REPO / "textbook" / "textbook" / "sphinx"
PAGES = {
    "examples/stacking_intervals.md": "ex_ws7_stack_interval.png",
    "examples/rule_models.md": "ex_ws7_rule_models.png",
    "examples/quantile_versus_conformal.md": "ex_ws7_quantile_vs_conformal.png",
    "examples/panel_guards.md": "ex_ws7_panel_guards.png",
    "models/volatility_models.md": "ex_ws7_garch_volatility.png",
    "models/classification_models.md": "ex_ws7_logistic_probability.png",
}


def main():
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    for page, image in PAGES.items():
        text = (SPHINX / page).read_text()
        block = next(b for b in re.findall(r"```python\n(.*?)```", text, re.S) if image in b)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(block, page, "exec"), {"__name__": "__page__"})
        print("wrote", image)


if __name__ == "__main__":
    main()
