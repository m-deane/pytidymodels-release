"""Write the gdist final-data and as-of notebook tracks."""

from __future__ import annotations

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from pathlib import Path

from chapter_sources import SPECS

OUT = Path(__file__).resolve().parent


def _prelude(spec: dict) -> str:
    return f'''import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import (
    FORMULA_CORE,
    FORMULA_TRUE,
    NON_PARENTS,
    PARENTS,
    TARGET,
    ensure_vintage,
    load_gdist,
    load_or_fit_backtest,
    metric_rows,
    monthly,
    one_series,
    parent_recovery,
    record_belief,
    save_plotly,
    score_pred,
)

NOTEBOOK = {spec["filename"]!r}
TRACK = {spec["track"]!r}
INFORMATION_SET = {spec["information_set"]!r}
NEXT_NOTEBOOK = {spec["next_notebook"]!r}
'''


CLOSER = '''
try:
    result
except NameError:
    result = {}
base = {
    "notebook": NOTEBOOK,
    "information_set": INFORMATION_SET,
    "claims_supported": [],
    "claims_falsified": [],
    "selected_features": [],
    "true_positive_parents": [],
    "false_positive_non_parents": [],
    "metrics": [],
    "interval": {"method": None, "alpha": 0.05, "coverage": None},
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": []},
}
base.update(result)
base["notebook"] = NOTEBOOK
base["information_set"] = INFORMATION_SET
path = record_belief(TRACK, NOTEBOOK, base)
print("belief written", path)
print(json.dumps({
    "claims_supported": base["claims_supported"],
    "claims_falsified": base["claims_falsified"],
    "metrics": base["metrics"],
    "true_positive_parents": base["true_positive_parents"],
    "false_positive_non_parents": base["false_positive_non_parents"],
}, indent=2, default=str))
'''


def write_all(only: list[str] | None = None) -> list[Path]:
    written = []
    for spec in SPECS:
        if only and spec["filename"] not in only:
            continue
        folder = OUT / spec["track"]
        folder.mkdir(parents=True, exist_ok=True)
        cells = [
            new_markdown_cell(
                f"# {spec['title']}\n\n## What we expect\n\n{spec['prior']}\n"
            ),
            new_code_cell(_prelude(spec)),
        ]
        for kind, text in spec["bodies"]:
            if kind == "md":
                cells.append(new_markdown_cell(text))
            else:
                cells.append(new_code_cell(text))
        cells.append(new_markdown_cell("## What the run recorded\n\nThe next cell records this notebook's findings."))
        cells.append(new_code_cell(CLOSER))
        nb = new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        path = folder / spec["filename"]
        nbformat.write(nb, path)
        written.append(path)
    return written


def main() -> None:
    import sys

    only = sys.argv[1:] or None
    paths = write_all(only)
    print(f"wrote {len(paths)} notebooks")
    for path in paths:
        print(path.relative_to(OUT.parent.parent))


if __name__ == "__main__":
    main()
