"""AC-M1-4. guide://coverage names the signal tool and the five reader tools.

Falsify: put the phrase "no tools" back on the py_signals row, or drop a shortlist tool
from the guide.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
GUIDE = ROOT / "py_mcp" / "resources" / "guide.py"


def main() -> int:
    text = GUIDE.read_text(encoding="utf-8")
    if "run_signal_workflow" not in text:
        print("guide://coverage does not name run_signal_workflow")
        return 1
    if "| py_signals | no tools |" in text:
        print("py_signals row is still the stale no-tools line")
        return 1
    for name in (
        "tidy_model",
        "glance_model",
        "augment_model",
        "multi_predict_model",
        "forecast_table_model",
    ):
        if name not in text:
            print(f"guide://coverage does not name {name}")
            return 1
    print("AC-M1-4 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
