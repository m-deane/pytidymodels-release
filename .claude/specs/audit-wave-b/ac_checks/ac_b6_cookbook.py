"""AC-B6. Fails on 91d2a323: the four selection steps are documented apart,
and no cookbook fence chains them under their real names.

Falsify: drop step_mrmr from the fence, or use step_select_boruta.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, chapter, python_fences, section, site_mismatch  # noqa: E402

CHAPTER = "47-feature-selection-playbook.md"
HEADING = "## Selection cookbook"
STEPS = (
    "step_mrmr",
    "step_boruta",
    "step_select_fold_aware_importance",
    "step_select_purged_background_shap",
)
NOTEBOOK = ROOT / "textbook" / "textbook" / "notebooks" / "47-selection-cookbook.ipynb"


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 47 has no {HEADING!r} section")
        failed = True
    else:
        fences = python_fences(body)
        if not any(all(name in fence for name in STEPS) for fence in fences):
            print("selection cookbook has no single python fence naming all four steps")
            failed = True
        if "step_select_boruta" in body:
            print("selection cookbook uses step_select_boruta; the step is step_boruta")
            failed = True
        if "embargo_periods" in body:
            print("selection cookbook uses embargo_periods; the parameter is embargo_rows")
            failed = True
    notebook = NOTEBOOK.read_text(encoding="utf-8") if NOTEBOOK.is_file() else ""
    if not notebook:
        print(f"missing {NOTEBOOK.relative_to(ROOT)}")
        failed = True
    else:
        for name in STEPS:
            if name not in notebook:
                print(f"selection cookbook notebook does not name {name}")
                failed = True
    if failed:
        return 1
    print("AC-B6 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
