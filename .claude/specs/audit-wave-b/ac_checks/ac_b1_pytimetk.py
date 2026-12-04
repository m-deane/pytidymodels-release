"""AC-B1. Fails on 91d2a323: chapter 31 has no optional-pytimetk section,
and there is no step_oscillators parity notebook.

Falsify: delete the heading, drop allclose from the fence, or stop the
notebook from naming pytimetk.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, chapter, python_fences, section, site_mismatch  # noqa: E402

CHAPTER = "31-financial-time-series-analysis.md"
HEADING = "## Optional pytimetk path"
NOTEBOOK = (
    ROOT / "textbook" / "textbook" / "notebooks" / "31-step-oscillators-pytimetk-parity.ipynb"
)


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 31 has no {HEADING!r} section")
        failed = True
    else:
        if "no forced swap" not in body:
            print("optional pytimetk section does not say 'no forced swap'")
            failed = True
        for name in ("step_oscillators", "step_volatility", "step_trend", "step_lag", "pytimetk"):
            if name not in body:
                print(f"optional pytimetk section does not name {name}")
                failed = True
        fences = python_fences(body)
        if not any(
            "step_oscillators" in fence and "pytimetk" in fence and "allclose" in fence
            for fence in fences
        ):
            print(
                "optional pytimetk section has no python fence "
                "comparing step_oscillators to pytimetk"
            )
            failed = True
    notebook = NOTEBOOK.read_text(encoding="utf-8") if NOTEBOOK.is_file() else ""
    if not notebook:
        print(f"missing {NOTEBOOK.relative_to(ROOT)}")
        failed = True
    else:
        for name in ("step_oscillators", "pytimetk", "allclose"):
            if name not in notebook:
                print(f"parity notebook does not contain {name}")
                failed = True
    if failed:
        return 1
    print("AC-B1 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
