"""AC-B7. Fails on 91d2a323: chapter 20 names later stacking chapters in
prose and does not link WorkflowSet and py_stacks from one cookbook heading.

Falsify: remove the WorkflowSet link or the BlendedStack name.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import chapter, section, site_mismatch  # noqa: E402

CHAPTER = "20-ensembles-of-models.md"
HEADING = "## Ensemble cookbook"


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 20 has no {HEADING!r} section")
        return 1
    for name in (
        "70-stacking-out-of-fold.md",
        "11-comparing-models-with-resampling.md",
        "BlendedStack",
        "SimpleEnsemble",
        "WorkflowSet",
    ):
        if name not in body:
            print(f"ensemble cookbook does not mention {name}")
            failed = True
    if failed:
        return 1
    print("AC-B7 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
