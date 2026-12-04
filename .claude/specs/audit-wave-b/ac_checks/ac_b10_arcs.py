"""AC-B10. Fails on 91d2a323: both indexes list chapters, and neither has
a modelling-arc section that links the resample-tune-stack path.

Falsify: remove the chapter 91 link from either index.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, read, section  # noqa: E402

HEADING = "## Modelling arcs"
LINKS = (
    "chapters/08-feature-engineering-with-recipes.md",
    "chapters/10-resampling-for-evaluating-performance.md",
    "chapters/11-comparing-models-with-resampling.md",
    "chapters/12-model-tuning-and-overfitting.md",
    "chapters/20-ensembles-of-models.md",
    "chapters/70-stacking-out-of-fold.md",
    "chapters/91-purged-and-combinatorial-cv.md",
)
INDEXES = (
    ROOT / "textbook" / "textbook" / "index.md",
    ROOT / "textbook-site" / "docs" / "index.md",
)


def main() -> int:
    failed = False
    for path in INDEXES:
        body = section(read(path), HEADING)
        rel = path.relative_to(ROOT)
        if not body:
            print(f"{rel} has no {HEADING!r} section")
            failed = True
            continue
        for link in LINKS:
            if link not in body:
                print(f"{rel} modelling arcs do not link {link}")
                failed = True
    if failed:
        return 1
    print("AC-B10 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
