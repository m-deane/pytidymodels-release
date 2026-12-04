"""AC-B4. Fails on 91d2a323: chapter 16 teaches PCA and never says
Gram-Schmidt is not a recipe step.

This check encodes the recommended docs-only decision. If the user chooses
a new step instead, replace this script before implementation.

Falsify: delete the sentence 'Gram-Schmidt is not a recipe step'.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import chapter, section, site_mismatch  # noqa: E402

CHAPTER = "16-dimensionality-reduction.md"
HEADING = "## Gram-Schmidt"
SENTENCE = "Gram-Schmidt is not a recipe step"


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 16 has no {HEADING!r} section")
        return 1
    if SENTENCE not in body:
        print(f"chapter 16 does not say {SENTENCE!r}")
        failed = True
    for name in ("step_pca", "orthogonal"):
        if name not in body:
            print(f"Gram-Schmidt section does not mention {name}")
            failed = True
    if failed:
        return 1
    print("AC-B4 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
