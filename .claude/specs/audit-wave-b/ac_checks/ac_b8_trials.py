"""AC-B8. Fails on 91d2a323: chapter 92 teaches n_trials for strategy
returns and does not map a TuneResults config count onto that argument.

Falsify: delete len(results.grid) from the section.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import chapter, section, site_mismatch  # noqa: E402

CHAPTER = "92-ranking-signals-and-scoring-strategies.md"
HEADING = "## TuneResults and the trials ledger"


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 92 has no {HEADING!r} section")
        return 1
    for name in (
        "len(results.grid)",
        '.config',
        "n_trials",
        "deflated_sharpe_from_returns",
        "nunique",
    ):
        if name not in body:
            print(f"trials-ledger section does not mention {name}")
            failed = True
    if "does not write a trials ledger" not in body:
        print("trials-ledger section does not say this repo does not write a trials ledger")
        failed = True
    if failed:
        return 1
    print("AC-B8 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
