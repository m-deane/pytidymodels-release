"""AC-B9. Fails on 91d2a323: chapter 91 is the long cookbook, and there is
no quickstart twin in either nav.

Falsify: remove insufficient_gap from the quickstart fence, or drop the
nav line from textbook-site/mkdocs.yml.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, python_fences, read  # noqa: E402

GUIDE = ROOT / "textbook" / "textbook" / "quickstart" / "AUDIT_RESAMPLES.md"
SITE = ROOT / "textbook-site" / "docs" / "quickstart" / "AUDIT_RESAMPLES.md"
NAVS = (
    ROOT / "textbook" / "mkdocs.yml",
    ROOT / "textbook-site" / "mkdocs.yml",
)
NAV = "quickstart/AUDIT_RESAMPLES.md"
HEADING = "# audit_resamples cookbook"
NAMES = (
    "audit_resamples",
    "walk_forward_cv",
    "combinatorial_purged_cv",
    "target_horizon",
    "insufficient_gap",
    "91-purged-and-combinatorial-cv.md",
)


def main() -> int:
    failed = False
    guide = read(GUIDE)
    if not guide:
        print(f"missing {GUIDE.relative_to(ROOT)}")
        failed = True
    else:
        if not guide.startswith(HEADING):
            print(f"quickstart does not start with {HEADING!r}")
            failed = True
        for name in NAMES:
            if name not in guide:
                print(f"audit quickstart does not mention {name}")
                failed = True
        fences = python_fences(guide)
        needed = ("audit_resamples", "walk_forward_cv", "combinatorial_purged_cv", "target_horizon")
        if not any(all(name in fence for name in needed) for fence in fences):
            print("audit quickstart has no python fence calling both splitters and audit_resamples")
            failed = True
    if guide and (not SITE.is_file() or GUIDE.read_bytes() != SITE.read_bytes()):
        print("textbook-site audit quickstart is not a byte copy of the canonical quickstart")
        failed = True
    elif not guide and not SITE.is_file():
        print(f"missing {SITE.relative_to(ROOT)}")
        failed = True
    for nav in NAVS:
        if NAV not in read(nav):
            print(f"{nav.relative_to(ROOT)} does not list the audit quickstart")
            failed = True
    if failed:
        return 1
    print("AC-B9 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
