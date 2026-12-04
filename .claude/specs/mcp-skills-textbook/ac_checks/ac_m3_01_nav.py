"""AC-M3-1. Fails on this baseline: reviews are unpublished with no exclusion file,
three nav targets have no page, and the chapter-count constant is still hard-coded.

Falsify: leave a docs page out of both the nav and nav-exclusions.yml, drop the
reason on an exclusion, list a nav path twice, or point the nav at a missing file.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DOCS = ROOT / "textbook-site" / "docs"
NAV = ROOT / "textbook-site" / "mkdocs.yml"
EXCL = DOCS / "nav-exclusions.yml"
PARITY = ROOT / "tests" / "test_textbook" / "test_site_chapter_parity.py"
COPIES = (
    "subject-matter-gaps.md",
    "quickstart/FEATURE_SELECTION_PLAYBOOK.md",
    "quickstart/AGENTIC_WORKFLOWS.md",
)


def exclusions(text: str) -> list[tuple[str, str]]:
    rows = []
    path = None
    for line in text.splitlines():
        path_match = re.match(r"^\s*- path:\s*(\S+)\s*$", line)
        reason_match = re.match(r"^\s+reason:\s*(\S.*)$", line)
        if path_match:
            if path is not None:
                rows.append((path, ""))
            path = path_match.group(1)
        elif reason_match and path is not None:
            rows.append((path, reason_match.group(1).strip()))
            path = None
    if path is not None:
        rows.append((path, ""))
    return rows


def excluded(rel: str, rules: list[tuple[str, str]]) -> bool:
    for path, _reason in rules:
        if path.endswith("/") and rel.startswith(path):
            return True
        if rel == path:
            return True
    return False


def main() -> int:
    failed = False
    parity = PARITY.read_text(encoding="utf-8")
    if "CANON_CHAPTER_COUNT = 95" in parity or "read_bytes()" not in parity:
        print("chapter parity test still hard-codes 95 or dropped the byte check")
        failed = True
    if not EXCL.is_file():
        print("missing textbook-site/docs/nav-exclusions.yml")
        failed = True
        rules = []
    else:
        rules = exclusions(EXCL.read_text(encoding="utf-8"))
    if rules and any(not reason for _path, reason in rules):
        print("an exclusion is missing a reason")
        failed = True
    nav_paths = re.findall(r"([A-Za-z0-9_./-]+\.md)", NAV.read_text(encoding="utf-8"))
    counts = Counter(nav_paths)
    dupes = sorted(path for path, count in counts.items() if count > 1)
    if dupes:
        print(f"nav lists these more than once: {dupes}")
        failed = True
    missing = [path for path in counts if not (DOCS / path).is_file()]
    if missing:
        print(f"nav targets with no file: {missing}")
        failed = True
    pages = sorted(
        path.relative_to(DOCS).as_posix()
        for path in DOCS.rglob("*.md")
        if "py-tidymodels2" not in path.relative_to(DOCS).parts
    )
    unpublished = []
    for rel in pages:
        in_nav = counts[rel]
        if excluded(rel, rules):
            if in_nav:
                print(f"{rel} is excluded and also in the nav")
                failed = True
        elif in_nav != 1:
            unpublished.append(f"{rel} is in the nav {in_nav} times")
    if unpublished:
        print(f"{len(unpublished)} pages are not in the nav exactly once")
        for line in unpublished[:12]:
            print(f"  {line}")
        if len(unpublished) > 12:
            print(f"  ... {len(unpublished) - 12} more")
        failed = True
    canon = ROOT / "textbook" / "textbook"
    for rel in COPIES:
        site = DOCS / rel
        source = canon / rel
        if not site.is_file() or not source.is_file() or site.read_bytes() != source.read_bytes():
            print(f"{rel} is not a byte copy of textbook/textbook/{rel}")
            failed = True
    if failed:
        return 1
    print("AC-M3-1 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
