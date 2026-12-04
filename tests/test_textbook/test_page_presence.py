"""Every published textbook-site page is in the sidebar once, or excluded with a reason."""

import re
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "textbook-site" / "docs"
NAV = Path(__file__).resolve().parents[2] / "textbook-site" / "mkdocs.yml"
EXCL = DOCS / "nav-exclusions.yml"
KEPT = (
    "chapters/96-using-the-skills.md",
    "chapters/97-how-the-skills-are-built-and-verified.md",
)


def _rules(text):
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


def _excluded(rel, rules):
    for path, _reason in rules:
        if path.endswith("/") and rel.startswith(path):
            return True
        if rel == path:
            return True
    return False


def test_every_docs_page_is_in_the_nav_once_or_excluded():
    assert EXCL.is_file(), "textbook-site/docs/nav-exclusions.yml is missing"
    rules = _rules(EXCL.read_text(encoding="utf-8"))
    assert rules and all(reason for _path, reason in rules)
    counts = Counter(re.findall(r"([A-Za-z0-9_./-]+\.md)", NAV.read_text(encoding="utf-8")))
    assert not [path for path, count in counts.items() if count > 1]
    missing = [path for path in counts if not (DOCS / path).is_file()]
    assert not missing, missing
    pages = sorted(path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md"))
    unpublished = []
    for rel in pages:
        if _excluded(rel, rules):
            assert counts[rel] == 0, rel
        elif counts[rel] != 1:
            unpublished.append(rel)
    assert not unpublished, unpublished


def test_chapters_96_and_97_are_in_the_nav_once():
    text = NAV.read_text(encoding="utf-8")
    for name in KEPT:
        assert text.count(name) == 1, name
