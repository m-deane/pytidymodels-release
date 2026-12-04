"""Shared readers for the Wave B acceptance checks.

The checks look for teaching artifacts that are absent on the spec baseline.
A check that already passes on that baseline is not an acceptance criterion.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CANON_CHAPTERS = ROOT / "textbook" / "textbook" / "chapters"
SITE_CHAPTERS = ROOT / "textbook-site" / "docs" / "chapters"
FENCE = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)


def read(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def chapter(name: str) -> str:
    return read(CANON_CHAPTERS / name)


def site_mismatch(name: str) -> str | None:
    canon = CANON_CHAPTERS / name
    site = SITE_CHAPTERS / name
    if not canon.is_file():
        return f"missing canonical chapter {name}"
    if not site.is_file():
        return f"missing site copy textbook-site/docs/chapters/{name}"
    if canon.read_bytes() != site.read_bytes():
        return f"{name} site copy is not byte-identical to the canonical chapter"
    return None


def heading_level(line: str) -> int | None:
    stripped = line.lstrip(" ")
    if not stripped.startswith("#"):
        return None
    marks = len(stripped) - len(stripped.lstrip("#"))
    if marks == 0 or marks >= len(stripped) or stripped[marks] != " ":
        return None
    return marks


def section(text: str, heading: str) -> str:
    """Body under an exact heading line, until the next same-or-higher heading."""
    lines = text.splitlines()
    start = None
    level = None
    for index, line in enumerate(lines):
        if line.strip() == heading:
            start = index + 1
            level = heading_level(heading)
            break
    if start is None or level is None:
        return ""
    body: list[str] = []
    for line in lines[start:]:
        this = heading_level(line)
        if this is not None and this <= level:
            break
        body.append(line)
    return "\n".join(body)


def python_fences(text: str) -> list[str]:
    return FENCE.findall(text)
