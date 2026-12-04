#!/usr/bin/env python3
"""Resolve ](...) targets under the textbook trees and report missing files.

Skips fenced code, external URLs, and pure anchors. A directory target counts
as present. Run from the repo root:

    python .claude/checkpoints/textbook-refresh/check_internal_links.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TREES = ("textbook", "textbook-site", "docs", "quickstart", "streamlit_docs")
SKIP_DIRS = {
    ".git",
    "_site",
    "site",
    "_build",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
}
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SUFFIXES = {".md", ".rst", ".txt", ".yml", ".yaml"}


def _target(raw: str) -> str | None:
    text = raw.strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("<") and ">" in text:
        text = text[1 : text.index(">")]
    # Drop an optional title: path "title" or path 'title'.
    if " " in text and not text.startswith(("http://", "https://", "mailto:")):
        text = text.split(" ", 1)[0]
    text = text.split("#", 1)[0].strip()
    if not text or text.startswith(("http://", "https://", "mailto:", "data:")):
        return None
    return text


def _iter_files():
    for name in TREES:
        base = ROOT / name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in SUFFIXES:
                continue
            yield path


def _links(text: str):
    fenced = False
    comment = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        # HTML comments are not rendered links. They can span lines.
        visible = []
        i = 0
        while i < len(line):
            if comment:
                end = line.find("-->", i)
                if end == -1:
                    i = len(line)
                else:
                    comment = False
                    i = end + 3
                continue
            start = line.find("<!--", i)
            if start == -1:
                visible.append(line[i:])
                break
            visible.append(line[i:start])
            comment = True
            i = start + 4
        for match in LINK.finditer("".join(visible)):
            yield match.group(1)


def main() -> int:
    missing = []
    checked = 0
    for path in _iter_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for raw in _links(text):
            target = _target(raw)
            if target is None:
                continue
            checked += 1
            dest = (path.parent / target).resolve()
            if not dest.exists():
                missing.append((path.relative_to(ROOT), raw))
    print(f"checked {checked} internal targets")
    print(f"missing {len(missing)}")
    for src, raw in missing:
        print(f"{src}: {raw}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
