#!/usr/bin/env python3
"""Run python fences in markdown files that differ from a git ref.

Usage:
    python textbook/scripts/run_doc_snippets.py --changed origin/main

Each ```python fence in a changed .md file is executed on its own, with the
repository root as the working directory. The process exits non-zero when any
fence fails, times out, or does not parse. A run with no changed markdown
exits 0. Fences must be self-contained: later fences do not see earlier ones.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"^```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
PYTHON_LANGS = {"python", "python3", "py"}


def _git_rev_exists(ref: str, root: Path) -> bool:
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=root,
            capture_output=True,
        ).returncode
        == 0
    )


def changed_markdown(ref: str, root: Path = ROOT) -> list[Path]:
    """Return tracked markdown paths that differ between ref and the working tree.

    Shallow PR checkouts often lack ``origin/main`` (``git diff`` then exits 128).
    In that case compare against ``HEAD`` so the runner still lists uncommitted
    markdown rather than aborting the job.
    """
    if not _git_rev_exists(ref, root):
        ref = "HEAD"
    completed = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMR", ref],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    paths = []
    for line in completed.stdout.splitlines():
        if line.endswith(".md"):
            paths.append(root / line)
    return paths


def extract_fences(text: str) -> list[tuple[int, str]]:
    """Return (1-based start line, source) for python fences."""
    fences = []
    for match in FENCE.finditer(text):
        if match.group(1) not in PYTHON_LANGS:
            continue
        body = match.group(2)
        if not body.strip():
            continue
        line = text[: match.start()].count("\n") + 2
        fences.append((line, body))
    return fences


def run_snippet(source: str, root: Path = ROOT, timeout: int = 120) -> tuple[int, str]:
    """Execute one snippet. Returns (exit code, combined output tail)."""
    handle = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
    path = handle.name
    try:
        handle.write(source)
        handle.close()
        try:
            completed = subprocess.run(
                [sys.executable, path],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") + (exc.stderr or "")
            return 124, (out + "\ntimeout")[-2000:]
        return completed.returncode, (completed.stdout + completed.stderr)[-2000:]
    finally:
        os.unlink(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--changed",
        required=True,
        help="git ref; python fences in markdown that differ from this ref are executed",
    )
    parser.add_argument("--timeout", type=int, default=120, help="seconds allowed for one fence")
    args = parser.parse_args(argv)
    paths = changed_markdown(args.changed)
    if not paths:
        print(f"no markdown changes against {args.changed}")
        return 0
    failures = 0
    ran = 0
    for path in paths:
        if not path.is_file():
            print(f"MISSING {path}")
            failures += 1
            continue
        text = path.read_text(encoding="utf-8")
        for index, (line, source) in enumerate(extract_fences(text), start=1):
            ran += 1
            code, output = run_snippet(source, timeout=args.timeout)
            rel = path.relative_to(ROOT).as_posix()
            if code != 0:
                failures += 1
                print(f"FAIL {rel}:{line} fence {index} exit {code}")
                if output.strip():
                    print(output.rstrip())
            else:
                print(f"PASS {rel}:{line} fence {index}")
    print(f"ran {ran} fence(s), {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
