#!/usr/bin/env python3
"""Acceptance check for chapter 37. Exits 1 while the deep dive omits live parameters."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import chapter37_failures, fail

if __name__ == "__main__":
    raise SystemExit(fail(chapter37_failures()))
