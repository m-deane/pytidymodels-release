#!/usr/bin/env python3
"""Acceptance check for Quickstart Guides. Exits 1 while the section is behind the live API."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import fail, quickstart_failures

if __name__ == "__main__":
    raise SystemExit(fail(quickstart_failures()))
