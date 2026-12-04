#!/usr/bin/env python3
"""Acceptance check for API Reference. Exits 1 while a package page or bridge is missing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import api_failures, fail

if __name__ == "__main__":
    raise SystemExit(fail(api_failures()))
