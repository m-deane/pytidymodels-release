#!/usr/bin/env python3
"""Acceptance check for the User Guide. Exits 1 while backtest examples use removed parameters."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import fail, user_guide_failures

if __name__ == "__main__":
    raise SystemExit(fail(user_guide_failures()))
