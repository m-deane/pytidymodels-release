#!/usr/bin/env python3
"""Acceptance check for Model Reference. Exits 1 while parity diagnostics are undocumented."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import fail, model_failures

if __name__ == "__main__":
    raise SystemExit(fail(model_failures()))
