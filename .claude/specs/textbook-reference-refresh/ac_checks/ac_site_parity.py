#!/usr/bin/env python3
"""Acceptance check for textbook-site copies of the six reference sections."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checklib import fail, site_parity_failures

if __name__ == "__main__":
    raise SystemExit(fail(site_parity_failures()))
