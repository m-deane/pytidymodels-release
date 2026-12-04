"""Run every Wave B acceptance check and print a falsification log.

Exit status is 1 when any item's check fails. A check that already passes
on the spec baseline is not an acceptance criterion.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = (
    "ac_b1_pytimetk.py",
    "ac_b2_panel_lead.py",
    "ac_b3_boost_fill.py",
    "ac_b4_gram_schmidt.py",
    "ac_b5_regime.py",
    "ac_b6_cookbook.py",
    "ac_b7_ensemble.py",
    "ac_b8_trials.py",
    "ac_b9_audit_quickstart.py",
    "ac_b10_arcs.py",
    "ac_b11_stages.py",
)


def main() -> int:
    failed = 0
    for name in CHECKS:
        path = HERE / name
        completed = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        status = "PASS" if completed.returncode == 0 else "FAIL"
        if completed.returncode != 0:
            failed += 1
        print(f"\n== {path.relative_to(HERE.parents[3])} exit {completed.returncode} ({status})")
        text = (completed.stdout + completed.stderr).strip()
        if text:
            print(text)
    print(f"\n{failed} of {len(CHECKS)} scripts exited non-zero.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
