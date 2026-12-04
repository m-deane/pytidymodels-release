"""AC-S1. Studio acceptance. Fails on this baseline and stays failed until Studio
lands both COPY lines. It is not a merge gate for this repository.

Falsify: remove either COPY line after Studio has added it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEPLOY = "COPY py_skills_ai/ ./py_skills_ai/"
ROOT_IMAGE = "COPY py_skills_ai /tmp/pytm-src/py_skills_ai"


def main() -> int:
    print("AC-S1 is not a merge gate for m-deane/py-tidymodels2")
    deploy = (ROOT / "react-dashboard" / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    image = (ROOT / "react-dashboard" / "Dockerfile").read_text(encoding="utf-8")
    ok = True
    if DEPLOY not in deploy:
        print(f"react-dashboard/deploy/Dockerfile is missing: {DEPLOY}")
        ok = False
    if ROOT_IMAGE not in image:
        print(f"react-dashboard/Dockerfile is missing: {ROOT_IMAGE}")
        ok = False
    if ok:
        print("AC-S1 pass")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
