"""AC-M2-3. Fails on this baseline: the package lists and the Studio pending set omit py_skills_ai.

Falsify: drop py_skills_ai from a list this script reads, or widen STUDIO_PENDING_COPY
past that one name.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PENDING = 'STUDIO_PENDING_COPY = frozenset({"py_skills_ai"})'


def main() -> int:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    source = pyproject.split("[tool.coverage.run]", 1)[1].split("source = [", 1)[1].split("]", 1)[0]
    if '"py_skills_ai"' not in source:
        print("coverage source does not list py_skills_ai")
        return 1
    if pyproject.count("fastmcp>=3.0.0,<4.1") != 2:
        print("fastmcp pin was edited")
        return 1
    workflow = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    if '"py_skills_ai"' not in workflow:
        print("wheel smoke list does not quote py_skills_ai")
        return 1
    black = workflow.split("black --check", 1)[-1].split("\n", 1)[0]
    if "py_skills_ai" not in black.split():
        print("black --check does not name py_skills_ai")
        return 1
    deps = (ROOT / "tests" / "test_architecture" / "test_dependencies.py").read_text(encoding="utf-8")
    block = deps.split("ALL_PY_PACKAGES = {", 1)[1].split("}", 1)[0]
    if '"py_skills_ai"' not in block:
        print("ALL_PY_PACKAGES omits py_skills_ai")
        return 1
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    if "py_skills_ai" not in claude:
        print("CLAUDE.md does not name py_skills_ai")
        return 1
    for rel in (
        "tests/test_architecture/test_deploy_manifest.py",
        "tests/test_architecture/test_package_list_drift.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        if PENDING not in text:
            print(f"{rel} is missing the pending Studio set")
            return 1
    print("AC-M2-3 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
