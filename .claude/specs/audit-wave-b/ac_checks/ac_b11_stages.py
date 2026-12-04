"""AC-B11. Fails on 91d2a323: chapter 48 teaches the MCP server and does
not inventory tools for QS-Omega stages 4-6, and it does not refuse a new tool.

Falsify: delete the sentence that this note does not register a new MCP tool,
or add a @mcp.tool while claiming the section is docs only. The second half
is a review check, not this script.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import chapter, section, site_mismatch  # noqa: E402

CHAPTER = "48-agentic-workflows.md"
HEADING = "## Agentic stages 4 to 6"
REQUIRED = (
    "4_plan",
    "5_develop",
    "6_test",
    "plan_resamples",
    "py_mcp.tools.modeling",
    "py_mcp.tools.recipes",
    "py_mcp.tools.tuning",
    "py_mcp.tools.evaluation",
    "py_mcp.tools.planning",
    "does not register a new MCP tool",
    "tools stay disabled",
)


def main() -> int:
    failed = False
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 48 has no {HEADING!r} section")
        return 1
    for name in REQUIRED:
        if name not in body:
            print(f"stages 4-6 section does not mention {name}")
            failed = True
    if failed:
        return 1
    print("AC-B11 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
