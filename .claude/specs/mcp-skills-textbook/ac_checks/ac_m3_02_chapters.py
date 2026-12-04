"""AC-M3-2. Fails on this baseline: chapters 44 and 48 still say 102 tools and 18 modules,
and chapter 37 has no py_skills_ai section.

Falsify: put a stale tool count back into chapter 44 or 48, drop py_skills_ai from
chapter 37 or 48, or stop chapter 90 from naming the external skills repository.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CANON = ROOT / "textbook" / "textbook" / "chapters"
SITE = ROOT / "textbook-site" / "docs" / "chapters"
CHAPTERS = (
    "37-submodule-deep-dives.md",
    "44-mcp-for-modelers.md",
    "48-agentic-workflows.md",
)


def tool_count() -> int:
    total = 0
    for path in (ROOT / "py_mcp" / "tools").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                total += sum("mcp.tool" in ast.unparse(item) for item in node.decorator_list)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Call)
                and ast.unparse(node.func.func) == "mcp.tool"
            ):
                total += 1
    return total


def module_count() -> int:
    text = (ROOT / "py_mcp" / "server.py").read_text(encoding="utf-8")
    block = text.split("_TOOL_MODULES = [", 1)[1].split("]", 1)[0]
    return block.count('"py_mcp.tools.')


def main() -> int:
    failed = False
    for name in CHAPTERS:
        canon = CANON / name
        site = SITE / name
        if not site.is_file() or canon.read_bytes() != site.read_bytes():
            print(f"{name} site copy is not byte-identical to the canonical chapter")
            failed = True
    tools = tool_count()
    modules = module_count()
    chapter_44 = (CANON / "44-mcp-for-modelers.md").read_text(encoding="utf-8")
    chapter_48 = (CANON / "48-agentic-workflows.md").read_text(encoding="utf-8")
    chapter_37 = (CANON / "37-submodule-deep-dives.md").read_text(encoding="utf-8")
    chapter_90 = (CANON / "90-pytidymodels-skills-standalone.md").read_text(encoding="utf-8")
    for label, text in (("44", chapter_44), ("48", chapter_48)):
        if f"{tools} tools" not in text or f"{modules} modules" not in text:
            print(f"chapter {label} does not state the live {tools} tools / {modules} modules")
            failed = True
    for phrase in ("list_optimize_engines", "run_signal_workflow", "ui://py-tidymodels"):
        if phrase not in chapter_44:
            print(f"chapter 44 does not mention {phrase}")
            failed = True
    if "## py_skills_ai" not in chapter_37 or "All 20 `py_*` packages" in chapter_37:
        print("chapter 37 does not replace the fixed package total with a py_skills_ai section")
        failed = True
    if "py_skills_ai" not in chapter_48:
        print("chapter 48 does not name py_skills_ai")
        failed = True
    if "no scheduler" not in chapter_48:
        print("chapter 48 dropped the no-scheduler sentence")
        failed = True
    if "m-deane/pytidymodels-skills-standalone" not in chapter_90 or "4c363bf" not in chapter_90:
        print("chapter 90 no longer names the external skills repository and its pin")
        failed = True
    if failed:
        return 1
    print("AC-M3-2 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
