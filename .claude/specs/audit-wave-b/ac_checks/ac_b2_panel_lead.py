"""AC-B2. Fails on 91d2a323: Recipe.step_lead does not forward group_by,
there is no per-group lead test, and chapter 35 has no panel section.

Approved decision: teach StepLead(group_by=) and forward group_by on the
public method. The chapter fence must call .step_lead(..., group_by=) so
tests/test_textbook/test_chapter_signatures.py can bind it.

Falsify: drop group_by from the StepLead() call, or delete the per-group test.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, chapter, python_fences, read, section, site_mismatch  # noqa: E402

CHAPTER = "35-recipe-steps-in-depth.md"
HEADING = "## Panel forward target"
FRONT = ROOT / "py_recipes" / "front_door" / "timeseries.py"
TEST = ROOT / "tests" / "test_recipes" / "test_step_lead_group_by.py"
TEST_FN = "def test_lead_does_not_cross_groups"


def _step_lead() -> ast.FunctionDef | None:
    tree = ast.parse(FRONT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "step_lead":
            return node
    return None


def _forwards_group_by(fn: ast.FunctionDef) -> bool:
    names = [arg.arg for arg in fn.args.args]
    names += [arg.arg for arg in fn.args.kwonlyargs]
    if "group_by" not in names:
        return False
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if called != "StepLead":
            continue
        if any(kw.arg == "group_by" for kw in node.keywords):
            return True
    return False


def main() -> int:
    failed = False
    fn = _step_lead()
    if fn is None or not _forwards_group_by(fn):
        print("Recipe.step_lead does not accept group_by and forward it to StepLead")
        failed = True
    test = read(TEST)
    if not test:
        print(f"missing {TEST.relative_to(ROOT)}")
        failed = True
    else:
        if TEST_FN not in test:
            print(f"per-group lead test has no {TEST_FN}")
            failed = True
        for name in ("step_lead", "group_by", "assert"):
            if name not in test:
                print(f"per-group lead test does not mention {name}")
                failed = True
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 35 has no {HEADING!r} section")
        failed = True
    else:
        for name in ("StepLead", "group_by", "leads", "outcome", "step_naomit", "predictor"):
            if name not in body:
                print(f"panel forward-target section does not name {name}")
                failed = True
        fences = python_fences(body)
        direct = any(
            "StepLead" in fence and "group_by" in fence and "leads" in fence for fence in fences
        )
        public = any(".step_lead(" in fence and "group_by" in fence for fence in fences)
        if not direct:
            print("panel forward-target section has no StepLead(group_by=) python fence")
            failed = True
        if not public:
            print("panel forward-target section has no .step_lead(..., group_by=) python fence")
            failed = True
    if failed:
        return 1
    print("AC-B2 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
